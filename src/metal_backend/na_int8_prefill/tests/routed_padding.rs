//! Scratch isolation and full routed-layer cost at the checkpoint's widths.
use super::*;

const ROUTED_MODES: [PrefillInt8; 9] = [
    PrefillInt8::Moe,
    PrefillInt8::MoeExact,
    PrefillInt8::All,
    PrefillInt8::AllExact,
    PrefillInt8::AllExactG64,
    PrefillInt8::AllExactG64Keep,
    PrefillInt8::AllExactG64Dx,
    PrefillInt8::AllExactG64DxKeep,
    PrefillInt8::AllExactG64DxKeepSink,
];
const HIDDEN_CANARY: f32 = -12345.25;

#[test]
#[ignore = "Routed load preflight and missing grouping/SwiGLU pipelines; GPU lock required"]
fn qwen4_int8_routed_missing_pipeline_fails_at_load() -> TestResult {
    let mut executor = with_mode(PrefillInt8::Off, MetalExecutor::new)?;
    let weights = routed_weights(&executor, 1, 128, 128)?;
    for name in [
        "moe_g_fill_u32",
        "moe_g_histogram",
        "moe_g_offsets",
        "moe_g_perm",
    ] {
        let saved = match name {
            "moe_g_fill_u32" => executor.moe_g_fill_u32.take(),
            "moe_g_histogram" => executor.moe_g_histogram.take(),
            "moe_g_offsets" => executor.moe_g_offsets.take(),
            _ => executor.moe_g_perm.take(),
        };
        with_mode(PrefillInt8::Off, || {
            executor.prepare_qwen4_int8_moe(&weights)
        })?;
        let result = with_mode(PrefillInt8::AllExactG64DxKeep, || {
            executor.prepare_qwen4_int8_moe(&weights)
        });
        assert!(matches!(result, Err(InferError::Metal(message)) if message.contains(name)));
        match name {
            "moe_g_fill_u32" => executor.moe_g_fill_u32 = saved,
            "moe_g_histogram" => executor.moe_g_histogram = saved,
            "moe_g_offsets" => executor.moe_g_offsets = saved,
            _ => executor.moe_g_perm = saved,
        }
    }
    // An older external main library can lack routed SwiGLU. Off must still
    // prepare successfully; the selected routed mode must reject it at load.
    executor.library = pipelines::compile_library(
        &executor.device,
        "#include <metal_stdlib>\nusing namespace metal;\nkernel void preflight_stub() {}",
        false,
        "missing_routed_swiglu",
    )?;
    executor
        .qmvt_pipelines
        .lock()
        .map_err(|_| "poisoned pipeline cache")?
        .remove("swiglu_routed_f32");
    with_mode(PrefillInt8::Off, || {
        executor.prepare_qwen4_int8_moe(&weights)
    })?;
    let result = with_mode(PrefillInt8::AllExactG64DxKeep, || {
        executor.prepare_qwen4_int8_moe(&weights)
    });
    assert!(
        matches!(result, Err(InferError::Metal(message)) if message.contains("swiglu_routed_f32"))
    );
    Ok(())
}

#[test]
#[ignore = "Routed sink shared replay load preflight; GPU lock required"]
fn qwen4_int8_sink_shared_missing_exact_kernel_fails_at_load() -> TestResult {
    let executor = with_mode(PrefillInt8::Off, MetalExecutor::new)?;
    assert!(
        executor.na_gemm_coop_qb_tiled.is_some(),
        "exact NA unavailable"
    );
    let names = super::dense_exact::exact_replay_names();
    for gs in [64, 128] {
        for missing in [
            format!("na_exact_split_b_gs{gs}"),
            format!("gemm_nax_qb_exact_b_u8_gs{gs}"),
        ] {
            *executor
                .na_exact_library
                .lock()
                .map_err(|_| "poisoned exact library")? = Some(
                super::dense_exact::missing_kernel_library(&executor, &names, &missing)?,
            );
            for projection in 0..3 {
                executor
                    .qmvt_pipelines
                    .lock()
                    .map_err(|_| "poisoned pipeline cache")?
                    .clear();
                let mut weights = routed_weights(&executor, 1, 128, 128)?;
                let dense = MetalLinearWeightBuffers::Dense {
                    rhs: executor.int8_upload(&vec![0.0_f32; 128 * 128])?,
                    rhs_bf16: None,
                    out_dim: 128,
                    in_dim: 128,
                };
                weights.shared_gate_proj = dense.clone();
                weights.shared_up_proj = dense.clone();
                weights.shared_down_proj = dense;
                let source = weight(128, 128, 8, gs, 3)?;
                let affine = super::dense_exact::resident(&executor, &source)?;
                match projection {
                    0 => weights.shared_gate_proj = affine,
                    1 => weights.shared_up_proj = affine,
                    _ => weights.shared_down_proj = affine,
                }
                with_na_exact_variant(Some('b'), || -> TestResult {
                    for selected in [PrefillInt8::Off, PrefillInt8::AllExactG64DxKeep] {
                        with_mode(selected, || executor.prepare_qwen4_int8_moe(&weights))?;
                    }
                    // No dense registration: the routed replay must discover
                    // each shared projection on its own, including kept ones.
                    let result = with_mode(PrefillInt8::AllExactG64DxKeepSink, || {
                        executor.prepare_qwen4_int8_moe(&weights)
                    });
                    assert!(
                        matches!(result, Err(InferError::Metal(message)) if message.contains(missing.as_str()))
                    );
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}

fn routed_weights(
    executor: &MetalExecutor,
    experts: usize,
    k: usize,
    hidden: usize,
) -> Result<MetalMoeSharedWeights> {
    let mut stages = Vec::new();
    for (n, k, seed) in [(hidden, k, 3), (hidden, k, 7), (k, hidden, 11)] {
        let sources = (0..experts)
            .map(|e| moe_weight(n, k, seed + e as u32, true))
            .collect::<Result<Vec<_>>>()?;
        stages.push(stack(executor, &sources)?);
    }
    let mut stages = stages.into_iter();
    let mut next = || {
        stages
            .next()
            .ok_or_else(|| InferError::Config("missing test projection".into()))
    };
    let dummy = MetalLinearWeightBuffers::Dense {
        rhs: executor.int8_upload(&vec![0.0_f32; k])?,
        rhs_bf16: None,
        out_dim: 1,
        in_dim: k,
    };
    Ok(MetalMoeSharedWeights {
        router: dummy.clone(),
        stacked: StackedMoeBuffers {
            gate: next()?,
            up: next()?,
            down: next()?,
        },
        shared_gate: dummy.clone(),
        shared_gate_proj: dummy.clone(),
        shared_up_proj: dummy.clone(),
        shared_down_proj: dummy,
    })
}

#[test]
#[ignore = "Routed scratch poison, histogram reuse and bit identity; GPU lock required"]
fn qwen4_int8_routed_swiglu_padding_isolated() -> TestResult {
    // The old SwiGLU follows the main library's math mode, not the precise
    // int8 library. Cover both settings for every mode using routed int8.
    for fast_math in [false, true] {
        crate::runtime_flags::metal_flags::with_metal_fast_math_override(
            fast_math,
            || -> TestResult {
                let executor = MetalExecutor::new()?;
                let (rows, k, hidden_width, experts, top_k) = (67, 256, 128, 3, 2);
                let weights = routed_weights(&executor, experts, k, hidden_width)?;
                let input = executor.int8_upload(
                    &(0..rows * k)
                        .map(|i| (i % 71) as f32 / 64.0 - 0.5)
                        .collect::<Vec<_>>(),
                )?;
                for selected in ROUTED_MODES {
                    with_mode(selected, || {
                        with_prefill(|| -> TestResult {
                            executor.prepare_qwen4_int8_moe(&weights)?;
                            let layout = scratch::RoutedScratch::new(
                                rows,
                                top_k,
                                experts,
                                k,
                                hidden_width,
                                selected.activation_g64(),
                            )?;
                            let gate = executor
                                .private_f32_buffer(layout.hidden_cells, "int8_expert_gate")?;
                            let up = executor
                                .private_f32_buffer(layout.hidden_cells, "int8_expert_up")?;
                            let hidden = executor
                                .private_f32_buffer(layout.hidden_cells, "int8_expert_hidden")?;
                            let perm =
                                executor.private_u32_buffer(layout.rows, "int8_route_perm")?;
                            let tiles =
                                executor.private_u32_buffer(layout.tiles, "int8_route_experts")?;
                            let output_cells = rows * top_k * k;
                            let output = executor.int8_upload(&vec![f32::NAN; output_cells + 8])?;
                            let reference_hidden =
                                executor.int8_upload(&vec![f32::NAN; layout.hidden_cells])?;
                            let reference_output =
                                executor.int8_upload(&vec![f32::NAN; output_cells + 8])?;
                            let mut previous_perm: Option<Vec<u32>> = None;
                            // Counts [67,67,0] -> [16,51,67]: an empty expert becomes
                            // active and formerly valid rows become padding in the same pool.
                            for histogram in 0..2 {
                                let indices: Vec<u32> = (0..rows)
                                    .flat_map(|row| {
                                        if histogram == 0 {
                                            [0, 1]
                                        } else {
                                            [2, if row < 16 { 0 } else { 1 }]
                                        }
                                    })
                                    .collect();
                                let indices = executor.int8_upload(&indices)?;
                                run(&executor, |e| {
                                    // Entire gate/up allocations are poisoned before each
                                    // histogram; hidden uses a distinct finite store canary.
                                    for buffer in [&gate, &up] {
                                        executor.encode_moe_g_fill(
                                            e,
                                            buffer,
                                            buffer.length() as usize / 4,
                                            f32::NAN.to_bits(),
                                        )?;
                                    }
                                    executor.encode_moe_g_fill(
                                        e,
                                        &hidden,
                                        hidden.length() as usize / 4,
                                        HIDDEN_CANARY.to_bits(),
                                    )?;
                                    executor.encode_moe_g_fill(
                                        e,
                                        &output,
                                        output_cells + 8,
                                        f32::NAN.to_bits(),
                                    )?;
                                    executor.encode_qwen4_int8_routed(
                                        e,
                                        &mut Vec::new(),
                                        &input,
                                        &indices,
                                        &output,
                                        rows,
                                        top_k,
                                        &weights,
                                        None,
                                    )
                                })?;
                                let actual = read_shared::<f32>(&output, 0, output_cells + 8)?;
                                assert!(
                                    actual[..output_cells].iter().all(|v| v.is_finite()),
                                    "{selected:?}: NaN reached output"
                                );
                                assert!(
                                    actual[output_cells..].iter().all(|v| v.is_nan()),
                                    "output overrun"
                                );
                                let permutation = download::<u32>(&executor, &perm, layout.rows)?;
                                assert_eq!(
                                    permutation.iter().filter(|&&slot| slot != u32::MAX).count(),
                                    rows * top_k
                                );
                                if let Some(previous) = &previous_perm {
                                    assert!(
                                        previous
                                            .iter()
                                            .zip(&permutation)
                                            .any(|(&a, &b)| a != u32::MAX && b == u32::MAX),
                                        "histograms must exercise recycled valid rows"
                                    );
                                }
                                let actual_hidden =
                                    download::<u32>(&executor, &hidden, layout.hidden_cells)?;
                                let gate_values =
                                    download::<f32>(&executor, &gate, layout.hidden_cells)?;
                                let up_values =
                                    download::<f32>(&executor, &up, layout.hidden_cells)?;
                                assert!(
                                    gate_values.iter().any(|v| v.is_nan()),
                                    "empty tiles must remain poisoned"
                                );
                                assert!(
                                    up_values.iter().any(|v| v.is_nan()),
                                    "empty tiles must remain poisoned"
                                );
                                // Replay the pre-fix full-capacity SwiGLU and identical down
                                // dispatch on the exact same gate/up data and routing order.
                                run(&executor, |e| {
                                    executor.encode_swiglu(
                                        e,
                                        &mut Vec::new(),
                                        &gate,
                                        &up,
                                        &reference_hidden,
                                        layout.hidden_cells,
                                    )?;
                                    let h = executor.int8_activations(
                                        e,
                                        &reference_hidden,
                                        layout.rows,
                                        hidden_width,
                                        Some((&perm, top_k, true)),
                                    )?;
                                    executor.encode_moe_g_fill(
                                        e,
                                        &reference_output,
                                        output_cells + 8,
                                        f32::NAN.to_bits(),
                                    )?;
                                    executor.int8_grouped(
                                        e,
                                        &h,
                                        &weights.stacked.down,
                                        &reference_output,
                                        &tiles,
                                        &perm,
                                        layout.rows,
                                        true,
                                    )
                                })?;
                                let expected_hidden =
                                    read_shared::<u32>(&reference_hidden, 0, layout.hidden_cells)?;
                                for (row, &slot) in permutation.iter().enumerate() {
                                    let range = row * hidden_width..(row + 1) * hidden_width;
                                    if slot == u32::MAX {
                                        assert!(
                                            actual_hidden[range]
                                                .iter()
                                                .all(|&bits| bits == HIDDEN_CANARY.to_bits()),
                                            "{selected:?}: SwiGLU wrote padding row {row}"
                                        );
                                    } else {
                                        assert_eq!(
                                            actual_hidden[range.clone()],
                                            expected_hidden[range],
                                            "{selected:?}: valid hidden row {row} changed"
                                        );
                                    }
                                }
                                let expected =
                                    read_shared::<u32>(&reference_output, 0, output_cells + 8)?;
                                for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
                                    assert_eq!(got.to_bits(), want, "{selected:?}: output cell {i}, histogram {histogram}, fast_math={fast_math}");
                                }
                                previous_perm = Some(permutation);
                            }
                            Ok(())
                        })
                    })?;
                }
                Ok(())
            },
        )?;
    }
    Ok(())
}

struct LayerVariant {
    mode: PrefillInt8,
    weights: Vec<MetalMoeSharedWeights>,
    times: Vec<f64>,
}

fn layer_output(executor: &MetalExecutor, output: &BufferRef, cells: usize) -> Result<()> {
    let values = read_shared::<f32>(output, 0, cells + 8)?;
    assert!(
        values[..cells].iter().all(|v| v.is_finite()),
        "unwritten/nonfinite layer output"
    );
    assert!(
        values[cells..]
            .iter()
            .all(|v| v.to_bits() == f32::NAN.to_bits()),
        "layer output overrun"
    );
    // Keep the entire destination poisoned between variants and samples.
    run(executor, |e| {
        executor.encode_moe_g_fill(e, output, cells + 8, f32::NAN.to_bits())
    })
}

#[test]
#[ignore = "S1 full routed expert layer, gate/up 512x2048 and down 2048x512; run under gpulock"]
fn na_int8_routed_layer_cost() -> TestResult {
    // Route grouping/gather + gate/up + SwiGLU + hidden quantize + down/scatter.
    // One expert isolates M=32/64 useful rows per expert; this is not whole-MoE
    // timing (router logits, shared expert and weighted reduction are excluded).
    let executor = MetalExecutor::new()?;
    let (k, hidden_width) = (2048, 512);
    // Count packed bytes only: every family reads at least this much. Each
    // variant owns independent weights and sweeps >=128 MiB, as in S1 GEMM.
    let copies = (128_usize * 1024 * 1024).div_ceil(3 * k * hidden_width / 2);
    let rounds = match crate::runtime_flags::qwen4_int8::test_env("SARAGOSSA_INT8_ROUNDS") {
        Ok(v) => v.parse::<usize>()?,
        Err(std::env::VarError::NotPresent) => 20,
        Err(e) => return Err(e.into()),
    };
    if rounds < 20 {
        return Err("SARAGOSSA_INT8_ROUNDS must be >=20".into());
    }
    let mut variants = Vec::new();
    // All routed mode names share these three arithmetic/dispatch families.
    for mode in [
        PrefillInt8::Moe,
        PrefillInt8::MoeExact,
        PrefillInt8::AllExactG64,
    ] {
        let weights = with_mode(mode, || -> Result<Vec<_>> {
            (0..copies)
                .map(|_| {
                    let weights = routed_weights(&executor, 1, k, hidden_width)?;
                    executor.prepare_qwen4_int8_moe(&weights)?;
                    Ok(weights)
                })
                .collect()
        })?;
        variants.push(LayerVariant {
            mode,
            weights,
            times: Vec::new(),
        });
    }
    let mut seed = 0x0002_0512_2048_u64;
    for rows in [32, 64] {
        let input = executor.int8_upload(
            &(0..rows * k)
                .map(|i| (i % 71) as f32 / 64.0 - 0.5)
                .collect::<Vec<_>>(),
        )?;
        let indices = executor.int8_upload(&vec![0_u32; rows])?;
        let output = executor.int8_upload(&vec![f32::NAN; rows * k + 8])?;
        for variant in &mut variants {
            variant.times.clear();
            with_mode(variant.mode, || {
                with_prefill(|| {
                    run(&executor, |e| {
                        for weights in &variant.weights {
                            executor.encode_qwen4_int8_routed(
                                e,
                                &mut Vec::new(),
                                &input,
                                &indices,
                                &output,
                                rows,
                                1,
                                weights,
                                None,
                            )?;
                        }
                        Ok(())
                    })
                })
            })?;
            layer_output(&executor, &output, rows * k)?;
        }
        let mut order: Vec<_> = (0..variants.len()).collect();
        for round in 0..rounds {
            for i in (1..order.len()).rev() {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                order.swap(i, (seed >> 32) as usize % (i + 1));
            }
            for &index in &order {
                let variant = &mut variants[index];
                let mut samples = Vec::with_capacity(7);
                for _ in 0..7 {
                    let ms = with_mode(variant.mode, || {
                        with_prefill(|| -> Result<f64> {
                            let queue = executor.device.new_command_queue();
                            let cb = queue.new_command_buffer();
                            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
                            for _ in 0..5 {
                                for weights in &variant.weights {
                                    executor.encode_qwen4_int8_routed(
                                        guard.encoder(),
                                        &mut Vec::new(),
                                        &input,
                                        &indices,
                                        &output,
                                        rows,
                                        1,
                                        weights,
                                        None,
                                    )?;
                                }
                            }
                            guard.end();
                            let start = std::time::Instant::now();
                            commit_and_wait(cb)?;
                            Ok(start.elapsed().as_secs_f64() * 1e3 / (5 * copies) as f64)
                        })
                    })?;
                    assert!(ms.is_finite() && ms > 0.0, "invalid layer timing");
                    samples.push(ms);
                    // Validation and reset stay outside the measured interval.
                    layer_output(&executor, &output, rows * k)?;
                }
                samples.sort_by(f64::total_cmp);
                let ms = samples[3];
                variant.times.push(ms);
                eprintln!("S1_LAYER_ROUND,{:?},M={rows},gate_up=512x2048,down=2048x512,copies={copies},round={round},ms={ms:.9}", variant.mode);
            }
        }
        for variant in &mut variants {
            variant.times.sort_by(f64::total_cmp);
            let middle = variant.times.len() / 2;
            let ms = (variant.times[(variant.times.len() - 1) / 2] + variant.times[middle]) / 2.0;
            let useful_tflops = 6.0 * (rows * k * hidden_width) as f64 / ms / 1e9;
            eprintln!("S1_LAYER,{:?},M={rows},gate_up=512x2048,down=2048x512,ms={ms:.9},useful_tflops={useful_tflops:.6}", variant.mode);
        }
    }
    Ok(())
}
