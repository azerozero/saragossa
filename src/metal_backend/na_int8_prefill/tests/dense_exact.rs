use super::*;

pub(super) fn missing_kernel_library(
    executor: &MetalExecutor,
    names: &[String],
    missing: &str,
) -> Result<metal::Library> {
    // Load-only tests never dispatch these deliberately empty kernels.
    let mut stub = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    for name in names.iter().filter(|name| name.as_str() != missing) {
        stub.push_str(&format!(
            "kernel void {name}(uint i [[thread_position_in_grid]]) {{}}\n"
        ));
    }
    pipelines::compile_library(&executor.device, &stub, false, "int8_preflight_stub")
}

pub(super) fn exact_replay_names() -> Vec<String> {
    ['a', 'b', 'c']
        .into_iter()
        .flat_map(|variant| {
            [64, 128].into_iter().flat_map(move |gs| {
                [
                    format!("na_exact_split_{variant}_gs{gs}"),
                    format!("gemm_nax_qb_exact_{variant}_u8_gs{gs}"),
                ]
            })
        })
        .collect()
}

#[test]
#[ignore = "Dense-exact load preflight; unset SARAGOSSA_RUST_NA_EXACT; GPU lock required"]
fn qwen4_int8_dense_exact_missing_kernel_fails_at_load() -> TestResult {
    let executor = with_mode(PrefillInt8::Off, MetalExecutor::new)?;
    assert!(crate::runtime_flags::env_var("SARAGOSSA_RUST_NA_EXACT").is_none());
    assert!(
        executor.na_gemm_coop_qb_tiled.is_some(),
        "exact NA unavailable"
    );
    let mut names: Vec<String> = [
        "na_int8_quant_rows_gs64",
        "gemm_nax_w8a8_exact_g64_gs64_bk64",
        "gemm_nax_w8a8_exact_g64_gs64_bk128",
        "gemm_nax_w8a8_exact_g64_gs128_bk128",
        "na_int8_sink_mask",
        "na_int8_sink_select",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    names.extend(exact_replay_names());
    for missing in &names {
        // Stub every other requirement to isolate the missing pipeline. This
        // load-only test never dispatches these deliberately empty kernels.
        let library = missing_kernel_library(&executor, &names, missing)?;
        *executor
            .na_int8_library
            .lock()
            .map_err(|_| "poisoned int8 library")? = Some(library.clone());
        *executor
            .na_exact_library
            .lock()
            .map_err(|_| "poisoned exact library")? = Some(library);
        executor
            .qmvt_pipelines
            .lock()
            .map_err(|_| "poisoned pipeline cache")?
            .clear();
        let replay = missing.starts_with("na_exact_") || missing.starts_with("gemm_nax_qb_exact_");
        let (gs, k) = match missing.as_str() {
            "gemm_nax_w8a8_exact_g64_gs64_bk64" => (64, 64),
            "gemm_nax_w8a8_exact_g64_gs128_bk128" => (128, 128),
            name if name.ends_with("_gs128") => (128, 128),
            _ => (64, 128),
        };
        let source = weight(if replay { 64 } else { 3 }, k, 8, gs, 3)?;
        let target = resident(&executor, &source)?;
        with_mode(PrefillInt8::Off, || {
            executor.prepare_qwen4_int8_dense(std::slice::from_ref(&source), &[(&target, 0)])
        })?;
        assert!(executor
            .qmvt_pipelines
            .lock()
            .map_err(|_| "poisoned pipeline cache")?
            .is_empty());
        let prepare = || {
            with_mode(PrefillInt8::AllExactG64DxKeepSink, || {
                executor.prepare_qwen4_int8_dense(std::slice::from_ref(&source), &[(&target, 0)])
            })
        };
        let result = if missing.contains("_a_") {
            with_na_exact_variant(Some('a'), prepare)
        } else if missing.contains("_c_") {
            with_na_exact_variant(Some('c'), prepare)
        } else {
            // No outer prefill scope or forced variant: b must be discovered
            // by load preflight despite being off in this calling context.
            assert!(!row_exact_scope());
            prepare()
        };
        assert!(
            matches!(result, Err(InferError::Metal(message)) if message.contains(missing.as_str()))
        );
        assert!(!row_exact_scope(), "preflight leaked its scope");
        if replay {
            // 2' never resolves sink replay kernels, even for an eligible alias.
            with_mode(PrefillInt8::AllExactG64DxKeep, || {
                executor.prepare_qwen4_int8_dense(std::slice::from_ref(&source), &[(&target, 0)])
            })?;
            // Explicitly disabled exact NA keeps its eager fallback in sink
            // mode too; preflight must use the selector rather than require b.
            with_na_exact_variant(None, || {
                with_mode(PrefillInt8::AllExactG64DxKeepSink, || {
                    executor
                        .prepare_qwen4_int8_dense(std::slice::from_ref(&source), &[(&target, 0)])
                })
            })?;
            // The same missing exact kernel must not reject an N%64 != 0
            // original alias, whose replay uses an eagerly loaded row kernel.
            let small = weight(3, k, 8, gs, 7)?;
            let small_target = resident(&executor, &small)?;
            with_na_exact_variant(
                Some(if missing.contains("_a_") {
                    'a'
                } else if missing.contains("_c_") {
                    'c'
                } else {
                    'b'
                }),
                || {
                    with_mode(PrefillInt8::AllExactG64DxKeepSink, || {
                        executor.prepare_qwen4_int8_dense(&[small], &[(&small_target, 0)])
                    })
                },
            )?;
            // A float alias may contain eligible u8 segments, but its original
            // replay is still f32 and must not require their exact-NA kernels.
            let expanded = MetalLinearWeightBuffers::Dense {
                rhs: executor.int8_upload(&vec![0.0_f32; 64 * k])?,
                rhs_bf16: None,
                out_dim: 64,
                in_dim: k,
            };
            with_mode(PrefillInt8::AllExactG64DxKeepSink, || {
                executor.prepare_qwen4_int8_dense(&[source], &[(&expanded, 0)])
            })?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "Dense-exact g64 zero-dot overflow regression; GPU/CPU lock required"]
fn qwen4_int8_dense_exact_center_codes_stay_zero() -> TestResult {
    with_mode(PrefillInt8::AllExactG64DxKeep, || {
        with_prefill(|| -> TestResult {
            let executor = MetalExecutor::new()?;
            let (m, n) = (3, 3);
            let activation_scale = 2.0_f32.powi(20);
            // Cover both BK variants and both registered weight group sizes.
            for (gs, k) in [(64, 64), (64, 128), (128, 128)] {
                for sign in [1.0, -1.0] {
                    let scale = sign * 2.0_f32.powi(114);
                    let bias = -128.0 * scale;
                    assert!(scale.is_finite() && bias.is_finite());
                    assert!((scale * activation_scale).is_infinite());
                    assert_eq!(128.0 * scale + bias, 0.0);
                    let source = AffineQuantizedTensor::new(
                        &[n, k / 4],
                        vec![0x8080_8080; n * k / 4],
                        Tensor::from_vec(vec![n, k / gs], vec![scale; n * k / gs])?,
                        Tensor::from_vec(vec![n, k / gs], vec![bias; n * k / gs])?,
                        gs,
                        8,
                    )?;
                    let target = resident(&executor, &source)?;
                    executor.prepare_qwen4_int8_dense(&[source], &[(&target, 0)])?;
                    let x: Vec<_> = [127.0 * activation_scale, -127.0 * activation_scale, 0.0]
                        .into_iter()
                        .flat_map(|x| std::iter::repeat_n(x, k))
                        .collect();
                    let input = executor.int8_upload(&x)?;
                    let output = executor.int8_upload(&vec![f32::NAN; m * n + 8])?;
                    run(&executor, |e| {
                        assert_eq!(
                            executor.encode_qwen4_int8_dense(
                                e, &input, m, k, &target, &output, false,
                            )?,
                            Some(n)
                        );
                        Ok(())
                    })?;
                    let actual = read_shared::<f32>(&output, 0, m * n + 8)?;
                    assert!(
                        actual[..m * n].iter().all(|v| v.to_bits() == 0),
                        "gs={gs}, K={k}"
                    );
                    assert!(actual[m * n..].iter().all(|v| v.is_nan()));
                }
            }
            Ok(())
        })
    })
}

pub(super) fn bf16_metadata(values: &[f32]) -> TestResult<Vec<u16>> {
    values
        .iter()
        .map(|&v| {
            let bits = (v.to_bits() >> 16) as u16;
            if cpu::bf16(bits).to_bits() != v.to_bits() {
                return Err("dense-exact requires original bf16 metadata".into());
            }
            Ok(bits)
        })
        .collect()
}

pub(super) fn resident(
    executor: &MetalExecutor,
    source: &AffineQuantizedTensor,
) -> TestResult<MetalLinearWeightBuffers> {
    // Distinct nonzero prefixes catch forgotten packed/scale/bias offsets.
    let mut packed = vec![0xdead_beef; 4];
    packed.extend_from_slice(source.packed_data());
    let mut scales = vec![0x7fc0_u16; 5];
    scales.extend(bf16_metadata(&source.scales_f32())?);
    let mut biases = vec![0x7fc0_u16; 9];
    biases.extend(bf16_metadata(&source.biases_f32())?);
    Ok(MetalLinearWeightBuffers::AffineQuantized {
        packed: executor.int8_upload(&packed)?,
        packed_offset: 16,
        scales: executor.int8_upload(&scales)?,
        scales_offset: 10,
        biases: executor.int8_upload(&biases)?,
        biases_offset: 18,
        out_dim: source.shape()[0],
        in_dim: source.shape()[1],
        packed_cols: source.shape()[1] / 4,
        group_size: source.group_size(),
        bits: 8,
        groups: source.shape()[1] / source.group_size(),
    })
}

fn view(
    base: &MetalLinearWeightBuffers,
    row: usize,
    n: usize,
) -> TestResult<MetalLinearWeightBuffers> {
    let MetalLinearWeightBuffers::AffineQuantized {
        packed,
        packed_offset,
        scales,
        scales_offset,
        biases,
        biases_offset,
        in_dim: k,
        group_size: gs,
        out_dim,
        ..
    } = base
    else {
        return Err("expected affine test fixture".into());
    };
    if row + n > *out_dim {
        return Err("test view exceeds source".into());
    }
    Ok(MetalLinearWeightBuffers::AffineQuantized {
        packed: packed.clone(),
        packed_offset: packed_offset + (row * k) as u64,
        scales: scales.clone(),
        scales_offset: scales_offset + (row * (k / gs) * 2) as u64,
        biases: biases.clone(),
        biases_offset: biases_offset + (row * (k / gs) * 2) as u64,
        out_dim: n,
        in_dim: *k,
        packed_cols: k / 4,
        group_size: *gs,
        bits: 8,
        groups: k / gs,
    })
}

fn check_view(
    executor: &MetalExecutor,
    source: &AffineQuantizedTensor,
    target: &MetalLinearWeightBuffers,
    row: usize,
    x: &[f32],
    m: usize,
) -> TestResult {
    let (_, _, n, k) = linear_key(target)?;
    let gs = source.group_size();
    let ss = bf16_metadata(&source.scales_f32())?;
    let bb = bf16_metadata(&source.biases_f32())?;
    let w = cpu::dense_exact::Weights {
        packed: &source.packed_data()[row * k / 4..(row + n) * k / 4],
        scales: &ss[row * k / gs..(row + n) * k / gs],
        biases: &bb[row * k / gs..(row + n) * k / gs],
        n,
        k,
        gs,
    };
    assert_eq!(w.weight_error(&(0..n).collect::<Vec<_>>())?, 0.0);
    let a = cpu::g64::quantize(x, m, k)?;
    let expected = cpu::dense_exact::reference(&w, &a, m)?;
    // Independent elementwise dequantization plus the affine residual for
    // unquantized Xsum. This uses the original weights, never a requantization.
    let original = original(source);
    let mut direct = Vec::with_capacity(m * n);
    for r in 0..m {
        for col in row..row + n {
            let mut value = 0.0_f64;
            for g in 0..k / 64 {
                let wg = col * (k / gs) + g * 64 / gs;
                let beta = f64::from(cpu::bf16(bb[wg])) + 128.0 * f64::from(cpu::bf16(ss[wg]));
                let scale = f64::from(a.scales[r * (k / 64) + g]);
                let mut quantized_sum = 0.0;
                for j in g * 64..g * 64 + 64 {
                    let xhat = f64::from(a.values[r * k + j]) * scale;
                    value += original[col * k + j] * xhat;
                    quantized_sum += xhat;
                }
                value += beta * (f64::from(a.sums[r * (k / 64) + g]) - quantized_sum);
            }
            direct.push(value);
        }
    }
    for (&formula, &dequantized) in expected.output.iter().zip(&direct) {
        assert!((formula - dequantized).abs() <= 1e-12 * formula.abs().max(1.0));
    }
    let input = executor.int8_upload(x)?;
    let output = executor.int8_upload(&vec![f32::NAN; m * n + 8])?;
    let core = executor.int8_upload(&vec![i32::MIN; expected.core.len() + 8])?;
    let single_segment = executor
        .na_int8_weights
        .lock()
        .map_err(|_| "poisoned int8 cache")?
        .dense_exact
        .get(&linear_key(target)?.0)
        .ok_or("missing dense-exact alias")?
        .segments
        .len()
        == 1;
    run(executor, |e| {
        assert_eq!(
            executor.encode_matmul_weight_buffers(e, &input, m, k, target, &output, false)?,
            n
        );
        if single_segment {
            let pipeline =
                executor.na_int8_pipeline(super::super::dense_exact::kernel(gs, k, true)?)?;
            e.set_compute_pipeline_state(&pipeline);
            e.set_buffer(9, Some(&core), 0);
            e.dispatch_thread_groups(
                MTLSize::new(n.div_ceil(128) as u64, m.div_ceil(64) as u64, 1),
                MTLSize::new(256, 1, 1),
            );
            post_dispatch_barrier(e);
        }
        Ok(())
    })?;
    if single_segment {
        let integer = read_shared::<i32>(&core, 0, expected.core.len() + 8)?;
        assert!(integer[expected.core.len()..]
            .iter()
            .all(|&v| v == i32::MIN));
        assert!(integer
            .iter()
            .zip(&expected.core)
            .all(|(&a, &b)| i64::from(a) == b));
    }
    let got = read_shared::<f32>(&output, 0, m * n + 8)?;
    assert!(got[m * n..].iter().all(|v| v.is_nan()));
    compare(
        "dense-exact i64/f64 oracle",
        &got[..m * n],
        &expected.output,
    );
    compare("dense-exact original weights", &got[..m * n], &direct);
    Ok(())
}

#[test]
#[ignore = "Amendment 9 dense-exact layer/core/original-weight oracle; GPU lock required"]
fn qwen4_int8_dense_exact_layer_reference() -> TestResult {
    for selected in [PrefillInt8::AllExactG64Dx, PrefillInt8::AllExactG64DxKeep] {
        with_mode(selected, || {
            with_prefill(|| -> TestResult {
                let executor = MetalExecutor::new()?;
                for (m, n, k, gs) in [
                    (200, 136, 64, 64),
                    (67, 17, 192, 64),
                    (67, 136, 256, 128),
                    (3, 17, 2048, 64),
                    (3, 17, 4096, 128),
                    (3, 1, 8192, 64),
                ] {
                    let source = weight(n, k, 8, gs, 3)?;
                    let target = resident(&executor, &source)?;
                    executor
                        .prepare_qwen4_int8_dense(std::slice::from_ref(&source), &[(&target, 0)])?;
                    let mut x: Vec<_> =
                        (0..m * k).map(|i| 0.125 + (i % 17) as f32 / 64.0).collect();
                    x[..k].fill(0.0);
                    x[k..k + 64].fill(0.0);
                    x[2 * k + 3] = 127.0 * 1024.0;
                    check_view(&executor, &source, &target, 0, &x, m)?;
                    assert_eq!(executor.qwen4_int8_extra_bytes()?, (0, 0));
                }
                Ok(())
            })
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "Amendment 9 resident concatenation/row offsets and keep scope; GPU lock required"]
fn qwen4_int8_dense_exact_resident_aliases() -> TestResult {
    let kept = [
        "mlp.shared_expert_gate",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.in_proj_b",
        "linear_attn.in_proj_a",
        "attn_hyper_connection.input_mix_weight_up",
        "attn_hyper_connection.input_mix_weight_down",
        "mlp_hyper_connection.input_mix_weight_up",
        "mlp_hyper_connection.input_mix_weight_down",
        "self_attn.indexer.index_qk_proj",
    ];
    for selected in [PrefillInt8::AllExactG64Dx, PrefillInt8::AllExactG64DxKeep] {
        with_mode(selected, || {
            with_prefill(|| -> TestResult {
                let executor = MetalExecutor::new()?;
                for projection in kept.into_iter().chain([
                    "self_attn.q_proj",
                    "linear_attn.out_proj",
                    "mlp.shared_expert.gate_proj",
                ]) {
                    let source = weight(17, 128, 8, 64, 3)?;
                    let target = resident(&executor, &source)?;
                    executor.prepare_qwen4_int8_dense_projection(
                        projection,
                        &[source],
                        &[(&target, 0)],
                    )?;
                    let excluded =
                        selected == PrefillInt8::AllExactG64DxKeep && kept.contains(&projection);
                    let cache = executor
                        .na_int8_weights
                        .lock()
                        .map_err(|_| "poisoned int8 cache")?;
                    assert_eq!(
                        cache.dense_exact.contains_key(&linear_key(&target)?.0),
                        !excluded,
                        "{projection}"
                    );
                    assert!(cache.dense.is_empty());
                    assert_eq!((cache.dense_bytes, cache.moe_bytes), (0, 0));
                    drop(cache);
                    if excluded {
                        let x = executor.int8_upload(&vec![0.25_f32; 3 * 128])?;
                        let got = executor.int8_upload(&vec![0.0_f32; 3 * 17])?;
                        let baseline = executor.int8_upload(&vec![0.0_f32; 3 * 17])?;
                        run(&executor, |e| {
                            executor
                                .encode_matmul_weight_buffers(e, &x, 3, 128, &target, &got, false)
                                .map(|_| ())
                        })?;
                        with_mode(PrefillInt8::Off, || {
                            with_prefill(|| {
                                run(&executor, |e| {
                                    executor
                                        .encode_matmul_weight_buffers(
                                            e, &x, 3, 128, &target, &baseline, false,
                                        )
                                        .map(|_| ())
                                })
                            })
                        })?;
                        assert_eq!(
                            read_shared::<u32>(&got, 0, 3 * 17)?,
                            read_shared::<u32>(&baseline, 0, 3 * 17)?
                        );
                    }
                }
                // Full qkv/z/b/a, pair, z/b/a and single views all share the same
                // original triplet. Logical rows are not extra physical offsets.
                let sources = (0..4)
                    .map(|i| weight(32, 128, 8, 64, i + 1))
                    .collect::<Result<Vec<_>>>()?;
                let combined = AffineQuantizedTensor::new(
                    &[128, 32],
                    sources
                        .iter()
                        .flat_map(|w| w.packed_data().iter().copied())
                        .collect(),
                    Tensor::from_vec(
                        vec![128, 2],
                        sources
                            .iter()
                            .flat_map(|w| w.scales_f32().into_owned())
                            .collect(),
                    )?,
                    Tensor::from_vec(
                        vec![128, 2],
                        sources
                            .iter()
                            .flat_map(|w| w.biases_f32().into_owned())
                            .collect(),
                    )?,
                    64,
                    8,
                )?;
                let base = resident(&executor, &combined)?;
                let views = [
                    (0, 128),
                    (0, 64),
                    (64, 64),
                    (32, 96),
                    (0, 32),
                    (32, 32),
                    (64, 32),
                    (96, 32),
                ]
                .into_iter()
                .map(|(row, n)| Ok((view(&base, row, n)?, row)))
                .collect::<TestResult<Vec<_>>>()?;
                let aliases: Vec<_> = views.iter().map(|(w, row)| (w, *row)).collect();
                executor.prepare_qwen4_int8_dense_projection(
                    "linear_attn.in_proj_qkv",
                    &sources,
                    &aliases,
                )?;
                for (target, row) in &views {
                    let cache = executor
                        .na_int8_weights
                        .lock()
                        .map_err(|_| "poisoned int8 cache")?;
                    let registered = cache.dense_exact.get(&linear_key(target)?.0);
                    assert_eq!(registered.is_some(), selected == PrefillInt8::AllExactG64Dx);
                    if let Some(entry) = registered {
                        assert_eq!(entry.row, *row);
                        let MetalLinearWeightBuffers::AffineQuantized { packed, .. } = target
                        else {
                            return Err("expected affine view".into());
                        };
                        assert_eq!(entry._source.as_ptr(), packed.as_ptr());
                    }
                    drop(cache);
                    if selected == PrefillInt8::AllExactG64Dx {
                        let x: Vec<_> = (0..67 * 128)
                            .map(|i| 0.25 + (i % 13) as f32 / 64.0)
                            .collect();
                        check_view(&executor, &combined, target, *row, &x, 67)?;
                    }
                }
                assert_eq!(executor.qwen4_int8_extra_bytes()?, (0, 0));
                assert_eq!(executor.qwen4_int8_replacement_bytes()?, (0, 0));
                Ok(())
            })
        })?;
    }
    Ok(())
}

fn concatenate(sources: &[AffineQuantizedTensor]) -> TestResult<AffineQuantizedTensor> {
    let first = sources.first().ok_or("empty fixture")?;
    let k = first.shape()[1];
    let gs = first.group_size();
    let n = sources.iter().map(|w| w.shape()[0]).sum();
    Ok(AffineQuantizedTensor::new(
        &[n, k / 4],
        sources
            .iter()
            .flat_map(|w| w.packed_data().iter().copied())
            .collect(),
        Tensor::from_vec(
            vec![n, k / gs],
            sources
                .iter()
                .flat_map(|w| w.scales_f32().into_owned())
                .collect(),
        )?,
        Tensor::from_vec(
            vec![n, k / gs],
            sources
                .iter()
                .flat_map(|w| w.biases_f32().into_owned())
                .collect(),
        )?,
        gs,
        8,
    )?)
}

fn expanded(
    executor: &MetalExecutor,
    source: &AffineQuantizedTensor,
) -> TestResult<MetalLinearWeightBuffers> {
    Ok(MetalLinearWeightBuffers::Dense {
        rhs: executor.int8_upload(source.dequantize()?.data())?,
        rhs_bf16: None,
        out_dim: source.shape()[0],
        in_dim: source.shape()[1],
    })
}

#[test]
#[ignore = "dense-exact small copies, mixed aliases and wiring; GPU lock required"]
fn qwen4_int8_dense_exact_small_copy_bytes() -> TestResult {
    for gs in [64, 128] {
        with_mode(PrefillInt8::AllExactG64Dx, || -> TestResult {
            let executor = MetalExecutor::new()?;
            let k = 256;
            let sources = [64, 48, 32, 32]
                .into_iter()
                .enumerate()
                .map(|(i, n)| weight(n, k, 8, gs, i as u32 + 1))
                .collect::<Result<Vec<_>>>()?;
            let shared = weight(1, k, 8, gs, 5)?;
            let combined = concatenate(&sources)?;
            let qkv = resident(&executor, &sources[0])?;
            let z = resident(&executor, &sources[1])?;
            let b = expanded(&executor, &sources[2])?;
            let a = expanded(&executor, &sources[3])?;
            let shared_gate = expanded(&executor, &shared)?;
            let full = expanded(&executor, &combined)?;
            let zba = expanded(&executor, &concatenate(&sources[1..])?)?;
            let ba = expanded(&executor, &concatenate(&sources[2..])?)?;
            // Partial b/a rows also catch applying the logical row twice.
            let partial = MetalLinearWeightBuffers::Dense {
                rhs: executor.int8_upload(&combined.dequantize()?.data()[120 * k..165 * k])?,
                rhs_bf16: None,
                out_dim: 45,
                in_dim: k,
            };
            let aliases = [
                (&qkv, 0),
                (&z, 64),
                (&b, 112),
                (&a, 144),
                (&full, 0),
                (&zba, 64),
                (&ba, 112),
                (&partial, 120),
            ];
            executor.prepare_qwen4_int8_dense(&sources, &aliases)?;
            executor
                .prepare_qwen4_int8_dense(std::slice::from_ref(&shared), &[(&shared_gate, 0)])?;
            let expected_bytes = (32 + 32 + 1) * k * (gs + 4) / gs;
            assert_eq!(executor.qwen4_int8_extra_bytes()?, (0, expected_bytes));
            assert_eq!(executor.qwen4_int8_replacement_bytes()?, (0, 0));
            let cache = executor
                .na_int8_weights
                .lock()
                .map_err(|_| "poisoned int8 cache")?;
            let full_view = cache
                .dense_exact
                .get(&linear_key(&full)?.0)
                .ok_or("missing full view")?;
            assert_eq!(full_view.segments.len(), 4);
            let mut owned = std::collections::BTreeMap::new();
            for (index, (segment, source)) in full_view.segments.iter().zip(&sources).enumerate() {
                let MetalLinearWeightBuffers::AffineQuantized {
                    packed,
                    packed_offset,
                    scales,
                    scales_offset,
                    biases,
                    biases_offset,
                    ..
                } = segment
                else {
                    return Err("non-affine prefill segment".into());
                };
                assert_eq!(
                    read_shared::<u32>(packed, *packed_offset, source.packed_data().len())?,
                    source.packed_data()
                );
                assert_eq!(
                    read_shared::<u16>(scales, *scales_offset, source.scales_f32().len())?,
                    bf16_metadata(&source.scales_f32())?
                );
                assert_eq!(
                    read_shared::<u16>(biases, *biases_offset, source.biases_f32().len())?,
                    bf16_metadata(&source.biases_f32())?
                );
                if index < 2 {
                    let original = if index == 0 { &qkv } else { &z };
                    assert_eq!(linear_key(segment)?.0, linear_key(original)?.0);
                } else {
                    for buffer in [packed, scales, biases] {
                        owned.insert(buffer.as_ptr() as usize, buffer.length() as usize);
                    }
                }
            }
            let gate_view = cache
                .dense_exact
                .get(&linear_key(&shared_gate)?.0)
                .ok_or("missing gate view")?;
            for segment in &gate_view.segments {
                let MetalLinearWeightBuffers::AffineQuantized {
                    packed,
                    scales,
                    biases,
                    ..
                } = segment
                else {
                    return Err("non-affine gate copy".into());
                };
                for buffer in [packed, scales, biases] {
                    owned.insert(buffer.as_ptr() as usize, buffer.length() as usize);
                }
            }
            assert_eq!(owned.values().sum::<usize>(), expected_bytes);
            assert!(cache.dense.is_empty());
            drop(cache);
            let x: Vec<_> = (0..67 * k)
                .map(|i| 0.125 + (i % 19) as f32 / 64.0)
                .collect();
            with_prefill(|| -> TestResult {
                for (target, row) in aliases {
                    check_view(&executor, &combined, target, row, &x, 67)?;
                }
                check_view(&executor, &shared, &shared_gate, 0, &x, 67)
            })?;
            let names = [
                ("linear_attn.in_proj_qkv", 64),
                ("linear_attn.in_proj_z", 48),
                ("linear_attn.in_proj_b", 32),
                ("linear_attn.in_proj_a", 32),
            ];
            let input = executor.int8_upload(&x)?;
            let output = executor.int8_upload(&vec![0.0_f32; 67 * 176])?;
            let calls = wiring::capture(|| {
                wiring::register_dense(&names, &aliases)?;
                wiring::register_dense(&[("mlp.shared_expert_gate", 1)], &[(&shared_gate, 0)])?;
                with_prefill(|| {
                    run(&executor, |e| {
                        executor.encode_matmul_weight_buffers(
                            e, &input, 67, k, &full, &output, false,
                        )?;
                        executor.encode_matmul_weight_buffers(
                            e,
                            &input,
                            67,
                            k,
                            &shared_gate,
                            &output,
                            false,
                        )?;
                        Ok(())
                    })
                })
            })?;
            let captured: std::collections::BTreeSet<_> = calls
                .iter()
                .flat_map(|call| call.segments.iter().map(|segment| segment.name.as_str()))
                .collect();
            assert_eq!(
                captured,
                names
                    .iter()
                    .map(|(name, _)| *name)
                    .chain(["mlp.shared_expert_gate"])
                    .collect()
            );
            for call in &calls {
                for segment in &call.segments {
                    assert_eq!(
                        call.alias_row + segment.column,
                        segment.concat_row + segment.tensor_row
                    );
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "Metal registration and mixed-group dispatch; GPU/CPU lock required"]
fn qwen4_int8_dense_exact_mixed_group_aliases() -> TestResult {
    with_mode(PrefillInt8::AllExactG64Dx, || -> TestResult {
        let executor = MetalExecutor::new()?;
        let k = 256;
        let sources = [(64, 128), (48, 128), (32, 64), (32, 64)]
            .into_iter()
            .enumerate()
            .map(|(i, (n, gs))| weight(n, k, 8, gs, i as u32 + 1))
            .collect::<Result<Vec<_>>>()?;
        let qkv = resident(&executor, &sources[0])?;
        let z = resident(&executor, &sources[1])?;
        let b = expanded(&executor, &sources[2])?;
        let a = expanded(&executor, &sources[3])?;
        let mut floats = Vec::new();
        for source in &sources {
            floats.extend_from_slice(source.dequantize()?.data());
        }
        let full = MetalLinearWeightBuffers::Dense {
            rhs: executor.int8_upload(&floats)?,
            rhs_bf16: None,
            out_dim: 176,
            in_dim: k,
        };
        executor.prepare_qwen4_int8_dense(
            &sources,
            &[(&qkv, 0), (&z, 64), (&b, 112), (&a, 144), (&full, 0)],
        )?;
        let cache = executor
            .na_int8_weights
            .lock()
            .map_err(|_| "poisoned int8 cache")?;
        let view = cache
            .dense_exact
            .get(&linear_key(&full)?.0)
            .ok_or("missing full alias")?;
        let groups: Vec<_> = view
            .segments
            .iter()
            .map(|w| match w {
                MetalLinearWeightBuffers::AffineQuantized { group_size, .. } => *group_size,
                _ => 0,
            })
            .collect();
        assert_eq!(groups, [128, 128, 64, 64]);
        assert_eq!(cache.dense_bytes, 64 * k * (64 + 4) / 64);
        drop(cache);
        // The full alias must dispatch each segment with its own group kernel.
        let x: Vec<_> = (0..3 * k).map(|i| (i % 19) as f32 / 64.0).collect();
        let input = executor.int8_upload(&x)?;
        let output = executor.int8_upload(&vec![f32::NAN; 3 * 176])?;
        with_prefill(|| {
            run(&executor, |encoder| {
                executor
                    .encode_matmul_weight_buffers(encoder, &input, 3, k, &full, &output, false)?;
                Ok(())
            })
        })?;
        let actual = read_shared::<f32>(&output, 0, 3 * 176)?;
        let activations = cpu::g64::quantize(&x, 3, k)?;
        let mut column = 0;
        for source in &sources {
            let scales = bf16_metadata(&source.scales_f32())?;
            let biases = bf16_metadata(&source.biases_f32())?;
            let weights = cpu::dense_exact::Weights {
                packed: source.packed_data(),
                scales: &scales,
                biases: &biases,
                n: source.shape()[0],
                k,
                gs: source.group_size(),
            };
            let reference = cpu::dense_exact::reference(&weights, &activations, 3)?;
            for row in 0..3 {
                compare(
                    "mixed-group alias",
                    &actual[row * 176 + column..row * 176 + column + weights.n],
                    &reference.output[row * weights.n..(row + 1) * weights.n],
                );
            }
            column += weights.n;
        }
        Ok(())
    })
}
