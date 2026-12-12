//! S2 production-dispatch oracles. All GPU work is explicitly ignored.
use super::*;
use crate::metal_backend::na_int8 as cpu;
use crate::runtime_flags::qwen4_int8::with_mode;

type TestResult<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn run(
    executor: &MetalExecutor,
    encode: impl FnOnce(&ComputeCommandEncoderRef) -> Result<()>,
) -> Result<()> {
    let _barriers = install_dispatch_barrier_scope();
    let queue = executor.device.new_command_queue();
    let cb = queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    encode(guard.encoder())?;
    guard.end();
    commit_and_wait(cb)
}

fn download<T: bytemuck::Pod + Default>(
    executor: &MetalExecutor,
    source: &BufferRef,
    len: usize,
) -> Result<Vec<T>> {
    let target = executor.int8_upload(&vec![T::default(); len])?;
    let queue = executor.device.new_command_queue();
    let cb = queue.new_command_buffer();
    let blit = cb.new_blit_command_encoder();
    blit.copy_from_buffer(
        source,
        0,
        &target,
        0,
        (len * std::mem::size_of::<T>()) as u64,
    );
    blit.end_encoding();
    commit_and_wait(cb)?;
    read_shared(&target, 0, len)
}

fn weight(n: usize, k: usize, bits: usize, gs: usize, seed: u32) -> Result<AffineQuantizedTensor> {
    let packed = (0..n * k / (32 / bits))
        .map(|i| (i as u32 + seed).wrapping_mul(0x9e3779b9))
        .collect();
    let scales = (0..n * k / gs)
        .map(|g| match (g + seed as usize) % 5 {
            0 => 0.0,
            1 => -0.00006103515625,
            _ => 0.0001220703125,
        })
        .collect();
    AffineQuantizedTensor::new(
        &[n, k / (32 / bits)],
        packed,
        Tensor::from_vec(vec![n, k / gs], scales)?,
        Tensor::from_vec(vec![n, k / gs], vec![0.0625; n * k / gs])?,
        gs,
        bits,
    )
}

fn original(w: &AffineQuantizedTensor) -> Vec<f64> {
    let [n, k] = [w.shape()[0], w.shape()[1]];
    let (ss, bb) = (w.scales_f32(), w.biases_f32());
    (0..n * k)
        .map(|i| {
            f64::from(cpu::code(w.packed_data(), i, w.bits())) * f64::from(ss[i / w.group_size()])
                + f64::from(bb[i / w.group_size()])
        })
        .collect()
}

fn compare(label: &str, actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (f64::from(a) - b).abs() <= 1e-6 * b.abs().max(1e-20),
            "{label}[{i}]: {a} vs {b}"
        );
    }
}

fn report(label: &str, actual: &[f32], reference: &[f64]) {
    let max = actual
        .iter()
        .zip(reference)
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0_f64, f64::max);
    let norm = reference.iter().map(|b| b.abs()).fold(0.0_f64, f64::max);
    eprintln!(
        "S2_ORIGINAL_ERROR,{label},max_abs={max:.9e},relative={:.9e}",
        max / norm.max(1e-30)
    );
}

fn dense_stage(
    executor: &MetalExecutor,
    x: &[f32],
    m: usize,
    source: AffineQuantizedTensor,
    label: &str,
) -> TestResult<Vec<f32>> {
    let (n, k, gs) = (source.shape()[0], source.shape()[1], source.group_size());
    let converted = convert_u8_to_w8a8(
        source.packed_data(),
        &source.scales_f32(),
        &source.biases_f32(),
        n,
        k,
        gs,
    )?;
    let q = cpu::quantize_activations(x, m, k)?;
    let integer = cpu::reference_integer_gemm(&q.values, &converted.values, m, n, k)?;
    let expected: Vec<_> = integer
        .iter()
        .enumerate()
        .map(|(i, &a)| a as f64 * f64::from(q.scales[i / n]) * f64::from(converted.scales[i % n]))
        .collect();
    let (reference, _) = cpu::reference_f64_gemm(x, &original(&source), m, n, k)?;
    let target = executor.resolve_linear_weight_buffers(
        &LinearWeight::AffineQuantized(source.clone()),
        "int8_s2_dense",
    )?;
    executor.prepare_qwen4_int8_dense(&[source], &[(&target, 0)])?;
    let input = executor.int8_upload(x)?;
    let output = executor.int8_upload(&vec![0.0_f32; m * n])?;
    let core = executor.int8_upload(&vec![0_i32; m * n])?;
    run(executor, |e| {
        executor.encode_matmul_weight_buffers(e, &input, m, k, &target, &output, false)?;
        // Reuse the production quantized activations and bindings to inspect
        // the integer core, without replacing the float output or epilogue.
        let pso = executor.na_int8_pipeline("gemm_nax_w8a8_core")?;
        e.set_compute_pipeline_state(&pso);
        e.set_buffer(6, Some(&core), 0);
        e.dispatch_thread_groups(
            MTLSize::new(n.div_ceil(128) as u64, m.div_ceil(64) as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier(e);
        Ok(())
    })?;
    let got_core = read_shared::<i32>(&core, 0, m * n)?;
    assert!(
        got_core
            .iter()
            .zip(&integer)
            .all(|(&a, &b)| i64::from(a) == b),
        "{label}: integer core"
    );
    let got = read_shared::<f32>(&output, 0, m * n)?;
    compare(label, &got, &expected);
    report(label, &got, &reference);
    Ok(got)
}

#[test]
#[ignore = "S2 dense layer oracle; GPU/CPU lock required"]
fn qwen4_int8_dense_layer_reference() -> TestResult {
    with_mode(PrefillInt8::Dense, || {
        with_prefill(|| {
            let executor = MetalExecutor::new()?;
            let (m, k, n) = (67, 128, 136);
            let x: Vec<_> = (0..m * k).map(|i| 0.125 + (i % 17) as f32 / 64.0).collect();
            // Ragged output channels cover the indexer/small projection masks.
            dense_stage(&executor, &x, m, weight(n, k, 8, 64, 3)?, "dense-gs64")?;
            dense_stage(
                &executor,
                &x,
                m,
                weight(1, k, 8, 64, 5)?,
                "shared-scalar-gate",
            )?;
            dense_stage(&executor, &x, m, weight(32, k, 8, 64, 9)?, "deltanet-a-b")?;
            // Shared expert layer: gs128 gate/up, existing SwiGLU, gs128 down.
            let gate = dense_stage(&executor, &x, m, weight(k, k, 8, 128, 7)?, "shared-gate")?;
            let up = dense_stage(&executor, &x, m, weight(k, k, 8, 128, 11)?, "shared-up")?;
            let gb = executor.int8_upload(&gate)?;
            let ub = executor.int8_upload(&up)?;
            let hb = executor.int8_upload(&vec![0.0_f32; m * k])?;
            run(&executor, |e| {
                executor.encode_swiglu(e, &mut Vec::new(), &gb, &ub, &hb, m * k)
            })?;
            let hidden = read_shared::<f32>(&hb, 0, m * k)?;
            let expected: Vec<_> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| f64::from(g) / (1.0 + (-f64::from(g)).exp()) * f64::from(u))
                .collect();
            compare("shared-swiglu", &hidden, &expected);
            dense_stage(
                &executor,
                &hidden,
                m,
                weight(k, k, 8, 128, 19)?,
                "shared-down",
            )?;
            Ok(())
        })
    })
}

fn stack(
    executor: &MetalExecutor,
    sources: &[AffineQuantizedTensor],
) -> Result<StackedAffineBuffers> {
    let first = sources
        .first()
        .ok_or_else(|| InferError::Dimension("empty test stack".into()))?;
    let (n, k) = (first.shape()[0], first.shape()[1]);
    let mut packed = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    for w in sources {
        packed.extend_from_slice(w.packed_data());
        scales.extend(w.scales_f32().iter().map(|s| (s.to_bits() >> 16) as u16));
        biases.extend(w.biases_f32().iter().map(|s| (s.to_bits() >> 16) as u16));
    }
    Ok(StackedAffineBuffers {
        packed: executor.int8_upload(&packed)?,
        packed_offset: 0,
        scales: executor.int8_upload(&scales)?,
        scales_offset: 0,
        biases: executor.int8_upload(&biases)?,
        biases_offset: 0,
        experts: sources.len(),
        out_dim: n,
        in_dim: k,
        packed_cols: k / 8,
        group_size: 64,
        bits: 4,
        groups: k / 64,
    })
}

fn w4_oracle(
    source: &AffineQuantizedTensor,
    x: &[f32],
    m: usize,
) -> TestResult<(Vec<i64>, Vec<f64>)> {
    let (n, k) = (source.shape()[0], source.shape()[1]);
    let ss: Vec<_> = source
        .scales_f32()
        .iter()
        .map(|s| (s.to_bits() >> 16) as u16)
        .collect();
    let bb: Vec<_> = source
        .biases_f32()
        .iter()
        .map(|s| (s.to_bits() >> 16) as u16)
        .collect();
    let w = convert_u4_gs64_to_w4a8(source.packed_data(), &ss, &bb, n, k)?;
    let a = cpu::quantize_activations(x, m, k)?;
    let integers: Vec<_> = (0..n * k).map(|i| w.integer(i / k, i % k)).collect();
    let core = cpu::reference_integer_gemm(&a.values, &integers, m, n, k)?;
    let out = core
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let (r, c) = (i / n, i % n);
            let bias: f64 = (0..k / 64)
                .map(|g| {
                    let idx = c * (k / 64) + g;
                    (f64::from(cpu::bf16(bb[idx]))
                        - f64::from(w.scales[c]) * f64::from(cpu::w4_zero(w.k[idx])))
                        * f64::from(a.sums[r * (k / 64) + g])
                })
                .sum();
            v as f64 * f64::from(a.scales[r]) * f64::from(w.scales[c]) + bias
        })
        .collect();
    Ok((core, out))
}

#[test]
#[ignore = "S2 routed layer oracle; GPU/CPU lock required"]
fn qwen4_int8_moe_layer_reference() -> TestResult {
    with_mode(PrefillInt8::Moe, || {
        with_prefill(|| {
            let executor = MetalExecutor::new()?;
            let (m, k, experts, top_k) = (67, 128, 3, 2);
            let mut sources = Vec::new();
            for seed in [3, 7, 11] {
                sources.push(
                    (0..experts)
                        .map(|e| weight(k, k, 4, 64, seed + e as u32))
                        .collect::<Result<Vec<_>>>()?,
                );
            }
            let dummy = MetalLinearWeightBuffers::Dense {
                rhs: executor.int8_upload(&vec![0.0_f32; k])?,
                rhs_bf16: None,
                out_dim: 1,
                in_dim: k,
            };
            let weights = MetalMoeSharedWeights {
                router: dummy.clone(),
                stacked: StackedMoeBuffers {
                    gate: stack(&executor, &sources[0])?,
                    up: stack(&executor, &sources[1])?,
                    down: stack(&executor, &sources[2])?,
                },
                shared_gate: dummy.clone(),
                shared_gate_proj: dummy.clone(),
                shared_up_proj: dummy.clone(),
                shared_down_proj: dummy,
            };
            executor.prepare_qwen4_int8_moe(&weights)?;
            let x: Vec<_> = (0..m * k).map(|i| 0.125 + (i % 17) as f32 / 64.0).collect();
            let input = executor.int8_upload(&x)?;
            // Experts 0 and 1 cross a 64-row tile boundary; expert 2 is empty.
            let indices: Vec<_> = (0..m * top_k).map(|i| (i % 2) as u32).collect();
            let index = executor.int8_upload(&indices)?;
            let output = executor.int8_upload(&vec![0.0_f32; m * top_k * k])?;
            run(&executor, |e| {
                executor.encode_qwen4_int8_routed(
                    e,
                    &mut Vec::new(),
                    &input,
                    &index,
                    &output,
                    m,
                    top_k,
                    &weights,
                )
            })?;
            let actual = read_shared::<f32>(&output, 0, m * top_k * k)?;
            let production_m = ((m * top_k).div_ceil(64) + experts) * 64;
            let production_perm = download::<u32>(
                &executor,
                &*executor.private_u32_buffer(production_m, "int8_route_perm")?,
                production_m,
            )?;
            let production_hidden = download::<f32>(
                &executor,
                &*executor.private_f32_buffer(production_m * k, "int8_expert_hidden")?,
                production_m * k,
            )?;
            let production_gate = download::<f32>(
                &executor,
                &*executor.private_f32_buffer(production_m * k, "int8_expert_gate")?,
                production_m * k,
            )?;
            let production_up = download::<f32>(
                &executor,
                &*executor.private_f32_buffer(production_m * k, "int8_expert_up")?,
                production_m * k,
            )?;
            for (row, &slot) in production_perm
                .iter()
                .enumerate()
                .filter(|(_, slot)| **slot != u32::MAX)
            {
                let expert = indices[slot as usize] as usize;
                let token = slot as usize / top_k;
                let (_, g) = w4_oracle(&sources[0][expert], &x[token * k..(token + 1) * k], 1)?;
                let (_, u) = w4_oracle(&sources[1][expert], &x[token * k..(token + 1) * k], 1)?;
                compare(
                    "production-routed-gate",
                    &production_gate[row * k..(row + 1) * k],
                    &g,
                );
                compare(
                    "production-routed-up",
                    &production_up[row * k..(row + 1) * k],
                    &u,
                );
                let expected_hidden: Vec<_> = production_gate[row * k..(row + 1) * k]
                    .iter()
                    .zip(&production_up[row * k..(row + 1) * k])
                    .map(|(&g, &u)| f64::from(g) / (1.0 + (-f64::from(g)).exp()) * f64::from(u))
                    .collect();
                compare(
                    "production-routed-swiglu",
                    &production_hidden[row * k..(row + 1) * k],
                    &expected_hidden,
                );
            }
            // Inspect every grouped projection independently with an explicit
            // perm: padded rows, reverse token order, empty tiles, and scatter.
            let padded = 320;
            let mut perm = vec![u32::MAX; padded];
            for expert in 0..2 {
                for r in 0..m {
                    perm[expert * 128 + r] = ((m - 1 - r) * top_k + expert) as u32;
                }
            }
            let pb = executor.int8_upload(&perm)?;
            let tb = executor.int8_upload(&[0_u32, 0, 1, 1, u32::MAX])?;
            let mut hidden = vec![0.0_f32; padded * k];
            let mut expected_layer = vec![0.0_f64; m * top_k * k];
            let mut original_layer = vec![0.0_f64; m * top_k * k];
            for expert in 0..2 {
                let (_, gate) = w4_oracle(&sources[0][expert], &x, m)?;
                let (_, up) = w4_oracle(&sources[1][expert], &x, m)?;
                let h: Vec<_> = gate
                    .iter()
                    .zip(&up)
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp()) * u) as f32)
                    .collect();

                let (g0, _) = cpu::reference_f64_gemm(&x, &original(&sources[0][expert]), m, k, k)?;
                let (u0, _) = cpu::reference_f64_gemm(&x, &original(&sources[1][expert]), m, k, k)?;
                let h0: Vec<_> = g0
                    .iter()
                    .zip(&u0)
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp()) * u) as f32)
                    .collect();
                let (d0, _) =
                    cpu::reference_f64_gemm(&h0, &original(&sources[2][expert]), m, k, k)?;
                for r in 0..m {
                    hidden[(expert * 128 + r) * k..(expert * 128 + r + 1) * k]
                        .copy_from_slice(&h[(m - 1 - r) * k..(m - r) * k]);
                    let slot = r * top_k + expert;

                    original_layer[slot * k..(slot + 1) * k]
                        .copy_from_slice(&d0[r * k..(r + 1) * k]);
                }
            }
            for (row, &slot) in production_perm
                .iter()
                .enumerate()
                .filter(|(_, slot)| **slot != u32::MAX)
            {
                let expert = indices[slot as usize] as usize;
                let (_, expected) = w4_oracle(
                    &sources[2][expert],
                    &production_hidden[row * k..(row + 1) * k],
                    1,
                )?;
                expected_layer[slot as usize * k..(slot as usize + 1) * k]
                    .copy_from_slice(&expected);
            }
            report("routed-layer", &actual, &original_layer);
            // Nonlinear rounding is tested separately below. The staged oracle
            // uses the same quantized projection inputs as each GPU dispatch.
            compare("routed-layer", &actual, &expected_layer);
            let scores: Vec<_> = (0..m * top_k)
                .map(|i| if i % 2 == 0 { 0.25_f32 } else { 0.75 })
                .collect();
            let scores_buffer = executor.int8_upload(&scores)?;
            let residual = executor.int8_upload(&vec![0.125_f32; m * k])?;
            let combined = executor.int8_upload(&vec![0.0_f32; m * k])?;
            run(&executor, |e| {
                executor.encode_weighted_sum_add_grouped_topk_shared(
                    e,
                    &output,
                    &scores_buffer,
                    &residual,
                    None,
                    &combined,
                    m,
                    top_k,
                    k,
                )
            })?;
            let expected_combined: Vec<_> = (0..m * k)
                .map(|i| {
                    0.125
                        + (0..top_k)
                            .map(|slot| {
                                f64::from(actual[((i / k) * top_k + slot) * k + i % k])
                                    * f64::from(scores[(i / k) * top_k + slot])
                            })
                            .sum::<f64>()
                })
                .collect();
            compare(
                "routed-residual-combine",
                &read_shared::<f32>(&combined, 0, m * k)?,
                &expected_combined,
            );
            for (stage, w) in [
                &weights.stacked.gate,
                &weights.stacked.up,
                &weights.stacked.down,
            ]
            .into_iter()
            .enumerate()
            {
                let down = stage == 2;
                let hb = executor.int8_upload(&hidden)?;
                let rows_out = if down { m * top_k } else { padded };
                let result = executor.int8_upload(&vec![0.0_f32; rows_out * k])?;
                let core = executor.int8_upload(&vec![0_i32; rows_out * k])?;
                run(&executor, |e| {
                    let a = executor.int8_activations(
                        e,
                        if down { &hb } else { &input },
                        padded,
                        k,
                        Some((&pb, top_k, down)),
                    )?;
                    executor.int8_grouped(e, &a, w, &result, &tb, &pb, padded, down)?;
                    let name = if down {
                        "gemm_nax_w4a8_grouped_scatter_core"
                    } else {
                        "gemm_nax_w4a8_grouped_core"
                    };
                    let pso = executor.na_int8_pipeline(name)?;
                    e.set_compute_pipeline_state(&pso);
                    e.set_buffer(9, Some(&core), 0);
                    e.dispatch_thread_groups(
                        MTLSize::new(k.div_ceil(128) as u64, (padded / 64) as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    post_dispatch_barrier(e);
                    Ok(())
                })?;
                let got = read_shared::<f32>(&result, 0, rows_out * k)?;
                let integers = read_shared::<i32>(&core, 0, rows_out * k)?;
                for (row, &slot) in perm
                    .iter()
                    .enumerate()
                    .filter(|(_, slot)| **slot != u32::MAX)
                {
                    let expert = row / 128;
                    let inp = if down {
                        &hidden[row * k..(row + 1) * k]
                    } else {
                        &x[(slot as usize / top_k) * k..(slot as usize / top_k + 1) * k]
                    };
                    let (ci, cf) = w4_oracle(&sources[stage][expert], inp, 1)?;
                    let out_row = if down { slot as usize } else { row };
                    assert!(
                        integers[out_row * k..(out_row + 1) * k]
                            .iter()
                            .zip(ci)
                            .all(|(&a, b)| i64::from(a) == b),
                        "routed stage {stage}, row {row}: integer core"
                    );
                    compare("routed-epilogue", &got[out_row * k..(out_row + 1) * k], &cf);
                    let (original, _) =
                        cpu::reference_f64_gemm(inp, &original(&sources[stage][expert]), 1, k, k)?;
                    if row == 0 {
                        report(
                            "routed-projection",
                            &got[out_row * k..(out_row + 1) * k],
                            &original,
                        );
                    }
                }
            }
            Ok(())
        })
    })
}

#[test]
fn qwen4_int8_scope_is_restored() {
    assert!(!dense_enabled() && !moe_enabled());
    with_mode(PrefillInt8::All, || {
        assert!(!dense_enabled() && !moe_enabled());
        with_prefill(|| {
            assert!(dense_enabled() && moe_enabled());
        });
        assert!(!dense_enabled() && !moe_enabled());
    });
}

#[test]
#[ignore = "S2 flag-off identity; GPU lock required"]
fn qwen4_int8_off_matches_original() -> TestResult {
    with_mode(PrefillInt8::Off, || {
        let executor = MetalExecutor::new()?;
        let (m, k, n) = (35, 128, 128);
        let source = weight(n, k, 8, 64, 3)?;
        let target = executor.resolve_linear_weight_buffers(
            &LinearWeight::AffineQuantized(source.clone()),
            "int8_off_identity",
        )?;
        let before = executor.device.current_allocated_size();
        executor.prepare_qwen4_int8_dense(&[source], &[(&target, 0)])?;
        assert_eq!(
            executor.device.current_allocated_size(),
            before,
            "off must not allocate a weight copy"
        );
        assert_eq!(executor.qwen4_int8_extra_bytes()?, (0, 0));
        let input = executor.int8_upload(
            &(0..m * k)
                .map(|i| (i % 23) as f32 / 32.0 - 0.25)
                .collect::<Vec<_>>(),
        )?;
        let baseline = executor.int8_upload(&vec![0.0_f32; m * n])?;
        let off = executor.int8_upload(&vec![0.0_f32; m * n])?;
        with_row_exact_matmuls(|| -> Result<()> {
            run(&executor, |e| {
                executor
                    .encode_matmul_weight_buffers(e, &input, m, k, &target, &baseline, false)
                    .map(|_| ())
            })?;
            with_prefill(|| {
                run(&executor, |e| {
                    executor
                        .encode_matmul_weight_buffers(e, &input, m, k, &target, &off, false)
                        .map(|_| ())
                })
            })
        })?;
        assert_eq!(
            read_shared::<u32>(&baseline, 0, m * n)?,
            read_shared::<u32>(&off, 0, m * n)?
        );
        assert!(executor
            .na_int8_library
            .lock()
            .map_err(|_| "poisoned int8 library")?
            .is_none());
        Ok(())
    })
}
