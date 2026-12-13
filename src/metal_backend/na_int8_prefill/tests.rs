//! S2 production-dispatch oracles. All GPU work is explicitly ignored.
use super::*;
use crate::metal_backend::na_int8 as cpu;
use crate::runtime_flags::qwen4_int8::with_mode;

mod dense_exact;
mod routed_padding;
mod sink;

type TestResult<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

/// A fixed signed int8 oracle with both bf16-representable and full-f32
/// activation rows. The positive f32 row checks that decode does not round
/// activations to bf16; the signed row exercises cancellation and zero sums.
fn replacement_source(n: usize, k: usize, gs: usize) -> Result<AffineQuantizedTensor> {
    let mut seed = 0x341ab713_u32;
    let packed = (0..n * k / 4)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        })
        .collect();
    let mut scales = Vec::with_capacity(n * k / gs);
    let mut biases = Vec::with_capacity(n * k / gs);
    for row in 0..n {
        let sign = if row % 2 == 0 { 1.0 } else { -1.0 };
        let gain = if row == 0 { 0.0 } else { (1 + row % 7) as f32 };
        scales.extend(std::iter::repeat_n(sign * gain / 128.0, k / gs));
        biases.extend(std::iter::repeat_n(-sign * gain / 4.0, k / gs));
    }
    AffineQuantizedTensor::new(
        &[n, k / 4],
        packed,
        Tensor::from_vec(vec![n, k / gs], scales)?,
        Tensor::from_vec(vec![n, k / gs], biases)?,
        gs,
        8,
    )
}

#[test]
#[ignore = "W8A16 real-shape decode oracle; GPU/CPU lock required"]
fn qwen4_dense_replace_w8a16_reference() -> TestResult {
    with_mode(PrefillInt8::DenseReplace, || {
        let executor = MetalExecutor::new()?;
        // (input, output): DeltaNet qkv, out_proj, z. Exercise both source
        // group sizes: decode consumes the same per-channel int8 layout.
        for (k, n, gs) in [(2048, 8192, 64), (4096, 2048, 128), (2048, 4096, 64)] {
            let source = replacement_source(n, k, gs)?;
            let converted = convert_u8_to_w8a8(
                source.packed_data(),
                &source.scales_f32(),
                &source.biases_f32(),
                n,
                k,
                gs,
            )?;
            let target = executor.replace_qwen4_dense_u8(&source)?;
            drop(source);
            let mut seed = 0xf817ac31_u32;
            let mut x = Vec::with_capacity(3 * k);
            for _ in 0..k {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                x.push(((seed >> 24) as i32 - 128) as f32 / 128.0);
            }
            x.extend((0..k).map(|i| 0.312_345_6 + (i % 31) as f32 * 0.012_345_67));
            x.extend(std::iter::repeat_n(0.0, k));
            let input = executor.int8_upload(&x)?;
            let output = executor.int8_upload(&vec![f32::NAN; 3 * n + 8])?;
            run(&executor, |e| {
                executor.encode_matmul_weight_buffers(e, &input, 3, k, &target, &output, true)?;
                Ok(())
            })?;
            let actual = read_shared::<f32>(&output, 0, 3 * n + 8)?;
            assert!(actual[3 * n..].iter().all(|v| v.is_nan()), "row overrun");
            let mut max_rel = 0.0_f64;
            for row in 0..3 {
                for col in 0..n {
                    // This is the converted-weight oracle, never the original
                    // affine weights. Activation inputs are identical to Metal.
                    let dot: f64 = (0..k)
                        .map(|j| {
                            f64::from(converted.values[col * k + j]) * f64::from(x[row * k + j])
                        })
                        .sum();
                    let reference = dot * f64::from(converted.scales[col]);
                    let got = f64::from(actual[row * n + col]);
                    assert!(
                        got.is_finite(),
                        "nonfinite {k}->{n}, row {row}, channel {col}"
                    );
                    let error = (got - reference).abs();
                    let relative = if reference == 0.0 {
                        error
                    } else {
                        error / reference.abs()
                    };
                    if reference == 0.0 {
                        assert_eq!(error, 0.0);
                    }
                    max_rel = max_rel.max(relative);
                    assert!(relative <= 1e-5,
                        "{k}->{n}, row {row}, channel {col}: {got} vs {reference}, relative={relative}");
                }
                // Small-row verification must use the same arithmetic as step.
                let solo_x = executor.int8_upload(&x[row * k..(row + 1) * k])?;
                let solo_y = executor.int8_upload(&vec![0.0_f32; n])?;
                run(&executor, |e| {
                    executor
                        .encode_matmul_weight_buffers(e, &solo_x, 1, k, &target, &solo_y, true)?;
                    Ok(())
                })?;
                assert_eq!(
                    read_shared::<u32>(&solo_y, 0, n)?,
                    actual[row * n..(row + 1) * n]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
            eprintln!("W8A16_REFERENCE,K={k},N={n},max_rel={max_rel:.9e}");
        }
        Ok(())
    })
}

#[test]
#[ignore = "Dense replacement ownership and W8A8 dispatch; GPU lock required"]
fn qwen4_dense_replace_storage_and_prefill() -> TestResult {
    with_mode(PrefillInt8::DenseReplace, || {
        let executor = MetalExecutor::new()?;
        let (m, n, k, gs) = (3, 17, 128, 64);
        let source = replacement_source(n, k, gs)?;
        let converted = convert_u8_to_w8a8(
            source.packed_data(),
            &source.scales_f32(),
            &source.biases_f32(),
            n,
            k,
            gs,
        )?;
        let before_weights = executor
            .weight_buffers
            .lock()
            .map_err(|_| "weight cache poisoned")?
            .len();
        let before_concat = executor
            .concat_buffers
            .lock()
            .map_err(|_| "concat cache poisoned")?
            .len();
        let target = executor.replace_qwen4_dense_u8(&source)?;
        drop(source);
        let MetalLinearWeightBuffers::Int8 { values, scales, .. } = &target else {
            return Err("dense-replace kept the original layout".into());
        };
        assert_eq!(values.length(), (n * k) as u64);
        assert_eq!(scales.length(), (n * 4) as u64);
        assert_eq!(read_shared::<i8>(values, 0, n * k)?, converted.values);
        assert_eq!(read_shared::<f32>(scales, 0, n)?, converted.scales);
        assert_eq!(
            executor
                .weight_buffers
                .lock()
                .map_err(|_| "weight cache poisoned")?
                .len(),
            before_weights
        );
        assert_eq!(
            executor
                .concat_buffers
                .lock()
                .map_err(|_| "concat cache poisoned")?
                .len(),
            before_concat
        );
        assert!(executor
            .na_int8_weights
            .lock()
            .map_err(|_| "int8 cache poisoned")?
            .dense
            .is_empty());
        let (dropped, added) = executor.qwen4_int8_replacement_bytes()?;
        assert_eq!((dropped, added), (n * k + n * k / gs * 4, n * k + n * 4));
        assert!(added < dropped);
        assert!(!executor.can_fuse_shared_gate_up_buffers(&target, &target));
        let x: Vec<_> = (0..m * k).map(|i| (i % 71) as f32 / 64.0 - 0.5).collect();
        let q = cpu::quantize_activations(&x, m, k)?;
        let core = cpu::reference_integer_gemm(&q.values, &converted.values, m, n, k)?;
        let reference: Vec<_> = core
            .iter()
            .enumerate()
            .map(|(i, v)| {
                *v as f64 * f64::from(q.scales[i / n]) * f64::from(converted.scales[i % n])
            })
            .collect();
        let input = executor.int8_upload(&x)?;
        let output = executor.int8_upload(&vec![f32::NAN; m * n + 8])?;
        // Ragged output channels exercise the GEMV's final SIMD-group mask.
        run(&executor, |e| {
            executor.encode_matmul_weight_buffers(e, &input, m, k, &target, &output, true)?;
            assert!(!executor.encode_qmv_plus_shared_gate_fast_buffers(
                e, &input, &target, &target, &output, &output, k,
            )?);
            assert!(!executor.encode_gate_up_swiglu_shared_gate_fast_buffers(
                e, &input, &target, &target, &target, &output, &output, k,
            )?);
            Ok(())
        })?;
        let decode_reference: Vec<_> = (0..m * n)
            .map(|i| {
                let dot: f64 = (0..k)
                    .map(|j| {
                        f64::from(converted.values[(i % n) * k + j]) * f64::from(x[(i / n) * k + j])
                    })
                    .sum();
                dot * f64::from(converted.scales[i % n])
            })
            .collect();
        let decode = read_shared::<f32>(&output, 0, m * n + 8)?;
        compare(
            "replacement-W8A16-ragged",
            &decode[..m * n],
            &decode_reference,
        );
        assert!(decode[m * n..].iter().all(|v| v.is_nan()));
        with_prefill(|| {
            run(&executor, |e| {
                executor.encode_matmul_weight_buffers(e, &input, m, k, &target, &output, true)?;
                Ok(())
            })
        })?;
        let actual = read_shared::<f32>(&output, 0, m * n + 8)?;
        compare("replacement-W8A8", &actual[..m * n], &reference);
        assert!(actual[m * n..].iter().all(|v| v.is_nan()));
        // Bad dimensions must fail before encoding an out-of-range kernel.
        run(&executor, |e| {
            assert!(matches!(
                executor.encode_matmul_weight_buffers(e, &input, m, k / 2, &target, &output, true,),
                Err(InferError::Dimension(_))
            ));
            Ok(())
        })?;
        assert!(matches!(
            executor.replace_qwen4_dense_u8(&weight(1, 128, 4, 64, 3)?),
            Err(InferError::Config(_))
        ));
        Ok(())
    })
}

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

pub(super) fn weight(
    n: usize,
    k: usize,
    bits: usize,
    gs: usize,
    seed: u32,
) -> Result<AffineQuantizedTensor> {
    let packed = (0..n * k / (32 / bits))
        .map(|i| (i as u32 + seed).wrapping_mul(0x9e3779b9))
        .collect();
    let scales = (0..n * k / gs)
        .map(|g| match (g + seed as usize) % 5 {
            0 => 0.0,
            1 => -6.103_515_6e-5,
            _ => 1.220_703_1e-4,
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
    let g64 = mode().activation_g64();
    let (integer, expected) = if g64 {
        let a = cpu::g64::quantize(x, m, k)?;
        let r = cpu::g64::dense_reference(&converted, &a, m)?;
        (r.core, r.output)
    } else {
        let q = cpu::quantize_activations(x, m, k)?;
        let integer = cpu::reference_integer_gemm(&q.values, &converted.values, m, n, k)?;
        let expected = integer
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                a as f64 * f64::from(q.scales[i / n]) * f64::from(converted.scales[i % n])
            })
            .collect();
        (integer, expected)
    };
    let (reference, _) = cpu::reference_f64_gemm(x, &original(&source), m, n, k)?;
    let target = executor.resolve_linear_weight_buffers(
        &LinearWeight::AffineQuantized(source.clone()),
        "int8_s2_dense",
    )?;
    executor.prepare_qwen4_int8_dense(&[source], &[(&target, 0)])?;
    let input = executor.int8_upload(x)?;
    let output = executor.int8_upload(&vec![f32::NAN; m * n + 8])?;
    let core = executor.int8_upload(&vec![i32::MIN; integer.len() + 8])?;
    run(executor, |e| {
        executor.encode_matmul_weight_buffers(e, &input, m, k, &target, &output, false)?;
        // Reuse the production quantized activations and bindings to inspect
        // the integer core, without replacing the float output or epilogue.
        let pso = executor.na_int8_pipeline(if g64 {
            "gemm_nax_w8a8_g64_core"
        } else {
            "gemm_nax_w8a8_core"
        })?;
        e.set_compute_pipeline_state(&pso);
        e.set_buffer(6, Some(&core), 0);
        e.dispatch_thread_groups(
            MTLSize::new(n.div_ceil(128) as u64, m.div_ceil(64) as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier(e);
        Ok(())
    })?;
    let got_core = read_shared::<i32>(&core, 0, integer.len() + 8)?;
    assert!(got_core[integer.len()..].iter().all(|&v| v == i32::MIN));
    assert!(
        got_core
            .iter()
            .zip(&integer)
            .all(|(&a, &b)| i64::from(a) == b),
        "{label}: integer core"
    );
    let all = read_shared::<f32>(&output, 0, m * n + 8)?;
    assert!(all[m * n..].iter().all(|v| v.is_nan()));
    let got = all[..m * n].to_vec();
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

fn moe_weight(n: usize, k: usize, seed: u32, exact: bool) -> Result<AffineQuantizedTensor> {
    if !exact {
        return weight(n, k, 4, 64, seed);
    }
    let packed = (0..n * k / 8)
        .map(|i| (i as u32 + seed).wrapping_mul(0x9e3779b9))
        .collect();
    let scales = (0..n * k / 64)
        .map(|g| cpu::bf16([0, 0x8000, 0xb8a3, 0x3987, 0xb92d, 0x39c1][(g + seed as usize) % 6]))
        .collect();
    AffineQuantizedTensor::new(
        &[n, k / 8],
        packed,
        Tensor::from_vec(vec![n, k / 64], scales)?,
        Tensor::from_vec(vec![n, k / 64], vec![0.0625; n * k / 64])?,
        64,
        4,
    )
}

fn moe_oracle(
    source: &AffineQuantizedTensor,
    x: &[f32],
    m: usize,
) -> TestResult<(Vec<i64>, Vec<f64>)> {
    if !mode().moe_exact() {
        return w4_oracle(source, x, m);
    }
    let scales: Vec<_> = source
        .scales_f32()
        .iter()
        .map(|s| (s.to_bits() >> 16) as u16)
        .collect();
    let biases: Vec<_> = source
        .biases_f32()
        .iter()
        .map(|s| (s.to_bits() >> 16) as u16)
        .collect();
    let w = cpu::exact::Weights {
        packed: source.packed_data(),
        scales: &scales,
        biases: &biases,
        n: source.shape()[0],
        k: source.shape()[1],
    };
    if mode().activation_g64() {
        let a = cpu::g64::quantize(x, m, w.k)?;
        let reference = cpu::g64::moe_reference(&w, &a, m)?;
        assert_eq!(w.weight_error(), 0.0, "original MLX weight identity");
        return Ok((reference.core, reference.output));
    }
    let a = cpu::quantize_activations(x, m, w.k)?;
    let reference = w.reference(&a, m)?;
    let dequantized = w.dequantized_reference(&a, m)?;
    assert_eq!(w.weight_error(), 0.0, "original MLX weight identity");
    for (&formula, &direct) in reference.output.iter().zip(&dequantized) {
        assert!(
            (formula - direct).abs() <= 1e-12 * direct.abs().max(1e-30),
            "C-a formula {formula} vs original weights with affine residual {direct}"
        );
    }
    Ok((reference.core, reference.output))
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
    moe_layer_reference(PrefillInt8::Moe)
}

#[test]
#[ignore = "C-a production routed layer oracle; GPU/CPU lock required"]
fn qwen4_int8_moe_exact_layer_reference() -> TestResult {
    moe_layer_reference(PrefillInt8::MoeExact)
}

fn moe_layer_reference(selected: PrefillInt8) -> TestResult {
    with_mode(selected, || {
        with_prefill(|| {
            let executor = MetalExecutor::new()?;
            let (m, k, experts, top_k) = (67, if selected.moe_exact() { 256 } else { 128 }, 3, 2);
            let core_groups = if selected.moe_exact() { k / 64 } else { 1 };
            let mut sources = Vec::new();
            for seed in [3, 7, 11] {
                sources.push(
                    (0..experts)
                        .map(|e| moe_weight(k, k, seed + e as u32, selected.moe_exact()))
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
            let allocated = executor.device.current_allocated_size();
            executor.prepare_qwen4_int8_moe(&weights)?;
            if selected.moe_exact() {
                assert_eq!(
                    executor.device.current_allocated_size(),
                    allocated,
                    "moe-exact load must allocate zero extra weight bytes"
                );
                assert_eq!(executor.qwen4_int8_extra_bytes()?, (0, 0));
                assert!(executor
                    .na_int8_weights
                    .lock()
                    .map_err(|_| "int8 test cache poisoned")?
                    .moe
                    .is_empty());
            }
            let mut x: Vec<_> = (0..m * k).map(|i| 0.125 + (i % 17) as f32 / 64.0).collect();
            if selected.activation_g64() {
                x[..64].fill(0.0);
                x[64] = 127.0 * 1024.0;
                x[k..2 * k].fill(0.0);
            }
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
                    None,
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
                let (_, g) = moe_oracle(&sources[0][expert], &x[token * k..(token + 1) * k], 1)?;
                let (_, u) = moe_oracle(&sources[1][expert], &x[token * k..(token + 1) * k], 1)?;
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
                let (_, gate) = moe_oracle(&sources[0][expert], &x, m)?;
                let (_, up) = moe_oracle(&sources[1][expert], &x, m)?;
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
                let (_, expected) = moe_oracle(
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
                let canary = 0x5a31_79cd_i32;
                let result = executor
                    .int8_upload(&vec![f32::from_bits(canary as u32); (rows_out + 64) * k])?;
                let core =
                    executor.int8_upload(&vec![canary; (rows_out + 64) * k * core_groups])?;
                run(&executor, |e| {
                    let a = executor.int8_activations(
                        e,
                        if down { &hb } else { &input },
                        padded,
                        k,
                        Some((&pb, top_k, down)),
                    )?;
                    executor.int8_grouped(e, &a, w, &result, &tb, &pb, padded, down)?;
                    let name = match (selected.moe_exact(), down) {
                        (true, true) if selected.activation_g64() => {
                            "gemm_nax_w4a8_exact_g64_grouped_scatter_core"
                        }
                        (true, false) if selected.activation_g64() => {
                            "gemm_nax_w4a8_exact_g64_grouped_core"
                        }
                        (true, true) => "gemm_nax_w4a8_exact_grouped_scatter_core",
                        (true, false) => "gemm_nax_w4a8_exact_grouped_core",
                        (false, true) => "gemm_nax_w4a8_grouped_scatter_core",
                        (false, false) => "gemm_nax_w4a8_grouped_core",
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
                let got = read_shared::<f32>(&result, 0, (rows_out + 64) * k)?;
                let integers = read_shared::<i32>(&core, 0, (rows_out + 64) * k * core_groups)?;
                assert!(got[rows_out * k..]
                    .iter()
                    .all(|v| v.to_bits() == canary as u32));
                assert!(integers[rows_out * k * core_groups..]
                    .iter()
                    .all(|&v| v == canary));
                if !down {
                    // Empty-expert tiles must not store; padding inside an
                    // active tile is quantized to zero and must write zero.
                    for row in 0..padded {
                        if perm[row] == u32::MAX {
                            let expected = if row >= 256 { canary } else { 0 };
                            assert!(got[row * k..(row + 1) * k]
                                .iter()
                                .all(|v| v.to_bits() == expected as u32));
                            assert!(integers[row * k * core_groups..(row + 1) * k * core_groups]
                                .iter()
                                .all(|&v| v == expected));
                        }
                    }
                }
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
                    let (ci, cf) = moe_oracle(&sources[stage][expert], inp, 1)?;
                    let out_row = if down { slot as usize } else { row };
                    assert!(
                        integers[out_row * k * core_groups..(out_row + 1) * k * core_groups]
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
    for selected in [
        PrefillInt8::MoeExact,
        PrefillInt8::AllExact,
        PrefillInt8::AllExactG64,
        PrefillInt8::AllExactG64Keep,
        PrefillInt8::AllExactG64Dx,
        PrefillInt8::AllExactG64DxKeep,
        PrefillInt8::AllExactG64DxKeepSink,
    ] {
        with_mode(selected, || {
            assert!(!dense_enabled() && !moe_enabled());
            with_prefill(|| {
                assert!(moe_enabled());
                assert_eq!(dense_enabled(), selected.dense());
                assert!(PREFILL.with(|v| v.get().moe_exact()));
                assert_eq!(
                    PREFILL.with(|v| v.get().activation_g64()),
                    selected.activation_g64()
                );
                assert_eq!(
                    PREFILL.with(|v| v.get().dense_exact()),
                    selected.dense_exact()
                );
                // The scope snapshots the flag; nested scopes restore it.
                with_mode(PrefillInt8::Off, || {
                    with_prefill(|| assert!(!moe_enabled() && !dense_enabled()));
                });
                assert!(PREFILL.with(|v| v.get().moe_exact()));
            });
            assert!(!dense_enabled() && !moe_enabled());
        });
    }
}

#[test]
#[ignore = "S2 flag-off identity; GPU lock required"]
fn qwen4_int8_off_matches_original() -> TestResult {
    with_mode(PrefillInt8::Off, || {
        let executor = MetalExecutor::new()?;
        assert!(!executor
            .qmvt_pipelines
            .lock()
            .map_err(|_| "poisoned pipeline cache")?
            .contains_key("swiglu_routed_f32"));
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
        assert!(!executor
            .qmvt_pipelines
            .lock()
            .map_err(|_| "poisoned pipeline cache")?
            .contains_key("swiglu_routed_f32"));
        Ok(())
    })
}

#[test]
#[ignore = "Amendment 8 dense layer and per-group integer oracle; GPU lock required"]
fn qwen4_int8_g64_dense_layer_reference() -> TestResult {
    for selected in [PrefillInt8::AllExactG64, PrefillInt8::AllExactG64Keep] {
        with_mode(selected, || {
            with_prefill(|| -> TestResult {
                let executor = MetalExecutor::new()?;
                for (m, n, k, gs) in [
                    (200, 136, 64, 64),
                    (67, 17, 192, 64),
                    (67, 136, 256, 128),
                    (3, 17, 2048, 64),
                ] {
                    let mut x: Vec<_> =
                        (0..m * k).map(|i| 0.125 + (i % 17) as f32 / 64.0).collect();
                    x[..64].fill(0.0);
                    x[k + 3] = 127.0 * 1024.0;
                    dense_stage(&executor, &x, m, weight(n, k, 8, gs, 3)?, "dense-g64")?;
                }
                Ok(())
            })
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "Amendment 8 routed gather/scatter and per-group integer oracle; GPU lock required"]
fn qwen4_int8_g64_moe_layer_reference() -> TestResult {
    for selected in [
        PrefillInt8::AllExactG64,
        PrefillInt8::AllExactG64Keep,
        PrefillInt8::AllExactG64Dx,
        PrefillInt8::AllExactG64DxKeep,
    ] {
        moe_layer_reference(selected)?;
    }
    Ok(())
}

#[test]
#[ignore = "Amendment 8 quantization, RNE, gather and padding; GPU lock required"]
fn qwen4_int8_g64_quantization() -> TestResult {
    with_mode(PrefillInt8::AllExactG64, || {
        with_prefill(|| -> TestResult {
            let executor = MetalExecutor::new()?;
            for k in [64, 192, 8192] {
                let m = 5;
                let mut x: Vec<_> = (0..m * k).map(|i| (i % 37) as f32 / 64.0 - 0.25).collect();
                x[..64].fill(0.0);
                x[k..k + 64].fill(0.0);
                x[k..k + 7].copy_from_slice(&[127.0, -127.0, 0.5, 1.5, 2.5, -1.5, -2.5]);
                x[2 * k + 17] = 127.0 * 1024.0;
                let perm = [4, u32::MAX, 0, 2, 8];
                let pb = executor.int8_upload(&perm)?;
                let input = executor.int8_upload(&x)?;
                for kind in 0..3 {
                    let mut expected = Vec::new();
                    for (row, &slot) in perm.iter().enumerate() {
                        if kind != 0 && slot == u32::MAX {
                            expected.extend(std::iter::repeat_n(0.0, k));
                        } else {
                            let source = if kind == 1 { slot as usize / 2 } else { row };
                            expected.extend_from_slice(&x[source * k..(source + 1) * k]);
                        }
                    }
                    let reference = cpu::g64::quantize(&expected, m, k)?;
                    let mut activation = None;
                    run(&executor, |e| {
                        activation = Some(executor.int8_activations(
                            e,
                            &input,
                            m,
                            k,
                            if kind == 0 {
                                None
                            } else {
                                Some((&pb, 2, kind == 2))
                            },
                        )?);
                        Ok(())
                    })?;
                    let a = activation.ok_or("missing quantization outputs")?;
                    assert_eq!(download::<i8>(&executor, &a.q, m * k)?, reference.values);
                    assert_eq!(
                        download::<f32>(&executor, &a.scales, m * (k / 64))?,
                        reference.scales
                    );
                    assert_eq!(
                        download::<f32>(&executor, &a.sums, m * (k / 64))?,
                        reference.sums
                    );
                    let totals: Vec<_> = reference
                        .sums
                        .chunks_exact(k / 64)
                        .map(|row| row.iter().fold(0.0_f32, |s, &v| s + v))
                        .collect();
                    assert_eq!(download::<f32>(&executor, &a._totals, m)?, totals);
                }
            }
            Ok(())
        })
    })
}

#[test]
#[ignore = "Amendment 8 keep scope and alias registration; GPU lock required"]
fn qwen4_int8_g64_keep_scope() -> TestResult {
    let kept = [
        "mlp.shared_expert_gate",
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "attn_hyper_connection.input_mix_weight_up",
        "attn_hyper_connection.input_mix_weight_down",
        "mlp_hyper_connection.input_mix_weight_up",
        "mlp_hyper_connection.input_mix_weight_down",
        "self_attn.indexer.index_qk_proj",
    ];
    for selected in [
        PrefillInt8::AllExactG64Keep,
        PrefillInt8::AllExactG64,
        PrefillInt8::AllExact,
    ] {
        with_mode(selected, || -> TestResult {
            let executor = MetalExecutor::new()?;
            for projection in kept.into_iter().chain([
                "self_attn.q_proj",
                "linear_attn.out_proj",
                "mlp.shared_expert.gate_proj",
            ]) {
                let source = weight(32, 128, 8, 64, 7)?;
                let target = executor.resolve_linear_weight_buffers(
                    &LinearWeight::AffineQuantized(source.clone()),
                    "g64_scope",
                )?;
                // Distinct resident views exercise both copy and alias exclusion.
                let alias = MetalLinearWeightBuffers::Dense {
                    rhs: executor.int8_upload(&vec![0.0_f32; 16 * 128])?,
                    rhs_bf16: None,
                    out_dim: 16,
                    in_dim: 128,
                };
                let before = executor.qwen4_int8_extra_bytes()?;
                executor.prepare_qwen4_int8_dense_projection(
                    projection,
                    &[source],
                    &[(&target, 0), (&alias, 16)],
                )?;
                let excluded =
                    selected == PrefillInt8::AllExactG64Keep && kept.contains(&projection);
                let cache = executor
                    .na_int8_weights
                    .lock()
                    .map_err(|_| "int8 cache poisoned")?;
                for view in [&target, &alias] {
                    assert_eq!(
                        cache.dense.contains_key(&linear_key(view)?.0),
                        !excluded,
                        "{selected:?}: {projection}"
                    );
                }
                drop(cache);
                if excluded {
                    assert_eq!(executor.qwen4_int8_extra_bytes()?, before);
                }
            }
            // The full DeltaNet alias covers qkv/z/b/a; every split/concat
            // view must be absent in -keep, including views starting at row 0.
            let sources = (0..4)
                .map(|i| weight(32, 128, 8, 64, i + 1))
                .collect::<Result<Vec<_>>>()?;
            let mut views = Vec::new();
            for (n, row) in [
                (128, 0),
                (64, 0),
                (64, 64),
                (96, 32),
                (32, 0),
                (32, 32),
                (32, 64),
                (32, 96),
            ] {
                views.push((
                    MetalLinearWeightBuffers::Dense {
                        rhs: executor.int8_upload(&vec![0.0_f32; n * 128])?,
                        rhs_bf16: None,
                        out_dim: n,
                        in_dim: 128,
                    },
                    row,
                ));
            }
            let aliases: Vec<_> = views.iter().map(|(w, row)| (w, *row)).collect();
            let before = executor.qwen4_int8_extra_bytes()?;
            executor.prepare_qwen4_int8_dense_projection(
                "linear_attn.in_proj_qkv",
                &sources,
                &aliases,
            )?;
            let excluded = selected == PrefillInt8::AllExactG64Keep;
            {
                let cache = executor
                    .na_int8_weights
                    .lock()
                    .map_err(|_| "int8 cache poisoned")?;
                for (view, _) in &views {
                    assert_eq!(
                        cache.dense.contains_key(&linear_key(view)?.0),
                        !excluded,
                        "DeltaNet alias {selected:?}"
                    );
                }
            }
            if excluded {
                assert_eq!(executor.qwen4_int8_extra_bytes()?, before);
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "Amendments 8/9 real-weight report and exact identity; needs SARAGOSSA_QWEN4EXP_DIR"]
fn qwen4_int8_g64_real_weight_check() -> TestResult {
    use crate::qwen_loader::qwen4_exp::{prefill_int8_dense_projection, Qwen4ExpCheckpoint};
    let root = crate::runtime_flags::qwen4_int8::test_env_os("SARAGOSSA_QWEN4EXP_DIR")
        .map(std::path::PathBuf::from)
        .ok_or("set SARAGOSSA_QWEN4EXP_DIR for the real-weight check")?;
    let ckpt = Qwen4ExpCheckpoint::open(&root)?;
    // -dx keeps only the original u8 copies of in_proj_a/b (30 DeltaNet layers,
    // 32 x 2048 codes + 32 x 32 f32-accounted scales each) and shared_expert_gate
    // (40 layers, 2048 codes + 32 scales): 30 * 2 * 69_632 + 40 * 2_176 bytes.
    // -dx-keep keeps those kinds on the original path and copies nothing.
    for (selected, small_copy) in [
        (PrefillInt8::AllExactG64Dx, 30 * 2 * 69_632 + 40 * 2_176),
        (PrefillInt8::AllExactG64DxKeep, 0),
    ] {
        with_mode(selected, || {
            assert_eq!(
                ckpt.prefill_int8_bytes("language_model.model.layers."),
                (0, small_copy)
            )
        });
    }
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("model.safetensors.index.json"))?)?;
    let map = index["weight_map"]
        .as_object()
        .ok_or("missing weight_map")?;
    let mut names: Vec<_> = map.keys().collect();
    names.sort();
    let mut matrices = 0;
    for name in names {
        let Some(base) = name.strip_suffix(".weight") else {
            continue;
        };
        let Some((layer, projection)) = base
            .strip_prefix("language_model.model.layers.")
            .and_then(|tail| tail.split_once('.'))
        else {
            continue;
        };
        if layer.parse::<usize>()? >= ckpt.config.layer_kinds.len()
            || !prefill_int8_dense_projection(projection, 0, 0)
        {
            continue;
        }
        let Some(source) = ckpt.prefill_int8_dense_source(base)? else {
            continue;
        };
        let [n, k] = source.shape() else {
            return Err(format!("{base}: expected a matrix").into());
        };
        if !prefill_int8_dense_projection(projection, source.group_size(), k / 4) {
            continue;
        }
        let (ss, bb) = (source.scales_f32(), source.biases_f32());
        let scales = dense_exact::bf16_metadata(&ss)?;
        let biases = dense_exact::bf16_metadata(&bb)?;
        let exact = cpu::dense_exact::Weights {
            packed: source.packed_data(),
            scales: &scales,
            biases: &biases,
            n: *n,
            k: *k,
            gs: source.group_size(),
        };
        let samples = (*n).min(17);
        let sampled: Vec<_> = (0..samples)
            .map(|i| i * (n - 1) / samples.saturating_sub(1).max(1))
            .collect();
        assert_eq!(
            exact.weight_error(&sampled)?,
            0.0,
            "{base}: dense-exact weight identity"
        );
        eprintln!(
            "G64_REAL_DENSE_EXACT,{base},N={n},K={k},sample_rows={},weight_error=0",
            sampled.len()
        );
        let w = convert_u8_to_w8a8(source.packed_data(), &ss, &bb, *n, *k, source.group_size())?;
        let (mut error2, mut norm2) = (0.0, 0.0);
        for row in 0..*n {
            let bound = f64::from(w.scales[row]) / 2.0 * (1.0 + 1e-6);
            for j in 0..*k {
                let i = row * k + j;
                let g = i / source.group_size();
                let original = f64::from(ss[g]) * f64::from(cpu::code(source.packed_data(), i, 8))
                    + f64::from(bb[g]);
                let error = (original - w.represented(row, j)).abs();
                assert!(
                    error <= bound,
                    "{base}[{row},{j}]: |w-Wq|={error}, bound={bound}"
                );
                error2 += error * error;
                norm2 += original * original;
            }
        }
        let relative = if norm2 == 0.0 {
            assert_eq!(error2, 0.0);
            0.0
        } else {
            (error2 / norm2).sqrt()
        };
        eprintln!("G64_REAL_DENSE,{base},N={n},K={k},relative_frobenius={relative:.12e}");
        matrices += 1;
    }
    assert!(matrices > 0, "no trunk u8 dense matrices were checked");
    let last_layer = ckpt
        .config
        .layer_kinds
        .len()
        .checked_sub(1)
        .ok_or("no trunk layers")?;
    let last_expert = ckpt.config.experts.checked_sub(1).ok_or("no experts")?;
    for layer in [0, last_layer] {
        for expert in [0, last_expert] {
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                let base =
                    format!("language_model.model.layers.{layer}.mlp.switch_mlp.{projection}");
                let source = ckpt.quantized(&base, Some(expert))?;
                assert_eq!((source.bits(), source.group_size()), (4, 64));
                let bf16 = |values: Vec<f32>| -> TestResult<Vec<u16>> {
                    values
                        .into_iter()
                        .map(|v| {
                            let bits = (v.to_bits() >> 16) as u16;
                            if cpu::bf16(bits).to_bits() != v.to_bits() {
                                return Err("non-bf16 expert metadata".into());
                            }
                            Ok(bits)
                        })
                        .collect()
                };
                let ss = bf16(source.scales_f32().into_owned())?;
                let bb = bf16(source.biases_f32().into_owned())?;
                let [n, k] = source.shape() else {
                    return Err("expected an expert matrix".into());
                };
                let w = cpu::exact::Weights {
                    packed: source.packed_data(),
                    scales: &ss,
                    biases: &bb,
                    n: *n,
                    k: *k,
                };
                assert_eq!(
                    w.weight_error(),
                    0.0,
                    "{base}, expert {expert}: C-a weight identity"
                );
                eprintln!("G64_REAL_MOE,{base},expert={expert},weight_error=0");
            }
        }
    }
    eprintln!("G64_REAL_DENSE_COUNT,{matrices}");
    Ok(())
}

#[test]
fn qwen4_int8_dense_width_registration_limit() -> TestResult {
    assert!(dense_activation_widths_supported(&[weight(
        1, 8192, 8, 128, 1
    )?])?);
    assert!(!dense_activation_widths_supported(&[weight(
        1, 10_240, 8, 128, 1
    )?])?);
    assert!(!dense_activation_widths_supported(&[
        weight(1, 128, 8, 64, 1)?,
        weight(1, 10_240, 8, 128, 2)?,
    ])?);
    Ok(())
}

#[test]
#[ignore = "Metal registration only; GPU/CPU lock required"]
fn qwen4_int8_dense_wide_matrix_keeps_original() -> TestResult {
    for selected in [
        PrefillInt8::Dense,
        PrefillInt8::AllExactG64,
        PrefillInt8::AllExactG64Dx,
    ] {
        with_mode(selected, || -> TestResult {
            let executor = MetalExecutor::new()?;
            let source = weight(1, 10_240, 8, 128, 1)?;
            let target = executor.resolve_linear_weight_buffers(
                &LinearWeight::AffineQuantized(source.clone()),
                "int8_wide_original",
            )?;
            executor.prepare_qwen4_int8_dense(&[source], &[(&target, 0)])?;
            assert_eq!(executor.qwen4_int8_extra_bytes()?, (0, 0));
            let cache = executor
                .na_int8_weights
                .lock()
                .map_err(|_| "poisoned int8 cache")?;
            assert!(cache.dense.is_empty());
            assert!(cache.dense_exact.is_empty());
            Ok(())
        })?;
    }
    Ok(())
}
