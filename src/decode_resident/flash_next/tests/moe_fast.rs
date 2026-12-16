//! G0 MoE projection oracles; synthetic weights only. Run under the GPU lock.

use super::*;
use crate::metal_backend::{
    install_verify_greedy_scope, with_na_exact_variant, with_row_exact_matmuls,
    with_verify_strict_override,
};

// NOTE: Qwen4-35B-A3B-oQ4e-mtp/config.json: hidden_size=2048,
// num_experts=256, shared_expert_intermediate_size=512; shared projections
// are affine u8/gs128. The router has no affine override: safetensors headers
// store BF16 [256, 2048], resolved as dense f32 by Flash-Next's weight loader.
const HIDDEN: usize = 2048;
const EXPERTS: usize = 256;
const SHARED: usize = 512;
const GUARD: u32 = 0x7fc0_dead;
const LABELS: [&str; 6] = ["router", "sigmoid gate", "gate", "up", "SwiGLU", "down"];

#[derive(Clone, Copy)]
enum Quant {
    F32,
    Bf16,
    Affine { bits: usize, group: usize },
}

fn weight(
    executor: &MetalExecutor,
    rng: &mut DeterministicF32,
    out_dim: usize,
    in_dim: usize,
    quant: Quant,
) -> Result<MetalLinearWeightBuffers> {
    let data = rng.fill(out_dim * in_dim, -0.02, 0.02);
    Ok(match quant {
        Quant::F32 => MetalLinearWeightBuffers::Dense {
            rhs: buffer(executor, &data),
            rhs_bf16: None,
            out_dim,
            in_dim,
        },
        Quant::Bf16 => MetalLinearWeightBuffers::DenseBf16 {
            rhs: executor.weight_buffer_from_f32_as_bf16(&data)?,
            out_dim,
            in_dim,
        },
        Quant::Affine { bits, group } => {
            let dense = Tensor::from_vec(vec![out_dim, in_dim], data)?;
            let raw = AffineQuantizedTensor::quantize(&dense, group, bits)?;
            // Fresh buffers avoid address-keyed weight caches outliving these
            // temporary tensors. Scales/biases use checkpoint bf16 precision.
            MetalLinearWeightBuffers::AffineQuantized {
                packed: executor.weight_buffer_from_u32(raw.packed_data())?,
                packed_offset: 0,
                scales: executor.weight_buffer_from_f32_as_bf16(&raw.scales_f32())?,
                scales_offset: 0,
                biases: executor.weight_buffer_from_f32_as_bf16(&raw.biases_f32())?,
                biases_offset: 0,
                out_dim,
                in_dim,
                packed_cols: raw.packed_shape()[1],
                group_size: group,
                bits,
                groups: in_dim / group,
            }
        }
    })
}

fn projections(
    executor: &MetalExecutor,
    rng: &mut DeterministicF32,
    router: Quant,
    sigmoid: Quant,
    shared: Quant,
) -> Result<[MetalLinearWeightBuffers; 5]> {
    Ok([
        weight(executor, rng, EXPERTS, HIDDEN, router)?,
        weight(executor, rng, 1, HIDDEN, sigmoid)?,
        weight(executor, rng, SHARED, HIDDEN, shared)?,
        weight(executor, rng, SHARED, HIDDEN, shared)?,
        weight(executor, rng, HIDDEN, SHARED, shared)?,
    ])
}

struct ProjectionRun {
    values: [Vec<f32>; 6],
    dispatches: usize,
    conversions: usize,
}

// `None` calls main's kernels directly; Some(false) exercises the router
// bridge with FAST off. Shared projections always use main's selector.
fn run(
    executor: &MetalExecutor,
    weights: &[MetalLinearWeightBuffers; 5],
    input: &Buffer,
    rows: usize,
    fast: Option<bool>,
    strict: bool,
) -> Result<ProjectionRun> {
    let lengths = [EXPERTS, 1, SHARED, SHARED, SHARED, HIDDEN].map(|n| rows * n);
    let outputs = lengths.map(|len| buffer(executor, &vec![f32::from_bits(GUARD); len + 32]));
    let before = executor.linear_by_quant_shape_dispatches();
    let conversions = executor.linear_by_quant_shape_lhs_conversions();
    let queue = executor.device().new_command_queue();
    let cb = queue.new_command_buffer();
    let encoder = cb.new_compute_command_encoder();
    let mut owned = Vec::new();
    with_verify_strict_override(strict, || {
        let _greedy = install_verify_greedy_scope(true);
        with_na_exact_variant(Some('b'), || {
            with_row_exact_matmuls(|| -> Result<()> {
                match fast {
                    Some(fast) => {
                        executor.encode_linear_by_quant_shape_or_fallback(
                            encoder,
                            input,
                            rows,
                            HIDDEN,
                            &weights[0],
                            &outputs[0],
                            fast,
                            false,
                        )?;
                    }
                    None => {
                        executor.encode_matmul_weight_buffers(
                            encoder,
                            input,
                            rows,
                            HIDDEN,
                            &weights[0],
                            &outputs[0],
                            false,
                        )?;
                    }
                }
                for (weight, output) in weights[1..4].iter().zip(&outputs[1..4]) {
                    executor.encode_matmul_weight_buffers(
                        encoder, input, rows, HIDDEN, weight, output, false,
                    )?;
                }
                executor.encode_swiglu(
                    encoder,
                    &mut owned,
                    &outputs[2],
                    &outputs[3],
                    &outputs[4],
                    rows * SHARED,
                )?;
                executor.encode_matmul_weight_buffers(
                    encoder,
                    &outputs[4],
                    rows,
                    SHARED,
                    &weights[4],
                    &outputs[5],
                    false,
                )?;
                Ok(())
            })
        })
    })?;
    encoder.end_encoding();
    commit_and_wait(cb)?;
    let mut values: [Vec<f32>; 6] = Default::default();
    for (i, (output, len)) in outputs.iter().zip(lengths).enumerate() {
        let data = read_f32_buffer(output, len + 32)?;
        assert!(
            data[len..].iter().all(|v| v.to_bits() == GUARD),
            "{} overwrote its tail guard, rows={rows}",
            LABELS[i]
        );
        values[i] = data[..len].to_vec();
    }
    Ok(ProjectionRun {
        values,
        dispatches: executor.linear_by_quant_shape_dispatches() - before,
        conversions: executor.linear_by_quant_shape_lhs_conversions() - conversions,
    })
}

fn assert_same(label: &str, exact: &[f32], actual: &[f32]) {
    assert_eq!(exact.len(), actual.len(), "{label}: length");
    assert!(
        exact
            .iter()
            .zip(actual)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "{label}: fallback changed bits"
    );
}

fn assert_close(label: &str, exact: &[f32], actual: &[f32]) {
    assert_eq!(exact.len(), actual.len(), "{label}: length");
    assert!(exact.iter().chain(actual).all(|v| v.is_finite()), "{label}");
    let (relative_l2, max_abs) = relative_error(actual, exact);
    let rms =
        (exact.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / exact.len() as f64).sqrt();
    // NOTE: As in card 27, bf16 operands and MMA reduction order permit 1%
    // relative L2 and max absolute error <= 5% of max(reference RMS, 1).
    // G0 bounds router projection error; router rank changes still
    // require the preregistered model-quality gate before performance approval.
    assert!(relative_l2 <= 0.01, "{label}: relative L2={relative_l2}");
    assert!(max_abs <= 0.05 * rms.max(1.0), "{label}: max_abs={max_abs}");
}

#[test]
fn moe_fast_g0_router_matches_and_shared_stays_exact_at_qwen4_35b_shapes() -> Result<()> {
    let Some(executor) = executor()? else {
        return Ok(());
    };
    if !executor.linear_nax_test_pipelines_available() {
        return Ok(());
    }
    let mut rng = DeterministicF32::new(0x0033_1215);
    for (router, shared) in [
        (Quant::F32, Quant::Affine { bits: 8, group: 64 }),
        (Quant::F32, Quant::Bf16),
        (Quant::F32, Quant::F32),
        (
            Quant::F32,
            Quant::Affine {
                bits: 8,
                group: 128,
            },
        ),
        (
            Quant::Bf16,
            Quant::Affine {
                bits: 8,
                group: 128,
            },
        ),
    ] {
        // Cover the loaded f32 router and the checkpoint's bf16 representation.
        // The scalar sigmoid gate is resolved as dense f32 in both cases.
        let weights = projections(&executor, &mut rng, router, Quant::F32, shared)?;
        for rows in [17, 33, 1024] {
            let input = buffer(&executor, &rng.fill(rows * HIDDEN, -2.0, 2.0));
            let exact = run(&executor, &weights, &input, rows, None, false)?;
            let mut keys = std::collections::HashSet::new();
            executor.linear_by_quant_shape_scratch_keys(&weights[0], rows, true, &mut keys);
            assert_eq!(keys.is_empty(), rows < 32);
            let budget = executor.missing_scratch_bytes(&keys)?;
            let (_, before_bytes) = executor.scratch_buffer_stats()?;
            let fast = run(&executor, &weights, &input, rows, Some(true), false)?;
            let (_, after_bytes) = executor.scratch_buffer_stats()?;
            assert!(
                after_bytes - before_bytes <= budget,
                "unbudgeted MoE FAST scratch"
            );
            assert_eq!(
                executor.missing_scratch_bytes(&keys)?,
                0,
                "unused scratch plan"
            );
            assert_eq!(fast.dispatches, if rows >= 32 { 1 } else { 0 });
            assert_eq!(
                fast.conversions,
                if rows >= 32 { 1 } else { 0 },
                "only the router converts its input for the shared GEMM"
            );
            let off = crate::runtime_flags::with_qwen4_prefill_fast(false, || {
                run(
                    &executor,
                    &weights,
                    &input,
                    rows,
                    Some(crate::runtime_flags::qwen4_prefill_fast()),
                    false,
                )
            })?;
            assert_eq!((off.dispatches, off.conversions), (0, 0));
            for (i, label) in LABELS.into_iter().enumerate() {
                assert_same(label, &exact.values[i], &off.values[i]);
                if i == 0 && rows >= 32 {
                    assert_close(label, &exact.values[i], &fast.values[i]);
                } else {
                    assert_same(label, &exact.values[i], &fast.values[i]);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn moe_fast_g0_ineligible_router_and_shared_projections_keep_current_kernels() -> Result<()> {
    let Some(executor) = executor()? else {
        return Ok(());
    };
    if !executor.linear_nax_test_pipelines_available() {
        return Ok(());
    }
    let mut rng = DeterministicF32::new(0x0033_fa11);
    let rows = 33;
    let input = buffer(&executor, &rng.fill(rows * HIDDEN, -2.0, 2.0));
    let u8 = Quant::Affine { bits: 8, group: 64 };
    let u4 = Quant::Affine { bits: 4, group: 64 };
    let u8_gs128 = Quant::Affine {
        bits: 8,
        group: 128,
    };
    for (router, sigmoid, shared, expected) in [
        // Only the router opts in, regardless of shared quantization.
        (
            Quant::F32,
            Quant::F32,
            Quant::Affine {
                bits: 8,
                group: 256,
            },
            1,
        ),
        (u4, u4, u4, 0),
        (u8_gs128, Quant::F32, u8_gs128, 0),
        (u8, u8, u8, 1),
    ] {
        let weights = projections(&executor, &mut rng, router, sigmoid, shared)?;
        let exact = run(&executor, &weights, &input, rows, None, false)?;
        // Keep this fallback oracle independent of the newer FAST u8 tile family,
        // which FAST-by-default (#502) now enables for u8/gs128 routers.
        let fast = crate::runtime_flags::with_qwen4_u8_flags([false; 5], || {
            run(&executor, &weights, &input, rows, Some(true), false)
        })?;
        assert_eq!((fast.dispatches, fast.conversions), (expected, expected));
        for (i, label) in LABELS.into_iter().enumerate() {
            if i == 0 && expected != 0 {
                assert_close(label, &exact.values[i], &fast.values[i]);
            } else {
                assert_same(label, &exact.values[i], &fast.values[i]);
            }
        }
    }
    Ok(())
}

#[test]
fn moe_fast_g0_strict_excludes_gemm_and_conversion() -> Result<()> {
    let Some(executor) = executor()? else {
        return Ok(());
    };
    if !executor.linear_nax_test_pipelines_available() {
        return Ok(());
    }
    let mut rng = DeterministicF32::new(0x0033_571c);
    let rows = 33;
    let input = buffer(&executor, &rng.fill(rows * HIDDEN, -2.0, 2.0));
    for shared in [
        Quant::Affine { bits: 8, group: 64 },
        Quant::Bf16,
        Quant::F32,
        Quant::Affine {
            bits: 8,
            group: 128,
        },
    ] {
        let weights = projections(&executor, &mut rng, Quant::F32, Quant::F32, shared)?;
        with_verify_strict_override(true, || {
            let _greedy = install_verify_greedy_scope(true);
            let mut keys = std::collections::HashSet::new();
            executor.linear_by_quant_shape_scratch_keys(&weights[0], rows, true, &mut keys);
            assert!(keys.is_empty(), "strict mode must not budget NAX scratch");
        });
        let exact = run(&executor, &weights, &input, rows, None, true)?;
        let scratch = executor.scratch_buffer_stats()?;
        let strict = run(&executor, &weights, &input, rows, Some(true), true)?;
        assert_eq!((strict.dispatches, strict.conversions), (0, 0));
        assert_eq!(executor.scratch_buffer_stats()?, scratch);
        for (i, label) in LABELS.into_iter().enumerate() {
            assert_same(label, &exact.values[i], &strict.values[i]);
        }
    }
    Ok(())
}
