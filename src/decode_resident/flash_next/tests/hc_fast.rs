//! Synthetic HC FAST oracles; no checkpoint is needed. Run under the GPU lock.

use super::super::hc::{
    encode_hc_combine_rows_contig, encode_hc_mix_rows_contig, HcRowsScratch, DOWN_CHUNKS,
    INJECT_CHUNKS,
};
use super::*;
use crate::metal_backend::{with_na_exact_variant, with_row_exact_matmuls};

#[test]
fn hc_fast_dense_injection_and_row_tails_stay_in_bounds() -> Result<()> {
    let Some(executor) = executor()? else {
        return Ok(());
    };
    if !executor.linear_nax_test_pipelines_available() {
        return Ok(());
    }
    let mut rng = DeterministicF32::new(0x0027_7a11);
    const GUARD: u32 = 0x7fc0_dead;
    for (rows, out_dim, in_dim) in [(33, 4, 320), (65, 65, 320), (1023, 4, 64)] {
        let data = rng.fill(out_dim * in_dim, -0.02, 0.02);
        let weights = [
            MetalLinearWeightBuffers::Dense {
                rhs: buffer(&executor, &data),
                rhs_bf16: None,
                out_dim,
                in_dim,
            },
            MetalLinearWeightBuffers::DenseBf16 {
                rhs: executor.weight_buffer_from_f32_as_bf16(&data)?,
                out_dim,
                in_dim,
            },
        ];
        let input = buffer(&executor, &rng.fill(rows * in_dim, -2.0, 2.0));
        for weight in &weights {
            let mut keys = std::collections::HashSet::new();
            executor.linear_by_quant_shape_scratch_keys(weight, rows, true, &mut keys);
            assert!(!keys.is_empty(), "dense NAX unexpectedly ineligible");
            let count = rows * out_dim;
            let output = buffer(&executor, &vec![f32::from_bits(GUARD); count + 32]);
            let exact = zeros(&executor, count);
            let queue = executor.device().new_command_queue();
            let cb = queue.new_command_buffer();
            let encoder = cb.new_compute_command_encoder();
            executor.encode_matmul_weight_buffers(
                encoder, &input, rows, in_dim, weight, &exact, true,
            )?;
            assert!(executor.encode_linear_by_quant_shape(
                encoder, &input, rows, in_dim, weight, &output, true,
            )?);
            encoder.end_encoding();
            commit_and_wait(cb)?;
            let actual = read_f32_buffer(&output, count + 32)?;
            assert!(
                actual[count..].iter().all(|v| v.to_bits() == GUARD),
                "NAX overwrote tail guard, rows={rows}, N={out_dim}, K={in_dim}"
            );
            assert_close(
                "dense row/N tails",
                &read_f32_buffer(&exact, count)?,
                &actual[..count],
            );
        }
    }
    Ok(())
}

fn assert_close(label: &str, exact: &[f32], fast: &[f32]) {
    assert_eq!(exact.len(), fast.len(), "{label}: length");
    assert!(
        exact.iter().chain(fast).all(|x| x.is_finite()),
        "{label}: finite"
    );
    let (relative_l2, max_abs) = relative_error(fast, exact);
    let rms =
        (exact.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / exact.len() as f64).sqrt();
    // NOTE: bf16 operands change both products and accumulation order. Bound
    // total error at 1% L2 and each element at 5% of max(reference RMS, 1).
    // These are synthetic numerical checks, not a substitute for Gate Q.
    assert!(relative_l2 <= 0.01, "{label}: relative L2={relative_l2}");
    assert!(
        max_abs <= 0.05 * rms.max(1.0),
        "{label}: max error={max_abs}, RMS={rms}"
    );
}

#[test]
fn hc_fast_down_up_and_inject_match_exact_synthetic() -> Result<()> {
    let Some(executor) = executor()? else {
        return Ok(());
    };
    if !executor.linear_nax_test_pipelines_available() {
        return Ok(());
    }
    let kernels = FlashNextKernels::new(executor.device())?;
    let dims = HcDims {
        hidden: 2560,
        hc: 4,
        lowrank: 320,
        eps: 1e-6,
    };
    let width = dims.width();
    let mut rng = DeterministicF32::new(0x0027_1215);
    let (down, down_dense) = u8_weight(&executor, &mut rng, dims.lowrank, width, 0.02)?;
    let (up, up_dense) = u8_weight(&executor, &mut rng, width, dims.lowrank, 0.05)?;
    let bf16 = |data: &Tensor, out_dim, in_dim| -> Result<MetalLinearWeightBuffers> {
        Ok(MetalLinearWeightBuffers::DenseBf16 {
            rhs: executor.weight_buffer_from_f32_as_bf16(data.data())?,
            out_dim,
            in_dim,
        })
    };
    let inject_u8 = rng.fill(dims.hc * width, -0.02, 0.02);
    let inject_bf16 = rng.fill(dims.hc * width, -0.02, 0.02);
    let weights = [
        HcWeights {
            norm: buffer(&executor, &rng.fill(width, -0.2, 0.2)),
            down,
            up,
            inject: Some(buffer(&executor, &inject_u8)),
            up_mix: None,
            inject_bf16: Some(executor.weight_buffer_from_f32_as_bf16(&inject_u8)?),
        },
        HcWeights {
            norm: buffer(&executor, &rng.fill(width, -0.2, 0.2)),
            down: bf16(&down_dense, dims.lowrank, width)?,
            up: bf16(&up_dense, width, dims.lowrank)?,
            inject: Some(buffer(&executor, &inject_bf16)),
            up_mix: None,
            inject_bf16: Some(executor.weight_buffer_from_f32_as_bf16(&inject_bf16)?),
        },
    ];
    for (quant, weights) in ["u8 gs64", "bf16"].into_iter().zip(&weights) {
        let mut available = std::collections::HashSet::new();
        executor.linear_by_quant_shape_scratch_keys(&weights.down, 1024, true, &mut available);
        assert!(
            !available.is_empty(),
            "{quant}: NAX unexpectedly ineligible"
        );
        // Full 1024-row chunks, a partial M tile, and a short exact fallback.
        for rows in [17, 33, 1024] {
            let h = buffer(&executor, &rng.fill(rows * width, -2.0, 2.0));
            let branch = buffer(&executor, &rng.fill(rows * dims.hidden, -1.0, 1.0));
            let scratch = HcRowsScratch {
                normed: zeros(&executor, rows * width),
                normed_bf16: None,
                low: zeros(&executor, rows * dims.lowrank),
                up: zeros(&executor, rows * width),
                // Poison padding so an incomplete conversion to the old ABI fails.
                inject: buffer(&executor, &vec![7.0; rows * dims.hc * INJECT_CHUNKS]),
                down_partial: zeros(&executor, rows * dims.lowrank * DOWN_CHUNKS),
            };
            let x = zeros(&executor, rows * dims.hidden);
            let output = zeros(&executor, rows * width);
            let run = |fast: bool| -> Result<[Vec<f32>; 6]> {
                let before = executor.linear_by_quant_shape_dispatches();
                let conversions = executor.linear_by_quant_shape_lhs_conversions();
                let queue = executor.device().new_command_queue();
                let cb = queue.new_command_buffer();
                let encoder = cb.new_compute_command_encoder();
                // The exact arm retains split-K Down and split-B Up. An
                // explicit FAST policy must win only inside the new entry point.
                with_na_exact_variant(Some('b'), || {
                    with_row_exact_matmuls(|| {
                        encode_hc_mix_rows_contig(
                            &kernels,
                            &executor,
                            encoder,
                            weights,
                            &scratch,
                            dims,
                            rows,
                            &h,
                            &x,
                            fast,
                            None,
                            #[cfg(feature = "devtools")]
                            None,
                        )
                    })
                })?;
                encode_hc_combine_rows_contig(
                    &kernels, encoder, &scratch, dims, rows, &h, &branch, &output,
                )?;
                encoder.end_encoding();
                commit_and_wait(cb)?;
                let selected = fast && rows >= 32;
                assert_eq!(
                    executor.linear_by_quant_shape_dispatches() - before,
                    if selected { 3 } else { 0 },
                    "{quant}, rows={rows}, fast={fast}"
                );
                assert_eq!(
                    executor.linear_by_quant_shape_lhs_conversions() - conversions,
                    if selected { 2 } else { 0 },
                    "Down/injection must share one conversion; Up has its own"
                );
                let chunks = if quant == "u8 gs64" && !selected {
                    DOWN_CHUNKS
                } else {
                    1
                };
                let down = read_f32_buffer(&scratch.down_partial, rows * dims.lowrank * chunks)?
                    .chunks_exact(chunks)
                    .map(|p| p.iter().sum())
                    .collect();
                let inject = read_f32_buffer(&scratch.inject, rows * dims.hc * INJECT_CHUNKS)?;
                if selected {
                    assert!(
                        inject
                            .chunks_exact(INJECT_CHUNKS)
                            .all(|p| p[1..].iter().all(|&x| x == 0.0)),
                        "stale injection partials"
                    );
                }
                Ok([
                    down,
                    read_f32_buffer(&scratch.low, rows * dims.lowrank)?,
                    read_f32_buffer(&scratch.up, rows * width)?,
                    inject
                        .chunks_exact(INJECT_CHUNKS)
                        .map(|p| p.iter().sum())
                        .collect(),
                    read_f32_buffer(&x, rows * dims.hidden)?,
                    read_f32_buffer(&output, rows * width)?,
                ])
            };
            let exact = run(false)?;
            let mut requests = std::collections::HashSet::new();
            for weight in [&weights.down, &weights.up] {
                executor.linear_by_quant_shape_scratch_keys(weight, rows, true, &mut requests);
            }
            let inject = weights
                .inject_linear(dims)
                .ok_or_else(|| InferError::Config("synthetic injection missing".into()))?;
            let MetalLinearWeightBuffers::DenseBf16 { rhs, .. } = &inject else {
                return Err(InferError::Config(
                    "injection must use cached bf16 weights".into(),
                ));
            };
            assert!(std::ptr::eq(
                rhs.as_ref(),
                weights
                    .inject_bf16
                    .as_ref()
                    .expect("invariant: synthetic injection cache")
                    .as_ref(),
            ));
            executor.linear_by_quant_shape_scratch_keys(&inject, rows, true, &mut requests);
            let budget = executor.missing_scratch_bytes(&requests)?;
            let (_, before_bytes) = executor.scratch_buffer_stats()?;
            let fast = run(true)?;
            let (_, after_bytes) = executor.scratch_buffer_stats()?;
            assert!(
                after_bytes - before_bytes <= budget,
                "unbudgeted HC FAST scratch"
            );
            assert_eq!(
                executor.missing_scratch_bytes(&requests)?,
                0,
                "unused scratch plan"
            );
            for ((label, exact), fast) in ["down", "SiLU", "up", "inject", "mix", "combine"]
                .into_iter()
                .zip(&exact)
                .zip(&fast)
            {
                if rows < 32 {
                    assert!(
                        exact
                            .iter()
                            .zip(fast)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{quant} short fallback {label}"
                    );
                } else {
                    assert_close(&format!("{quant} {rows} rows {label}"), exact, fast);
                }
            }
            // Flag off after a FAST call must neither retain its dispatch nor
            // consume its different scratch layout.
            let off = crate::runtime_flags::with_qwen4_prefill_fast(false, || {
                run(crate::runtime_flags::qwen4_prefill_fast())
            })?;
            for (exact, off) in exact.iter().zip(&off) {
                assert!(
                    exact
                        .iter()
                        .zip(off)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{quant}, rows={rows}: flag-off changed exact results"
                );
            }
        }
    }
    Ok(())
}
