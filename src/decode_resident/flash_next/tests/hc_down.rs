//! Card 38 G0 oracles. The orchestrator runs these ignored tests under gpulock.

use super::*;
use crate::decode_resident::flash_next::hc::{
    encode_hc_combine_norm_rows, encode_hc_inject_n4, encode_hc_mix_rows_contig_fast,
    encode_hc_norm_rows, hc_bf16_mirror_bytes, HcRowsScratch, DOWN_CHUNKS, INJECT_CHUNKS,
};
use crate::decode_resident::flash_next::{dispatch_1d, set_value};
use crate::metal_backend::{read_u16_buffer, with_fast_matmuls};
use crate::runtime_flags::{with_qwen4_hc_flags, with_qwen4_prefill_fast};

const DIMS: HcDims = HcDims {
    hidden: 2048,
    hc: 4,
    lowrank: 256,
    eps: 1.0e-6,
};
const BF16_GUARD: u16 = 0x7fcd;
const F32_GUARD: u32 = 0x7fc0_dead;

fn card_executor() -> Result<MetalExecutor> {
    // An explicitly requested G0 must fail, not silently pass without a GPU.
    let executor = MetalExecutor::new()?;
    if !executor.linear_nax_test_pipelines_available() {
        return Err(InferError::Metal(
            "HC G0 requires the NAX reference pipelines".into(),
        ));
    }
    Ok(executor)
}

fn bf16_buffer(executor: &MetalExecutor, len: usize) -> Buffer {
    let data = vec![BF16_GUARD; len];
    executor.device().new_buffer_with_data(
        data.as_ptr().cast(),
        (len * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn scratch(executor: &MetalExecutor, rows: usize, projections: bool) -> HcRowsScratch {
    HcRowsScratch {
        normed: zeros(executor, rows * DIMS.width()),
        normed_bf16: Some(bf16_buffer(executor, rows * DIMS.width() + 32)),
        low: zeros(executor, if projections { rows * DIMS.lowrank } else { 1 }),
        up: zeros(executor, if projections { rows * DIMS.width() } else { 1 }),
        inject: buffer(executor, &vec![7.0; rows * DIMS.hc * INJECT_CHUNKS]),
        down_partial: zeros(
            executor,
            if projections {
                rows * DIMS.lowrank * DOWN_CHUNKS
            } else {
                1
            },
        ),
    }
}

fn assert_bits(got: &[f32], expected: &[f32], label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{label}[{i}]");
    }
}

#[test]
#[ignore = "G0 GPU oracle; run only under the orchestrator's gpulock"]
fn hc_bf16_mirror_g0() -> Result<()> {
    let executor = card_executor()?;
    let mut kernels = FlashNextKernels::new(executor.device())?;
    kernels.prepare_fast_prefill(executor.device())?;
    let mut rng = DeterministicF32::new(0x0038_a001);
    let norm = buffer(&executor, &rng.fill(DIMS.width(), -0.2, 0.2));
    for rows in [1, 31, 2048] {
        let len = rows * DIMS.width();
        let old = scratch(&executor, rows, false);
        let new = scratch(&executor, rows, false);
        let mirror = new
            .normed_bf16
            .as_ref()
            .expect("invariant: test mirror allocated");
        let converted = bf16_buffer(&executor, len);
        let h = buffer(&executor, &rng.fill(len, -2.0, 2.0));
        let f = buffer(&executor, &rng.fill(rows * DIMS.hidden, -0.5, 0.5));
        let partial = rng.fill(rows * DIMS.hc * INJECT_CHUNKS, -1.0, 1.0);
        crate::metal_backend::write_f32_buffer(&old.inject, &partial)?;
        crate::metal_backend::write_f32_buffer(&new.inject, &partial)?;
        let old_out = zeros(&executor, len);
        let new_out = zeros(&executor, len);
        for fused in [false, true] {
            let queue = executor.device().new_command_queue();
            let command = queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            if fused {
                with_qwen4_prefill_fast(true, || -> Result<()> {
                    with_qwen4_hc_flags([false, false], || {
                        encode_hc_combine_norm_rows(
                            &kernels,
                            encoder,
                            &old,
                            DIMS,
                            rows,
                            &h,
                            &f,
                            &old_out,
                            Some(&norm),
                        )
                    })?;
                    with_qwen4_hc_flags([true, false], || {
                        encode_hc_combine_norm_rows(
                            &kernels,
                            encoder,
                            &new,
                            DIMS,
                            rows,
                            &h,
                            &f,
                            &new_out,
                            Some(&norm),
                        )
                    })
                })?;
            } else {
                encode_hc_norm_rows(&kernels, encoder, &norm, &old, DIMS, rows, &h, None)?;
                encode_hc_norm_rows(&kernels, encoder, &norm, &new, DIMS, rows, &h, Some(mirror))?;
            }
            executor.encode_f32_to_bf16(encoder, &old.normed, &converted, len)?;
            encoder.end_encoding();
            commit_and_wait(command)?;
            assert_bits(
                &read_f32_buffer(&new.normed, len)?,
                &read_f32_buffer(&old.normed, len)?,
                "normalized f32",
            );
            if fused {
                assert_bits(
                    &read_f32_buffer(&new_out, len)?,
                    &read_f32_buffer(&old_out, len)?,
                    "residual f32",
                );
            }
            let got = read_u16_buffer(mirror, len + 32)?;
            assert_eq!(
                got[..len],
                read_u16_buffer(&converted, len)?,
                "rows={rows}, fused={fused}"
            );
            assert!(got[len..].iter().all(|&bits| bits == BF16_GUARD));
            assert!(
                read_u16_buffer(
                    old.normed_bf16
                        .as_ref()
                        .expect("invariant: test mirror allocated"),
                    len + 32,
                )?
                .iter()
                .all(|&bits| bits == BF16_GUARD),
                "flag-off wrote the mirror"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "G0 GPU oracle; run only under the orchestrator's gpulock"]
fn hc_inject_n4_g0() -> Result<()> {
    let executor = card_executor()?;
    let mut kernels = FlashNextKernels::new(executor.device())?;
    kernels.prepare_fast_prefill(executor.device())?;
    let mut rng = DeterministicF32::new(0x0038_b004);
    let rhs =
        executor.weight_buffer_from_f32_as_bf16(&rng.fill(DIMS.hc * DIMS.width(), -0.02, 0.02))?;
    let weight = MetalLinearWeightBuffers::DenseBf16 {
        rhs: rhs.clone(),
        out_dim: DIMS.hc,
        in_dim: DIMS.width(),
    };
    for rows in [1, 31, 2048] {
        // The current dispatcher declines M<32. Zero-pad only the reference
        // M dimension to exercise its identical bf16 GEMM for those tails.
        let reference_rows = rows.max(32);
        let mut data = rng.fill(rows * DIMS.width(), -2.0, 2.0);
        data.resize(reference_rows * DIMS.width(), 0.0);
        let input = buffer(&executor, &data);
        let bf16 = bf16_buffer(&executor, rows * DIMS.width());
        let products = zeros(&executor, reference_rows * DIMS.hc);
        let len = rows * DIMS.hc * INJECT_CHUNKS;
        let expected = zeros(&executor, len);
        let got = buffer(&executor, &vec![f32::from_bits(F32_GUARD); len + 32]);
        let short_input = bf16_buffer(&executor, rows * DIMS.width() - 1);
        let short_weight = bf16_buffer(&executor, DIMS.hc * DIMS.width() - 1);
        let short_output = zeros(&executor, len - 1);
        let queue = executor.device().new_command_queue();
        let command = queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        for (input, weight, output) in [
            (&short_input, &rhs, &got),
            (&bf16, &short_weight, &got),
            (&bf16, &rhs, &short_output),
        ] {
            assert!(!encode_hc_inject_n4(
                &kernels, encoder, input, weight, output, rows
            )?);
        }
        executor.encode_f32_to_bf16(encoder, &input, &bf16, rows * DIMS.width())?;
        assert!(
            executor.encode_linear_by_quant_shape(
                encoder,
                &input,
                reference_rows,
                DIMS.width(),
                &weight,
                &products,
                true,
            )?,
            "reference injection GEMM declined"
        );
        encoder.set_compute_pipeline_state(&kernels.hc_inject_gemm_partials);
        encoder.set_buffer(0, Some(&products), 0);
        encoder.set_buffer(1, Some(&expected), 0);
        set_value(encoder, 2, &[(rows * DIMS.hc) as u32, INJECT_CHUNKS as u32]);
        dispatch_1d(encoder, len);
        assert!(encode_hc_inject_n4(
            &kernels, encoder, &bf16, &rhs, &got, rows
        )?);
        encoder.end_encoding();
        commit_and_wait(command)?;
        let got = read_f32_buffer(&got, len + 32)?;
        let expected = read_f32_buffer(&expected, len)?;
        assert!(got[..len].iter().chain(&expected).all(|x| x.is_finite()));
        let (relative_l2, _) = relative_error(&got[..len], &expected);
        assert!(
            relative_l2 <= 1.0e-3,
            "rows={rows}: relative L2={relative_l2}"
        );
        assert!(got[len..].iter().all(|x| x.to_bits() == F32_GUARD));
        for partial in got[..len].chunks_exact(INJECT_CHUNKS) {
            assert!(partial[1..].iter().all(|x| x.to_bits() == 0));
        }
    }
    Ok(())
}

#[test]
#[ignore = "G0 GPU oracle; run only under the orchestrator's gpulock"]
fn hc_down_flags_g0() -> Result<()> {
    let executor = card_executor()?;
    let mut kernels = FlashNextKernels::new(executor.device())?;
    kernels.prepare_fast_prefill(executor.device())?;
    let mut rng = DeterministicF32::new(0x0038_ab00);
    let inject = rng.fill(DIMS.hc * DIMS.width(), -0.02, 0.02);
    let weights = HcWeights {
        norm: buffer(&executor, &rng.fill(DIMS.width(), -0.2, 0.2)),
        down: u8_weight(&executor, &mut rng, DIMS.lowrank, DIMS.width(), 0.02)?.0,
        up: u8_weight(&executor, &mut rng, DIMS.width(), DIMS.lowrank, 0.02)?.0,
        inject: Some(buffer(&executor, &inject)),
        inject_bf16: Some(executor.weight_buffer_from_f32_as_bf16(&inject)?),
    };
    with_qwen4_prefill_fast(false, || {
        with_qwen4_hc_flags([true, true], || {
            assert!(!crate::runtime_flags::qwen4_hc_bf16_mirror());
            assert!(!crate::runtime_flags::qwen4_hc_inject_n4());
            assert_eq!(hc_bf16_mirror_bytes(DIMS, 2048), 0);
        })
    });
    with_qwen4_prefill_fast(true, || -> Result<()> {
        for rows in [1, 31, 2048] {
            let h = buffer(&executor, &rng.fill(rows * DIMS.width(), -2.0, 2.0));
            let scratch = scratch(&executor, rows, true);
            let x = zeros(&executor, rows * DIMS.hidden);
            let run = |flags| -> Result<(Vec<f32>, Vec<f32>)> {
                with_qwen4_hc_flags(flags, || -> Result<_> {
                    assert_eq!(
                        hc_bf16_mirror_bytes(DIMS, rows),
                        if flags[0] {
                            (rows * DIMS.width() * 2) as u64
                        } else {
                            0
                        },
                    );
                    let conversions = executor.linear_by_quant_shape_lhs_conversions();
                    let dispatches = executor.linear_by_quant_shape_dispatches();
                    let queue = executor.device().new_command_queue();
                    let command = queue.new_command_buffer();
                    let encoder = command.new_compute_command_encoder();
                    with_fast_matmuls(true, || {
                        encode_hc_mix_rows_contig_fast(
                            &kernels,
                            &executor,
                            encoder,
                            &weights,
                            &scratch,
                            DIMS,
                            rows,
                            &h,
                            &x,
                            false,
                            #[cfg(feature = "devtools")]
                            None,
                        )
                    })?;
                    encoder.end_encoding();
                    commit_and_wait(command)?;
                    let projected = rows >= 32;
                    assert_eq!(
                        executor.linear_by_quant_shape_lhs_conversions() - conversions,
                        if projected {
                            2 - usize::from(flags[0])
                        } else {
                            0
                        },
                        "mirror conversion count, rows={rows}, flags={flags:?}",
                    );
                    assert_eq!(
                        executor.linear_by_quant_shape_dispatches() - dispatches,
                        if projected {
                            3 - usize::from(flags[1])
                        } else {
                            0
                        },
                        "injection GEMM count, rows={rows}, flags={flags:?}",
                    );
                    Ok((
                        read_f32_buffer(&x, rows * DIMS.hidden)?,
                        read_f32_buffer(&scratch.inject, rows * DIMS.hc * INJECT_CHUNKS)?,
                    ))
                })
            };
            let reference = run([false, false])?;
            for flags in [[true, false], [false, true], [true, true]] {
                let got = run(flags)?;
                assert_bits(&got.0, &reference.0, "A shared down/mix input");
                if flags[1] && rows >= 32 {
                    let (relative_l2, _) = relative_error(&got.1, &reference.1);
                    assert!(relative_l2 <= 1.0e-3, "B shared input: {relative_l2}");
                } else {
                    assert_bits(&got.1, &reference.1, "A injection/fallback");
                }
            }
        }
        Ok(())
    })
}
