//! Synthetic HC row-prefill oracles. Run the ignored tests under gpulock.

mod up_mix;

use super::*;
use crate::decode_resident::flash_next::hc::{
    encode_hc_combine_norm_rows, encode_hc_mix_rows_contig_fast, encode_hc_norm_rows,
    hc_bf16_mirror_bytes, HcNorm, HcRowsScratch, DOWN_CHUNKS, INJECT_CHUNKS,
};
use crate::metal_backend::{capture_dispatch_paths, read_u16_buffer, with_fast_matmuls};
use crate::runtime_flags::{
    with_qwen4_hc_down_tile, with_qwen4_hc_flags, with_qwen4_hc_inv_norm, with_qwen4_prefill_fast,
    with_qwen4_u8_flags,
};

const DIMS: HcDims = HcDims {
    hidden: 2048,
    hc: 4,
    lowrank: 256,
    eps: 1.0e-6,
};
const BF16_GUARD: u16 = 0x7fcd;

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
#[ignore = "synthetic HC mirror requires NAX reference pipelines"]
fn hc_bf16_mirror_g0() -> Result<()> {
    let executor = card_executor()?;
    let mut kernels = FlashNextKernels::new(executor.device())?;
    kernels.prepare_fast_prefill(executor.device())?;
    let mut rng = DeterministicF32::new(0x0038_a001);
    let weights = projection_weights(&executor, &mut rng)?;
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
                with_qwen4_prefill_fast(true, || {
                    with_qwen4_hc_inv_norm(false, || -> Result<()> {
                        for (enabled, work, out) in
                            [(false, &old, &old_out), (true, &new, &new_out)]
                        {
                            let layout = with_qwen4_hc_flags([enabled], || {
                                encode_hc_combine_norm_rows(
                                    &kernels,
                                    encoder,
                                    work,
                                    DIMS,
                                    rows,
                                    &h,
                                    &f,
                                    out,
                                    Some(&weights),
                                )
                            })?;
                            assert_eq!(layout, Some(HcNorm::Full));
                        }
                        Ok(())
                    })
                })?;
            } else {
                encode_hc_norm_rows(&kernels, encoder, &weights.norm, &old, DIMS, rows, &h, None)?;
                encode_hc_norm_rows(
                    &kernels,
                    encoder,
                    &weights.norm,
                    &new,
                    DIMS,
                    rows,
                    &h,
                    Some(mirror),
                )?;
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

fn projection_weights(executor: &MetalExecutor, rng: &mut DeterministicF32) -> Result<HcWeights> {
    let inject = rng.fill(DIMS.hc * DIMS.width(), -0.02, 0.02);
    Ok(HcWeights {
        norm: buffer(executor, &rng.fill(DIMS.width(), -0.2, 0.2)),
        down: u8_weight(executor, rng, DIMS.lowrank, DIMS.width(), 0.02)?.0,
        up: u8_weight(executor, rng, DIMS.width(), DIMS.lowrank, 0.02)?.0,
        inject: Some(buffer(executor, &inject)),
        up_mix: None,
        inject_bf16: Some(executor.weight_buffer_from_f32_as_bf16(&inject)?),
    })
}

/// Both layouts see the same incoming residual, branch and injection partials.
struct Boundary {
    rows: usize,
    h: Buffer,
    f: Buffer,
    partial: Vec<f32>,
}

impl Boundary {
    fn new(executor: &MetalExecutor, rng: &mut DeterministicF32, rows: usize) -> Self {
        Self {
            rows,
            h: buffer(executor, &rng.fill(rows * DIMS.width(), -2.0, 2.0)),
            f: buffer(executor, &rng.fill(rows * DIMS.hidden, -0.5, 0.5)),
            partial: rng.fill(rows * DIMS.hc * INJECT_CHUNKS, -1.0, 1.0),
        }
    }

    fn combine(
        &self,
        executor: &MetalExecutor,
        kernels: &FlashNextKernels,
        weights: &HcWeights,
        work: &HcRowsScratch,
        inverse: bool,
    ) -> Result<(Buffer, Option<HcNorm>)> {
        let len = self.rows * DIMS.width();
        let out = buffer(executor, &vec![f32::NAN; len]);
        crate::metal_backend::write_f32_buffer(&work.inject, &self.partial)?;
        // Poison the whole row so a stale full-row read cannot pass.
        crate::metal_backend::write_f32_buffer(&work.normed, &vec![f32::NAN; len])?;
        let queue = executor.device().new_command_queue();
        let command = queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        let layout = with_qwen4_hc_inv_norm(inverse, || {
            encode_hc_combine_norm_rows(
                kernels,
                encoder,
                work,
                DIMS,
                self.rows,
                &self.h,
                &self.f,
                &out,
                Some(weights),
            )
        })?;
        encoder.end_encoding();
        commit_and_wait(command)?;
        Ok((out, layout))
    }
}

#[test]
#[ignore = "synthetic HC combine residual, inverse and bf16 mirror bits"]
fn hc_inv_norm_combine_bitwise() -> Result<()> {
    let executor = MetalExecutor::new()?;
    let mut kernels = FlashNextKernels::new(executor.device())?;
    let mut rng = DeterministicF32::new(0x4843_4901);
    let weights = projection_weights(&executor, &mut rng)?;
    let gain = read_f32_buffer(&weights.norm, DIMS.width())?;
    with_qwen4_prefill_fast(true, || -> Result<()> {
        with_qwen4_hc_inv_norm(true, || kernels.prepare_fast_prefill(executor.device()))?;
        for rows in [1, 31, 65, 2048] {
            metal::objc::rc::autoreleasepool(|| -> Result<()> {
                let case = Boundary::new(&executor, &mut rng, rows);
                let len = rows * DIMS.width();
                let old = scratch(&executor, rows, false);
                let new = scratch(&executor, rows, false);
                let run =
                    |work, inverse| case.combine(&executor, &kernels, &weights, work, inverse);
                let (reference, full) = with_qwen4_hc_flags([true], || run(&old, false))?;
                let (out, compact) = with_qwen4_hc_flags([true], || run(&new, true))?;
                assert_eq!(full, Some(HcNorm::Full));
                assert_eq!(compact, Some(HcNorm::Inverse));
                let h = read_f32_buffer(&out, len)?;
                assert!(h.iter().all(|v| v.is_finite()));
                assert_bits(&h, &read_f32_buffer(&reference, len)?, "residual");
                let mirror = |work: &HcRowsScratch| {
                    read_u16_buffer(
                        work.normed_bf16.as_ref().expect("invariant: test mirror"),
                        len + 32,
                    )
                };
                let got = mirror(&new)?;
                assert!(got[len..].iter().all(|&v| v == BF16_GUARD));
                assert!(got[..len].iter().all(|&v| v != BF16_GUARD));
                assert!(got == mirror(&old)?, "bf16 mirror rows={rows}");
                let inv = read_f32_buffer(&new.normed, len)?;
                assert!(inv[..rows * DIMS.hc]
                    .iter()
                    .all(|x| x.is_finite() && *x > 0.0));
                assert!(inv[rows * DIMS.hc..].iter().all(|v| v.is_nan()));
                for (i, n) in read_f32_buffer(&old.normed, len)?.into_iter().enumerate() {
                    let rebuilt = (h[i] * inv[i / DIMS.hidden]) * (1.0 + gain[i % DIMS.width()]);
                    assert_eq!(rebuilt.to_bits(), n.to_bits(), "norm rows={rows} i={i}");
                }
                if rows == 31 {
                    let (_, layout) = with_qwen4_hc_flags([false], || run(&new, true))?;
                    assert_eq!(layout, Some(HcNorm::Full));
                    assert_bits(
                        &read_f32_buffer(&new.normed, len)?,
                        &read_f32_buffer(&old.normed, len)?,
                        "mirror disabled",
                    );
                }
                Ok(())
            })?;
        }
        Ok(())
    })
}

fn run_site(
    executor: &MetalExecutor,
    kernels: &FlashNextKernels,
    weights: &HcWeights,
    scratch: &HcRowsScratch,
    rows: usize,
    h: &Buffer,
    x: &Buffer,
) -> Result<()> {
    let queue = executor.device().new_command_queue();
    let command = queue.new_command_buffer();
    let encoder = command.new_compute_command_encoder();
    with_fast_matmuls(true, || {
        encode_hc_mix_rows_contig_fast(
            kernels,
            executor,
            encoder,
            weights,
            scratch,
            DIMS,
            rows,
            h,
            x,
            None,
            None,
            #[cfg(feature = "devtools")]
            None,
        )
    })?;
    encoder.end_encoding();
    commit_and_wait(command)
}

#[test]
#[ignore = "synthetic HC projections require NAX reference pipelines"]
fn hc_down_flags_g0() -> Result<()> {
    let executor = card_executor()?;
    let mut kernels = FlashNextKernels::new(executor.device())?;
    kernels.prepare_fast_prefill(executor.device())?;
    let mut rng = DeterministicF32::new(0x0038_ab00);
    let weights = projection_weights(&executor, &mut rng)?;
    with_qwen4_prefill_fast(false, || {
        with_qwen4_hc_flags([true], || {
            assert!(!crate::runtime_flags::qwen4_hc_bf16_mirror());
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
                    run_site(&executor, &kernels, &weights, &scratch, rows, &h, &x)?;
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
                        if projected { 3 } else { 0 },
                        "injection GEMM count, rows={rows}, flags={flags:?}",
                    );
                    Ok((
                        read_f32_buffer(&x, rows * DIMS.hidden)?,
                        read_f32_buffer(&scratch.inject, rows * DIMS.hc * INJECT_CHUNKS)?,
                    ))
                })
            };
            let reference = run([false])?;
            let got = run([true])?;
            assert_bits(&got.0, &reference.0, "A shared down/mix input");
            assert_bits(&got.1, &reference.1, "A injection/fallback");
        }
        Ok(())
    })
}

#[test]
#[ignore = "synthetic FAST HC down tiles and masked row tails"]
fn hc_down_tile_bitwise() -> Result<()> {
    let mut executor = MetalExecutor::new()?;
    let mut kernels = FlashNextKernels::new(executor.device())?;
    kernels.prepare_fast_prefill(executor.device())?;
    let mut rng = DeterministicF32::new(0x4843_0064);
    let weights = projection_weights(&executor, &mut rng)?;
    let nax = executor.linear_nax_test_pipelines_available();
    // Hosted Metal without NAX still exercises the unchanged QMV fallback.
    let cases: &[(usize, bool)] = if nax {
        &[
            (31, true),
            (32, true),
            (33, false),
            (63, true),
            (64, true),
            (65, true),
            (1024, false),
            (1024, true),
            (1025, false),
            (2047, true),
            (2048, true),
        ]
    } else {
        &[(32, true)]
    };
    with_qwen4_prefill_fast(true, || -> Result<()> {
        let mut check = |executor: &MetalExecutor, rows, vector, wide_tile| -> Result<()> {
            let tiled = nax && rows >= 32;
            let count = rows * DIMS.lowrank * if tiled { 1 } else { DOWN_CHUNKS };
            let h = buffer(executor, &rng.fill(rows * DIMS.width(), -2.0, 2.0));
            let x = zeros(executor, rows * DIMS.hidden);
            let work = scratch(executor, rows, true);
            let run = |requested, expected| -> Result<Vec<f32>> {
                // Poison the destination before each run so missed rows cannot
                // inherit reference bits. SiLU reads down_partial without writing it.
                let guard = if tiled { 32 } else { 0 };
                crate::metal_backend::write_f32_buffer(
                    &work.down_partial,
                    &vec![f32::NAN; count + guard],
                )?;
                let paths = capture_dispatch_paths(|| {
                    with_qwen4_u8_flags([true, true, vector, true, true], || {
                        with_qwen4_hc_down_tile(requested, || {
                            run_site(executor, &kernels, &weights, &work, rows, &h, &x)
                        })
                    })
                })?;
                let suffix = if vector { "_vec" } else { "" };
                let path = format!("gemm_nax_u8_gs64_m{expected}n32{suffix} M={rows} N=256 K=8192");
                assert_eq!(paths.contains(&path), tiled, "{paths:?}");
                let reduce = format!("gemm_nax_u8_reduce M={rows} N=256 K=2");
                assert_eq!(paths.contains(&reduce), tiled && rows <= 1024, "{paths:?}");
                let mut down = read_f32_buffer(&work.down_partial, count + guard)?;
                assert!(down[count..].iter().all(|v| v.is_nan()), "{path}");
                down.truncate(count);
                assert!(down.iter().all(|v| v.is_finite()), "{path}");
                Ok(down)
            };
            let reference = run(32, 32)?;
            let candidate = run(64, wide_tile)?;
            assert_bits(
                &candidate,
                &reference,
                &format!("HC down rows={rows} vector={vector} tile={wide_tile}"),
            );
            Ok(())
        };
        for &(rows, vector) in cases {
            check(&executor, rows, vector, 64)?;
        }
        if nax {
            // Both loaders must retain the checked 32x32 plan, including split-K.
            executor.clear_hc_down_wide_pipelines();
            check(&executor, 1024, false, 32)?;
            check(&executor, 2048, true, 32)?;
        }
        Ok(())
    })
}
