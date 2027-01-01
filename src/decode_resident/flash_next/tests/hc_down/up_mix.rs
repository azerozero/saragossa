//! Replay one dense, seeded HC site. Compare the injection ABI before combine.
use super::*;
use crate::metal_backend::{capture_dispatch_paths, HcMixInput, HcUpMix};
use crate::runtime_flags::{with_qwen4_hc_up_mix, with_qwen4_ops, with_qwen4_u8_flags};

#[cfg(feature = "devtools")]
#[test]
fn hc_up_mix_load_plan_cpu() -> DiagResult {
    use crate::decode_resident::flash_next::weights::load_plan;
    use crate::qwen_loader::qwen4_exp::{fixture::resident_fixture, Qwen4ExpCheckpoint};

    let dir = tempfile::tempdir()?;
    resident_fixture(dir.path(), false, 3)?;
    let mut ckpt = Qwen4ExpCheckpoint::open_full(dir.path())?;
    // Advertise the eligible dimensions without building any permuted weights.
    ckpt.config.hc_count = DIMS.hc;
    ckpt.config.hidden = DIMS.hidden;
    ckpt.config.hc_lowrank = DIMS.lowrank;
    with_qwen4_prefill_fast(true, || {
        with_qwen4_ops(Default::default(), || {
            let plan = |enabled| {
                with_qwen4_hc_up_mix(enabled, || {
                    assert_eq!(
                        HcUpMix::requested(DIMS.hc, DIMS.hidden, DIMS.lowrank),
                        enabled
                    );
                    load_plan(&ckpt)
                        .into_iter()
                        .map(|s| (s.resident, s.transient))
                        .collect::<Vec<_>>()
                })
            };
            assert_eq!(plan(true), plan(false));
        })
    });
    Ok(())
}

fn fixture(
    run: impl FnOnce(&MetalExecutor, &FlashNextKernels, &HcWeights) -> Result<()>,
) -> Result<()> {
    with_qwen4_prefill_fast(true, || {
        with_qwen4_ops(Default::default(), || {
            with_qwen4_u8_flags([true; 5], || {
                let executor = MetalExecutor::new()?;
                let mut kernels = FlashNextKernels::new(executor.device())?;
                kernels.prepare_fast_prefill(executor.device())?;
                let mut rng = DeterministicF32::new(0x4843_5504);
                let source = LinearWeight::AffineQuantized(affine_quantized(
                    &mut rng,
                    DIMS.width(),
                    DIMS.lowrank,
                    0.1,
                    8,
                )?);
                let up = executor.resolve_linear_weight_buffers(&source, "hc_up_test")?;
                let up_mix = HcUpMix::prepare(&executor, &source, &up, None)?;
                assert_eq!(
                    up_mix.is_some(),
                    executor.linear_nax_test_pipelines_available()
                );
                let inject = rng.fill(DIMS.hc * DIMS.width(), -0.02, 0.02);
                let weights = HcWeights {
                    norm: buffer(&executor, &rng.fill(DIMS.width(), -0.2, 0.2)),
                    down: u8_weight(&executor, &mut rng, DIMS.lowrank, DIMS.width(), 0.02)?.0,
                    up,
                    up_mix,
                    inject: Some(buffer(&executor, &inject)),
                    inject_bf16: Some(executor.weight_buffer_from_f32_as_bf16(&inject)?),
                };
                run(&executor, &kernels, &weights)
            })
        })
    })
}

fn site(
    executor: &MetalExecutor,
    kernels: &FlashNextKernels,
    weights: &HcWeights,
    scratch: &HcRowsScratch,
    (h, norm): (&Buffer, Option<HcNorm>),
    rows: usize,
    enabled: bool,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let count = rows * DIMS.hidden;
    let x = buffer(executor, &vec![f32::NAN; count + 32]);
    crate::metal_backend::write_f32_buffer(
        &scratch.inject,
        &vec![f32::NAN; rows * DIMS.hc * INJECT_CHUNKS],
    )?;
    let queue = executor.device().new_command_queue();
    let command = queue.new_command_buffer();
    let encoder = command.new_compute_command_encoder();
    let paths = capture_dispatch_paths(|| {
        with_qwen4_hc_up_mix(enabled, || {
            encode_hc_mix_rows_contig_fast(
                kernels,
                executor,
                encoder,
                weights,
                scratch,
                DIMS,
                rows,
                h,
                &x,
                norm,
                None,
                #[cfg(feature = "devtools")]
                None,
            )
        })
    })?;
    encoder.end_encoding();
    commit_and_wait(command)?;
    let tiled = rows >= HcUpMix::MIN_ROWS && weights.up_mix.is_some();
    for (name, expected) in [
        ("flash_next_hc_up_mix", tiled && enabled),
        ("gemm_nax_u8_gs64_m64n64_vec_unroll", tiled && !enabled),
    ] {
        let path = format!("{name} M={rows} N=8192 K=256");
        assert_eq!(
            paths.iter().filter(|p| **p == path).count(),
            usize::from(expected),
            "{paths:?}"
        );
    }
    let mut output = read_f32_buffer(&x, count + 32)?;
    assert!(output[count..].iter().all(|v| v.is_nan()));
    output.truncate(count);
    let inject = read_f32_buffer(&scratch.inject, rows * DIMS.hc * INJECT_CHUNKS)?;
    assert!(output.iter().chain(&inject).all(|v| v.is_finite()));
    Ok((output, inject))
}

#[test]
#[ignore = "synthetic FAST HC site with seeded affine weights"]
fn hc_up_mix_site_bitwise() -> Result<()> {
    fixture(|executor, kernels, weights| {
        let mut rng = DeterministicF32::new(0x4843_0001);
        // Hosted Metal without NAX still checks the production fallback.
        let rows: &[usize] = if weights.up_mix.is_some() {
            &[1, 16, 17, 2047, 2048, 2049]
        } else {
            &[1, 16, 17, 32]
        };
        for &rows in rows {
            metal::objc::rc::autoreleasepool(|| -> Result<()> {
                let h = buffer(executor, &rng.fill(rows * DIMS.width(), -2.0, 2.0));
                let run = |enabled| {
                    let mut work = scratch(executor, rows, true);
                    if enabled && weights.up_mix.is_some() && rows >= HcUpMix::MIN_ROWS {
                        // A fallback or an accidental read/write cannot hide behind
                        // a full-sized up buffer left over from the reference.
                        work.up = zeros(executor, 1);
                    }
                    site(executor, kernels, weights, &work, (&h, None), rows, enabled)
                };
                let (x, inject) = run(false)?;
                let (mixed, injected) = run(true)?;
                assert_bits(&mixed, &x, "HC mixed");
                assert_bits(&injected, &inject, "HC injection partials");
                eprintln!(
                    "hc_up_mix rows={rows} fused={} bitwise ok",
                    weights.up_mix.is_some() && rows >= HcUpMix::MIN_ROWS
                );
                Ok(())
            })?;
        }
        Ok(())
    })
}

fn check_inverse_mix(
    executor: &MetalExecutor,
    kernels: &FlashNextKernels,
    weights: &HcWeights,
    case: &Boundary,
) -> Result<()> {
    let rows = case.rows;
    let tiled = weights.up_mix.is_some() && rows >= HcUpMix::MIN_ROWS;
    let chunks = if tiled { 1 } else { DOWN_CHUNKS };
    let run = |layout, fused| -> Result<_> {
        let mut work = scratch(executor, rows, true);
        if fused {
            work.up = zeros(executor, 1);
        }
        let (h, norm) =
            case.combine(executor, kernels, weights, &work, layout == HcNorm::Inverse)?;
        assert_eq!(norm, Some(layout));
        let (x, inject) = site(executor, kernels, weights, &work, (&h, norm), rows, fused)?;
        let down = read_f32_buffer(&work.down_partial, rows * DIMS.lowrank * chunks)?;
        assert!(down.iter().all(|v| v.is_finite()));
        Ok((down, inject, x))
    };
    // Exercise both epilogues on the same masked tile. Otherwise follow
    // production selection and vary only the layout across the boundary.
    let modes: &[bool] = if tiled && rows == 65 {
        &[false, true]
    } else {
        &[tiled]
    };
    for &fused in modes {
        let (down, inject, x) = run(HcNorm::Full, fused)?;
        let (got_down, got_inject, got_x) = run(HcNorm::Inverse, fused)?;
        let label = format!("rows={rows} fused={fused}");
        assert_bits(&got_down, &down, &format!("down {label}"));
        assert_bits(&got_inject, &inject, &format!("injection {label}"));
        assert_bits(&got_x, &x, &format!("mix {label}"));
    }
    Ok(())
}

#[test]
#[ignore = "synthetic HC inverse norm through down, injection and both mix paths"]
fn hc_inv_norm_up_mix_bitwise() -> Result<()> {
    let check = |executor: &MetalExecutor, kernels: &FlashNextKernels, weights: &HcWeights| {
        let mut rng = DeterministicF32::new(0x4843_4902);
        // Short rows force f32 QMV and injection even on NAX devices.
        // Cross a masked tile and the split-K cutoff on the tiled route.
        let rows: &[usize] = if weights.up_mix.is_some() {
            &[1, 31, 32, 65, 1025, 2048]
        } else {
            &[1, 31, 33]
        };
        for &rows in rows {
            metal::objc::rc::autoreleasepool(|| {
                let case = Boundary::new(executor, &mut rng, rows);
                check_inverse_mix(executor, kernels, weights, &case)
            })?;
        }
        Ok(())
    };
    with_qwen4_hc_inv_norm(true, || with_qwen4_hc_flags([true], || fixture(check)))
}

/// The real M < 32 site uses QMV. Exercise these masks in the epilogue
/// itself against the first M rows of a tiled FAST site as well.
#[test]
#[ignore = "synthetic FAST HC masked up fragments"]
fn hc_up_mix_masked_bitwise() -> Result<()> {
    fixture(|executor, kernels, weights| {
        let Some(up_mix) = &weights.up_mix else {
            return Ok(());
        };
        let mut rng = DeterministicF32::new(0x4843_0002);
        let work = scratch(executor, 32, true);
        let h = buffer(executor, &rng.fill(32 * DIMS.width(), -2.0, 2.0));
        let (reference, _) = site(executor, kernels, weights, &work, (&h, None), 32, false)?;
        let queue = executor.device().new_command_queue();
        for rows in [1, 16, 17] {
            let count = rows * DIMS.hidden;
            let x = buffer(executor, &vec![f32::NAN; 64 * DIMS.hidden]);
            let command = queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            up_mix.encode(
                executor,
                encoder,
                &work.low,
                HcMixInput::Normalized(&work.normed),
                &x,
                rows,
            )?;
            encoder.end_encoding();
            commit_and_wait(command)?;
            let output = read_f32_buffer(&x, 64 * DIMS.hidden)?;
            assert_bits(&output[..count], &reference[..count], "masked HC mixed");
            assert!(output[count..].iter().all(|v| v.is_nan()), "rows={rows}");
            eprintln!("hc_up_mix rows={rows} masked bitwise ok");
        }
        Ok(())
    })
}
