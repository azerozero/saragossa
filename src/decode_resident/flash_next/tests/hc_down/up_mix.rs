//! Replay one dense, seeded HC site. Compare the injection ABI before combine.
use super::*;
use crate::metal_backend::{capture_dispatch_paths, HcUpMix};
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
    ckpt.config.experts = 256;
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
            use crate::runtime_flags::with_qwen4_prefill_no_cast;
            let baseline = with_qwen4_prefill_no_cast(false, || plan(true));
            assert_eq!(baseline, with_qwen4_prefill_no_cast(false, || plan(false)));
            let cached = with_qwen4_prefill_no_cast(true, || plan(true));
            assert_eq!(baseline.len(), cached.len());
            let trunk = 3..3 + ckpt.config.layer_kinds.len();
            let injection = (DIMS.hc * DIMS.width() * 2) as u64;
            for (i, (&(resident, transient), &actual)) in baseline.iter().zip(&cached).enumerate() {
                let router = if trunk.contains(&i) { 1_u64 << 20 } else { 0 };
                assert_eq!(
                    actual,
                    (
                        resident + router,
                        transient + router.saturating_sub(injection)
                    ),
                    "load stage {i}"
                );
            }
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
    h: &Buffer,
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
                false,
                None,
                #[cfg(feature = "devtools")]
                None,
            )
            .map(|_| ())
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
                    site(executor, kernels, weights, &work, &h, rows, enabled)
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
        let (reference, _) = site(executor, kernels, weights, &work, &h, 32, false)?;
        let queue = executor.device().new_command_queue();
        for rows in [1, 16, 17] {
            let count = rows * DIMS.hidden;
            let x = buffer(executor, &vec![f32::NAN; 64 * DIMS.hidden]);
            let command = queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            up_mix.encode(executor, encoder, &work.low, [&work.normed, &x], rows, None)?;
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
