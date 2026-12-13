use super::*;
use crate::runtime_flags::qwen4_int8::{with_mode, with_sink_settings, SinkSettings};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn qwen4_int8_sink_budget_only_reserves_executable_routed_scratch() -> Result<()> {
    with_mode(PrefillInt8::AllExactG64DxKeepSink, || -> Result<()> {
        for theta in [16.0, f32::INFINITY] {
            with_sink_settings(
                SinkSettings {
                    n0: 37 + 2048,
                    theta,
                },
                || -> Result<()> {
                    assert!(!needs_routed_scratch(37, 2048, 1024)?);
                    assert!(!needs_routed_scratch(37, 2049, 1024)?); // replay remainder
                    assert!(needs_routed_scratch(37, 2050, 1024)?);
                    with_chunk(37 + 1024, 1024, || {
                        assert!(all_original());
                        assert!(!moe_enabled());
                        Ok(())
                    })
                },
            )?;
        }
        with_sink_settings(
            SinkSettings {
                n0: 16,
                theta: f32::INFINITY,
            },
            || {
                assert!(!needs_routed_scratch(0, 16, 16)?);
                assert!(!needs_routed_scratch(0, 17, 16)?);
                assert!(needs_routed_scratch(0, 18, 16)?);
                assert!(needs_routed_scratch(1, 16, 16)?);
                assert!(!needs_routed_scratch(0, 18, 1)?);
                assert!(!needs_routed_scratch(0, 0, 16)?);
                Ok(())
            },
        )
    })?;
    for mode in [
        PrefillInt8::Off,
        PrefillInt8::Dense,
        PrefillInt8::AllExactG64Dx,
        PrefillInt8::AllExactG64DxKeep,
    ] {
        with_mode(mode, || -> Result<()> {
            with_sink_settings(
                SinkSettings {
                    n0: usize::MAX,
                    theta: f32::INFINITY,
                },
                || {
                    assert_eq!(needs_routed_scratch(0, 1024, 1024)?, mode.moe());
                    Ok(())
                },
            )
        })?;
    }
    Ok(())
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

#[test]
#[ignore = "sink mask and bitwise row select; GPU/CPU lock required"]
fn qwen4_int8_sink_mask_and_row_select_gpu() -> TestResult {
    let executor = MetalExecutor::new()?;
    let (m, k, n) = (7, 16, 259);
    let mut x = vec![0.0_f32; m * k];
    x[2 * k..3 * k].fill(-3.0); // ratio 1
    x[3 * k] = -4.0; // ratio 4
    x[4 * k..5 * k].fill(1.0); // ratio 1
    x[5 * k] = 1e30; // ratio 4 without square overflow
    x[6 * k] = 1e-30; // ratio 4 without square underflow
    let input = executor.int8_upload(&x)?;
    for (first, theta, expected) in [
        (0, f32::INFINITY, vec![0; m]),
        (1, 2.0, vec![1, 0, 0, 1, 0, 1, 1]),
        (0, 4.0, vec![0; m]), // strict >, not >=
        (0, 0.5, vec![0, 0, 1, 1, 1, 1, 1]),
        (m, f32::INFINITY, vec![1; m]),
    ] {
        let original: Vec<u32> = (0..m * n + 5)
            .map(|i| [0x80000000, 0x7fc01234, 0x3f800000, i as u32][i % 4])
            .collect();
        let other: Vec<u32> = (0..m * n + 5)
            .map(|i| 0xff800000_u32.wrapping_add(i as u32))
            .collect();
        let source = executor.int8_upload(&original)?;
        let output = executor.int8_upload(&other)?;
        let mut mask = None;
        run(&executor, |encoder| {
            let selected = executor.encode_qwen4_sink_mask(
                encoder,
                &input,
                m,
                k,
                first,
                theta,
                "sink_test_mask",
            )?;
            executor.encode_qwen4_sink_select(encoder, &selected, &source, &output, m, n)?;
            mask = Some(selected);
            Ok(())
        })?;
        let mask = mask.ok_or("missing sink mask")?;
        assert_eq!(read_shared::<u32>(&mask, 0, m)?, expected);
        let got = read_shared::<u32>(&output, 0, other.len())?;
        for (row, &selected) in expected.iter().enumerate().take(m) {
            let range = row * n..(row + 1) * n;
            let expected_row = if selected != 0 {
                &original[range.clone()]
            } else {
                &other[range.clone()]
            };
            assert_eq!(&got[range], expected_row);
        }
        assert_eq!(
            got[m * n..],
            other[m * n..],
            "select wrote past the last row"
        );
    }
    // Cover several SIMD groups, more than one element per lane, and a ragged
    // K; the last column must participate in both reductions.
    for k in [257, 1024] {
        let mut x = vec![1.0_f32; 2 * k];
        x[k..].fill(0.0);
        x[2 * k - 1] = -1.0;
        let input = executor.int8_upload(&x)?;
        let mut mask = None;
        run(&executor, |encoder| {
            mask = Some(executor.encode_qwen4_sink_mask(
                encoder,
                &input,
                2,
                k,
                0,
                4.0,
                "sink_test_wide_mask",
            )?);
            Ok(())
        })?;
        assert_eq!(
            read_shared::<u32>(&*mask.ok_or("missing wide mask")?, 0, 2)?,
            vec![0, 1]
        );
    }
    with_mode(PrefillInt8::AllExactG64DxKeepSink, || {
        with_sink_settings(
            SinkSettings {
                n0: 4,
                theta: f32::INFINITY,
            },
            || {
                let mut mask = None;
                with_chunk(3, m, || {
                    run(&executor, |encoder| {
                        mask = executor.qwen4_sink_mask(
                            encoder,
                            &input,
                            m,
                            k,
                            "sink_test_position",
                        )?;
                        Ok(())
                    })
                })?;
                assert_eq!(
                    read_shared::<u32>(&*mask.ok_or("missing position mask")?, 0, m)?,
                    vec![1, 0, 0, 0, 0, 0, 0]
                );
                Ok::<_, Box<dyn std::error::Error>>(())
            },
        )
    })?;
    Ok(())
}

#[test]
fn qwen4_int8_sink_scope_restores_on_error() -> Result<()> {
    with_mode(PrefillInt8::AllExactG64DxKeepSink, || {
        with_sink_settings(SinkSettings { n0: 8, theta: 16.0 }, || {
            let failed: Result<()> = with_chunk(4, 4, || {
                assert!(all_original());
                assert!(!dense_enabled() && !moe_enabled());
                Err(InferError::Config("test failure".into()))
            });
            assert!(failed.is_err());
            assert!(!all_original());
            assert!(!dense_enabled() && !moe_enabled());
            with_chunk(7, 4, || {
                assert!(!all_original());
                assert!(dense_enabled() && moe_enabled());
                assert_eq!(POSITION.with(Cell::get), 7);
                Ok(())
            })?;
            with_sink_settings(
                SinkSettings {
                    n0: 8,
                    theta: f32::INFINITY,
                },
                || {
                    with_chunk(8, 4, || {
                        assert!(!active()?);
                        Ok(())
                    })
                },
            )
        })
    })
}
