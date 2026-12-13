//! Mixed-row dispatch identities on identical inputs, independent of the
//! all-positional chunk shortcut used by the real-prompt endpoint test.
use super::*;
use crate::runtime_flags::qwen4_int8::{with_sink_settings, SinkSettings};

fn input_rows(m: usize, k: usize) -> Vec<f32> {
    let mut x: Vec<_> = (0..m * k)
        .map(|i| 0.123 + (i % 37) as f32 * 0.0007)
        .collect();
    x[k..2 * k].fill(0.0);
    x[3 * k..4 * k].fill(0.0);
    x[3 * k + k - 1] = -2.0;
    x
}

fn assert_selection(got: &[u32], original: &[u32], int8: &[u32], m: usize, n: usize) {
    assert_eq!(got.len(), m * n);
    for row in 0..m {
        let expected = if row == 0 || row == 3 { original } else { int8 };
        assert_eq!(
            &got[row * n..(row + 1) * n],
            &expected[row * n..(row + 1) * n],
            "row {row}"
        );
    }
}

#[test]
#[ignore = "mixed dense sink dispatch identity; GPU/CPU lock required"]
fn qwen4_int8_sink_dense_mixed_rows() -> TestResult {
    let executor = MetalExecutor::new()?;
    let (m, k, n) = (35, 256, 128);
    let input = executor.int8_upload(&input_rows(m, k))?;
    for gs in [64, 128] {
        let source = weight(n, k, 8, gs, 3)?;
        let target = executor.resolve_linear_weight_buffers(
            &LinearWeight::AffineQuantized(source.clone()),
            "sink_dense_test",
        )?;
        with_mode(PrefillInt8::AllExactG64DxKeepSink, || {
            executor.prepare_qwen4_int8_dense(&[source], &[(&target, 0)])
        })?;
        let execute = |selected| -> Result<Vec<u32>> {
            let output = executor.int8_upload(&vec![0.0_f32; m * n])?;
            with_mode(selected, || {
                with_sink_settings(SinkSettings { n0: 4, theta: 4.0 }, || {
                    with_row_exact_matmuls(|| {
                        super::super::sink::with_chunk(3, m, || {
                            run(&executor, |encoder| {
                                executor.encode_matmul_weight_buffers(
                                    encoder, &input, m, k, &target, &output, false,
                                )?;
                                Ok(())
                            })
                        })
                    })
                })
            })?;
            read_shared::<u32>(&output, 0, m * n)
        };
        let original = execute(PrefillInt8::Off)?;
        let int8 = execute(PrefillInt8::AllExactG64DxKeep)?;
        let mixed = execute(PrefillInt8::AllExactG64DxKeepSink)?;
        assert_selection(&mixed, &original, &int8, m, n);
    }
    Ok(())
}

#[test]
#[ignore = "mixed routed sink dispatch and route identity; GPU/CPU lock required"]
fn qwen4_int8_sink_moe_mixed_tokens() -> TestResult {
    let executor = MetalExecutor::new()?;
    let (m, k, experts, top_k) = (67, 256, 3, 2);
    let dense = |n: usize| -> Result<MetalLinearWeightBuffers> {
        Ok(MetalLinearWeightBuffers::Dense {
            rhs: executor.int8_upload(&vec![0.0_f32; n * k])?,
            rhs_bf16: None,
            out_dim: n,
            in_dim: k,
        })
    };
    let mut sources = Vec::new();
    for seed in [3, 7, 11] {
        sources.push(
            (0..experts)
                .map(|e| moe_weight(k, k, seed + e as u32, true))
                .collect::<Result<Vec<_>>>()?,
        );
    }
    // Shared projections stay on the original path in this test, so the
    // comparison isolates whole-token routed selection after weighted combine.
    let shared = executor.resolve_linear_weight_buffers(
        &LinearWeight::AffineQuantized(weight(k, k, 8, 64, 19)?),
        "sink_shared_test",
    )?;
    let weights = MetalMoeSharedWeights {
        router: dense(experts)?,
        shared_gate: dense(1)?,
        shared_gate_proj: shared.clone(),
        shared_up_proj: shared.clone(),
        shared_down_proj: shared,
        stacked: StackedMoeBuffers {
            gate: stack(&executor, &sources[0])?,
            up: stack(&executor, &sources[1])?,
            down: stack(&executor, &sources[2])?,
        },
    };
    with_mode(PrefillInt8::AllExactG64DxKeepSink, || {
        executor.prepare_qwen4_int8_moe(&weights)
    })?;
    let input = executor.int8_upload(&input_rows(m, k))?;
    let residual = executor.int8_upload(&vec![0.0_f32; m * k])?;
    let execute = |selected| -> TestResult<(Vec<u32>, Vec<u32>)> {
        let output = executor.int8_upload(&vec![0.0_f32; m * k])?;
        with_mode(selected, || {
            with_sink_settings(SinkSettings { n0: 4, theta: 4.0 }, || {
                with_row_exact_matmuls(|| {
                    super::super::sink::with_chunk(3, m, || {
                        run(&executor, |encoder| {
                            if selected == PrefillInt8::Off
                                && crate::runtime_flags::qwen4_int8::prefill_coop_enabled()
                                && executor.shared_rows_coop_ready(&weights)
                            {
                                executor.encode_moe_shared_rows_coop(
                                    encoder,
                                    &mut Vec::new(),
                                    &input,
                                    None,
                                    &output,
                                    m,
                                    k,
                                    &weights,
                                    top_k,
                                )
                            } else {
                                executor.encode_moe_shared_buffers_verify_rows(
                                    encoder,
                                    &mut Vec::new(),
                                    &input,
                                    &residual,
                                    &output,
                                    m,
                                    k,
                                    &weights,
                                    top_k,
                                )
                            }
                        })
                    })
                })
            })
        })?;
        let indices = executor.private_u32_buffer(m * top_k, "moe_shared_rows_indices")?;
        Ok((
            read_shared::<u32>(&output, 0, m * k)?,
            download::<u32>(&executor, &indices, m * top_k)?,
        ))
    };
    let (original, route) = execute(PrefillInt8::Off)?;
    let (int8, int8_route) = execute(PrefillInt8::AllExactG64DxKeep)?;
    let (mixed, sink_route) = execute(PrefillInt8::AllExactG64DxKeepSink)?;
    assert_eq!(sink_route, route);
    assert_eq!(sink_route, int8_route);
    assert_selection(&mixed, &original, &int8, m, k);
    Ok(())
}
