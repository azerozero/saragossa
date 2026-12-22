//! Exercise the full grouped encoder with known, deliberately skewed routes.
use super::*;
use crate::linear_attention::tests::DeterministicF32;
use crate::runtime_flags::{with_qwen4_moe_seg, with_qwen4_prefill_fast};

const E: usize = 256;
const H: usize = 2048;
const I: usize = 512;
const GUARD: u32 = 0x7fc0_dead;

fn experts(ex: &MetalExecutor, n: usize, k: usize, seed: u32) -> Result<StackedAffineBuffers> {
    // All three weights have a nonzero view offset and independent packed codes.
    let mut state = seed;
    let packed = (0..4 + E * n * k / 8)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state ^ state.rotate_left(13)
        })
        .collect::<Vec<_>>();
    let mut rng = DeterministicF32::new(u64::from(seed));
    let scales = rng.fill(8 + E * n * k / 64, 0.002, 0.004);
    let biases = scales.iter().map(|s| -7.5 * s).collect::<Vec<_>>();
    Ok(StackedAffineBuffers {
        packed: ex.weight_buffer_from_u32(&packed)?,
        packed_offset: 16,
        scales: ex.weight_buffer_from_f32_as_bf16(&scales)?,
        scales_offset: 16,
        biases: ex.weight_buffer_from_f32_as_bf16(&biases)?,
        biases_offset: 16,
        experts: E,
        out_dim: n,
        in_dim: k,
        packed_cols: k / 8,
        group_size: 64,
        bits: 4,
        groups: k / 64,
    })
}

fn weights(ex: &MetalExecutor) -> Result<MetalMoeSharedWeights> {
    let dense = |out_dim, in_dim, values: &[f32]| -> Result<_> {
        Ok(MetalLinearWeightBuffers::Dense {
            rhs: ex.buffer_from_slice(values, "seg dense")?,
            rhs_bf16: None,
            out_dim,
            in_dim,
        })
    };
    let mut router = vec![0.0; E * H];
    for e in 0..E {
        router[e * H + e] = 1.0;
    }
    // Zero shared output keeps the error metric sensitive to routed values.
    let zeros = vec![0.0; 64 * H];
    Ok(MetalMoeSharedWeights {
        router: dense(E, H, &router)?,
        stacked: StackedMoeBuffers {
            gate: experts(ex, I, H, 5)?,
            up: experts(ex, I, H, 11)?,
            down: experts(ex, H, I, 19)?,
        },
        shared_gate: dense(1, H, &zeros[..H])?,
        shared_gate_proj: dense(64, H, &zeros)?,
        shared_up_proj: dense(64, H, &zeros)?,
        shared_down_proj: dense(H, 64, &zeros)?,
    })
}

fn run(
    ex: &MetalExecutor,
    weights: &MetalMoeSharedWeights,
    input: &BufferRef,
    rows: usize,
    seg: bool,
) -> Result<Vec<f32>> {
    let len = rows * H;
    let out = ex.buffer_from_slice(&vec![f32::from_bits(GUARD); len + 32], "seg output")?;
    let before = moe_seg_calls();
    let tiled = moe_coop_tiled_trace_for_test();
    with_qwen4_moe_seg(seg, || -> Result<()> {
        let cb = ex.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(enc);
        let mut owned = Vec::new();
        ex.encode_moe_shared_rows_coop(
            enc,
            &mut owned,
            input,
            None,
            &out,
            rows,
            H,
            weights,
            8,
            true,
            true,
            None,
            #[cfg(feature = "devtools")]
            None,
        )?;
        guard.end();
        commit_and_wait(cb)
    })?;
    assert_eq!(moe_seg_calls() - before, usize::from(seg), "rows={rows}");
    assert_eq!(moe_coop_tiled_trace_for_test() - tiled, usize::from(!seg));
    let mut values = read_f32_buffer(&out, len + 32)?;
    assert!(values[len..].iter().all(|v| v.to_bits() == GUARD));
    values.truncate(len);
    assert!(values.iter().all(|v| v.is_finite()));
    Ok(values)
}

fn compare(rows: usize, reference: &[f32], actual: &[f32]) {
    let (mut l2, mut error, mut abs, mut max) = (0.0, 0.0, 0.0, 0.0_f64);
    let mut changed = 0;
    for (&x, &y) in reference.iter().zip(actual) {
        let delta = (f64::from(x) - f64::from(y)).abs();
        l2 += f64::from(x).powi(2);
        error += delta * delta;
        abs += delta;
        max = max.max(delta);
        changed += usize::from(x.to_bits() != y.to_bits());
    }
    let count = reference.len() as f64;
    let rms = (l2 / count).sqrt();
    let rel = (error / l2).sqrt();
    eprintln!(
        "moe_seg rows={rows} changed={changed}/{} ref_rms={rms:.7e} rel_l2={rel:.7e} mean_abs={:.7e} max_abs={max:.7e}",
        reference.len(), abs / count
    );
    // The compact path rounds SwiGLU intermediates and down products to bf16.
    assert!(rms > 0.0 && rel <= 0.01 && max <= 0.05 * rms, "rows={rows}");
}

#[test]
#[ignore = "synthetic Metal: Qwen4 u4 segmented MoE requires MPP"]
fn qwen4_moe_seg_matches_grouped() -> Result<()> {
    let Some(ex) = with_qwen4_prefill_fast(true, || with_qwen4_moe_seg(true, test_executor))?
    else {
        assert!(
            !crate::runtime_flags::qwen4_prefill_moe_seg(),
            "Metal required"
        );
        return Ok(());
    };
    if !ex.na_library_available_for_test() {
        // The workflow also runs on macOS 15. An explicit local request must
        // fail if even the baseline MPP library could not be compiled.
        assert!(
            !crate::runtime_flags::qwen4_prefill_moe_seg(),
            "MPP required"
        );
        return Ok(());
    }
    let weights = weights(&ex)?;
    let mut rng = DeterministicF32::new(0x35b8);
    with_qwen4_prefill_fast(true, || {
        with_fast_matmuls(true, || -> Result<()> {
            // Reuse the executor after the largest chunk with a short, ragged tail.
            for rows in [1024, 1153, 2048, 3072, 4095, 8192, 1153] {
                let mut input = rng.fill(rows * H, -1.0, 1.0);
                for (t, token) in input.chunks_exact_mut(H).enumerate() {
                    token[..E].fill(0.0);
                    // Expert zero is hot, some are empty and the last has one row.
                    token[0] = 2.0;
                    for rank in 1..8 {
                        let e = if t == 0 && rank == 1 {
                            255
                        } else {
                            1 + (t * 97 + rank * 31) % 247
                        };
                        token[e] = 2.0 - rank as f32 * 0.125;
                    }
                }
                let input = ex.buffer_from_slice(&input, "seg input")?;
                let reference = run(&ex, &weights, &input, rows, false)?;
                let actual = run(&ex, &weights, &input, rows, true)?;
                compare(rows, &reference, &actual);
            }
            Ok(())
        })
    })
}
