//! Compare the complete three-dispatch op to the original Metal encoders.
//! The router is an identity on the first 256 inputs, including boundary ties.

use super::*;
use crate::metal_backend::ops::{
    moe::{decode::Decode, oracle},
    shadow,
};
use crate::metal_backend::tests::moe_segments;
use crate::runtime_flags::with_qwen4_moe_decode;

const H: usize = 2048;

#[test]
#[ignore = "synthetic Metal affine MoE decode, both math modes"]
fn moe_decode_ar_bitwise() -> Result<()> {
    check(1)
}

#[test]
#[ignore = "synthetic Metal two-row affine MoE decode, both math modes"]
fn moe_decode_verify_bitwise() -> Result<()> {
    check(2)
}

fn check(rows: usize) -> Result<()> {
    for fast in [true, false] {
        with_metal_fast_math_override(fast, || -> Result<()> {
            let ex = with_qwen4_moe_decode(true, MetalExecutor::new_for_flash_next)?;
            let w = moe_segments::with_shared_u8(&ex, moe_segments::weights(&ex)?)?;
            let residual = ex.buffer_from_slice(&inputs(rows * H, 0), "verify residual")?;
            check_declines(&ex, &w, &residual, rows)?;
            for case in 0..4 {
                let mut x = inputs(rows * H, 0);
                for (row, token) in x.chunks_exact_mut(H).enumerate() {
                    token[256] = [0.0, -0.5, 0.125, 0.5][case];
                    for (id, value) in token[..256].iter_mut().enumerate() {
                        let j = (id * 73 + row * 17) % 256;
                        *value = match case {
                            0 => {
                                if id % 2 == 0 {
                                    -0.0
                                } else {
                                    0.0
                                }
                            }
                            1 => (j % 7) as f32,
                            2 => f32::from_bits(1.0_f32.to_bits() + (j % 37) as u32),
                            _ => *value,
                        };
                    }
                }
                check_case(&ex, &w, &x, (rows == 2).then_some(&residual), case)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn check_declines(
    ex: &MetalExecutor,
    w: &MetalMoeSharedWeights,
    input: &BufferRef,
    rows: usize,
) -> Result<()> {
    let output = guarded(ex, rows * H)?;
    let short = guarded(ex, 1)?;
    let cb = ex.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let encode = |top_k, out: &BufferRef| {
        Decode {
            input,
            output: out,
            weights: w,
            hidden: H,
            top_k,
            residual: (rows == 2).then_some(input),
        }
        .try_encode(
            ex,
            enc,
            #[cfg(feature = "devtools")]
            None,
        )
    };
    let paths = capture_dispatch_paths(|| {
        assert!(!encode(7, &output)?);
        assert!(!crate::runtime_flags::metal_flags::with_moe_shared_u8(
            false,
            || encode(8, &output)
        )?);
        assert!(matches!(encode(8, &short), Err(InferError::Dimension(_))));
        Ok(())
    })?;
    enc.end_encoding();
    assert!(paths.is_empty(), "a refusal must precede the router");
    Ok(())
}

fn check_case(
    ex: &MetalExecutor,
    w: &MetalMoeSharedWeights,
    x: &[f32],
    residual: Option<&Buffer>,
    case: usize,
) -> Result<()> {
    let rows = x.len() / H;
    let input = ex.buffer_from_slice(x, "decode input")?;
    let reference = guarded(ex, x.len())?;
    let candidate = guarded(ex, x.len())?;
    let op = Decode {
        input: &input,
        output: &candidate,
        weights: w,
        hidden: H,
        top_k: 8,
        residual: residual.map(|b| b.as_ref()),
    };
    let mut owned = Vec::new();
    let baseline = with_qwen4_moe_decode(false, || {
        shadow::capture(|| {
            let cb = ex.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            let _scope = install_dispatch_barrier_scope();
            let paths = capture_dispatch_paths(|| {
                if let Some(res) = residual {
                    ex.encode_moe_shared_buffers_verify_rows(
                        enc,
                        &mut owned,
                        &input,
                        res,
                        &reference,
                        rows,
                        H,
                        w,
                        8,
                        true,
                        None,
                        #[cfg(feature = "devtools")]
                        None,
                    )
                } else {
                    ex.encode_moe_shared_buffers_staged(
                        enc,
                        &mut owned,
                        &input,
                        None,
                        &reference,
                        H,
                        w,
                        8,
                        true,
                        #[cfg(feature = "devtools")]
                        None,
                    )
                }
            })?;
            // NOTE: No pool is leased. Fetch the original memoized scratch before
            // another call can overwrite the per-rank products.
            if rows == 1 {
                let s = ex.allocate_moe_shared_scratch(8, 256, 512, H, 512)?;
                shadow::save(
                    ex,
                    enc,
                    &[
                        ("logits", &s.router, 256),
                        ("ids", &s.indices, 8),
                        ("scores", &s.scores, 8),
                        ("shared_gate", &s.shared_gate, 1),
                        ("hidden", &s.hidden, 8 * 512),
                        ("shared_hidden", &s.shared_hidden, 512),
                        ("down", &s.down, 8 * H),
                        ("shared_down", &s.shared_down, H),
                    ],
                )?;
            } else {
                let shape = ex.check_moe_shared_buffer_shapes(H, w, 8)?;
                let s = ex.allocate_moe_shared_rows_scratch(rows, 8, &shape, None)?;
                let routed = ex.private_f32_buffer(rows * 8 * 512, "moe_shared_rows_hidden")?;
                shadow::save(
                    ex,
                    enc,
                    &[
                        ("logits", &s.router, rows * 256),
                        ("ids", &s.indices, rows * 8),
                        ("scores", &s.scores, rows * 8),
                        ("shared_gate", &s.shared_gate, rows),
                        ("hidden", &routed, rows * 8 * 512),
                        ("shared_hidden", &s.shared_hidden, rows * 512),
                        ("down", &s.down, rows * 8 * H),
                        ("shared_down", &s.shared_down, rows * H),
                    ],
                )?;
            }
            enc.end_encoding();
            commit_and_wait(cb)?;
            Ok(paths)
        })
    })?;
    // The verifier emits a label for the whole graph in addition to the kernels.
    let launches = baseline
        .output
        .iter()
        .filter(|path| !path.starts_with("moe_shared_verify_rows "))
        .count();
    assert_eq!(launches, 7, "{:?}", baseline.output);
    assert!(baseline
        .output
        .iter()
        .any(|p| p.starts_with("affine_gather_qmv_fast_u4_")));
    assert!(!baseline
        .output
        .iter()
        .any(|p| p.starts_with("moe_down_combine ")));
    let folded = shadow::capture(|| {
        let cb = ex.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let _scope = install_dispatch_barrier_scope();
        let paths = capture_dispatch_paths(|| {
            assert!(
                op.try_encode(
                    ex,
                    enc,
                    #[cfg(feature = "devtools")]
                    None,
                )?,
                "unexpected decline"
            );
            Ok(())
        })?;
        enc.end_encoding();
        commit_and_wait(cb)?;
        Ok(paths)
    })?;
    assert_eq!(folded.output.len(), 3, "{:?}", folded.output);
    assert!(folded.output[1].starts_with("moe_select_swiglu "));
    assert!(folded.output[2].starts_with("moe_down_combine "));
    assert_eq!(baseline.words.len(), 8);
    assert_eq!(folded.words.len(), 6);
    for ((name, old), (key, new)) in baseline.words.iter().zip(&folded.words) {
        assert_eq!(name, key);
        assert_eq!(old.len(), new.len(), "{name}");
        for (index, (a, b)) in old.iter().zip(new).enumerate() {
            assert_eq!(a, b, "{name} case {case} word {index}");
        }
    }
    compare(&reference, &candidate, x.len(), "folded MoE")?;
    let y = read_f32_buffer(&candidate, x.len())?;
    assert!(y.iter().all(|v| v.is_finite()));
    let initial = residual.map(|r| read_f32_buffer(r, x.len())).transpose()?;
    for (row, token) in x.chunks_exact(H).enumerate() {
        let (ids, scores) = oracle::routes(&token[..256]);
        assert_eq!(&folded.words[1].1[row * 8..][..8], &ids);
        if case == 0 {
            // NOTE: Uniform weights and a zero scalar make exp and the scaling
            // exact on both devices. All other cases require the GPU's bits.
            assert_eq!(
                &folded.words[2].1[row * 8..][..8],
                &scores.map(f32::to_bits)
            );
            for col in 0..H {
                let i = row * H + col;
                let down = std::array::from_fn(|s| {
                    f32::from_bits(baseline.words[6].1[(row * 8 + s) * H + col])
                });
                let shared = f32::from_bits(baseline.words[7].1[i]);
                let acc = initial.as_ref().map_or(0.0, |v| v[i]);
                let want = oracle::combine(acc, down, scores, shared, 0.0, false);
                assert_eq!(want.to_bits(), y[i].to_bits(), "ordered sum {i}");
            }
        }
    }
    Ok(())
}
