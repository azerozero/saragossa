//! Compare the complete three-dispatch op to the original Metal encoders.
//! The router is an identity on the first 256 inputs, including boundary ties.

use super::*;
use crate::metal_backend::ops::moe::{
    decode::{Decode, Scratch},
    oracle,
};
use crate::metal_backend::profiling::TEST_DISPATCHES;
use crate::runtime_flags::metal_flags::with_private_scratch_override;

mod probes;
#[cfg(feature = "devtools")]
mod replay;

use crate::metal_backend::tests::moe_segments;
use crate::runtime_flags::with_qwen4_moe_decode;

const H: usize = 2048;

#[test]
#[ignore = "synthetic Metal affine MoE decode, both math modes"]
fn moe_decode_ar_bitwise() -> Result<()> {
    with_qwen4_moe_decode(true, || with_private_scratch_override(false, || check(1)))
}

#[test]
#[ignore = "synthetic Metal implicit MoE decode versus seven legacy launches"]
fn moe_decode_default_bitwise() -> Result<()> {
    assert_eq!(crate::runtime_flags::qwen4_moe_decode_override(), None);
    // Let both construction and the three-launch candidate use the default.
    // Only the seven-launch reference inside check_case overrides the flag.
    with_private_scratch_override(false, || check(1))
}

#[test]
#[ignore = "synthetic Metal two-row affine MoE decode, both math modes"]
fn moe_decode_verify_bitwise() -> Result<()> {
    with_qwen4_moe_decode(true, || {
        with_private_scratch_override(false, || with_row_exact_matmuls(|| check(2)))
    })
}

fn check(rows: usize) -> Result<()> {
    let mut result = Ok(());
    for fast in [true, false] {
        let mode = with_metal_fast_math_override(fast, || -> Result<()> {
            let ex = MetalExecutor::new_for_flash_next()?;
            let w = moe_segments::with_shared_u8(&ex, moe_segments::weights(&ex)?)?;
            let residual = ex.buffer_from_slice(&inputs(rows * H, 0), "verify residual")?;
            assert!(ex.moe_decode.is_some(), "folded pipelines missing");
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
        });
        // A fast-math mismatch still needs the precise control in the same log.
        // Keep the first error even when the second mode passes.
        eprintln!("MoE rows={rows} fast_math={fast} result={mode:?}");
        result = result.and(mode);
    }
    result
}

fn submit(
    ex: &MetalExecutor,
    run: impl FnOnce(&ComputeCommandEncoderRef) -> Result<()>,
) -> Result<()> {
    let cb = ex.queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    let _scope = install_dispatch_barrier_scope();
    run(guard.encoder())?;
    guard.end();
    commit_and_wait(cb)
}

fn encode(
    ex: &MetalExecutor,
    op: Decode<'_>,
    pool: Option<&mut ScratchPool>,
) -> Result<Vec<String>> {
    let mut owned = Vec::new();
    capture_dispatch_paths(|| submit(ex, |enc| op.encode(ex, enc, &mut owned, true, pool, None)))
}

fn fields(s: &Scratch, rows: usize) -> [(&'static str, &BufferRef, usize); 6] {
    [
        ("logits", &s.logits, rows * 256),
        ("ids", &s.ids, rows * 8),
        ("scores", &s.scores, rows * 8),
        ("shared_gate", &s.scalar, rows),
        ("hidden", &s.hidden, rows * 8 * 512),
        ("shared_hidden", &s.shared_hidden, rows * 512),
    ]
}

fn snapshot(s: &Scratch, rows: usize) -> Result<Vec<Vec<u32>>> {
    fields(s, rows)
        .into_iter()
        .map(|(_, buffer, n)| read_u32_buffer(buffer, n))
        .collect()
}

fn poison(s: &Scratch, rows: usize, ids: &[u32]) -> Result<()> {
    for (name, buffer, n) in fields(s, rows) {
        // NOTE: Keep a missed ID in bounds even if down consumes it.
        let words = if name == "ids" {
            ids.iter().map(|id| id ^ 255).collect()
        } else {
            vec![GUARD; n]
        };
        write_u32_buffer(buffer, &words)?;
    }
    Ok(())
}

fn mismatch(old: &[u32], new: &[u32]) -> Option<usize> {
    assert_eq!(old.len(), new.len());
    old.iter().zip(new).position(|(a, b)| a != b)
}

fn difference(old: &[u32], new: &[u32]) -> String {
    let Some(i) = mismatch(old, new) else {
        return "identical".into();
    };
    let count = old.iter().zip(new).filter(|(a, b)| a != b).count();
    format!(
        "{count}/{} differ, first={i} {:#010x} -> {:#010x}",
        old.len(),
        old[i],
        new[i]
    )
}

#[test]
fn word_diagnostic_distinguishes_poison_and_rounding() {
    let old = [0, 1.0_f32.to_bits()];
    assert_eq!(difference(&old, &old), "identical");
    assert_eq!(
        difference(&old, &[0, GUARD]),
        "1/2 differ, first=1 0x3f800000 -> 0x7fc0dead"
    );
    assert_eq!(
        difference(&old, &[0x8000_0000, old[1] + 1]),
        "2/2 differ, first=0 0x00000000 -> 0x80000000"
    );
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
    // NOTE: Read shared scratch only after completion, with no shadow-copy
    // dispatches in either count. Use a distinct namespace for each arm.
    let (old, down, shared_down) = {
        let _namespace = install_scratch_namespace(1);
        let before = TEST_DISPATCHES.get();
        let paths = crate::chrome_trace::paths::observe_moe(
            || {
                with_qwen4_moe_decode(false, || {
                    encode(
                        ex,
                        Decode {
                            output: &reference,
                            ..op
                        },
                        None,
                    )
                })
            },
            if rows == 1 { "legacy7" } else { "rows" },
        )?;
        assert_eq!(TEST_DISPATCHES.get() - before, 7, "{paths:?}");
        assert!(paths
            .iter()
            .any(|p| p.starts_with("affine_gather_gate_up_swiglu_fast_u4_gs64_f32 ")));
        assert!(paths
            .iter()
            .any(|p| p.starts_with("affine_gather_qmv_fast_u4_")));
        let old = snapshot(&Scratch::new(ex, rows, None)?, rows)?;
        let (down, shared) = if rows == 1 {
            let s = ex.allocate_moe_shared_scratch(8, 256, 512, H, 512)?;
            (
                read_f32_buffer(&s.down, 8 * H)?,
                read_f32_buffer(&s.shared_down, H)?,
            )
        } else {
            let shape = ex.check_moe_shared_buffer_shapes(H, w, 8)?;
            let s = ex.allocate_moe_shared_rows_scratch(rows, 8, &shape, None)?;
            (
                read_f32_buffer(&s.down, rows * 8 * H)?,
                read_f32_buffer(&s.shared_down, rows * H)?,
            )
        };
        (old, down, shared)
    };
    let _namespace = install_scratch_namespace(2);
    let mut pool = (rows == 2).then(ScratchPool::default);
    poison(&Scratch::new(ex, rows, pool.as_mut())?, rows, &old[1])?;
    take_dispatch_shapes_for_test();
    let before = TEST_DISPATCHES.get();
    let paths =
        crate::chrome_trace::paths::observe_moe(|| encode(ex, op, pool.as_mut()), "fused3")?;
    assert_eq!(TEST_DISPATCHES.get() - before, 3, "{paths:?}");
    let kind = if rows == 1 {
        "moe_down_combine"
    } else {
        "moe_down_combine_verify"
    };
    assert!(paths[1].starts_with("moe_select_swiglu "));
    assert_eq!(paths[2], format!("{kind} M={rows} N=2048 K=512"));
    let shapes = take_dispatch_shapes_for_test();
    assert!(shapes.contains(&DispatchProfileShape::gather(
        "moe_select_swiglu",
        rows,
        8,
        H,
        512,
        64,
        4
    )));
    assert!(shapes.contains(&DispatchProfileShape::gather(kind, rows, 8, 512, H, 64, 4)));
    if let Some(pool) = &pool {
        assert_eq!((pool.live_leases(), pool.allocations()), (0, 6));
    }
    let scratch = Scratch::new(ex, rows, pool.as_mut())?;
    let new = snapshot(&scratch, rows)?;
    // Both down kernels read every routed and shared hidden word. Inspect all
    // outputs before the negative controls overwrite any of their inputs.
    if old.iter().zip(&new).any(|(a, b)| mismatch(a, b).is_some()) {
        let fast = crate::runtime_flags::metal_flags::metal_fast_math_enabled();
        eprintln!("MoE rows={rows} case={case} fast_math={fast} legacy -> folded");
        for (i, (name, _, _)) in fields(&scratch, rows).into_iter().enumerate() {
            eprintln!("{name}: {}", difference(&old[i], &new[i]));
        }
        eprintln!(
            "output: {}",
            difference(
                &read_u32_buffer(&reference, x.len())?,
                &read_u32_buffer(&candidate, x.len())?
            )
        );
        #[cfg(feature = "devtools")]
        if let Some(i) = mismatch(&old[4], &new[4]) {
            replay::hidden(ex, op, rows, &old, &new, i)?;
        }
        return Err(InferError::Metal(format!(
            "MoE scratch mismatch rows={rows} case={case} fast_math={fast}"
        )));
    }
    compare(&reference, &candidate, x.len(), "folded MoE")?;
    if case == 0 {
        for (i, (name, buffer, n)) in fields(&scratch, rows).into_iter().enumerate() {
            // NOTE: Simulate the last store being skipped and check that
            // the same comparator detects it for each physical buffer.
            let mut mutated = new[i].clone();
            mutated[n - 1] = if name == "ids" {
                old[i][n - 1] ^ 255
            } else {
                GUARD
            };
            write_u32_buffer(buffer, &mutated)?;
            assert_eq!(
                mismatch(&old[i], &read_u32_buffer(buffer, n)?),
                Some(n - 1),
                "{name}"
            );
        }
    }
    let y = read_f32_buffer(&candidate, x.len())?;
    assert!(y.iter().all(|v| v.is_finite()));
    let initial = residual.map(|r| read_f32_buffer(r, x.len())).transpose()?;
    for (row, token) in x.chunks_exact(H).enumerate() {
        let (ids, scores) = oracle::routes(&token[..256]);
        assert_eq!(&new[1][row * 8..][..8], &ids);
        if case == 0 {
            // NOTE: Uniform weights and a zero scalar make exp and the scaling
            // exact on both devices. All other cases require the GPU's bits.
            assert_eq!(&new[2][row * 8..][..8], &scores.map(f32::to_bits));
            for col in 0..H {
                let i = row * H + col;
                let down = std::array::from_fn(|s| down[(row * 8 + s) * H + col]);
                let shared = shared_down[i];
                let acc = initial.as_ref().map_or(0.0, |v| v[i]);
                let want = oracle::combine(acc, down, scores, shared, 0.0, false);
                assert_eq!(want.to_bits(), y[i].to_bits(), "ordered sum {i}");
            }
        }
    }
    Ok(())
}
