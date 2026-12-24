//! Exact shared-expert oracles, including the seed that exposed vector-load drift.

use super::*;
use crate::runtime_flags::metal_flags::with_moe_shared_u8;

const FLASH_OFFSETS: [usize; 3] = [16, 16, 32];

fn weight<const K: usize>(
    ex: &MetalExecutor,
    n: usize,
    gs: usize,
    seed: u64,
    [packed_offset, scales_offset, biases_offset]: [usize; 3],
) -> Result<MetalLinearWeightBuffers> {
    let mut rng = Rng(seed);
    let mut packed = vec![GUARD; packed_offset / 4];
    packed.extend((0..n * K / 4).map(|_| rng.word()));
    let mut scales = vec![0.0; scales_offset / 2];
    let mut biases = vec![0.0; biases_offset / 2];
    for _ in 0..n * K / gs {
        let scale = bf16_round((1.0 + rng.signed() * 0.5) / 2048.0);
        scales.push(scale);
        biases.push(bf16_round(-128.0 * scale + rng.signed() / 128.0));
    }
    Ok(MetalLinearWeightBuffers::AffineQuantized {
        packed: ex.buffer_from_slice(&packed, "shared_packed")?,
        packed_offset: packed_offset as u64,
        scales: ex.buffer_from_f32_as_bf16(&scales, "shared_scales")?,
        scales_offset: scales_offset as u64,
        biases: ex.buffer_from_f32_as_bf16(&biases, "shared_biases")?,
        biases_offset: biases_offset as u64,
        out_dim: n,
        in_dim: K,
        packed_cols: K / 4,
        group_size: gs,
        bits: 8,
        groups: K / gs,
    })
}

fn check<const K: usize, const N: usize>(
    ex: &MetalExecutor,
    gs: usize,
    scalar_gs: Option<usize>,
    rows: usize,
    offsets: [usize; 3],
    flash_next_verify: bool,
) -> Result<()> {
    let weight = |n, group, seed| weight::<K>(ex, n, group, seed, offsets);
    let gate = weight(N, gs, 43)?;
    let up = weight(N, gs, 131)?;
    // Flash-Next expands shared_expert_gate to f32 on load. Other resident
    // callers retain the one-row affine view, including mixed group sizes.
    let (scalar, one) = match scalar_gs {
        Some(64) => (weight(1, 64, 97)?, "affine_qmv_one_fast_u8_gs64_f32"),
        Some(size) => (weight(1, size, 97)?, "affine_matmul_rhs_t_u32_f32"),
        None => (
            MetalLinearWeightBuffers::Dense {
                rhs: ex.buffer_from_slice(&inputs(K, 0), "shared_scalar")?,
                rhs_bf16: None,
                out_dim: 1,
                in_dim: K,
            },
            "dense_matmul_rhs_t_f32",
        ),
    };
    for pattern in 0..4 {
        let x: Vec<_> = (0..rows)
            .flat_map(|r| inputs(K, (pattern + r) % 4))
            .collect();
        let x = ex.buffer_from_slice(&x, "shared_input")?;
        let g = guarded(ex, rows * N)?;
        let u = guarded(ex, rows * N)?;
        let reference = guarded(ex, rows * N)?;
        let candidate = guarded(ex, rows * N)?;
        let scalar_ref = guarded(ex, rows)?;
        let scalar_new = guarded(ex, rows)?;
        let cb = ex.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let _barriers = install_dispatch_barrier_scope();
        let baseline = capture_dispatch_paths(|| {
            for (w, out) in [(&scalar, &scalar_ref), (&gate, &g), (&up, &u)] {
                ex.encode_matmul_weight_buffers(enc, &x, rows, K, w, out, false)?;
            }
            ex.encode_swiglu(enc, &mut Vec::new(), &g, &u, &reference, rows * N)
        })?;
        let kernel = if rows == 2 { "qmm2" } else { "qmv" };
        let qmv = format!("affine_{kernel}_fast_aligned_u8_gs{gs}_f32 M={rows} N={N} K={K}");
        let one = format!("{one} M={rows} N=1 K={K}");
        assert_eq!(
            baseline,
            [
                one.clone(),
                qmv.clone(),
                qmv,
                format!("swiglu_f32 M={} N=1 K=0", rows * N)
            ]
        );
        let fused = capture_dispatch_paths(|| {
            assert!(ex.encode_shared_u8(
                enc,
                &x,
                &gate,
                &up,
                &scalar,
                &candidate,
                &scalar_new,
                rows,
                K,
                flash_next_verify,
            )?);
            Ok(())
        })?;
        let wide = (rows == 1 || flash_next_verify) && (N, K, scalar_gs) == (512, 2048, None);
        let suffix = if wide { "_wide" } else { "" };
        let name = format!("shared_u8_swiglu_gs{gs}{suffix} M={rows} N={N} K={K}");
        if wide || scalar_gs == Some(64) {
            assert_eq!(fused, [name]);
        } else {
            assert_eq!(fused, [one, name]);
        }
        enc.end_encoding();
        commit_and_wait(cb)?;
        let case = format!("K={K} N={N} offsets={offsets:?} gs{gs} scalar={scalar_gs:?} rows={rows} pattern={pattern}");
        compare(&reference, &candidate, rows * N, &format!("SwiGLU {case}"))?;
        compare(&scalar_ref, &scalar_new, rows, &format!("scalar {case}"))?;
    }
    Ok(())
}

#[test]
#[ignore = "synthetic Metal bitwise gate, both math modes, run under the GPU lock"]
fn shared_u8_qmv_bitwise() -> Result<()> {
    with_moe_shared_u8(true, || {
        math_modes(|ex| {
            for (gs, scalar) in [
                (64, Some(64)),
                (64, Some(128)),
                (64, None),
                (128, Some(128)),
                (128, Some(64)),
                (128, None),
            ] {
                if scalar.is_none() {
                    // The single-output tile must also accept scalar-aligned views.
                    check::<2048, 512>(ex, gs, scalar, 1, [4, 8, 12], false)?;
                }
                for rows in [1, 3] {
                    check::<2048, 512>(ex, gs, scalar, rows, FLASH_OFFSETS, false)?;
                    // Three K blocks, N off the 32-column tile and scalar-aligned views.
                    check::<1536, 24>(ex, gs, scalar, rows, [4, 8, 12], false)?;
                }
            }
            Ok(())
        })
    })
}

#[test]
#[ignore = "synthetic Metal shared verification against QMM2 and replicated QMV"]
fn shared_u8_verify_rows_bitwise() -> Result<()> {
    with_moe_shared_u8(true, || {
        math_modes(|ex| {
            crate::metal_backend::with_row_exact_matmuls(|| {
                for gs in [64, 128] {
                    for rows in [2, 3, 4, 8] {
                        check::<2048, 512>(ex, gs, None, rows, FLASH_OFFSETS, true)?;
                    }
                    // Other widths keep the separate scalar and four-pair grid.
                    check::<2560, 512>(ex, gs, None, 2, [4, 8, 12], true)?;
                    check::<2048, 512>(ex, gs, Some(64), 2, FLASH_OFFSETS, true)?;
                }
                Ok(())
            })
        })
    })
}

#[test]
#[ignore = "synthetic Metal dispatch guards, run under the GPU lock"]
fn shared_u8_declines_before_writing() -> Result<()> {
    const K: usize = 2048;
    const N: usize = 512;
    let ex = with_moe_shared_u8(true, MetalExecutor::new)?;
    let weight = |n, gs, seed| weight::<K>(&ex, n, gs, seed, FLASH_OFFSETS);
    let gate = weight(N, 128, 43)?;
    let up = weight(N, 128, 131)?;
    let scalar = weight(1, 64, 97)?;
    let short = MetalLinearWeightBuffers::Dense {
        rhs: ex.buffer_from_slice(&[0.0f32; 32], "short_scalar")?,
        rhs_bf16: None,
        out_dim: 1,
        in_dim: K,
    };
    let wrong = weight(N, 64, 131)?;
    let mut invalid = up.clone();
    if let MetalLinearWeightBuffers::AffineQuantized { groups, .. } = &mut invalid {
        *groups += 1;
    }
    let x = ex.buffer_from_slice(&inputs(2 * K, 0), "shared_input")?;
    let hidden = guarded(&ex, 2 * N)?;
    let s = guarded(&ex, 2)?;
    let cb = ex.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let paths = capture_dispatch_paths(|| {
        with_moe_shared_u8(true, || {
            assert!(matches!(
                ex.encode_shared_u8(enc, &x, &gate, &up, &short, &hidden, &s, 1, K, false),
                Err(InferError::Dimension(_))
            ));
        });
        for (enabled, rows, w, verify) in [
            (false, 1, &up, false),
            (true, 2, &up, false),
            (true, 1, &wrong, false),
            (true, 1, &invalid, false),
            (false, 2, &up, true),
            (true, 2, &wrong, true),
            (true, 2, &invalid, true),
        ] {
            let used = with_moe_shared_u8(enabled, || {
                ex.encode_shared_u8(enc, &x, &gate, w, &scalar, &hidden, &s, rows, K, verify)
            })?;
            assert!(!used);
        }
        Ok(())
    })?;
    enc.end_encoding();
    commit_and_wait(cb)?;
    assert!(paths.is_empty());
    for (out, len) in [(&hidden, 2 * N), (&s, 2)] {
        assert!(read_u32_buffer(out, len + GUARD_LEN)?
            .iter()
            .all(|&v| v == GUARD));
    }
    Ok(())
}
