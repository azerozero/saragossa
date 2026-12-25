//! Synthetic M layer tests. The tiled scan needs production P, N and rank
//! because the regular mini fixture has N=16 and would only exercise the fallback.

use super::*;
use crate::linear_attention::tests::DeterministicF32;
use crate::metal_backend::{write_f32_buffer, write_f32_buffer_at};
use crate::qwen4_exp::math::relative_error;
use crate::test_support::SCAN_CHUNKS;

fn layout(hidden: usize) -> Result<Layout> {
    let mut c = super::super::shape_config()?;
    c.hidden = hidden;
    c.mamba_headdim = 64;
    c.mamba_state = 128;
    Layout::new(&c)
}

#[test]
fn tiled_scan_requires_four_simd_groups() -> Result<()> {
    check_tiled_pipeline(32, 128)?;
    check_tiled_pipeline(32, 1024)?;
    for (width, limit) in [(16, 128), (64, 256), (32, 127)] {
        assert!(matches!(
            check_tiled_pipeline(width, limit),
            Err(InferError::Metal(_))
        ));
    }
    Ok(())
}

#[test]
fn olala_tiled_scan_routing() -> Result<()> {
    let lay = layout(1536)?;
    assert_eq!([lay.dyn_off, lay.stride, lay.inner()], [6288, 7344, 3072]);
    for mode in [OlalaFast::EXACT, OlalaFast::BASELINE, OlalaFast::REDUCTIONS] {
        assert!(!lay.tiled_scan(mode, 256));
    }
    for mode in [OlalaFast::BASELINE_SCAN, OlalaFast::XP, OlalaFast::ALL] {
        assert!(!lay.tiled_scan(mode, 1));
        for rows in [2, 3, 4, 5, 255, 256, 257] {
            assert!(lay.tiled_scan(mode, rows));
        }
        for other in [
            Layout { n: 16, ..lay },
            Layout { rank: 2, ..lay },
            Layout { p: 63, ..lay },
        ] {
            assert!(!other.tiled_scan(mode, 256));
        }
    }
    Ok(())
}

#[test]
fn olala_mamba_decode_routing() -> Result<()> {
    let lay = layout(1536)?;
    let fused = OlalaFast::XP;
    assert!(lay.fused_decode(fused));
    assert!(lay.fused_decode(OlalaFast::DEFAULT));
    for mode in [
        OlalaFast::EXACT,
        OlalaFast::BASELINE,
        OlalaFast::V4_X,
        OlalaFast::ALL,
    ] {
        assert!(!lay.fused_decode(mode));
    }
    assert!(!lay.fused_decode(OlalaFast {
        reductions: true,
        ..fused
    }));
    for other in [
        Layout { n: 64, ..lay },
        Layout { p: 32, ..lay },
        Layout { angles: 16, ..lay },
        Layout { rank: 2, ..lay },
    ] {
        assert!(!other.fused_decode(fused));
    }
    Ok(())
}

fn synthetic_layer(lay: Layout, rows: usize, fast: OlalaFast) -> Result<OlalaMambaMetal> {
    let executor = MetalExecutor::new()?;
    let mut rng = DeterministicF32::new(0x05ca_4128);
    // One nonzero per row keeps input projections identical across GEMM
    // and single-row matvec. Vary the coefficient across ranks and heads.
    let mut projection = |out: usize, input: usize| {
        let mut data = vec![0.0; out * input];
        for (i, row) in data.chunks_exact_mut(input).enumerate() {
            row[(i * 37 + i / input) % input] = rng.next_in(-1.0, 1.0);
        }
        weights(&executor, out, input, &data, false, None)
    };
    let proj = projection(lay.stride, lay.hidden)?;
    let mixer_proj = projection(lay.hidden, lay.inner())?;
    let mut random = |len| upload(&executor, &rng.fill(len, -0.75, 0.75));
    let keys = lay.heads * lay.rank * lay.n;
    let layer = MLayer {
        proj,
        mixer_proj,
        b_norm: random(lay.n),
        c_norm: random(lay.n),
        b_bias: random(keys),
        c_bias: random(keys),
        dt_bias: random(lay.heads),
        d: random(lay.heads),
        mimo_x: random(lay.inner() * lay.rank),
        mimo_z: random(lay.inner() * lay.rank),
        mimo_out: random(lay.inner() * lay.rank),
        ssm: upload::<f32>(&executor, &vec![0.0; lay.inner() * lay.n]),
        angle: upload::<f32>(&executor, &vec![0.0; lay.heads * lay.angles]),
        // Stale data must be ignored at absolute position zero.
        k: [random(keys), random(keys)],
        x: [random(lay.inner()), random(lay.inner())],
        pos: 0,
    };
    OlalaMambaMetal::from_layers(executor.into(), lay, 1e-6, rows, fast, vec![Some(layer)])
}

fn encode_rows(
    gpu: &mut OlalaMambaMetal,
    input: &[f32],
    scratch: &Scratch,
    pass: Pass,
) -> Result<()> {
    assert_eq!(input.len(), pass.rows() * gpu.layout.hidden);
    let x = upload(&gpu.executor, input);
    let y = upload::<f32>(&gpu.executor, &vec![0.0; input.len()]);
    let queue = gpu.executor.device().new_command_queue();
    let cb = queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    gpu.encode(guard.encoder(), 0, [&x, &y], scratch, pass, None)?;
    gpu.encode_round(guard.encoder(), pass != Pass::Decode);
    guard.end();
    commit_and_wait(cb)
}

#[test]
#[ignore = "Metal GPU, synthetic rows"]
fn olala_row_rotation_staged_matches_fused_bits_synthetic() -> Result<()> {
    // Two active pairs per head leave two pairs unrotated. Three rows
    // distinguish each intermediate angle from the final recurrent state.
    let rows = 3;
    let lay = Layout {
        hidden: 8,
        heads: 2,
        p: 8,
        n: 8,
        rank: 2,
        angles: 2,
        dyn_off: 38, // H * (2P + 3)
        stride: 72,  // dyn_off + 2RN + angles
    };
    let input = DeterministicF32::new(0x517e).fill(rows * lay.hidden, -1.0, 1.0);
    let rotate = |split| -> Result<_> {
        // Keep projection and scan kernels identical. Only head preparation changes.
        let mut gpu = synthetic_layer(lay, rows, OlalaFast::EXACT)?;
        gpu.kernels.split = split;
        let angle = gpu.layers[0]
            .as_ref()
            .expect("invariant: one synthetic M layer")
            .angle
            .clone();
        let initial = [0.25, -0.5, 0.75, -1.0];
        write_f32_buffer(&angle, &initial)?;
        let mut pool = ScratchPool::default();
        let mut scratch = gpu.scratch(&mut pool)?;
        let width = lay.heads * lay.rank * lay.n;
        let mut shared = |label| {
            pool.lease::<f32>(
                gpu.executor.device(),
                label,
                MTLResourceOptions::StorageModeShared,
                [rows, width],
            )
        };
        scratch.q = shared("rotation.q")?;
        scratch.k = shared("rotation.k")?;
        for buf in [&scratch.q, &scratch.k] {
            write_f32_buffer(buf, &vec![f32::NAN; rows * width])?;
        }
        encode_rows(&mut gpu, &input, &scratch, Pass::Prefill(rows))?;
        let bits = |buf: &Buffer, len| -> Result<Vec<u32>> {
            let values = read_f32_buffer(buf, len)?;
            assert!(values.iter().all(|v| v.is_finite()));
            Ok(values.into_iter().map(f32::to_bits).collect())
        };
        let state = bits(&angle, lay.heads * lay.angles)?;
        assert_ne!(state, initial.map(f32::to_bits));
        Ok([
            bits(&scratch.q, rows * width)?,
            bits(&scratch.k, rows * width)?,
            state,
        ])
    };
    let fused = rotate(false)?;
    let staged = rotate(true)?;
    for (i, label) in ["Q", "K", "angle"].iter().enumerate() {
        assert_eq!(staged[i], fused[i], "{label}");
    }
    Ok(())
}

fn run(gpu: &mut OlalaMambaMetal, input: &[f32]) -> Result<Vec<f32>> {
    let rows = input.len() / gpu.layout.hidden;
    run_pass(gpu, input, Pass::new(rows, rows > 1))
}

fn run_pass(gpu: &mut OlalaMambaMetal, input: &[f32], pass: Pass) -> Result<Vec<f32>> {
    let lay = gpu.layout;
    let rows = input.len() / lay.hidden;
    let len = rows * lay.inner();
    // Observe M.2 directly, before the lossy projection down to hidden.
    let mut pool = ScratchPool::default();
    let mut scratch = gpu.scratch(&mut pool)?;
    scratch.inner = pool.lease::<f32>(
        gpu.executor.device(),
        "scan.readback",
        MTLResourceOptions::StorageModeShared,
        [rows + 3, lay.inner()],
    )?;
    // A masked tail must leave the following three rows untouched.
    write_f32_buffer_at(&scratch.inner, 0, &vec![f32::NAN; len + 3 * lay.inner()])?;
    encode_rows(gpu, input, &scratch, pass)?;
    let mut out = read_f32_buffer(&scratch.inner, len + 3 * lay.inner())?;
    assert!(out[len..].iter().all(|v| v.is_nan()), "tail at {rows}");
    out.truncate(len);
    assert!(out.iter().all(|v| v.is_finite()));
    Ok(out)
}

fn check_rows(got: &[f32], want: &[f32], width: usize) {
    assert_eq!(got.len(), want.len());
    for (t, (a, b)) in got
        .chunks_exact(width)
        .zip(want.chunks_exact(width))
        .enumerate()
    {
        let (rel, max) = relative_error(a, b);
        assert!(rel < 5e-6, "scan row {t}: relative {rel:e}, max {max:e}");
    }
}

fn check_state(gpu: &OlalaMambaMetal, want: &[(String, Vec<u32>)]) -> Result<()> {
    let got = gpu.snapshot()?;
    assert_eq!(got.len(), 4);
    assert_eq!(got.len(), want.len());
    for ((name, a), (label, b)) in got.iter().zip(want) {
        assert_eq!(name, label);
        assert_eq!(a.len(), b.len());
        let first = a.iter().zip(b).position(|(x, y)| x != y);
        assert_eq!(first, None, "{name}: first differing f32");
    }
    Ok(())
}

/// Inspect the full mixer output before projection and all four recurrent
/// buffers after each call, including stale history at zero and both parities.
#[test]
#[ignore = "Metal GPU, synthetic rank-4 Mamba weights"]
fn olala_mamba_decode_oracle_synthetic() -> Result<()> {
    #[cfg(feature = "devtools")]
    use crate::metal_backend::decode_profile_thread_dispatches as dispatches;
    #[cfg(feature = "devtools")]
    let _trace = crate::runtime_flags::pairwise::Guard::set(Default::default(), true)?;

    let lay = layout(64)?;
    let mut staged = synthetic_layer(lay, 3, OlalaFast::V4_X)?;
    let mut fused = synthetic_layer(lay, 3, OlalaFast::XP)?;
    for mode in [OlalaStateMode::Exact, OlalaStateMode::Upstream] {
        for gpu in [&mut staged, &mut fused] {
            gpu.mode = mode;
            for buf in gpu.reset_buffers() {
                write_f32_buffer(buf, &vec![0.0; buf.length() as usize / 4])?;
            }
            gpu.reset();
        }
        let mut rng = DeterministicF32::new(0x75af);
        for pass in [
            Pass::Decode,
            Pass::Decode,
            Pass::Decode,
            Pass::Prefill(3),
            Pass::Decode,
            Pass::Prefill(1),
            Pass::Decode,
            Pass::Decode,
        ] {
            let input = rng.fill(pass.rows() * lay.hidden, -2.0, 2.0);
            let before = fused.fused_dispatches;
            #[cfg(feature = "devtools")]
            let start = dispatches();
            let expected = run_pass(&mut staged, &input, pass)?;
            #[cfg(feature = "devtools")]
            let middle = dispatches();
            let got = run_pass(&mut fused, &input, pass)?;
            #[cfg(feature = "devtools")]
            {
                // B/C + angle + heads + scan become one. Upstream also
                // saves the separate cache round. Projections are shared.
                let saved = if pass == Pass::Decode {
                    3 + u64::from(mode == OlalaStateMode::Upstream)
                } else {
                    0
                };
                assert_eq!(middle - start, dispatches() - middle + saved);
            }
            assert_eq!(staged.fused_dispatches, 0);
            assert_eq!(
                fused.fused_dispatches - before,
                usize::from(pass == Pass::Decode)
            );
            let first = got
                .iter()
                .zip(&expected)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(
                first, None,
                "{mode:?} {pass:?}: first differing inner output"
            );
            let state = staged.snapshot()?;
            check_state(&fused, &state)?;
            for (_, factors) in &state[2..] {
                assert_eq!(
                    factors.iter().all(|bits| bits & 0xffff == 0),
                    mode == OlalaStateMode::Upstream
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "Metal GPU, synthetic rank-4 Mamba weights"]
fn olala_mamba_tiled_scan_synthetic() -> Result<()> {
    let rows = SCAN_CHUNKS.iter().sum();
    let lay = layout(64)?;
    let input = DeterministicF32::new(0x517e).fill(rows * lay.hidden, -1.0, 1.0);
    let mut exact = synthetic_layer(lay, rows, OlalaFast::EXACT)?;
    let mut tiled = synthetic_layer(lay, rows, OlalaFast::BASELINE_SCAN)?;
    let want = run(&mut exact, &input)?;
    let final_state = exact.snapshot()?;
    let whole = run(&mut tiled, &input)?;
    assert_eq!(tiled.tiled_dispatches, 1);
    check_rows(&whole, &want, lay.inner());
    check_state(&tiled, &final_state)?;

    for gpu in [&mut exact, &mut tiled] {
        for buf in gpu.reset_buffers() {
            write_f32_buffer(buf, &vec![0.0; buf.length() as usize / 4])?;
        }
        gpu.reset();
    }
    let mut start = 0;
    for &len in SCAN_CHUNKS {
        let end = start + len;
        let part = &input[start * lay.hidden..end * lay.hidden];
        let oracle = run(&mut exact, part)?;
        let before = tiled.tiled_dispatches;
        let out = run(&mut tiled, part)?;
        assert_eq!(tiled.tiled_dispatches - before, usize::from(len > 1));
        check_rows(&out, &oracle, lay.inner());
        check_rows(
            &out,
            &whole[start * lay.inner()..end * lay.inner()],
            lay.inner(),
        );
        check_state(&tiled, &exact.snapshot()?)?;
        start = end;
    }
    assert_eq!(exact.tiled_dispatches, 0);
    check_state(&tiled, &final_state)
}

#[test]
#[ignore = "Metal GPU, synthetic MIMO continuation and tiled scan"]
fn olala_ops_scan_continuation_synthetic() -> Result<()> {
    use crate::runtime_flags::{with_shared_ops, SharedOps};

    let lay = layout(64)?;
    let input = DeterministicF32::new(0x3716).fill(33 * lay.hidden, -1.0, 1.0);
    let play = |fast, scan, chunks: &[usize]| -> Result<_> {
        let ops = SharedOps {
            scan,
            ..SharedOps::default()
        };
        with_shared_ops(ops, || {
            let mut gpu = synthetic_layer(lay, 33, fast)?;
            gpu.mode = OlalaStateMode::Exact;
            let mut output = Vec::new();
            let mut start = 0;
            for &rows in chunks {
                let end = start + rows * lay.hidden;
                let values = run_pass(&mut gpu, &input[start..end], Pass::Prefill(rows))?;
                output.extend(values.into_iter().map(f32::to_bits));
                start = end;
            }
            assert_eq!(start, input.len());
            Ok((output, gpu.snapshot()?, gpu.tiled_dispatches))
        })
    };
    let whole = play(OlalaFast::EXACT, false, &[33])?;
    for chunks in [&[32, 1][..], &[1, 2, 30], &[31, 2]] {
        assert_eq!(play(OlalaFast::EXACT, true, chunks)?, whole);
        let tiled = play(OlalaFast::BASELINE_SCAN, true, chunks)?;
        assert_eq!(tiled.2, chunks.iter().filter(|&&n| n > 1).count());
        assert_eq!(tiled, play(OlalaFast::BASELINE_SCAN, false, chunks)?);
    }
    Ok(())
}
