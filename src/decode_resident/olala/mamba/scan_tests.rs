//! One M layer with the production P, N and rank. The regular mini fixture
//! has N=16 and would silently exercise only the fallback.

use super::*;
use crate::linear_attention::tests::DeterministicF32;
use crate::metal_backend::{write_f32_buffer, write_f32_buffer_at};
use crate::qwen4_exp::math::relative_error;

fn layout() -> Result<Layout> {
    let (reference, _) = crate::olala_ref::tests::mini();
    let mut c = reference.checkpoint().config.clone();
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
    let lay = layout()?;
    for mode in [OlalaFast::EXACT, OlalaFast::DEFAULT, OlalaFast::REDUCTIONS] {
        assert!(!lay.tiled_scan(mode, 256));
    }
    for mode in [OlalaFast::DEFAULT_SCAN, OlalaFast::ALL] {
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
        super::super::dense(&executor, out, input, &data)
    };
    let proj = projection(lay.rows, lay.hidden)?;
    let mixer_proj = projection(lay.hidden, lay.inner())?;
    let mut random = |len| f32_buffer(&executor, &rng.fill(len, -0.75, 0.75));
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
        ssm: f32_buffer(&executor, &vec![0.0; lay.inner() * lay.n]),
        angle: f32_buffer(&executor, &vec![0.0; lay.heads * lay.angles]),
        // Stale data must be ignored at absolute position zero.
        k: [random(keys), random(keys)],
        x: [random(lay.inner()), random(lay.inner())],
        pos: 0,
    };
    let mut gpu = OlalaMambaMetal::from_layers(executor, lay, 1e-6, rows, fast, vec![Some(layer)])?;
    // Observe M.2 directly, before the lossy projection down to hidden.
    gpu.scratch.inner = f32_buffer(&gpu.executor, &vec![0.0; (rows + 3) * lay.inner()]);
    Ok(gpu)
}

fn run(gpu: &mut OlalaMambaMetal, input: &[f32]) -> Result<Vec<f32>> {
    let lay = gpu.layout;
    let rows = input.len() / lay.hidden;
    let x = f32_buffer(&gpu.executor, input);
    let y = f32_buffer(&gpu.executor, &vec![0.0; input.len()]);
    let len = rows * lay.inner();
    // A masked tail must leave the following three rows untouched.
    write_f32_buffer_at(
        &gpu.scratch.inner,
        0,
        &vec![f32::NAN; len + 3 * lay.inner()],
    )?;
    let cb = gpu.queue.new_command_buffer().to_owned();
    let encoder = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(encoder);
    gpu.encode(encoder, 0, &x, &y, rows, None)?;
    guard.end();
    commit_and_wait(&cb)?;
    let mut out = read_f32_buffer(&gpu.scratch.inner, len + 3 * lay.inner())?;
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

#[test]
#[ignore = "Metal GPU, synthetic rank-4 Mamba weights"]
fn olala_mamba_tiled_scan_synthetic() -> Result<()> {
    // Both sides of the time tile, the gated-delta tile and the default
    // command-buffer boundary. Odd/even chunks exercise both parity slots.
    let chunks = [3, 4, 5, 1, 2, 7, 15, 16, 17, 255, 256, 257, 1];
    let rows = chunks.iter().sum();
    let lay = layout()?;
    let input = DeterministicF32::new(0x517e).fill(rows * lay.hidden, -1.0, 1.0);
    let mut exact = synthetic_layer(lay, rows, OlalaFast::EXACT)?;
    let mut tiled = synthetic_layer(lay, rows, OlalaFast::DEFAULT_SCAN)?;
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
    for len in chunks {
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
