//! CPU-only scan checks with synthetic projections and no checkpoint.

use super::*;
use crate::linear_attention::tests::DeterministicF32;
use crate::olala_ref::OlalaCacheMode::Exact;
use crate::test_support::{assert_scan_composes, SCAN_CHUNKS};

/// One head, P=2, N=4, R=4 and one rotated pair (0, 2). The unrotated
/// columns 1 and 3 isolate current and previous contributions in the golden.
fn fixture() -> Result<(OlalaConfig, MambaWeights)> {
    let mut c = OlalaConfig::from_json(&crate::olala_ref::tests::mini_config())?;
    c.hidden = 1;
    c.mamba_headdim = 2;
    c.mamba_state = 4;
    c.mimo = 4;
    let mut in_proj_dyn = vec![0.; 2 * c.mimo * c.mamba_state];
    in_proj_dyn.push(32.); // Only the angle projection is active.
    let mut b_bias = vec![0.; 16];
    b_bias[0] = 1.;
    b_bias[1] = 1.;
    let mut c_bias = vec![0.; 16];
    c_bias[1] = 1.;
    c_bias[3] = 1.;
    let weights = MambaWeights {
        in_proj: Tensor::from_vec([7, 1], vec![32., 32., 1., 2., 32.5, -100., 0.])?,
        in_proj_dyn: Tensor::from_vec([c.in_proj_dyn_width(), 1], in_proj_dyn)?,
        b_bias,
        c_bias,
        b_norm: vec![0.; 4],
        c_norm: vec![0.; 4],
        d: vec![0.],
        dt_bias: vec![0.],
        mimo_x: vec![1.; 8],
        mimo_z: vec![1.; 8],
        mimo_out: vec![1. / 32.; 8],
    };
    Ok((c, weights))
}

#[test]
fn mamba_scan_initial_and_final_state() -> Result<()> {
    let (c, w) = fixture()?;
    let input = Tensor::from_vec([1, 1], vec![1.])?;
    let mut state = MambaState::new(&c);
    // tanh(32) rounds to 1. With dt=32.5 the unreduced angle advances
    // 16 turns plus a quarter turn. Only rank zero contributes, with
    // k=[cos, 1, sin, 0] and trap*dt*x=[16.25, 32.5].
    let turn = 32.5 * std::f32::consts::PI;
    let cold = mamba(&c, &w, &input, &mut state, Exact.writeback(1))?;
    let head = &state.heads[0];
    let (cos, sin) = (turn.cos(), turn.sin());
    assert_eq!(head.angle, [turn]);
    assert_eq!(cold.data(), [16.25, 32.5]);
    assert_eq!(head.ssm[..4], [16.25 * cos, 16.25, 16.25 * sin, 0.]);
    assert_eq!(head.ssm[4..], [32.5 * cos, 32.5, 32.5 * sin, 0.]);

    let mut state = MambaState::new(&c);
    let head = &mut state.heads[0];
    head.angle[0] = 0.25;
    head.ssm[0] = 2.;
    head.ssm[4] = -1.;
    let mut k = vec![0.; 16];
    k[3] = 1.;
    head.prev = Some((k, vec![4., 8.]));

    // The previous x contributes 16.25 * [4, 8] before decay in column 3.
    // SiLU(32) cancels the output scale, so y reads columns 1 and 3.
    let decay = (-1.0e-4_f32 * 32.5).exp();
    let angle = 0.25 + turn;
    let (cos, sin) = (angle.cos(), angle.sin());
    let mut expected_k = vec![0.; 16];
    expected_k[..4].copy_from_slice(&[cos, 1., sin, 0.]);
    let y = mamba(&c, &w, &input, &mut state, Exact.writeback(1))?;
    let head = &state.heads[0];
    assert_eq!(head.angle, [angle]);
    assert_eq!(head.prev, Some((expected_k, vec![1., 2.])));
    assert_eq!(
        head.ssm[..4],
        [2. * decay + 16.25 * cos, 16.25, 16.25 * sin, 65. * decay]
    );
    assert_eq!(
        head.ssm[4..],
        [-decay + 32.5 * cos, 32.5, 32.5 * sin, 130. * decay]
    );
    assert_eq!(y.data(), [16.25 + 65. * decay, 32.5 + 130. * decay]);
    Ok(())
}

// CPU oracle only. The ignored Metal goldens `olala_mamba_tiled_scan_synthetic`
// and `olala_session_chunked_prefill_matches_token_by_token_synthetic`
// exercise the actual buffer bindings and factor slots across dispatches.
#[test]
fn mamba_scan_composes_from_nonzero_state() -> Result<()> {
    let (c, mut w) = fixture()?;
    // Activate all four ranks and rotation. A warm-up row supplies real
    // previous factors, so even the first chunk must consume history.
    let mut rng = DeterministicF32::new(0x5ca3);
    let mut projection = |width| Tensor::from_vec([width, 1], rng.fill(width, -1., 1.));
    w.in_proj = projection(c.in_proj_width())?;
    w.in_proj_dyn = projection(c.in_proj_dyn_width())?;
    let mut initial = MambaState::new(&c);
    let warmup = Tensor::from_vec([1, 1], vec![1.])?;
    mamba(&c, &w, &warmup, &mut initial, Exact.writeback(1))?;
    let input = rng.fill(SCAN_CHUNKS.iter().sum(), -1., 1.);
    assert_scan_composes(
        initial,
        c.d_inner(),
        |range, state| {
            let rows = range.len();
            let x = Tensor::from_vec([rows, 1], input[range].to_vec())?;
            mamba(&c, &w, &x, state, Exact.writeback(rows))
        },
        |state| {
            let head = &state.heads[0];
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let prev = head.prev.as_ref().map(|(k, x)| (bits(k), bits(x)));
            (bits(&head.angle), bits(&head.ssm), prev)
        },
    )
}
