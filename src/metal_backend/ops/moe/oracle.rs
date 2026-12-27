//! Independent scalar checks for finite MoE fixtures. Native SIMD reductions
//! and GPU exponentials are compared against the original kernels on device.

/// Sort all valid experts, breaking equal values (including ±0) by lower ID.
/// Missing winners become expert zero with a +0 weight.
pub(crate) fn routes(logits: &[f32]) -> ([u32; 8], [f32; 8]) {
    let mut ranked: Vec<_> = logits
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, x)| x >= -f32::MAX)
        .collect();
    ranked.sort_by(|(_, a), (_, b)| b.partial_cmp(a).expect("invariant: NaNs filtered"));
    let mut ids = [0; 8];
    let mut scores = [0.0; 8];
    let mut denom = 0.0_f32;
    for (slot, &(id, value)) in ranked.iter().take(8).enumerate() {
        ids[slot] = id as u32;
        scores[slot] = (value - ranked[0].1).exp();
        denom += scores[slot];
    }
    for weight in &mut scores[..ranked.len().min(8)] {
        *weight /= denom.max(1.0e-20);
    }
    (ids, scores)
}

/// Reference for one 16-input lane of a u4 gs64 product. Unpack nibbles
/// directly instead of scaling inputs to match the shader's integer masks.
pub(crate) fn lane(x: &[f32; 16], packed: u64, scale: f32, bias: f32, prior: f32) -> f32 {
    let mut dot = 0.0;
    for (i, &v) in x.iter().enumerate() {
        dot = v.mul_add(((packed >> (4 * i)) & 15) as f32, dot);
    }
    let sum = x
        .chunks_exact(4)
        .map(|g| g[0] + g[1] + g[2] + g[3])
        .sum::<f32>();
    scale.mul_add(dot, sum.mul_add(bias, prior))
}

/// Slot-ordered reduction for one output column. The contraction of a
/// multiply and add into one rounded instruction depends on the math mode.
pub(crate) fn combine(
    residual: f32,
    down: [f32; 8],
    weights: [f32; 8],
    shared: f32,
    gate: f32,
    contract: bool,
) -> f32 {
    let add = |a: f32, b, c| if contract { a.mul_add(b, c) } else { a * b + c };
    let mut acc = residual;
    for (value, score) in down.into_iter().zip(weights) {
        acc = add(value, score, acc);
    }
    add(shared, 1.0 / (1.0 + (-gate).exp()), acc)
}

#[test]
fn route_ties_and_empty_slots() {
    let mut x = [f32::NEG_INFINITY; 256];
    x[1] = f32::NAN;
    x[254] = -f32::MAX;
    let (ids, scores) = routes(&x);
    assert_eq!(ids, [254, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(
        scores.map(f32::to_bits),
        [1.0_f32.to_bits(), 0, 0, 0, 0, 0, 0, 0]
    );
    for i in 0..9 {
        x[i * 31] = if i % 2 == 0 { -0.0 } else { 0.0 };
    }
    let (ids, scores) = routes(&x);
    assert_eq!(ids, [0, 31, 62, 93, 124, 155, 186, 217]);
    assert_eq!(scores, [0.125; 8]);
}

#[test]
fn ordered_products_detect_reassociation_and_contraction() {
    assert_eq!(lane(&[1.; 16], 0xfedc_ba98_7654_3210, 0.5, -1., 3.), 47.);
    let asymmetric = std::array::from_fn(|i| (i * i) as f32 - 40.);
    let projected = |packed| lane(&asymmetric, packed, 0.5, -1., 0.);
    assert_eq!(projected(0xfedc_ba98_7654_3210), 4200.);
    assert_ne!(
        projected(0xfedc_ba98_7654_3210),
        projected(0x0123_4567_89ab_cdef)
    );
    let down = [1e10, 1., -1e10, 2., 0., 0., 0., 0.];
    assert_eq!(combine(0., down, [0.125; 8], 1., 0., true), 0.75);
    let mut weights = [0.; 8];
    weights[0] = 1. - f32::EPSILON;
    let sum = |contract| combine(-1., [1. + f32::EPSILON; 8], weights, 0., 0., contract);
    assert_eq!(sum(false), 0.);
    assert_eq!(sum(true), -f32::EPSILON * f32::EPSILON);
}
