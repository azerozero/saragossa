//! BERT row operations. LayerNorm statistics and erf use f64 even though
//! the residual, softmax and affine transforms use f32.

/// Element-wise in-place addition (residual).
pub(crate) fn add_inplace(x: &mut [f32], y: &[f32]) {
    debug_assert_eq!(x.len(), y.len(), "residual: shapes differ");
    for (a, b) in x.iter_mut().zip(y.iter()) {
        *a += b;
    }
}

/// In-place LayerNorm on each `[hidden]` row: `y = (x-µ)/√(σ²+eps)·γ+β`.
/// µ/σ² are accumulated in f64 (h=384: negligible cost, better stability; the
/// parity with MLX f32 is well within the cosine tolerance).
pub(crate) fn layer_norm_inplace(x: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32) {
    let hidden = gamma.len();
    debug_assert_eq!(hidden, beta.len());
    debug_assert_eq!(x.len() % hidden, 0, "layer_norm: shape x");
    for row in x.chunks_exact_mut(hidden) {
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / hidden as f64;
        let var = row
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / hidden as f64;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for (v, (g, b)) in row.iter_mut().zip(gamma.iter().zip(beta)) {
            let n = ((f64::from(*v) - mean) * inv) as f32;
            *v = n * g + b;
        }
    }
}

/// Gauss error function, Abramowitz & Stegun 7.1.26 approximation evaluated
/// in f64 (max absolute error ~1.5e-7, well below the f32 noise of the
/// forward pass). Rust std does not expose `erf`; this avoids a libm
/// dependency.
fn erf(x: f64) -> f64 {
    const A1: f64 = 0.254_829_592;
    const A2: f64 = -0.284_496_736;
    const A3: f64 = 1.421_413_741;
    const A4: f64 = -1.453_152_027;
    const A5: f64 = 1.061_405_429;
    const P: f64 = 0.327_591_1;
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + P * x);
    let poly = ((((A5 * t + A4) * t + A3) * t + A2) * t + A1) * t;
    sign * (1.0 - poly * (-x * x).exp())
}

/// **Exact** gelu (erf variant, NOT the tanh approximation; this is BERT's
/// `"hidden_act": "gelu"`) applied in place:
/// `gelu(x) = x · (1 + erf(x/√2)) / 2`.
pub(crate) fn gelu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let xf = f64::from(*v);
        *v = (xf * 0.5 * (1.0 + erf(xf * std::f64::consts::FRAC_1_SQRT_2))) as f32;
    }
}

/// Numerically stable in-place softmax (max subtracted), over one row of
/// attention scores. Empty input: no-op.
pub(crate) fn softmax_inplace(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return;
    }
    // A finite maximum mixed with a NaN must propagate the NaN to every lane.
    let sum = super::exp_sum(x, max);
    for v in x.iter_mut() {
        *v /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_norm_zero_mean_unit_var() {
        let mut x = vec![1.0f32, 2.0, 3.0, 4.0];
        layer_norm_inplace(&mut x, &[1.; 4], &[0.; 4], 1e-12);
        let mean: f32 = x.iter().sum::<f32>() / 4.0;
        let var: f32 = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-6, "mean {mean}");
        assert!((var - 1.0).abs() < 1e-4, "variance {var}");
    }

    #[test]
    fn layer_norm_keeps_the_mean_between_adjacent_f32_values() {
        // The two means are halfway between adjacent f32 values, in opposite orders.
        let mut rows = [16_777_216., 16_777_218., 16_777_218., 16_777_216.];
        layer_norm_inplace(&mut rows, &[0.25, 2.], &[1., -0.5], 1e-12);
        assert_eq!(rows, [0.75, 1.5, 1.25, -2.5]);
    }

    #[test]
    fn erf_reference_values() {
        // Reference values (tables); tolerance = documented A&S max error.
        for (x, want) in [
            (0.0, 0.0),
            (0.5, 0.520_499_877_8),
            (1.0, 0.842_700_792_9),
            (2.0, 0.995_322_265_0),
            (-1.0, -0.842_700_792_9),
        ] {
            let got = erf(x);
            assert!(
                (got - want).abs() < 2e-7,
                "erf({x}) = {got}, expected {want}"
            );
        }
    }

    #[test]
    fn gelu_reference_values() {
        // gelu(0)=0; gelu(1)=0.841345; gelu(-1)=-0.158655 (erf variant).
        let mut x = vec![0.0f32, 1.0, -1.0];
        gelu_inplace(&mut x);
        assert!(x[0].abs() < 1e-7);
        assert!((x[1] - 0.841_345).abs() < 1e-5, "gelu(1)={}", x[1]);
        assert!((x[2] + 0.158_655).abs() < 1e-5, "gelu(-1)={}", x[2]);
    }

    #[test]
    fn softmax_preserves_non_finite_maxima_and_propagates_nan_sums() {
        softmax_inplace(&mut []);
        for mut row in [
            [f32::NEG_INFINITY; 3],
            [0., f32::INFINITY, -0.],
            [f32::NAN; 3],
        ] {
            let before = row.map(f32::to_bits);
            softmax_inplace(&mut row);
            assert_eq!(row.map(f32::to_bits), before);
        }
        let mut row = [1., f32::NAN, 2.];
        softmax_inplace(&mut row);
        assert!(row.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn softmax_sums_to_one_and_orders() {
        let mut x = vec![1.0f32, 2.0, 3.0];
        softmax_inplace(&mut x);
        let sum: f32 = x.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(x[2] > x[1] && x[1] > x[0]);
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// INVARIANT: softmax yields a distribution (sum 1, values in
        /// [0,1]) for any finite non-empty input.
        #[test]
        fn softmax_is_distribution(mut x in prop::collection::vec(-50.0f32..50.0, 1..128)) {
            softmax_inplace(&mut x);
            let sum: f32 = x.iter().sum();
            prop_assert!((sum - 1.0).abs() < 1e-4, "sum {sum}");
            prop_assert!(x.iter().all(|&v| (0.0..=1.0 + 1e-6).contains(&v)));
        }

        /// INVARIANT: erf is odd, bounded within ]-1, 1[ and increasing.
        #[test]
        fn erf_odd_bounded_monotonic(x in -6.0f64..6.0, dx in 1e-3f64..1.0) {
            prop_assert!((erf(x) + erf(-x)).abs() < 3e-7);
            prop_assert!(erf(x).abs() <= 1.0);
            prop_assert!(erf(x + dx) >= erf(x) - 3e-7);
        }

        /// INVARIANT: layer_norm never panics and yields finite values
        /// for any finite input (γ=1, β=0).
        #[test]
        fn layer_norm_finite(mut x in prop::collection::vec(-100.0f32..100.0, 8..64)) {
            let h = x.len();
            layer_norm_inplace(&mut x, &vec![1.; h], &vec![0.; h], 1e-12);
            prop_assert!(x.iter().all(|v| v.is_finite()));
        }
    }
}
