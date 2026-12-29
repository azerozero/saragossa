//! BERT projections and attention scores use the same eight-lane f32 dot.
//! Parallelism splits token rows only, preserving the reduction and bias order.

use rayon::prelude::*;

/// Weights of a dense PyTorch linear layer: `W` row-major `[out, in]`
/// (HF layout unchanged, so `y = x @ Wᵀ + b` reads row by row), bias `[out]`.
pub(super) struct Linear {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub out_dim: usize,
    pub in_dim: usize,
}

/// γ/β pair of a LayerNorm (HF `weight`/`bias`), each `[hidden]`.
pub(super) struct LayerNormW {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

impl LayerNormW {
    pub(super) fn apply(&self, x: &mut [f32], eps: f32) {
        crate::ops::cpu::bert::layer_norm_inplace(x, &self.gamma, &self.beta, eps);
    }
}

/// f32 dot product with 8 accumulators (auto-vectorized on NEON, fixed
/// reduction order, hence deterministic).
#[inline]
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "dot: lengths differ");
    let mut acc = [0.0f32; 8];
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (xa, xb) in (&mut ca).zip(&mut cb) {
        for k in 0..8 {
            acc[k] += xa[k] * xb[k];
        }
    }
    let mut tail = 0.0f32;
    for (xa, xb) in ca.remainder().iter().zip(cb.remainder()) {
        tail += xa * xb;
    }
    let p0 = (acc[0] + acc[4]) + (acc[2] + acc[6]);
    let p1 = (acc[1] + acc[5]) + (acc[3] + acc[7]);
    (p0 + p1) + tail
}

/// PyTorch linear: `y[i,j] = dot(x[i,·], W[j,·]) + b[j]`, `x` row-major
/// `[rows, in]`; allocates and returns `[rows, out]`. Parallelized per row `i`
/// (each token is independent; deterministic, see the module doc).
///
/// # Panics
///
/// `debug_assert!` only: shapes are validated once when the weights load
/// (`weights.rs`), so the forward pass runs on consistent dims.
pub(super) fn linear(x: &[f32], rows: usize, lin: &Linear) -> Vec<f32> {
    debug_assert_eq!(x.len(), rows * lin.in_dim, "linear: shape x");
    let mut y = vec![0.0f32; rows * lin.out_dim];
    y.par_chunks_mut(lin.out_dim)
        .zip(x.par_chunks(lin.in_dim))
        .for_each(|(yrow, xrow)| {
            for (j, yj) in yrow.iter_mut().enumerate() {
                let wrow = &lin.w[j * lin.in_dim..(j + 1) * lin.in_dim];
                *yj = dot(xrow, wrow) + lin.b[j];
            }
        });
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum()
    }

    #[test]
    fn dot_matches_naive_on_odd_length() {
        // 387 is not a multiple of 8, which exercises the remainder.
        let a: Vec<f32> = (0..387).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..387).map(|i| (i as f32 * 0.11).cos()).collect();
        let got = f64::from(dot(&a, &b));
        let want = naive_dot(&a, &b);
        assert!((got - want).abs() < 1e-3, "dot {got} vs naive {want}");
    }

    #[test]
    fn dot_keeps_eight_lanes_then_adds_the_tail() {
        // A left-to-right sum loses the 1. Adding the tail to lane 0 loses it too.
        let x = [
            1e20, 1., -1e20, 3., 0., 0., 0., 0., 0., 2., 0., 4., 0., 0., 0., 0., 0.25,
        ];
        let w = [1.; 17];
        assert_eq!(dot(&x, &w).to_bits(), 10.25_f32.to_bits());
        let projection = Linear {
            w: w.to_vec(),
            b: vec![0.5],
            out_dim: 1,
            in_dim: x.len(),
        };
        assert_eq!(linear(&x, 1, &projection)[0].to_bits(), 10.75_f32.to_bits());
    }

    #[test]
    fn linear_matches_naive() {
        let lin = Linear {
            // W [2, 3] row-major: rows (1,2,3) and (4,5,6).
            w: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            b: vec![0.5, -0.5],
            out_dim: 2,
            in_dim: 3,
        };
        let x = vec![1.0, 0.0, -1.0, 2.0, 2.0, 2.0];
        let y = linear(&x, 2, &lin);
        // row 0: (1-3)+0.5 = -1.5 ; (4-6)-0.5 = -2.5
        // row 1: (2+4+6)+0.5 = 12.5 ; (8+10+12)-0.5 = 29.5
        assert_eq!(y, vec![-1.5, -2.5, 12.5, 29.5]);
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// INVARIANT: `dot` never panics and matches the naive f64 version
        /// (tolerance proportional to the magnitude; bounded inputs).
        #[test]
        fn dot_never_panics_matches_naive(
            v in prop::collection::vec((-10.0f32..10.0, -10.0f32..10.0), 0..512)
        ) {
            let a: Vec<f32> = v.iter().map(|p| p.0).collect();
            let b: Vec<f32> = v.iter().map(|p| p.1).collect();
            let got = f64::from(dot(&a, &b));
            let want: f64 = a.iter().zip(&b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
            prop_assert!((got - want).abs() <= 1e-2 + want.abs() * 1e-4,
                "dot {got} vs naive {want}");
        }
    }
}
