//! Select before entering Rayon. A worker need not inherit test overrides.
use crate::ops::cpu;

#[derive(Clone, Copy)]
pub(crate) struct AudioMath {
    shared: bool,
}

impl AudioMath {
    pub(crate) fn resolve(_site: &'static str) -> Self {
        let shared = crate::runtime_flags::AudioOps::resolve().cpu;
        #[cfg(all(test, gpu_metal))]
        if shared {
            crate::metal_backend::ops::shadow::visit(_site);
        }
        Self { shared }
    }

    // Keep both callees visible to the optimizer, including inside Rayon.
    #[inline]
    pub(crate) fn dot(self, left: &[f32], right: &[f32]) -> f32 {
        if self.shared {
            cpu::dot(left, right)
        } else {
            dot(left, right)
        }
    }

    #[inline]
    pub(crate) fn gelu(self, value: f32) -> f32 {
        if self.shared {
            cpu::gelu_scalar(value)
        } else {
            gelu_scalar(value)
        }
    }

    #[inline]
    pub(crate) fn softmax(self, values: &mut [f32]) {
        if self.shared {
            cpu::softmax_in_place(values);
        } else {
            softmax_in_place(values);
        }
    }

    #[cfg(test)]
    pub(crate) fn select(shared: bool) -> Self {
        Self { shared }
    }
}

// NOTE: Keep one copy of the pre-migration audio arithmetic as the
// default path and independent oracle until promotion.
fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right.iter())
        .map(|(left, right)| left * right)
        .sum()
}

fn gelu_scalar(value: f32) -> f32 {
    0.5 * value * (1.0 + erf_approx(value * std::f32::consts::FRAC_1_SQRT_2))
}

fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_72) * t
            + 0.254_829_6)
            * t
            * (-x * x).exp();
    sign * y
}

fn softmax_in_place(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for value in values.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    if sum > 0.0 {
        for value in values.iter_mut() {
            *value /= sum;
        }
    }
}

#[test]
fn shared_audio_math_matches_frozen_bits() {
    let before = AudioMath::select(false);
    let after = AudioMath::select(true);
    let bits = |xs: &[f32]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut cases = vec![
        vec![],
        vec![-0.0],
        vec![0.0, -0.0, 0.0],
        vec![1e20, 1.0, -1e20, 3., 0.25],
        vec![0., f32::NEG_INFINITY, 1.],
        vec![f32::INFINITY, 1., f32::INFINITY],
        vec![f32::NEG_INFINITY; 3],
        vec![-1., f32::from_bits(0x7fc00042), -0.0],
    ];
    for n in [
        1, 2, 7, 8, 9, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049,
    ] {
        cases.push((0..n).map(|i| ((i * 37) % 109) as f32 / 8. - 6.).collect());
    }
    for row in cases {
        let rhs = row.iter().rev().copied().collect::<Vec<_>>();
        let mut a = row.clone();
        let mut b = row.clone();
        before.softmax(&mut a);
        after.softmax(&mut b);
        assert_eq!(bits(&a), bits(&b));
        assert_eq!(
            before.dot(&row, &rhs).to_bits(),
            after.dot(&row, &rhs).to_bits()
        );
        for v in row {
            assert_eq!(before.gelu(v).to_bits(), after.gelu(v).to_bits());
        }
    }
    let mut uniform = [-1.; 3];
    after.softmax(&mut uniform);
    assert_eq!(uniform, [1.0 / 3.; 3]);
    assert_eq!(after.dot(&[1e20, 1., -1e20, 3., 0.25], &[1.; 5]), 3.25);
    assert_eq!(after.gelu(-0.0).to_bits(), (-0.0_f32).to_bits());
}
