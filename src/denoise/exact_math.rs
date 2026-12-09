//! Deterministic `exp`, sigmoid and `tanh`, shared by the CPU and the GPU.
//!
//! Apple's libm and the Metal functions do not round the same way; only the
//! basic IEEE operations (+, −, ×, ÷, round to nearest even) give a
//! bit-identical result on both sides. The functions below use only those,
//! in the same order as their MSL twin [`MSL`], compiled without fast-math or
//! FMA contraction. The ±80 bounds avoid any subnormal, which the GPU could
//! flush to zero.

const LOG2E: f32 = std::f32::consts::LOG2_E;
// Cody-Waite: `n · LN2_HI` is exact for |n| < 2⁸.
const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
const LN2_LO: f32 = f32::from_bits(0x35bf_be8e);

/// `eˣ` with `x` clamped to ±80; error of a few ulp.
pub(crate) fn exp(x: f32) -> f32 {
    // Same as the MSL ternary for every x, NaN included.
    let x = x.clamp(-80.0, 80.0);
    let n = (x * LOG2E).round_ties_even();
    let r = x - n * LN2_HI;
    let r = r - n * LN2_LO;
    // Order-7 Taylor on |r| ≤ ln2/2: remainder < 1 ulp.
    let mut p = 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

pub(crate) fn tanh(x: f32) -> f32 {
    let a = if x < 0.0 { -x } else { x };
    let t = 1.0 - 2.0 / (exp(a + a) + 1.0);
    if x < 0.0 {
        -t
    } else {
        t
    }
}

/// MSL twin of the functions above, to be included in a Metal source.
#[cfg(gpu_metal)]
pub(crate) const MSL: &str = r"
static inline float dfx_exp(float x) {
    #pragma METAL fp contract(off)
    x = x < -80.0f ? -80.0f : (x > 80.0f ? 80.0f : x);
    const float n = rint(x * as_type<float>(0x3fb8aa3bu));
    float r = x - n * as_type<float>(0x3f317200u);
    r = r - n * as_type<float>(0x35bfbe8eu);
    float p = 1.0f / 5040.0f;
    p = p * r + 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    return p * as_type<float>(uint(int(n) + 127) << 23);
}
static inline float dfx_sigmoid(float x) {
    #pragma METAL fp contract(off)
    return 1.0f / (1.0f + dfx_exp(-x));
}
static inline float dfx_tanh(float x) {
    #pragma METAL fp contract(off)
    const float a = x < 0.0f ? -x : x;
    const float t = 1.0f - 2.0f / (dfx_exp(a + a) + 1.0f);
    return x < 0.0f ? -t : t;
}
";

#[cfg(test)]
mod tests {
    #[test]
    fn close_to_libm() {
        for i in -2000..=2000 {
            let x = i as f32 * 0.01;
            let rel = |a: f32, b: f32| ((a - b) / b.abs().max(1e-30)).abs();
            assert!(rel(super::exp(x), x.exp()) < 1e-6, "exp({x})");
            assert!((super::sigmoid(x) - 1.0 / (1.0 + (-x).exp())).abs() < 1e-6);
            assert!((super::tanh(x) - x.tanh()).abs() < 1e-6, "tanh({x})");
        }
    }
}
