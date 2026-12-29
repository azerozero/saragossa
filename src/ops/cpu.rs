//! Pure CPU arithmetic. The caller chooses the model, precision and layout.

#[cfg(feature = "embed")]
pub(crate) mod bert;
mod norm;

pub(crate) use norm::{norm_vector, rms_norm_1p, rms_norm_heads, rms_norm_row};

#[cfg(feature = "tts")]
pub(crate) use crate::{activation::gelu_scalar, tensor::dot};
use crate::{Result, Tensor};

/// Audio attention has no temperature, mask or fallback distribution.
/// In particular, keep the transformed row if its sum is NaN.
#[cfg(feature = "tts")]
pub(crate) fn softmax_in_place(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total = exp_sum(values, max);
    if total > 0.0 {
        for x in values {
            *x /= total;
        }
    }
}

/// Audio and BERT agree on the exponential reduction, but handle non-finite
/// scores differently before and after it.
#[cfg(any(feature = "tts", feature = "embed"))]
fn exp_sum(values: &mut [f32], max: f32) -> f32 {
    let mut total = 0.0_f32;
    for x in values {
        *x = (*x - max).exp();
        total += *x;
    }
    total
}

/// `x · Wᵀ` for `x` `[T, in]` and `W` `[out, in]`.
pub(crate) fn linear(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    x.matmul_rhs_t(weight)
}

/// `σ(x) = 1/(1+e⁻ˣ)`.
pub(crate) fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// Preserve the product with the rounded sigmoid. Tensor SiLU divides instead.
pub(crate) fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

/// Relative error `‖a − b‖ / max(‖b‖, 1e-30)` and maximum absolute difference.
#[cfg(test)]
pub(crate) fn relative_error(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    let mut max = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = f64::from(x) - f64::from(y);
        num += d * d;
        den += f64::from(y) * f64::from(y);
        max = max.max(d.abs());
    }
    (num.sqrt() / den.sqrt().max(1e-30), max)
}
