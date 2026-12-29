//! Scalar operations with the original f32 summation and rounding order.
pub(crate) use crate::{activation::gelu_scalar, tensor::dot};

/// Audio attention has no temperature, mask or fallback distribution.
/// In particular, keep the transformed row if its sum is NaN.
pub(crate) fn softmax_in_place(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0_f32;
    for x in &mut *values {
        *x = (*x - max).exp();
        total += *x;
    }
    if total > 0.0 {
        for x in values {
            *x /= total;
        }
    }
}
