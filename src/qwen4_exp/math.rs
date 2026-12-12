//! f32 operations of the `qwen4_exp` CPU reference (transformers 5.20.2 transcriptions).

use rayon::prelude::*;

use crate::{Result, Tensor};

/// `x · Wᵀ` for `x` `[T, in]` and `W` `[out, in]`.
pub(crate) fn linear(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    x.matmul_rhs_t(weight)
}

/// `σ(x) = 1/(1+e⁻ˣ)`.
pub(crate) fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// `SiLU(x) = x·σ(x)`.
pub(crate) fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

/// `Qwen4ExpTextRMSNorm`: normalizes each group of `group` values (the whole
/// row if `group` equals its width) then multiplies by `1 + w` (gains centered
/// on 0).
pub(crate) fn rms_norm_1p(
    x: &[f32],
    width: usize,
    group: usize,
    weight: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = x.to_vec();
    out.par_chunks_mut(width).for_each(|row| {
        for chunk in row.chunks_exact_mut(group) {
            let mean = chunk.iter().map(|v| v * v).sum::<f32>() / group as f32;
            let inv = 1.0 / (mean + eps).sqrt();
            chunk.iter_mut().for_each(|v| *v *= inv);
        }
        for (v, w) in row.iter_mut().zip(weight) {
            *v *= 1.0 + w;
        }
    });
    out
}

/// Partial `rotate_half` RoPE on the first `2·freqs.len()` dimensions of
/// each head of `x` (flattened `[heads, head_dim]`), at position `position`.
///
/// In text-only mode the three mRoPE axes carry the same position, so the
/// interleaved recomposition `[11,11,10]` is the identity.
pub(crate) fn rope_in_place(head: &mut [f32], freqs: &[f32], position: usize) {
    let half = freqs.len();
    for (i, &freq) in freqs.iter().enumerate() {
        // Same computation as transformers: `pos·inv_freq` in f32, then cos/sin.
        let angle = position as f32 * freq;
        let (sin, cos) = angle.sin_cos();
        let (a, b) = (head[i], head[i + half]);
        head[i] = a * cos - b * sin;
        head[i + half] = b * cos + a * sin;
    }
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
