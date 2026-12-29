//! Flash-Next keeps its partial rotation and shares the CPU reference arithmetic.

#[cfg(test)]
pub(crate) use crate::ops::cpu::relative_error;
pub(crate) use crate::ops::cpu::{linear, rms_norm_1p, sigmoid, silu};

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
