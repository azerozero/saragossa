//! RMS normalization with the original f32 reduction and gain order.

use crate::{InferError, Result, Tensor};
use rayon::prelude::*;

pub(crate) fn norm_vector<'a>(tensor: &'a Tensor, dim: usize, label: &str) -> Result<&'a [f32]> {
    match tensor.shape() {
        [n] if *n == dim => Ok(tensor.data()),
        [1, n] if *n == dim => Ok(tensor.data()),
        _ => Err(InferError::Dimension(format!(
            "{label} expected [{dim}] or [1,{dim}], got {:?}",
            tensor.shape()
        ))),
    }
}

fn inverse_rms(row: &[f32], eps: f32) -> f32 {
    let mean = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
    1.0 / (mean + eps).sqrt()
}

/// Normalize before multiplying by the direct gain, including before RoPE.
pub(crate) fn rms_norm_row(xs: &[f32], out: &mut [f32], weight: &[f32], eps: f32) {
    let inv = inverse_rms(xs, eps);
    for (col, slot) in out.iter_mut().enumerate() {
        *slot = xs[col] * inv * weight[col];
    }
}

/// One gain vector broadcasts to all heads. The caller checks the head count.
pub(crate) fn rms_norm_heads(
    x: &Tensor,
    head_dim: usize,
    weight: Option<&Tensor>,
    eps: f32,
) -> Result<Tensor> {
    if head_dim == 0 {
        return Err(InferError::Dimension(
            "RMSNorm head_dim must be positive".into(),
        ));
    }
    let gain = weight
        .map(|w| norm_vector(w, head_dim, "RMSNorm head weight"))
        .transpose()?;
    let mut out = x.data().to_vec();
    for (xs, dst) in x
        .data()
        .chunks_exact(head_dim)
        .zip(out.chunks_exact_mut(head_dim))
    {
        if let Some(w) = gain {
            rms_norm_row(xs, dst, w, eps);
        } else {
            let inv = inverse_rms(xs, eps);
            dst.iter_mut().for_each(|v| *v *= inv);
        }
    }
    Tensor::from_vec(x.shape(), out)
}

/// Olala and Flash-Next normalize by group before applying the full row of `1 + w`.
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
            let inv = inverse_rms(chunk, eps);
            chunk.iter_mut().for_each(|v| *v *= inv);
        }
        for (v, w) in row.iter_mut().zip(weight) {
            *v *= 1.0 + w;
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_heads_rejects_zero_head_dim() -> Result<()> {
        let x = Tensor::from_vec([1, 2], vec![1., 2.])?;
        assert!(matches!(
            rms_norm_heads(&x, 0, None, 1e-5),
            Err(InferError::Dimension(_))
        ));
        Ok(())
    }

    #[test]
    fn odd_heads_keep_unit_direct_and_offset_gains_distinct() -> Result<()> {
        let row = [1., -2., 3., 4., -5., 6.];
        let x = Tensor::from_vec([2, 6], row.repeat(2))?;
        let w = Tensor::from_vec([1, 3], vec![-1., 0.25, 2.])?;
        let eps = 1e-5;
        let unit = rms_norm_heads(&x, 3, None, eps)?;
        let direct = rms_norm_heads(&x, 3, Some(&w), eps)?;
        let gain = [-1., 0.25, 2., 0., -0.5, 1.5];
        let shifted = rms_norm_1p(x.data(), 6, 3, &gain, eps);
        for (i, head) in x.data().chunks_exact(3).enumerate() {
            let (a, b, c) = (head[0], head[1], head[2]);
            let inv = 1. / (((a * a + b * b) + c * c) / 3. + eps).sqrt();
            for (j, value) in head.iter().enumerate() {
                let k = i * 3 + j;
                let normalized = value * inv;
                assert_eq!(unit.data()[k].to_bits(), normalized.to_bits());
                assert_eq!(
                    direct.data()[k].to_bits(),
                    (normalized * w.data()[j]).to_bits()
                );
                assert_eq!(
                    shifted[k].to_bits(),
                    (normalized * (1. + gain[k % 6])).to_bits()
                );
            }
        }
        let wrong = Tensor::from_vec([3, 1], vec![1.; 3])?;
        assert!(rms_norm_heads(&x, 3, Some(&wrong), eps).is_err());
        Ok(())
    }
}
