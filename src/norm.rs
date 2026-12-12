//! RMS normalizations used by the decoder layers.

use crate::{InferError, Result, Tensor};
use rayon::prelude::*;

/// Row count from which a norm runs in parallel.
const PARALLEL_MIN_ROWS: usize = 64;

/// Applies a standard LayerNorm row by row.
///
/// Unlike RMSNorm, Whisper subtracts the mean before normalizing by the
/// variance. `weight` and `bias` are broadcast over the last dimension.
///
/// # Errors
///
/// Returns an error if the input, weight or bias shapes are
/// incompatible.
pub fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f32) -> Result<Tensor> {
    let (rows, dim) = x.as_matrix()?;
    let weight_data = norm_vector(weight, dim, "LayerNorm weight")?;
    let bias_data = norm_vector(bias, dim, "LayerNorm bias")?;
    // Parallel per row (each row is independent, same intra-row compute order
    // so the result is byte-identical). The Whisper encoder normalizes [1500,1280] x64.
    let input = x.data();
    let mut out = vec![0.0_f32; rows * dim];
    out.par_chunks_mut(dim)
        .enumerate()
        .for_each(|(row, out_row)| {
            let xs = &input[row * dim..(row + 1) * dim];
            let mean = xs.iter().sum::<f32>() / dim as f32;
            let variance = xs
                .iter()
                .map(|value| {
                    let centered = value - mean;
                    centered * centered
                })
                .sum::<f32>()
                / dim as f32;
            let inv_std = 1.0 / (variance + eps).sqrt();
            for (col, slot) in out_row.iter_mut().enumerate() {
                *slot = (xs[col] - mean) * inv_std * weight_data[col] + bias_data[col];
            }
        });
    Tensor::from_vec(vec![rows, dim], out)
}

/// Applies an RMS normalization row by row.
///
/// # Errors
///
/// Returns an error if the input or weight shapes are incompatible.
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let (rows, dim) = x.as_matrix()?;
    let weight_data = norm_vector(weight, dim, "RMSNorm weight")?;
    let input = x.data();
    let mut out = vec![0.0_f32; rows * dim];
    let norm_row = |(row, out_row): (usize, &mut [f32])| {
        let xs = &input[row * dim..(row + 1) * dim];
        let mean_square = xs.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inv_rms = 1.0 / (mean_square + eps).sqrt();
        for (col, slot) in out_row.iter_mut().enumerate() {
            *slot = xs[col] * inv_rms * weight_data[col];
        }
    };
    // Parallel per row beyond one batch (same intra-row order, so the result is
    // byte-identical): MTP seeding and the final prefill norm normalize the
    // whole prompt, ~0.1 ms per thousand rows when serial. Decode (one row)
    // stays sequential, with no rayon round trip.
    if rows >= PARALLEL_MIN_ROWS {
        out.par_chunks_mut(dim.max(1))
            .enumerate()
            .for_each(norm_row);
    } else {
        out.chunks_mut(dim.max(1)).enumerate().for_each(norm_row);
    }
    Tensor::from_vec(vec![rows, dim], out)
}

fn norm_vector<'a>(tensor: &'a Tensor, dim: usize, label: &str) -> Result<&'a [f32]> {
    match tensor.shape() {
        [n] if *n == dim => Ok(tensor.data()),
        [1, n] if *n == dim => Ok(tensor.data()),
        _ => Err(InferError::Dimension(format!(
            "{label} expected [{dim}] or [1,{dim}], got {:?}",
            tensor.shape()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_norm_matches_manual_values() {
        let x = Tensor::from_vec(vec![2, 2], vec![1.0, 3.0, 2.0, 6.0]).expect("invariant: valid x");
        let weight = Tensor::from_vec(vec![2], vec![1.0, 2.0]).expect("invariant: valid w");
        let bias = Tensor::from_vec(vec![2], vec![0.5, -0.5]).expect("invariant: valid b");
        let out = layer_norm(&x, &weight, &bias, 0.0).expect("invariant: valid norm");
        assert_eq!(out.shape(), &[2, 2]);
        assert!((out.data()[0] - -0.5).abs() < 1.0e-6);
        assert!((out.data()[1] - 1.5).abs() < 1.0e-6);
        assert!((out.data()[2] - -0.5).abs() < 1.0e-6);
        assert!((out.data()[3] - 1.5).abs() < 1.0e-6);
    }

    #[test]
    fn rms_norm_matches_manual_value() {
        let x = Tensor::from_vec(vec![1, 2], vec![3.0, 4.0]).expect("invariant: valid x");
        let weight = Tensor::from_vec(vec![2], vec![1.0, 2.0]).expect("invariant: valid w");
        let out = rms_norm(&x, &weight, 0.0).expect("invariant: valid norm");
        let scale = 1.0 / ((25.0_f32 / 2.0).sqrt());
        assert!((out.data()[0] - 3.0 * scale).abs() < 1.0e-6);
        assert!((out.data()[1] - 4.0 * scale * 2.0).abs() < 1.0e-6);
    }
}
