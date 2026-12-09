//! Embedding layers and token row extraction.

use crate::{AffineQuantizedTensor, InferError, Result, Tensor};
use rayon::prelude::*;

#[derive(Clone, Debug, PartialEq)]
/// Describes how the embedding weights are stored.
pub enum EmbeddingWeight {
    /// Stores a dense f32 table.
    Dense(Tensor),
    /// Stores an MLX micro-scaled table.
    MicroScaled(crate::MicroQuantizedTensor),
    /// Stores a native bf16 table in unified memory.
    #[cfg(gpu_metal)]
    DenseBf16(crate::DenseBf16Tensor),
    /// Stores a quantized affine table.
    AffineQuantized(AffineQuantizedTensor),
}

impl EmbeddingWeight {
    #[must_use]
    /// Returns the shape of the embedding table.
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Dense(tensor) => tensor.shape(),
            Self::MicroScaled(tensor) => tensor.shape(),
            #[cfg(gpu_metal)]
            Self::DenseBf16(tensor) => tensor.shape(),
            Self::AffineQuantized(tensor) => tensor.shape(),
        }
    }

    #[cfg(gpu_metal)]
    pub(crate) fn cpu_data_available(&self) -> bool {
        match self {
            Self::Dense(_) | Self::DenseBf16(_) | Self::MicroScaled(_) => true,
            Self::AffineQuantized(weight) => weight.cpu_data_available(),
        }
    }

    #[cfg(gpu_metal)]
    pub(crate) fn metal_release_byte_exact(&self) -> bool {
        match self {
            Self::Dense(_) | Self::DenseBf16(_) | Self::MicroScaled(_) => true,
            Self::AffineQuantized(weight) => weight.metal_embedding_byte_exact(),
        }
    }

    #[cfg(gpu_metal)]
    pub(crate) fn release_affine_cpu_data(&mut self, released: &mut Vec<(u64, usize)>) {
        if let Self::AffineQuantized(weight) = self {
            let weight_id = weight.weight_id();
            let bytes = weight.release_cpu_data();
            released.push((weight_id, bytes));
        }
    }

    #[cfg(gpu_metal)]
    pub(crate) fn move_packed_to_metal_shared(
        &mut self,
        metal: &crate::MetalExecutor,
    ) -> Result<()> {
        match self {
            Self::AffineQuantized(weight) => weight.move_packed_to_metal_shared(metal)?,
            Self::MicroScaled(weight) => weight.move_to_metal_shared(metal)?,
            _ => {}
        }
        Ok(())
    }
}

/// Extracts the embedding rows of a dense table.
///
/// # Errors
///
/// Returns an error if the table or a token is invalid.
pub fn embed_tokens(table: &Tensor, token_ids: &[usize]) -> Result<Tensor> {
    let (vocab, dim) = table.as_matrix()?;
    if token_ids.is_empty() {
        return Err(InferError::Dimension("empty token sequence".to_string()));
    }
    let mut out = Vec::with_capacity(token_ids.len() * dim);
    for token_id in token_ids {
        if *token_id >= vocab {
            return Err(InferError::Dimension(format!(
                "token id {token_id} outside vocab {vocab}"
            )));
        }
        out.extend_from_slice(table.row_slice(*token_id)?);
    }
    Tensor::from_vec(vec![token_ids.len(), dim], out)
}

/// Extracts the embedding rows from any storage.
///
/// # Errors
///
/// Returns an error if the table or a token is invalid.
pub fn embed_weight_tokens(table: &EmbeddingWeight, token_ids: &[usize]) -> Result<Tensor> {
    match table {
        EmbeddingWeight::Dense(table) => embed_tokens(table, token_ids),
        EmbeddingWeight::MicroScaled(table) => {
            if token_ids.is_empty() {
                return Err(InferError::Dimension("empty token sequence".into()));
            }
            let mut out = Vec::new();
            for &token in token_ids {
                out.extend(table.row(token)?);
            }
            Tensor::from_vec(vec![token_ids.len(), table.shape()[1]], out)
        }
        #[cfg(gpu_metal)]
        EmbeddingWeight::DenseBf16(table) => {
            if token_ids.is_empty() {
                return Err(InferError::Dimension("empty token sequence".to_string()));
            }
            let mut out = Vec::new();
            for &token in token_ids {
                out.extend(table.row(token)?);
            }
            Tensor::from_vec(vec![token_ids.len(), table.shape()[1]], out)
        }
        EmbeddingWeight::AffineQuantized(table) => embed_quantized_tokens(table, token_ids),
    }
}

fn embed_quantized_tokens(table: &AffineQuantizedTensor, token_ids: &[usize]) -> Result<Tensor> {
    let [vocab, dim] = table.shape() else {
        return Err(InferError::Dimension(format!(
            "quantized embedding expected rank 2, got {:?}",
            table.shape()
        )));
    };
    if token_ids.is_empty() {
        return Err(InferError::Dimension("empty token sequence".to_string()));
    }
    if let Some(token_id) = token_ids.iter().find(|&&id| id >= *vocab) {
        return Err(InferError::Dimension(format!(
            "token id {token_id} outside vocab {vocab}"
        )));
    }
    // Per-row parallel dequantization (each row is independent and the result
    // is byte-identical): done serially it cost ~55 µs per token, about 1.8 s
    // on the prefill path of a 32k prompt.
    let mut out = vec![0.0_f32; token_ids.len() * dim];
    out.par_chunks_mut((*dim).max(1))
        .zip(token_ids.par_iter())
        .try_for_each(|(out_row, &token_id)| -> Result<()> {
            out_row.copy_from_slice(&table.row(token_id)?);
            Ok(())
        })?;
    Tensor::from_vec(vec![token_ids.len(), *dim], out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gathers_embedding_rows() {
        let table = Tensor::from_vec(vec![3, 2], vec![1.0, 0.0, 0.0, 1.0, 2.0, 2.0])
            .expect("invariant: valid table");
        let out = embed_tokens(&table, &[2, 0]).expect("invariant: valid ids");
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.data(), &[2.0, 2.0, 1.0, 0.0]);
    }

    #[test]
    fn gathers_quantized_embedding_rows() {
        let packed = vec![0x0000_00ff, 0x0000_ff00, 0xffff_ffff];
        let scales =
            Tensor::from_vec(vec![3, 1], vec![1.0 / 255.0; 3]).expect("invariant: valid scales");
        let biases = Tensor::from_vec(vec![3, 1], vec![0.0; 3]).expect("invariant: valid biases");
        let table = EmbeddingWeight::AffineQuantized(
            AffineQuantizedTensor::new(&[3, 1], packed, scales, biases, 4, 8)
                .expect("invariant: valid compact embedding"),
        );

        let out = embed_weight_tokens(&table, &[2, 0]).expect("invariant: valid ids");

        assert_eq!(out.shape(), &[2, 4]);
        assert_eq!(out.data(), &[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    }
}
