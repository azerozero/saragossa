//! Dense f32 CPU tensor and basic operations.

use crate::error::{InferError, Result};
use rayon::prelude::*;

const PARALLEL_MATMUL_OUTPUT_THRESHOLD: usize = 1024;
const PARALLEL_MATMUL_INNER_THRESHOLD: usize = 128;
const PARALLEL_MAP_THRESHOLD: usize = 8192;

#[derive(Clone, Debug, PartialEq)]
/// Dense CPU tensor with an explicit shape.
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    /// Builds a tensor from its shape and data.
    ///
    /// # Errors
    ///
    /// Returns an error if the shape does not match the data.
    pub fn from_vec(shape: impl Into<Vec<usize>>, data: Vec<f32>) -> Result<Self> {
        let shape = shape.into();
        let expected = element_count(&shape)?;
        if expected != data.len() {
            return Err(InferError::Shape(format!(
                "shape={shape:?} expects {expected} elements, got {}",
                data.len()
            )));
        }
        Ok(Self { shape, data })
    }

    /// Builds a `[1, n]` row from contiguous data.
    ///
    /// # Errors
    ///
    /// Returns an error if the shape computation overflows.
    pub fn row(data: Vec<f32>) -> Result<Self> {
        Self::from_vec(vec![1, data.len()], data)
    }

    /// Builds a zero-filled tensor.
    ///
    /// # Errors
    ///
    /// Returns an error if the element count overflows.
    pub fn zeros(shape: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = shape.into();
        let len = element_count(&shape)?;
        Ok(Self {
            shape,
            data: vec![0.0; len],
        })
    }

    #[must_use]
    /// Returns the tensor shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[must_use]
    /// Returns the contiguous tensor data.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Frees the CPU data while keeping the tensor shape.
    ///
    /// Reserved for weights already copied into resident Metal buffers.
    pub(crate) fn release_data(&mut self) -> usize {
        std::mem::take(&mut self.data).len()
    }

    #[must_use]
    /// Returns the element count.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Bytes retained by the data, including unused capacity.
    pub(crate) fn capacity_bytes(&self) -> usize {
        self.data.capacity() * size_of::<f32>()
    }

    #[must_use]
    /// Tells whether the tensor has no elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[must_use]
    /// Returns the tensor rank.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Interprets the shape as a matrix.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is not rank 2.
    pub fn as_matrix(&self) -> Result<(usize, usize)> {
        match self.shape.as_slice() {
            [rows, cols] => Ok((*rows, *cols)),
            _ => Err(InferError::Dimension(format!(
                "tensor expected rank 2, got {:?}",
                self.shape
            ))),
        }
    }

    /// Interprets the tensor as a single row.
    ///
    /// # Errors
    ///
    /// Returns an error if the shape is not `[1, n]`.
    pub fn as_row(&self) -> Result<&[f32]> {
        match self.shape.as_slice() {
            [1, _] => Ok(&self.data),
            _ => Err(InferError::Dimension(format!(
                "row expected [1, n], got {:?}",
                self.shape
            ))),
        }
    }

    /// Returns a slice of one matrix row.
    ///
    /// # Errors
    ///
    /// Returns an error if the rank or the row index is invalid.
    pub fn row_slice(&self, row: usize) -> Result<&[f32]> {
        let (rows, cols) = self.as_matrix()?;
        if row >= rows {
            return Err(InferError::Dimension(format!(
                "row {row} out of bounds for {rows} rows"
            )));
        }
        let start = row * cols;
        Ok(&self.data[start..start + cols])
    }

    /// Returns the last row of a matrix.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is not a non-empty matrix.
    pub fn last_row(&self) -> Result<&[f32]> {
        let (rows, _) = self.as_matrix()?;
        if rows == 0 {
            return Err(InferError::Dimension(
                "last_row on a matrix without rows".to_string(),
            ));
        }
        self.row_slice(rows - 1)
    }

    /// Applies a transformation elementwise.
    pub fn map(&self, mut f: impl FnMut(f32) -> f32) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().copied().map(&mut f).collect(),
        }
    }

    /// Applies a transformation elementwise, parallelized above a
    /// threshold (element order does not matter, so the result is byte-identical
    /// to the sequential one). For large tensors (GELU encoder `[1500,5120]`).
    pub fn par_map(&self, f: impl Fn(f32) -> f32 + Send + Sync) -> Self {
        let data = if self.data.len() >= PARALLEL_MAP_THRESHOLD {
            self.data.par_iter().copied().map(f).collect()
        } else {
            self.data.iter().copied().map(f).collect()
        };
        Self {
            shape: self.shape.clone(),
            data,
        }
    }

    /// Adds two tensors of the same shape.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes differ.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        if self.shape != rhs.shape {
            return Err(InferError::Dimension(format!(
                "add shape gauche={:?}, droite={:?}",
                self.shape, rhs.shape
            )));
        }
        let data = if self.data.len() >= PARALLEL_MAP_THRESHOLD {
            self.data
                .par_iter()
                .zip(rhs.data.par_iter())
                .map(|(a, b)| a + b)
                .collect()
        } else {
            self.data
                .iter()
                .zip(rhs.data.iter())
                .map(|(a, b)| a + b)
                .collect()
        };
        Ok(Self {
            shape: self.shape.clone(),
            data,
        })
    }

    /// Multiplies two tensors elementwise.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes differ.
    pub fn mul_elementwise(&self, rhs: &Self) -> Result<Self> {
        if self.shape != rhs.shape {
            return Err(InferError::Dimension(format!(
                "mul shape gauche={:?}, droite={:?}",
                self.shape, rhs.shape
            )));
        }
        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(a, b)| a * b)
            .collect();
        Ok(Self {
            shape: self.shape.clone(),
            data,
        })
    }

    /// Adds a bias row by row.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes are not compatible.
    pub fn add_row_bias(&self, bias: &Self) -> Result<Self> {
        let (rows, cols) = self.as_matrix()?;
        let bias_data = match bias.shape.as_slice() {
            [n] if *n == cols => bias.data.as_slice(),
            [1, n] if *n == cols => bias.data.as_slice(),
            _ => {
                return Err(InferError::Dimension(format!(
                    "bias expected [{cols}] or [1,{cols}], got {:?}",
                    bias.shape
                )))
            }
        };
        let mut out = self.data.clone();
        if out.len() >= PARALLEL_MAP_THRESHOLD {
            out.par_chunks_mut(cols).for_each(|row| {
                for (col, slot) in row.iter_mut().enumerate() {
                    *slot += bias_data[col];
                }
            });
        } else {
            for row in 0..rows {
                let start = row * cols;
                for col in 0..cols {
                    out[start + col] += bias_data[col];
                }
            }
        }
        Ok(Self {
            shape: self.shape.clone(),
            data: out,
        })
    }

    /// Multiplies by the logical transpose of the right-hand tensor.
    ///
    /// # Errors
    ///
    /// Returns an error if the matrix dimensions are incompatible.
    pub fn matmul_rhs_t(&self, rhs_out_in: &Self) -> Result<Self> {
        let (out_dim, rhs_in_dim) = rhs_out_in.as_matrix()?;
        self.matmul_rhs_t_data(rhs_out_in.data(), out_dim, rhs_in_dim)
    }

    pub(crate) fn matmul_rhs_t_data(
        &self,
        rhs: &[f32],
        out_dim: usize,
        rhs_in_dim: usize,
    ) -> Result<Self> {
        let (batch, in_dim) = self.as_matrix()?;
        if in_dim != rhs_in_dim {
            return Err(InferError::Dimension(format!(
                "matmul x=[{batch},{in_dim}] rhs_t_source=[{out_dim},{rhs_in_dim}]"
            )));
        }

        let mut out = vec![0.0_f32; batch * out_dim];
        if should_parallelize_matmul(out.len(), in_dim) {
            out.par_iter_mut().enumerate().for_each(|(idx, value)| {
                let b = idx / out_dim;
                let o = idx % out_dim;
                let lhs = &self.data[b * in_dim..(b + 1) * in_dim];
                let rhs = &rhs[o * in_dim..(o + 1) * in_dim];
                *value = dot(lhs, rhs);
            });
        } else {
            for b in 0..batch {
                for o in 0..out_dim {
                    let lhs = &self.data[b * in_dim..(b + 1) * in_dim];
                    let rhs = &rhs[o * in_dim..(o + 1) * in_dim];
                    out[b * out_dim + o] = dot(lhs, rhs);
                }
            }
        }
        Self::from_vec(vec![batch, out_dim], out)
    }

    /// Consumes the tensor and returns its data.
    pub fn into_data(self) -> Vec<f32> {
        self.data
    }
}

fn should_parallelize_matmul(outputs: usize, inner: usize) -> bool {
    outputs >= PARALLEL_MATMUL_OUTPUT_THRESHOLD && inner >= PARALLEL_MATMUL_INNER_THRESHOLD
}

pub(crate) fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right.iter())
        .map(|(left, right)| left * right)
        .sum()
}

fn element_count(shape: &[usize]) -> Result<usize> {
    if shape.is_empty() {
        return Err(InferError::Shape("empty shape".to_string()));
    }
    shape.iter().try_fold(1_usize, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or_else(|| InferError::Shape(format!("shape too large: {shape:?}")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_shape() {
        let err = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0])
            .expect_err("invariant: inconsistent shape rejected");
        assert!(matches!(err, InferError::Shape(_)));
    }

    #[test]
    fn computes_matmul_rhs_t() {
        let x = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("invariant: valid shape");
        let w = Tensor::from_vec(vec![2, 3], vec![1.0, 0.0, 1.0, 0.0, 1.0, 1.0])
            .expect("invariant: valid shape");
        let y = x
            .matmul_rhs_t(&w)
            .expect("invariant: compatible dimensions");
        assert_eq!(y.shape(), &[2, 2]);
        assert_eq!(y.data(), &[4.0, 5.0, 10.0, 11.0]);
    }

    #[test]
    fn multiplies_elementwise() {
        let a = Tensor::from_vec(vec![1, 3], vec![1.0, 2.0, 3.0]).expect("invariant: valid shape");
        let b = Tensor::from_vec(vec![1, 3], vec![4.0, 5.0, 6.0]).expect("invariant: valid shape");
        let out = a
            .mul_elementwise(&b)
            .expect("invariant: shapes compatibles");
        assert_eq!(out.data(), &[4.0, 10.0, 18.0]);
    }
}
