//! Dense or quantized linear layers and runtime execution.

#[cfg(gpu_metal)]
mod shared;
#[cfg(gpu_metal)]
pub use shared::DenseSharedTensor;

use crate::{AffineQuantizedTensor, ForwardRuntime, InferError, Result, Tensor};

#[derive(Clone, Debug)]
/// A linear layer with an optional bias.
pub struct Linear {
    weight: LinearWeight,
    bias: Option<Tensor>,
}

#[derive(Clone, Debug, PartialEq)]
/// Describes the weight storage of a linear layer.
pub enum LinearWeight {
    /// Dense f32 weights.
    Dense(Tensor),
    /// MLX float codes and micro-scales.
    MicroScaled(crate::MicroQuantizedTensor),
    /// f32 weights in shared memory, with the historical dense dispatch.
    #[cfg(gpu_metal)]
    DenseShared(DenseSharedTensor),
    /// Native bf16 weights in unified memory.
    #[cfg(gpu_metal)]
    DenseBf16(crate::DenseBf16Tensor),
    /// Quantized affine weights.
    AffineQuantized(AffineQuantizedTensor),
}

impl LinearWeight {
    pub(crate) fn shape(&self) -> &[usize] {
        match self {
            Self::Dense(weight) => weight.shape(),
            Self::MicroScaled(weight) => weight.shape(),
            #[cfg(gpu_metal)]
            Self::DenseBf16(weight) => weight.shape(),
            #[cfg(gpu_metal)]
            Self::DenseShared(weight) => weight.shape(),
            Self::AffineQuantized(weight) => weight.shape(),
        }
    }

    fn as_matrix(&self) -> Result<(usize, usize)> {
        match self.shape() {
            [rows, cols] => Ok((*rows, *cols)),
            shape => Err(InferError::Dimension(format!(
                "Linear weight expected rank 2, got {shape:?}"
            ))),
        }
    }

    fn matmul_rhs_t_with_runtime(
        &self,
        input: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        #[cfg(gpu_metal)]
        if let Some(metal) = runtime.metal_executor() {
            return match self {
                Self::Dense(weight) => metal.matmul_rhs_t_dense(input, weight),
                Self::DenseShared(weight) => weight.forward_metal(input, metal, false),
                Self::DenseBf16(weight) => metal.matmul_rhs_t_dense_bf16(input, weight),
                Self::AffineQuantized(weight) => metal.matmul_rhs_t_affine(input, weight),
                Self::MicroScaled(weight) => metal.matmul_rhs_t_micro(input, weight),
            };
        }
        #[cfg(not(gpu_metal))]
        let _ = runtime;
        match self {
            Self::Dense(weight) => input.matmul_rhs_t(weight),
            #[cfg(gpu_metal)]
            Self::DenseBf16(weight) => weight.matmul_rhs_t(input),
            #[cfg(gpu_metal)]
            Self::DenseShared(weight) => {
                input.matmul_rhs_t_data(weight.data(), weight.shape()[0], weight.shape()[1])
            }
            Self::AffineQuantized(weight) => weight.matmul_rhs_t(input),
            Self::MicroScaled(weight) => weight.matmul_rhs_t(input),
        }
    }

    /// Like [`Self::matmul_rhs_t_with_runtime`], but routes **dense** weights
    /// with `batch > 1` (Whisper encoder prefill) to the tiled GEMM. `batch == 1`
    /// (token-by-token decode) stays on qmv → byte-identical to decode.
    fn matmul_rhs_t_batched_with_runtime(
        &self,
        input: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        #[cfg(gpu_metal)]
        if let Some(metal) = runtime.metal_executor() {
            return match self {
                Self::Dense(weight) => {
                    let (batch, _) = input.as_matrix()?;
                    if batch > 1 {
                        metal.matmul_rhs_t_dense_tiled(input, weight)
                    } else {
                        metal.matmul_rhs_t_dense(input, weight)
                    }
                }
                Self::DenseShared(weight) => weight.forward_metal(input, metal, true),
                Self::DenseBf16(weight) => metal.matmul_rhs_t_dense_bf16(input, weight),
                Self::AffineQuantized(weight) => metal.matmul_rhs_t_affine(input, weight),
                Self::MicroScaled(weight) => metal.matmul_rhs_t_micro(input, weight),
            };
        }
        #[cfg(not(gpu_metal))]
        let _ = runtime;
        match self {
            Self::Dense(weight) => input.matmul_rhs_t(weight),
            #[cfg(gpu_metal)]
            Self::DenseBf16(weight) => weight.matmul_rhs_t(input),
            #[cfg(gpu_metal)]
            Self::DenseShared(weight) => {
                input.matmul_rhs_t_data(weight.data(), weight.shape()[0], weight.shape()[1])
            }
            Self::AffineQuantized(weight) => weight.matmul_rhs_t(input),
            Self::MicroScaled(weight) => weight.matmul_rhs_t(input),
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

    #[cfg(gpu_metal)]
    pub(crate) fn affine_quantized(&self) -> Option<&AffineQuantizedTensor> {
        match self {
            Self::Dense(_) | Self::MicroScaled(_) => None,
            Self::DenseBf16(_) | Self::DenseShared(_) => None,
            Self::AffineQuantized(weight) => Some(weight),
        }
    }

    #[cfg(gpu_metal)]
    pub(crate) fn affine_quantized_mut(&mut self) -> Option<&mut AffineQuantizedTensor> {
        match self {
            Self::Dense(_) | Self::MicroScaled(_) => None,
            Self::DenseBf16(_) | Self::DenseShared(_) => None,
            Self::AffineQuantized(weight) => Some(weight),
        }
    }
}

impl Linear {
    /// Creates a dense linear layer.
    ///
    /// # Errors
    ///
    /// Returns an error if the weight or the bias is invalid.
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        Self::from_weight(LinearWeight::Dense(weight), bias)
    }

    /// Creates a quantized linear layer.
    ///
    /// # Errors
    ///
    /// Returns an error if the weight or the bias is invalid.
    pub fn new_quantized(weight: AffineQuantizedTensor, bias: Option<Tensor>) -> Result<Self> {
        Self::from_weight(LinearWeight::AffineQuantized(weight), bias)
    }

    /// Creates a layer from an explicit weight storage.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions are invalid.
    pub fn from_weight(weight: LinearWeight, bias: Option<Tensor>) -> Result<Self> {
        let (_, in_dim) = weight.as_matrix()?;
        if let Some(bias) = &bias {
            match bias.shape() {
                [out_dim] if *out_dim == weight.shape()[0] => {}
                [1, out_dim] if *out_dim == weight.shape()[0] => {}
                _ => {
                    return Err(InferError::Dimension(format!(
                        "bias Linear incompatible: weight={:?}, bias={:?}",
                        weight.shape(),
                        bias.shape()
                    )))
                }
            }
        }
        if in_dim == 0 {
            return Err(InferError::Dimension(
                "Linear with zero input dimension".to_string(),
            ));
        }
        Ok(Self { weight, bias })
    }

    #[cfg(gpu_metal)]
    pub(crate) fn move_packed_to_metal_shared(
        &mut self,
        metal: &crate::MetalExecutor,
    ) -> Result<()> {
        self.weight.move_packed_to_metal_shared(metal)
    }

    #[cfg(gpu_metal)]
    pub(crate) fn affine_quantized(&self) -> Option<&AffineQuantizedTensor> {
        self.weight.affine_quantized()
    }

    #[cfg(gpu_metal)]
    pub(crate) fn affine_quantized_mut(&mut self) -> Option<&mut AffineQuantizedTensor> {
        self.weight.affine_quantized_mut()
    }

    /// Runs the layer on the CPU runtime.
    ///
    /// # Errors
    ///
    /// Returns an error if the input dimensions are incompatible.
    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_with_runtime(input, ForwardRuntime::cpu())
    }

    /// Runs the layer on the requested runtime.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions or the runtime fail.
    pub fn forward_with_runtime(
        &self,
        input: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        let mut out = self.weight.matmul_rhs_t_with_runtime(input, runtime)?;
        if let Some(bias) = &self.bias {
            out = out.add_row_bias(bias)?;
        }
        Ok(out)
    }

    /// Runs the layer, routing dense weights with `batch > 1` to the tiled
    /// GEMM (Whisper encoder prefill). Identical to [`Self::forward_with_runtime`]
    /// for `batch == 1` and for quantized weights.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions or the runtime fail.
    pub fn forward_batched(&self, input: &Tensor, runtime: ForwardRuntime<'_>) -> Result<Tensor> {
        let mut out = self
            .weight
            .matmul_rhs_t_batched_with_runtime(input, runtime)?;
        if let Some(bias) = &self.bias {
            out = out.add_row_bias(bias)?;
        }
        Ok(out)
    }

    #[must_use]
    /// Returns the weight storage.
    pub fn weight(&self) -> &LinearWeight {
        &self.weight
    }

    #[cfg(gpu_metal)]
    pub(crate) fn release_affine_cpu_data(&mut self, released: &mut Vec<(u64, usize)>) {
        self.weight.release_affine_cpu_data(released);
    }

    #[must_use]
    #[cfg_attr(
        not(gpu_metal),
        expect(
            dead_code,
            reason = "used by the Metal paths, absent from the pure CPU build"
        )
    )]
    pub(crate) fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn applies_dense_layer_with_bias() {
        let weight = Tensor::from_vec(vec![2, 3], vec![1.0, 0.0, 1.0, -1.0, 2.0, 0.5])
            .expect("invariant: valid weight");
        let bias = Tensor::from_vec(vec![2], vec![0.5, -0.5]).expect("invariant: valid bias");
        let layer = Linear::new(weight, Some(bias)).expect("invariant: valid layer");
        let input =
            Tensor::from_vec(vec![1, 3], vec![2.0, 3.0, 4.0]).expect("invariant: valid input");
        let out = layer.forward(&input).expect("invariant: valid forward");
        assert_eq!(out.shape(), &[1, 2]);
        assert_eq!(out.data(), &[6.5, 5.5]);
    }

    #[test]
    fn applies_compact_affine_layer() {
        let packed = vec![0x0000_00ff, 0x0000_ff00];
        let scales =
            Tensor::from_vec(vec![2, 2], vec![1.0 / 255.0; 4]).expect("invariant: valid scales");
        let biases = Tensor::from_vec(vec![2, 2], vec![0.0; 4]).expect("invariant: valid biases");
        let weight = AffineQuantizedTensor::new(&[2, 1], packed, scales, biases, 2, 8)
            .expect("invariant: valid compact weight");
        let layer = Linear::new_quantized(weight, None).expect("invariant: valid layer");
        let input =
            Tensor::from_vec(vec![1, 4], vec![2.0, 3.0, 5.0, 7.0]).expect("invariant: input");

        let out = layer.forward(&input).expect("invariant: valid forward");

        assert_eq!(out.shape(), &[1, 2]);
        assert_eq!(out.data(), &[2.0, 3.0]);
    }
}
