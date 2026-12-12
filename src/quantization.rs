//! Representation and multiplication of affine quantized weights.

use crate::{InferError, Result, Tensor};
use rayon::prelude::*;
use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};

mod micro;
pub use micro::{decode_e2m1, decode_e4m3, decode_e8m0, MicroMode, MicroQuantizedTensor};

const PARALLEL_QUANT_MATMUL_OUTPUT_THRESHOLD: usize = 1024;
const PARALLEL_QUANT_MATMUL_INNER_THRESHOLD: usize = 128;
static NEXT_WEIGHT_ID: AtomicU64 = AtomicU64::new(1);

/// Storage of the quantized codes, owned or backed by unified memory.
#[derive(Clone, Debug)]
enum PackedStorage {
    Owned(Vec<u32>),
    #[cfg(gpu_metal)]
    MetalShared {
        buffer: metal::Buffer,
        offset_u32: usize,
        len_u32: usize,
    },
}

impl PackedStorage {
    fn len(&self) -> usize {
        match self {
            Self::Owned(data) => data.len(),
            #[cfg(gpu_metal)]
            Self::MetalShared { len_u32, .. } => *len_u32,
        }
    }

    fn data(&self) -> &[u32] {
        match self {
            Self::Owned(data) => data,
            #[cfg(gpu_metal)]
            Self::MetalShared {
                buffer,
                offset_u32,
                len_u32,
            } => metal_shared_u32_slice(buffer, *offset_u32, *len_u32),
        }
    }

    #[cfg(gpu_metal)]
    fn metal_view(&self) -> Option<(&metal::Buffer, usize)> {
        match self {
            Self::Owned(_) => None,
            Self::MetalShared {
                buffer, offset_u32, ..
            } => Some((
                buffer,
                offset_u32.saturating_mul(std::mem::size_of::<u32>()),
            )),
        }
    }

    #[cfg(gpu_metal)]
    fn from_metal_shared(buffer: metal::Buffer, offset_u32: usize, len_u32: usize) -> Result<Self> {
        let end_u32 = offset_u32
            .checked_add(len_u32)
            .ok_or_else(|| InferError::Shape("Metal packed view too large".to_string()))?;
        let available_u32 = usize::try_from(buffer.length())
            .map_err(|_| InferError::Shape("Metal packed buffer too large".to_string()))?
            / std::mem::size_of::<u32>();
        if len_u32 == 0 || end_u32 > available_u32 {
            return Err(InferError::Shape(format!(
                "Metal packed view [{offset_u32}..{end_u32}] outside buffer of {available_u32} u32"
            )));
        }
        if buffer.contents().is_null() {
            return Err(InferError::Metal(
                "StorageModeShared weight MTLBuffer without CPU pointer".to_string(),
            ));
        }
        Ok(Self::MetalShared {
            buffer,
            offset_u32,
            len_u32,
        })
    }
}

#[cfg(gpu_metal)]
#[expect(
    unsafe_code,
    reason = "read-only CPU view of a shared weight MTLBuffer"
)]
fn metal_shared_u32_slice(buffer: &metal::Buffer, offset_u32: usize, len_u32: usize) -> &[u32] {
    let base = buffer.contents().cast::<u32>();
    // SAFETY: the constructor checks `offset_u32 + len_u32 <= buffer.length() / 4`.
    // StorageModeShared makes `contents` visible and aligned on the host side; `buffer` is
    // retained by the storage for the whole lifetime of the view. Weight
    // MTLBuffers are immutable after loading and never written by the GPU.
    unsafe { std::slice::from_raw_parts(base.add(offset_u32), len_u32) }
}

/// Storage of the affine parameters, CPU f32 or bf16 in unified memory.
#[derive(Clone, Debug)]
enum AffineStorage {
    F32(Tensor),
    #[cfg(gpu_metal)]
    MetalSharedBf16 {
        buffer: metal::Buffer,
        offset_bf16: usize,
        len_bf16: usize,
        shape: Vec<usize>,
    },
}

impl AffineStorage {
    fn from_f32(tensor: Tensor) -> Self {
        Self::F32(tensor)
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::F32(tensor) => tensor.shape(),
            #[cfg(gpu_metal)]
            Self::MetalSharedBf16 { shape, .. } => shape,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::F32(tensor) => tensor.len(),
            #[cfg(gpu_metal)]
            Self::MetalSharedBf16 { len_bf16, .. } => *len_bf16,
        }
    }

    fn value(&self, index: usize) -> f32 {
        match self {
            Self::F32(tensor) => tensor.data()[index],
            #[cfg(gpu_metal)]
            Self::MetalSharedBf16 {
                buffer,
                offset_bf16,
                len_bf16,
                ..
            } => bf16_to_f32(metal_shared_u16_slice(buffer, *offset_bf16, *len_bf16)[index]),
        }
    }

    fn f32_data(&self) -> Cow<'_, [f32]> {
        match self {
            Self::F32(tensor) => Cow::Borrowed(tensor.data()),
            #[cfg(gpu_metal)]
            Self::MetalSharedBf16 {
                buffer,
                offset_bf16,
                len_bf16,
                ..
            } => Cow::Owned(
                metal_shared_u16_slice(buffer, *offset_bf16, *len_bf16)
                    .iter()
                    .copied()
                    .map(bf16_to_f32)
                    .collect(),
            ),
        }
    }

    #[cfg(gpu_metal)]
    fn metal_view(&self) -> Option<(&metal::Buffer, usize)> {
        match self {
            Self::F32(_) => None,
            Self::MetalSharedBf16 {
                buffer,
                offset_bf16,
                ..
            } => Some((
                buffer,
                offset_bf16.saturating_mul(std::mem::size_of::<u16>()),
            )),
        }
    }

    #[cfg(gpu_metal)]
    fn from_metal_shared_bf16(
        shape: &[usize],
        buffer: metal::Buffer,
        offset_bf16: usize,
        len_bf16: usize,
    ) -> Result<Self> {
        let expected = checked_element_count(shape, "bf16 affine parameters")?;
        if len_bf16 != expected {
            return Err(InferError::Shape(format!(
                "bf16 affine parameters shape={shape:?}, elements={len_bf16}"
            )));
        }
        let end_bf16 = offset_bf16
            .checked_add(len_bf16)
            .ok_or_else(|| InferError::Shape("Metal affine view too large".to_string()))?;
        let available_bf16 = usize::try_from(buffer.length())
            .map_err(|_| InferError::Shape("Metal affine buffer too large".to_string()))?
            / std::mem::size_of::<u16>();
        if len_bf16 == 0 || end_bf16 > available_bf16 {
            return Err(InferError::Shape(format!(
                "Metal affine view [{offset_bf16}..{end_bf16}] outside buffer of {available_bf16} bf16"
            )));
        }
        if buffer.contents().is_null() {
            return Err(InferError::Metal(
                "StorageModeShared affine MTLBuffer without CPU pointer".to_string(),
            ));
        }
        Ok(Self::MetalSharedBf16 {
            buffer,
            offset_bf16,
            len_bf16,
            shape: shape.to_vec(),
        })
    }

    #[cfg(gpu_metal)]
    fn move_to_metal_shared(&mut self, metal: &crate::MetalExecutor) -> Result<()> {
        let Self::F32(tensor) = self else {
            return Ok(());
        };
        let shape = tensor.shape().to_vec();
        let len = tensor.len();
        let buffer = metal.weight_buffer_from_f32_as_bf16(tensor.data())?;
        *self = Self::from_metal_shared_bf16(&shape, buffer, 0, len)?;
        Ok(())
    }

    #[cfg(gpu_metal)]
    fn set_metal_view(&mut self, buffer: metal::Buffer, offset_bf16: usize) -> Result<()> {
        let shape = self.shape().to_vec();
        let len = checked_element_count(&shape, "vue affine Metal")?;
        *self = Self::from_metal_shared_bf16(&shape, buffer, offset_bf16, len)?;
        Ok(())
    }

    #[cfg(gpu_metal)]
    fn release_cpu_data(&mut self) -> usize {
        match self {
            Self::F32(tensor) => tensor
                .release_data()
                .saturating_mul(std::mem::size_of::<f32>()),
            Self::MetalSharedBf16 { .. } => 0,
        }
    }

    #[cfg(gpu_metal)]
    fn cpu_data_available(&self) -> bool {
        matches!(
            checked_element_count(self.shape(), "affine parameters"),
            Ok(expected) if self.len() == expected
        )
    }

    #[cfg(gpu_metal)]
    fn values_are_bf16_exact(&self) -> bool {
        match self {
            Self::F32(tensor) => tensor
                .data()
                .iter()
                .all(|value| bf16_round(*value) == *value),
            Self::MetalSharedBf16 { .. } => true,
        }
    }
}

impl PartialEq for AffineStorage {
    fn eq(&self, other: &Self) -> bool {
        self.shape() == other.shape() && self.f32_data() == other.f32_data()
    }
}

#[cfg(gpu_metal)]
#[expect(unsafe_code, reason = "read-only CPU view of a shared bf16 MTLBuffer")]
fn metal_shared_u16_slice(buffer: &metal::Buffer, offset_u16: usize, len_u16: usize) -> &[u16] {
    let base = buffer.contents().cast::<u16>();
    // SAFETY: the constructor checks `offset_u16 + len_u16 <= buffer.length() / 2`.
    // StorageModeShared makes `contents` visible and aligned on the host side; `buffer` is
    // retained by the storage for the whole lifetime of the view. Weight
    // parameters are immutable after loading and never written by the GPU.
    unsafe { std::slice::from_raw_parts(base.add(offset_u16), len_u16) }
}

#[cfg(gpu_metal)]
fn bf16_to_f32(value: u16) -> f32 {
    f32::from_bits(u32::from(value) << 16)
}

/// Immutable dense bf16 matrix, without f32 mirror, in shared Metal memory.
#[cfg(gpu_metal)]
#[derive(Clone, Debug, PartialEq)]
pub struct DenseBf16Tensor(AffineStorage);

#[cfg(gpu_metal)]
impl DenseBf16Tensor {
    pub(crate) fn new(shape: &[usize], buffer: metal::Buffer) -> Result<Self> {
        if !matches!(shape, [rows, cols] if *rows > 0 && *cols > 0) {
            return Err(InferError::Shape(format!("invalid bf16 matrix: {shape:?}")));
        }
        if buffer.storage_mode() != metal::MTLStorageMode::Shared {
            return Err(InferError::Metal("bf16 weight not shared".to_string()));
        }
        let len = checked_element_count(shape, "dense bf16 weight")?;
        Ok(Self(AffineStorage::from_metal_shared_bf16(
            shape, buffer, 0, len,
        )?))
    }

    pub(crate) fn shape(&self) -> &[usize] {
        self.0.shape()
    }

    pub(crate) fn buffer(&self) -> &metal::Buffer {
        self.0
            .metal_view()
            .expect("invariant: dense bf16 weight always shared")
            .0
    }

    pub(crate) fn data(&self) -> &[u16] {
        metal_shared_u16_slice(self.buffer(), 0, self.0.len())
    }

    #[cfg(test)]
    pub(crate) fn to_tensor(&self) -> Result<Tensor> {
        Tensor::from_vec(self.shape().to_vec(), self.0.f32_data().into_owned())
    }

    pub(crate) fn row(&self, row: usize) -> Result<Vec<f32>> {
        let cols = self.shape()[1];
        if row >= self.shape()[0] {
            return Err(InferError::Dimension(format!(
                "bf16 row outside matrix: {row}"
            )));
        }
        Ok(self.data()[row * cols..(row + 1) * cols]
            .iter()
            .copied()
            .map(bf16_to_f32)
            .collect())
    }

    pub(crate) fn matmul_rhs_t(&self, input: &Tensor) -> Result<Tensor> {
        let (batch, in_dim) = input.as_matrix()?;
        let out_dim = self.shape()[0];
        if in_dim != self.shape()[1] {
            return Err(InferError::Dimension(format!(
                "bf16 matmul input {in_dim}, weight {:?}",
                self.shape()
            )));
        }
        let len = batch
            .checked_mul(out_dim)
            .ok_or_else(|| InferError::Shape("bf16 output too large".to_string()))?;
        let mut out = vec![0.0; len];
        // The fallback reads unified memory and converts each scalar on the fly,
        // to avoid materializing a second f32 weight matrix.
        out.par_chunks_mut(out_dim)
            .enumerate()
            .for_each(|(b, row)| {
                let lhs = &input.data()[b * in_dim..(b + 1) * in_dim];
                for (value, rhs) in row.iter_mut().zip(self.data().chunks_exact(in_dim)) {
                    *value = lhs.iter().zip(rhs).map(|(x, w)| x * bf16_to_f32(*w)).sum();
                }
            });
        Tensor::from_vec(vec![batch, out_dim], out)
    }
}

/// Affine weight packed in `u32`, kept compact in memory.
#[derive(Clone, Debug)]
pub struct AffineQuantizedTensor {
    weight_id: u64,
    shape: Vec<usize>,
    packed_shape: Vec<usize>,
    packed: PackedStorage,
    scales: AffineStorage,
    biases: AffineStorage,
    group_size: usize,
    bits: usize,
}

impl AffineQuantizedTensor {
    /// Builds a compact affine weight.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes do not match the affine packing.
    pub fn new(
        packed_shape: &[usize],
        packed: Vec<u32>,
        scales: Tensor,
        biases: Tensor,
        group_size: usize,
        bits: usize,
    ) -> Result<Self> {
        let params = affine_params(
            packed_shape,
            packed.len(),
            scales.shape(),
            biases.shape(),
            group_size,
            bits,
        )?;
        Ok(Self {
            weight_id: next_weight_id()?,
            shape: vec![params.rows, params.cols],
            packed_shape: packed_shape.to_vec(),
            packed: PackedStorage::Owned(packed),
            scales: AffineStorage::from_f32(scales),
            biases: AffineStorage::from_f32(biases),
            group_size,
            bits,
        })
    }

    /// Quantizes a dense `[rows, cols]` weight to affine `bits` in groups of
    /// `group_size` columns, in the MLX layout consumed by the kernels: `q =
    /// round((w − min) / scale)`, `w ≈ q·scale + min`, codes packed low bits
    /// first in each `u32`.
    ///
    /// # Errors
    ///
    /// Returns an error if the weight is not a matrix, if `cols` is not a
    /// multiple of `group_size`, if `bits` does not divide 32 or if a value is
    /// not finite.
    pub fn quantize(weight: &Tensor, group_size: usize, bits: usize) -> Result<Self> {
        let (rows, cols) = weight.as_matrix()?;
        let (packed_cols, groups) = affine_layout(rows, cols, group_size, bits)?;
        let mut packed = vec![0_u32; rows * packed_cols];
        let mut scales = vec![0.0_f32; rows * groups];
        let mut biases = vec![0.0_f32; rows * groups];
        quantize_affine_into(
            weight.data(),
            cols,
            group_size,
            bits,
            &mut packed,
            &mut scales,
            &mut biases,
        )?;
        Self::new(
            &[rows, packed_cols],
            packed,
            Tensor::from_vec(vec![rows, groups], scales)?,
            Tensor::from_vec(vec![rows, groups], biases)?,
            group_size,
            bits,
        )
    }

    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor: Metal view and affine parameters stay explicit"
    )]
    pub(crate) fn new_metal_shared(
        packed_shape: &[usize],
        buffer: metal::Buffer,
        offset_u32: usize,
        len_u32: usize,
        scales: Tensor,
        biases: Tensor,
        group_size: usize,
        bits: usize,
    ) -> Result<Self> {
        let params = affine_params(
            packed_shape,
            len_u32,
            scales.shape(),
            biases.shape(),
            group_size,
            bits,
        )?;
        Ok(Self {
            weight_id: next_weight_id()?,
            shape: vec![params.rows, params.cols],
            packed_shape: packed_shape.to_vec(),
            packed: PackedStorage::from_metal_shared(buffer, offset_u32, len_u32)?,
            scales: AffineStorage::from_f32(scales),
            biases: AffineStorage::from_f32(biases),
            group_size,
            bits,
        })
    }

    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor: three Metal views and affine parameters stay explicit"
    )]
    pub(crate) fn new_metal_shared_bf16(
        packed_shape: &[usize],
        packed_buffer: metal::Buffer,
        packed_offset_u32: usize,
        packed_len_u32: usize,
        scales_shape: &[usize],
        scales_buffer: metal::Buffer,
        scales_offset_bf16: usize,
        scales_len_bf16: usize,
        biases_shape: &[usize],
        biases_buffer: metal::Buffer,
        biases_offset_bf16: usize,
        biases_len_bf16: usize,
        group_size: usize,
        bits: usize,
    ) -> Result<Self> {
        let params = affine_params(
            packed_shape,
            packed_len_u32,
            scales_shape,
            biases_shape,
            group_size,
            bits,
        )?;
        Ok(Self {
            weight_id: next_weight_id()?,
            shape: vec![params.rows, params.cols],
            packed_shape: packed_shape.to_vec(),
            packed: PackedStorage::from_metal_shared(
                packed_buffer,
                packed_offset_u32,
                packed_len_u32,
            )?,
            scales: AffineStorage::from_metal_shared_bf16(
                scales_shape,
                scales_buffer,
                scales_offset_bf16,
                scales_len_bf16,
            )?,
            biases: AffineStorage::from_metal_shared_bf16(
                biases_shape,
                biases_buffer,
                biases_offset_bf16,
                biases_len_bf16,
            )?,
            group_size,
            bits,
        })
    }

    /// Returns the stable weight identity for the Metal caches.
    #[cfg(gpu_metal)]
    pub(crate) fn weight_id(&self) -> u64 {
        self.weight_id
    }

    /// Returns the logical dense shape `[rows, cols]`.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[cfg(any(test, gpu_metal))]
    pub(crate) fn packed_shape(&self) -> &[usize] {
        &self.packed_shape
    }

    #[cfg(any(test, gpu_metal))]
    pub(crate) fn packed_data(&self) -> &[u32] {
        self.packed.data()
    }

    #[cfg(gpu_metal)]
    pub(crate) fn packed_metal_view(&self) -> Option<(&metal::Buffer, usize)> {
        self.packed.metal_view()
    }

    #[cfg(gpu_metal)]
    pub(crate) fn move_packed_to_metal_shared(
        &mut self,
        metal: &crate::MetalExecutor,
    ) -> Result<()> {
        if self.packed.metal_view().is_none() {
            let buffer = metal.weight_buffer_from_u32(self.packed.data())?;
            self.packed = PackedStorage::from_metal_shared(buffer, 0, self.packed.len())?;
        }
        self.scales.move_to_metal_shared(metal)?;
        self.biases.move_to_metal_shared(metal)?;
        Ok(())
    }

    #[cfg(gpu_metal)]
    pub(crate) fn set_packed_metal_view(
        &mut self,
        buffer: metal::Buffer,
        offset_u32: usize,
    ) -> Result<()> {
        self.packed = PackedStorage::from_metal_shared(
            buffer,
            offset_u32,
            self.packed_shape.iter().product(),
        )?;
        Ok(())
    }

    #[cfg(gpu_metal)]
    pub(crate) fn scales_metal_view(&self) -> Option<(&metal::Buffer, usize)> {
        self.scales.metal_view()
    }

    #[cfg(gpu_metal)]
    pub(crate) fn biases_metal_view(&self) -> Option<(&metal::Buffer, usize)> {
        self.biases.metal_view()
    }

    #[cfg(gpu_metal)]
    pub(crate) fn set_affine_metal_views(
        &mut self,
        scales_buffer: metal::Buffer,
        scales_offset_bf16: usize,
        biases_buffer: metal::Buffer,
        biases_offset_bf16: usize,
    ) -> Result<()> {
        self.scales
            .set_metal_view(scales_buffer, scales_offset_bf16)?;
        self.biases
            .set_metal_view(biases_buffer, biases_offset_bf16)?;
        Ok(())
    }

    #[cfg(gpu_metal)]
    pub(crate) fn scales_shape(&self) -> &[usize] {
        self.scales.shape()
    }

    #[cfg(gpu_metal)]
    pub(crate) fn biases_shape(&self) -> &[usize] {
        self.biases.shape()
    }

    #[cfg(any(test, gpu_metal))]
    pub(crate) fn scales_f32(&self) -> Cow<'_, [f32]> {
        self.scales.f32_data()
    }

    #[cfg(any(test, gpu_metal))]
    pub(crate) fn biases_f32(&self) -> Cow<'_, [f32]> {
        self.biases.f32_data()
    }

    #[cfg(any(test, gpu_metal))]
    pub(crate) fn group_size(&self) -> usize {
        self.group_size
    }

    #[cfg(any(test, gpu_metal))]
    pub(crate) fn bits(&self) -> usize {
        self.bits
    }

    /// Frees the CPU payloads after their copy into the resident Metal buffers.
    #[cfg(gpu_metal)]
    pub(crate) fn release_cpu_data(&mut self) -> usize {
        // MetalShared lives in the unified buffer: nothing to free on the CPU side.
        // The historical Owned path keeps the previous drop semantics.
        let packed = if matches!(self.packed, PackedStorage::MetalShared { .. }) {
            0
        } else {
            match std::mem::replace(&mut self.packed, PackedStorage::Owned(Vec::new())) {
                PackedStorage::Owned(data) => data.len().saturating_mul(std::mem::size_of::<u32>()),
                PackedStorage::MetalShared { .. } => 0,
            }
        };
        let scales = self.scales.release_cpu_data();
        let biases = self.biases.release_cpu_data();
        packed.saturating_add(scales).saturating_add(biases)
    }

    #[cfg(gpu_metal)]
    pub(crate) fn cpu_data_available(&self) -> bool {
        self.packed.len() == self.packed_len()
            && self.scales.cpu_data_available()
            && self.biases.cpu_data_available()
    }

    #[cfg(gpu_metal)]
    pub(crate) fn metal_embedding_byte_exact(&self) -> bool {
        self.bits > 0
            && 32 % self.bits == 0
            && self.scales.values_are_bf16_exact()
            && self.biases.values_are_bf16_exact()
    }

    #[cfg(any(test, gpu_metal))]
    pub(crate) fn packed_len(&self) -> usize {
        self.packed_shape.iter().product()
    }

    #[cfg(any(test, gpu_metal))]
    pub(crate) fn scales_len(&self) -> usize {
        self.scales.shape().iter().product()
    }

    #[cfg(any(test, gpu_metal))]
    pub(crate) fn biases_len(&self) -> usize {
        self.biases.shape().iter().product()
    }

    /// Multiplies `input` by the transpose of the dense logical weight.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions of `input` are incompatible.
    pub fn matmul_rhs_t(&self, input: &Tensor) -> Result<Tensor> {
        self.ensure_cpu_data()?;
        let (batch, in_dim) = input.as_matrix()?;
        let [out_dim, weight_in_dim] = self.shape.as_slice() else {
            return Err(InferError::Dimension(format!(
                "quantized weight expected rank 2, got {:?}",
                self.shape
            )));
        };
        if in_dim != *weight_in_dim {
            return Err(InferError::Dimension(format!(
                "quantized matmul x=[{batch},{in_dim}] rhs_t_source=[{out_dim},{weight_in_dim}]"
            )));
        }

        let mut out = vec![0.0_f32; batch * out_dim];
        if should_parallelize_quant_matmul(out.len(), in_dim) {
            out.par_iter_mut().enumerate().for_each(|(idx, value)| {
                let b = idx / out_dim;
                let row = idx % out_dim;
                let input_row = &input.data()[b * in_dim..(b + 1) * in_dim];
                *value = self.dot_row(input_row, row);
            });
        } else {
            for b in 0..batch {
                for row in 0..*out_dim {
                    let input_row = &input.data()[b * in_dim..(b + 1) * in_dim];
                    out[b * out_dim + row] = self.dot_row(input_row, row);
                }
            }
        }
        Tensor::from_vec(vec![batch, *out_dim], out)
    }

    /// Dequantizes the compact weight into a dense tensor.
    ///
    /// # Errors
    ///
    /// Returns an error if the compact representation is inconsistent.
    pub fn dequantize(&self) -> Result<Tensor> {
        self.ensure_cpu_data()?;
        let [rows, cols] = self.shape.as_slice() else {
            return Err(InferError::Dimension(format!(
                "quantized weight expected rank 2, got {:?}",
                self.shape
            )));
        };
        let mut out = vec![0.0_f32; rows * cols];
        for row in 0..*rows {
            for col in 0..*cols {
                out[row * cols + col] = self.value(row, col);
            }
        }
        Tensor::from_vec(self.shape.clone(), out)
    }

    /// Dequantizes a single logical row.
    ///
    /// # Errors
    ///
    /// Returns an error if `row` is out of bounds.
    pub fn row(&self, row: usize) -> Result<Vec<f32>> {
        self.ensure_cpu_data()?;
        let [rows, cols] = self.shape.as_slice() else {
            return Err(InferError::Dimension(format!(
                "quantized weight expected rank 2, got {:?}",
                self.shape
            )));
        };
        if row >= *rows {
            return Err(InferError::Dimension(format!(
                "quantized row {row} out of bounds for {rows} rows"
            )));
        }
        let mut out = Vec::with_capacity(*cols);
        for col in 0..*cols {
            out.push(self.value(row, col));
        }
        Ok(out)
    }

    fn ensure_cpu_data(&self) -> Result<()> {
        #[cfg(gpu_metal)]
        if !self.cpu_data_available() {
            return Err(InferError::Config(format!(
                "CPU payload of quantized weight {} already freed",
                self.weight_id
            )));
        }
        #[cfg(not(gpu_metal))]
        if self.packed.len() != self.packed_shape.iter().product::<usize>()
            || self.scales.len() != self.scales.shape().iter().product::<usize>()
            || self.biases.len() != self.biases.shape().iter().product::<usize>()
        {
            return Err(InferError::Config(
                "incomplete CPU payload of quantized weight".to_string(),
            ));
        }
        Ok(())
    }

    fn value(&self, row: usize, col: usize) -> f32 {
        let quantized = self.bitpacked_value(row, col) as f32;
        let groups = self.shape[1] / self.group_size;
        let group = col / self.group_size;
        let affine_index = row * groups + group;
        quantized * self.scales.value(affine_index) + self.biases.value(affine_index)
    }

    fn dot_row(&self, input_row: &[f32], row: usize) -> f32 {
        match self.bits {
            4 if self.group_size.is_multiple_of(8) => return self.dot_row_u4(input_row, row),
            8 if self.group_size.is_multiple_of(4) => return self.dot_row_u8(input_row, row),
            _ => {}
        }
        let groups = self.shape[1] / self.group_size;
        let mut acc = 0.0_f32;

        for group in 0..groups {
            let affine_index = row * groups + group;
            let scale = self.scales.value(affine_index);
            let bias = self.biases.value(affine_index);
            for (col, &input) in input_row
                .iter()
                .enumerate()
                .take((group + 1) * self.group_size)
                .skip(group * self.group_size)
            {
                let quantized = self.bitpacked_value(row, col) as f32;
                acc += input * (quantized * scale + bias);
            }
        }
        acc
    }

    fn bitpacked_value(&self, row: usize, col: usize) -> u32 {
        let packed = self.packed.data();
        let packed_cols = self.packed_shape[1];
        let bit_offset = col * self.bits;
        let word_col = bit_offset / 32;
        let shift = bit_offset % 32;
        let row_start = row * packed_cols;
        let mask = (1_u32 << self.bits) - 1;
        let low = packed[row_start + word_col] >> shift;
        if shift + self.bits <= 32 {
            return low & mask;
        }
        let high_bits = shift + self.bits - 32;
        let high_mask = (1_u32 << high_bits) - 1;
        let high = packed.get(row_start + word_col + 1).copied().unwrap_or(0) & high_mask;
        (low | (high << (32 - shift))) & mask
    }

    fn dot_row_u4(&self, input_row: &[f32], row: usize) -> f32 {
        let packed_data = self.packed.data();
        let packed_cols = self.packed_shape[1];
        let groups = self.shape[1] / self.group_size;
        let words_per_group = self.group_size / 8;
        let mut acc = 0.0_f32;
        for group in 0..groups {
            let affine_index = row * groups + group;
            let scale = self.scales.value(affine_index);
            let bias = self.biases.value(affine_index);
            let first_word = group * words_per_group;
            for word_offset in 0..words_per_group {
                let word_col = first_word + word_offset;
                let packed = packed_data[row * packed_cols + word_col];
                let base = word_col * 8;
                acc += input_row[base] * (((packed & 0x0f) as f32) * scale + bias);
                acc += input_row[base + 1] * ((((packed >> 4) & 0x0f) as f32) * scale + bias);
                acc += input_row[base + 2] * ((((packed >> 8) & 0x0f) as f32) * scale + bias);
                acc += input_row[base + 3] * ((((packed >> 12) & 0x0f) as f32) * scale + bias);
                acc += input_row[base + 4] * ((((packed >> 16) & 0x0f) as f32) * scale + bias);
                acc += input_row[base + 5] * ((((packed >> 20) & 0x0f) as f32) * scale + bias);
                acc += input_row[base + 6] * ((((packed >> 24) & 0x0f) as f32) * scale + bias);
                acc += input_row[base + 7] * ((((packed >> 28) & 0x0f) as f32) * scale + bias);
            }
        }
        acc
    }

    fn dot_row_u8(&self, input_row: &[f32], row: usize) -> f32 {
        let packed_data = self.packed.data();
        let packed_cols = self.packed_shape[1];
        let groups = self.shape[1] / self.group_size;
        let words_per_group = self.group_size / 4;
        let mut acc = 0.0_f32;
        for group in 0..groups {
            let affine_index = row * groups + group;
            let scale = self.scales.value(affine_index);
            let bias = self.biases.value(affine_index);
            let first_word = group * words_per_group;
            for word_offset in 0..words_per_group {
                let word_col = first_word + word_offset;
                let packed = packed_data[row * packed_cols + word_col];
                let base = word_col * 4;
                acc += input_row[base] * (((packed & 0xff) as f32) * scale + bias);
                acc += input_row[base + 1] * ((((packed >> 8) & 0xff) as f32) * scale + bias);
                acc += input_row[base + 2] * ((((packed >> 16) & 0xff) as f32) * scale + bias);
                acc += input_row[base + 3] * ((((packed >> 24) & 0xff) as f32) * scale + bias);
            }
        }
        acc
    }
}

impl PartialEq for AffineQuantizedTensor {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape
            && self.packed_shape == other.packed_shape
            && self.packed.data() == other.packed.data()
            && self.scales == other.scales
            && self.biases == other.biases
            && self.group_size == other.group_size
            && self.bits == other.bits
    }
}

fn next_weight_id() -> Result<u64> {
    // NOTE: compare-exchange loop rather than `fetch_update`, deprecated in
    // favor of `try_update` absent from MSRV 1.85.
    let mut id = NEXT_WEIGHT_ID.load(Ordering::Relaxed);
    loop {
        let next = id
            .checked_add(1)
            .ok_or_else(|| InferError::Config("weight identity space exhausted".to_string()))?;
        match NEXT_WEIGHT_ID.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(previous) => return Ok(previous),
            Err(current) => id = current,
        }
    }
}

/// Validates an affine `[rows, cols]` layout and returns `(packed_cols, groups)`.
pub(crate) fn affine_layout(
    rows: usize,
    cols: usize,
    group_size: usize,
    bits: usize,
) -> Result<(usize, usize)> {
    if group_size == 0
        || !cols.is_multiple_of(group_size)
        || bits == 0
        || bits > 16
        || 32 % bits != 0
    {
        return Err(InferError::Config(format!(
            "quantification affine impossible: shape=[{rows}, {cols}], group_size={group_size}, bits={bits}"
        )));
    }
    let lanes = 32 / bits;
    if !group_size.is_multiple_of(lanes) {
        return Err(InferError::Config(format!(
            "affine quantization: group_size={group_size} not a multiple of {lanes} codes per u32"
        )));
    }
    Ok((cols / lanes, cols / group_size))
}

/// Core of [`AffineQuantizedTensor::quantize`]: writes the codes, scales and
/// minimums of `data` (`[rows, cols]` row by row) into provided slices,
/// to quantize without an intermediate buffer.
pub(crate) fn quantize_affine_into(
    data: &[f32],
    cols: usize,
    group_size: usize,
    bits: usize,
    packed: &mut [u32],
    scales: &mut [f32],
    biases: &mut [f32],
) -> Result<()> {
    let rows = data.len().checked_div(cols).unwrap_or(0);
    let (packed_cols, groups) = affine_layout(rows, cols, group_size, bits)?;
    if rows * cols != data.len()
        || packed.len() != rows * packed_cols
        || scales.len() != rows * groups
        || biases.len() != rows * groups
    {
        return Err(InferError::Dimension(format!(
            "affine quantization: {} values, {cols} columns, outputs {}/{}/{}",
            data.len(),
            packed.len(),
            scales.len(),
            biases.len()
        )));
    }
    // Codes are combined with `|=`: a nonzero `packed` would corrupt them.
    packed.fill(0);
    let lanes = 32 / bits;
    let levels = ((1_u32 << bits) - 1) as f32;
    for row in 0..rows {
        for group in 0..groups {
            let start = row * cols + group * group_size;
            let slice = &data[start..start + group_size];
            // `min`/`max` ignore NaN: each value is checked.
            if slice.iter().any(|value| !value.is_finite()) {
                return Err(InferError::Config(format!(
                    "affine quantization: non-finite value (row {row}, group {group})"
                )));
            }
            let (min, max) = slice
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &value| {
                    (lo.min(value), hi.max(value))
                });
            let scale = ((max - min) / levels).max(1.0e-7);
            let inv = scale.recip();
            scales[row * groups + group] = scale;
            biases[row * groups + group] = min;
            for (lane, &value) in slice.iter().enumerate() {
                // Code bounded in [0, levels]: the conversion truncates nothing.
                let code = ((value - min) * inv).round().clamp(0.0, levels) as u32;
                let col = group * group_size + lane;
                packed[row * packed_cols + col / lanes] |= code << ((col % lanes) * bits);
            }
        }
    }
    Ok(())
}

/// bf16 bits of `value`, rounded to nearest even like the Metal uploads
/// (`f32_slice_to_bf16`).
#[cfg(any(gpu_metal, feature = "devtools"))]
pub(crate) fn bf16_bits(value: f32) -> u16 {
    (bf16_round(value).to_bits() >> 16) as u16
}

/// Accumulated error of a quantization: `Σ(w − dq)²` and `Σw²`, in f64.
#[cfg(any(gpu_metal, feature = "devtools"))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct QuantError {
    pub(crate) sum_sq_err: f64,
    pub(crate) sum_sq: f64,
}

#[cfg(feature = "devtools")]
impl QuantError {
    pub(crate) fn add(&mut self, other: Self) {
        self.sum_sq_err += other.sum_sq_err;
        self.sum_sq += other.sum_sq;
    }

    /// `‖W − dq(q(W))‖ / ‖W‖`, and 0 for an identically zero weight (restored
    /// exactly: minimal scale, zero bias).
    pub(crate) fn relative(&self) -> f64 {
        if self.sum_sq == 0.0 {
            return self.sum_sq_err.sqrt();
        }
        (self.sum_sq_err / self.sum_sq).sqrt()
    }
}

/// Quantizes `data` (`[rows, cols]`) to MLX affine with scales and biases
/// **rounded to bf16 before the codes are computed**, codes packed in a bit stream
/// LSB-first per row.
///
/// The bit stream is the MLX format: a code can straddle two `u32`
/// (6 bits) and, when `bits` divides 32, it matches the per-lane packing of
/// [`quantize_affine_into`]. Codes are computed against the bf16 parameters
/// actually serialized, and the returned error is that of the restoration
/// `q·scale + bias` read by the loader.
///
/// # Errors
///
/// Returns an error if `bits ∉ {2,3,4,5,6,8}`, if `cols` is not a
/// multiple of `group_size`, if a row does not land on a
/// `u32` boundary, if the slices have the wrong size or if a value is not
/// finite.
// NOTE: also outside `devtools`: the u4 MTP draft head quantizes with it at load time.
#[cfg(any(gpu_metal, feature = "devtools"))]
pub(crate) fn quantize_affine_bitstream_bf16(
    data: &[f32],
    cols: usize,
    group_size: usize,
    bits: usize,
    packed: &mut [u32],
    scales: &mut [u16],
    biases: &mut [u16],
) -> Result<QuantError> {
    if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8)
        || group_size == 0
        || cols == 0
        || !cols.is_multiple_of(group_size)
        || !(cols * bits).is_multiple_of(32)
    {
        return Err(InferError::Config(format!(
            "quantification affine bitstream impossible: cols={cols}, group_size={group_size}, bits={bits}"
        )));
    }
    let rows = data.len() / cols;
    let packed_cols = cols * bits / 32;
    let groups = cols / group_size;
    if rows * cols != data.len()
        || packed.len() != rows * packed_cols
        || scales.len() != rows * groups
        || biases.len() != rows * groups
    {
        return Err(InferError::Dimension(format!(
            "bitstream quantization: {} values, {cols} columns, outputs {}/{}/{}",
            data.len(),
            packed.len(),
            scales.len(),
            biases.len()
        )));
    }
    // Codes are combined with `|=`: a nonzero `packed` would corrupt them.
    packed.fill(0);
    let levels = ((1_u32 << bits) - 1) as f32;
    let mut error = QuantError::default();
    for row in 0..rows {
        let words = &mut packed[row * packed_cols..(row + 1) * packed_cols];
        for group in 0..groups {
            let start = row * cols + group * group_size;
            let slice = &data[start..start + group_size];
            // `min`/`max` ignore NaN: each value is checked.
            if slice.iter().any(|value| !value.is_finite()) {
                return Err(InferError::Config(format!(
                    "affine quantization: non-finite value (row {row}, group {group})"
                )));
            }
            let (min, max) = slice
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &value| {
                    (lo.min(value), hi.max(value))
                });
            let (scale_bits, bias_bits) = affine_params_bf16(min, max, levels)?;
            let scale = bf16_value(scale_bits);
            let bias = bf16_value(bias_bits);
            scales[row * groups + group] = scale_bits;
            biases[row * groups + group] = bias_bits;
            for (lane, &value) in slice.iter().enumerate() {
                // Division (not a product by the inverse): a one-ulp difference in the
                // quotient can flip the rounding. Code bounded in [0, levels].
                let code = ((f64::from(value) - f64::from(bias)) / f64::from(scale))
                    .round()
                    .clamp(0.0, f64::from(levels)) as u32;
                let restored = code as f32 * scale + bias;
                error.sum_sq_err += f64::from(value - restored).powi(2);
                error.sum_sq += f64::from(value).powi(2);
                let bit = (group * group_size + lane) * bits;
                let (word, shift) = (bit / 32, bit % 32);
                words[word] |= code << shift;
                if shift + bits > 32 {
                    words[word + 1] |= code >> (32 - shift);
                }
            }
        }
    }
    Ok(error)
}

/// bf16 affine parameters `(scale, bias)` of a `[min, max]` group.
///
/// The bias is rounded **toward −∞** (`bias ≤ min`) and the scale **toward +∞**
/// until it covers `max` (`bias + levels·scale ≥ max`): no code is then
/// clipped and the error stays bounded by half a step of the serialized scale.
#[cfg(any(gpu_metal, feature = "devtools"))]
pub(crate) fn affine_params_bf16(min: f32, max: f32, levels: f32) -> Result<(u16, u16)> {
    let mut bias_bits = bf16_bits(min);
    if bf16_value(bias_bits) > min {
        bias_bits = bf16_step_down(bias_bits);
    }
    let bias = bf16_value(bias_bits);
    // Extent in f64: `max − bias` overflows in f32 near the finite bf16 extremes.
    let span = f64::from(max) - f64::from(bias);
    let mut scale_bits = bf16_bits(((span / f64::from(levels)) as f32).max(1.0e-7));
    // Two steps at most: round-to-nearest loses less than one bf16 ulp.
    while f64::from(bias) + f64::from(levels) * f64::from(bf16_value(scale_bits)) < f64::from(max) {
        scale_bits = bf16_step_up_positive(scale_bits);
    }
    let scale = bf16_value(scale_bits);
    // The maximal restoration must stay finite in f32, like the loader's computation.
    if !bias.is_finite() || !scale.is_finite() || !(levels * scale + bias).is_finite() {
        return Err(InferError::Config(format!(
            "affine group out of f32 range: min={min}, max={max}, {} levels",
            levels + 1.0
        )));
    }
    Ok((scale_bits, bias_bits))
}

#[cfg(any(gpu_metal, feature = "devtools"))]
pub(crate) fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Next bf16 below (toward −∞) a finite value.
#[cfg(any(gpu_metal, feature = "devtools"))]
fn bf16_step_down(bits: u16) -> u16 {
    match bits {
        // +0 → smallest negative subnormal.
        0x0000 => 0x8001,
        b if b & 0x8000 == 0 => b - 1,
        b => b + 1,
    }
}

/// Next bf16 above a strictly positive finite scale.
#[cfg(any(gpu_metal, feature = "devtools"))]
fn bf16_step_up_positive(bits: u16) -> u16 {
    bits + 1
}

pub(crate) fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounding = 0x7fff_u32 + ((bits >> 16) & 1);
    f32::from_bits(bits.wrapping_add(rounding) & 0xffff_0000)
}

struct AffineParams {
    rows: usize,
    cols: usize,
}

/// Dequantizes an MLX affine weight packed in `u32`.
///
/// # Errors
///
/// Returns an error if the shapes do not match the affine packing.
pub fn dequantize_affine_u32(
    packed_shape: &[usize],
    packed: &[u32],
    scales: &Tensor,
    biases: &Tensor,
    group_size: usize,
    bits: usize,
) -> Result<Tensor> {
    AffineQuantizedTensor::new(
        packed_shape,
        packed.to_vec(),
        scales.clone(),
        biases.clone(),
        group_size,
        bits,
    )?
    .dequantize()
}

fn affine_params(
    packed_shape: &[usize],
    packed_len: usize,
    scales_shape: &[usize],
    biases_shape: &[usize],
    group_size: usize,
    bits: usize,
) -> Result<AffineParams> {
    let [rows, packed_cols] = packed_shape else {
        return Err(InferError::Dimension(format!(
            "quantized weight expected rank 2, got {packed_shape:?}"
        )));
    };
    if *rows == 0 || *packed_cols == 0 || packed_len != rows * packed_cols {
        return Err(InferError::Shape(format!(
            "quantized weight shape={packed_shape:?}, elements={}",
            packed_len
        )));
    }
    if group_size == 0 || bits == 0 || bits > 16 {
        return Err(InferError::Config(format!(
            "invalid affine quantization: group_size={group_size}, bits={bits}"
        )));
    }
    let cols_times_bits = packed_cols
        .checked_mul(32)
        .ok_or_else(|| InferError::Shape("quantized weight too large".to_string()))?;
    if cols_times_bits % bits != 0 {
        return Err(InferError::Shape(format!(
            "packed_cols={packed_cols} incompatible with bits={bits}"
        )));
    }
    let cols = cols_times_bits / bits;
    if !cols.is_multiple_of(group_size) {
        return Err(InferError::Shape(format!(
            "cols={cols} not divisible by group_size={group_size}"
        )));
    }
    let groups = cols / group_size;
    if scales_shape != [*rows, groups] || biases_shape != [*rows, groups] {
        return Err(InferError::Dimension(format!(
            "scales/biases expected [{rows},{groups}], got scales={:?}, biases={:?}",
            scales_shape, biases_shape
        )));
    }

    Ok(AffineParams { rows: *rows, cols })
}

fn checked_element_count(shape: &[usize], label: &str) -> Result<usize> {
    shape.iter().try_fold(1_usize, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or_else(|| InferError::Shape(format!("shape too large for {label}")))
    })
}

fn should_parallelize_quant_matmul(outputs: usize, inner: usize) -> bool {
    outputs >= PARALLEL_QUANT_MATMUL_OUTPUT_THRESHOLD
        && inner >= PARALLEL_QUANT_MATMUL_INNER_THRESHOLD
}

#[cfg(any(feature = "tts", test))]
pub(crate) fn bytes_to_u32(bytes: &[u8], name: &str) -> Result<Vec<u32>> {
    let chunks = bytes.chunks_exact(4);
    if !chunks.remainder().is_empty() {
        return Err(InferError::Shape(format!(
            "tensor {name} U32 with {} bytes not a multiple of 4",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in chunks {
        let arr = <[u8; 4]>::try_from(chunk)
            .map_err(|_| InferError::Shape(format!("invalid U32 chunk for {name}")))?;
        out.push(u32::from_le_bytes(arr));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn affine_u5_matches_mlx_quantize_dequantize_golden() -> Result<()> {
        // MLX 0.31.2: quantize(arange(64) % 32 in bf16, group_size=64,
        // bits=5) picks scale=-1 and bias=31. This independent golden prevents
        // a defect shared by the packer and the unpacker from going unnoticed.
        let words = [
            1_975_416_799,
            978_769_862,
            902_792_293,
            3_343_013_046,
            4_469_268,
        ];
        let weight = AffineQuantizedTensor::new(
            &[3, 30],
            words.repeat(18),
            Tensor::from_vec(vec![3, 3], vec![-1.0; 9])?,
            Tensor::from_vec(vec![3, 3], vec![31.0; 9])?,
            64,
            5,
        )?;
        let expected: Vec<f32> = (0..3 * 192).map(|i| (i % 32) as f32).collect();
        assert_eq!(weight.dequantize()?.data(), expected);
        for row in 0..3 {
            assert_eq!(weight.row(row)?, expected[row * 192..(row + 1) * 192]);
        }
        let input = Tensor::from_vec(vec![2, 192], vec![1.0; 384])?;
        assert_eq!(weight.matmul_rhs_t(&input)?.data(), &[2976.0; 6]);
        Ok(())
    }

    #[cfg(gpu_metal)]
    #[test]
    fn stable_id_survives_clone_and_cpu_payload_release() {
        let scales = Tensor::from_vec(vec![1, 1], vec![0.5]).expect("invariant: valid scales");
        let biases = Tensor::from_vec(vec![1, 1], vec![0.0]).expect("invariant: valid biases");
        let mut weight =
            AffineQuantizedTensor::new(&[1, 1], vec![0x7654_3210], scales, biases, 8, 4)
                .expect("invariant: valid affine weight");
        let clone = weight.clone();

        assert_eq!(weight.weight_id(), clone.weight_id());
        assert_eq!(weight.release_cpu_data(), 12);
        assert_eq!(weight.packed_len(), 1);
        assert_eq!(weight.scales_len(), 1);
        assert_eq!(weight.biases_len(), 1);
        assert!(weight.row(0).is_err());
    }

    #[test]
    fn dequantizes_affine_u8_packed_rows() {
        let packed = [
            pack_lanes(&[255, 0, 0, 0], 8),
            pack_lanes(&[0, 255, 0, 0], 8),
        ];
        let scales =
            Tensor::from_vec(vec![2, 2], vec![1.0 / 255.0; 4]).expect("invariant: valid scales");
        let biases = Tensor::from_vec(vec![2, 2], vec![0.0; 4]).expect("invariant: valid biases");

        let dense = dequantize_affine_u32(&[2, 1], &packed, &scales, &biases, 2, 8)
            .expect("invariant: valid affine dequantization");

        assert_close(dense.data(), &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn dequantizes_affine_u4_packed_row() {
        let packed = [pack_lanes(&[15, 0, 7, 8, 1, 2, 3, 4], 4)];
        let scales =
            Tensor::from_vec(vec![1, 2], vec![1.0 / 15.0, 2.0]).expect("invariant: valid scales");
        let biases =
            Tensor::from_vec(vec![1, 2], vec![0.0, -1.0]).expect("invariant: valid biases");

        let dense = dequantize_affine_u32(&[1, 1], &packed, &scales, &biases, 4, 4)
            .expect("invariant: valid affine dequantization");

        assert_close(
            dense.data(),
            &[1.0, 0.0, 7.0 / 15.0, 8.0 / 15.0, 1.0, 3.0, 5.0, 7.0],
        );
    }

    #[test]
    fn dequantizes_mlx_affine_u2_byte_exact_row() {
        // MLX writes sixteen u2 codes LSB-first in a u32:
        // [0,1,2,3] repeated four times becomes 0xe4e4_e4e4.
        let packed = [0xe4e4_e4e4; 4];
        let scales =
            Tensor::from_vec(vec![1, 1], vec![0.5]).expect("invariant: valid MLX u2 scale");
        let biases =
            Tensor::from_vec(vec![1, 1], vec![-1.0]).expect("invariant: valid MLX u2 bias");

        let dense = dequantize_affine_u32(&[1, 4], &packed, &scales, &biases, 64, 2)
            .expect("invariant: valid MLX u2 affine dequantization");
        let expected = (0..64)
            .map(|index| ((index % 4) as f32) * 0.5 - 1.0)
            .collect::<Vec<_>>();

        assert_eq!(dense.data(), expected);
    }

    #[test]
    fn dequantizes_affine_u6_bitstream_row() {
        let values = [1, 2, 3, 4, 5, 6, 7, 63, 8, 9, 10, 11, 12, 13, 14, 15];
        let packed = pack_bitstream(&values, 6);
        let scales = Tensor::from_vec(vec![1, 2], vec![1.0, 1.0]).expect("invariant: valid scales");
        let biases = Tensor::from_vec(vec![1, 2], vec![0.0, 0.0]).expect("invariant: valid biases");

        let dense = dequantize_affine_u32(&[1, packed.len()], &packed, &scales, &biases, 8, 6)
            .expect("invariant: valid 6-bit affine dequantization");

        assert_close(
            &dense.data()[..values.len()],
            &values.iter().map(|value| *value as f32).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn dequantizes_mlx_affine_u3_byte_exact_row() {
        // MLX writes eight u3 codes LSB-first in three consecutive bytes:
        // [0,1,2,3,4,5,6,7] becomes [0x88, 0xc6, 0xfa].
        let packed = [
            0x88fa_c688,
            0xc688_fac6,
            0xfac6_88fa,
            0x88fa_c688,
            0xc688_fac6,
            0xfac6_88fa,
        ];
        let scales =
            Tensor::from_vec(vec![1, 1], vec![0.5]).expect("invariant: valid MLX u3 scale");
        let biases =
            Tensor::from_vec(vec![1, 1], vec![-1.0]).expect("invariant: valid MLX u3 bias");

        let dense = dequantize_affine_u32(&[1, 6], &packed, &scales, &biases, 64, 3)
            .expect("invariant: valid MLX u3 affine dequantization");
        let expected = (0..64)
            .map(|index| ((index % 8) as f32) * 0.5 - 1.0)
            .collect::<Vec<_>>();

        assert_eq!(dense.data(), expected);
    }

    #[test]
    fn rejects_mismatched_scale_shape() {
        let scales = Tensor::from_vec(vec![1, 1], vec![1.0]).expect("invariant: valid scales");
        let biases = Tensor::from_vec(vec![1, 1], vec![0.0]).expect("invariant: valid biases");

        let err = dequantize_affine_u32(&[2, 1], &[0, 0], &scales, &biases, 2, 8)
            .expect_err("invariant: scales shape rejected");

        assert!(matches!(err, InferError::Dimension(_)));
    }

    #[test]
    fn compact_affine_matmul_matches_dense_dequantization() {
        let packed = vec![
            pack_lanes(&[255, 0, 0, 0], 8),
            pack_lanes(&[0, 255, 0, 0], 8),
        ];
        let scales =
            Tensor::from_vec(vec![2, 2], vec![1.0 / 255.0; 4]).expect("invariant: valid scales");
        let biases = Tensor::from_vec(vec![2, 2], vec![0.0; 4]).expect("invariant: valid biases");
        let compact = AffineQuantizedTensor::new(&[2, 1], packed, scales, biases, 2, 8)
            .expect("invariant: valid compact quantized weight");
        let input =
            Tensor::from_vec(vec![1, 4], vec![2.0, 3.0, 5.0, 7.0]).expect("invariant: input");

        let dense = compact
            .dequantize()
            .expect("invariant: valid dequantization");
        let dense_out = input
            .matmul_rhs_t(&dense)
            .expect("invariant: valid dense matmul");
        let compact_out = compact
            .matmul_rhs_t(&input)
            .expect("invariant: valid compact matmul");

        assert_close(compact_out.data(), dense_out.data());
    }

    proptest! {
        #[test]
        fn affine_u4_row_unpack_matches_packed_lanes(
            rows in 1_usize..4,
            packed_cols in 1_usize..4,
            lanes in proptest::collection::vec(0_u32..16, 8..96),
            scales_raw in proptest::collection::vec(-2.0_f32..2.0, 1..12),
            biases_raw in proptest::collection::vec(-1.0_f32..1.0, 1..12),
        ) {
            let group_size = 8;
            let bits = 4;
            let cols = packed_cols * 8;
            let groups = cols / group_size;
            let lane_count = rows * packed_cols * 8;
            let affine_count = rows * groups;

            let packed = (0..rows * packed_cols)
                .map(|word| {
                    let mut values = [0_u32; 8];
                    for lane in 0..8 {
                        values[lane] = lanes[(word * 8 + lane) % lanes.len()];
                    }
                    pack_lanes(&values, bits)
                })
                .collect::<Vec<_>>();
            let scales = (0..affine_count)
                .map(|idx| scales_raw[idx % scales_raw.len()])
                .collect::<Vec<_>>();
            let biases = (0..affine_count)
                .map(|idx| biases_raw[idx % biases_raw.len()])
                .collect::<Vec<_>>();
            let scales = Tensor::from_vec(vec![rows, groups], scales)
                .expect("invariant: valid generated scales");
            let biases = Tensor::from_vec(vec![rows, groups], biases)
                .expect("invariant: valid generated biases");
            let compact = AffineQuantizedTensor::new(
                &[rows, packed_cols],
                packed,
                scales,
                biases,
                group_size,
                bits,
            )
            .expect("invariant: valid generated quantized weight");

            for row in 0..rows {
                let unpacked = compact.row(row).expect("invariant: row within bounds");
                let expected = (0..cols)
                    .map(|col| {
                        let word = row * packed_cols + col / 8;
                        let lane = col % 8;
                        let quantized = lanes[(word * 8 + lane) % lanes.len()] as f32;
                        let affine = row * groups + col / group_size;
                        quantized * compact.scales.value(affine) + compact.biases.value(affine)
                    })
                    .collect::<Vec<_>>();
                prop_assert_eq!(unpacked, expected);
            }

            prop_assert_eq!(lane_count, rows * cols);
        }
    }

    #[test]
    fn quantize_roundtrip_within_half_step() {
        let rows = 3;
        let cols = 128;
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * (1.0 + (i % 5) as f32))
            .collect();
        let dense = Tensor::from_vec(vec![rows, cols], data.clone()).expect("invariant: dense");
        for bits in [4_usize, 8] {
            let compact = AffineQuantizedTensor::quantize(&dense, 64, bits)
                .expect("invariant: quantification");
            assert_eq!(compact.shape(), &[rows, cols]);
            // This CPU test stays compilable without the Metal-only accessors.
            assert_eq!(compact.packed_shape, [rows, cols * bits / 32]);
            let scales = compact.scales.f32_data();
            let biases = compact.biases.f32_data();
            for row in 0..rows {
                for col in 0..cols {
                    let affine = row * 2 + col / 64;
                    let value =
                        compact.bitpacked_value(row, col) as f32 * scales[affine] + biases[affine];
                    let tolerance = scales[affine] * 0.5 + 1.0e-5;
                    assert!(
                        (value - data[row * cols + col]).abs() <= tolerance,
                        "bits={bits} ({row},{col}) {value} vs {}",
                        data[row * cols + col]
                    );
                }
            }
        }
        assert!(AffineQuantizedTensor::quantize(&dense, 48, 4).is_err());
        assert!(AffineQuantizedTensor::quantize(&dense, 64, 3).is_err());
        assert!(AffineQuantizedTensor::quantize(&dense, 64, 32).is_err());
        let mut with_nan = data;
        with_nan[70] = f32::NAN;
        let with_nan = Tensor::from_vec(vec![rows, cols], with_nan).expect("invariant: nan");
        assert!(AffineQuantizedTensor::quantize(&with_nan, 64, 4).is_err());
    }

    fn pack_lanes(values: &[u32], bits: usize) -> u32 {
        values
            .iter()
            .enumerate()
            .fold(0_u32, |word, (idx, value)| word | (value << (idx * bits)))
    }

    fn pack_bitstream(values: &[u32], bits: usize) -> Vec<u32> {
        let total_bits = values.len() * bits;
        let mut out = vec![0_u32; total_bits.div_ceil(32)];
        for (idx, value) in values.iter().copied().enumerate() {
            let bit_offset = idx * bits;
            let word = bit_offset / 32;
            let shift = bit_offset % 32;
            out[word] |= value << shift;
            if shift + bits > 32 {
                out[word + 1] |= value >> (32 - shift);
            }
        }
        out
    }

    #[test]
    fn legacy_quantization_comparison_diagnostics() {
        use crate::oracle::assert_panics_with;
        assert_close(&[], &[]);
        for value in [2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_panics_with(&format!("index=1 left={value} right=0"), || {
                assert_close(&[0.0, value], &[0.0, 0.0]);
            });
            assert_panics_with(&format!("index=1 left=0 right={value}"), || {
                assert_close(&[0.0, 0.0], &[0.0, value]);
            });
        }
        assert_panics_with(
            "assertion `left == right` failed\n  left: 1\n right: 0",
            || assert_close(&[f32::NAN], &[]),
        );
    }

    fn assert_close(left: &[f32], right: &[f32]) {
        assert_eq!(left.len(), right.len());
        for (idx, (a, b)) in left.iter().zip(right.iter()).enumerate() {
            assert!((a - b).abs() <= 1.0e-6, "index={idx} left={a} right={b}");
        }
    }
}

#[cfg(all(test, feature = "devtools"))]
mod bitstream_tests {
    use super::*;

    /// Independent scalar reference: bf16 parameters by truncation
    /// rounded to even, codes written bit by bit (no path shared with
    /// the encoder under test except `bf16_bits`).
    fn reference(
        data: &[f32],
        cols: usize,
        gs: usize,
        bits: usize,
    ) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
        let rows = data.len() / cols;
        let packed_cols = cols * bits / 32;
        let mut packed = vec![0_u32; rows * packed_cols];
        let mut scales = Vec::new();
        let mut biases = Vec::new();
        let levels = ((1_u32 << bits) - 1) as f32;
        for row in 0..rows {
            for group in 0..cols / gs {
                let slice = &data[row * cols + group * gs..row * cols + (group + 1) * gs];
                let min = slice.iter().copied().fold(f32::INFINITY, f32::min);
                let max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                // Bias: largest bf16 ≤ min; scale: smallest bf16 covering max.
                let mut b = bf16_bits(min);
                while f32::from_bits(u32::from(b) << 16) > min {
                    b = match b {
                        0 => 0x8001,
                        b if b & 0x8000 == 0 => b - 1,
                        b => b + 1,
                    };
                }
                let bv = f32::from_bits(u32::from(b) << 16);
                let span = f64::from(max) - f64::from(bv);
                let mut s = bf16_bits(((span / f64::from(levels)) as f32).max(1.0e-7));
                while f64::from(bv)
                    + f64::from(levels) * f64::from(f32::from_bits(u32::from(s) << 16))
                    < f64::from(max)
                {
                    s += 1;
                }
                scales.push(s);
                biases.push(b);
                let (sf, bf) = (
                    f32::from_bits(u32::from(s) << 16),
                    f32::from_bits(u32::from(b) << 16),
                );
                for (lane, &value) in slice.iter().enumerate() {
                    // Quotient exact up to f64 rounding, by division.
                    let q = (f64::from(value) - f64::from(bf)) / f64::from(sf);
                    let code = q.round().clamp(0.0, f64::from(levels)) as u32;
                    for bit in 0..bits {
                        if code >> bit & 1 == 1 {
                            let pos = (group * gs + lane) * bits + bit;
                            packed[row * packed_cols + pos / 32] |= 1 << (pos % 32);
                        }
                    }
                }
            }
        }
        (packed, scales, biases)
    }

    fn bf16_tensor(shape: [usize; 2], bits: &[u16]) -> Tensor {
        let values = bits
            .iter()
            .map(|b| f32::from_bits(u32::from(*b) << 16))
            .collect();
        Tensor::from_vec(shape.to_vec(), values).expect("invariant: test shape")
    }

    fn sample(rows: usize, cols: usize) -> Vec<f32> {
        // Varied deterministic values: ramp, alternating sign, mixed amplitudes.
        (0..rows * cols)
            .map(|i| {
                let x = i as f32;
                ((x * 0.37).sin() * 3.0 + (x * 0.011).cos()) * if i % 7 == 0 { 0.01 } else { 1.0 }
            })
            .collect()
    }

    fn encode(
        data: &[f32],
        cols: usize,
        gs: usize,
        bits: usize,
    ) -> (Vec<u32>, Vec<u16>, Vec<u16>, QuantError) {
        let rows = data.len() / cols;
        let mut packed = vec![0_u32; rows * cols * bits / 32];
        let mut scales = vec![0_u16; rows * cols / gs];
        let mut biases = vec![0_u16; rows * cols / gs];
        let error = quantize_affine_bitstream_bf16(
            data,
            cols,
            gs,
            bits,
            &mut packed,
            &mut scales,
            &mut biases,
        )
        .expect("invariant: valid input");
        (packed, scales, biases, error)
    }

    #[test]
    fn bitstream_matches_independent_reference_bit_for_bit() {
        for bits in [4, 6, 8] {
            let (rows, cols, gs) = (3, 192, 64);
            let data = sample(rows, cols);
            let (packed, scales, biases, _) = encode(&data, cols, gs, bits);
            let (rp, rs, rb) = reference(&data, cols, gs, bits);
            assert_eq!(packed, rp, "codes bits={bits}");
            assert_eq!(scales, rs, "scales bits={bits}");
            assert_eq!(biases, rb, "biais bits={bits}");
        }
    }

    #[test]
    fn bitstream_roundtrips_through_loader_dequantizer() {
        for bits in [4, 6, 8] {
            let (rows, cols, gs) = (5, 128, 64);
            let data = sample(rows, cols);
            let (packed, scales, biases, error) = encode(&data, cols, gs, bits);
            let packed_cols = cols * bits / 32;
            let groups = cols / gs;
            let restored = dequantize_affine_u32(
                &[rows, packed_cols],
                &packed,
                &bf16_tensor([rows, groups], &scales),
                &bf16_tensor([rows, groups], &biases),
                gs,
                bits,
            )
            .expect("invariant: consistent layout");
            let mut sum_sq_err = 0.0_f64;
            for (idx, (&w, &r)) in data.iter().zip(restored.data()).enumerate() {
                let g = idx / gs;
                let scale = f32::from_bits(u32::from(scales[g]) << 16);
                // Without clipping: half a step of the effective bf16 scale + f32 rounding.
                assert!(
                    (w - r).abs() <= scale * 0.5 + scale * 1.0e-2 + 1.0e-6,
                    "bits={bits} idx={idx} w={w} r={r}"
                );
                sum_sq_err += f64::from(w - r).powi(2);
            }
            let rel = (sum_sq_err / data.iter().map(|w| f64::from(*w).powi(2)).sum::<f64>()).sqrt();
            assert!(
                (rel - error.relative()).abs() < 1.0e-6,
                "reported error bits={bits}"
            );
        }
    }

    #[test]
    fn u6_codes_straddle_word_boundaries() {
        // 16 codes of 6 bits = 96 bits: codes 5 and 10 straddle two u32.
        let cols = 64;
        let data: Vec<f32> = (0..cols).map(|i| (i % 64) as f32).collect();
        let (packed, scales, biases, error) = encode(&data, cols, 64, 6);
        assert_eq!(packed.len(), 12);
        assert_eq!(scales.len(), 1);
        assert!(error.relative() < 1.0e-6, "exact 0..63 ramp in u6");
        let restored = dequantize_affine_u32(
            &[1, 12],
            &packed,
            &bf16_tensor([1, 1], &scales),
            &bf16_tensor([1, 1], &biases),
            64,
            6,
        )
        .expect("invariant: layout u6");
        assert_eq!(restored.data(), data.as_slice());
    }

    #[test]
    fn lm_head_u6_layout_matches_mlx_shapes() {
        let (rows, cols) = (2, 2560);
        let data = sample(rows, cols);
        let (packed, scales, _, _) = encode(&data, cols, 64, 6);
        assert_eq!(packed.len(), rows * 480);
        assert_eq!(scales.len(), rows * 40);
    }

    #[test]
    fn edge_groups_are_exact_or_bounded() {
        let cols = 64;
        // Constant group, zero group, very low amplitude, rounding ties.
        let mut data = vec![0.75_f32; cols];
        data.extend(std::iter::repeat_n(0.0, cols));
        data.extend((0..cols).map(|i| 1.0e-6 * i as f32));
        data.extend((0..cols).map(|i| if i % 2 == 0 { -448.0 } else { 448.0 }));
        let (packed, scales, biases, _) = encode(&data, cols, 64, 4);
        let restored = dequantize_affine_u32(
            &[4, 8],
            &packed,
            &bf16_tensor([4, 1], &scales),
            &bf16_tensor([4, 1], &biases),
            64,
            4,
        )
        .expect("invariant: layout u4");
        let r = restored.data();
        assert!(r[..cols].iter().all(|v| *v == 0.75), "constant group");
        assert!(r[cols..2 * cols].iter().all(|v| *v == 0.0), "zero group");
        let step = bf16_value(scales[3]);
        assert!(
            r[3 * cols..]
                .iter()
                .all(|v| (v.abs() - 448.0).abs() <= step * 0.5),
            "±448 extremes within half a step"
        );
        let small = bf16_value(scales[2]);
        assert!(
            r[2 * cols..3 * cols]
                .iter()
                .zip(&data[2 * cols..3 * cols])
                .all(|(r, w)| (r - w).abs() <= small * 0.5 + 1.0e-12),
            "low amplitude within half a step"
        );
    }

    #[test]
    fn bf16_extremes_never_yield_non_finite_restoration() {
        let max = f32::from_bits(0x7f7f_0000); // largest finite bf16 ≈ 3.3895e38
        for (bits, data) in [
            (4, vec![-max, max]),
            (8, vec![-max, max]),
            (4, vec![0.0, max]),
            (4, vec![-max, 0.0]),
        ] {
            let mut group = vec![data[0]; 64];
            group[63] = data[1];
            let mut packed = vec![0_u32; 64 * bits / 32];
            let (mut s, mut b) = (vec![0_u16; 1], vec![0_u16; 1]);
            match quantize_affine_bitstream_bf16(&group, 64, 64, bits, &mut packed, &mut s, &mut b)
            {
                Err(error) => assert!(error.to_string().contains("out of f32 range"), "{error}"),
                Ok(error) => {
                    let restored = dequantize_affine_u32(
                        &[1, 64 * bits / 32],
                        &packed,
                        &bf16_tensor([1, 1], &s),
                        &bf16_tensor([1, 1], &b),
                        64,
                        bits,
                    )
                    .expect("invariant: layout");
                    assert!(restored.data().iter().all(|v| v.is_finite()), "bits={bits}");
                    assert!(error.relative().is_finite());
                }
            }
        }
    }

    #[test]
    fn rejects_non_finite_and_bad_layouts() {
        let mut packed = vec![0_u32; 8];
        let (mut s, mut b) = (vec![0_u16; 1], vec![0_u16; 1]);
        let mut data = vec![0.0_f32; 64];
        data[3] = f32::NAN;
        assert!(
            quantize_affine_bitstream_bf16(&data, 64, 64, 4, &mut packed, &mut s, &mut b).is_err()
        );
        assert!(
            quantize_affine_bitstream_bf16(&[0.0; 64], 64, 64, 7, &mut packed, &mut s, &mut b)
                .is_err()
        );
        assert!(
            quantize_affine_bitstream_bf16(&[0.0; 64], 64, 48, 4, &mut packed, &mut s, &mut b)
                .is_err()
        );
    }
}
