//! Shared f32 weights that keep the kernels and reductions of dense storage.

use crate::{InferError, Result, Tensor};

/// Immutable f32 matrix backed by a shared Metal buffer.
#[derive(Clone, Debug)]
pub struct DenseSharedTensor {
    shape: [usize; 2],
    buffer: metal::Buffer,
    len: usize,
}

impl PartialEq for DenseSharedTensor {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape && self.data() == other.data()
    }
}

impl DenseSharedTensor {
    pub(crate) fn new(shape: &[usize], buffer: metal::Buffer) -> Result<Self> {
        let &[rows, cols] = shape else {
            return Err(InferError::Shape(format!(
                "invalid shared f32 matrix: {shape:?}"
            )));
        };
        let len = rows
            .checked_mul(cols)
            .filter(|&n| n > 0)
            .ok_or_else(|| InferError::Shape("shared f32 matrix is empty or too large".into()))?;
        let bytes = len
            .checked_mul(size_of::<f32>())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| InferError::Shape("shared f32 view is too large".into()))?;
        if Some(bytes) != usize::try_from(buffer.length()).ok()
            || buffer.storage_mode() != metal::MTLStorageMode::Shared
            || buffer.contents().is_null()
            || !buffer.contents().addr().is_multiple_of(align_of::<f32>())
        {
            return Err(InferError::Shape(
                "shared f32 buffer is incompatible".into(),
            ));
        }
        Ok(Self {
            shape: [rows, cols],
            buffer,
            len,
        })
    }

    pub(crate) fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub(crate) fn buffer(&self) -> &metal::Buffer {
        &self.buffer
    }

    #[expect(unsafe_code, reason = "immutable view of owned shared storage")]
    pub(crate) fn data(&self) -> &[f32] {
        // SAFETY: new validates size, alignment and shared storage. The initialized
        // buffer stays alive and immutable for the whole lifetime of the view.
        unsafe { std::slice::from_raw_parts(self.buffer.contents().cast(), self.len) }
    }

    #[cfg(test)]
    pub(crate) fn to_tensor(&self) -> Result<Tensor> {
        Tensor::from_vec(self.shape.to_vec(), self.data().to_vec())
    }

    pub(super) fn forward_metal(
        &self,
        input: &Tensor,
        metal: &crate::MetalExecutor,
        tiled: bool,
    ) -> Result<Tensor> {
        metal.matmul_rhs_t_shared_f32(input, self, tiled)
    }
}
