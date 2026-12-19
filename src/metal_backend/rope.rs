//! RoPE frequency tables and rotate-half dispatch for resident rows.

use super::*;

/// A fused rotate-half kernel consumes either a RoPE frequency table or
/// cumulative angles. The kernel retains its own pairing stride: the table
/// half-offset for RoPE, D/2 for recurrent angles even with fewer pairs.
#[must_use]
pub(crate) struct RowRotation<'a> {
    angles: &'a BufferRef,
    groups: (usize, usize),
    threads: usize,
}

struct AngleLayout {
    width: usize,
    prepass_threads: Option<usize>,
    groups: (usize, usize),
}

impl AngleLayout {
    fn new(rows: usize, [heads, dim, pairs]: [usize; 3], split: bool) -> Result<Self> {
        if rows == 0 || heads == 0 || dim == 0 || dim > 1024 || dim % 2 != 0 || pairs > dim / 2 {
            return Err(InferError::Shape(format!(
                "invalid rotation [{rows}, {heads}, {dim}] with {pairs} pairs"
            )));
        }
        checked_u32(rows, "rotation rows")?;
        checked_u32(heads, "rotation heads")?;
        let width = checked_len(heads, pairs, "angle state")?;
        checked_u32(width, "angle state")?;
        Ok(Self {
            width,
            // Zero pairs still require a nonempty dispatch and its barrier.
            prepass_threads: split.then_some(pairs.max(1)),
            groups: (heads, if split { rows } else { 1 }),
        })
    }
}

impl<'a> RowRotation<'a> {
    /// Each (head, row) computes its own position from the shared table.
    pub(crate) fn frequencies(
        table: &'a BufferRef,
        heads: usize,
        rows: usize,
        threads: usize,
    ) -> Self {
        Self {
            angles: table,
            groups: (heads, rows),
            threads,
        }
    }

    /// The fused kernel advances `state[heads, pairs]` in token order. With
    /// scratch, accumulate once into `[rows, heads, pairs]` before rotating
    /// rows in parallel. Biases and any fused outputs belong to the caller.
    pub(crate) fn accumulated(
        encoder: &ComputeCommandEncoderRef,
        rows: usize,
        [heads, dim, pairs]: [usize; 3],
        state: &'a BufferRef,
        scratch: Option<&'a BufferRef>,
        bind_accumulate: impl FnOnce(&BufferRef, &BufferRef),
    ) -> Result<Self> {
        let plan = AngleLayout::new(rows, [heads, dim, pairs], scratch.is_some())?;
        attention::require_rows::<f32>(state, 1, plan.width, "rotation state")?;
        let angles = if let (Some(staged), Some(threads)) = (scratch, plan.prepass_threads) {
            attention::require_rows::<f32>(staged, rows, plan.width, "rotation angles")?;
            if std::ptr::eq(staged, state) {
                return Err(InferError::Shape("rotation scratch aliases state".into()));
            }
            bind_accumulate(state, staged);
            dispatch_row_groups(encoder, (heads, 1), threads);
            staged
        } else {
            state
        };
        Ok(Self {
            angles,
            groups: plan.groups,
            threads: dim,
        })
    }

    /// Bind the angle source last so the caller can keep norm, bias, and
    /// other head preparation in the original dispatch.
    pub(crate) fn apply(self, encoder: &ComputeCommandEncoderRef, slot: u64) {
        encoder.set_buffer(slot, Some(self.angles), 0);
        dispatch_row_groups(encoder, self.groups, self.threads);
    }
}

/// Setup shares the tables across layers; the resident encoders
/// then borrow their handle without consulting this cache.
#[derive(Debug, Default)]
pub(crate) struct RopeFrequencyCache(Mutex<HashMap<RopeFrequencyKey, Buffer>>);

type RopeFrequencyKey = (u32, usize, Option<[u32; 4]>);

impl RopeFrequencyCache {
    pub(crate) fn get(
        &self,
        device: &Device,
        theta: f32,
        frequency_dim: usize,
        llama3: Option<crate::rope::Llama3RopeScaling>,
    ) -> Result<Buffer> {
        let mut cache = self
            .0
            .lock()
            .map_err(|_| InferError::Config("Metal RoPE frequency cache poisoned".to_string()))?;
        let key = (
            theta.to_bits(),
            frequency_dim,
            llama3.map(crate::rope::Llama3RopeScaling::key),
        );
        if let Some(buffer) = cache.get(&key) {
            return Ok(buffer.clone());
        }
        let buffer = create_rope_frequencies_scaled(device, theta, frequency_dim, llama3)?;
        cache.insert(key, buffer.clone());
        Ok(buffer)
    }
}

/// Builds the table outside encoding; tests and setup keep the handle.
#[cfg(test)]
pub(crate) fn create_rope_frequencies(
    device: &Device,
    theta: f32,
    frequency_dim: usize,
) -> Result<Buffer> {
    create_rope_frequencies_scaled(device, theta, frequency_dim, None)
}

/// Table with optional `llama3` scaling; `None` keeps `inv_freq` bit for bit.
pub(crate) fn create_rope_frequencies_scaled(
    device: &Device,
    theta: f32,
    frequency_dim: usize,
    llama3: Option<crate::rope::Llama3RopeScaling>,
) -> Result<Buffer> {
    // Check the encoder bound before sizing the host allocation.
    u32::try_from(frequency_dim)
        .map_err(|_| InferError::Dimension("rope frequency_dim hors u32".to_string()))?;
    let frequencies = crate::rope::inv_freq_scaled(frequency_dim, theta, llama3);
    // NoPE keeps the fused RMSNorm: Metal requires a valid binding,
    // but no frequency is read when rope_dims is zero.
    let buffer = if frequencies.is_empty() {
        device.new_buffer(4, MTLResourceOptions::StorageModeShared)
    } else {
        device.new_buffer_with_data(
            frequencies.as_ptr().cast::<c_void>(),
            std::mem::size_of_val(frequencies.as_slice()) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    Ok(buffer)
}

impl MetalExecutor {
    pub(crate) fn rope_frequencies(&self, theta: f32, frequency_dim: usize) -> Result<Buffer> {
        self.rope_frequencies_scaled(theta, frequency_dim, None)
    }

    /// Shared table with optional `llama3` scaling (Llama 3.1+).
    pub(crate) fn rope_frequencies_scaled(
        &self,
        theta: f32,
        frequency_dim: usize,
        llama3: Option<crate::rope::Llama3RopeScaling>,
    ) -> Result<Buffer> {
        self.rope_frequencies
            .get(&self.device, theta, frequency_dim, llama3)
    }
}

/// The rotate-half stride is the number of frequencies of the exact table created
/// above: head_dim/2 for Gemma proportional, rope_dims/2 for Qwen.
/// The NoPE dummy buffer is never read (no active pair).
pub(crate) fn rope_half_offset(frequencies: &BufferRef) -> f32 {
    (frequencies.length() / std::mem::size_of::<f32>() as u64) as f32
}

#[test]
fn row_rotation_angle_layout_golden() -> Result<()> {
    for rows in [1, 3, 256] {
        for pairs in [0, 32, 64] {
            let shape = [48, 128, pairs];
            let fused = AngleLayout::new(rows, shape, false)?;
            let split = AngleLayout::new(rows, shape, true)?;
            assert_eq!(fused.width, 48 * pairs);
            assert_eq!(split.width, fused.width);
            assert_eq!(fused.groups, (48, 1));
            assert_eq!(fused.prepass_threads, None);
            assert_eq!(split.groups, (48, rows));
            assert_eq!(split.prepass_threads, Some(pairs.max(1)));
        }
    }
    for shape in [
        [1, 128, 65],
        [1, 127, 32],
        [1, 0, 0],
        [0, 128, 1],
        [u32::MAX as usize, 128, 2],
    ] {
        assert!(AngleLayout::new(1, shape, true).is_err());
    }
    assert!(AngleLayout::new(0, [48, 128, 32], false).is_err());
    Ok(())
}
