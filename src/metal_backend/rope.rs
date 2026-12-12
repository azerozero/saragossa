//! Persistent buffers of the RoPE frequencies computed on the host.

use super::*;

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
