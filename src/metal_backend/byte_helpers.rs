//! Size conversions and transfers for Metal buffers.

pub(super) use super::dimensions::checked_len;
use super::profiling::DECODE_PROFILE_READ_NS;
use super::shared_rows::{SharedElement, SharedRows};
use super::*;

fn read_pod_buffer<T: SharedElement>(
    buffer: &BufferRef,
    offset: usize,
    len: usize,
) -> Result<Vec<T>> {
    read_buffer::<observer::Active, T>(buffer, offset, len)
}

pub(crate) fn read_step_buffer<O: observer::Observer, T: SharedElement>(
    buffer: &BufferRef,
    len: usize,
) -> Result<Vec<T>> {
    read_buffer::<O, T>(buffer, 0, len)
}

#[allow(
    unsafe_code,
    reason = "read of a shared MTLBuffer after wait_until_completed"
)]
fn read_buffer<O: observer::Observer, T: SharedElement>(
    buffer: &BufferRef,
    offset: usize,
    len: usize,
) -> Result<Vec<T>> {
    let read_started = (O::ENABLED && decode_profile_enabled()).then(std::time::Instant::now);
    // SAFETY: GPU writes are complete and the range stays frozen during
    // the copy; SharedRows checks the size and alignment of the Pod elements.
    let source = unsafe { SharedRows::<T>::borrow(buffer, offset, len)? };
    let out = source.to_vec();
    #[cfg(feature = "devtools")]
    O::observe(|| {
        crate::runtime_flags::pairwise::record_io(false, std::mem::size_of_val(out.as_slice()))
    });
    if let Some(started) = read_started {
        DECODE_PROFILE_READ_NS.fetch_add(
            started.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    Ok(out)
}

pub(crate) fn read_f32_buffer(buffer: &BufferRef, len: usize) -> Result<Vec<f32>> {
    read_pod_buffer(buffer, 0, len)
}

/// Reads `len` f32 starting at element `offset`.
pub(crate) fn read_f32_buffer_at(
    buffer: &BufferRef,
    offset: usize,
    len: usize,
) -> Result<Vec<f32>> {
    read_pod_buffer(buffer, offset, len)
}

pub(crate) fn read_u32_buffer(buffer: &BufferRef, len: usize) -> Result<Vec<u32>> {
    read_pod_buffer(buffer, 0, len)
}

pub(crate) fn read_u16_buffer(buffer: &BufferRef, len: usize) -> Result<Vec<u16>> {
    read_pod_buffer(buffer, 0, len)
}

#[allow(
    unsafe_code,
    reason = "write to a shared MTLBuffer before the command buffer commit"
)]
fn copy_pod_buffer<T: SharedElement>(buffer: &BufferRef, offset: usize, data: &[T]) -> Result<()> {
    // SAFETY: the shared range is initialized, with no concurrent access before commit;
    // `data` is distinct. SharedRows checks the size and alignment of the Pod.
    unsafe {
        SharedRows::<T>::with_mut_slice(buffer, offset, data.len(), |out| {
            out.copy_from_slice(data);
        })?;
    }
    Ok(())
}

fn write_pod_buffer<T: SharedElement>(buffer: &BufferRef, offset: usize, data: &[T]) -> Result<()> {
    write_step_buffer_at::<observer::Active, T>(buffer, offset, data)
}

pub(crate) fn write_step_buffer<O: observer::Observer, T: SharedElement>(
    buffer: &BufferRef,
    data: &[T],
) -> Result<()> {
    write_step_buffer_at::<O, T>(buffer, 0, data)
}

pub(crate) fn write_step_buffer_at<O: observer::Observer, T: SharedElement>(
    buffer: &BufferRef,
    offset: usize,
    data: &[T],
) -> Result<()> {
    copy_pod_buffer(buffer, offset, data)?;
    #[cfg(feature = "devtools")]
    O::observe(|| crate::runtime_flags::pairwise::record_io(true, std::mem::size_of_val(data)));
    Ok(())
}

/// Stage one logical upload without collecting the expanded chunk on the host.
pub(crate) fn write_f32_rows<O: observer::Observer>(
    buffer: &BufferRef,
    rows: impl Iterator<Item = Result<Vec<f32>>>,
    repeats: usize,
) -> Result<()> {
    let mut offset = 0;
    for row in rows {
        let row = row?;
        for _ in 0..repeats {
            copy_pod_buffer(buffer, offset, &row)?;
            offset += row.len();
        }
    }
    #[cfg(feature = "devtools")]
    O::observe(|| crate::runtime_flags::pairwise::record_io(true, offset * size_of::<f32>()));
    Ok(())
}

pub(crate) fn write_f32_buffer(buffer: &BufferRef, data: &[f32]) -> Result<()> {
    write_pod_buffer(buffer, 0, data)
}

/// Writes `data` starting at element `offset`.
pub(crate) fn write_f32_buffer_at(buffer: &BufferRef, offset: usize, data: &[f32]) -> Result<()> {
    write_pod_buffer(buffer, offset, data)
}

/// Writes raw bytes (E4M3 rows of the Flash-Next PLE).
#[cfg(test)]
pub(crate) fn write_u8_buffer(buffer: &BufferRef, data: &[u8]) -> Result<()> {
    write_pod_buffer(buffer, 0, data)
}

/// Writes bf16 bits starting at element `offset`.
pub(crate) fn write_u16_buffer_at(buffer: &BufferRef, offset: usize, data: &[u16]) -> Result<()> {
    write_pod_buffer(buffer, offset, data)
}

/// Reads back `len` bf16 bits starting at element `offset`.
pub(crate) fn read_u16_buffer_at(
    buffer: &BufferRef,
    offset: usize,
    len: usize,
) -> Result<Vec<u16>> {
    read_pod_buffer(buffer, offset, len)
}

/// Checked shared buffer initialized to `data`; when empty, it keeps one f32.
///
/// # Errors
///
/// Returns an error if Metal refuses the allocation or if the size overflows.
#[cfg(any(feature = "tts", feature = "denoise"))]
pub(crate) fn shared_f32_buffer(device: &metal::DeviceRef, data: &[f32]) -> Result<Buffer> {
    let bytes = byte_len::<f32>(data.len().max(1))?;
    let buffer =
        super::sparse::checked_buffer(device, bytes, MTLResourceOptions::StorageModeShared)?;
    write_f32_buffer(&buffer, data)?;
    Ok(buffer)
}

pub(crate) fn write_u32_buffer(buffer: &BufferRef, data: &[u32]) -> Result<()> {
    write_pod_buffer(buffer, 0, data)
}

pub(super) fn set_u32_bytes(
    encoder: &ComputeCommandEncoderRef,
    index: NSUInteger,
    data: &[u32],
    label: &'static str,
) -> Result<()> {
    let len = byte_len_nsuint::<u32>(data.len(), label)?;
    encoder.set_bytes(index, len, data.as_ptr().cast::<c_void>());
    Ok(())
}

pub(super) fn set_f32_bytes(
    encoder: &ComputeCommandEncoderRef,
    index: NSUInteger,
    data: &[f32],
    label: &'static str,
) -> Result<()> {
    let len = byte_len_nsuint::<f32>(data.len(), label)?;
    encoder.set_bytes(index, len, data.as_ptr().cast::<c_void>());
    Ok(())
}

pub(super) fn set_u64_bytes(
    encoder: &ComputeCommandEncoderRef,
    index: NSUInteger,
    data: &[u64],
    label: &'static str,
) -> Result<()> {
    let len = byte_len_nsuint::<u64>(data.len(), label)?;
    encoder.set_bytes(index, len, data.as_ptr().cast::<c_void>());
    Ok(())
}

pub(super) fn ensure_completed(status: MTLCommandBufferStatus) -> Result<()> {
    if status == MTLCommandBufferStatus::Completed {
        Ok(())
    } else {
        Err(InferError::Metal(format!(
            "command buffer finished with status {status:?}"
        )))
    }
}
pub(super) fn byte_len<T>(len: usize) -> Result<u64> {
    let bytes = byte_len_usize::<T>(len)?;
    u64::try_from(bytes).map_err(|_| InferError::Metal(format!("buffer too large: len={len}")))
}

pub(super) fn byte_len_nsuint<T>(len: usize, label: &'static str) -> Result<NSUInteger> {
    checked_nsuint(byte_len_usize::<T>(len)?, label)
}

pub(super) fn byte_len_usize<T>(len: usize) -> Result<usize> {
    len.checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| InferError::Metal(format!("buffer too large: len={len}")))
}

pub(super) fn byte_offset_f32(elements: usize, label: &'static str) -> Result<u64> {
    let bytes = elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| InferError::Metal(format!("{label} overflows")))?;
    u64::try_from(bytes).map_err(|_| InferError::Metal(format!("{label} hors plage u64")))
}

pub(super) fn checked_u32(value: usize, label: &'static str) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| InferError::Metal(format!("{label} hors plage uint32: {value}")))
}

pub(super) fn checked_nsuint(value: usize, label: &'static str) -> Result<NSUInteger> {
    NSUInteger::try_from(value)
        .map_err(|_| InferError::Metal(format!("{label} hors plage NSUInteger: {value}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Metal device"]
    fn shared_rows_transfers_preserve_bits_and_bounds() -> Result<()> {
        let device = Device::system_default()
            .ok_or_else(|| InferError::Metal("device Metal absent".to_string()))?;
        let buffer = device.new_buffer(32, MTLResourceOptions::StorageModeShared);
        let bits = [0, 0x8000_0000, 0x7fc0_0123, 0x7f80_0000, 0x3f80_0000];
        let values = bits.map(f32::from_bits);
        write_f32_buffer_at(&buffer, 1, &values)?;
        let read = read_f32_buffer_at(&buffer, 1, values.len())?;
        assert_eq!(read.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), bits);
        assert_eq!(read_u32_buffer(&buffer, 6)?[1..], bits);
        let bf16 = [0, 0x8000, 0x7fc1, 0xffff];
        write_u16_buffer_at(&buffer, 2, &bf16)?;
        assert_eq!(read_u16_buffer_at(&buffer, 2, bf16.len())?, bf16);
        write_u8_buffer(&buffer, &[0, 127, 255])?;
        assert_eq!(read_pod_buffer::<u8>(&buffer, 0, 3)?, [0, 127, 255]);
        assert!(read_f32_buffer_at(&buffer, 8, 1).is_err());
        assert!(write_f32_buffer_at(&buffer, 8, &[1.0]).is_err());
        assert!(read_f32_buffer_at(&buffer, usize::MAX, 1).is_err());
        assert!(read_f32_buffer_at(&buffer, 8, 0)?.is_empty());
        write_f32_buffer_at(&buffer, 8, &[])?;
        Ok(())
    }
}
