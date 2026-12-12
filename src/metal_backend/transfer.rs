//! Explicit CPU↔GPU transfers for buffers without a CPU pointer (private
//! sparse K/V): blit to or from a reused shared staging buffer, in
//! ranges bounded by its size. Peak memory stays that of the staging buffer,
//! whatever the transferred volume.

use super::shared_rows::SharedRows;
use super::*;
use metal::{CommandQueueRef, DeviceRef};

/// Staging size: 4 MiB, enough to amortize one commit per range without
/// holding notable memory.
const STAGING_BYTES: u64 = 4 << 20;

/// Shared transit buffer. `&mut` on each transfer: only one transfer at a
/// time uses it.
pub(crate) struct Staging {
    buffer: Buffer,
}

impl Staging {
    /// # Errors
    ///
    /// Returns an error if Metal refuses the staging buffer or gives it no
    /// CPU pointer.
    pub(crate) fn new(device: &DeviceRef) -> Result<Self> {
        let buffer = super::sparse::checked_buffer(
            device,
            STAGING_BYTES,
            MTLResourceOptions::StorageModeShared,
        )?;
        if buffer.contents().is_null() {
            return Err(InferError::Metal(
                "transfer staging without CPU pointer".to_string(),
            ));
        }
        Ok(Self { buffer })
    }
}

fn check_range(buffer: &BufferRef, offset: u64, len: usize) -> Result<()> {
    let end = u64::try_from(len)
        .ok()
        .and_then(|len| offset.checked_add(len));
    if end.is_none_or(|end| end > buffer.length()) {
        return Err(InferError::Dimension(format!(
            "transfer {offset}+{len} bytes outside the {}-byte buffer",
            buffer.length()
        )));
    }
    Ok(())
}

/// Blit of `len` bytes then wait: `source` → `target`.
fn blit(
    queue: &CommandQueueRef,
    (source, source_offset): (&BufferRef, u64),
    (target, target_offset): (&BufferRef, u64),
    len: u64,
) -> Result<()> {
    let command_buffer = queue.new_command_buffer();
    let encoder = command_buffer.new_blit_command_encoder();
    encoder.copy_from_buffer(source, source_offset, target, target_offset, len);
    encoder.end_encoding();
    commit_and_wait(command_buffer)
}

/// Reads `out.len()` bytes of `source` from `offset`, after all the
/// commands already submitted on `queue`.
///
/// # Errors
///
/// Returns an error if the range overflows or if a blit fails.
#[expect(unsafe_code, reason = "CPU read of the shared staging buffer")]
pub(crate) fn read_bytes(
    queue: &CommandQueueRef,
    staging: &mut Staging,
    source: &BufferRef,
    offset: u64,
    out: &mut [u8],
) -> Result<()> {
    check_range(source, offset, out.len())?;
    let mut done = 0usize;
    for chunk in out.chunks_mut(STAGING_BYTES as usize) {
        blit(
            queue,
            (source, offset + done as u64),
            (&staging.buffer, 0),
            chunk.len() as u64,
        )?;
        // SAFETY: the shared staging buffer has a CPU pointer (checked at creation)
        // and at least `chunk.len()` bytes; the blit that wrote it has
        // finished and `&mut Staging` excludes any other concurrent use.
        let staged = unsafe { SharedRows::<u8>::borrow(&staging.buffer, 0, chunk.len())? };
        chunk.copy_from_slice(staged);
        done += chunk.len();
    }
    Ok(())
}

/// Writes `data` into `target` from `offset`; complete on return.
///
/// # Errors
///
/// Returns an error if the range overflows or if a blit fails.
#[expect(unsafe_code, reason = "CPU write of the shared staging buffer")]
pub(crate) fn write_bytes(
    queue: &CommandQueueRef,
    staging: &mut Staging,
    target: &BufferRef,
    offset: u64,
    data: &[u8],
) -> Result<()> {
    check_range(target, offset, data.len())?;
    let mut done = 0usize;
    for chunk in data.chunks(STAGING_BYTES as usize) {
        // SAFETY: shared staging buffer of at least `chunk.len()` bytes with
        // a CPU pointer; no blit reads it (the previous one is awaited) and
        // `&mut Staging` excludes any other use.
        unsafe {
            SharedRows::<u8>::with_mut_slice(&staging.buffer, 0, chunk.len(), |staged| {
                staged.copy_from_slice(chunk);
            })?;
        }
        blit(
            queue,
            (&staging.buffer, 0),
            (target, offset + done as u64),
            chunk.len() as u64,
        )?;
        done += chunk.len();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Metal device"]
    fn shared_rows_staging_preserves_bytes_across_chunks() -> Result<()> {
        let device = Device::system_default()
            .ok_or_else(|| InferError::Metal("device Metal absent".to_string()))?;
        let queue = device.new_command_queue();
        let mut staging = Staging::new(&device)?;
        let data: Vec<u8> = (0..STAGING_BYTES as usize + 17)
            .map(|index| index as u8)
            .collect();
        let target = device.new_buffer(
            data.len() as u64 + 6,
            MTLResourceOptions::StorageModePrivate,
        );
        write_bytes(&queue, &mut staging, &target, 3, &data)?;
        let mut out = vec![0; data.len()];
        read_bytes(&queue, &mut staging, &target, 3, &mut out)?;
        assert_eq!(out, data);
        assert!(read_bytes(&queue, &mut staging, &target, 7, &mut out).is_err());
        assert!(write_bytes(&queue, &mut staging, &target, u64::MAX, &[1]).is_err());
        write_bytes(&queue, &mut staging, &target, target.length(), &[])?;
        read_bytes(&queue, &mut staging, &target, target.length(), &mut [])?;
        Ok(())
    }
}
