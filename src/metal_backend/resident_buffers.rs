//! Typed resident Metal buffers and exact-size scratch leases.
//!
//! NOTE: The executor's scratch pool has a different reuse policy. Resident
//! leases match both the element type and the exact byte count.

use crate::{InferError, Result};
use metal::{Buffer, Device, MTLResourceOptions};
use std::sync::{Arc, Mutex};

/// Element type of a resident buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GpuElement {
    Bf16,
    F32,
    U32,
    /// Raw byte: payload of the quantized KV (Q8, or two Q4 codes per byte).
    U8,
}

impl GpuElement {
    /// Returns the size of one element in bytes.
    pub(crate) const fn byte_size(self) -> usize {
        match self {
            GpuElement::U8 => 1,
            GpuElement::Bf16 => 2,
            GpuElement::F32 | GpuElement::U32 => 4,
        }
    }
}

/// Handle to a resident GPU buffer: carries the logical length and the type.
///
/// The clone is cheap (`metal::Buffer` is reference counted on the
/// Objective-C side) **and shares the same `MTLBuffer`**. This sharing is
/// exactly what imposes the liveness discipline of this module: a scratch is only exposed
/// through a borrow of the live [`ScratchLease`] (see reserve B).
#[derive(Clone, Debug)]
pub(crate) struct GpuTensor {
    buffer: Buffer,
    len: usize,
    element: GpuElement,
}

impl GpuTensor {
    /// Returns the underlying `MTLBuffer` (for kernel encoding).
    pub(crate) fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Returns the logical length in elements.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Returns the element type.
    pub(crate) fn element(&self) -> GpuElement {
        self.element
    }

    /// Wraps an existing buffer (K/V of a prefill adopted by the arena).
    pub(crate) fn adopt(buffer: Buffer, len: usize, element: GpuElement) -> Result<Self> {
        if checked_bytes(len, element, "adopted tensor")? > buffer.length() {
            return Err(InferError::Metal(format!(
                "adopted tensor of {len} elements exceeds a buffer of {} bytes",
                buffer.length()
            )));
        }
        Ok(Self {
            buffer,
            len,
            element,
        })
    }

    /// Returns the logical size in bytes.
    #[cfg(test)]
    pub(crate) fn byte_len(&self) -> usize {
        self.len * self.element.byte_size()
    }
}

/// Converts a length to bytes, reporting any overflow.
fn checked_bytes(len: usize, element: GpuElement, label: &'static str) -> Result<u64> {
    if len == 0 {
        return Err(InferError::Metal(format!(
            "resident buffer {label} has zero length"
        )));
    }
    let bytes = len
        .checked_mul(element.byte_size())
        .ok_or_else(|| InferError::Metal(format!("resident buffer size overflow {label}")))?;
    u64::try_from(bytes)
        .map_err(|_| InferError::Metal(format!("resident buffer size {label} exceeds u64")))
}

/// Allocates a Metal buffer and wraps it in a [`GpuTensor`] (without tracking it).
pub(crate) fn alloc_tensor(
    device: &Device,
    options: MTLResourceOptions,
    len: usize,
    element: GpuElement,
) -> Result<GpuTensor> {
    let bytes = checked_bytes(len, element, "resident tensor")?;
    Ok(GpuTensor {
        buffer: super::checked_buffer(device, bytes, options)?,
        len,
        element,
    })
}

/// Reusable slot of the scratch pool.
#[derive(Debug)]
struct ScratchSlot {
    buffer: Buffer,
    bytes: usize,
    element: GpuElement,
    busy: bool,
}

/// Internal state of the pool, protected by a `Mutex` (repo idiom: Send+Sync, and
/// since decode is single-threaded the lock is never contended).
#[derive(Debug)]
struct ScratchPoolInner {
    device: Device,
    options: MTLResourceOptions,
    slots: Vec<ScratchSlot>,
}

/// **Leased** scratch buffer pool (reserve B).
///
/// Forbids aliasing of two simultaneously live scratch buffers (each lease
/// takes a distinct slot), while reusing buffers between uses whose
/// liveness is disjoint. Clonable (shared handle) and Send+Sync.
#[derive(Clone, Debug)]
pub(crate) struct ScratchPool {
    inner: Arc<Mutex<ScratchPoolInner>>,
}

impl ScratchPool {
    pub(crate) fn new(device: Device, options: MTLResourceOptions) -> Self {
        Self {
            inner: Arc::new(Mutex::new(ScratchPoolInner {
                device,
                options,
                slots: Vec::new(),
            })),
        }
    }

    /// Reserves a scratch buffer of `len` elements of the given type.
    ///
    /// While the returned [`ScratchLease`] is live, this buffer is assigned
    /// to no other lease (anti-aliasing). When it is released, the slot becomes
    /// reusable again. Reuse requires an **exact** match of the
    /// size in bytes and of the type, for predictable reuse semantics
    /// on the fixed sizes of decode.
    ///
    /// # Errors
    ///
    /// Returns an error if `len == 0` (an empty scratch has no CPU pointer)
    /// or if the size in bytes overflows.
    pub(crate) fn lease(&self, len: usize, element: GpuElement) -> Result<ScratchLease> {
        let bytes = usize::try_from(checked_bytes(len, element, "scratch")?)
            .map_err(|_| InferError::Metal("scratch size exceeds usize".to_string()))?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| InferError::Metal("resident scratch pool poisoned".to_string()))?;
        let free = inner
            .slots
            .iter()
            .position(|slot| !slot.busy && slot.element == element && slot.bytes == bytes);
        let index = match free {
            Some(index) => index,
            None => {
                let buffer = super::checked_buffer(&inner.device, bytes as u64, inner.options)?;
                inner.slots.push(ScratchSlot {
                    buffer,
                    bytes,
                    element,
                    busy: false,
                });
                inner.slots.len() - 1
            }
        };
        inner.slots[index].busy = true;
        let buffer = inner.slots[index].buffer.clone();
        drop(inner);
        Ok(ScratchLease {
            pool: Arc::clone(&self.inner),
            index,
            tensor: GpuTensor {
                buffer,
                len,
                element,
            },
        })
    }

    /// Physical bytes held by all slots, including those available for reuse.
    #[cfg(feature = "tts")]
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.inner
            .lock()
            .map(|inner| {
                inner
                    .slots
                    .iter()
                    .map(|s| s.buffer.allocated_size() as usize)
                    .sum::<usize>()
            })
            .unwrap_or(0)
    }

    /// Returns the number of physical slots allocated (tests: proves reuse).
    #[cfg(test)]
    pub(crate) fn slot_count(&self) -> usize {
        self.inner
            .lock()
            .map(|inner| inner.slots.len())
            .unwrap_or(0)
    }
}

/// RAII lease on a scratch buffer.
///
/// `tensor()` only returns a borrowed reference: it is impossible to encode an op
/// on the scratch after the lease is dropped (the buffer could be reassigned to
/// another lease while the GPU still references it, reserve B). Dropping returns the
/// slot to the pool.
#[derive(Debug)]
pub(crate) struct ScratchLease {
    pool: Arc<Mutex<ScratchPoolInner>>,
    index: usize,
    tensor: GpuTensor,
}

impl ScratchLease {
    /// Returns the scratch tensor, borrowed for the duration of the lease.
    pub(crate) fn tensor(&self) -> &GpuTensor {
        &self.tensor
    }
}

impl Drop for ScratchLease {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.pool.lock() {
            if let Some(slot) = inner.slots.get_mut(self.index) {
                slot.busy = false;
            }
        }
    }
}
