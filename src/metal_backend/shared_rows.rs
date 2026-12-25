//! Typed CPU access to shared buffers, after the GPU writes.

use super::resident_buffers::GpuElement;
use super::*;
use std::collections::BTreeMap;
use std::sync::{Arc, MutexGuard, PoisonError};

/// Non-empty types allowed in GPU memory; `Pod` excludes padding and
/// invalid representations, and sealing forbids implicit extensions.
pub(crate) trait SharedElement: bytemuck::Pod + sealed::Sealed {}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for u16 {}
    impl Sealed for u8 {}
    impl Sealed for u32 {}
}

impl SharedElement for f32 {}
impl SharedElement for u16 {}
impl SharedElement for u8 {}
impl SharedElement for u32 {}

/// Zero-copy CPU view of `len` elements of a `StorageModeShared` buffer
/// starting at element `offset`. The K/V of a complete prefill stays here: reading
/// it back into a fresh `Vec` paid one page fault per 16 KiB (382 ms at
/// 32k).
///
/// All views of an allocation share a liveness registry
/// ([`LiveEnds`]): built once by [`Self::new`], then derived views
/// (clone, [`Self::truncate`], [`Self::extended`]). A writer under
/// [`InPlaceClaim`] writes only beyond the longest live view: a
/// published range is never rewritten while a view covers it.
#[derive(Debug)]
pub(crate) struct SharedRows<T: SharedElement> {
    buffer: metal::Buffer,
    offset: usize,
    len: usize,
    live: Arc<LiveEnds>,
    element: std::marker::PhantomData<T>,
}

/// Ends (in elements, `offset + len`) of the live views of an allocation,
/// counted by value. Only an [`InPlaceClaim`] holder can add
/// an end beyond the current maximum (see [`SharedRows::extended`]).
#[derive(Debug, Default)]
struct LiveEnds(Mutex<BTreeMap<usize, usize>>);

impl LiveEnds {
    fn ends(&self) -> MutexGuard<'_, BTreeMap<usize, usize>> {
        // The critical sections only do table operations, which
        // leave the count consistent even if another thread panicked.
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn add(&self, end: usize) {
        *self.ends().entry(end).or_insert(0) += 1;
    }

    fn remove(&self, end: usize) {
        let mut ends = self.ends();
        let count = ends.get_mut(&end);
        // Each view removes the end it added: a missing end
        // would reveal an out-of-sync registry (view created outside derivation).
        debug_assert!(count.is_some(), "end {end} missing from the registry");
        if let Some(count) = count {
            *count -= 1;
            if *count == 0 {
                ends.remove(&end);
            }
        }
    }

    /// End of the longest live view (0 without a view).
    fn max(&self) -> usize {
        self.ends().last_key_value().map_or(0, |(end, _)| *end)
    }
}

/// f32 rows (K/V or hidden of a prefill).
pub(crate) type SharedF32Rows = SharedRows<f32>;
/// bf16 rows stored as `u16` bits (K/V of a prefill stored in bf16).
pub(crate) type SharedBf16Rows = SharedRows<u16>;

/// Contract shared by durable views and temporary accesses. Separated from Metal
/// to test overflows and misalignments without a device.
fn check_layout<T: SharedElement>(
    address: usize,
    bytes: u64,
    offset: usize,
    len: usize,
) -> Result<()> {
    let end = offset
        .checked_add(len)
        .and_then(|end| end.checked_mul(std::mem::size_of::<T>()))
        .ok_or_else(|| InferError::Dimension("shared view overflows".to_string()))?;
    if end > isize::MAX as usize || u64::try_from(end).ok().is_none_or(|end| end > bytes) {
        return Err(InferError::Dimension(format!(
            "shared view {offset}+{len} elements outside the {bytes}-byte buffer"
        )));
    }
    if address == 0 {
        return Err(InferError::Metal(
            "shared view on a buffer without a CPU pointer".to_string(),
        ));
    }
    if !address.is_multiple_of(std::mem::align_of::<T>()) || address.checked_add(end).is_none() {
        return Err(InferError::Dimension(
            "misaligned shared view or overflowing address".to_string(),
        ));
    }
    Ok(())
}

fn check_view<T: SharedElement>(buffer: &BufferRef, offset: usize, len: usize) -> Result<()> {
    check_layout::<T>(buffer.contents().addr(), buffer.length(), offset, len)
}

impl<T: SharedElement> SharedRows<T> {
    /// Temporary borrow without registry, allocation or synchronization.
    ///
    /// # Safety
    /// The range is initialized and CPU-accessible; its GPU writes are
    /// complete. No write or purge targets it during the borrow.
    #[expect(unsafe_code, reason = "CPU borrow bounded by the buffer lifetime")]
    pub(crate) unsafe fn borrow(buffer: &BufferRef, offset: usize, len: usize) -> Result<&[T]> {
        check_view::<T>(buffer, offset, len)?;
        // SAFETY: size <= isize::MAX, alignment and bounds checked; Pod
        // guarantees the representations. The caller guarantees initialization,
        // accessibility and no writes during the lifetime of the slice.
        Ok(unsafe { std::slice::from_raw_parts(buffer.contents().cast::<T>().add(offset), len) })
    }

    /// Exclusive access limited to `write`, without creating a durable view.
    ///
    /// # Safety
    /// The range is initialized and CPU-accessible. No other CPU
    /// or GPU access, no live view and no purge targets it during `write`.
    #[expect(unsafe_code, reason = "exclusive CPU borrow limited to the callback")]
    pub(crate) unsafe fn with_mut_slice<R>(
        buffer: &BufferRef,
        offset: usize,
        len: usize,
        write: impl FnOnce(&mut [T]) -> R,
    ) -> Result<R> {
        check_view::<T>(buffer, offset, len)?;
        // SAFETY: same bounds, alignment and Pod types as `borrow`; the
        // caller contract guarantees exclusivity and initialization. The
        // callback cannot return a reference to this slice.
        let slice = unsafe {
            std::slice::from_raw_parts_mut(buffer.contents().cast::<T>().add(offset), len)
        };
        Ok(write(slice))
    }

    /// First view of `buffer[offset..offset + len]` (in `T` elements): creates
    /// the liveness registry of the allocation.
    ///
    /// # Safety
    ///
    /// - `buffer[offset..offset + len]` is initialized and its GPU writes
    ///   are complete.
    /// - No other view of `buffer` comes from `new`: the following ones
    ///   derive from this one (clone, truncation, [`Self::extended`]); otherwise
    ///   two registries would ignore each other. Only exception: a buffer that
    ///   nothing writes to anymore.
    /// - Afterwards, no write, GPU or CPU, targets an element covered by
    ///   a live view of the allocation (GPU reads, arena seeding,
    ///   stay allowed): the view exposes its contents as `&[T]`. Only the
    ///   holder of a revalidated [`InPlaceClaim`] ([`InPlaceClaim::try_after`])
    ///   writes, and only beyond the longest live view.
    ///
    /// # Errors
    ///
    /// Returns an error if the range exceeds the buffer or if the buffer has
    /// no CPU pointer (private storage), or if the alignment is invalid.
    #[expect(
        unsafe_code,
        reason = "buffer immutability contract deferred to the caller"
    )]
    pub(crate) unsafe fn new(buffer: metal::Buffer, offset: usize, len: usize) -> Result<Self> {
        check_view::<T>(&buffer, offset, len)?;
        let live = Arc::new(LiveEnds::default());
        live.add(offset + len);
        Ok(Self {
            buffer,
            offset,
            len,
            live,
            element: std::marker::PhantomData,
        })
    }

    /// View `[offset, offset + len)` of the same buffer, derived from `self` (same
    /// registry): publishes the elements `[self.end(), offset + len)` written
    /// in place under `claim`. `claim` must have been taken after `self`
    /// ([`InPlaceClaim::try_after`]): the revalidation then established
    /// that no live view covered these elements.
    ///
    /// # Safety
    ///
    /// The elements `[self.end(), offset + len)` were written by the
    /// holder of `claim` and its GPU writes are complete; nothing writes
    /// them afterwards (contract of [`Self::new`]).
    ///
    /// # Errors
    ///
    /// Returns an error if `claim` does not cover this allocation after
    /// `self`, if the view shortens `self` or if it exceeds the buffer.
    #[expect(unsafe_code, reason = "publication of rows written under claim")]
    pub(crate) unsafe fn extended(&self, claim: &InPlaceClaim, len: usize) -> Result<Self> {
        if claim.start_of(self.allocation_id()) != Some(self.end()) || len < self.len {
            return Err(InferError::Metal(format!(
                "view extended to {len} outside the claim taken after {}",
                self.end()
            )));
        }
        check_view::<T>(&self.buffer, self.offset, len)?;
        self.live.add(self.offset + len);
        Ok(Self {
            buffer: self.buffer.clone(),
            offset: self.offset,
            len,
            live: Arc::clone(&self.live),
            element: std::marker::PhantomData,
        })
    }

    #[expect(
        unsafe_code,
        reason = "in-place CPU read of a frozen StorageModeShared MTLBuffer"
    )]
    pub(crate) fn as_slice(&self) -> &[T] {
        // SAFETY: `new` checked that `offset + len` elements fit in the
        // shared buffer, with a size <= isize::MAX and a non-null pointer
        // aligned for `T` (sealed Pod). While `self` lives, its end counts in the registry:
        // no writer, revalidated under claim, touches this range (contract
        // `# Safety` of `new`), and views only give read access.
        unsafe {
            std::slice::from_raw_parts(
                self.buffer.contents().cast::<T>().add(self.offset),
                self.len,
            )
        }
    }

    /// Source buffer, to be bound read-only (GPU copy into the arena).
    pub(crate) fn buffer(&self) -> &BufferRef {
        &self.buffer
    }

    /// Identity of the allocation, shared by all its views (truncations and
    /// clones included): memory accounting keeps only one. It is
    /// the address of the `MTLBuffer` object, not `contents()`: a private buffer
    /// has no CPU pointer, whereas the object, retained by each view, stays
    /// at the same address as long as a view lives.
    pub(crate) fn allocation_id(&self) -> usize {
        allocation_identity(&self.buffer)
    }

    /// Whole size of the allocation in bytes, which a truncated view keeps alive.
    pub(crate) fn allocation_bytes(&self) -> usize {
        usize::try_from(self.buffer.length()).unwrap_or(usize::MAX)
    }

    pub(crate) fn byte_offset(&self) -> u64 {
        // Bounded by `buffer.length()` at construction.
        (self.offset * std::mem::size_of::<T>()) as u64
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// End of the view in the buffer, in elements.
    fn end(&self) -> usize {
        self.offset + self.len
    }

    /// View from the start of the buffer that no live view exceeds: the
    /// elements beyond `len` may be written. Without a claim, this is
    /// only a hint (another view may appear in the meantime); only
    /// [`InPlaceClaim::try_after`] revalidates it before writing.
    pub(crate) fn is_whole(&self) -> bool {
        self.offset == 0 && self.live.max() == self.len
    }

    /// Shortens the view; the buffer stays allocated as long as a view holds it.
    /// Elements that no view covers anymore become writable again.
    pub(crate) fn truncate(&mut self, len: usize) {
        if len < self.len {
            self.live.add(self.offset + len);
            self.live.remove(self.end());
            self.len = len;
        }
    }
}

impl<T: SharedElement> Clone for SharedRows<T> {
    fn clone(&self) -> Self {
        self.live.add(self.offset + self.len);
        Self {
            buffer: self.buffer.clone(),
            offset: self.offset,
            len: self.len,
            live: Arc::clone(&self.live),
            element: std::marker::PhantomData,
        }
    }
}

impl<T: SharedElement> Drop for SharedRows<T> {
    fn drop(&mut self) {
        self.live.remove(self.offset + self.len);
    }
}

/// Stable identity of a Metal allocation: the address of the `MTLBuffer` object.
/// Every view and claim retains the object, so two live allocations
/// never share this address, even in private storage (without
/// `contents()`).
pub(crate) fn allocation_identity(buffer: &BufferRef) -> usize {
    buffer.as_ptr().addr()
}

/// K/V allocations whose reserve is being written (in-place
/// extension of a prefill, decode arena that adopted the buffer), across all
/// executors.
static IN_PLACE_ALLOCATIONS: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Exclusive right to write the K and V reserve, released on drop. The holder
/// guarantees that no GPU command writes there anymore when it releases it. It
/// retains the buffers: their identities ([`allocation_identity`]) cannot
/// be reused by another allocation while the claim lives.
#[derive(Debug)]
pub(crate) struct InPlaceClaim {
    ids: [usize; 2],
    /// End, in elements, of the view after which each allocation was
    /// reserved.
    starts: [usize; 2],
    _buffers: [Buffer; 2],
}

impl InPlaceClaim {
    /// Raw reserve, without revalidation: reserved for [`Self::try_after`].
    fn try_new(buffers: [&BufferRef; 2], starts: [usize; 2]) -> Option<Self> {
        let ids = buffers.map(allocation_identity);
        let mut claimed = IN_PLACE_ALLOCATIONS.lock().ok()?;
        if ids.iter().any(|id| claimed.contains(id)) {
            return None;
        }
        claimed.extend(ids);
        Some(Self {
            ids,
            starts,
            _buffers: buffers.map(ToOwned::to_owned),
        })
    }

    /// Right to write K and V beyond their views `views` (K then V). The
    /// claim is taken **before** checking that no live view exceeds
    /// them: under the claim, no longer view can appear (only
    /// [`SharedRows::extended`], which requires it, creates one). Checking first
    /// let another writer extend and publish between the check
    /// and the claim, then be overwritten. `None`: the reserve is held or
    /// covered by a live view, the caller copies.
    pub(crate) fn try_after<T: SharedElement>(views: [&SharedRows<T>; 2]) -> Option<Self> {
        let claim = Self::try_new(views.map(SharedRows::buffer), views.map(SharedRows::end))?;
        views.iter().all(|view| view.is_whole()).then_some(claim)
    }

    /// End of the view after which allocation `id` was reserved.
    fn start_of(&self, id: usize) -> Option<usize> {
        self.ids
            .iter()
            .position(|claimed| *claimed == id)
            .map(|index| self.starts[index])
    }
}

impl Drop for InPlaceClaim {
    fn drop(&mut self) {
        if let Ok(mut claimed) = IN_PLACE_ALLOCATIONS.lock() {
            claimed.retain(|id| !self.ids.contains(id));
        }
    }
}

/// Block of K or V rows (arena seed, prefix of an extension):
/// CPU slice, or view of a shared GPU buffer copied on the GPU, in f32 or in
/// bits bf16.
#[derive(Clone, Copy, Debug)]
pub(crate) enum KvSegment<'a> {
    Cpu(&'a [f32]),
    CpuBf16(&'a [u16]),
    Shared(&'a SharedF32Rows),
    SharedBf16(&'a SharedBf16Rows),
}

impl<'a> KvSegment<'a> {
    /// Values in f32: borrowed, or widened (exact) from bf16.
    pub(crate) fn as_f32(&self) -> std::borrow::Cow<'a, [f32]> {
        let bf16 = match *self {
            Self::Cpu(data) => return std::borrow::Cow::Borrowed(data),
            Self::Shared(rows) => return std::borrow::Cow::Borrowed(rows.as_slice()),
            Self::CpuBf16(data) => data,
            Self::SharedBf16(rows) => rows.as_slice(),
        };
        std::borrow::Cow::Owned(
            bf16.iter()
                .map(|&bits| f32::from_bits(u32::from(bits) << 16))
                .collect(),
        )
    }

    /// Number of elements, without reading the data.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Cpu(data) => data.len(),
            Self::CpuBf16(data) => data.len(),
            Self::Shared(rows) => rows.len(),
            Self::SharedBf16(rows) => rows.len(),
        }
    }

    /// Source shared buffer, start byte and element, for a GPU copy.
    pub(crate) fn shared(&self) -> Option<(&'a metal::BufferRef, u64, GpuElement)> {
        match *self {
            Self::Shared(rows) => Some((rows.buffer(), rows.byte_offset(), GpuElement::F32)),
            Self::SharedBf16(rows) => Some((rows.buffer(), rows.byte_offset(), GpuElement::Bf16)),
            Self::Cpu(_) | Self::CpuBf16(_) => None,
        }
    }
}

/// K, V `[rows, kv_dim]` or final hidden `[rows, hidden]` returned by the resident
/// prefill: view of the GPU buffer it alone wrote, or a copy read back (extension
/// of K/V whose buffer also carries the prefix, last row only). The K/V
/// of a prefill stored in bf16 arrives as `u16` bits; the hidden stays f32.
#[derive(Clone, Debug)]
pub(crate) enum PrefillKvRows {
    Owned(Vec<f32>),
    OwnedBf16(Vec<u16>),
    Shared(SharedF32Rows),
    SharedBf16(SharedBf16Rows),
}

impl PrefillKvRows {
    /// Number of elements, without reading the data.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Owned(data) => data.len(),
            Self::OwnedBf16(data) => data.len(),
            Self::Shared(rows) => rows.len(),
            Self::SharedBf16(rows) => rows.len(),
        }
    }

    /// Typed segment, shared view included (prefix of an extension).
    #[cfg(test)]
    pub(crate) fn segment(&self) -> KvSegment<'_> {
        match self {
            Self::Owned(data) => KvSegment::Cpu(data),
            Self::OwnedBf16(data) => KvSegment::CpuBf16(data),
            Self::Shared(rows) => KvSegment::Shared(rows),
            Self::SharedBf16(rows) => KvSegment::SharedBf16(rows),
        }
    }

    /// Tensor `[len / cols, cols]`; a shared view is copied.
    pub(crate) fn into_tensor(self, cols: usize) -> Result<Tensor> {
        let data = match self {
            Self::Owned(data) => data,
            Self::Shared(rows) => rows.as_slice().to_vec(),
            Self::OwnedBf16(_) | Self::SharedBf16(_) => {
                return Err(InferError::Dimension(
                    "bf16 prefill rows as an f32 tensor".to_string(),
                ))
            }
        };
        Tensor::from_vec(vec![data.len() / cols.max(1), cols], data)
    }
}

#[cfg(test)]
impl MetalExecutor {
    /// Shared view of a copy of `data`, like the hidden of a prefill.
    #[expect(unsafe_code, reason = "fresh buffer owned by the test")]
    pub(crate) fn shared_f32_rows_for_test(&self, data: &[f32]) -> Result<SharedF32Rows> {
        let buffer = self.uncached_f32_buffer(data.len(), "test_shared_rows")?;
        write_f32_buffer(&buffer, data)?;
        // SAFETY: fresh buffer, outside scratch, that nothing writes afterwards.
        unsafe { SharedF32Rows::new(buffer, 0, data.len()) }
    }
}

#[cfg(test)]
mod identity_tests {
    use super::*;

    #[test]
    #[ignore = "requires a Metal device"]
    #[expect(unsafe_code, reason = "fresh buffers owned by the test")]
    fn views_share_identity_and_allocations_do_not() -> Result<()> {
        let Some(device) = crate::test_support::require_metal_device() else {
            return Ok(());
        };
        let first = device.new_buffer(64, MTLResourceOptions::StorageModeShared);
        let second = device.new_buffer(64, MTLResourceOptions::StorageModeShared);
        // SAFETY: fresh buffers (zeroed by Metal) that nothing writes afterwards.
        let (whole, other) = unsafe {
            (
                SharedF32Rows::new(first.clone(), 0, 16)?,
                SharedF32Rows::new(second, 0, 16)?,
            )
        };
        // SAFETY: same fresh buffer, offset view, read-only.
        let shifted = unsafe { SharedF32Rows::new(first.clone(), 4, 8)? };
        let mut truncated = whole.clone();
        truncated.truncate(3);
        assert_eq!(whole.allocation_id(), truncated.allocation_id());
        assert_eq!(whole.allocation_id(), shifted.allocation_id());
        assert_eq!(whole.allocation_id(), allocation_identity(&first));
        assert_ne!(whole.allocation_id(), other.allocation_id());
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal device"]
    fn private_buffers_have_distinct_identities_and_exclusive_claims() {
        let Some(device) = crate::test_support::require_metal_device() else {
            return;
        };
        let new = || device.new_buffer(64, MTLResourceOptions::StorageModePrivate);
        let (key, value, other) = (new(), new(), new());
        // `contents()` of a private buffer is not a guaranteed identity
        // (null for a sparse buffer): only the object address counts.
        let ids = [&key, &value, &other].map(|buffer| allocation_identity(buffer));
        assert!(ids.iter().all(|id| *id != 0));
        assert!(ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2]);
        let claim = InPlaceClaim::try_new([&key, &value], [0, 0]);
        assert!(claim.is_some());
        assert!(InPlaceClaim::try_new([&other, &value], [0, 0]).is_none());
        assert!(InPlaceClaim::try_new([&other, &new()], [0, 0]).is_some());
    }

    /// The registry tracks clones, truncations, extensions and drops: a
    /// longer live view forbids writing beyond a shorter view
    /// (revalidation under claim), and its death allows it again.
    #[test]
    #[ignore = "requires a Metal device"]
    #[expect(unsafe_code, reason = "fresh buffers owned by the test")]
    fn liveness_registry_gates_writes_beyond_live_views() -> Result<()> {
        let Some(device) = crate::test_support::require_metal_device() else {
            return Ok(());
        };
        // 16 f32 per buffer.
        let new = || device.new_buffer(64, MTLResourceOptions::StorageModeShared);
        let (key, value) = (new(), new());
        // SAFETY: fresh buffers (zeroed by Metal); only the rows
        // beyond the views are reserved, and nothing writes them here.
        let (k, v) = unsafe {
            (
                SharedF32Rows::new(key.clone(), 0, 4)?,
                SharedF32Rows::new(value.clone(), 0, 4)?,
            )
        };
        let k2 = k.clone();
        assert!(k.is_whole() && k2.is_whole(), "clone with the same end");
        let mut short = k.clone();
        short.truncate(2);
        assert!(!short.is_whole(), "longer view alive");

        let claim = InPlaceClaim::try_after([&k, &v]).expect("invariant: reserve is free");
        assert!(
            InPlaceClaim::try_after([&k, &v]).is_none(),
            "claim exclusif"
        );
        // SAFETY: nothing writes the reserve; only the ends matter here.
        let (long, long_v) = unsafe { (k.extended(&claim, 8)?, v.extended(&claim, 8)?) };
        // The claim only publishes after the views it was taken for.
        // SAFETY: calls refused before any view is created.
        unsafe {
            assert!(short.extended(&claim, 8).is_err(), "shorter view");
            assert!(long.extended(&claim, 12).is_err(), "view already extended");
            assert!(k.extended(&claim, 17).is_err(), "outside the buffer");
        }
        drop(claim);
        assert!(long.is_whole() && !k.is_whole() && !k2.is_whole());
        // Race: `k` was whole before the extension; the revalidation
        // under claim refuses and releases the reserve.
        assert!(InPlaceClaim::try_after([&k, &v]).is_none());
        drop((long, long_v));
        assert!(k.is_whole(), "longer view dead");
        assert!(
            InPlaceClaim::try_after([&k, &v]).is_some(),
            "reserve released"
        );
        // Rollback: the only remaining view, truncated, becomes whole.
        drop((k, k2));
        assert!(short.is_whole());
        Ok(())
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    #[test]
    fn refuses_invalid_sizes_and_alignment() {
        assert!(check_layout::<f32>(16, 16, 0, 5).is_err());
        assert!(check_layout::<u16>(16, 3, 0, 2).is_err());
        assert!(check_layout::<u32>(16, u64::MAX, usize::MAX, 1).is_err());
        assert!(check_layout::<u32>(16, u64::MAX, 0, usize::MAX / 4 + 1).is_err());
        assert!(check_layout::<u8>(16, u64::MAX, 0, isize::MAX as usize + 1).is_err());
        assert!(check_layout::<u8>(usize::MAX, 1, 0, 1).is_err());
        for address in [0, 1, 2, 3] {
            assert!(check_layout::<f32>(address, 16, 0, 4).is_err());
            assert!(check_layout::<u32>(address, 16, 0, 0).is_err());
        }
        assert!(check_layout::<u16>(1, 2, 0, 1).is_err());
    }

    #[test]
    fn accepts_exact_bounds_offsets_and_empty_views() -> Result<()> {
        check_layout::<f32>(16, 16, 1, 3)?;
        check_layout::<u32>(16, 16, 4, 0)?;
        check_layout::<u16>(2, 6, 1, 2)?;
        check_layout::<u8>(1, 3, 1, 2)?;
        check_layout::<f32>(16, 0, 0, 0)?;
        assert!(check_layout::<f32>(16, 16, 5, 0).is_err());
        Ok(())
    }
}
