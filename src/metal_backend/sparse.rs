//! K/V in Metal 4 "sparse placement" buffers: a virtual private buffer,
//! sized to the maximum context, where only the tiles mapped onto a
//! placement heap occupy memory.
//!
//! Foundation only (A1): nothing is wired to the prefill or the
//! decode yet, and `SARAGOSSA_RUST_KV_SPARSE` is read by nobody.
//!
//! # Synchronization
//!
//! Mappings go through an `MTL4CommandQueue` owned by the pool. Each batch
//! of operations is followed by a monotonic signal of an `MTLSharedEvent`, then
//! by a bounded CPU wait (`waitUntilSignaledValue:timeoutMS:`): a
//! command submitted afterwards on a classic queue therefore sees the mapping. The
//! mapping changes are serialized by the pool lock.
//!
//! An unmap requires a proof of end of use ([`UseProof`]): an
//! `(MTLSharedEvent, value)` that the caller signaled on its classic queue
//! after the last commands that read or write the removed tiles.
//! Order: wait for the proof, unmap, MTL4 confirmation, recycling. Any
//! failure (missing proof, timeout, missing confirmation) leaves the tiles
//! out of the free list: a tile that may still be read never serves another
//! buffer. A proof that expires poisons the buffer: the drop leaks it
//! instead of trusting an older proof.
//!
//! **Every submission that binds the buffer is followed by a
//! [`SparseKvBuffer::record_use`]** with a proof signaled after it: the
//! drop recycles on the last known proof, and would wrongly recycle
//! tiles that an undeclared command still reads.
//!
//! # Contracts for the wiring (A2)
//!
//! - **Snapshots.** A view (rows `0..n`) follows the liveness contract of
//!   [`super::shared_rows::SharedRows`]: nothing is ever written under a live view. An
//!   extension only writes in place beyond all the live views of the
//!   buffer; otherwise it copies.
//! - **Mapping before writing.** [`SparseKvBuffer::ensure_rows`] precedes
//!   every submission that writes, speculative margin included (MTP/DFlash
//!   verification rows), and not only the prefill: the virtual
//!   capacity does not guarantee that a row is mapped.
//! - **CPU writes.** The paths that write the K/V through `contents()`
//!   (CPU segments copied in `prefill/resident.rs`, bf16 append of
//!   `decode_resident/attention.rs`) are excluded from sparse eligibility; the
//!   only CPU access goes through [`super::transfer`].
//! - **Recycled data.** A recycled tile is not zeroed: every
//!   row is written before being read.
//! - **Residency.** [`SparseKvBuffer::use_heaps`] is called on each compute
//!   encoder that binds the buffer. The choice against a residency set (which would also cover
//!   the blits) is settled in A2, backed by measurements.
//! - **Memory.** Recycling a tile does not return RAM while its heap lives:
//!   only destroying an empty heap returns it.

use super::*;
use crate::memory_guard::{MemoryGuard, MemoryReservation};
use metal::foreign_types::ForeignType;
use metal::objc::runtime::{Object, Sel, BOOL, YES};
use metal::objc::{Message, MessageArguments};
use metal::{DeviceRef, Heap, HeapRef, MTLHeapType, MTLStorageMode, NSRange, SharedEvent};
use std::sync::Arc;

/// Size of a placement heap: 256 MiB, i.e. 4096 tiles of 64 KiB. Large enough
/// to amortize heap creation, small enough that
/// destroying an empty heap returns RAM in moderate steps. No tuning
/// flag before the A2 telemetry.
const HEAP_BYTES: u64 = 256 << 20;
/// `MTLSparsePageSize64`: 64 KiB tiles, measured by the probe on M5 Max.
const SPARSE_PAGE_SIZE_64: i64 = 102;
/// `MTLSparseTextureMappingModeMap` / `Unmap`.
const MAPPING_MODE_MAP: NSUInteger = 0;
const MAPPING_MODE_UNMAP: NSUInteger = 1;
/// Bounded CPU wait for a mapping or a proof of end of use. A measured mapping
/// takes 1.65 ms per GiB: 5 s is only exceeded on a stuck GPU.
const WAIT_TIMEOUT_MS: u64 = 5_000;

/// `MTL4UpdateSparseBufferMappingOperation` (MTL4CommandQueue.h, macOS 26.0).
#[repr(C)]
struct MappingOperation {
    mode: NSUInteger,
    /// Range of the buffer, in tiles.
    buffer_range: NSRange,
    /// First tile of the heap, ignored for an unmap.
    heap_offset: NSUInteger,
}

/// Does `object` respond to `selector` (`respondsToSelector:` of `NSObject`)?
#[expect(unsafe_code, reason = "respondsToSelector: through the ObjC runtime")]
fn responds(object: *mut Object, selector: Sel) -> bool {
    if object.is_null() {
        return false;
    }
    // SAFETY: `object` is a live non-null ObjC object (caller
    // contract); `respondsToSelector:` takes a `SEL` and returns a `BOOL`.
    let answer = unsafe {
        (*object).send_message::<_, BOOL>(Sel::register("respondsToSelector:"), (selector,))
    };
    answer.is_ok_and(|answer| answer == YES)
}

/// Sends `selector` to `object` if it responds (tested on every call).
///
/// # Safety
///
/// `object` is null or a live ObjC object, and `A`, `R` match
/// exactly the arguments and the return of `selector`.
#[expect(unsafe_code, reason = "ObjC send typed by the caller")]
unsafe fn send<A: MessageArguments, R: std::any::Any>(
    object: *mut Object,
    selector: &str,
    args: A,
) -> Result<R> {
    let sel = Sel::register(selector);
    if !responds(object, sel) {
        return Err(InferError::Metal(format!(
            "Metal selector {selector} unavailable"
        )));
    }
    // SAFETY: live non-null object (checked by `responds`); signature
    // guaranteed by the caller.
    unsafe { (*object).send_message(sel, args) }
        .map_err(|error| InferError::Metal(format!("{selector} : {error:?}")))
}

/// Tile size in bytes if `device` can create sparse placement
/// buffers (`supportsPlacementSparse`, annotated macOS 26.4) and a Metal 4 queue;
/// `None` otherwise. Each selector is tested before being called.
#[expect(unsafe_code, reason = "Metal 4 selectors absent from metal-rs 0.29")]
pub(crate) fn supports(device: &DeviceRef) -> Option<u64> {
    let raw = device.as_ptr().cast::<Object>();
    let creates = [
        "newBufferWithLength:options:placementSparsePageSize:",
        "newMTL4CommandQueue",
    ]
    .into_iter()
    .all(|selector| responds(raw, Sel::register(selector)));
    // SAFETY: `raw` is the live `id<MTLDevice>` of `device`; read-only
    // `BOOL` property.
    let supported = unsafe { send::<_, BOOL>(raw, "supportsPlacementSparse", ()) };
    if !creates || !supported.is_ok_and(|supported| supported == YES) {
        return None;
    }
    // SAFETY: same; `MTLSparsePageSize` is an `NSInteger`, the return an
    // `NSUInteger`.
    let tile = unsafe {
        send::<_, NSUInteger>(
            raw,
            "sparseTileSizeInBytesForSparsePageSize:",
            (SPARSE_PAGE_SIZE_64,),
        )
    }
    .ok()?;
    // The heap must hold a whole number of tiles.
    (tile > 0 && HEAP_BYTES.is_multiple_of(tile)).then_some(tile)
}

/// Waits at most `timeout_ms` for `event` to reach `value`.
#[expect(
    unsafe_code,
    reason = "waitUntilSignaledValue: absent de metal-rs 0.29"
)]
fn wait_signaled(event: &SharedEvent, value: u64, timeout_ms: u64) -> bool {
    // SAFETY: `id<MTLSharedEvent>` live; arguments `uint64_t`, return
    // `BOOL` (macOS 12).
    let reached = unsafe {
        send::<_, BOOL>(
            event.as_ptr().cast::<Object>(),
            "waitUntilSignaledValue:timeoutMS:",
            (value, timeout_ms),
        )
    };
    match reached {
        Ok(reached) => reached == YES,
        // Selector absent: no wait, only the current state.
        Err(_) => event.signaled_value() >= value,
    }
}

/// Owned `id<MTL4CommandQueue>` (+1 from `newMTL4CommandQueue`).
struct Mtl4Queue(*mut Object);

// SAFETY: a Metal queue is usable from any thread, and the
// pool also serializes all its calls behind its lock.
#[expect(
    unsafe_code,
    reason = "raw Metal 4 queue, thread-safe on the Metal side"
)]
unsafe impl Send for Mtl4Queue {}

impl Mtl4Queue {
    #[expect(unsafe_code, reason = "newMTL4CommandQueue absent de metal-rs 0.29")]
    fn new(device: &DeviceRef) -> Result<Self> {
        // SAFETY: live device; the return is a +1 object (or nil) of which
        // `Self` takes ownership.
        let queue = Self(unsafe {
            send::<_, *mut Object>(device.as_ptr().cast::<Object>(), "newMTL4CommandQueue", ())?
        });
        let usable = [
            "updateBufferMappings:heap:operations:count:",
            "signalEvent:value:",
        ]
        .into_iter()
        .all(|selector| responds(queue.0, Sel::register(selector)));
        if usable {
            Ok(queue)
        } else {
            Err(InferError::Metal(
                "Metal 4 queue without sparse mapping".to_string(),
            ))
        }
    }

    #[expect(unsafe_code, reason = "updateBufferMappings: absent de metal-rs 0.29")]
    fn update(
        &self,
        buffer: &BufferRef,
        heap: Option<&HeapRef>,
        ops: &[MappingOperation],
    ) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let heap = heap.map_or(std::ptr::null_mut(), |heap| heap.as_ptr().cast::<Object>());
        // SAFETY: live queue; live sparse placement buffer; live placement
        // heap, or nil for unmaps only (allowed by the
        // header); `ops` is a C array of `ops.len()` structures with the
        // layout of the header, read during the call only.
        unsafe {
            send::<_, ()>(
                self.0,
                "updateBufferMappings:heap:operations:count:",
                (
                    buffer.as_ptr().cast::<Object>(),
                    heap,
                    ops.as_ptr(),
                    ops.len() as NSUInteger,
                ),
            )
        }
    }

    #[expect(unsafe_code, reason = "signalEvent:value: de MTL4CommandQueue")]
    fn signal(&self, event: &SharedEvent, value: u64) -> Result<()> {
        // SAFETY: live queue and event; `(id<MTLEvent>, uint64_t)`.
        unsafe {
            send::<_, ()>(
                self.0,
                "signalEvent:value:",
                (event.as_ptr().cast::<Object>(), value),
            )
        }
    }
}

impl Drop for Mtl4Queue {
    #[expect(unsafe_code, reason = "release of the owned Metal 4 queue")]
    fn drop(&mut self) {
        // SAFETY: returns the single +1 reference taken at creation (null: nothing).
        drop(unsafe { send::<_, ()>(self.0, "release", ()) });
    }
}

#[expect(unsafe_code, reason = "heap placement compatible sparse")]
fn new_placement_heap(device: &DeviceRef, bytes: u64) -> Result<Heap> {
    let descriptor = metal::HeapDescriptor::new();
    descriptor.set_size(bytes);
    descriptor.set_storage_mode(MTLStorageMode::Private);
    descriptor.set_heap_type(MTLHeapType::Placement);
    let raw_descriptor = descriptor.as_ptr().cast::<Object>();
    // SAFETY: live descriptor; argument `MTLSparsePageSize` (`NSInteger`).
    unsafe {
        send::<_, ()>(
            raw_descriptor,
            "setMaxCompatiblePlacementSparsePageSize:",
            (SPARSE_PAGE_SIZE_64,),
        )?;
    }
    // SAFETY: live device and descriptor; +1 or nil return, checked before
    // taking ownership.
    let raw = unsafe {
        send::<_, *mut Object>(
            device.as_ptr().cast::<Object>(),
            "newHeapWithDescriptor:",
            (raw_descriptor,),
        )?
    };
    if raw.is_null() {
        return Err(InferError::Metal(format!(
            "placement heap of {bytes} bytes refused"
        )));
    }
    // SAFETY: `raw` is a non-null +1 `id<MTLHeap>` of which `Heap` takes
    // ownership.
    let heap = unsafe { Heap::from_ptr(raw.cast()) };
    // The live K/V must never be purged under memory pressure.
    heap.set_purgeable_state(MTLPurgeableState::NonVolatile);
    Ok(heap)
}

#[expect(
    unsafe_code,
    reason = "newBufferWithLength:options:placementSparsePageSize:"
)]
fn new_sparse_buffer(device: &DeviceRef, bytes: u64) -> Result<Buffer> {
    // SAFETY: live device that responds to the selector (checked by `supports`,
    // a precondition of the pool); +1 or nil return, checked before taking
    // ownership. Private storage is mandatory for a sparse buffer.
    let raw = unsafe {
        send::<_, *mut Object>(
            device.as_ptr().cast::<Object>(),
            "newBufferWithLength:options:placementSparsePageSize:",
            (
                bytes,
                MTLResourceOptions::StorageModePrivate,
                SPARSE_PAGE_SIZE_64,
            ),
        )?
    };
    if raw.is_null() {
        return Err(InferError::Metal(format!(
            "sparse buffer of {bytes} bytes refused"
        )));
    }
    // SAFETY: `raw` is a non-null +1 `id<MTLBuffer>`.
    Ok(unsafe { Buffer::from_ptr(raw.cast()) })
}

/// `newBufferWithLength:options:` with a nil test: metal-rs 0.29 otherwise builds
/// a non-null wrapper on a nil return.
///
/// # Errors
///
/// Returns an error if Metal refuses the buffer.
#[expect(
    unsafe_code,
    reason = "retour nullable de newBufferWithLength:options:"
)]
pub(crate) fn checked_buffer(
    device: &DeviceRef,
    bytes: u64,
    options: MTLResourceOptions,
) -> Result<Buffer> {
    #[cfg(test)]
    let _allocation = crate::chrome_trace::warm::Phase::new("allocation", "new Metal buffer");
    // SAFETY: live device; `(NSUInteger, MTLResourceOptions)`, +1 return
    // or nil, checked before taking ownership.
    let raw = unsafe {
        send::<_, *mut Object>(
            device.as_ptr().cast::<Object>(),
            "newBufferWithLength:options:",
            (bytes, options),
        )?
    };
    if raw.is_null() {
        return Err(InferError::Metal(format!(
            "Metal buffer of {} refused: insufficient GPU memory; use stronger quantization \
             or a shorter context",
            crate::memory_guard::human_bytes(bytes)
        )));
    }
    // SAFETY: `raw` is a non-null +1 `id<MTLBuffer>`.
    Ok(unsafe { Buffer::from_ptr(raw.cast()) })
}

/// `newSharedEvent` with a nil test (same reason as [`checked_buffer`]).
#[expect(unsafe_code, reason = "retour nullable de newSharedEvent")]
fn new_shared_event(device: &DeviceRef) -> Result<SharedEvent> {
    // SAFETY: live device; +1 or nil return, checked before taking
    // ownership.
    let raw =
        unsafe { send::<_, *mut Object>(device.as_ptr().cast::<Object>(), "newSharedEvent", ())? };
    if raw.is_null() {
        return Err(InferError::Metal("shared event refused".to_string()));
    }
    // SAFETY: `raw` is a non-null +1 `id<MTLSharedEvent>`.
    Ok(unsafe { SharedEvent::from_ptr(raw.cast()) })
}

/// Tile `index` of the heap stored at `slot` in the registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tile {
    slot: usize,
    index: u32,
}

#[derive(Debug)]
struct HeapSlot<H> {
    heap: H,
    /// Free tiles, sorted in descending order: `pop` returns the lowest,
    /// which keeps ranges contiguous (a single mapping op per range).
    free: Vec<u32>,
    /// Tiles ready for a buffer or lost (never recycled).
    used: u32,
    /// Lost tiles: the heap must never be freed.
    leaked: u32,
}

/// Tile registry, with no Metal call (testable without a GPU). `H` is the heap.
#[derive(Debug)]
struct Ledger<H> {
    slots: Vec<Option<HeapSlot<H>>>,
    tiles_per_heap: u32,
    leaked_tiles: u64,
}

impl<H> Ledger<H> {
    fn new(tiles_per_heap: u32) -> Self {
        Self {
            slots: Vec::new(),
            tiles_per_heap,
            leaked_tiles: 0,
        }
    }

    fn heaps(&self) -> impl Iterator<Item = &HeapSlot<H>> {
        self.slots.iter().flatten()
    }

    fn add_heap(&mut self, heap: H) {
        let slot = HeapSlot {
            heap,
            free: (0..self.tiles_per_heap).rev().collect(),
            used: 0,
            leaked: 0,
        };
        match self.slots.iter().position(Option::is_none) {
            Some(index) => self.slots[index] = Some(slot),
            None => self.slots.push(Some(slot)),
        }
    }

    /// Takes up to `count` free tiles, oldest heaps first.
    fn take(&mut self, count: usize, into: &mut Vec<Tile>) {
        for (slot, heap) in self.slots.iter_mut().enumerate() {
            let Some(heap) = heap else { continue };
            while into.len() < count {
                let Some(index) = heap.free.pop() else { break };
                heap.used += 1;
                into.push(Tile { slot, index });
            }
        }
    }

    fn recycle(&mut self, tiles: &[Tile]) {
        for tile in tiles {
            if let Some(Some(heap)) = self.slots.get_mut(tile.slot) {
                heap.free.push(tile.index);
                heap.used = heap.used.saturating_sub(1);
            }
        }
        for heap in self.slots.iter_mut().flatten() {
            heap.free.sort_unstable_by(|a, b| b.cmp(a));
        }
    }

    /// The tiles stay counted as used forever: their heap
    /// is never destroyed.
    fn leak(&mut self, tiles: &[Tile]) {
        self.leaked_tiles += tiles.len() as u64;
        for tile in tiles {
            if let Some(Some(heap)) = self.slots.get_mut(tile.slot) {
                heap.leaked += 1;
            }
        }
    }

    /// Removes the heaps that carry at least one lost tile, so that the
    /// holder keeps them forever.
    fn take_leaked_heaps(&mut self) -> Vec<H> {
        self.slots
            .iter_mut()
            .filter(|slot| slot.as_ref().is_some_and(|heap| heap.leaked > 0))
            .filter_map(|slot| slot.take().map(|heap| heap.heap))
            .collect()
    }

    fn free_tiles(&self) -> u64 {
        self.heaps().map(|heap| heap.free.len() as u64).sum()
    }

    fn used_tiles(&self) -> u64 {
        self.heaps().map(|heap| u64::from(heap.used)).sum()
    }

    /// Removes the fully free heaps as long as the free capacity exceeds
    /// one heap: a single free heap stays for the next growth.
    fn drain_empty_heaps(&mut self) -> Vec<H> {
        let mut drained = Vec::new();
        while self.free_tiles() > u64::from(self.tiles_per_heap) {
            let Some(slot) = self
                .slots
                .iter()
                .rposition(|slot| slot.as_ref().is_some_and(|heap| heap.used == 0))
            else {
                break;
            };
            if let Some(heap) = self.slots[slot].take() {
                drained.push(heap.heap);
            }
        }
        drained
    }
}

/// Pool counters (bytes unless noted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SparseKvStats {
    pub(crate) tile_bytes: u64,
    /// Virtual capacity of the live (or lost) buffers: no RAM.
    pub(crate) virtual_bytes: u64,
    /// Tiles mapped by buffers, lost ones included.
    pub(crate) mapped_tiles: u64,
    /// Capacity of the held heaps: what RAM pays for.
    pub(crate) heap_bytes: u64,
    /// Free capacity of the heaps, reusable without a new allocation.
    pub(crate) free_bytes: u64,
    /// Tiles removed forever (missing proof, timeout, poisoning).
    pub(crate) leaked_tiles: u64,
}

/// A heap and its reservation with the memory guard, returned with it.
// NOTE: a written heap is counted twice (reservation and
// `phys_footprint`); conservative, to compensate in A2 if the guard refuses too early.
struct PoolHeap {
    heap: Heap,
    _reservation: MemoryReservation,
}

struct PoolState {
    ledger: Ledger<PoolHeap>,
    queue: Mtl4Queue,
    event: SharedEvent,
    /// Last value signaled on `event`: strictly increasing.
    event_value: u64,
    virtual_bytes: u64,
}

impl PoolState {
    /// Signals the next value after the operations already submitted and
    /// waits for it, at most `timeout_ms`.
    fn confirm(&mut self, timeout_ms: u64) -> bool {
        self.event_value += 1;
        self.queue.signal(&self.event, self.event_value).is_ok()
            && wait_signaled(&self.event, self.event_value, timeout_ms)
    }
}

impl Drop for PoolState {
    fn drop(&mut self) {
        // A lost tile may still be read by an in-flight command: its
        // heap is never freed, even when the pool goes away.
        let leaked = self.ledger.take_leaked_heaps();
        if !leaked.is_empty() {
            stderrln!(
                "saragossa: sparse K/V pool destroyed, {} heaps kept (lost tiles)",
                leaked.len()
            );
        }
        for heap in leaked {
            std::mem::forget(heap);
        }
    }
}

struct PoolShared {
    device: Device,
    tile_bytes: u64,
    guard: MemoryGuard,
    /// Bounded wait for the mappings and the proofs, readable without the lock.
    wait_timeout_ms: std::sync::atomic::AtomicU64,
    state: Mutex<PoolState>,
}

impl PoolShared {
    fn timeout_ms(&self) -> u64 {
        self.wait_timeout_ms
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, PoolState>> {
        self.state
            .lock()
            .map_err(|_| InferError::Metal("sparse K/V pool poisoned".to_string()))
    }
}

/// Pool of K/V tiles, one per device: placement heaps shared by all
/// layers, free list of tiles, MTL4 queue of the mappings.
#[derive(Clone)]
pub(crate) struct SparseKvPool {
    shared: Arc<PoolShared>,
}

impl SparseKvPool {
    /// Empty pool: no heap before the first [`SparseKvBuffer::ensure_rows`].
    /// Each new heap is reserved with `guard`.
    ///
    /// # Errors
    ///
    /// Returns an error if the device does not support sparse placement.
    pub(crate) fn new(device: &DeviceRef, guard: MemoryGuard) -> Result<Self> {
        let tile_bytes = supports(device)
            .ok_or_else(|| InferError::Metal("sparse placement unavailable".to_string()))?;
        let tiles_per_heap = u32::try_from(HEAP_BYTES / tile_bytes)
            .map_err(|_| InferError::Metal("sparse tile too small".to_string()))?;
        let state = PoolState {
            ledger: Ledger::new(tiles_per_heap),
            queue: Mtl4Queue::new(device)?,
            event: new_shared_event(device)?,
            event_value: 0,
            virtual_bytes: 0,
        };
        Ok(Self {
            shared: Arc::new(PoolShared {
                device: device.to_owned(),
                tile_bytes,
                guard,
                wait_timeout_ms: std::sync::atomic::AtomicU64::new(WAIT_TIMEOUT_MS),
                state: Mutex::new(state),
            }),
        })
    }

    /// Snapshot of the counters.
    ///
    /// # Errors
    ///
    /// Returns an error if the pool lock is poisoned.
    pub(crate) fn stats(&self) -> Result<SparseKvStats> {
        let state = self.shared.lock()?;
        let tile = self.shared.tile_bytes;
        let heaps = state.ledger.heaps().count() as u64;
        Ok(SparseKvStats {
            tile_bytes: tile,
            virtual_bytes: state.virtual_bytes,
            mapped_tiles: state.ledger.used_tiles(),
            heap_bytes: heaps * HEAP_BYTES,
            free_bytes: state.ledger.free_tiles() * tile,
            leaked_tiles: state.ledger.leaked_tiles,
        })
    }

    #[cfg(test)]
    fn set_wait_timeout_ms(&self, timeout_ms: u64) -> Result<()> {
        self.shared
            .wait_timeout_ms
            .store(timeout_ms, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Virtual buffer of `capacity_rows` rows of `row_bytes` bytes, rounded up
    /// to the tile; nothing is mapped.
    ///
    /// # Errors
    ///
    /// Returns an error if the size overflows or if Metal refuses the buffer.
    pub(crate) fn new_buffer(
        &self,
        capacity_rows: usize,
        row_bytes: u64,
    ) -> Result<SparseKvBuffer> {
        let tile = self.shared.tile_bytes;
        let bytes = u64::try_from(capacity_rows)
            .ok()
            .and_then(|rows| rows.checked_mul(row_bytes))
            .and_then(|bytes| bytes.checked_next_multiple_of(tile))
            .filter(|bytes| *bytes > 0 && row_bytes > 0)
            .ok_or_else(|| InferError::Dimension("sparse buffer empty or too large".to_string()))?;
        let buffer = new_sparse_buffer(&self.shared.device, bytes)?;
        self.shared.lock()?.virtual_bytes += bytes;
        Ok(SparseKvBuffer {
            pool: Arc::clone(&self.shared),
            buffer,
            row_bytes,
            capacity_rows,
            valid_rows: 0,
            tiles: Vec::new(),
            poisoned: false,
            last_proof: None,
        })
    }
}

/// Proof of end of use: `event` will reach `value` when the last
/// caller commands that touch the buffer are complete
/// (`encode_signal_event` on the classic queue after them).
#[derive(Clone, Debug)]
pub(crate) struct UseProof {
    pub(crate) event: SharedEvent,
    pub(crate) value: u64,
}

/// Private virtual K/V buffer. Three distinct lengths: virtual capacity
/// ([`Self::capacity_rows`]), mapped rows ([`Self::mapped_rows`]) and
/// valid rows ([`Self::valid_rows`], held by the caller).
pub(crate) struct SparseKvBuffer {
    pool: Arc<PoolShared>,
    buffer: Buffer,
    row_bytes: u64,
    capacity_rows: usize,
    valid_rows: usize,
    /// Buffer tile `i` → pool tile; always a contiguous prefix.
    tiles: Vec<Tile>,
    /// Uncertain mapping after a failure: no more operations, leak on drop.
    poisoned: bool,
    last_proof: Option<UseProof>,
}

impl SparseKvBuffer {
    /// Buffer to bind (GPU read or write of the mapped rows only).
    pub(crate) fn buffer(&self) -> &BufferRef {
        &self.buffer
    }

    pub(crate) fn capacity_rows(&self) -> usize {
        self.capacity_rows
    }

    pub(crate) fn valid_rows(&self) -> usize {
        self.valid_rows
    }

    pub(crate) fn mapped_bytes(&self) -> u64 {
        self.tiles.len() as u64 * self.pool.tile_bytes
    }

    /// Whole rows covered by the mapped tiles, bounded by the capacity.
    pub(crate) fn mapped_rows(&self) -> usize {
        usize::try_from(self.mapped_bytes() / self.row_bytes)
            .map_or(self.capacity_rows, |rows| rows.min(self.capacity_rows))
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Declares `rows` rows written and readable.
    ///
    /// # Errors
    ///
    /// Returns an error if these rows are not all mapped.
    pub(crate) fn set_valid_rows(&mut self, rows: usize) -> Result<()> {
        if rows > self.mapped_rows() {
            return Err(InferError::Dimension(format!(
                "{rows} valid rows for {} mapped",
                self.mapped_rows()
            )));
        }
        self.valid_rows = rows;
        Ok(())
    }

    /// Retains the most recent proof for the drop.
    pub(crate) fn record_use(&mut self, proof: UseProof) {
        self.last_proof = Some(proof);
    }

    fn tiles_for_rows(&self, rows: usize) -> Result<usize> {
        u64::try_from(rows)
            .ok()
            .and_then(|rows| rows.checked_mul(self.row_bytes))
            .map(|bytes| bytes.div_ceil(self.pool.tile_bytes))
            .and_then(|tiles| usize::try_from(tiles).ok())
            .ok_or_else(|| InferError::Dimension("too many sparse rows".to_string()))
    }

    fn ensure_usable(&self) -> Result<()> {
        if self.poisoned {
            return Err(InferError::Metal(
                "sparse K/V buffer poisoned (uncertain mapping)".to_string(),
            ));
        }
        Ok(())
    }

    /// Maps the tiles of rows `0..rows` that are not yet, then
    /// waits for the MTL4 confirmation: a command submitted afterwards may
    /// write them. A new heap is reserved with the memory guard.
    ///
    /// # Errors
    ///
    /// Returns an error if `rows` exceeds the capacity, if the guard or Metal
    /// refuse a heap, or if the confirmation does not arrive: the buffer is
    /// then poisoned and its tiles are never recycled.
    pub(crate) fn ensure_rows(&mut self, rows: usize) -> Result<()> {
        self.ensure_usable()?;
        if rows > self.capacity_rows {
            return Err(InferError::Dimension(format!(
                "{rows} sparse rows for a capacity of {}",
                self.capacity_rows
            )));
        }
        let needed = self.tiles_for_rows(rows)?;
        if needed <= self.tiles.len() {
            return Ok(());
        }
        let missing = needed - self.tiles.len();
        let pool = Arc::clone(&self.pool);
        let mut state = pool.lock()?;
        let mut taken = Vec::with_capacity(missing);
        state.ledger.take(missing, &mut taken);
        while taken.len() < missing {
            // NOTE: the reservation lives with the heap. Measured on M5 Max: a placement
            // heap only enters `phys_footprint` at the first write
            // of its tiles, and its destruction only leaves it
            // late (~0.5 s); a reservation returned at creation would let
            // several heaps through against a still-null footprint.
            let heap = pool
                .guard
                .reserve_allocation(HEAP_BYTES)
                .map_err(InferError::MemoryGuard)
                .and_then(|reservation| {
                    Ok(PoolHeap {
                        heap: new_placement_heap(&pool.device, HEAP_BYTES)?,
                        _reservation: reservation,
                    })
                });
            match heap {
                Ok(heap) => state.ledger.add_heap(heap),
                Err(error) => {
                    // Never mapped: they return to the pool without risk.
                    state.ledger.recycle(&taken);
                    drop(state.ledger.drain_empty_heaps());
                    return Err(error);
                }
            }
            state.ledger.take(missing, &mut taken);
        }
        let first = self.tiles.len();
        let mut submitted = Ok(());
        for (run_start, run) in contiguous_runs(&taken) {
            let op = MappingOperation {
                mode: MAPPING_MODE_MAP,
                buffer_range: NSRange::new((first + run_start) as u64, run.len() as u64),
                heap_offset: NSUInteger::from(run[0].index),
            };
            let heap = state.ledger.slots.get(run[0].slot).and_then(Option::as_ref);
            submitted = submitted.and_then(|()| match heap {
                Some(slot) => state
                    .queue
                    .update(&self.buffer, Some(&slot.heap.heap), &[op]),
                None => Err(InferError::Metal("sparse tile without heap".to_string())),
            });
        }
        let timeout_ms = pool.timeout_ms();
        let confirmed = submitted.is_ok() && state.confirm(timeout_ms);
        self.tiles.extend(taken);
        if !confirmed {
            self.poison(&mut state);
            return Err(InferError::Metal(format!(
                "sparse mapping not confirmed within {timeout_ms} ms"
            )));
        }
        Ok(())
    }

    /// Returns the tiles beyond row `row`, keeping the partial tile
    /// that contains it. `quiesced` proves that no command
    /// touches these tiles anymore: it is awaited (bounded) before the unmap. With no
    /// tile to return, only the valid length changes.
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer is poisoned, or if the proof or the
    /// unmap confirmation do not arrive: the buffer is then
    /// poisoned and its tiles lost.
    pub(crate) fn release_from(&mut self, row: usize, quiesced: UseProof) -> Result<()> {
        self.ensure_usable()?;
        let keep = self.tiles_for_rows(row)?;
        if keep >= self.tiles.len() {
            self.valid_rows = self.valid_rows.min(row);
            self.record_use(quiesced);
            return Ok(());
        }
        let pool = Arc::clone(&self.pool);
        let timeout_ms = pool.timeout_ms();
        // Wait outside the lock: a slow decode does not block the mappings
        // of the other buffers.
        if !wait_signaled(&quiesced.event, quiesced.value, timeout_ms) {
            // A command may still read: no older proof
            // may serve the drop, which will leak the buffer.
            self.last_proof = None;
            let mut state = pool.lock()?;
            self.poison(&mut state);
            return Err(InferError::Metal(format!(
                "proof of end of use {} not reached within {timeout_ms} ms: buffer poisoned",
                quiesced.value
            )));
        }
        self.valid_rows = self.valid_rows.min(row);
        self.record_use(quiesced);
        let mut state = pool.lock()?;
        let op = MappingOperation {
            mode: MAPPING_MODE_UNMAP,
            buffer_range: NSRange::new(keep as u64, (self.tiles.len() - keep) as u64),
            heap_offset: 0,
        };
        let submitted = state.queue.update(&self.buffer, None, &[op]);
        if submitted.is_err() || !state.confirm(timeout_ms) {
            self.poison(&mut state);
            return Err(InferError::Metal(format!(
                "sparse unmap not confirmed within {timeout_ms} ms"
            )));
        }
        let released = self.tiles.split_off(keep);
        state.ledger.recycle(&released);
        drop(state.ledger.drain_empty_heaps());
        Ok(())
    }

    /// Declares the heaps of the mapped tiles on `encoder`. To call on each
    /// compute encoder that binds [`Self::buffer`]. A blit encoder has no
    /// equivalent: a residency set will settle it in A2.
    ///
    /// # Errors
    ///
    /// Returns an error if the pool lock is poisoned.
    pub(crate) fn use_heaps(&self, encoder: &ComputeCommandEncoderRef) -> Result<()> {
        let state = self.pool.lock()?;
        let mut slots: Vec<usize> = self.tiles.iter().map(|tile| tile.slot).collect();
        slots.sort_unstable();
        slots.dedup();
        for slot in slots {
            if let Some(Some(heap)) = state.ledger.slots.get(slot) {
                encoder.use_heap(&heap.heap.heap);
            }
        }
        Ok(())
    }

    /// Poisons the buffer: its tiles will never return to the pool.
    fn poison(&mut self, state: &mut PoolState) {
        self.poisoned = true;
        state.ledger.leak(&self.tiles);
        self.tiles.clear();
    }

    /// Leaks the buffer and its tiles: the `MTLBuffer` object is never returned,
    /// so its mappings stay valid for a command still in flight.
    fn leak(&mut self, reason: &str) {
        let tiles = self.tiles.len();
        // A poisoned lock is recovered anyway: without the `leaked` mark,
        // destroying the last pool would free heaps still mapped by
        // this buffer. Marking tiles as lost cannot worsen the state.
        let mut state = self
            .pool
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !self.poisoned {
            state.ledger.leak(&self.tiles);
        }
        drop(state);
        self.tiles.clear();
        std::mem::forget(self.buffer.clone());
        stderrln!("saragossa: sparse K/V buffer leaked ({reason}, {tiles} tiles): never recycled");
    }
}

impl Drop for SparseKvBuffer {
    fn drop(&mut self) {
        if self.poisoned {
            self.leak("poisoned");
            return;
        }
        if !self.tiles.is_empty() {
            let Some(proof) = self.last_proof.take() else {
                self.leak("no proof of end of use");
                return;
            };
            if let Err(error) = self.release_from(0, proof) {
                self.leak(&error.to_string());
                return;
            }
        }
        if let Ok(mut state) = self.pool.lock() {
            state.virtual_bytes = state.virtual_bytes.saturating_sub(self.buffer.length());
        }
    }
}

/// Splits `tiles` into ranges that are contiguous both in the buffer and in a
/// single heap: `(start in tiles, range)`.
fn contiguous_runs(tiles: &[Tile]) -> impl Iterator<Item = (usize, &[Tile])> {
    let mut start = 0;
    std::iter::from_fn(move || {
        if start >= tiles.len() {
            return None;
        }
        let mut end = start + 1;
        while end < tiles.len()
            && tiles[end].slot == tiles[start].slot
            && tiles[end].index == tiles[end - 1].index + 1
        {
            end += 1;
        }
        let run = (start, &tiles[start..end]);
        start = end;
        Some(run)
    })
}

#[cfg(test)]
#[path = "sparse_tests.rs"]
mod tests;
