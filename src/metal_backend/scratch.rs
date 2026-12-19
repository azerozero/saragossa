//! Session-local scratch leases and namespaces for the shared backend cache.

use super::*;
use std::sync::Arc;

/// Last consumer of a temporary in a serial command stream. Request results
/// survive readback, chunk buffers survive submission, and layer temporaries
/// may be reused by the next layer in the same ordered encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScratchLifetime {
    Request,
    Chunk,
    Layer,
}

struct Slot<T> {
    bytes: u64,
    lifetime: ScratchLifetime,
    value: Arc<T>,
}

/// One pool per session/stream, never shared across concurrent encoders.
/// A label names a physical role, independent of the current tensor shape.
/// Only grow between completed submissions. The old allocation is retired
/// on successful replacement, never on a failed allocation.
pub(crate) struct ScratchPool<T = Buffer> {
    slots: HashMap<(&'static str, MTLResourceOptions), Slot<T>>,
    #[cfg(test)]
    allocations: usize,
}

/// Non-clonable. The pool keeps one strong reference even after the last
/// encode, so dropping a layer lease cannot free in-flight Metal storage.
pub(crate) struct ScratchLease<T = Buffer>(Arc<T>);

impl<T> std::ops::Deref for ScratchLease<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> Default for ScratchPool<T> {
    fn default() -> Self {
        Self {
            slots: HashMap::new(),
            #[cfg(test)]
            allocations: 0,
        }
    }
}

impl<T> ScratchPool<T> {
    fn acquire(
        &mut self,
        lifetime: ScratchLifetime,
        label: &'static str,
        storage: MTLResourceOptions,
        bytes: u64,
        allocate: impl FnOnce() -> Result<T>,
    ) -> Result<ScratchLease<T>> {
        if bytes == 0 {
            return Err(InferError::Shape(format!("empty scratch: {label}")));
        }
        let key = (label, storage);
        if let Some(slot) = self.slots.get(&key) {
            if slot.lifetime != lifetime || Arc::strong_count(&slot.value) != 1 {
                return Err(InferError::Metal(format!(
                    "conflicting scratch lease: {label} ({:?} -> {lifetime:?})",
                    slot.lifetime
                )));
            }
            if slot.bytes >= bytes {
                return Ok(ScratchLease(Arc::clone(&slot.value)));
            }
        }
        let value = Arc::new(allocate()?);
        self.slots.insert(
            key,
            Slot {
                bytes,
                lifetime,
                value: Arc::clone(&value),
            },
        );
        #[cfg(test)]
        {
            self.allocations += 1;
        }
        Ok(ScratchLease(value))
    }

    #[cfg(test)]
    pub(crate) fn allocations(&self) -> usize {
        self.allocations
    }
}

impl ScratchPool {
    /// Reserve a row-major capacity in elements of E. Only the byte span
    /// matters for untyped Metal storage. Pass active dimensions to kernels.
    pub(crate) fn lease<E>(
        &mut self,
        device: &Device,
        lifetime: ScratchLifetime,
        label: &'static str,
        storage: MTLResourceOptions,
        [rows, width]: [usize; 2],
    ) -> Result<ScratchLease> {
        let bytes = byte_len::<E>(checked_len(rows, width, label)?)?;
        self.acquire(lifetime, label, storage, bytes, || {
            checked_buffer(device, bytes, storage)
        })
    }
}

#[cfg(test)]
mod lease_tests {
    use super::*;
    use ScratchLifetime::*;

    const SHARED: MTLResourceOptions = MTLResourceOptions::StorageModeShared;
    const PRIVATE: MTLResourceOptions = MTLResourceOptions::StorageModePrivate;

    #[test]
    fn ragged_chunks_reuse_capacity_and_retire_smaller_shapes() -> Result<()> {
        let mut pool = ScratchPool::default();
        let old = Arc::downgrade(&pool.acquire(Chunk, "x", PRIVATE, 16, || Ok(16))?.0);
        for n in [2048, 2047, 1, 16, 2048] {
            let x = pool.acquire(Chunk, "x", PRIVATE, n, || Ok(n))?;
            assert_eq!(*x, 2048);
            assert!(old.upgrade().is_none());
        }
        assert_eq!(pool.allocations(), 2);
        assert_eq!(pool.slots.len(), 1);
        Ok(())
    }

    #[test]
    fn live_leases_never_alias_even_on_growth() -> Result<()> {
        let mut pool = ScratchPool::default();
        let result = pool.acquire(Request, "id", SHARED, 4, || Ok(1))?;
        for _ in 0..2 {
            let input = pool.acquire(Chunk, "input", SHARED, 4, || Ok(2))?;
            for _ in 0..3 {
                let layer = pool.acquire(Layer, "y", SHARED, 4, || Ok(3))?;
                let private = pool.acquire(Layer, "y", PRIVATE, 4, || Ok(4))?;
                assert_eq!((*result, *input, *layer, *private), (1, 2, 3, 4));
                for (life, label) in [(Request, "id"), (Chunk, "input"), (Layer, "y")] {
                    for bytes in [4, 8] {
                        assert!(pool.acquire(life, label, SHARED, bytes, || Ok(0)).is_err());
                    }
                }
            }
        }
        assert_eq!(pool.allocations(), 4);
        assert!(pool.acquire(Chunk, "y", SHARED, 4, || Ok(0)).is_err());
        Ok(())
    }

    #[test]
    fn sessions_isolate_identical_roles_and_keep_live_storage() -> Result<()> {
        let mut a = ScratchPool::default();
        let mut b = ScratchPool::default();
        let x = a.acquire(Layer, "mixer.q", PRIVATE, 128, || Ok(()))?;
        let y = b.acquire(Layer, "mixer.q", PRIVATE, 128, || Ok(()))?;
        assert!(!Arc::ptr_eq(&x.0, &y.0));
        let old = Arc::downgrade(&x.0);
        drop(x);
        let short = a.acquire(Layer, "mixer.q", PRIVATE, 64, || Ok(()))?;
        assert!(old.ptr_eq(&Arc::downgrade(&short.0)));
        drop(a);
        assert!(old.upgrade().is_some());
        drop(short);
        assert!(old.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn early_return_releases_leases_and_failed_growth_keeps_capacity() -> Result<()> {
        let mut pool = ScratchPool::default();
        let failed = (|| -> Result<()> {
            let _x = pool.acquire(Layer, "x", PRIVATE, 16, || Ok(42))?;
            pool.acquire(Layer, "empty", PRIVATE, 0, || Ok(0))?;
            Ok(())
        })();
        assert!(failed.is_err());
        assert!(pool
            .acquire(Layer, "x", PRIVATE, 32, || Err(InferError::Metal(
                "full".into()
            )))
            .is_err());
        assert_eq!(*pool.acquire(Layer, "x", PRIVATE, 16, || Ok(0))?, 42);
        assert_eq!(pool.allocations(), 1);
        Ok(())
    }
}

thread_local! {
    // Current namespace of the label-keyed scratch (light-batch): 0 = legacy
    // single-stream path; one slot per stream isolates the buffers memoized by
    // `(label, len, element)` that would otherwise alias across concurrent
    // streams.
    static SCRATCH_NAMESPACE: Cell<u64> = const { Cell::new(0) };
}

pub(super) fn current_scratch_namespace() -> u64 {
    SCRATCH_NAMESPACE.with(Cell::get)
}

/// RAII guard restoring the previous scratch namespace when it leaves scope.
pub(crate) struct ScratchNamespaceGuard(u64);

impl Drop for ScratchNamespaceGuard {
    fn drop(&mut self) {
        SCRATCH_NAMESPACE.with(|slot| slot.set(self.0));
    }
}

/// Installs `namespace` as the thread's current scratch namespace (light-batch:
/// one slot per stream). The single-stream path installs nothing, so namespace 0
/// and scratch keys strictly identical to the legacy ones.
pub(crate) fn install_scratch_namespace(namespace: u64) -> ScratchNamespaceGuard {
    SCRATCH_NAMESPACE.with(|slot| {
        let previous = slot.replace(namespace);
        ScratchNamespaceGuard(previous)
    })
}

thread_local! {
    // Serve engine owning the thread: 0 outside `serve --engines N`. Engines
    // share the executor (weights) but never a scratch buffer.
    static SCRATCH_ENGINE: Cell<u32> = const { Cell::new(0) };
}

pub(super) fn current_scratch_engine() -> u32 {
    SCRATCH_ENGINE.with(Cell::get)
}

/// Attaches the current thread to engine `engine` for its whole lifetime: its
/// scratch buffers are disjoint from those of the other engines and its
/// end-of-scope purge only touches them. Engine 0 keeps the legacy keys.
pub fn set_scratch_engine(engine: u32) {
    SCRATCH_ENGINE.with(|slot| slot.set(engine));
}

thread_local! {
    // Prefill chunk shorter than the others: (rows, capacity).
    static SCRATCH_ROW_CAPACITY: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

/// RAII guard restoring the previous row capacity. `!Send` and `!Sync`: if
/// dropped on another thread, it would restore that thread's TLS and leave the
/// guard active on the original thread.
pub(super) struct ScratchRowCapacityGuard {
    previous: Option<(usize, usize)>,
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl Drop for ScratchRowCapacityGuard {
    fn drop(&mut self) {
        SCRATCH_ROW_CAPACITY.with(|slot| slot.set(self.previous));
    }
}

/// While encoding a chunk of `rows` rows, shorter than the chunks of
/// `capacity` rows of the same prefill, lets the row-proportional scratches
/// reuse the entries of the full chunks. Since the scratch cache is indexed by
/// exact length, the last chunk of an odd prompt (5079 = 2540 + 2539) would
/// otherwise allocate a second full set (about 0.6 GB on the 35B-A3B). The
/// kernels still receive `rows`: they only use the start of the reused
/// buffers.
pub(super) fn enter_scratch_row_capacity(rows: usize, capacity: usize) -> ScratchRowCapacityGuard {
    let capacity = (rows > 0 && rows < capacity).then_some((rows, capacity));
    ScratchRowCapacityGuard {
        previous: SCRATCH_ROW_CAPACITY.with(|slot| slot.replace(capacity)),
        _thread_bound: std::marker::PhantomData,
    }
}

/// Length served for a scratch request of `len` elements. Under the guard, a
/// request that is a multiple of the short chunk's rows tries the length
/// raised to the capacity, but only if `cached` already knows an entry for it:
/// a rounded length is never allocated. Otherwise the request keeps its exact
/// length, so the guard never does worse than without it. False positives
/// (layer scratch already at capacity, dequantized weights, one-row chunk)
/// thus fall back to their exact length.
pub(super) fn scratch_len_for_rows(len: usize, cached: impl Fn(usize) -> bool) -> usize {
    SCRATCH_ROW_CAPACITY
        .with(Cell::get)
        .filter(|&(rows, _)| len.is_multiple_of(rows))
        .and_then(|(rows, capacity)| (len / rows).checked_mul(capacity))
        .filter(|&rounded| cached(rounded))
        .unwrap_or(len)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn active() -> Option<(usize, usize)> {
        SCRATCH_ROW_CAPACITY.with(Cell::get)
    }

    /// Counter-example from the reviews: 4097 tokens give chunks of 2049 then
    /// 2048 rows. The layer scratch, already at 2049 x 2048, must not target the
    /// absent 2049 x 2049 key: it keeps its length and reuses its entry.
    #[test]
    fn full_capacity_request_keeps_exact_length() {
        let _guard = enter_scratch_row_capacity(2048, 2049);
        let len = 2049 * 2048;
        assert_eq!(scratch_len_for_rows(len, |cached| cached == len), len);
        assert_eq!(scratch_len_for_rows(len, |_| false), len);
    }

    /// Known rounded key: reuse. Unknown: exact length. One-row chunk or
    /// non-multiple: exact length for lack of an entry.
    #[test]
    fn rounded_length_only_when_already_cached() {
        let _guard = enter_scratch_row_capacity(2539, 2540);
        assert_eq!(scratch_len_for_rows(2539 * 8, |l| l == 2540 * 8), 2540 * 8);
        assert_eq!(scratch_len_for_rows(2539 * 8, |_| false), 2539 * 8);
        assert_eq!(scratch_len_for_rows(2539 * 8 + 1, |_| true), 2539 * 8 + 1);
        let _one_row = enter_scratch_row_capacity(1, 512);
        assert_eq!(scratch_len_for_rows(4096, |_| false), 4096);
    }

    /// Full or empty chunk: the guard has no effect.
    #[test]
    fn full_or_empty_chunk_installs_nothing() {
        let _full = enter_scratch_row_capacity(2540, 2540);
        assert_eq!(active(), None);
        let _empty = enter_scratch_row_capacity(0, 2540);
        assert_eq!(active(), None);
    }

    /// The outer guard becomes active again as soon as the nested one exits.
    #[test]
    fn nested_guard_restores_outer_guard() {
        let outer = enter_scratch_row_capacity(2539, 2540);
        {
            let _inner = enter_scratch_row_capacity(100, 200);
            assert_eq!(active(), Some((100, 200)));
        }
        assert_eq!(active(), Some((2539, 2540)));
        drop(outer);
        assert_eq!(active(), None);
    }

    /// Restored by `?` as by a panic.
    #[test]
    fn guard_restored_after_error_and_panic() {
        fn failing() -> Result<()> {
            let _guard = enter_scratch_row_capacity(2539, 2540);
            Err(InferError::Metal("simulated failure".to_string()))?;
            Ok(())
        }
        assert!(failing().is_err());
        assert_eq!(active(), None);
        let unwound = std::panic::catch_unwind(|| {
            let _guard = enter_scratch_row_capacity(2539, 2540);
            panic!("simulated panic");
        });
        assert!(unwound.is_err());
        assert_eq!(active(), None);
    }

    /// With a device: the short chunk reuses the full chunk's entry without a
    /// new entry; an absent rounded key allocates the exact length.
    #[test]
    fn short_chunk_reuses_cached_entries_without_new_allocation() -> Result<()> {
        let executor = match crate::MetalExecutor::new() {
            Ok(executor) => executor,
            Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
            Err(error) => return Err(error),
        };
        let (rows, capacity, width) = (2539, 2540, 8);
        let missing = || {
            let requests = [rows, capacity].map(|n| {
                ScratchBufferKey::current("test_rows", n * width, MetalBufferElement::F32)
            });
            executor.missing_scratch_bytes(&requests.into())
        };
        let short_bytes = (rows * width * 4) as u64;
        let cold_bytes = short_bytes + (capacity * width * 4) as u64;
        assert_eq!(missing()?, cold_bytes);
        let full = executor.private_f32_buffer(capacity * width, "test_rows")?;
        assert_eq!(missing()?, short_bytes, "short chunk needs its own entry");
        let _guard = enter_scratch_row_capacity(rows, capacity);
        assert_eq!(missing()?, 0, "both requests can reuse the full entry");
        {
            let _slot = install_scratch_namespace(1);
            assert_eq!(missing()?, cold_bytes, "another stream owns the entry");
        }
        let (entries, _) = executor.scratch_buffer_stats()?;
        let short = executor.private_f32_buffer(rows * width, "test_rows")?;
        assert_eq!(short.as_ptr(), full.as_ptr(), "full chunk entry reused");
        assert_eq!(executor.scratch_buffer_stats()?.0, entries, "no new entry");
        let fresh = executor.private_f32_buffer(rows * width, "test_fresh")?;
        assert_eq!(fresh.length(), (rows * width * 4) as u64, "exact length");
        assert_eq!(executor.scratch_buffer_stats()?.0, entries + 1);
        Ok(())
    }
}
