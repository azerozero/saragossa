//! Instrumentation of the Metal decode and prefill paths.

use crate::runtime_flags::env_flag;

use super::*;

// ---------------------------------------------------------------------------
// Instrumentation decode (SARAGOSSA_RUST_DECODE_PROFILE) — phase 1a
//
// Per-token split: `encode_us` (CPU, derived = total - wait - read) / `wait_us`
// (CPU blocked on the GPU in `wait_until_completed`) / `read_us` (GPU->CPU
// readback) plus the number of command buffers per token. Global atomics (decode
// is single-threaded). Legacy paths check a cached flag. Unobserved Flash-Next
// steps bypass these entry points entirely.
// ---------------------------------------------------------------------------
pub(super) static DECODE_PROFILE_CB: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(super) static DECODE_PROFILE_WAIT_NS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// Cumulative GPU time of the synchronized command buffers (Metal timestamps).
pub(super) static DECODE_PROFILE_GPU_NS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(super) static DECODE_PROFILE_READ_NS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static DECODE_PROFILE_DISPATCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static DECODE_PROFILE_DISPATCH_SITES: OnceLock<Mutex<HashMap<DispatchProfileSite, u64>>> =
    OnceLock::new();
static DECODE_PROFILE_DISPATCH_SHAPES: OnceLock<Mutex<HashMap<DispatchProfileShape, u64>>> =
    OnceLock::new();

thread_local! {
    static DECODE_PROFILE_THREAD_DISPATCHES: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    static PREFILL_F32_TO_BF16_SHAPES: std::cell::RefCell<HashMap<usize, u64>> =
        std::cell::RefCell::new(HashMap::new());
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DispatchProfileSite {
    pub file: &'static str,
    pub line: u32,
    pub column: u32,
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DispatchProfileShape {
    pub kind: &'static str,
    pub batch: usize,
    pub lhs_rows: usize,
    pub topk: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub group_size: usize,
    pub bits: usize,
}

impl DispatchProfileShape {
    pub(crate) fn matmul(
        kind: &'static str,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        group_size: usize,
        bits: usize,
    ) -> Self {
        Self {
            kind,
            batch,
            lhs_rows: 0,
            topk: 0,
            in_dim,
            out_dim,
            group_size,
            bits,
        }
    }

    pub(crate) fn gather(
        kind: &'static str,
        lhs_rows: usize,
        topk: usize,
        in_dim: usize,
        out_dim: usize,
        group_size: usize,
        bits: usize,
    ) -> Self {
        Self {
            kind,
            batch: 0,
            lhs_rows,
            topk,
            in_dim,
            out_dim,
            group_size,
            bits,
        }
    }
}

pub(super) fn decode_profile_enabled() -> bool {
    crate::runtime_flags::decode_profile_enabled()
}

pub(crate) fn decode_profile_sites_enabled() -> bool {
    #[cfg(all(test, gpu_metal))]
    crate::metal_backend::observer::note_read();
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_PROFILE_SITES", false))
}

/// `(command_buffers, wait_ns, read_ns)` cumulative, bounded by the caller
/// (decode loop) for a per-token split. Always available (zeros if the flag is
/// absent, since `commit_and_wait`/`read_*_buffer` only accumulate when enabled).
#[doc(hidden)]
pub fn decode_profile_snapshot() -> (u64, u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        DECODE_PROFILE_CB.load(Relaxed),
        DECODE_PROFILE_WAIT_NS.load(Relaxed),
        DECODE_PROFILE_READ_NS.load(Relaxed),
        DECODE_PROFILE_DISPATCHES.load(Relaxed),
    )
}

/// Cumulative dispatches on this thread, zero without decode profiling.
/// Encoding and snapshots for a profiled step must stay on the same thread.
pub(crate) fn decode_profile_thread_dispatches() -> u64 {
    #[cfg(all(test, gpu_metal))]
    crate::metal_backend::observer::note_read();
    DECODE_PROFILE_THREAD_DISPATCHES.with(std::cell::Cell::get)
}

/// Cumulative GPU time (ns) of the command buffers that went through `commit_and_wait`
/// under `SARAGOSSA_RUST_DECODE_PROFILE`; zero otherwise.
#[doc(hidden)]
pub fn decode_profile_gpu_ns() -> u64 {
    DECODE_PROFILE_GPU_NS.load(std::sync::atomic::Ordering::Relaxed)
}

#[doc(hidden)]
pub fn decode_profile_dispatch_sites_snapshot() -> HashMap<DispatchProfileSite, u64> {
    DECODE_PROFILE_DISPATCH_SITES
        .get()
        .and_then(|sites| sites.lock().ok().map(|sites| sites.clone()))
        .unwrap_or_default()
}

#[doc(hidden)]
pub fn decode_profile_dispatch_shapes_snapshot() -> HashMap<DispatchProfileShape, u64> {
    DECODE_PROFILE_DISPATCH_SHAPES
        .get()
        .and_then(|shapes| shapes.lock().ok().map(|shapes| shapes.clone()))
        .unwrap_or_default()
}

// NOTE: Raw encoders retain this dynamic entry point for other models.
// Flash-Next dispatches reach it only through the active observer.
#[track_caller]
pub(crate) fn profile_dispatch() {
    #[cfg(test)]
    TEST_DISPATCHES.with(|count| count.set(count.get().wrapping_add(1)));
    use std::sync::atomic::Ordering::Relaxed;
    let profile = decode_profile_enabled();
    if profile || crate::chrome_trace::paths::enabled() {
        DECODE_PROFILE_THREAD_DISPATCHES.with(|count| count.set(count.get().wrapping_add(1)));
    }
    if profile {
        DECODE_PROFILE_DISPATCHES.fetch_add(1, Relaxed);
        if decode_profile_sites_enabled() {
            let location = std::panic::Location::caller();
            let site = DispatchProfileSite {
                file: location.file(),
                line: location.line(),
                column: location.column(),
            };
            let sites = DECODE_PROFILE_DISPATCH_SITES.get_or_init(|| Mutex::new(HashMap::new()));
            if let Ok(mut sites) = sites.lock() {
                *sites.entry(site).or_insert(0) += 1;
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_DISPATCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    // Observes the encoders called, without enabling global profiling in tests.
    static TEST_DISPATCH_SHAPES: std::cell::RefCell<Vec<DispatchProfileShape>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(crate) fn take_dispatch_shapes_for_test() -> Vec<DispatchProfileShape> {
    TEST_DISPATCH_SHAPES.with(|shapes| std::mem::take(&mut *shapes.borrow_mut()))
}

pub(crate) fn profile_dispatch_shape(shape: DispatchProfileShape) {
    #[cfg(test)]
    TEST_DISPATCH_SHAPES.with(|shapes| shapes.borrow_mut().push(shape));
    if decode_profile_enabled() && decode_profile_sites_enabled() {
        let shapes = DECODE_PROFILE_DISPATCH_SHAPES.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(mut shapes) = shapes.lock() {
            *shapes.entry(shape).or_insert(0) += 1;
        }
    }
}

pub(crate) fn prefill_profile_sections_enabled() -> bool {
    crate::runtime_flags::prefill_profile_sections_enabled()
}

pub(crate) fn reset_prefill_f32_to_bf16_shapes() {
    PREFILL_F32_TO_BF16_SHAPES.with(|shapes| shapes.borrow_mut().clear());
}

pub(crate) fn record_prefill_f32_to_bf16_shape(len: usize) {
    if !prefill_profile_sections_enabled() {
        return;
    }
    PREFILL_F32_TO_BF16_SHAPES.with(|shapes| {
        let mut shapes = shapes.borrow_mut();
        *shapes.entry(len).or_insert(0) += 1;
    });
}

pub(crate) fn take_prefill_f32_to_bf16_shapes() -> Vec<(usize, u64)> {
    PREFILL_F32_TO_BF16_SHAPES.with(|shapes| {
        let mut shapes = shapes.borrow_mut();
        let mut rows = shapes.drain().collect::<Vec<_>>();
        rows.sort_by_key(|(len, _)| *len);
        rows
    })
}

#[cfg(test)]
thread_local! {
    pub(super) static OFFSET_TEST_DISPATCHES: std::cell::RefCell<Option<Vec<String>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn capturing_paths() -> bool {
    OFFSET_TEST_DISPATCHES.with_borrow(Option::is_some)
}

pub(crate) fn trace_dispatch_path(kernel: &str, batch: usize, out_dim: usize, in_dim: usize) {
    #[cfg(test)]
    OFFSET_TEST_DISPATCHES.with(|trace| {
        if let Some(trace) = trace.borrow_mut().as_mut() {
            trace.push(format!("{kernel} M={batch} N={out_dim} K={in_dim}"));
        }
    });
    if crate::runtime_flags::trace_dispatch_path_enabled() {
        stderrln!("[dispatch_path] {kernel} M={batch} N={out_dim} K={in_dim}");
    }
}
