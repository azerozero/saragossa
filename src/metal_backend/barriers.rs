//! Barriers, encoder endings and synchronization of the Metal command buffers.

use super::profiling::{DECODE_PROFILE_CB, DECODE_PROFILE_GPU_NS, DECODE_PROFILE_WAIT_NS};
use super::*;
use crate::runtime_flags::{commit_components_enabled, env_flag};

thread_local! {
    static DISPATCH_BARRIER_SCOPE: Cell<bool> = const { Cell::new(false) };
}

pub(crate) struct DispatchBarrierScopeGuard(bool);

impl Drop for DispatchBarrierScopeGuard {
    fn drop(&mut self) {
        DISPATCH_BARRIER_SCOPE.with(|slot| slot.set(self.0));
    }
}

pub(crate) fn install_dispatch_barrier_scope() -> DispatchBarrierScopeGuard {
    DISPATCH_BARRIER_SCOPE.with(|slot| {
        let previous = slot.replace(true);
        DispatchBarrierScopeGuard(previous)
    })
}

pub(crate) fn suspend_dispatch_barrier_scope() -> DispatchBarrierScopeGuard {
    DISPATCH_BARRIER_SCOPE.with(|slot| {
        let previous = slot.replace(false);
        DispatchBarrierScopeGuard(previous)
    })
}

/// GPU duration of a completed command buffer, in ns.
pub(crate) fn command_buffer_gpu_ns(command_buffer: &metal::CommandBufferRef) -> u64 {
    let (start, end) = command_buffer_gpu_times(command_buffer);
    ((end - start).max(0.0) * 1e9) as u64
}

/// Both timestamps in Metal seconds, only valid after completion.
#[allow(
    unsafe_code,
    reason = "metal-rs 0.33 does not expose GPUStartTime or GPUEndTime"
)]
pub(crate) fn command_buffer_gpu_times(command_buffer: &metal::CommandBufferRef) -> (f64, f64) {
    type TimeGetter = unsafe extern "C" fn(*mut Object, Sel) -> f64;
    static START: OnceLock<Sel> = OnceLock::new();
    static END: OnceLock<Sel> = OnceLock::new();

    unsafe extern "C" {
        fn objc_msgSend();
    }

    // SAFETY: `command_buffer` is a valid, completed `id<MTLCommandBuffer>`;
    // `GPUStartTime` and `GPUEndTime` are `CFTimeInterval` properties
    // (double) without arguments, available since macOS 10.15. On arm64,
    // `objc_msgSend` returns a double in d0 with no `fpret` variant.
    unsafe {
        let send: TimeGetter = std::mem::transmute(objc_msgSend as *const ());
        let object = command_buffer.as_ptr().cast::<Object>();
        let start = *START.get_or_init(|| sel_registerName(c"GPUStartTime".as_ptr()));
        let end = *END.get_or_init(|| sel_registerName(c"GPUEndTime".as_ptr()));
        (send(object, start), send(object, end))
    }
}

#[allow(
    unsafe_code,
    reason = "metal-rs 0.29 does not expose memoryBarrierWithScope for compute"
)]
pub(crate) fn memory_barrier_buffers(encoder: &ComputeCommandEncoderRef) {
    const MTL_BARRIER_SCOPE_BUFFERS: NSUInteger = 1 << 0;
    type MemoryBarrierWithScope = unsafe extern "C" fn(*mut Object, Sel, NSUInteger);
    static MEMORY_BARRIER_SCOPE_SELECTOR: OnceLock<Sel> = OnceLock::new();

    unsafe extern "C" {
        fn objc_msgSend();
    }

    // SAFETY: `encoder` is a valid `id<MTLComputeCommandEncoder>` provided by
    // metal-rs; `MTLBarrierScopeBuffers` is `1 << 0` in the Metal headers and
    // the method is available since macOS 10.14. The `objc_msgSend` cast
    // matches `-[MTLComputeCommandEncoder memoryBarrierWithScope:]` exactly.
    unsafe {
        let selector = *MEMORY_BARRIER_SCOPE_SELECTOR
            .get_or_init(|| sel_registerName(c"memoryBarrierWithScope:".as_ptr()));
        let send: MemoryBarrierWithScope = std::mem::transmute(objc_msgSend as *const ());
        send(
            encoder.as_ptr().cast::<Object>(),
            selector,
            MTL_BARRIER_SCOPE_BUFFERS,
        );
    }
}

#[allow(
    unsafe_code,
    reason = "metal-rs 0.29 does not expose memoryBarrierWithResources:count: for compute"
)]
pub(crate) fn memory_barrier_buffer_list(
    encoder: &ComputeCommandEncoderRef,
    buffers: &[&BufferRef],
) {
    type MemoryBarrierWithResources =
        unsafe extern "C" fn(*mut Object, Sel, *const *mut Object, NSUInteger);
    static MEMORY_BARRIER_RESOURCES_SELECTOR: OnceLock<Sel> = OnceLock::new();

    if buffers.is_empty() {
        return;
    }
    if buffers.len() > 8 {
        memory_barrier_buffers(encoder);
        return;
    }

    unsafe extern "C" {
        fn objc_msgSend();
    }

    // SAFETY: `encoder` is a valid `id<MTLComputeCommandEncoder>` and
    // each entry of `buffers` is a valid `id<MTLBuffer>` that lives at least
    // until the end of the current encoding. The signature matches
    // `-[MTLComputeCommandEncoder memoryBarrierWithResources:count:]`.
    unsafe {
        let selector = *MEMORY_BARRIER_RESOURCES_SELECTOR
            .get_or_init(|| sel_registerName(c"memoryBarrierWithResources:count:".as_ptr()));
        let send: MemoryBarrierWithResources = std::mem::transmute(objc_msgSend as *const ());
        let mut resources = [std::ptr::null_mut::<Object>(); 8];
        for (slot, buffer) in resources.iter_mut().zip(buffers.iter()) {
            *slot = buffer.as_ptr().cast::<Object>();
        }
        send(
            encoder.as_ptr().cast::<Object>(),
            selector,
            resources.as_ptr(),
            buffers.len() as NSUInteger,
        );
    }
}

pub(crate) fn post_dispatch_barrier(encoder: &ComputeCommandEncoderRef) {
    DISPATCH_BARRIER_SCOPE.with(|slot| {
        if slot.get() {
            memory_barrier_buffers(encoder);
        }
    });
}

pub(crate) fn post_dispatch_barrier_buffer(encoder: &ComputeCommandEncoderRef, buffer: &BufferRef) {
    post_dispatch_barrier_buffers(encoder, &[buffer]);
}

pub(crate) fn post_dispatch_barrier_buffers(
    encoder: &ComputeCommandEncoderRef,
    buffers: &[&BufferRef],
) {
    DISPATCH_BARRIER_SCOPE.with(|slot| {
        if slot.get() {
            if resource_barriers_enabled() {
                memory_barrier_buffer_list(encoder, buffers);
            } else {
                memory_barrier_buffers(encoder);
            }
        }
    });
}

pub(super) fn resource_barriers_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_RESOURCE_BARRIERS", false))
}

pub(crate) struct EncoderEndGuard<'a> {
    encoder: &'a ComputeCommandEncoderRef,
    ended: bool,
}

impl<'a> EncoderEndGuard<'a> {
    pub(crate) fn new(encoder: &'a ComputeCommandEncoderRef) -> Self {
        Self {
            encoder,
            ended: false,
        }
    }

    pub(crate) fn encoder(&self) -> &'a ComputeCommandEncoderRef {
        self.encoder
    }

    pub(crate) fn end(mut self) {
        self.encoder.end_encoding();
        self.ended = true;
    }
}

impl Drop for EncoderEndGuard<'_> {
    fn drop(&mut self) {
        if !self.ended {
            self.encoder.end_encoding();
        }
    }
}

thread_local! {
    /// Carry duty sleep debt and overshoot credit between this thread's buffers.
    static DUTY_DEBT: std::cell::Cell<crate::runtime_flags::DutyDebt> =
        std::cell::Cell::new(crate::runtime_flags::DutyDebt::default());
}

#[cfg(test)]
thread_local! {
    /// Command buffers of this thread: (time `duty_pause` saw it complete,
    /// GPU busy ns). Normally only throttled ones; the timing test also
    /// measures an unthrottled baseline.
    static DUTY_TRACE: std::cell::RefCell<Vec<(std::time::Instant, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    pub(crate) static TRACE_UNTHROTTLED_DUTY: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Takes and clears this thread's command buffer trace.
#[cfg(test)]
pub(crate) fn take_duty_trace() -> Vec<(std::time::Instant, u64)> {
    DUTY_TRACE.with(|trace| trace.take())
}

/// Monotonic debt clock, in ns since the first throttled command buffer.
fn duty_clock_ns() -> u64 {
    static ORIGIN: OnceLock<std::time::Instant> = OnceLock::new();
    let elapsed = ORIGIN.get_or_init(std::time::Instant::now).elapsed();
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

/// Completes `busy * 100 / share` of wall time since the previous pause
/// ended, or sleeps `busy * (100 / share - 1)` without a recent reference,
/// carrying debt and overshoot credit. Setting changes and serve wakes clear
/// the debt so long prefill pauses do not delay cancellation, disconnect or
/// relay drain.
pub(crate) fn duty_pause(command_buffer: &metal::CommandBufferRef) {
    use crate::runtime_flags::{
        duty_request_interrupted, duty_sleep_with, duty_wake_epoch, effective_gpu_share,
        gpu_share_generation,
    };
    #[cfg(test)]
    let _pacing = crate::chrome_trace::warm::Phase::new("completion", "duty pacing");
    // NOTE: read the generation first so a realtime transition between reads
    // interrupts the sleep instead of keeping the old, lower share.
    let generation = gpu_share_generation();
    let share = effective_gpu_share();
    if share >= 100 {
        #[cfg(test)]
        if TRACE_UNTHROTTLED_DUTY.get() {
            let busy = command_buffer_gpu_ns(command_buffer);
            DUTY_TRACE.with(|trace| {
                trace.borrow_mut().push((std::time::Instant::now(), busy));
            });
        }
        DUTY_DEBT.set(crate::runtime_flags::DutyDebt::default());
        return;
    }
    let wake = duty_wake_epoch();
    let busy = command_buffer_gpu_ns(command_buffer);
    #[cfg(test)]
    DUTY_TRACE.with(|trace| trace.borrow_mut().push((std::time::Instant::now(), busy)));
    let mut duty = DUTY_DEBT.get();
    let started = duty_clock_ns();
    let due = duty.plan(started, generation, busy, share);
    let interrupted = duty_sleep_with(due, std::thread::sleep, || {
        gpu_share_generation() != generation
            || duty_wake_epoch() != wake
            || duty_request_interrupted()
    });
    // The same clock dates the end of the sleep: the next plan credits the
    // wall time from here (GPU busy plus CPU idle).
    let settled = duty_clock_ns();
    duty.settle(settled, settled.saturating_sub(started), interrupted);
    DUTY_DEBT.set(duty);
}

/// `commit()` + `wait_until_completed()` + `ensure_completed`, centralizing the
/// **blocking CPU↔GPU synchronization point** (see plan: ~80-120/token).
/// Under `SARAGOSSA_RUST_DECODE_PROFILE`, counts the command buffer and times the
/// wait. Outside profiling: strictly the old behavior (commit+wait+ensure).
pub(crate) fn commit_and_wait(command_buffer: &metal::CommandBufferRef) -> Result<()> {
    commit_and_wait_measured::<false>(command_buffer, false).map(|_| ())
}

/// Timestamps remain absent on the ordinary, unmeasured path.
#[derive(Default)]
pub(crate) struct MeasuredWait {
    pub(crate) submission: Option<(std::time::Instant, std::time::Duration)>,
    pub(crate) started: Option<std::time::Instant>,
    pub(crate) elapsed: std::time::Duration,
    pub(crate) gpu: Option<(f64, f64)>,
}

/// Optionally isolate the blocking wait from submission and duty pacing.
#[inline]
pub(crate) fn commit_and_wait_measured<const MEASURE: bool>(
    command_buffer: &metal::CommandBufferRef,
    trace_submit: bool,
) -> Result<MeasuredWait> {
    use std::sync::atomic::Ordering::Relaxed;
    let submit_and_wait = || -> Result<MeasuredWait> {
        let submit = trace_submit.then(std::time::Instant::now);
        crate::thermal_guard::commit(command_buffer)?;
        let started = MEASURE.then(std::time::Instant::now);
        command_buffer.wait_until_completed();
        Ok(MeasuredWait {
            submission: submit.zip(started).map(|(from, to)| (from, to - from)),
            started,
            gpu: None,
            elapsed: started.map_or(std::time::Duration::ZERO, |start| start.elapsed()),
        })
    };
    if commit_components_enabled() {
        let label = COMMIT_LABEL.with(std::cell::Cell::get);
        let started = std::time::Instant::now();
        let elapsed = submit_and_wait()?;
        record_commit_component(label, started.elapsed().as_secs_f64());
        duty_pause(command_buffer);
        ensure_completed(command_buffer.status())?;
        return Ok(elapsed);
    }
    let elapsed = if decode_profile_enabled() {
        DECODE_PROFILE_CB.fetch_add(1, Relaxed);
        let started = std::time::Instant::now();
        let mut elapsed = submit_and_wait()?;
        DECODE_PROFILE_WAIT_NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        let (start, end) = command_buffer_gpu_times(command_buffer);
        DECODE_PROFILE_GPU_NS.fetch_add(((end - start).max(0.0) * 1e9) as u64, Relaxed);
        if MEASURE {
            elapsed.gpu = Some((start, end));
        }
        elapsed
    } else {
        submit_and_wait()?
    };
    duty_pause(command_buffer);
    ensure_completed(command_buffer.status())?;
    Ok(elapsed)
}

// The callback may panic: drain the GPU before the caller releases its leases.
struct DrainOnDrop<F: FnOnce()>(Option<F>);
impl<F: FnOnce()> Drop for DrainOnDrop<F> {
    fn drop(&mut self) {
        if let Some(drain) = self.0.take() {
            drain();
        }
    }
}

/// Flash-Next already ruled out command and component profiling at open.
/// Keep the submission guard, unwind drain and duty accounting identical.
pub(crate) fn submit_unobserved(
    command: &metal::CommandBufferRef,
    work: impl FnOnce(),
) -> Result<()> {
    crate::thermal_guard::commit(command)?;
    let drain = DrainOnDrop(Some(|| command.wait_until_completed()));
    work();
    drop(drain);
    duty_pause(command);
    ensure_completed(command.status())
}

pub(crate) fn commit_and_wait_with(
    command_buffer: &metal::CommandBufferRef,
    work: &mut dyn FnMut() -> bool,
) -> Result<bool> {
    commit_and_wait_with_measured::<false>(command_buffer, work, false)
        .map(|(keep_going, _)| keep_going)
}

/// The overlap callback runs before the wait and is never charged to it.
#[inline]
pub(crate) fn commit_and_wait_with_measured<const MEASURE: bool>(
    command_buffer: &metal::CommandBufferRef,
    work: &mut dyn FnMut() -> bool,
    trace_submit: bool,
) -> Result<(bool, MeasuredWait)> {
    use std::sync::atomic::Ordering::Relaxed;
    let components = commit_components_enabled();
    let started = std::time::Instant::now();
    if components {
        crate::thermal_guard::commit(command_buffer)?;
    } else {
        commit_nonblocking(command_buffer)?;
    }
    let drain = DrainOnDrop(Some(|| command_buffer.wait_until_completed()));
    let submission = trace_submit.then(|| (started, started.elapsed()));
    #[cfg(feature = "devtools")]
    crate::runtime_flags::pairwise::mark(crate::runtime_flags::pairwise::Hit::Overlap);
    let keep_going = work();
    let wait_started = std::time::Instant::now();
    drop(drain);
    let elapsed = if MEASURE {
        wait_started.elapsed()
    } else {
        std::time::Duration::ZERO
    };
    if components {
        record_commit_component(
            COMMIT_LABEL.with(std::cell::Cell::get),
            started.elapsed().as_secs_f64(),
        );
    } else if decode_profile_enabled() {
        DECODE_PROFILE_WAIT_NS.fetch_add(wait_started.elapsed().as_nanos() as u64, Relaxed);
    }
    duty_pause(command_buffer);
    ensure_completed(command_buffer.status())?;
    Ok((
        keep_going,
        MeasuredWait {
            submission,
            started: MEASURE.then_some(wait_started),
            elapsed,
            gpu: None,
        },
    ))
}

#[cfg(test)]
mod overlap_tests {
    use super::DrainOnDrop;
    #[test]
    fn submitted_work_is_drained_on_callback_unwind() {
        let drains = std::cell::Cell::new(0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _drain = DrainOnDrop(Some(|| drains.set(drains.get() + 1)));
            panic!("test callback unwind");
        }));
        assert!(result.is_err());
        assert_eq!(drains.get(), 1);
    }
}

// Campaign brick #5: breakdown of the GPU time (synchronous commit_and_wait) by
// prefill component, through a thread-local label. Gated by SARAGOSSA_RUST_TRACE_COMPONENTS.
thread_local! {
    static COMMIT_LABEL: std::cell::Cell<&'static str> = const { std::cell::Cell::new("other") };
}
#[allow(
    clippy::type_complexity,
    reason = "profiling map label → (total_ms, count) behind OnceLock<Mutex<…>>"
)]
static COMMIT_COMPONENTS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<&'static str, (f64, u64)>>,
> = std::sync::OnceLock::new();

/// Sets the label of the next `commit_and_wait` (no-op if tracing is disabled).
pub(crate) fn set_commit_label(label: &'static str) {
    if commit_components_enabled() {
        COMMIT_LABEL.with(|cell| cell.set(label));
    }
}

fn record_commit_component(label: &'static str, secs: f64) {
    let map =
        COMMIT_COMPONENTS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Ok(mut guard) = map.lock() {
        let entry = guard.entry(label).or_insert((0.0, 0));
        entry.0 += secs;
        entry.1 += 1;
    }
}

/// Prints the accumulated per-component breakdown (sorted by decreasing time).
pub fn dump_commit_components() {
    let Some(map) = COMMIT_COMPONENTS.get() else {
        return;
    };
    if let Ok(guard) = map.lock() {
        let mut rows: Vec<(&'static str, f64, u64)> =
            guard.iter().map(|(k, (t, n))| (*k, *t, *n)).collect();
        rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let total: f64 = rows.iter().map(|r| r.1).sum();
        for (label, secs, n) in rows {
            eprintln!(
                "[components] {label}: {:.0} ms ({n} CB, {:.0}%)",
                secs * 1.0e3,
                if total > 0.0 {
                    100.0 * secs / total
                } else {
                    0.0
                }
            );
        }
        eprintln!("[components] TOTAL commit+wait: {:.0} ms", total * 1.0e3);
    }
}

pub(crate) fn commit_nonblocking(command_buffer: &metal::CommandBufferRef) -> Result<()> {
    use std::sync::atomic::Ordering::Relaxed;
    if decode_profile_enabled() {
        DECODE_PROFILE_CB.fetch_add(1, Relaxed);
    }
    crate::thermal_guard::commit(command_buffer)
}

pub(crate) fn wait_for_completion(command_buffer: &metal::CommandBufferRef) -> Result<()> {
    use std::sync::atomic::Ordering::Relaxed;
    if decode_profile_enabled() {
        let started = std::time::Instant::now();
        command_buffer.wait_until_completed();
        DECODE_PROFILE_WAIT_NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    } else {
        command_buffer.wait_until_completed();
    }
    duty_pause(command_buffer);
    ensure_completed(command_buffer.status())
}
