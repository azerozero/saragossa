//! Barrières, fins d'encodage et synchronisation des command buffers Metal.

use super::profiling::{DECODE_PROFILE_CB, DECODE_PROFILE_GPU_NS, DECODE_PROFILE_WAIT_NS};
use super::*;
use crate::runtime_flags::env_flag;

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

/// Durée GPU d'un command buffer terminé (`GPUEndTime - GPUStartTime`), en ns.
#[allow(
    unsafe_code,
    reason = "metal-rs 0.33 n'expose pas GPUStartTime ni GPUEndTime"
)]
pub(crate) fn command_buffer_gpu_ns(command_buffer: &metal::CommandBufferRef) -> u64 {
    type TimeGetter = unsafe extern "C" fn(*mut Object, Sel) -> f64;
    static START: OnceLock<Sel> = OnceLock::new();
    static END: OnceLock<Sel> = OnceLock::new();

    unsafe extern "C" {
        fn objc_msgSend();
    }

    // SAFETY: `command_buffer` est un `id<MTLCommandBuffer>` valide et terminé ;
    // `GPUStartTime` et `GPUEndTime` sont des propriétés `CFTimeInterval`
    // (double) sans argument, disponibles depuis macOS 10.15. Sur arm64,
    // `objc_msgSend` renvoie un double dans d0 sans variante `fpret`.
    let (start, end) = unsafe {
        let send: TimeGetter = std::mem::transmute(objc_msgSend as *const ());
        let object = command_buffer.as_ptr().cast::<Object>();
        let start = *START.get_or_init(|| sel_registerName(c"GPUStartTime".as_ptr()));
        let end = *END.get_or_init(|| sel_registerName(c"GPUEndTime".as_ptr()));
        (send(object, start), send(object, end))
    };
    ((end - start).max(0.0) * 1e9) as u64
}

#[allow(
    unsafe_code,
    reason = "metal-rs 0.29 n'expose pas memoryBarrierWithScope pour compute"
)]
pub(crate) fn memory_barrier_buffers(encoder: &ComputeCommandEncoderRef) {
    const MTL_BARRIER_SCOPE_BUFFERS: NSUInteger = 1 << 0;
    type MemoryBarrierWithScope = unsafe extern "C" fn(*mut Object, Sel, NSUInteger);
    static MEMORY_BARRIER_SCOPE_SELECTOR: OnceLock<Sel> = OnceLock::new();

    unsafe extern "C" {
        fn objc_msgSend();
    }

    // SAFETY: `encoder` est un `id<MTLComputeCommandEncoder>` valide fourni par
    // metal-rs ; `MTLBarrierScopeBuffers` vaut `1 << 0` dans les headers Metal et
    // la méthode est disponible depuis macOS 10.14. Le cast de `objc_msgSend`
    // correspond exactement à `-[MTLComputeCommandEncoder memoryBarrierWithScope:]`.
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
    reason = "metal-rs 0.29 n'expose pas memoryBarrierWithResources:count: pour compute"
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

    // SAFETY: `encoder` est un `id<MTLComputeCommandEncoder>` valide et
    // chaque entree de `buffers` est un `id<MTLBuffer>` valide vivant au moins
    // jusqu'a la fin de l'encodage courant. La signature correspond a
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
    /// Report du sommeil `--gpu-share` de ce thread (voir `DutyDebt`).
    static DUTY_DEBT: std::cell::Cell<crate::runtime_flags::DutyDebt> =
        std::cell::Cell::new(crate::runtime_flags::DutyDebt::default());
}

/// Horloge monotone du report, en ns depuis le premier command buffer bridé.
fn duty_clock_ns() -> u64 {
    static ORIGIN: OnceLock<std::time::Instant> = OnceLock::new();
    let elapsed = ORIGIN.get_or_init(std::time::Instant::now).elapsed();
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

/// Rapport cyclique `--gpu-share` : dort `busy * (100 / share - 1)` après un
/// command buffer terminé, en reportant l'écart entre sommeil dû et sommeil
/// effectif (`DutyDebt`). Un changement de réglage interrompt le sommeil et
/// efface le report. À 100 (défaut), un chargement atomique et l'oubli du
/// report local au thread.
pub(crate) fn duty_pause(command_buffer: &metal::CommandBufferRef) {
    use crate::runtime_flags::{effective_gpu_share, gpu_share_generation};
    // Génération lue avant la part : une fin de temps réel entre les deux
    // lectures coupe le sommeil au lieu de le laisser courir à la part basse.
    let generation = gpu_share_generation();
    let share = effective_gpu_share();
    if share >= 100 {
        DUTY_DEBT.set(crate::runtime_flags::DutyDebt::default());
        return;
    }
    let busy = command_buffer_gpu_ns(command_buffer);
    let mut duty = DUTY_DEBT.get();
    let mut left = duty.plan(duty_clock_ns(), generation, busy, share);
    let started = std::time::Instant::now();
    let mut interrupted = false;
    // Tranches de 20 ms : un nouveau réglage (retour à 100 compris) coupe court.
    while left > 0 {
        if gpu_share_generation() != generation {
            interrupted = true;
            break;
        }
        let slice = left.min(20_000_000);
        std::thread::sleep(std::time::Duration::from_nanos(slice));
        left -= slice;
    }
    let slept = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    duty.settle(duty_clock_ns(), slept, interrupted);
    DUTY_DEBT.set(duty);
}

/// `commit()` + `wait_until_completed()` + `ensure_completed`, centralisant le
/// **point de synchronisation CPU↔GPU bloquant** (cf. plan : ~80-120/token).
/// Sous `SARAGOSSA_RUST_DECODE_PROFILE`, compte le command buffer et chronomètre le
/// wait. Hors profil : strictement l'ancien comportement (commit+wait+ensure).
pub(crate) fn commit_and_wait(command_buffer: &metal::CommandBufferRef) -> Result<()> {
    use std::sync::atomic::Ordering::Relaxed;
    if commit_components_enabled() {
        let label = COMMIT_LABEL.with(std::cell::Cell::get);
        let started = std::time::Instant::now();
        crate::thermal_guard::commit(command_buffer)?;
        command_buffer.wait_until_completed();
        record_commit_component(label, started.elapsed().as_secs_f64());
        duty_pause(command_buffer);
        return ensure_completed(command_buffer.status());
    }
    if decode_profile_enabled() {
        DECODE_PROFILE_CB.fetch_add(1, Relaxed);
        let started = std::time::Instant::now();
        crate::thermal_guard::commit(command_buffer)?;
        command_buffer.wait_until_completed();
        DECODE_PROFILE_WAIT_NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        DECODE_PROFILE_GPU_NS.fetch_add(command_buffer_gpu_ns(command_buffer), Relaxed);
    } else {
        crate::thermal_guard::commit(command_buffer)?;
        command_buffer.wait_until_completed();
    }
    duty_pause(command_buffer);
    ensure_completed(command_buffer.status())
}

// Le callback peut paniquer : drainer le GPU avant que l'appelant rende ses baux.
struct DrainOnDrop<F: FnOnce()>(Option<F>);
impl<F: FnOnce()> Drop for DrainOnDrop<F> {
    fn drop(&mut self) {
        if let Some(drain) = self.0.take() {
            drain();
        }
    }
}

pub(crate) fn commit_and_wait_with(
    command_buffer: &metal::CommandBufferRef,
    work: &mut dyn FnMut() -> bool,
) -> Result<bool> {
    use std::sync::atomic::Ordering::Relaxed;
    let components = commit_components_enabled();
    let started = std::time::Instant::now();
    if components {
        crate::thermal_guard::commit(command_buffer)?;
    } else {
        commit_nonblocking(command_buffer)?;
    }
    let drain = DrainOnDrop(Some(|| command_buffer.wait_until_completed()));
    #[cfg(feature = "devtools")]
    crate::runtime_flags::pairwise::mark(crate::runtime_flags::pairwise::Hit::Overlap);
    let keep_going = work();
    let wait_started = std::time::Instant::now();
    drop(drain);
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
    Ok(keep_going)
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

// Brick #5 campagne : ventilation du temps GPU (commit_and_wait synchrone) par
// composant du prefill, via un label thread-local. Gaté SARAGOSSA_RUST_TRACE_COMPONENTS.
thread_local! {
    static COMMIT_LABEL: std::cell::Cell<&'static str> = const { std::cell::Cell::new("other") };
}
#[allow(
    clippy::type_complexity,
    reason = "map de profilage label → (cumul_ms, count) derrière OnceLock<Mutex<…>>"
)]
static COMMIT_COMPONENTS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<&'static str, (f64, u64)>>,
> = std::sync::OnceLock::new();

pub(crate) fn commit_components_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TRACE_COMPONENTS", false))
}

/// Fixe le label du prochain `commit_and_wait` (no-op si le traçage est désactivé).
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

/// Imprime la ventilation par composant accumulée (triée par temps décroissant).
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
