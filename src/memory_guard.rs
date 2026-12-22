//! Predictive memory guard shared by the Saragossa paths.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
#[cfg(target_os = "macos")]
use std::{thread, time::Duration};

use thiserror::Error;

type FootprintProbe = Arc<dyn Fn() -> Option<u64> + Send + Sync>;

/// macOS memory pressure level observed by the watcher.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemoryPressureLevel {
    /// Pression normale.
    Normal,
    /// High pressure: purge the opportunistic caches.
    Warn,
    /// Critical pressure: purge all registered caches.
    Critical,
}

/// Level passed to the purge callbacks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PurgePressure {
    /// Purge opportuniste.
    Warn,
    /// Purge maximale.
    Critical,
}

/// Result of a purge callback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PurgeOutcome {
    /// Nothing was purgeable.
    Empty,
    /// An entry was purged.
    Purged {
        /// Estimated freed size, if known.
        bytes: u64,
    },
}

/// Summary of a completed purge.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PurgeReport {
    /// Stable name of the purgeable.
    pub name: String,
    /// Estimated freed size, if known.
    pub bytes: u64,
}

/// Ordered registry of purge callbacks.
pub struct PurgeRegistry<'a, Ctx = ()> {
    next_id: u64,
    entries: Vec<PurgeableEntry<'a, Ctx>>,
}

type PurgeCallback<'a, Ctx> = dyn FnMut(&mut Ctx, PurgePressure) -> PurgeOutcome + Send + 'a;

struct PurgeableEntry<'a, Ctx> {
    id: u64,
    order: i32,
    name: String,
    callback: Box<PurgeCallback<'a, Ctx>>,
}

impl<'a, Ctx> Default for PurgeRegistry<'a, Ctx> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a, Ctx> PurgeRegistry<'a, Ctx> {
    /// Builds an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_id: 1,
            entries: Vec::new(),
        }
    }

    /// Registers or replaces a named purgeable.
    pub fn register(
        &mut self,
        order: i32,
        name: impl Into<String>,
        callback: impl FnMut(&mut Ctx, PurgePressure) -> PurgeOutcome + Send + 'a,
    ) -> u64 {
        let name = name.into();
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.name == name) {
            entry.order = order;
            entry.callback = Box::new(callback);
            return entry.id;
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.entries.push(PurgeableEntry {
            id,
            order,
            name,
            callback: Box::new(callback),
        });
        id
    }

    /// Removes a purgeable by identifier.
    pub fn unregister(&mut self, id: u64) -> bool {
        let Some(index) = self.entries.iter().position(|entry| entry.id == id) else {
            return false;
        };
        self.entries.remove(index);
        true
    }

    /// Triggers the first purgeable that frees something.
    pub fn purge_one(&mut self, ctx: &mut Ctx, pressure: PurgePressure) -> Option<PurgeReport> {
        self.entries.sort_by_key(|entry| (entry.order, entry.id));
        for entry in &mut self.entries {
            let PurgeOutcome::Purged { bytes } = (entry.callback)(ctx, pressure) else {
                continue;
            };
            return Some(PurgeReport {
                name: entry.name.clone(),
                bytes,
            });
        }
        None
    }

    /// Triggers each purgeable once, in order.
    pub fn purge_all_once(&mut self, ctx: &mut Ctx, pressure: PurgePressure) -> Vec<PurgeReport> {
        self.entries.sort_by_key(|entry| (entry.order, entry.id));
        self.entries
            .iter_mut()
            .filter_map(|entry| match (entry.callback)(ctx, pressure) {
                PurgeOutcome::Empty => None,
                PurgeOutcome::Purged { bytes } => Some(PurgeReport {
                    name: entry.name.clone(),
                    bytes,
                }),
            })
            .collect()
    }
}

/// Purgeable registry usable by a watcher thread.
pub type SharedPurgeRegistry = Arc<Mutex<PurgeRegistry<'static, ()>>>;

/// Candidate ceilings of the memory guard.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MemoryLimits {
    /// Explicit static ceiling or host fallback at 90 %.
    pub static_cap: Option<u64>,
    /// Total host RAM.
    pub host_memory: Option<u64>,
    /// Margin to keep outside the process.
    pub headroom_bytes: u64,
    /// Recommended Metal working set.
    pub metal_cap: Option<u64>,
}

impl MemoryLimits {
    /// Computes the effective ceiling.
    #[must_use]
    pub fn effective_limit(&self) -> Option<u64> {
        [self.static_cap, self.dynamic_cap(), self.metal_cap]
            .into_iter()
            .flatten()
            .filter(|limit| *limit > 0)
            .min()
    }

    /// Computes the dynamic host ceiling minus the margin.
    #[must_use]
    pub fn dynamic_cap(&self) -> Option<u64> {
        self.host_memory
            .map(|bytes| bytes.saturating_sub(self.headroom_bytes))
    }
}

/// Current memory projection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MemoryProjection {
    /// Empreinte process actuelle.
    pub current: u64,
    /// Load reservations in progress.
    pub reserved: u64,
    /// Requested amount to project.
    pub requested: u64,
    /// Projected footprint.
    pub projected: u64,
    /// Plafond retenu.
    pub limit: u64,
    /// Budget available before the request.
    pub available: u64,
}

/// Memory refusal error.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[error(
    "insufficient memory: needs {} more, {} left under the limit of {} (current footprint {}, short by {}); close applications, pick a stronger quantization or a smaller model, or shorten the context (prompt, max_tokens); SARAGOSSA_MEMORY_GUARD=0 forces loading at the risk of swapping or a macOS kill",
    human_bytes(*.requested),
    human_bytes(*.available),
    human_bytes(*.limit),
    human_bytes(*.current),
    human_bytes(.projected.saturating_sub(*.limit))
)]
pub struct MemoryGuardError {
    /// Empreinte process actuelle.
    pub current: u64,
    /// Load reservations in progress.
    pub reserved: u64,
    /// Refused request.
    pub requested: u64,
    /// Projected footprint.
    pub projected: u64,
    /// Plafond effectif.
    pub limit: u64,
    /// Budget available before the request.
    pub available: u64,
}

impl From<MemoryProjection> for MemoryGuardError {
    fn from(projection: MemoryProjection) -> Self {
        Self {
            current: projection.current,
            reserved: projection.reserved,
            requested: projection.requested,
            projected: projection.projected,
            limit: projection.limit,
            available: projection.available,
        }
    }
}

/// Predictive memory guard.
#[derive(Clone)]
pub struct MemoryGuard {
    inner: Arc<MemoryGuardInner>,
}

struct MemoryGuardInner {
    enabled: bool,
    limits: MemoryLimits,
    reserved: AtomicU64,
    footprint: FootprintProbe,
}

impl fmt::Debug for MemoryGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemoryGuard")
            .field("enabled", &self.inner.enabled)
            .field("limits", &self.inner.limits)
            .field("reserved", &self.inner.reserved.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl MemoryGuard {
    /// Builds the process-wide guard.
    #[must_use]
    pub fn process() -> Self {
        Self::from_runtime_flags(
            crate::runtime_flags::memory_guard_enabled(),
            crate::runtime_flags::memory_static_cap_bytes().or_else(host_memory_cap_bytes),
            crate::runtime_flags::memory_headroom_bytes(),
        )
    }

    /// Builds the guard used by `saragossa serve`.
    #[must_use]
    pub fn serve() -> Self {
        Self::from_runtime_flags(
            crate::runtime_flags::serve_oom_guard_enabled(),
            crate::runtime_flags::serve_memory_static_cap_bytes().or_else(host_memory_cap_bytes),
            crate::runtime_flags::serve_memory_headroom_bytes(),
        )
    }

    /// Builds a guard from the real system ceilings.
    #[must_use]
    pub fn from_runtime_flags(enabled: bool, static_cap: Option<u64>, headroom_bytes: u64) -> Self {
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let enabled = {
            if enabled {
                log_warn(format_args!(
                    "memory guard disabled: process memory measurement unavailable on this platform"
                ));
            }
            false
        };
        Self::from_limits(
            enabled,
            MemoryLimits {
                static_cap,
                host_memory: host_memory_bytes(),
                headroom_bytes,
                metal_cap: recommended_metal_working_set_bytes(),
            },
            Arc::new(process_footprint_bytes),
        )
    }

    /// Builds a testable guard from explicit ceilings.
    #[must_use]
    pub fn from_limits(enabled: bool, limits: MemoryLimits, footprint: FootprintProbe) -> Self {
        Self {
            inner: Arc::new(MemoryGuardInner {
                enabled,
                limits,
                reserved: AtomicU64::new(0),
                footprint,
            }),
        }
    }

    /// Returns a disabled guard.
    #[must_use]
    pub fn disabled() -> Self {
        Self::from_limits(
            false,
            MemoryLimits {
                static_cap: None,
                host_memory: None,
                headroom_bytes: 0,
                metal_cap: None,
            },
            Arc::new(|| None),
        )
    }

    /// Computes the current effective ceiling.
    #[must_use]
    pub fn limit_bytes(&self) -> Option<u64> {
        self.inner.limits.effective_limit()
    }

    /// Returns the current projection.
    pub fn projection(&self, requested: u64) -> Option<MemoryProjection> {
        let reserved = self.inner.reserved.load(Ordering::Relaxed);
        self.projection_with_reserved(requested, reserved)
    }

    fn projection_with_reserved(&self, requested: u64, reserved: u64) -> Option<MemoryProjection> {
        if !self.inner.enabled {
            return None;
        }
        let current = (self.inner.footprint)()?;
        let limit = self.limit_bytes()?;
        let before_request = current.saturating_add(reserved);
        let projected = before_request.saturating_add(requested);
        Some(MemoryProjection {
            current,
            reserved,
            requested,
            projected,
            limit,
            available: limit.saturating_sub(before_request),
        })
    }

    /// Returns `true` if the projection exceeds the ceiling.
    pub fn projection_over_limit(&self, requested: u64) -> Option<MemoryProjection> {
        let projection = self.projection(requested)?;
        (projection.projected > projection.limit).then_some(projection)
    }

    /// Refuses the request if it would exceed the effective ceiling.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryGuardError`] if the request exceeds the ceiling.
    pub fn check_allocation(&self, requested: u64) -> Result<(), MemoryGuardError> {
        match self.projection_over_limit(requested) {
            Some(projection) => Err(projection.into()),
            None => Ok(()),
        }
    }

    /// Temporarily reserves a projected allocation.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryGuardError`] if the reservation would exceed the ceiling.
    pub fn reserve_allocation(
        &self,
        requested: u64,
    ) -> Result<MemoryReservation, MemoryGuardError> {
        if requested == 0 || !self.inner.enabled {
            return Ok(MemoryReservation::noop());
        }
        loop {
            // NOTE: the projection MUST be validated with the exact value of
            // `reserved` that the compare_exchange will commit; otherwise two
            // concurrent reservations (STT/TTS/LLM loaded in parallel at
            // boot) each validate against the state before the other and
            // transiently over-reserve the budget.
            let current = self.inner.reserved.load(Ordering::Relaxed);
            if let Some(projection) = self.projection_with_reserved(requested, current) {
                if projection.projected > projection.limit {
                    return Err(projection.into());
                }
            }
            let next = current.saturating_add(requested);
            if self
                .inner
                .reserved
                .compare_exchange(current, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return Ok(MemoryReservation {
                    guard: Some(self.clone()),
                    bytes: requested,
                });
            }
        }
    }

    fn release_reservation(&self, bytes: u64) {
        let mut current = self.inner.reserved.load(Ordering::Relaxed);
        loop {
            let next = current.saturating_sub(bytes);
            match self.inner.reserved.compare_exchange(
                current,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }
}

/// RAII reservation of a projected load.
#[derive(Debug)]
pub struct MemoryReservation {
    guard: Option<MemoryGuard>,
    bytes: u64,
}

impl MemoryReservation {
    fn noop() -> Self {
        Self {
            guard: None,
            bytes: 0,
        }
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        if let Some(guard) = self.guard.as_ref() {
            guard.release_reservation(self.bytes);
        }
    }
}

/// Returns the process-wide memory guard.
pub fn process_memory_guard() -> &'static MemoryGuard {
    static GUARD: OnceLock<MemoryGuard> = OnceLock::new();
    GUARD.get_or_init(MemoryGuard::process)
}

/// Returns the process-wide purgeable registry.
pub fn process_purge_registry() -> SharedPurgeRegistry {
    static REGISTRY: OnceLock<SharedPurgeRegistry> = OnceLock::new();
    Arc::clone(REGISTRY.get_or_init(|| Arc::new(Mutex::new(PurgeRegistry::new()))))
}

/// Starts the global memory pressure watcher if possible.
pub fn ensure_process_memory_pressure_watcher() {
    static WATCHER: OnceLock<Option<MemoryPressureWatcher>> = OnceLock::new();
    let _ = WATCHER.get_or_init(|| start_memory_pressure_watcher(process_purge_registry()));
}

/// Memory pressure watch thread.
#[derive(Debug)]
pub struct MemoryPressureWatcher {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for MemoryPressureWatcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Starts a macOS memory pressure watcher.
#[cfg(target_os = "macos")]
#[must_use]
pub fn start_memory_pressure_watcher(
    registry: SharedPurgeRegistry,
) -> Option<MemoryPressureWatcher> {
    if !crate::runtime_flags::memory_guard_enabled() {
        return None;
    }
    match read_memory_pressure_level() {
        Ok(_) => {}
        Err(_) => {
            log_info(format_args!(
                "memory pressure watcher disabled: sysctl unavailable"
            ));
            return None;
        }
    }
    let stop = Arc::new(AtomicBool::new(false));
    let thread_stop = Arc::clone(&stop);
    let handle = thread::Builder::new()
        .name("saragossa-memory-pressure".to_string())
        .spawn(move || {
            while !thread_stop.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_secs(2));
                match read_memory_pressure_level() {
                    Ok(MemoryPressureLevel::Normal) => {}
                    Ok(MemoryPressureLevel::Warn) => {
                        if let Ok(mut registry) = registry.lock() {
                            let report = registry.purge_one(&mut (), PurgePressure::Warn);
                            match report {
                                Some(report) => log_info(format_args!(
                                    "pression WARN: purgeable={} bytes={}",
                                    report.name, report.bytes
                                )),
                                None => {
                                    log_info(format_args!("WARN pressure: no purgeable available"))
                                }
                            }
                        }
                    }
                    Ok(MemoryPressureLevel::Critical) => {
                        if let Ok(mut registry) = registry.lock() {
                            let reports = registry.purge_all_once(&mut (), PurgePressure::Critical);
                            let bytes = reports.iter().map(|report| report.bytes).sum::<u64>();
                            log_warn(format_args!(
                                "pression CRITICAL: purgeables={} bytes={}",
                                reports.len(),
                                bytes
                            ));
                        }
                    }
                    Err(_) => {
                        log_info(format_args!(
                            "memory pressure watcher stopped: sysctl unavailable"
                        ));
                        break;
                    }
                }
            }
        })
        .ok()?;
    Some(MemoryPressureWatcher {
        stop,
        handle: Some(handle),
    })
}

/// The pressure watcher stays macOS-only; the Linux guard is predictive.
#[cfg(not(target_os = "macos"))]
#[must_use]
pub fn start_memory_pressure_watcher(
    _registry: SharedPurgeRegistry,
) -> Option<MemoryPressureWatcher> {
    None
}

/// Formats a size in bytes as GiB (or MiB below 1 GiB), human-readable.
#[must_use]
pub fn human_bytes(bytes: u64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    // NOTE: the f64 precision loss beyond 2^53 bytes has no effect
    // on a one-decimal display.
    #[allow(clippy::cast_precision_loss)]
    let value = bytes as f64;
    if value >= GIB {
        format!("{:.1} GiB", value / GIB)
    } else {
        format!("{:.1} MiB", value / MIB)
    }
}

/// Lower bound of the K/V of a prompt of `tokens` tokens, in bytes.
///
/// `layers` gives, per attention layer, its K/V width (`kv_heads ×
/// head_dim`) and its optional sliding window. Each value counts
/// `element_bytes` (2 for the default prefill bf16 K/V). Deliberate lower
/// bound: scratch, activations and mirrors are not counted, so as to
/// never refuse a prompt that would fit.
#[must_use]
pub fn prompt_kv_bytes(
    tokens: usize,
    layers: impl IntoIterator<Item = (usize, Option<usize>)>,
    element_bytes: usize,
) -> u64 {
    layers
        .into_iter()
        .map(|(kv_dim, window)| {
            let rows = window.map_or(tokens, |window| window.min(tokens));
            let bytes = rows
                .saturating_mul(kv_dim)
                .saturating_mul(2)
                .saturating_mul(element_bytes);
            u64::try_from(bytes).unwrap_or(u64::MAX)
        })
        .fold(0_u64, u64::saturating_add)
}

/// Live K/V bytes for one layer of a resident extension. A fresh destination
/// holds the copied prefix and suffix at the storage precision. In place,
/// bf16 publishes a shared view, while f32 keeps both the newly written
/// reserve and its owned CPU readback live after the claim is released.
#[cfg(any(gpu_metal, test))]
pub(crate) fn extension_kv_bytes(
    suffix: usize,
    kv_dim: usize,
    fresh_rows: Option<usize>,
    bf16_store: bool,
) -> u64 {
    let width = match (fresh_rows, bf16_store) {
        (_, true) => size_of::<u16>(),
        (Some(_), false) => size_of::<f32>(),
        (None, false) => 2 * size_of::<f32>(),
    };
    prompt_kv_bytes(fresh_rows.unwrap_or(suffix), [(kv_dim, None)], width)
}

/// Estimates the size of a model's top-level safetensors.
#[must_use]
pub fn estimate_model_bytes(path: &Path) -> u64 {
    model_safetensor_bytes(path).unwrap_or(0)
}

/// Recursively estimates the size of the safetensors under a path.
#[must_use]
pub fn estimate_safetensor_tree_bytes(path: &Path) -> u64 {
    if path.is_file() {
        return safetensor_file_bytes(path).unwrap_or(0);
    }
    let mut total = 0_u64;
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    for entry in entries.flatten() {
        total = total.saturating_add(estimate_safetensor_tree_bytes(&entry.path()));
    }
    total
}

/// Estimates the cumulative size of a list of files.
#[must_use]
pub fn estimate_paths_bytes(paths: &[PathBuf]) -> u64 {
    paths
        .iter()
        .filter_map(|path| fs::metadata(path).ok())
        .map(|metadata| metadata.len())
        .fold(0_u64, u64::saturating_add)
}

fn model_safetensor_bytes(path: &Path) -> Option<u64> {
    let entries = fs::read_dir(path).ok()?;
    let mut total = 0_u64;
    for entry in entries {
        let entry = entry.ok()?;
        total = total.saturating_add(safetensor_file_bytes(&entry.path()).unwrap_or(0));
    }
    Some(total)
}

fn safetensor_file_bytes(path: &Path) -> Option<u64> {
    let is_safetensor = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension == "safetensors");
    if is_safetensor {
        fs::metadata(path).ok().map(|metadata| metadata.len())
    } else {
        None
    }
}

fn host_memory_cap_bytes() -> Option<u64> {
    host_memory_bytes().map(|bytes| bytes.saturating_mul(9) / 10)
}

#[cfg(target_os = "macos")]
pub(crate) fn host_memory_bytes() -> Option<u64> {
    command_stdout("sysctl", &["-n", "hw.memsize"]).and_then(|text| text.trim().parse().ok())
}

#[cfg(target_os = "linux")]
pub(crate) fn host_memory_bytes() -> Option<u64> {
    proc_kib_field(&fs::read_to_string("/proc/meminfo").ok()?, "MemTotal")
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub(crate) fn host_memory_bytes() -> Option<u64> {
    None
}

/// The procfs counters carry the kB unit but count kibibytes.
#[cfg(any(target_os = "linux", test))]
fn proc_kib_field(text: &str, name: &str) -> Option<u64> {
    let value = text.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        (key == name).then_some(value)
    })?;
    let mut fields = value.split_whitespace();
    let kib = fields.next()?.parse::<u64>().ok()?;
    if fields.next()? != "kB" || fields.next().is_some() {
        return None;
    }
    kib.checked_mul(1024)
}

#[cfg(target_os = "macos")]
fn command_stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).to_string())
}

#[cfg(gpu_metal)]
fn recommended_metal_working_set_bytes() -> Option<u64> {
    metal::Device::system_default().map(|device| device.recommended_max_working_set_size())
}

#[cfg(not(gpu_metal))]
fn recommended_metal_working_set_bytes() -> Option<u64> {
    None
}

#[cfg(target_os = "macos")]
#[allow(
    unsafe_code,
    reason = "FFI Mach task_info: reads the process phys_footprint for the memory guard"
)]
/// Reads the process `phys_footprint` (what macOS counts for memory
/// pressure, Metal buffers included); `None` outside macOS or if Mach fails.
pub fn process_footprint_bytes() -> Option<u64> {
    use mach_sys::kern_return::KERN_SUCCESS;
    use mach_sys::message::mach_msg_type_number_t;
    use mach_sys::task::task_info;
    use mach_sys::task_info::{task_info_t, task_vm_info, TASK_VM_INFO, TASK_VM_INFO_COUNT};
    use mach_sys::traps::mach_task_self;

    let mut info = task_vm_info::default();
    let mut count: mach_msg_type_number_t = TASK_VM_INFO_COUNT;
    // SAFETY: `info` pointe vers un buffer `task_vm_info` valide, `count` vaut
    // the word count Mach expects, and `mach_task_self` designates the current
    // process without transferring ownership.
    let result = unsafe {
        task_info(
            mach_task_self(),
            TASK_VM_INFO,
            &mut info as *mut task_vm_info as task_info_t,
            &mut count,
        )
    };
    (result == KERN_SUCCESS).then_some(info.phys_footprint)
}

#[cfg(target_os = "linux")]
/// Reads the process resident memory from procfs (swapped-out pages excluded).
pub fn process_footprint_bytes() -> Option<u64> {
    proc_kib_field(&fs::read_to_string("/proc/self/status").ok()?, "VmRSS")
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
/// No process memory measurement available on this platform.
pub fn process_footprint_bytes() -> Option<u64> {
    None
}

#[cfg(target_os = "macos")]
#[allow(
    unsafe_code,
    reason = "FFI sysctlbyname: reads the macOS memory pressure level"
)]
fn read_memory_pressure_level() -> Result<MemoryPressureLevel, ()> {
    use std::os::raw::{c_char, c_int, c_void};

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }

    let mut level: c_int = 0;
    let mut len = std::mem::size_of::<c_int>();
    // SAFETY: the name is a static NUL-terminated C string, `level` and `len`
    // point to buffers valid for the sysctl write, and no
    // new buffer is supplied (`newp` null, `newlen` zero).
    let result = unsafe {
        sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            &mut level as *mut c_int as *mut c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if result != 0 || len != std::mem::size_of::<c_int>() {
        return Err(());
    }
    Ok(match level {
        value if value >= 4 => MemoryPressureLevel::Critical,
        2 | 3 => MemoryPressureLevel::Warn,
        _ => MemoryPressureLevel::Normal,
    })
}

#[cfg(target_os = "macos")]
fn log_info(args: fmt::Arguments<'_>) {
    stderrln!("info: saragossa memory_guard: {args}");
}

#[cfg(not(target_os = "linux"))]
fn log_warn(args: fmt::Arguments<'_>) {
    stderrln!("warn: saragossa memory_guard: {args}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    fn guard(current: Arc<AtomicU64>, limits: MemoryLimits) -> MemoryGuard {
        MemoryGuard::from_limits(
            true,
            limits,
            Arc::new(move || Some(current.load(Ordering::Relaxed))),
        )
    }

    #[test]
    fn procfs_memory_fields_validate_keys_units_and_overflow() {
        let text = "MemTotal:  1234 kB\nMemAvailable: 456 kB\nVmRSS: 78 kB\n";
        assert_eq!(proc_kib_field(text, "MemTotal"), Some(1234 * 1024));
        assert_eq!(proc_kib_field(text, "VmRSS"), Some(78 * 1024));
        assert_eq!(proc_kib_field(text, "Mem"), None);
        for invalid in [
            "MemTotal: nope kB",
            "MemTotal: 1 MB",
            "MemTotal: 1",
            "MemTotal: 1 kB extra",
            "MemTotal: 18446744073709551615 kB",
        ] {
            assert_eq!(proc_kib_field(invalid, "MemTotal"), None);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_memory_probes_support_a_projection() {
        let host = host_memory_bytes().expect("invariant: procfs fournit MemTotal");
        let rss = process_footprint_bytes().expect("invariant: procfs fournit VmRSS");
        assert!(host > 0 && rss > 0);
        let guard = MemoryGuard::from_runtime_flags(true, Some(host), 0);
        assert!(guard.projection(1).is_some());
    }

    #[cfg(windows)]
    #[test]
    fn windows_system_guard_is_disabled_even_with_an_explicit_cap() {
        let guard = MemoryGuard::from_runtime_flags(true, Some(1), 0);
        assert!(!guard.inner.enabled);
        assert!(guard.projection(u64::MAX).is_none());
        assert!(guard.check_allocation(u64::MAX).is_ok());
        assert!(
            start_memory_pressure_watcher(Arc::new(Mutex::new(PurgeRegistry::new()))).is_none()
        );
    }

    #[test]
    fn insufficient_memory_message_names_need_budget_and_remedies() {
        const GIB: u64 = 1 << 30;
        // A 27B 4-bit (~15 GiB) on a 16 GB Mac: Metal ceiling ~10.7 GiB.
        let guard = guard(
            Arc::new(AtomicU64::new(GIB / 2)),
            MemoryLimits {
                static_cap: None,
                host_memory: Some(16 * GIB),
                headroom_bytes: 2 * GIB,
                metal_cap: Some(10 * GIB + 7 * GIB / 10),
            },
        );
        let message = guard
            .check_allocation(15 * GIB)
            .expect_err("invariant: 15 GiB do not fit under 10.7 GiB")
            .to_string();
        for expected in [
            "needs 15.0 GiB more",
            "10.2 GiB left",
            "limit of 10.7 GiB",
            "short by 4.8 GiB",
            "stronger quantization",
            "shorten the context",
            "SARAGOSSA_MEMORY_GUARD=0",
        ] {
            assert!(
                message.contains(expected),
                "{expected:?} missing from {message:?}"
            );
        }
    }

    /// Cases that run on M5 Max 128 GB (measured: 256k at a 38 GB peak):
    /// weights + bf16 prefill K/V + unadopted bf16 arena stay far from the
    /// lowest plausible ceiling (Metal working set ~96 GiB).
    #[test]
    fn m5_max_long_context_budgets_stay_under_the_cap() {
        const GIB: u64 = 1 << 30;
        const CAP: u64 = 96 * GIB;
        let tokens = 262_144;
        // (name, weights GiB, global layers, kv_dim, sliding layers, window)
        let cases = [
            ("Qwen3.8-27B 4 bits", 15.2, 16, 4 * 256, 0, 0),
            ("Qwen3.6-35B-A3B 4 bits", 19.0, 10, 2 * 256, 0, 0),
            ("flint int4", 21.0, 14, 4 * 128, 35, 513),
        ];
        for (name, weights_gib, full, kv_dim, sliding, window) in cases {
            let layers = std::iter::repeat_n((kv_dim, None), full)
                .chain(std::iter::repeat_n((kv_dim, Some(window)), sliding));
            let kv = prompt_kv_bytes(tokens, layers, 2);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let weights = (weights_gib * GIB as f64) as u64;
            // Prefill then bf16 decode arena without adoption: two copies.
            let peak = weights + 2 * kv;
            assert!(
                peak < CAP,
                "{name}: {} >= {}",
                human_bytes(peak),
                human_bytes(CAP)
            );
        }
        // 27B at 256k: 16 GiB of bf16 K/V per copy.
        assert_eq!(
            prompt_kv_bytes(tokens, std::iter::repeat_n((1024, None), 16), 2),
            16 * GIB
        );
    }

    #[test]
    fn human_bytes_switches_unit_at_one_gib() {
        assert_eq!(human_bytes(0), "0.0 MiB");
        assert_eq!(human_bytes(512 << 20), "512.0 MiB");
        assert_eq!(human_bytes(3 << 29), "1.5 GiB");
    }

    #[test]
    fn shared_ssd_extension_charges_the_live_copy_at_destination_precision() {
        let total = 65_536 + 300;
        let dim = 512;
        let bytes = |fresh, bf16| extension_kv_bytes(300, dim, fresh, bf16);
        assert_eq!(bytes(None, true), 300 * 512 * 4);
        // K and V each have 4 bytes in the reserve and 4 in the readback.
        assert_eq!(bytes(None, false), 300 * 512 * 2 * (4 + 4));
        assert_eq!(extension_kv_bytes(usize::MAX, dim, None, false), u64::MAX);
        assert_eq!(bytes(Some(total), true), 65_836 * 512 * 4);
        assert_eq!(bytes(Some(total), false), 65_836 * 512 * 8);
        // A sliding layer only materializes its bounded destination.
        assert_eq!(bytes(Some(813), false), 813 * 512 * 8);
        assert_eq!(bytes(Some(usize::MAX), false), u64::MAX);
    }

    #[test]
    fn prompt_kv_bytes_counts_full_layers_and_caps_windows() {
        // Two global layers kv_dim 1024 and one sliding layer window 512, bf16.
        let layers = [(1024, None), (1024, None), (1024, Some(512))];
        assert_eq!(prompt_kv_bytes(100, layers, 2), 3 * 100 * 1024 * 2 * 2);
        assert_eq!(
            prompt_kv_bytes(4096, layers, 2),
            (2 * 4096 + 512) * 1024 * 2 * 2
        );
        assert_eq!(prompt_kv_bytes(0, layers, 2), 0);
        assert_eq!(prompt_kv_bytes(usize::MAX, [(2, None)], 2), u64::MAX);
    }

    #[test]
    fn effective_limit_takes_min_of_three_caps() {
        let limits = MemoryLimits {
            static_cap: Some(900),
            host_memory: Some(1_200),
            headroom_bytes: 200,
            metal_cap: Some(700),
        };

        assert_eq!(limits.dynamic_cap(), Some(1_000));
        assert_eq!(limits.effective_limit(), Some(700));
    }

    #[test]
    fn check_allocation_accepts_boundary_and_rejects_overflow() {
        let current = Arc::new(AtomicU64::new(100));
        let guard = guard(
            Arc::clone(&current),
            MemoryLimits {
                static_cap: Some(150),
                host_memory: None,
                headroom_bytes: 0,
                metal_cap: None,
            },
        );

        assert!(guard.check_allocation(50).is_ok());
        let err = guard
            .check_allocation(51)
            .expect_err("invariant: overrun refused");
        assert_eq!(err.available, 50);
        assert_eq!(err.projected, 151);
    }

    #[test]
    fn reservations_are_counted_until_drop() {
        let current = Arc::new(AtomicU64::new(100));
        let guard = guard(
            current,
            MemoryLimits {
                static_cap: Some(180),
                host_memory: None,
                headroom_bytes: 0,
                metal_cap: None,
            },
        );

        let reservation = guard
            .reserve_allocation(60)
            .expect("invariant: reservation under the ceiling");
        assert!(guard.check_allocation(20).is_ok());
        assert!(guard.check_allocation(21).is_err());
        drop(reservation);
        assert!(guard.check_allocation(80).is_ok());
    }

    #[test]
    fn purge_registry_runs_callbacks_in_order() {
        let mut registry = PurgeRegistry::<Vec<&'static str>>::new();
        registry.register(20, "late", |events, _| {
            events.push("late");
            PurgeOutcome::Purged { bytes: 2 }
        });
        registry.register(10, "early", |events, _| {
            events.push("early");
            PurgeOutcome::Purged { bytes: 1 }
        });
        let mut events = Vec::new();

        let report = registry
            .purge_one(&mut events, PurgePressure::Warn)
            .expect("invariant: purge done");

        assert_eq!(report.name, "early");
        assert_eq!(events, vec!["early"]);
    }

    #[test]
    fn purge_registry_registration_is_idempotent_by_name() {
        let mut registry = PurgeRegistry::<u32>::new();
        let first = registry.register(10, "cache", |count, _| {
            *count += 1;
            PurgeOutcome::Purged { bytes: 1 }
        });
        let second = registry.register(5, "cache", |count, _| {
            *count += 10;
            PurgeOutcome::Purged { bytes: 10 }
        });
        let mut count = 0;

        let report = registry
            .purge_one(&mut count, PurgePressure::Critical)
            .expect("invariant: purge done");

        assert_eq!(first, second);
        assert_eq!(count, 10);
        assert_eq!(report.bytes, 10);
        assert!(registry.unregister(first));
        assert!(!registry.unregister(first));
    }

    #[test]
    fn purge_registry_critical_runs_all_once() {
        let mut registry = PurgeRegistry::<Vec<&'static str>>::new();
        registry.register(20, "b", |events, _| {
            events.push("b");
            PurgeOutcome::Purged { bytes: 2 }
        });
        registry.register(10, "a", |events, _| {
            events.push("a");
            PurgeOutcome::Purged { bytes: 1 }
        });
        let mut events = Vec::new();

        let reports = registry.purge_all_once(&mut events, PurgePressure::Critical);

        assert_eq!(events, vec!["a", "b"]);
        assert_eq!(
            reports
                .iter()
                .map(|report| report.name.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "b"]
        );
    }
}
