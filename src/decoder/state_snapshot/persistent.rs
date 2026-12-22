//! Second disk level: one write in flight, atomic publication and priority LRU.
use super::*;
use fs2::FileExt;
use std::fs::{self, File};
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, Mutex, OnceLock,
};
use std::time::{Instant, SystemTime};

static STORE: OnceLock<Store> = OnceLock::new();

#[derive(Default)]
struct Scope {
    session: String,
    prefix: Vec<usize>,
}

thread_local! {
    static SESSION: std::cell::RefCell<Scope> = const {
        std::cell::RefCell::new(Scope { session: String::new(), prefix: Vec::new() })
    };
}

/// Isolates a request's persistent snapshots by session hash.
pub struct PrefixDiskSession {
    previous: Scope,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl PrefixDiskSession {
    /// Enters the session; no network value is used as a path.
    pub fn enter(session: Option<&str>) -> Self {
        Self::enter_with_prefix(session, &[])
    }

    /// Authorizes exactly the independently rendered system/tool prefix for
    /// this request. A shared store rejects every other snapshot, including
    /// calls on threads without a guard. Ordinary stores ignore the prefix.
    pub fn enter_with_prefix(session: Option<&str>, prefix: &[usize]) -> Self {
        let scope = Scope {
            session: storage::digest(session.unwrap_or_default().as_bytes()),
            prefix: if Self::sharing() {
                prefix.to_vec()
            } else {
                Vec::new()
            },
        };
        Self {
            previous: SESSION.replace(scope),
            _thread: std::marker::PhantomData,
        }
    }

    /// Whether this process was configured for system/tool snapshots only.
    pub fn sharing() -> bool {
        store().is_some_and(|store| store.shared_namespace.is_some())
    }

    /// Exact authorized boundary, including the prefix itself.
    pub(crate) fn shared_boundary(prompt: &[usize]) -> Option<usize> {
        SESSION.with(|scope| {
            let scope = scope.borrow();
            (!scope.prefix.is_empty() && prompt.starts_with(&scope.prefix))
                .then_some(scope.prefix.len())
        })
    }

    pub(crate) fn split(prompt: &[usize]) -> Option<usize> {
        Self::shared_boundary(prompt).filter(|&boundary| boundary < prompt.len())
    }

    pub(crate) fn allows(prompt: &[usize]) -> bool {
        !Self::sharing() || Self::shared_boundary(prompt) == Some(prompt.len())
    }
}
impl Drop for PrefixDiskSession {
    fn drop(&mut self) {
        SESSION.set(std::mem::take(&mut self.previous));
    }
}

/// Enables the persistent cache before the models load. The dedicated
/// directory must be private; an OS lock excludes other processes.
///
/// # Errors
/// Rejects a zero budget, a shared directory or a second initialization.
pub fn configure_prefix_disk_cache(root: &Path, budget: u64, priority_tokens: usize) -> Result<()> {
    configure_serve_prefix_disk_cache(root, budget, priority_tokens, None, None)
}

/// Installs one store for all engines. Pass their common allocation guard
/// only for concurrent engines. A single engine keeps its own SSD guard.
/// A namespace must be a server-derived digest bound to the tenant. When
/// present, only prefixes authorized by [`PrefixDiskSession::enter_with_prefix`]
/// can be read or published, even by implicit decoder snapshot hooks.
///
/// # Errors
/// Rejects invalid storage settings or a second initialization.
pub fn configure_serve_prefix_disk_cache(
    root: &Path,
    budget: u64,
    priority_tokens: usize,
    concurrent_guard: Option<MemoryGuard>,
    shared_namespace: Option<[u8; 32]>,
) -> Result<()> {
    let mut store = Store::open(root, budget, priority_tokens)?;
    if let Some(guard) = concurrent_guard {
        store.memory_guard = guard;
        store.read_copies = CONCURRENT_READ_COPIES;
    }
    store.shared_namespace =
        shared_namespace.map(|digest| format!("shared-v1:{}", crate::hex(digest)));
    STORE
        .set(store)
        .map_err(|_| invalid("SSD cache already initialized"))
}

/// Explicitly waits for the publication in progress, for a controlled shutdown or a measurement.
/// Normal generation never calls this barrier.
///
/// # Errors
/// Returns an error if the deadline is exceeded. Write errors are
/// logged; only a read-back confirms that an entry is present.
pub fn flush_prefix_disk_cache(timeout: std::time::Duration) -> Result<()> {
    let started = Instant::now();
    if let Some(store) = STORE.get() {
        while store.busy.load(Ordering::Acquire) {
            if started.elapsed() >= timeout {
                return Err(invalid("SSD publication wait timed out"));
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
    Ok(())
}

/// Whether this process holds the exclusive lock for a persistent prefix cache.
pub fn enabled() -> bool {
    STORE.get().is_some()
}
pub(super) fn store() -> Option<&'static Store> {
    STORE.get()
}
pub(super) fn session() -> String {
    store()
        .and_then(|store| store.shared_namespace.clone())
        .unwrap_or_else(|| SESSION.with(|scope| scope.borrow().session.clone()))
}

pub(super) struct Payload {
    pub(super) blobs: Vec<(PathBuf, Vec<u8>)>,
    pub(super) manifest: Vec<u8>,
}
impl Payload {
    fn seal(&mut self) -> Result<()> {
        let hashes: std::collections::HashMap<_, _> = self
            .blobs
            .iter()
            .map(|(path, bytes)| (path.to_string_lossy().into_owned(), storage::digest(bytes)))
            .collect();
        fn update(
            value: &mut serde_json::Value,
            hashes: &std::collections::HashMap<String, String>,
        ) {
            match value {
                serde_json::Value::Object(fields) => {
                    if let Some(hash) = fields
                        .get("file")
                        .and_then(|file| file.as_str())
                        .and_then(|file| hashes.get(file))
                    {
                        fields.insert("sha256".into(), hash.clone().into());
                    } else {
                        for child in fields.values_mut() {
                            update(child, hashes);
                        }
                    }
                }
                serde_json::Value::Array(values) => {
                    for child in values {
                        update(child, hashes);
                    }
                }
                _ => {}
            }
        }
        let mut manifest =
            serde_json::from_slice(&self.manifest).map_err(|error| invalid(error.to_string()))?;
        update(&mut manifest, &hashes);
        self.manifest =
            serde_json::to_vec(&manifest).map_err(|error| invalid(error.to_string()))?;
        Ok(())
    }
    fn bytes(&self) -> u64 {
        self.blobs
            .iter()
            .map(|(_, bytes)| bytes.len() as u64)
            .sum::<u64>()
            + self.manifest.len() as u64
            + 64
    }
}
struct Job {
    name: String,
    tokens: usize,
    priority: bool,
    payload: Payload,
    _permit: Permit,
    _memory: Option<crate::memory_guard::MemoryReservation>,
}
pub(super) struct Permit(Arc<AtomicBool>);
impl Drop for Permit {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct Entry {
    // Readers pin the publication while the index is unlocked.
    readers: Arc<()>,
    path: PathBuf,
    tokens: usize,
    bytes: u64,
    priority: bool,
    used: SystemTime,
}
pub(super) struct Store {
    pub(super) root: PathBuf,
    shared_namespace: Option<String>,
    pub(super) budget: u64,
    priority_tokens: usize,
    staging_limit: u64,
    memory_guard: crate::memory_guard::MemoryGuard,
    read_copies: u64,
    busy: Arc<AtomicBool>,
    tx: Option<mpsc::SyncSender<Job>>,
    worker: Option<std::thread::JoinHandle<()>>,
    disk: Arc<Mutex<Disk>>,
}
// Concurrent engines can overlap serialized rows and the decoded state.
const CONCURRENT_READ_COPIES: u64 = 2;
const REFUSAL_CAPACITY: usize = 1024;
const REFUSAL_TTL: std::time::Duration = std::time::Duration::from_secs(60);

struct Refusal {
    name: std::ffi::OsString,
    reason: String,
    expires: Instant,
}
struct Disk {
    refused: std::collections::VecDeque<Refusal>,
    entries: Vec<Entry>,
    write_failed: bool,
    _lock: File,
}

#[cfg(unix)]
#[allow(unsafe_code)]
fn check_private_root(root: &Path) -> Result<()> {
    let metadata = io(root, fs::symlink_metadata(root))?;
    // SAFETY: geteuid takes no arguments and returns the effective uid by value.
    let uid = unsafe { libc::geteuid() };
    if !metadata.is_dir() || metadata.mode() & 0o077 != 0 || metadata.uid() != uid {
        return Err(invalid(
            "SSD directory must be private (chmod 700), owned by the current user, with no symlink",
        ));
    }
    Ok(())
}

impl Store {
    fn open(root: &Path, budget: u64, priority_tokens: usize) -> Result<Self> {
        let staging_limit = crate::runtime_flags::serve_prefix_ssd_staging_bytes()?;
        if budget == 0 {
            return Err(invalid("zero SSD budget"));
        }
        #[cfg(unix)]
        {
            let mut builder = fs::DirBuilder::new();
            builder.recursive(true).mode(0o700);
            io(root, builder.create(root))?;
            check_private_root(root)?;
        }
        #[cfg(not(unix))]
        io(root, fs::create_dir_all(root))?;
        let root = io(root, fs::canonicalize(root))?;
        #[cfg(unix)]
        check_private_root(&root)?;
        let lock_path = root.join("cache.lock");
        let lock = storage::open_entry_file(&root, Path::new("cache.lock"), storage::Access::Lock)?;
        io(&lock_path, lock.try_lock_exclusive())?;
        let mut disk = Disk {
            refused: std::collections::VecDeque::new(),
            entries: Vec::new(),
            write_failed: false,
            _lock: lock,
        };
        for item in io(&root, fs::read_dir(&root))? {
            let item = io(&root, item)?;
            let name = item.file_name().to_string_lossy().into_owned();
            if name == "pending" {
                discard_startup_entry(&item.path());
                continue;
            }
            let Some(hash) = name.strip_prefix("entry-") else {
                continue;
            };
            if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                continue;
            }
            let path = item.path();
            if !io(&path, fs::symlink_metadata(&path))?.is_dir() {
                discard_startup_entry(&path);
                continue;
            }
            let manifest = path.join("manifest.json");
            let bytes = match tree_bytes(&path) {
                Ok(bytes) => bytes,
                Err(_) => {
                    discard_startup_entry(&path);
                    continue;
                }
            };
            if bytes > budget {
                discard_startup_entry(&path);
                continue;
            }
            let header = match verify_manifest(&path) {
                Ok(header)
                    if header.key.version == FORMAT_VERSION
                        && header.key.binary_sha256 == storage::binary_sha256()?
                        && header.key.little_endian == cfg!(target_endian = "little") =>
                {
                    header
                }
                _ => {
                    discard_startup_entry(&path);
                    continue;
                }
            };
            let used = io(&manifest, fs::symlink_metadata(&manifest))?
                .modified()
                .unwrap_or(SystemTime::UNIX_EPOCH);
            disk.entries.push(Entry {
                readers: Arc::default(),
                tokens: header.key.tokens,
                priority: fs::symlink_metadata(path.join("priority")).is_ok_and(|m| m.is_file()),
                path,
                bytes,
                used,
            });
        }
        disk.evict(budget, 0, false)?;
        let disk = Arc::new(Mutex::new(disk));
        let (tx, rx) = mpsc::sync_channel::<Job>(1);
        let worker_disk = Arc::clone(&disk);
        let worker_root = root.clone();
        let worker = io(
            &root,
            std::thread::Builder::new()
                .name("prefix-ssd".into())
                .spawn(move || {
                    while let Ok(mut job) = rx.recv() {
                        let start = Instant::now();
                        let result = job
                            .payload
                            .seal()
                            .inspect_err(|error| {
                                if let Ok(mut disk) = worker_disk.lock() {
                                    disk.remember_refusal(
                                        &worker_root.join(&job.name),
                                        &error.to_string(),
                                        Instant::now(),
                                    );
                                }
                            })
                            .and_then(|()| {
                                worker_disk
                                    .lock()
                                    .map_err(|_| invalid("SSD lock poisoned"))
                                    .and_then(|mut disk| disk.write(&worker_root, budget, &job))
                            });
                        match result {
                            Ok(()) => stderrln!(
                                "prefix_ssd written bytes={} write_ms={:.3}",
                                job.payload.bytes(),
                                start.elapsed().as_secs_f64() * 1000.0
                            ),
                            Err(error) => stderrln!("prefix_ssd write_refused: {error}"),
                        }
                    }
                }),
        )?;
        Ok(Self {
            root,
            shared_namespace: None,
            budget,
            priority_tokens,
            staging_limit,
            memory_guard: crate::memory_guard::MemoryGuard::serve(),
            read_copies: 1,
            busy: Arc::new(AtomicBool::new(false)),
            tx: Some(tx),
            worker: Some(worker),
            disk,
        })
    }
    /// Checks disk and RAM before the first blit or data clone.
    pub(super) fn admit_staging(
        &self,
        request: &Request,
        disk_bytes: u64,
        ram_bytes: u64,
    ) -> Result<crate::memory_guard::MemoryReservation> {
        self.admit_staging_with_space(
            request,
            disk_bytes,
            ram_bytes,
            io(&self.root, fs2::available_space(&self.root))?,
        )
    }
    fn admit_staging_with_space(
        &self,
        request: &Request,
        disk_bytes: u64,
        ram_bytes: u64,
        free: u64,
    ) -> Result<crate::memory_guard::MemoryReservation> {
        {
            let disk = self
                .disk
                .try_lock()
                .map_err(|_| invalid("SSD index busy"))?;
            let protected = disk
                .entries
                .iter()
                .filter(|entry| entry.priority)
                .fold(0u64, |sum, entry| sum.saturating_add(entry.bytes));
            // The worker evicts before publishing: these bytes will be available
            // without extra staging. Respect its priority protection.
            let priority = request.key.tokens <= self.priority_tokens;
            let reclaimable = disk
                .entries
                .iter()
                .filter(|entry| priority || !entry.priority)
                .fold(0u64, |sum, entry| sum.saturating_add(entry.bytes));
            check_staging_limits(
                disk_bytes,
                ram_bytes,
                self.budget,
                self.staging_limit,
                free.saturating_add(reclaimable),
            )?;
            if request.key.tokens > self.priority_tokens
                && protected.saturating_add(disk_bytes) > self.budget
            {
                return Err(invalid("budget reserved for priority prefixes"));
            }
        }
        self.memory_guard
            .reserve_allocation(ram_bytes)
            .map_err(|error| invalid(error.to_string()))
    }
    pub(super) fn boundaries(&self, maximum: usize, block: usize, minimum: usize) -> Vec<usize> {
        let Ok(disk) = self.disk.try_lock() else {
            return Vec::new();
        };
        let mut lengths: Vec<_> = disk
            .entries
            .iter()
            .map(|entry| entry.tokens)
            .filter(|&tokens| tokens > minimum && tokens <= maximum && tokens % block.max(1) == 0)
            .collect();
        lengths.sort_unstable_by(|a, b| b.cmp(a));
        lengths.dedup();
        lengths
    }
    /// Consulted before the estimate and before any data copy.
    pub(super) fn skip_save(&self, request: &Request) -> bool {
        let Ok(mut disk) = self.disk.try_lock() else {
            return true;
        };
        if disk.write_failed || disk.entries.iter().any(|entry| entry.path == request.root) {
            return true;
        }
        if let Some(reason) = disk.refusal(&request.root, Instant::now()) {
            stderrln!("prefix_ssd skipped memo={reason}");
            return true;
        }
        false
    }
    pub(super) fn refuse(&self, request: &Request, reason: &str) {
        if let Ok(mut disk) = self.disk.try_lock() {
            disk.remember_refusal(&request.root, reason, Instant::now());
        }
    }
    pub(super) fn reserve(&self) -> Option<Permit> {
        self.busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Permit(Arc::clone(&self.busy)))
    }
    #[cfg(test)]
    pub(super) fn submit(&self, request: &Request, payload: Payload, permit: Permit) -> Result<()> {
        self.submit_reserved(request, payload, permit, None)
    }
    pub(super) fn submit_reserved(
        &self,
        request: &Request,
        payload: Payload,
        permit: Permit,
        memory: Option<crate::memory_guard::MemoryReservation>,
    ) -> Result<()> {
        let name = request
            .root
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| invalid("invalid SSD key"))?
            .to_owned();
        self.tx
            .as_ref()
            .ok_or_else(|| invalid("worker stopped"))?
            .try_send(Job {
                name,
                tokens: request.key.tokens,
                priority: request.key.tokens <= self.priority_tokens,
                payload,
                _permit: permit,
                _memory: memory,
            })
            .map_err(|_| invalid("SSD queue busy"))
    }
    pub(super) fn read(&self, model: &CausalDecoder, request: &Request) -> Option<State> {
        // A write never makes the engine wait; this pass restarts cold.
        let (reader, bytes) = {
            let disk = self.disk.try_lock().ok()?;
            let entry = disk
                .entries
                .iter()
                .find(|entry| entry.path == request.root)?;
            (Arc::clone(&entry.readers), entry.bytes)
        };
        let memory = match self
            .memory_guard
            .reserve_allocation(bytes.saturating_mul(self.read_copies))
        {
            Ok(memory) => memory,
            Err(error) => {
                stderrln!("prefix_ssd read_deferred: {error}");
                return None;
            }
        };
        let start = Instant::now();
        let result = tree_bytes(&request.root).and_then(|actual| {
            if actual > bytes || actual > self.budget {
                return Err(invalid("SSD entry grew beyond the reserved size"));
            }
            verify_manifest(&request.root).and_then(|_| model.snapshot_read(request))
        });
        drop(memory);
        match result {
            Ok(state) => {
                let used = SystemTime::now();
                if let Ok(mut disk) = self.disk.try_lock() {
                    if let Some(entry) = disk
                        .entries
                        .iter_mut()
                        .find(|entry| Arc::ptr_eq(&entry.readers, &reader))
                    {
                        entry.used = used;
                    }
                }
                if let Ok(file) = storage::open_entry_file(
                    &request.root,
                    Path::new("manifest.json"),
                    storage::Access::Touch,
                ) {
                    let _ = file.set_modified(used);
                }
                stderrln!(
                    "prefix_ssd hit tokens={} reload_ms={:.3}",
                    request.key.tokens,
                    start.elapsed().as_secs_f64() * 1000.0
                );
                Some(state)
            }
            Err(error) => {
                // A transient I/O error or a lack of resources does not prove
                // a corruption; a missing file makes the entry unusable.
                // Keeping the entry counted allows a resume after recovery.
                if !invalidates_entry(&error) {
                    stderrln!("prefix_ssd read_deferred: {error}");
                    return None;
                }
                // Another reader may already have rejected this publication.
                // Never remove a replacement with the same content address.
                let mut disk = self.disk.try_lock().ok()?;
                let index = disk
                    .entries
                    .iter()
                    .position(|entry| Arc::ptr_eq(&entry.readers, &reader))?;
                if let Err(cleanup) = remove(&disk.entries[index].path) {
                    // The bytes stay counted if the disk refuses the removal.
                    stderrln!("prefix_ssd cleanup_refused: {cleanup}");
                } else {
                    disk.entries.remove(index);
                }
                stderrln!("prefix_ssd rejected: {error}");
                None
            }
        }
    }
}
impl Drop for Store {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
impl Drop for Disk {
    fn drop(&mut self) {
        // Also releases the lock if a concurrent fork briefly inherited the fd.
        let _ = FileExt::unlock(&self._lock);
    }
}
impl Disk {
    fn refusal(&mut self, path: &Path, now: Instant) -> Option<&str> {
        self.refused.retain(|entry| entry.expires > now);
        let name = path.file_name()?;
        self.refused
            .iter()
            .find(|entry| entry.name == name)
            .map(|entry| entry.reason.as_str())
    }
    fn remember_refusal(&mut self, path: &Path, reason: &str, now: Instant) {
        let Some(name) = path.file_name() else {
            return;
        };
        self.refused
            .retain(|entry| entry.expires > now && entry.name != name);
        while self.refused.len() >= REFUSAL_CAPACITY {
            self.refused.pop_front();
        }
        self.refused.push_back(Refusal {
            name: name.to_owned(),
            reason: reason.chars().take(256).collect(),
            expires: now + REFUSAL_TTL,
        });
    }
    fn evict(&mut self, budget: u64, incoming: u64, priority: bool) -> Result<()> {
        self.entries
            .sort_by_key(|entry| (entry.priority, entry.used));
        while self
            .entries
            .iter()
            .map(|e| e.bytes)
            .sum::<u64>()
            .saturating_add(incoming)
            > budget
        {
            let victim = self
                .entries
                .iter()
                .position(|entry| Arc::strong_count(&entry.readers) == 1)
                .ok_or_else(|| invalid("SSD entries in use"))?;
            if incoming > 0 && self.entries[victim].priority && !priority {
                return Err(invalid("budget reserved for priority prefixes"));
            }
            remove(&self.entries[victim].path)?;
            self.entries.remove(victim);
        }
        Ok(())
    }
    fn write(&mut self, root: &Path, budget: u64, job: &Job) -> Result<()> {
        let result = self.write_inner(root, budget, job);
        if let Err(error) = &result {
            self.remember_refusal(&root.join(&job.name), &error.to_string(), Instant::now());
        }
        result
    }
    fn write_inner(&mut self, root: &Path, budget: u64, job: &Job) -> Result<()> {
        if self.write_failed {
            return Err(invalid("SSD writer stopped after a publication error"));
        }
        let path = root.join(&job.name);
        if self.entries.iter().any(|entry| entry.path == path) {
            return Ok(());
        }
        let bytes = job.payload.bytes();
        if bytes > budget {
            return Err(invalid("entry larger than the SSD budget"));
        }
        self.evict(budget, bytes, job.priority)?;
        let pending = root.join("pending");
        if fs::symlink_metadata(&pending).is_ok() {
            remove(&pending)?;
        }
        // NOTE: rename publishes this same directory, preserving its mode.
        create_private_dir(&pending)?;
        let result = (|| {
            create_private_dir(&pending.join("state-buffered"))?;
            for (name, data) in &job.payload.blobs {
                write_file(&pending, name, data)?;
            }
            write_file(&pending, Path::new("manifest.json"), &job.payload.manifest)?;
            write_file(
                &pending,
                Path::new("manifest.sha256"),
                storage::digest(&job.payload.manifest).as_bytes(),
            )?;
            if job.priority {
                write_file(&pending, Path::new("priority"), &[])?;
            }
            sync_dir(&pending.join("state-buffered"))?;
            sync_dir(&pending)?;
            io(&path, fs::rename(&pending, &path))?;
            sync_dir(root)?;
            Ok(())
        })();
        if result.is_err() {
            // A parent fsync can fail after the rename. Do not forget these
            // bytes and then exceed the budget on a later publication.
            self.write_failed = true;
            let _ = remove(&pending);
            let _ = remove(&path);
            return result;
        }
        self.entries.push(Entry {
            readers: Arc::default(),
            path,
            tokens: job.tokens,
            bytes,
            priority: job.priority,
            used: SystemTime::now(),
        });
        Ok(())
    }
}
/// Only structural errors and incompatibilities invalidate the bytes.
/// A JSON read error can itself wrap a transient I/O error.
fn invalidates_entry(error: &InferError) -> bool {
    match error {
        InferError::Config(_) | InferError::Shape(_) | InferError::Dimension(_) => true,
        InferError::Io { source, .. } => source.kind() == std::io::ErrorKind::NotFound,
        InferError::Json { source, .. } => !source.is_io(),
        _ => false,
    }
}

fn check_staging_limits(disk: u64, ram: u64, budget: u64, staging: u64, free: u64) -> Result<()> {
    if disk > budget {
        return Err(invalid("entry larger than the SSD budget"));
    }
    if disk > free {
        return Err(invalid("insufficient SSD free space"));
    }
    if ram > staging {
        return Err(invalid("SSD staging RAM cap exceeded"));
    }
    Ok(())
}

fn create_private_dir(path: &Path) -> Result<()> {
    let parent = path.parent().ok_or_else(|| invalid("missing SSD parent"))?;
    if !io(parent, fs::symlink_metadata(parent))?.is_dir() {
        return Err(invalid("invalid SSD parent directory"));
    }
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    builder.mode(0o700);
    io(path, builder.create(path))
}

fn write_file(entry: &Path, name: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = storage::open_entry_file(entry, name, storage::Access::Create)?;
    let path = entry.join(name);
    io(&path, file.write_all(bytes))?;
    io(&path, file.sync_all())
}
fn sync_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    let dir = storage::open_no_follow(path, libc::O_DIRECTORY);
    #[cfg(not(any(unix, windows)))]
    let dir = File::open(path);
    #[cfg(not(windows))]
    {
        io(path, dir.and_then(|f| f.sync_all()))
    }
    #[cfg(windows)]
    {
        let _ = path;
        Ok(())
    }
}
fn discard_startup_entry(path: &Path) {
    // An unusable leftover must not prevent the server from starting.
    // The caller excludes it from the index even if its cleanup is refused.
    if let Err(error) = remove(path) {
        stderrln!("prefix_ssd cleanup_refused: {error}");
    }
}
fn remove(path: &Path) -> Result<()> {
    // The root was canonical at startup. If an ancestor has since become a
    // link, path-based removal would follow it: keep the entry instead.
    if let Some(parent) = path.parent() {
        if io(parent, fs::canonicalize(parent))? != parent {
            return Err(invalid("SSD cache root moved behind a symlink"));
        }
    }
    if io(path, fs::symlink_metadata(path))?.is_dir() {
        io(path, fs::remove_dir_all(path))
    } else {
        io(path, fs::remove_file(path))
    }
}
fn tree_bytes(path: &Path) -> Result<u64> {
    // Fixed depth: entry / generation / blobs. No link is followed.
    fn walk(path: &Path, depth: usize) -> Result<u64> {
        let metadata = io(path, fs::symlink_metadata(path))?;
        if metadata.is_file() {
            return Ok(metadata.len());
        }
        if !metadata.is_dir() || depth == 0 {
            return Err(invalid("invalid SSD tree"));
        }
        io(path, fs::read_dir(path))?.try_fold(0u64, |total, item| {
            let item = io(path, item)?;
            total
                .checked_add(walk(&item.path(), depth - 1)?)
                .ok_or_else(|| invalid("SSD budget overflowed"))
        })
    }
    walk(path, 2)
}
fn verify_manifest(root: &Path) -> Result<Manifest> {
    use std::io::Read;
    let read = |name: &str, cap: u64| -> Result<Vec<u8>> {
        let path = root.join(name);
        let file = storage::open_entry_file(root, Path::new(name), storage::Access::CacheHeader)?;
        if io(&path, file.metadata())?.len() > cap {
            return Err(invalid("invalid SSD header"));
        }
        let mut bytes = Vec::new();
        file.take(cap + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| invalid(e.to_string()))?;
        if bytes.len() as u64 > cap {
            return Err(invalid("SSD header grew"));
        }
        Ok(bytes)
    };
    let bytes = read("manifest.json", MAX_MANIFEST_BYTES)?;
    if storage::digest(&bytes).as_bytes() != read("manifest.sha256", 64)? {
        return Err(invalid("incorrect SSD manifest checksum"));
    }
    serde_json::from_slice(&bytes).map_err(|error| invalid(error.to_string()))
}

#[cfg(test)]
mod tests;
