//! The manifest is published last: a reader never sees a partial state.
use super::BlobDtype;
use crate::{InferError, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) fn io<T>(path: &Path, result: std::io::Result<T>) -> Result<T> {
    result.map_err(|source| InferError::Io {
        path: path.to_owned(),
        source,
    })
}
pub(super) fn invalid(message: impl Into<String>) -> InferError {
    InferError::Config(format!("post-prefill snapshot: {}", message.into()))
}

pub(super) enum Access {
    Read,
    // NOTE: startup verifies the cache before the global store is installed.
    CacheHeader,
    Touch,
    Lock,
    Create,
}

/// Check the entry and each directory on the way to a snapshot file.
/// Canonical containment alone would allow links back into the same entry.
pub(super) fn open_entry_file(entry: &Path, relative: &Path, access: Access) -> Result<File> {
    let entry_error = |source: std::io::Error| {
        // NOTE: a replacement between the metadata check and open can make
        // the kernel report a link as either ELOOP or ENOTDIR.
        #[cfg(unix)]
        if matches!(source.raw_os_error(), Some(libc::ELOOP | libc::ENOTDIR)) {
            return invalid("snapshot path contains a symlink or a non-directory");
        }
        // NOTE: report the requested file even when a parent is missing.
        // A missing manifest is a cold miss. A missing blob invalidates the entry.
        InferError::Io {
            path: entry.join(relative),
            source,
        }
    };
    let mut path = entry.to_owned();
    for component in relative.components() {
        let Component::Normal(name) = component else {
            return Err(invalid("invalid snapshot path"));
        };
        let directory = fs::symlink_metadata(&path).map_err(entry_error)?;
        if !directory.is_dir() {
            return Err(invalid("snapshot path must contain only real directories"));
        }
        path.push(name);
    }
    match fs::symlink_metadata(&path) {
        Ok(meta) if !meta.is_file() => return Err(invalid("snapshot file must be regular")),
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
            return Err(entry_error(error))
        }
        _ => {}
    }
    #[cfg(unix)]
    let file = {
        let flags = match access {
            Access::Read | Access::CacheHeader => libc::O_RDONLY,
            Access::Touch => libc::O_WRONLY,
            Access::Lock => libc::O_RDWR | libc::O_CREAT,
            Access::Create => libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL,
        };
        // NOTE: a FIFO swapped in after the type check must not block open.
        let flags = flags | libc::O_NONBLOCK;
        // NOTE: only diagnostic reads allow symlinks above the entry.
        // Pin the entry itself before walking its relative path.
        let opened = if matches!(access, Access::Read) && !super::persistent::enabled() {
            open_at(None, entry, DIR_FLAGS)
                .and_then(|dir| open_components(Some(dir), relative, flags))
        } else {
            open_no_follow(&path, flags)
        };
        opened.map_err(entry_error)?
    };
    #[cfg(not(unix))]
    let file = {
        let mut options = OpenOptions::new();
        match access {
            Access::Read | Access::CacheHeader => options.read(true),
            Access::Touch => options.write(true),
            Access::Lock => options.read(true).write(true).create(true).truncate(false),
            Access::Create => options.write(true).create_new(true),
        };
        options.open(&path).map_err(entry_error)?
    };
    if !io(&path, file.metadata())?.is_file() {
        return Err(invalid("snapshot file must be regular"));
    }
    Ok(file)
}

#[cfg(unix)]
pub(super) fn open_no_follow(path: &Path, flags: libc::c_int) -> std::io::Result<File> {
    #[cfg(target_os = "macos")]
    {
        open_at(None, path, flags | libc::O_NOFOLLOW_ANY)
    }
    #[cfg(not(target_os = "macos"))]
    open_components(None, path, flags)
}

#[cfg(unix)]
const DIR_FLAGS: libc::c_int = {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let access = libc::O_PATH;
    // NOTE: without O_PATH, walking a directory requires read permission.
    // Search-only ancestors (0711 for non-owners) can fail on these systems.
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let access = libc::O_RDONLY;
    libc::O_DIRECTORY | libc::O_NOFOLLOW | access
};

#[cfg(unix)]
fn open_components(
    mut parent: Option<File>,
    path: &Path,
    flags: libc::c_int,
) -> std::io::Result<File> {
    if parent.is_some()
        && path
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    let mut components = path.components();
    let name = components
        .next_back()
        .ok_or(std::io::ErrorKind::InvalidInput)?;
    // NOTE: keep each parent pinned until the next descriptor is open.
    for component in components {
        parent = Some(open_at(parent.as_ref(), component.as_ref(), DIR_FLAGS)?);
    }
    open_at(parent.as_ref(), name.as_ref(), flags | libc::O_NOFOLLOW)
}

#[cfg(unix)]
#[allow(unsafe_code)]
fn open_at(parent: Option<&File>, path: &Path, flags: libc::c_int) -> std::io::Result<File> {
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;
    let dir = parent.map_or(libc::AT_FDCWD, AsRawFd::as_raw_fd);
    let name = std::ffi::CString::new(path.as_os_str().as_bytes())?;
    loop {
        // SAFETY: the directory and NUL-terminated name outlive openat.
        // The variadic mode is a promoted integer, used only with O_CREAT.
        let fd = unsafe { libc::openat(dir, name.as_ptr(), flags | libc::O_CLOEXEC, 0o600) };
        if fd >= 0 {
            // SAFETY: openat returned a new descriptor owned only by this File.
            return Ok(unsafe { File::from_raw_fd(fd) });
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

pub(super) fn digest(data: &[u8]) -> String {
    crate::hex(Sha256::digest(data))
}
pub(super) fn hash_file(path: &Path) -> Result<String> {
    let mut file = io(path, File::open(path))?;
    let mut hash = Sha256::new();
    // NOTE: sha2 0.11 no longer implements `std::io::Write`, hence the block-wise read.
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = match file.read(&mut buffer) {
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            result => io(path, result)?,
        };
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(crate::hex(hash.finalize()))
}

pub(super) fn binary_sha256() -> Result<&'static str> {
    static HASH: std::sync::OnceLock<std::result::Result<String, String>> =
        std::sync::OnceLock::new();
    HASH.get_or_init(|| {
        let hash = || {
            let exe = io(Path::new("current_exe"), std::env::current_exe())?;
            hash_file(&exe)
        };
        hash().map_err(|error| error.to_string())
    })
    .as_deref()
    .map_err(invalid)
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct Blob {
    pub(super) file: PathBuf,
    pub(super) dtype: BlobDtype,
    pub(super) bytes: usize,
    sha256: String,
}
impl Blob {
    pub(super) fn validate(&self, dtype: BlobDtype, elements: usize) -> Result<()> {
        if self.dtype != dtype || elements.checked_mul(dtype.width()) != Some(self.bytes) {
            return Err(invalid(
                "blob size or dtype differs from the expected dimensions",
            ));
        }
        Ok(())
    }

    pub(super) fn read(&self, root: &Path) -> Result<Vec<u8>> {
        // The manifest stays an external file: never follow its arbitrary paths.
        if self.file.components().count() != 2 {
            return Err(invalid("invalid blob path"));
        }
        let path = root.join(&self.file);
        let mut file = open_entry_file(root, &self.file, Access::Read)?;
        if io(&path, file.metadata())?.len() != self.bytes as u64 {
            return Err(invalid("incorrect blob size"));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(self.bytes)
            .map_err(|_| invalid("blob too large"))?;
        // The geometry of all blobs is validated before this call. A concurrent
        // growth of the file cannot enlarge this read.
        bytes.resize(self.bytes, 0);
        io(&path, file.read_exact(&mut bytes))?;
        let mut extra = [0];
        if io(&path, file.read(&mut extra))? != 0 {
            return Err(invalid("blob grew during the read"));
        }
        if bytes.len() != self.bytes || digest(&bytes) != self.sha256 {
            return Err(invalid("incorrect blob checksum"));
        }
        Ok(bytes)
    }
    pub(super) fn f32(&self, root: &Path) -> Result<Vec<f32>> {
        if self.dtype != BlobDtype::F32 {
            return Err(invalid("f32 tensor expected"));
        }
        f32_values(&self.read(root)?)
    }
}
pub(super) fn f32_values(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(BlobDtype::F32.width()) {
        return Err(invalid("invalid f32 size"));
    }
    Ok(bytemuck::pod_collect_to_vec(bytes))
}
pub(super) fn bf16_values(bytes: &[u8]) -> Result<Vec<u16>> {
    if !bytes.len().is_multiple_of(BlobDtype::Bf16.width()) {
        return Err(invalid("invalid bf16 size"));
    }
    Ok(bytemuck::pod_collect_to_vec(bytes))
}

#[cfg(test)]
thread_local! {
    pub(super) static BUFFERED_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) struct Writer {
    root: PathBuf,
    generation: String,
    next: usize,
    published: bool,
    buffered: Option<Vec<(PathBuf, Vec<u8>)>>,
    remaining: u64,
}
impl Writer {
    pub(super) fn new(root: &Path) -> Result<Self> {
        io(root, fs::create_dir_all(root))?;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|_| invalid("invalid clock"))?
            .as_nanos();
        let generation = format!(
            "state-{}-{nanos}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let dir = root.join(&generation);
        io(&dir, fs::create_dir(&dir))?;
        Ok(Self {
            root: root.to_owned(),
            generation,
            next: 0,
            published: false,
            buffered: None,
            remaining: u64::MAX,
        })
    }
    /// Prepares the bytes on the engine thread with no disk I/O.
    pub(super) fn buffered(root: &Path, budget: u64) -> Self {
        Self {
            root: root.to_owned(),
            generation: "state-buffered".into(),
            next: 0,
            published: false,
            buffered: Some(Vec::new()),
            remaining: budget,
        }
    }
    pub(super) fn blob(&mut self, dtype: BlobDtype, bytes: &[u8]) -> Result<Blob> {
        let relative = PathBuf::from(&self.generation).join(format!("{}.bin", self.next));
        self.next += 1;
        self.remaining = self
            .remaining
            .checked_sub(bytes.len() as u64)
            .ok_or_else(|| invalid("write budget exceeded"))?;
        if let Some(buffered) = &mut self.buffered {
            let mut owned = Vec::new();
            owned
                .try_reserve_exact(bytes.len())
                .map_err(|_| invalid("insufficient SSD staging memory"))?;
            owned.extend_from_slice(bytes);
            #[cfg(test)]
            BUFFERED_BYTES.set(BUFFERED_BYTES.get().saturating_add(bytes.len()));
            buffered.push((relative.clone(), owned));
            return Ok(Blob {
                file: relative,
                dtype,
                bytes: bytes.len(),
                // Size reserved; the worker computes the SHA-256 off the engine.
                sha256: "0".repeat(64),
            });
        }
        let path = self.root.join(&relative);
        let temp = path.with_extension("tmp");
        let mut file = io(
            &temp,
            OpenOptions::new().write(true).create_new(true).open(&temp),
        )?;
        io(&temp, file.write_all(bytes))?;
        io(&temp, file.sync_all())?;
        io(&path, fs::rename(&temp, &path))?;
        Ok(Blob {
            file: relative,
            dtype,
            bytes: bytes.len(),
            sha256: digest(bytes),
        })
    }
    pub(super) fn f32(&mut self, values: &[f32]) -> Result<Blob> {
        self.blob(BlobDtype::F32, bytemuck::cast_slice(values))
    }
    pub(super) fn publish(&mut self, manifest: &impl Serialize) -> Result<()> {
        let path = self.root.join(format!("{}.json.tmp", self.generation));
        let bytes = serde_json::to_vec_pretty(manifest).map_err(|source| InferError::Json {
            path: path.clone(),
            source,
        })?;
        let mut file = io(
            &path,
            OpenOptions::new().write(true).create_new(true).open(&path),
        )?;
        io(&path, file.write_all(&bytes))?;
        io(&path, file.sync_all())?;
        let dir = self.root.join(&self.generation);
        io(&dir, sync_dir(&dir))?;
        io(&path, fs::rename(&path, self.root.join("manifest.json")))?;
        self.published = true;
        io(&self.root, sync_dir(&self.root))
    }
    pub(super) fn finish_buffered(
        mut self,
        manifest: &impl Serialize,
    ) -> Result<super::persistent::Payload> {
        let manifest = serde_json::to_vec(manifest).map_err(|error| invalid(error.to_string()))?;
        if manifest.len() as u64 > super::MAX_MANIFEST_BYTES
            || manifest.len() as u64 + 64 > self.remaining
        {
            return Err(invalid("manifest over budget"));
        }
        self.published = true;
        Ok(super::persistent::Payload {
            blobs: self
                .buffered
                .take()
                .ok_or_else(|| invalid("unbuffered writer"))?,
            manifest,
        })
    }
}

/// Windows provides no directory `fsync` through the standard library:
/// files are synchronized before the rename, but persistence of the
/// rename after a power cut is not guaranteed there.
#[cfg(not(windows))]
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    File::open(dir).and_then(|f| f.sync_all())
}

#[cfg(windows)]
fn sync_dir(_dir: &Path) -> std::io::Result<()> {
    Ok(())
}
impl Drop for Writer {
    fn drop(&mut self) {
        if !self.published && self.buffered.is_none() {
            let _ = fs::remove_dir_all(self.root.join(&self.generation));
            let _ = fs::remove_file(self.root.join(format!("{}.json.tmp", self.generation)));
        }
    }
}

#[cfg(all(test, unix))]
#[test]
fn diagnostic_snapshot_reads_through_a_symlink_above_the_entry() -> Result<()> {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let mut writer = Writer::new(&root.join("snapshots/entry"))?;
    let blob = writer.f32(&[42.0])?;
    writer.publish(&blob)?;

    let alias = root.join("alias");
    std::os::unix::fs::symlink("snapshots", &alias).unwrap();
    let entry = alias.join("entry");
    let name = Path::new("manifest.json");
    let manifest = open_entry_file(&entry, name, Access::Read)?;
    let restored: Blob = serde_json::from_reader(manifest).unwrap();
    assert_eq!(restored.f32(&entry)?, [42.0]);
    assert!(matches!(
        open_entry_file(&alias, Path::new("entry/manifest.json"), Access::Read),
        Err(InferError::Config(_))
    ));
    assert!(matches!(
        open_entry_file(&entry, name, Access::CacheHeader),
        Err(InferError::Config(_))
    ));
    Ok(())
}

#[cfg(all(test, unix))]
#[test]
fn pinned_walk_rejects_non_normal_components() {
    let temp = tempfile::tempdir().unwrap();
    let paths = [
        "/",
        "/file",
        ".",
        "./file",
        "..",
        "../file",
        "dir/../file",
        "dir/..",
    ];
    for path in paths {
        let parent = File::open(temp.path()).unwrap();
        let error = open_components(Some(parent), Path::new(path), libc::O_RDONLY).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{path}");
    }
}

#[cfg(all(test, unix))]
#[test]
fn component_walk_refuses_a_replaced_directory() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let dir = root.join("state");
    fs::create_dir(&dir).unwrap();
    let blob = dir.join("0.bin");
    fs::write(&blob, b"data").unwrap();
    open_components(None, &blob, libc::O_RDONLY).unwrap();

    fs::rename(&dir, root.join("original")).unwrap();
    std::os::unix::fs::symlink("original", &dir).unwrap();
    assert!(open_components(None, &blob, libc::O_RDONLY).is_err());
    let create = libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL;
    assert!(open_components(None, &dir.join("new"), create).is_err());
    assert!(!root.join("original/new").exists());
}
