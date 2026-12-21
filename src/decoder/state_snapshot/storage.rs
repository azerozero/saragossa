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

/// Check the entry and each directory on the way to a snapshot file.
/// Canonical containment alone would allow links back into the same entry.
pub(super) fn open_entry_file(
    entry: &Path,
    relative: &Path,
    options: &mut OpenOptions,
) -> Result<File> {
    let mut path = entry.to_owned();
    for component in relative.components() {
        let Component::Normal(name) = component else {
            return Err(invalid("invalid snapshot path"));
        };
        // NOTE: report the requested file just as open would. A missing
        // manifest is a cold miss, while a missing blob invalidates the entry.
        let directory = fs::symlink_metadata(&path).map_err(|source| InferError::Io {
            path: entry.join(relative),
            source,
        })?;
        if !directory.is_dir() {
            return Err(invalid("snapshot path must contain only real directories"));
        }
        path.push(name);
    }
    match fs::symlink_metadata(&path) {
        Ok(meta) if !meta.is_file() => return Err(invalid("snapshot file must be regular")),
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => return io(&path, Err(error)),
        _ => {}
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
        // NOTE: the store canonicalizes its private root on open. The kernel
        // can also reject a directory swapped out after the metadata checks.
        #[cfg(target_os = "macos")]
        if super::persistent::enabled() {
            options.custom_flags(libc::O_NOFOLLOW_ANY);
        }
    }
    io(&path, options.open(&path))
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
        let mut file = open_entry_file(root, &self.file, OpenOptions::new().read(true))?;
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
