#[cfg(gpu_metal)]
fn metal_required() -> bool {
    crate::runtime_flags::env_var("SARAGOSSA_REQUIRE_METAL").as_deref() == Some("1")
}

/// Buffer-only fixtures need a device without compiling an executor.
#[cfg(gpu_metal)]
pub(crate) fn require_metal_device() -> Option<metal::Device> {
    require_metal_device_when(metal::Device::system_default(), metal_required())
}

fn require_metal_device_when<T>(device: Option<T>, required: bool) -> Option<T> {
    assert!(
        !required || device.is_some(),
        "SARAGOSSA_REQUIRE_METAL=1: no Metal device available"
    );
    device
}

#[cfg(gpu_metal)]
pub(crate) fn metal_executor() -> crate::Result<Option<crate::MetalExecutor>> {
    metal_or_skip(crate::MetalExecutor::new())
}

/// Only ordinary tests may skip a missing device. Keep all other setup errors.
#[cfg(gpu_metal)]
pub(crate) fn metal_or_skip<T>(result: crate::Result<T>) -> crate::Result<Option<T>> {
    metal_result_when(result, metal_required())
}

fn metal_result_when<T>(result: crate::Result<T>, required: bool) -> crate::Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(crate::InferError::Metal(message))
            if !required && message.contains("no Metal device") =>
        {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

/// Odd and even lengths exercise both Mamba factor slots. Cross the 4- and
/// 16-row tile sizes and the 256-row prefill boundary, then decode one row.
pub(crate) const SCAN_CHUNKS: &[usize] = &[3, 4, 5, 1, 2, 7, 15, 16, 17, 255, 256, 257, 1];

/// Check only the CPU oracles. Compare `[rows, width]` and the entire
/// carry at every boundary, since a later write can hide a lost state term.
pub(crate) fn assert_scan_composes<S: Clone, Bits: Eq + std::fmt::Debug>(
    initial: S,
    width: usize,
    scan: impl Fn(std::ops::Range<usize>, &mut S) -> crate::Result<crate::Tensor>,
    state_bits: impl Fn(&S) -> Bits,
) -> crate::Result<()> {
    let mut carried = initial.clone();
    let mut joined = Vec::new();
    let mut start = 0;
    for &rows in SCAN_CHUNKS {
        let end = start + rows;
        let part = scan(start..end, &mut carried)?;
        assert_eq!(part.shape(), [rows, width]);
        joined.extend(part.data().iter().map(|x| x.to_bits()));

        let mut whole = initial.clone();
        let prefix = scan(0..end, &mut whole)?;
        assert_eq!(prefix.shape(), [end, width]);
        let expected: Vec<_> = prefix.data().iter().map(|x| x.to_bits()).collect();
        assert_eq!(joined, expected, "output through row {end}");
        assert_eq!(
            state_bits(&carried),
            state_bits(&whole),
            "state after {end} rows"
        );
        start = end;
    }
    Ok(())
}

use std::ffi::{OsStr, OsString};
use std::sync::{Mutex, MutexGuard};

static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Single environment lock for tests: serializes writes and
/// restores each touched variable on exit, even on panic.
///
/// NOTE: tests that only read flags do not take it; it
/// protects writers from each other and removes leaks.
pub(crate) struct EnvGuard {
    _lock: MutexGuard<'static, ()>,
    saved: Vec<(OsString, Option<OsString>)>,
}

/// Takes the environment lock; a poisoned lock stays usable.
pub(crate) fn env_guard() -> EnvGuard {
    EnvGuard {
        _lock: ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner()),
        saved: Vec::new(),
    }
}

impl EnvGuard {
    fn remember(&mut self, name: &OsStr) {
        if !self.saved.iter().any(|(saved, _)| saved == name) {
            self.saved.push((name.to_owned(), std::env::var_os(name)));
        }
    }

    pub(crate) fn set(&mut self, name: impl AsRef<OsStr>, value: impl AsRef<OsStr>) {
        self.remember(name.as_ref());
        std::env::set_var(name, value);
    }

    pub(crate) fn remove(&mut self, name: impl AsRef<OsStr>) {
        self.remember(name.as_ref());
        std::env::remove_var(name);
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (name, value) in self.saved.drain(..).rev() {
            match value {
                Some(value) => std::env::set_var(&name, value),
                None => std::env::remove_var(&name),
            }
        }
    }
}

use std::path::PathBuf;

/// Resolves a reference voice fixture (`reti-fr.wav`, `reti-fr.txt`).
///
/// The copy embedded in `assets/voices/` is searched first: it is the
/// only one the public mirror receives, since `scripts/publish-saragossa.sh`
/// syncs only `crates/saragossa`. The fallback on `../../voices/` keeps
/// the reti tree as the historical single source while both coexist.
///
/// Returns `None` if neither exists, so the tests concerned
/// skip instead of failing.
pub(crate) fn voice_fixture(name: &str) -> Option<PathBuf> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let embedded = manifest.join("assets/voices").join(name);
    if embedded.is_file() {
        return Some(embedded);
    }
    let workspace = manifest.join("../../voices").join(name);
    workspace.is_file().then_some(workspace)
}

/// Local directory named by `var`; `None` (test skipped, or failure in
/// strict mode) if the variable is missing, empty or not a directory.
pub(crate) fn local_dir(var: &str) -> Option<PathBuf> {
    let dir = std::env::var_os(var)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .filter(|path| path.is_dir());
    if dir.is_none() {
        eprintln!("skip: {var} missing or not found (test on local weights)");
    }
    require_real_model(dir, var)
}

/// Requires a real-model precondition when strict mode is active.
pub(crate) fn require_real_model<T>(candidate: Option<T>, missing: &str) -> Option<T> {
    require_real_model_when(
        candidate,
        crate::runtime_flags::env_var("SARAGOSSA_REQUIRE_REAL_MODELS").as_deref() == Some("1"),
        missing,
    )
}

fn require_real_model_when<T>(candidate: Option<T>, required: bool, missing: &str) -> Option<T> {
    assert!(
        !required || candidate.is_some(),
        "SARAGOSSA_REQUIRE_REAL_MODELS=1: missing precondition: {missing}"
    );
    candidate
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "SARAGOSSA_REQUIRE_METAL=1: no Metal device available")]
    fn missing_raw_device_fails_in_required_runs() {
        let _ = require_metal_device_when(None::<()>, true);
    }

    #[test]
    fn missing_metal_is_skippable_only_outside_required_runs() -> crate::Result<()> {
        assert_eq!(require_metal_device_when(None::<()>, false), None);
        let missing = || Err::<(), _>(crate::InferError::Metal("no Metal device available".into()));
        assert_eq!(metal_result_when(missing(), false)?, None);
        assert!(matches!(metal_result_when(missing(), true),
            Err(crate::InferError::Metal(message)) if message == "no Metal device available"));
        for required in [false, true] {
            assert_eq!(require_metal_device_when(Some(42), required), Some(42));
            assert_eq!(metal_result_when(Ok(42), required)?, Some(42));
            let failed = Err::<(), _>(crate::InferError::Metal("pipeline failed".into()));
            assert!(metal_result_when(failed, required).is_err());
        }
        Ok(())
    }

    #[test]
    fn missing_real_model_still_skips_without_strict_mode() {
        assert_eq!(require_real_model_when(None::<()>, false, "fixture"), None);
    }

    #[test]
    #[should_panic(expected = "SARAGOSSA_REQUIRE_REAL_MODELS=1: missing precondition: fixture")]
    fn missing_real_model_fails_in_strict_mode() {
        let _ = require_real_model_when(None::<()>, true, "fixture");
    }

    #[test]
    fn voice_fixture_resolves_embedded_copy() {
        // The embedded copy is the only one the public mirror receives: if it
        // is missing, all the TTS parity tests skip silently.
        let wav = voice_fixture("reti-fr.wav").expect("invariant: embedded wav fixture");
        assert!(
            wav.ends_with("assets/voices/reti-fr.wav"),
            "resolved: {wav:?}"
        );
        assert!(voice_fixture("reti-fr.txt").is_some());
        assert_eq!(voice_fixture("absente-du-disque.wav"), None);
    }

    #[test]
    fn embedded_voice_fixture_matches_workspace_copy() {
        // Two copies of the same file diverge sooner or later: without this
        // guard, reti and the public mirror would test different voices.
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for name in ["reti-fr.wav", "reti-fr.txt"] {
            let workspace = manifest.join("../../voices").join(name);
            if !workspace.is_file() {
                continue; // standalone tree: a single copy, nothing to compare
            }
            let embedded = manifest.join("assets/voices").join(name);
            assert_eq!(
                std::fs::read(&embedded).ok(),
                std::fs::read(&workspace).ok(),
                "{name} differs between assets/voices and voices/"
            );
        }
    }

    #[test]
    fn env_guard_restores_previous_values() {
        const SET: &str = "SARAGOSSA_TEST_GUARD_SET";
        const NEW: &str = "SARAGOSSA_TEST_GUARD_NEW";
        // Names specific to this test: no other test reads them.
        std::env::set_var(SET, "a");
        {
            let mut env = env_guard();
            env.set(NEW, "x");
            env.set(SET, "b");
            env.set(SET, "c");
            env.remove(NEW);
            assert_eq!(std::env::var(SET).as_deref(), Ok("c"));
            assert!(std::env::var_os(NEW).is_none());
        }
        assert_eq!(std::env::var(SET).as_deref(), Ok("a"));
        assert!(std::env::var_os(NEW).is_none());
        std::env::remove_var(SET);
    }
}

#[cfg(all(gpu_metal, feature = "devtools"))]
pub(crate) mod abba;

mod cpu_oracles;
mod fast_math;
mod metal_dependencies;
mod ops_dependencies;
pub(crate) mod prefill;

fn rust_tokens(path: &str, text: &str) -> proc_macro2::TokenStream {
    text.parse::<proc_macro2::TokenStream>()
        .unwrap_or_else(|error| {
            let line = error.span().start().line;
            panic!("{path}:{line}: cannot tokenize Rust source: {error}")
        })
}

/// Read even the modules excluded by the current target or feature set.
fn rust_sources(dir: &str, visit: &mut impl FnMut(&str, &str)) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let entries = std::fs::read_dir(root.join(dir))
        .unwrap_or_else(|error| panic!("{dir}: cannot list sources: {error}"));
    for entry in entries {
        let path = entry
            .unwrap_or_else(|error| panic!("{dir}: cannot read directory entry: {error}"))
            .path();
        let relative = path
            .strip_prefix(root)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
            .to_string_lossy()
            .replace('\\', "/");
        if path.is_dir() {
            rust_sources(&relative, visit);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            let text = std::fs::read_to_string(path)
                .unwrap_or_else(|error| panic!("{relative}: cannot read Rust source: {error}"));
            visit(&relative, &text);
        }
    }
}
