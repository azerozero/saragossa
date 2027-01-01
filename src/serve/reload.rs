//! SIGHUP reloads the profile or model registry. With neither source it
//! drains the server unless ignored at launch.
//!
//! Hot: `serve.read_timeout_secs` (new connections), `serve.max_tokens_cap`
//! (next request), `serve.idle_unload_secs` (next idle wait of the engine),
//! `serve.max_tok_s` and `serve.gpu_share` (next token or command buffer; under
//! automatic yielding, the low share stays until idleness returns) and
//! `[[models]]`: the accepted list serves `/v1/models` right away, and the
//! engine thread applies it between two requests (`ServeState::set_models`), so
//! a request in progress finishes on its model before it is unloaded.
//! Limits: a bare HF reference is refused live (a local path with `config.json`
//! is required, unless the alias is already served); changing a model (same
//! alias, other path) empties its prefix cache and its sessions, like any
//! unload. The rest of the profile is read once (caches, queues, `OnceLock`
//! pools): if any other key changes, the whole reload is refused with the list
//! of keys and nothing is applied.
//! The CLI keeps its priority: the options are parsed again with the new profile.

use std::path::Path;
#[cfg(unix)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use saragossa::runtime_flags::{Profile, Resolved, HOT_KEYS};

use super::args::{config_from_entry, ServeArgs, ServeModelConfig};

// 0 = no reloaded value: keep the one from launch.
static READ_TIMEOUT_SECS: AtomicU64 = AtomicU64::new(0);
static MAX_TOKENS_CAP: AtomicUsize = AtomicUsize::new(0);
// Idle delay before unloading, 0 = never; written at launch, then by SIGHUP.
static IDLE_UNLOAD_SECS: AtomicU64 = AtomicU64::new(0);

/// Current idle delay in seconds (0: unloading disabled).
pub(super) fn idle_unload_secs() -> u64 {
    IDLE_UNLOAD_SECS.load(Ordering::Relaxed)
}

/// Publishes the idle delay from launch.
pub(super) fn set_idle_unload_secs(secs: u64) {
    IDLE_UNLOAD_SECS.store(secs, Ordering::Relaxed);
}

/// Current read timeout, `launch` until a reload has happened.
pub(super) fn read_timeout(launch: Duration) -> Duration {
    match READ_TIMEOUT_SECS.load(Ordering::Relaxed) {
        0 => launch,
        secs => Duration::from_secs(secs),
    }
}

/// Current `max_tokens` cap, `launch` until a reload has happened.
pub(super) fn max_tokens_cap(launch: usize) -> usize {
    match MAX_TOKENS_CAP.load(Ordering::Relaxed) {
        0 => launch,
        cap => cap,
    }
}

// Accepted model list (None before launch completes) and the one the engine
// thread has not applied yet.
static MODELS: Mutex<Option<Vec<ServeModelConfig>>> = Mutex::new(None);
static PENDING: Mutex<Option<Vec<ServeModelConfig>>> = Mutex::new(None);

fn lock(
    slot: &Mutex<Option<Vec<ServeModelConfig>>>,
) -> std::sync::MutexGuard<'_, Option<Vec<ServeModelConfig>>> {
    slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Serializes the tests that read or write the global lists.
#[cfg(test)]
pub(super) static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Declares the launch list, with HF references resolved; before that, SIGHUP is refused.
pub(super) fn set_launch_models(models: &[ServeModelConfig]) {
    *lock(&MODELS) = Some(models.to_vec());
}

/// Ids served by `/v1/models`, `launch` until a reload.
pub(super) fn model_ids(launch: &[String]) -> Vec<String> {
    match &*lock(&MODELS) {
        Some(models) => models.iter().map(|m| m.id.clone()).collect(),
        None => launch.to_vec(),
    }
}

/// Accepted list that the engine still has to apply, exactly once. It becomes
/// the `/v1/models` list here, when the engine takes it.
#[cfg(test)]
pub(super) fn take_pending_models() -> Option<Vec<ServeModelConfig>> {
    take_pending_generation().map(|(_, models)| models)
}

/// Takes the pending list together with the generation that the take publishes.
fn take_pending_generation() -> Option<(u64, Vec<ServeModelConfig>)> {
    // Lock order: PENDING then MODELS, like `effective_models`.
    let mut pending = lock(&PENDING);
    let models = pending.take()?;
    *lock(&MODELS) = Some(models.clone());
    let generation = APPLIED_GENERATION.fetch_add(1, Ordering::AcqRel) + 1;
    Some((generation, models))
}

/// Lists published by a take, which each engine applies once.
static APPLIED_GENERATION: AtomicU64 = AtomicU64::new(0);

/// List that an engine which applied generation `seen` must apply: the one it
/// takes from pending, or the last one published by another engine. With a
/// single engine, this is exactly the former single take.
pub(super) fn sync_models(seen: &mut u64) -> Option<Vec<ServeModelConfig>> {
    let mut models = take_pending_generation().map(|(generation, models)| {
        *seen = generation;
        models
    });
    let models_slot = lock(&MODELS);
    let generation = APPLIED_GENERATION.load(Ordering::Acquire);
    if generation != *seen {
        *seen = generation;
        models = models_slot.clone().or(models);
    }
    models
}

/// Last accepted list, applied or not: the base of the next reload.
fn effective_models() -> Option<Vec<ServeModelConfig>> {
    lock(&PENDING).clone().or_else(|| lock(&MODELS).clone())
}

/// Same model: identical alias and path (otherwise removal + addition).
pub(super) fn same_model(a: &ServeModelConfig, b: &ServeModelConfig) -> bool {
    a.id == b.id && a.path == b.path
}

/// Ids removed and added from `old` to `new`; a modified model appears in both.
pub(super) fn diff_models(
    old: &[ServeModelConfig],
    new: &[ServeModelConfig],
) -> (Vec<String>, Vec<String>) {
    let only = |from: &[ServeModelConfig], other: &[ServeModelConfig]| {
        from.iter()
            .filter(|m| !other.iter().any(|o| same_model(m, o)))
            .map(|m| m.id.clone())
            .collect()
    };
    (only(old, new), only(new, old))
}

/// Validates the whole list; a bare HF reference is never resolved live: it is
/// accepted only if its alias is already served (the resolved path is kept),
/// and the other paths must be directories with a readable `config.json`.
/// NOTE: these paths come from the operator's TOML profile, which is trusted:
/// no confinement is added, since the profile has the rights of the server
/// user. All errors are listed.
fn validate_models(
    mut wanted: Vec<ServeModelConfig>,
    current: &[ServeModelConfig],
) -> Result<Vec<ServeModelConfig>, String> {
    let mut errors = Vec::new();
    for model in &mut wanted {
        if let Some(old) = current.iter().find(|c| c.id == model.id) {
            if model.hf_repo.is_some() {
                model.path = old.path.clone();
                model.hf_repo = None;
            }
        }
        if let Err(e) = readable_dir(&model.path) {
            errors.push(format!("model {}: {}: {e}", model.id, model.path.display()));
        }
    }
    if errors.is_empty() {
        Ok(wanted)
    } else {
        Err(errors.join("; "))
    }
}

fn readable_dir(path: &Path) -> std::io::Result<()> {
    std::fs::File::open(path.join("config.json")).map(|_| ())
}

/// New profile, changed keys, ids of removed and added models.
type Reloaded = (Profile, Vec<&'static str>, (Vec<String>, Vec<String>));

/// Re-reads the optional profile and registry before publishing any changes.
fn reload(
    source: Option<&str>,
    sets: &[String],
    cli: &[String],
    current: &Profile,
    current_models: &[ServeModelConfig],
) -> Result<Reloaded, String> {
    let next = Resolved::resolve(source, sets)
        .map_err(|e| e.to_string())?
        .profile;
    let changed = current.changed_keys(&next);
    let frozen: Vec<_> = changed
        .iter()
        .filter(|key| !HOT_KEYS.contains(key))
        .collect();
    if !frozen.is_empty() {
        return Err(format!("restart required for {frozen:?}"));
    }
    let args = ServeArgs::parse_with(&next, cli.to_vec()).map_err(|e| e.to_string())?;
    // Base: the launch list (CLI, prompt, TOML); without `[[models]]` in the
    // profile nothing changes. Otherwise the models from the previous TOML are
    // replaced by those of the new one, and those from the CLI or the prompt stay.
    let models = if args.models_file {
        args.models.clone()
    } else if next.models.is_empty() {
        current_models.to_vec()
    } else {
        let mut list: Vec<ServeModelConfig> = current_models
            .iter()
            .filter(|m| !current.models.iter().any(|e| e.id == m.id))
            .cloned()
            .collect();
        for entry in &next.models {
            if !list.iter().any(|m| m.id == entry.id) {
                list.push(config_from_entry(entry).map_err(|e| e.to_string())?);
            }
        }
        list
    };
    let models = validate_models(models, current_models)?;
    super::qwen4::validate_engines(&models, args.engines).map_err(|e| e.to_string())?;
    super::qwen4::validate_speculation(&models, saragossa::runtime_flags::env_var)
        .map_err(|e| e.to_string())?;
    // `env_var` re-reads the profile installed at launch: on reload, the new
    // profile's value wins, unless set by the CLI or an environment variable.
    let pinned = |flag: &str, env: &str| {
        cli.iter().any(|a| a == flag)
            || [env.to_string(), env.replacen("SARAGOSSA_", "RETI_", 1)]
                .iter()
                .any(|name| saragossa::runtime_flags::env_var_os_exact(name).is_some())
    };
    let max_tok_s = if pinned("--max-tok-s", "SARAGOSSA_RUST_MAX_TOK_S") {
        args.max_tok_s
    } else if changed.contains(&"serve.max_tok_s") {
        next.serve.max_tok_s
    } else {
        saragossa::decode_max_tokens_per_s()
    };
    // Validate the effective list and rate before publishing any hot key.
    // A model-only reload can introduce Qwen4 under an unchanged rate limit.
    super::qwen4::validate_token_rate(&models, max_tok_s).map_err(|e| e.to_string())?;
    let diff = diff_models(current_models, &models);
    READ_TIMEOUT_SECS.store(args.read_timeout.as_secs(), Ordering::Relaxed);
    MAX_TOKENS_CAP.store(args.max_tokens_cap, Ordering::Relaxed);
    set_idle_unload_secs(
        if pinned("--idle-unload-secs", "SARAGOSSA_RUST_IDLE_UNLOAD_SECS") {
            args.idle_unload_secs
        } else {
            next.serve.idle_unload_secs.unwrap_or(0)
        },
    );
    if changed.contains(&"serve.max_tok_s") {
        saragossa::set_decode_max_tokens_per_s(max_tok_s);
    }
    // Without an environment variable, the re-parsed CLI already pins `--gpu-share`.
    if changed.contains(&"serve.gpu_share") {
        super::auto_yield::set_configured(args.gpu_share.unwrap_or(100));
    }
    if !(diff.0.is_empty() && diff.1.is_empty()) {
        *lock(&PENDING) = Some(models);
    }
    Ok((next, changed, diff))
}

static RELOAD_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn failed() -> bool {
    RELOAD_FAILED.load(Ordering::Relaxed)
}

// One bit per raised signal number that has not been consumed yet.
#[cfg(unix)]
static RAISED: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
static DRAIN_ON_HANGUP: AtomicBool = AtomicBool::new(false);

/// A shutdown request stays latched so the relay can see it even before
/// the signal thread wakes up. Reloads still consume their bit.
#[cfg(unix)]
pub(super) fn hangup_pending() -> bool {
    DRAIN_ON_HANGUP.load(Ordering::Relaxed)
        && RAISED.load(Ordering::Relaxed) & (1 << libc::SIGHUP) != 0
}

#[cfg(unix)]
extern "C" fn on_signal(signal: libc::c_int) {
    // NOTE: a lock-free atomic RMW, the handler's only operation.
    RAISED.fetch_or(1 << signal, Ordering::Relaxed);
}

/// Replaces the action of `signal` with raising a flag, read by [`take`].
#[cfg(unix)]
#[allow(unsafe_code)]
pub(super) fn trap(signal: libc::c_int) {
    // SAFETY: the handler only does an atomic `fetch_or`, which is async-signal-safe.
    unsafe {
        libc::signal(
            signal,
            on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t,
        );
    }
}

/// Consumes the flag of `signal`: true if it was raised since the last call.
#[cfg(unix)]
pub(super) fn take(signal: libc::c_int) -> bool {
    RAISED.fetch_and(!(1 << signal), Ordering::Relaxed) & (1 << signal) != 0
}

/// Query before installing a handler so even a concurrent hangup stays
/// ignored when the launcher (for example, nohup) requested SIG_IGN.
#[cfg(unix)]
#[allow(unsafe_code, reason = "query the inherited Unix signal disposition")]
fn ignores_sighup() -> bool {
    let mut previous = std::mem::MaybeUninit::uninit();
    // SAFETY: a null action leaves SIGHUP unchanged. On success sigaction
    // has initialized the correctly sized and aligned output buffer.
    unsafe {
        libc::sigaction(libc::SIGHUP, std::ptr::null(), previous.as_mut_ptr()) == 0
            && previous.assume_init().sa_sigaction == libc::SIG_IGN
    }
}

/// A hangup can leave stderr attached to a dead terminal. Log best-effort
/// so a failed write cannot stop the watcher or interrupt shutdown.
#[cfg(unix)]
pub(super) fn watch(
    source: Option<String>,
    models_file: bool,
    sets: Vec<String>,
    cli: Vec<String>,
    profile: Profile,
) {
    // Either source explicitly requests reloads, even under nohup.
    let drain_on_hangup = source.is_none() && !models_file;
    if drain_on_hangup && ignores_sighup() {
        return;
    }
    DRAIN_ON_HANGUP.store(drain_on_hangup, Ordering::Relaxed);
    trap(libc::SIGHUP);
    std::thread::spawn(move || {
        let mut current = profile;
        loop {
            std::thread::sleep(Duration::from_millis(250));
            if drain_on_hangup {
                if hangup_pending() {
                    return super::relay::hangup_and_exit();
                }
                continue;
            }
            if !take(libc::SIGHUP) {
                continue;
            }
            let Some(models) = effective_models() else {
                serve_log!("saragossa serve: reload refused: launch in progress");
                continue;
            };
            match reload(source.as_deref(), &sets, &cli, &current, &models) {
                Ok((next, changed, (removed, added))) => {
                    serve_log!(
                        "saragossa serve: configuration reloaded, changed keys {changed:?}, models removed {removed:?} added {added:?}"
                    );
                    RELOAD_FAILED.store(false, Ordering::Relaxed);
                    current = next;
                }
                Err(message) => {
                    RELOAD_FAILED.store(true, Ordering::Relaxed);
                    serve_log!(
                        "saragossa serve: warning: reload refused: {message}; keeping old configuration"
                    );
                }
            }
        }
    });
}

#[cfg(not(unix))]
pub(super) fn watch(_: Option<String>, _: bool, _: Vec<String>, _: Vec<String>, _: Profile) {}

#[cfg(test)]
mod tests {
    use super::*;

    // The atomics are process-global: `reload` writes them, so any test that
    // calls it or reads them takes TEST_LOCK.
    #[test]
    fn hot_keys_apply_and_frozen_keys_are_refused() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The atomics are global: reset them to 0 even on failure.
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                READ_TIMEOUT_SECS.store(0, Ordering::Relaxed);
                MAX_TOKENS_CAP.store(0, Ordering::Relaxed);
            }
        }
        let _reset = Reset;
        let dir = std::env::temp_dir().join(format!("saragossa-reload-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temporary directory");
        let file = dir.join("p.toml");
        let path = file.to_str().expect("utf8").to_string();
        let write = |text: &str| std::fs::write(&file, text).expect("write");
        write("[serve]\nqueue = 4\nmax_tokens_cap = 100\n");
        let current = Resolved::resolve(Some(&path), &[]).expect("profil").profile;
        assert_eq!(max_tokens_cap(4096), 4096);

        write("[serve]\nqueue = 4\nmax_tokens_cap = 50\nread_timeout_secs = 7\n");
        let (next, changed, _) = reload(Some(&path), &[], &[], &current, &[]).expect("chaud");
        assert_eq!(changed, ["serve.read_timeout_secs", "serve.max_tokens_cap"]);
        assert_eq!(max_tokens_cap(4096), 50);
        assert_eq!(
            read_timeout(Duration::from_secs(30)),
            Duration::from_secs(7)
        );

        write("[serve]\nqueue = 9\nmax_tokens_cap = 10\n");
        let error = reload(Some(&path), &[], &[], &next, &[]).expect_err("froid");
        assert!(error.contains("serve.queue"), "{error}");
        assert_eq!(max_tokens_cap(4096), 50, "refusal has no partial effect");

        write("[serve\n");
        assert!(reload(Some(&path), &[], &[], &next, &[]).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    fn model(id: &str, path: &str) -> ServeModelConfig {
        ServeModelConfig {
            id: id.to_string(),
            path: path.into(),
            hf_repo: None,
        }
    }

    #[test]
    fn diff_lists_removed_added_and_modified() {
        let old = [model("a", "/x/a"), model("b", "/x/b"), model("c", "/x/c")];
        let new = [model("a", "/x/a"), model("b", "/y/b"), model("d", "/x/d")];
        let (removed, added) = diff_models(&old, &new);
        assert_eq!(removed, ["b", "c"]);
        assert_eq!(added, ["b", "d"]);
        assert_eq!(diff_models(&old, &old), (vec![], vec![]));
    }

    // Only one test touches the global MODELS and PENDING lists.
    #[test]
    fn idle_unload_secs_follows_the_reloaded_profile() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                IDLE_UNLOAD_SECS.store(0, Ordering::Relaxed);
            }
        }
        let _reset = Reset;
        let dir = std::env::temp_dir().join(format!("saragossa-idle-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temporary directory");
        let file = dir.join("p.toml");
        let path = file.to_str().expect("utf8").to_string();
        let write = |text: &str| std::fs::write(&file, text).expect("write");
        write("[serve]\nidle_unload_secs = 60\n");
        let (second, _, _) = reload(Some(&path), &[], &[], &Profile::default(), &[]).expect("60");
        assert_eq!(idle_unload_secs(), 60);
        write("[serve]\n");
        reload(Some(&path), &[], &[], &second, &[]).expect("0");
        assert_eq!(idle_unload_secs(), 0, "60 then 0: the new profile wins");
    }

    #[test]
    fn max_tok_s_and_gpu_share_follow_the_profile_unless_pinned() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                saragossa::set_decode_max_tokens_per_s(None);
                super::super::auto_yield::set_configured(100);
            }
        }
        let _reset = Reset;
        let dir = std::env::temp_dir().join(format!("saragossa-share-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temporary directory");
        let file = dir.join("p.toml");
        let path = file.to_str().expect("utf8").to_string();
        let write = |text: &str| std::fs::write(&file, text).expect("write");
        let rate = || saragossa::decode_max_tokens_per_s().map(f64::round);
        write("[serve]\nmax_tok_s = 20.0\ngpu_share = 50\n");
        let (first, _, _) = reload(Some(&path), &[], &[], &Profile::default(), &[]).expect("1");
        assert_eq!((rate(), saragossa::gpu_share()), (Some(20.0), 50));
        write("[serve]\nmax_tok_s = 30.0\ngpu_share = 60\n");
        let (second, _, _) = reload(Some(&path), &[], &[], &first, &[]).expect("2");
        assert_eq!((rate(), saragossa::gpu_share()), (Some(30.0), 60));
        write("[serve]\n");
        let (third, _, _) = reload(Some(&path), &[], &[], &second, &[]).expect("3");
        assert_eq!(
            (rate(), saragossa::gpu_share()),
            (None, 100),
            "keys removed"
        );
        // The CLI pins both, the environment pins max_tok_s.
        write("[serve]\nmax_tok_s = 30.0\ngpu_share = 60\n");
        let cli = ["--gpu-share", "40", "--max-tok-s", "10"].map(String::from);
        reload(Some(&path), &[], &cli, &third, &[]).expect("CLI");
        assert_eq!((rate(), saragossa::gpu_share()), (Some(10.0), 40));
        super::super::args::with_env("SARAGOSSA_RUST_MAX_TOK_S", "15", || {
            reload(Some(&path), &[], &[], &third, &[]).expect("env");
        });
        assert_eq!(rate(), Some(15.0));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn qwen4_token_rate_reload_is_refused_without_partial_changes() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                *lock(&MODELS) = None;
                *lock(&PENDING) = None;
                READ_TIMEOUT_SECS.store(0, Ordering::Relaxed);
                MAX_TOKENS_CAP.store(0, Ordering::Relaxed);
                IDLE_UNLOAD_SECS.store(0, Ordering::Relaxed);
                saragossa::set_decode_max_tokens_per_s(None);
                super::super::auto_yield::set_configured(100);
            }
        }
        let _reset = Reset;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen4_moe"}"#,
        )
        .unwrap();
        let current_models = [model("qwen4", dir.path().to_str().unwrap())];
        set_launch_models(&current_models);
        *lock(&PENDING) = None;
        READ_TIMEOUT_SECS.store(30, Ordering::Relaxed);
        MAX_TOKENS_CAP.store(128, Ordering::Relaxed);
        IDLE_UNLOAD_SECS.store(60, Ordering::Relaxed);
        saragossa::set_decode_max_tokens_per_s(None);
        super::super::auto_yield::set_configured(100);
        let file = dir.path().join("p.toml");
        // The current Qwen4 was selected interactively, so it is absent from
        // the profile and must be checked in the effective merged model list.
        std::fs::write(
            &file,
            format!(
                "[serve]\nmax_tok_s = 20.0\nread_timeout_secs = 7\nmax_tokens_cap = 64\nidle_unload_secs = 10\ngpu_share = 50\n[[models]]\nid = \"added\"\npath = {:?}\n",
                dir.path().to_str().unwrap()
            ),
        )
        .unwrap();
        let error = reload(
            Some(file.to_str().expect("utf8")),
            &[],
            &[],
            &Profile::default(),
            &current_models,
        )
        .unwrap_err();
        assert!(
            error.contains("Qwen4") && error.contains("token-rate"),
            "{error}"
        );
        assert_eq!(read_timeout(Duration::ZERO), Duration::from_secs(30));
        assert_eq!(max_tokens_cap(4096), 128);
        assert_eq!(idle_unload_secs(), 60);
        assert_eq!(saragossa::gpu_share(), 100);
        assert_eq!(saragossa::decode_max_tokens_per_s(), None);
        assert_eq!(model_ids(&[]), ["qwen4"]);
        assert!(lock(&PENDING).is_none());
    }

    #[test]
    fn adding_qwen4_checks_unchanged_and_pinned_token_rates() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                *lock(&MODELS) = None;
                *lock(&PENDING) = None;
                READ_TIMEOUT_SECS.store(0, Ordering::Relaxed);
                MAX_TOKENS_CAP.store(0, Ordering::Relaxed);
                IDLE_UNLOAD_SECS.store(0, Ordering::Relaxed);
                saragossa::set_decode_max_tokens_per_s(None);
            }
        }
        let _reset = Reset;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen4_exp"}"#,
        )
        .unwrap();
        set_launch_models(&[]);
        *lock(&PENDING) = None;
        saragossa::set_decode_max_tokens_per_s(Some(20.0));
        let file = dir.path().join("p.toml");
        let models = format!(
            "[[models]]\nid = \"qwen4\"\npath = {:?}\n",
            dir.path().to_str().unwrap()
        );
        let current = Profile::parse("[serve]\nmax_tok_s = 20.0\n").unwrap();
        std::fs::write(&file, format!("[serve]\nmax_tok_s = 20.0\n{models}")).unwrap();
        let path = Some(file.to_str().expect("utf8"));
        let error = reload(path, &[], &[], &current, &[]).unwrap_err();
        assert!(
            error.contains("Qwen4") && error.contains("token-rate"),
            "{error}"
        );
        assert!(lock(&PENDING).is_none());

        // Removing the TOML limit still leaves CLI or environment limits active.
        std::fs::write(&file, &models).unwrap();
        let cli = ["--max-tok-s", "10"].map(String::from);
        let error = reload(path, &[], &cli, &current, &[]).unwrap_err();
        assert!(error.contains("token-rate"), "{error}");
        for name in ["SARAGOSSA_RUST_MAX_TOK_S", "RETI_RUST_MAX_TOK_S"] {
            super::super::args::with_env(name, "15", || {
                let error = reload(path, &[], &[], &current, &[]).unwrap_err();
                assert!(error.contains("token-rate"), "{name}: {error}");
            });
        }
        assert_eq!(
            saragossa::decode_max_tokens_per_s().map(f64::round),
            Some(20.0)
        );
        assert!(model_ids(&[]).is_empty());
        assert!(lock(&PENDING).is_none());

        // With no pinned limit, removing it and adding Qwen4 is valid atomically.
        reload(path, &[], &[], &current, &[]).unwrap();
        assert_eq!(saragossa::decode_max_tokens_per_s(), None);
        assert_eq!(lock(&PENDING).as_ref().unwrap()[0].id, "qwen4");
    }

    #[test]
    fn idle_unload_env_pins_the_delay_under_both_names() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("saragossa-idle-env-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temporary directory");
        let file = dir.join("p.toml");
        std::fs::write(&file, "[serve]\nidle_unload_secs = 60\n").expect("write");
        let path = file.to_str().expect("utf8").to_string();
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                IDLE_UNLOAD_SECS.store(0, Ordering::Relaxed);
            }
        }
        let _reset = Reset;
        for name in [
            "SARAGOSSA_RUST_IDLE_UNLOAD_SECS",
            "RETI_RUST_IDLE_UNLOAD_SECS",
        ] {
            super::super::args::with_env(name, "7", || {
                reload(Some(&path), &[], &[], &Profile::default(), &[]).expect(name);
            });
            assert_eq!(
                idle_unload_secs(),
                7,
                "{name} takes precedence over the reloaded profile"
            );
            IDLE_UNLOAD_SECS.store(0, Ordering::Relaxed);
        }
    }

    #[test]
    fn model_list_is_atomic_and_applied_by_the_engine() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Global lists: empty them even on failure.
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                *lock(&MODELS) = None;
                *lock(&PENDING) = None;
                READ_TIMEOUT_SECS.store(0, Ordering::Relaxed);
                MAX_TOKENS_CAP.store(0, Ordering::Relaxed);
            }
        }
        let _reset = Reset;
        let dir = std::env::temp_dir().join(format!("saragossa-models-{}", std::process::id()));
        let (a, b) = (dir.join("a"), dir.join("b"));
        std::fs::create_dir_all(&a).expect("dossier a");
        std::fs::create_dir_all(&b).expect("dossier b");
        for d in [&a, &b] {
            std::fs::write(d.join("config.json"), "{}").expect("config");
        }
        let file = dir.join("p.toml");
        let path = file.to_str().expect("utf8").to_string();
        let write = |text: String| std::fs::write(&file, text).expect("write");
        let toml = |entries: &[(&str, &Path)]| {
            entries
                .iter()
                .map(|(id, p)| {
                    format!(
                        "[[models]]\nid = \"{id}\"\npath = {:?}\n",
                        p.to_str().expect("utf8")
                    )
                })
                .collect::<String>()
        };
        let start = [
            model("a", a.to_str().expect("utf8")),
            model("b", b.to_str().expect("utf8")),
        ];
        set_launch_models(&start);
        write(toml(&[("a", &a), ("b", &b)]));
        let current = Resolved::resolve(Some(&path), &[]).expect("profil").profile;

        // Atomic error: an unreadable path also blocks the valid addition.
        write(toml(&[("a", &a), ("c", &b), ("d", &dir.join("absent"))]));
        let error = reload(Some(&path), &[], &[], &current, &start).expect_err("refus");
        assert!(error.contains("model d"), "{error}");
        assert!(take_pending_models().is_none());
        assert_eq!(model_ids(&[]), ["a", "b"], "previous state kept");

        // Removal of b: /v1/models drops it right away, the engine applies it afterwards.
        write(toml(&[("a", &a)]));
        let (_, _, (removed, added)) =
            reload(Some(&path), &[], &[], &current, &start).expect("retrait");
        assert_eq!((removed, added), (vec!["b".to_string()], vec![]));
        assert_eq!(model_ids(&[]), ["a", "b"], "published by the engine only");
        let pending = take_pending_models().expect("liste en attente");
        assert_eq!(pending.len(), 1);
        assert_eq!(model_ids(&[]), ["a"]);
        assert!(take_pending_models().is_none());

        // Model chosen at the prompt: neither CLI nor TOML, it survives reloads.
        let picked = model("p", a.to_str().expect("utf8"));
        let launch = [start[0].clone(), picked.clone()];
        write(String::new());
        let bare = Resolved::resolve(Some(&path), &[]).expect("profil").profile;
        reload(Some(&path), &[], &[], &bare, &launch).expect("sans [[models]]");
        assert!(take_pending_models().is_none(), "list intact");
        write(toml(&[("b", &b)]));
        reload(Some(&path), &[], &[], &bare, &launch).expect("avec [[models]]");
        let ids: Vec<_> = take_pending_models()
            .expect("liste")
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(ids, ["a", "p", "b"]);

        // Two engines: the first takes the list, the second applies the published
        // list, once each.
        let mut first = APPLIED_GENERATION.load(Ordering::Acquire);
        let mut second = first;
        *lock(&PENDING) = Some(launch.to_vec());
        let len = |models: Option<Vec<ServeModelConfig>>| models.map(|models| models.len());
        assert_eq!(len(sync_models(&mut first)), Some(2));
        assert_eq!(model_ids(&[]), ["a", "p"], "published by the take");
        assert_eq!(len(sync_models(&mut second)), Some(2));
        assert_eq!(len(sync_models(&mut first)), None);
        assert_eq!(len(sync_models(&mut second)), None);
        let _ = std::fs::remove_dir_all(dir);
    }
}
