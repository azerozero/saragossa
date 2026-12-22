fn private_dir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    dir
}

use super::*;

fn fixture(store: &Store, id: u8) -> (CausalDecoder, Request, CausalDecoderPromptState) {
    let model = CausalDecoder::from_tensors(
        crate::decoder::tests::test_weights(),
        CausalDecoderConfig::default(),
    )
    .unwrap();
    let state = model.prefill_prompt_state_uncached(&[0, 1]).unwrap();
    let request = Request {
        root: store.root.join(format!("entry-{}", storage::digest(&[id]))),
        key: Key {
            version: FORMAT_VERSION,
            position_sha256: None,
            prompt_sha256: storage::digest(&[0, 1]),
            tokens: 2,
            sources: vec![],
            binary_sha256: storage::binary_sha256().unwrap().into(),
            mode: SnapshotMode::Ar,
            config: "synthetic".into(),
            kv_dtype: "f32".into(),
            runtime_sha256: "test".into(),
            little_endian: cfg!(target_endian = "little"),
        },
    };
    (model, request, state)
}
fn payload(model: &CausalDecoder, request: &Request, state: &CausalDecoderPromptState) -> Payload {
    let mut writer = Writer::buffered(&request.root, u64::MAX);
    let layers = state
        .cache
        .layers
        .iter()
        .map(|layer| Layer::write(layer, &mut writer, model).unwrap())
        .collect();
    let manifest = Manifest {
        rope_delta: 0,
        vision_positions: None,
        key: request.key.clone(),
        position: state.position(),
        layers,
        final_state: Dense::write(&state.final_state, &mut writer).unwrap(),
        history: None,
        captures: None,
    };
    writer.finish_buffered(&manifest).unwrap()
}
fn wait(store: &Store) {
    let deadline = Instant::now() + std::time::Duration::from_secs(10);
    while store.busy.load(Ordering::Acquire) {
        assert!(Instant::now() < deadline, "worker stuck");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}
fn publish(store: &Store, request: &Request, payload: Payload) {
    store
        .submit(request, payload, store.reserve().unwrap())
        .unwrap();
    wait(store);
}

#[test]
fn restart_preserves_bits_and_greedy_tokens() {
    let root = private_dir();
    let store = Store::open(root.path(), 1 << 20, 0).unwrap();
    let (model, request, state) = fixture(&store, 1);
    publish(&store, &request, payload(&model, &request, &state));
    drop(store);
    let restarted = Store::open(root.path(), 1 << 20, 0).unwrap();
    let restored = restarted.read(&model, &request).unwrap();
    assert_eq!(
        state
            .final_state
            .data()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        restored
            .final_state
            .data()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    for (before, after) in state.cache.layers.iter().zip(&restored.cache.layers) {
        assert_eq!(
            before.keys.snapshot_segments(),
            after.keys.snapshot_segments()
        );
        assert_eq!(
            before.values.snapshot_segments(),
            after.values.snapshot_segments()
        );
    }
    let generate = |state| {
        model
            .generate_greedy_timed_from_prompt_state_with_options(
                state,
                std::time::Duration::ZERO,
                12,
                &GenerationOptions::default(),
            )
            .unwrap()
            .tokens
    };
    assert_eq!(
        generate(state),
        generate(CausalDecoderPromptState::new(
            restored.cache,
            restored.final_state
        ))
    );
}

#[test]
fn corruption_and_incompatible_headers_are_deleted() {
    for failure in [
        "blob",
        "checksum",
        "version",
        "tokens",
        "dtype",
        "model",
        "oversized",
    ] {
        let root = private_dir();
        let store = Store::open(root.path(), 1 << 20, 0).unwrap();
        let (model, request, state) = fixture(&store, 1);
        let mut data = payload(&model, &request, &state);
        match failure {
            "blob" | "checksum" => {}
            _ => {
                let mut manifest: serde_json::Value =
                    serde_json::from_slice(&data.manifest).unwrap();
                match failure {
                    "version" => manifest["key"]["version"] = 999.into(),
                    "tokens" => manifest["key"]["tokens"] = 999.into(),
                    "dtype" => manifest["key"]["kv_dtype"] = "wrong".into(),
                    "model" => manifest["key"]["config"] = "wrong".into(),
                    "oversized" => {
                        manifest["layers"][0]["keys"]["segments"][0]["bytes"] = u64::MAX.into()
                    }
                    _ => unreachable!(),
                }
                data.manifest = serde_json::to_vec(&manifest).unwrap();
            }
        }
        publish(&store, &request, data);
        if failure == "blob" {
            let manifest: Manifest =
                serde_json::from_slice(&fs::read(request.root.join("manifest.json")).unwrap())
                    .unwrap();
            let blob = &manifest.layers[0].keys.segments[0];
            let path = request.root.join(&blob.file);
            let mut bytes = fs::read(&path).unwrap();
            bytes[0] ^= 1;
            fs::write(path, bytes).unwrap();
        }
        if failure == "checksum" {
            fs::write(request.root.join("manifest.sha256"), "0".repeat(64)).unwrap();
        }
        assert!(store.read(&model, &request).is_none(), "{failure}");
        assert!(!request.root.exists(), "{failure}");
    }
}

#[test]
fn budget_priority_and_lru_survive_restart() {
    let root = private_dir();
    let initial = Store::open(root.path(), 1 << 20, 2).unwrap();
    let (model, first, state) = fixture(&initial, 1);
    let size = payload(&model, &first, &state).bytes();
    drop(initial);
    let store = Store::open(root.path(), size * 2, 2).unwrap();
    let (_, mut second, _) = fixture(&store, 2);
    let (_, mut third, _) = fixture(&store, 3);
    // Priority is a server decision; the content is not loaded here.
    second.key.tokens = 3;
    third.key.tokens = 3;
    publish(&store, &first, payload(&model, &first, &state));
    publish(&store, &second, payload(&model, &second, &state));
    publish(&store, &third, payload(&model, &third, &state));
    assert!(first.root.exists());
    assert!(!second.root.exists());
    assert!(third.root.exists());
    assert!(tree_bytes(root.path()).is_err()); // depth above the entry format
    let used: u64 = store
        .disk
        .lock()
        .unwrap()
        .entries
        .iter()
        .map(|e| e.bytes)
        .sum();
    assert!(used <= size * 2);
    drop(store);
    let restarted = Store::open(root.path(), size, 2).unwrap();
    assert!(first.root.exists());
    assert!(!third.root.exists());
    assert_eq!(restarted.disk.lock().unwrap().entries.len(), 1);
}

#[test]
fn lru_touch_changes_the_victim() {
    let root = private_dir();
    let store = Store::open(root.path(), 1 << 20, 0).unwrap();
    let (model, first, state) = fixture(&store, 1);
    let (_, second, _) = fixture(&store, 2);
    let (_, third, _) = fixture(&store, 3);
    let size = payload(&model, &first, &state).bytes();
    publish(&store, &first, payload(&model, &first, &state));
    publish(&store, &second, payload(&model, &second, &state));
    assert!(store.read(&model, &first).is_some());
    let mut disk = store.disk.lock().unwrap();
    disk.write(
        &store.root,
        size * 2,
        &Job {
            tokens: third.key.tokens,
            name: third.root.file_name().unwrap().to_str().unwrap().into(),
            priority: false,
            payload: payload(&model, &third, &state),
            _permit: store.reserve().unwrap(),
            _memory: None,
        },
    )
    .unwrap();
    assert!(first.root.exists());
    assert!(!second.root.exists());
    assert!(third.root.exists());
}

#[test]
fn admission_is_bounded_and_read_does_not_wait_for_writer() {
    let root = private_dir();
    let store = Store::open(root.path(), 1 << 20, 0).unwrap();
    let (model, request, state) = fixture(&store, 1);
    publish(&store, &request, payload(&model, &request, &state));
    let permit = store.reserve().unwrap();
    assert!(store.reserve().is_none());
    let guard = store.disk.lock().unwrap();
    assert!(store.read(&model, &request).is_none());
    drop(guard);
    drop(permit);
    assert!(store.reserve().is_some());
    assert!(Store::open(root.path(), 1 << 20, 0).is_err());
}

#[test]
fn interrupted_publication_and_oversized_entry() {
    let root = private_dir();
    fs::create_dir(root.path().join("pending")).unwrap();
    fs::write(root.path().join("pending/partial"), b"interrupted").unwrap();
    let store = Store::open(root.path(), 1, 0).unwrap();
    assert!(!root.path().join("pending").exists());
    let (model, request, state) = fixture(&store, 1);
    publish(&store, &request, payload(&model, &request, &state));
    assert!(!request.root.exists());
    let mut writer = Writer::buffered(&request.root, 1);
    assert!(writer.f32(&[1.0]).is_err());
}

#[test]
fn publication_replaces_a_stray_pending_file() {
    let root = private_dir();
    let store = Store::open(root.path(), 1 << 20, 0).unwrap();
    let pending = store.root.join("pending");
    fs::write(&pending, b"leftover").unwrap();
    let (model, request, state) = fixture(&store, 1);
    publish(&store, &request, payload(&model, &request, &state));
    assert!(store.read(&model, &request).is_some());
    assert!(!pending.exists());

    #[cfg(unix)]
    {
        let target = private_dir();
        std::os::unix::fs::symlink(target.path(), &pending).unwrap();
        let (_, second, _) = fixture(&store, 2);
        publish(&store, &second, payload(&model, &second, &state));
        assert!(store.read(&model, &second).is_some());
        assert!(fs::read_dir(target.path()).unwrap().next().is_none());
    }
}

#[test]
#[cfg(unix)]
fn startup_ignores_entries_that_cannot_be_removed() {
    use std::os::unix::fs::{symlink, PermissionsExt};

    for failure in [
        "pending",
        "not_directory",
        "tree",
        "missing_manifest",
        "oversized",
        "header",
    ] {
        let root = private_dir();
        let budget = 1 << 20;
        let initial = Store::open(root.path(), budget, 0).unwrap();
        let (model, request, state) = fixture(&initial, 1);
        publish(&initial, &request, payload(&model, &request, &state));
        drop(initial);
        let rejected = root.path().join(if failure == "pending" {
            "pending".into()
        } else {
            format!("entry-{}", storage::digest(&[2]))
        });
        if failure == "not_directory" {
            fs::write(&rejected, b"invalid").unwrap();
        } else {
            fs::create_dir(&rejected).unwrap();
            fs::write(rejected.join("manifest.json"), b"{}").unwrap();
            match failure {
                "tree" => symlink("manifest.json", rejected.join("linked")).unwrap(),
                "missing_manifest" => fs::remove_file(rejected.join("manifest.json")).unwrap(),
                "oversized" => File::create(rejected.join("large"))
                    .unwrap()
                    .set_len(budget + 1)
                    .unwrap(),
                "header" => fs::write(rejected.join("manifest.sha256"), b"invalid").unwrap(),
                _ => {}
            }
        }
        // The lock already exists. The root stays readable, but its children
        // cannot be removed: opening must keep the healthy entry.
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o500)).unwrap();
        let restarted = Store::open(root.path(), budget, 0);
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let restarted = restarted.unwrap_or_else(|error| panic!("{failure}: {error}"));
        assert!(rejected.exists(), "{failure}: removal actually refused");
        assert_eq!(restarted.disk.lock().unwrap().entries.len(), 1, "{failure}");
        assert!(restarted.read(&model, &request).is_some(), "{failure}");
    }
}

#[test]
#[cfg(unix)]
fn published_directories_and_files_are_private() {
    let root = private_dir();
    let store = Store::open(&root.path().join("cache"), 1 << 20, 2).unwrap();
    let (model, request, state) = fixture(&store, 1);
    let data = payload(&model, &request, &state);
    let blobs: Vec<_> = data.blobs.iter().map(|(name, _)| name.clone()).collect();
    assert!(!blobs.is_empty());
    publish(&store, &request, data);
    let mode = |path: &Path| fs::symlink_metadata(path).unwrap().mode() & 0o777;
    assert_eq!(mode(&store.root), 0o700);
    assert_eq!(mode(&store.root.join("cache.lock")), 0o600);
    // The published entry is the renamed pending directory.
    assert_eq!(mode(&request.root), 0o700);
    assert_eq!(mode(&request.root.join("state-buffered")), 0o700);
    for name in ["manifest.json", "manifest.sha256", "priority"] {
        assert_eq!(mode(&request.root.join(name)), 0o600, "{name}");
    }
    for name in blobs {
        assert_eq!(mode(&request.root.join(&name)), 0o600, "{name:?}");
    }
}

#[test]
#[cfg(unix)]
fn snapshot_paths_reject_links_even_when_the_target_is_inside_the_entry() {
    use std::os::unix::fs::symlink;

    let root = private_dir();
    let store = Store::open(root.path(), 1 << 20, 0).unwrap();
    let (model, request, state) = fixture(&store, 1);
    publish(&store, &request, payload(&model, &request, &state));
    let alias = store.root.join("alias");
    symlink(&request.root, &alias).unwrap();
    assert!(verify_manifest(&alias).is_err());
    for name in [
        "manifest.json",
        "manifest.sha256",
        "state-buffered/0.bin",
        "state-buffered",
    ] {
        let path = request.root.join(name);
        let target = path.with_extension("original");
        fs::rename(&path, &target).unwrap();
        symlink(&target, &path).unwrap();
        if name.starts_with("manifest") {
            assert!(verify_manifest(&request.root).is_err(), "{name}");
        } else {
            assert!(model.snapshot_read(&request).is_err(), "{name}");
        }
        if name == "state-buffered" {
            assert!(write_file(&request.root, Path::new("state-buffered/new"), b"x").is_err());
            assert!(!target.join("new").exists());
        }
        fs::remove_file(&path).unwrap();
        fs::rename(target, path).unwrap();
    }
    assert!(store.read(&model, &request).is_some());
}

#[test]
#[cfg(unix)]
fn enabled_store_refuses_a_link_above_the_entry() {
    const NAME: &str =
        "decoder::state_snapshot::persistent::tests::enabled_store_refuses_a_link_above_the_entry";
    if phase_root().is_none() {
        return run_phases(NAME, false, &["open"]);
    }
    let root = &store().unwrap().root;
    let entry = root.join("entry");
    fs::create_dir(&entry).unwrap();
    let name = Path::new("manifest.json");
    write_file(&entry, name, b"{}").unwrap();
    storage::open_entry_file(&entry, name, storage::Access::Read).unwrap();

    // NOTE: both the entry and the file pass the metadata checks. Only the
    // kernel sees the link above them (O_NOFOLLOW_ANY on macOS).
    let alias = root.join("alias");
    std::os::unix::fs::symlink(root, &alias).unwrap();
    let linked = alias.join("entry");
    assert!(matches!(
        storage::open_entry_file(&linked, name, storage::Access::Read),
        Err(InferError::Config(_))
    ));
    assert!(matches!(
        write_file(&linked, Path::new("new"), b"x"),
        Err(InferError::Config(_))
    ));
    assert!(!entry.join("new").exists());
}

#[test]
#[cfg(unix)]
fn symlinks_and_public_directory_are_refused() {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let root = private_dir();
    let linked = root.path().join("linked");
    symlink(root.path(), &linked).unwrap();
    assert!(Store::open(&linked, 1 << 20, 0).is_err());
    let lock = root.path().join("cache.lock");
    symlink("target", &lock).unwrap();
    assert!(Store::open(root.path(), 1 << 20, 0).is_err());
    assert!(!root.path().join("target").exists());
    fs::remove_file(lock).unwrap();
    fs::set_permissions(root.path(), fs::Permissions::from_mode(0o755)).unwrap();
    assert!(Store::open(root.path(), 1 << 20, 0).is_err());
}

#[test]
fn session_scope_is_hashed_nested_and_thread_local() {
    let before = session();
    let scope = PrefixDiskSession::enter(Some("../../network/path"));
    assert_eq!(session().len(), 64);
    let outer = session();
    {
        let _nested = PrefixDiskSession::enter(Some("other"));
        assert_ne!(session(), outer);
    }
    assert_eq!(session(), outer);
    assert!(std::thread::spawn(session).join().unwrap().is_empty());
    drop(scope);
    assert_eq!(session(), before);
}

#[test]
fn hybrid_recurrence_survives_background_publication() {
    let root = private_dir();
    let store = Store::open(root.path(), 1 << 20, 0).unwrap();
    let (_, request, _) = fixture(&store, 1);
    let model = CausalDecoder::from_tensors(
        crate::decoder::tests::hybrid_weights(2, 2),
        crate::decoder::tests::hybrid_config(2),
    )
    .unwrap();
    let state = model.prefill_prompt_state_uncached(&[0, 1]).unwrap();
    publish(&store, &request, payload(&model, &request, &state));
    let restored = store.read(&model, &request).unwrap();
    for (before, after) in state.cache.layers.iter().zip(&restored.cache.layers) {
        assert_eq!(
            before
                .linear
                .conv
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            after
                .linear
                .conv
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            before
                .linear
                .ssm
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            after
                .linear
                .ssm
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }
    let generate = |state| {
        model
            .generate_greedy_timed_from_prompt_state_with_options(
                state,
                std::time::Duration::ZERO,
                12,
                &GenerationOptions::default(),
            )
            .unwrap()
            .tokens
    };
    assert_eq!(
        generate(state),
        generate(CausalDecoderPromptState::new(
            restored.cache,
            restored.final_state
        ))
    );
}

/// Runs each phase in a fresh process: the SSD cache is global, and a
/// restart empties the RAM cache.
fn run_phases(name: &str, ignored: bool, phases: &[&str]) {
    let root = private_dir();
    fs::write(root.path().join("weights"), b"synthetic weights identity").unwrap();
    for phase in phases {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command.args(["--exact", name, "--nocapture"]);
        if ignored {
            command.arg("--ignored");
        }
        if *phase == "switch" {
            command.env("SARAGOSSA_RUST_DFLASH_SWITCH_MIN", "1");
        }
        if matches!(*phase, "ram-per-op" | "ram-rows") {
            command
                .env("SARAGOSSA_RUST_PREFIX_CACHE", "1")
                .env("SARAGOSSA_RUST_PREFIX_CACHE_CAP", "4")
                .env("SARAGOSSA_RUST_PREFIX_CACHE_BYTES", "67108864")
                .env("SARAGOSSA_RUST_PREFIX_ALIGN", "64")
                .env("SARAGOSSA_RUST_PREFILL_RESIDENT", "1")
                .env("SARAGOSSA_RUST_PREFILL_KV_SHARED", "1")
                .env("SARAGOSSA_RUST_PREFIX_EXTEND_RESIDENT_MIN", "32")
                .env(
                    "SARAGOSSA_RUST_PREFIX_EXTEND_RESIDENT",
                    if *phase == "ram-rows" { "1" } else { "0" },
                );
        }
        let output = command
            .env("SSD_TEST_ROOT", root.path())
            .env("SSD_TEST_PHASE", phase)
            .env_remove("SARAGOSSA_RUST_STATE_SNAPSHOT")
            .env_remove("RETI_RUST_STATE_SNAPSHOT")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{phase}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    }
}

/// Current phase and root; the SSD is only configured outside the `cold` phase.
fn phase_root() -> Option<(String, PathBuf)> {
    let phase = std::env::var("SSD_TEST_PHASE").ok()?;
    let root = PathBuf::from(std::env::var_os("SSD_TEST_ROOT").unwrap());
    if phase != "cold" {
        configure_prefix_disk_cache(&root.join("cache"), 64 << 20, 0).unwrap();
    }
    Some((phase, root))
}

/// Bytes of the cache, the final state and the MTP history, segments concatenated.
fn mtp_state_bytes(
    cache: &CausalDecoderCache,
    final_state: &Tensor,
    history: &LayerKvCache,
) -> Vec<u8> {
    let mut bytes = cache.position.to_le_bytes().to_vec();
    for layer in cache.layers.iter().chain([history]) {
        for rows in [&layer.keys, &layer.values] {
            for (_, segment) in rows.snapshot_segments() {
                bytes.extend_from_slice(segment);
            }
        }
        for values in [&layer.linear.conv, &layer.linear.ssm] {
            bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        }
    }
    bytes.extend(final_state.data().iter().flat_map(|v| v.to_le_bytes()));
    bytes
}

/// Agent turn after a restart: prompt N+1 extends prompt N
/// persisted on SSD, and its exact key is not there. The prefix read back then extended
/// must give the bytes of a cold prefill.
#[test]
fn process_restart_mtp_extends_shorter_ssd_boundary() {
    const NAME: &str =
        "decoder::state_snapshot::persistent::tests::process_restart_mtp_extends_shorter_ssd_boundary";
    let Some((phase, root)) = phase_root() else {
        return run_phases(NAME, false, &["cold", "turn_n", "turn_n1"]);
    };
    let mut model = CausalDecoder::from_tensors(
        crate::decoder::tests::test_weights(),
        CausalDecoderConfig::default(),
    )
    .unwrap();
    super::super::tests::with_tiny_mtp(&mut model).unwrap();
    let model =
        model.with_snapshot_sources(SnapshotSources::capture([root.join("weights").as_path()]));
    let _scope = PrefixDiskSession::enter(Some("session"));
    let turn: &[usize] = if phase == "turn_n" {
        &[0, 1, 2, 0]
    } else {
        &[0, 1, 2, 0, 1, 2]
    };
    let (cache, final_state, history, reused) = model
        .prefill_cache_state_with_mtp_history(turn, &mut |_| Ok(true))
        .unwrap();
    assert_eq!(history.len(), turn.len() - 1, "full MTP history");
    let bytes = mtp_state_bytes(&cache, &final_state, &history);
    match phase.as_str() {
        "cold" => {
            assert_eq!(reused, 0);
            fs::write(root.join("cold.bin"), bytes).unwrap();
        }
        "turn_n" => {
            wait(store().unwrap());
            assert_eq!(reused, 0);
        }
        _ => {
            assert_eq!(reused, 4, "SSD boundary of turn N read back");
            assert!(
                fs::read(root.join("cold.bin")).unwrap() == bytes,
                "cache, final state or MTP history differs from cold"
            );
        }
    }
}

/// Same agent turn on Metal: aligned anchor read back from the SSD after
/// a restart, MTP resume, greedy output identical to the cold path.
#[cfg(gpu_metal)]
#[test]
#[ignore = "requires a Metal device, synthetic data"]
fn process_restart_mtp_aligned_resume_matches_cold_greedy_synthetic() {
    const NAME: &str = "decoder::state_snapshot::persistent::tests::process_restart_mtp_aligned_resume_matches_cold_greedy_synthetic";
    let Some((phase, root)) = phase_root() else {
        return run_phases(NAME, true, &["cold", "turn_n", "turn_n1"]);
    };
    let (model, prompt) = crate::decoder::tests::mtp_seed_synthetic_model().unwrap();
    let model =
        model.with_snapshot_sources(SnapshotSources::capture([root.join("weights").as_path()]));
    let _scope = PrefixDiskSession::enter(Some("session"));
    let mut extended = prompt.clone();
    extended.extend((0..100).map(|i| (i * 13 + 5) % 97));
    let turn = if phase == "turn_n" {
        &prompt
    } else {
        &extended
    };
    let output = crate::metal_backend::with_prefill_kv_layout_override(512, usize::MAX, || {
        model.generate_greedy_mtp_batched_with_options(turn, 24, &GenerationOptions::default(), 2)
    })
    .unwrap();
    let reused = output.stats.reused_prefix_tokens;
    match phase.as_str() {
        "cold" => {
            assert_eq!(reused, 0);
            fs::write(
                root.join("cold.json"),
                serde_json::to_vec(&output.tokens).unwrap(),
            )
            .unwrap();
        }
        "turn_n" => {
            wait(store().unwrap());
            assert_eq!(reused, 0);
        }
        _ => {
            assert!(
                reused > 0 && reused <= prompt.len(),
                "SSD boundary of turn N expected, resume={reused}"
            );
            let cold: Vec<usize> =
                serde_json::from_slice(&fs::read(root.join("cold.json")).unwrap()).unwrap();
            assert_eq!(output.tokens, cold, "SSD resume differs from cold");
        }
    }
}

#[test]
fn process_restart_uses_persistent_hooks() {
    process_oracle(false);
}

fn shared_phase(phase: &str) -> PathBuf {
    let root = PathBuf::from(std::env::var_os("SSD_TEST_ROOT").unwrap());
    crate::runtime_flags::disable_shared_model_caches();
    if phase != "baseline" {
        configure_serve_prefix_disk_cache(
            &root.join("cache"),
            64 << 20,
            0,
            Some(MemoryGuard::serve()),
            Some([7; 32]),
        )
        .unwrap();
    }
    root
}

fn fixed_budget(bytes: u64) -> MemoryGuard {
    MemoryGuard::from_limits(
        true,
        crate::memory_guard::MemoryLimits {
            static_cap: Some(bytes),
            host_memory: None,
            headroom_bytes: 0,
            metal_cap: None,
        },
        Arc::new(|| Some(0)),
    )
}

#[test]
fn shared_ssd_rejects_long_private_suffix_before_prefill() {
    const NAME: &str =
        "decoder::state_snapshot::persistent::tests::shared_ssd_rejects_long_private_suffix_before_prefill";
    let Ok(phase) = std::env::var("SSD_TEST_PHASE") else {
        return run_phases(NAME, false, &["guard"]);
    };
    let root = shared_phase(&phase);
    let model = CausalDecoder::from_tensors(
        crate::decoder::tests::test_weights(),
        CausalDecoderConfig {
            head_dim: Some(2),
            ..Default::default()
        },
    )
    .unwrap()
    .with_snapshot_sources(SnapshotSources::capture([root.join("weights").as_path()]));
    let prompt = [1; 4096];
    let prefix = &prompt[..4];
    let _scope = PrefixDiskSession::enter_with_prefix(None, prefix);
    let budget = model.cold_prefill_kv_bytes(prefix.len());
    let required = model.cold_prefill_kv_bytes(prompt.len());
    assert!(required > budget && budget > 0);
    let model = model.with_memory_guard(fixed_budget(budget));
    let refused = |error| {
        assert!(matches!(error, Some(InferError::MemoryGuard(e)) if e.requested == required));
    };
    refused(model.prefill_cache_state_reused(&prompt).err());
    refused(
        model
            .prefill_cache_state_with_mtp_history(&prompt, &mut |_| Ok(true))
            .err(),
    );
    #[cfg(feature = "devtools")]
    refused(
        model
            .prefill_cache_state_with_layer_capture_cached(&prompt, &[0], 4, None)
            .err(),
    );
    assert!(store().unwrap().disk.lock().unwrap().entries.is_empty());
}

#[test]
fn shared_ssd_charges_only_new_kv_rows() {
    const NAME: &str =
        "decoder::state_snapshot::persistent::tests::shared_ssd_charges_only_new_kv_rows";
    if std::env::var_os("SSD_TEST_PHASE").is_none() {
        return run_phases(NAME, false, &["switch"]);
    }
    let root = PathBuf::from(std::env::var_os("SSD_TEST_ROOT").unwrap());
    configure_serve_prefix_disk_cache(&root.join("cache"), 64 << 20, 0, None, Some([7; 32]))
        .unwrap();
    let mut model = CausalDecoder::from_tensors(
        crate::decoder::tests::test_weights(),
        CausalDecoderConfig {
            head_dim: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    super::super::tests::with_tiny_mtp(&mut model).unwrap();
    let limited = |rows| {
        let budget = model.cold_prefill_kv_bytes(rows);
        assert!(budget > 0);
        model.clone().with_memory_guard(fixed_budget(budget))
    };
    const RESIDENT: usize = 65_536;
    let prompt = vec![1; RESIDENT + 300];
    let _scope = PrefixDiskSession::enter_with_prefix(None, &prompt[..1024]);
    let guarded = limited(300);
    let refused = |error, rows| {
        assert!(matches!(error, Some(InferError::MemoryGuard(e))
            if e.requested == model.cold_prefill_kv_bytes(rows)));
    };
    refused(
        guarded.prefill_cache_state_reused(&prompt).err(),
        prompt.len(),
    );
    // Populate the real cache without a quadratic 64k CPU prefill.
    let mut cache = model.empty_cache();
    cache.position = RESIDENT;
    cache.layers[0].keys.push_owned(vec![0.0; RESIDENT * 2]);
    cache.layers[0].values.push_owned(vec![0.0; RESIDENT * 2]);
    let pair = (cache, Tensor::row(vec![0.0; 2]).unwrap());
    model
        .prefix_cache_put(&prompt[..RESIDENT], &pair, None, None)
        .unwrap();
    // A matching AR entry lacks both committed history and captures.
    refused(
        guarded
            .prefill_cache_state_with_mtp_history(&prompt, &mut |_| Ok(true))
            .err(),
        prompt.len(),
    );
    #[cfg(feature = "devtools")]
    refused(
        guarded
            .prefill_cache_state_with_layer_capture_cached(&prompt, &[0], 4, None)
            .err(),
        prompt.len(),
    );
    refused(limited(299).prefill_cache_state_reused(&prompt).err(), 300);
    let (cache, _, reused) = guarded.prefill_cache_state_reused(&prompt).unwrap();
    assert_eq!((cache.position, reused), (prompt.len(), RESIDENT));

    // At and below the boundary, count the missing public rows as well as
    // the private extension. Above it, the next turn keeps its private hit.
    let turn = [0, 1, 2, 0, 1, 2, 1, 2];
    let _scope = PrefixDiskSession::enter_with_prefix(None, &turn[..4]);
    for cached in [2, 4, 6] {
        model.clear_prefix_cache();
        let mtp = |decoder: &CausalDecoder, tokens: &[usize]| {
            decoder.prefill_cache_state_with_mtp_history(tokens, &mut |_| Ok(true))
        };
        mtp(&model, &turn[..cached]).unwrap();
        let new = turn.len() - cached;
        refused(mtp(&limited(new - 1), &turn).err(), new);
        assert_eq!(mtp(&limited(new), &turn).unwrap().3, cached);
        #[cfg(feature = "devtools")]
        {
            model.clear_prefix_cache();
            let capture = |decoder: &CausalDecoder, tokens: &[usize]| {
                decoder.prefill_cache_state_with_layer_capture_cached(tokens, &[0], 4, None)
            };
            capture(&model, &turn[..cached]).unwrap();
            refused(capture(&limited(new - 1), &turn).err(), new);
            assert_eq!(
                capture(&limited(new), &turn).unwrap().0.position,
                turn.len()
            );
            // Same re-prefill as the DFlash switch, with two generated tokens.
            let extended = [turn.as_slice(), &[1, 0]].concat();
            assert_eq!(mtp(&limited(2), &extended).unwrap().3, turn.len());
        }
    }
}

#[test]
fn shared_ssd_keeps_private_turns_in_single_engine_ram() {
    const NAME: &str =
        "decoder::state_snapshot::persistent::tests::shared_ssd_keeps_private_turns_in_single_engine_ram";
    if std::env::var_os("SSD_TEST_PHASE").is_none() {
        return run_phases(NAME, false, &["ram"]);
    }
    let root = PathBuf::from(std::env::var_os("SSD_TEST_ROOT").unwrap());
    configure_serve_prefix_disk_cache(&root.join("cache"), 64 << 20, 0, None, Some([7; 32]))
        .unwrap();
    let mut model = CausalDecoder::from_tensors(
        crate::decoder::tests::test_weights(),
        CausalDecoderConfig::default(),
    )
    .unwrap();
    super::super::tests::with_tiny_mtp(&mut model).unwrap();
    let model =
        model.with_snapshot_sources(SnapshotSources::capture([root.join("weights").as_path()]));
    let prefix = [0, 1, 2, 0];
    let turn = [0, 1, 2, 0, 2, 1];
    let next = [0, 1, 2, 0, 2, 1, 0, 1];
    let store = store().unwrap();
    {
        let _scope = PrefixDiskSession::enter(Some("private"));
        assert_eq!(model.prefill_cache_state_reused(&turn).unwrap().2, 0);
        assert_eq!(
            model.prefill_cache_state_reused(&next).unwrap().2,
            turn.len()
        );
        wait(store);
        assert!(store.disk.lock().unwrap().entries.is_empty());
        model.clear_prefix_cache();
    }
    let _scope = PrefixDiskSession::enter_with_prefix(Some("A"), &prefix);
    let mtp = |tokens: &[usize]| {
        model
            .prefill_cache_state_with_mtp_history(tokens, &mut |_| Ok(true))
            .unwrap()
    };
    let key = || {
        model
            .snapshot_request(&prefix, SnapshotMode::MtpCommitted)
            .unwrap()
            .unwrap()
            .root
    };
    let original = key();
    crate::decoder::mtp_history::with_storage(Some(32768), || {
        assert_eq!(key(), original);
        assert_eq!(mtp(&turn).3, 0);
        assert_eq!(crate::decoder::mtp_history::bf16_capacity(), Some(32768));
    });
    wait(store);
    assert_eq!(mtp(&next).3, turn.len());
    assert!(original.is_dir());
    model.clear_prefix_cache();
    let _other = PrefixDiskSession::enter_with_prefix(Some("B"), &prefix);
    assert_eq!(mtp(&next).3, prefix.len());
    #[cfg(feature = "devtools")]
    {
        model.clear_prefix_cache();
        let capture = |tokens: &[usize]| {
            let (_, last, hidden, from) = model
                .prefill_cache_state_with_layer_capture_cached(tokens, &[0], 4, None)
                .unwrap();
            (last.data().to_vec(), hidden.data().to_vec(), from)
        };
        let a = capture(&turn);
        wait(store);
        assert!(model
            .prefix_cache_get_with_captures(&prefix, &[0], 4)
            .unwrap()
            .is_some());
        let different_tail = [0, 1, 2, 0, 1, 2, 0];
        super::super::HITS.set(0);
        let b = capture(&different_tail);
        assert_eq!(super::super::HITS.get(), 0, "RAM boundary precedes SSD");
        assert_ne!(a, b);
        model.clear_prefix_cache();
        assert_eq!(capture(&different_tail), b);
        assert_eq!(super::super::HITS.get(), 1);
    }
    wait(store);
    assert!(store
        .disk
        .lock()
        .unwrap()
        .entries
        .iter()
        .all(|entry| entry.tokens == prefix.len()));
}

#[test]
fn shared_ssd_evicts_the_oldest_boundary_under_a_smaller_budget() {
    const NAME: &str =
        "decoder::state_snapshot::persistent::tests::shared_ssd_evicts_the_oldest_boundary_under_a_smaller_budget";
    let Ok(phase) = std::env::var("SSD_TEST_PHASE") else {
        return run_phases(NAME, false, &["publish", "shrink"]);
    };
    let root = PathBuf::from(std::env::var_os("SSD_TEST_ROOT").unwrap());
    let cache = root.join("cache");
    let budget = if phase == "publish" {
        64 << 20
    } else {
        fs::read_dir(&cache)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_dir())
            .map(|path| tree_bytes(&path).unwrap())
            .max()
            .unwrap()
    };
    configure_serve_prefix_disk_cache(&cache, budget, 0, None, Some([7; 32])).unwrap();
    let store = store().unwrap();
    let model = CausalDecoder::from_tensors(
        crate::decoder::tests::test_weights(),
        CausalDecoderConfig::default(),
    )
    .unwrap()
    .with_snapshot_sources(SnapshotSources::capture([root.join("weights").as_path()]));
    for (session, prefix) in [("A", [0, 1]), ("B", [1, 2])] {
        let _scope = PrefixDiskSession::enter_with_prefix(Some(session), &prefix);
        if phase == "publish" {
            model.prefill_prompt_state_uncached(&prefix).unwrap();
            wait(store);
            let request = model
                .snapshot_request(&prefix, SnapshotMode::Ar)
                .unwrap()
                .unwrap();
            assert!(request.root.exists());
            if session == "A" {
                // Windows refuses set_modified on a read-only handle.
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(request.root.join("manifest.json"))
                    .unwrap()
                    .set_modified(SystemTime::UNIX_EPOCH)
                    .unwrap();
            }
        } else {
            let _other = PrefixDiskSession::enter_with_prefix(Some("C"), &prefix);
            assert_eq!(
                model.load_persistent_prompt(&prefix).unwrap().is_some(),
                session == "B"
            );
        }
    }
    let disk = store.disk.lock().unwrap();
    assert_eq!(disk.entries.len(), if phase == "publish" { 2 } else { 1 });
    assert!(disk.entries.iter().map(|entry| entry.bytes).sum::<u64>() <= budget);
    if phase == "shrink" {
        let previous = disk.entries[0].path.clone();
        drop(disk);
        // The one-entry budget is smaller than the staging estimate's fixed
        // manifest allowance. Give the worker the already serialized entry
        // to exercise eviction during publication, without a large fixture.
        let prefix = [0, 1];
        let state = model.prefill_prompt_state_uncached(&prefix).unwrap();
        let _scope = PrefixDiskSession::enter_with_prefix(Some("D"), &prefix);
        let request = model
            .snapshot_request(&prefix, SnapshotMode::Ar)
            .unwrap()
            .unwrap();
        assert_ne!(previous, request.root);
        publish(store, &request, payload(&model, &request, &state));
        assert!(!previous.exists());
        let _reader = PrefixDiskSession::enter_with_prefix(Some("E"), &prefix);
        assert!(model.load_persistent_prompt(&prefix).unwrap().is_some());
        let disk = store.disk.lock().unwrap();
        assert_eq!(disk.entries.len(), 1);
        assert_eq!(disk.entries[0].path, request.root);
        assert!(disk.entries[0].bytes <= budget);
    }
}

#[test]
fn shared_ssd_authorization_properties() {
    const NAME: &str =
        "decoder::state_snapshot::persistent::tests::shared_ssd_authorization_properties";
    let Ok(phase) = std::env::var("SSD_TEST_PHASE") else {
        return run_phases(NAME, false, &["properties"]);
    };
    shared_phase(&phase);
    use proptest::prelude::*;
    proptest!(|(
        prefix in prop::collection::vec(0usize..8, 0..64),
        tail in prop::collection::vec(0usize..8, 0..64),
        other in prop::collection::vec(0usize..8, 0..64),
    )| {
        let _scope = PrefixDiskSession::enter_with_prefix(None, &prefix);
        let extended = [prefix.as_slice(), tail.as_slice()].concat();
        for tokens in [&prefix, &extended, &other] {
            let exact = !prefix.is_empty() && *tokens == prefix;
            let split = !prefix.is_empty() && tokens.len() > prefix.len() && tokens.starts_with(&prefix);
            prop_assert_eq!(PrefixDiskSession::allows(tokens), exact);
            prop_assert_eq!(PrefixDiskSession::split(tokens), split.then_some(prefix.len()));
        }
    });
}

#[test]
fn shared_ssd_ram_extension_limits() {
    use crate::decoder::generation::prefix_extension_worthwhile;

    const NAME: &str =
        "decoder::state_snapshot::persistent::tests::shared_ssd_ram_extension_limits";
    let Ok(phase) = std::env::var("SSD_TEST_PHASE") else {
        return run_phases(NAME, false, &["ram-per-op", "ram-rows"]);
    };
    // The flag is cached per process. Assume a capable model here and
    // exercise the actual executor check in shared_ssd_metal_ram_admission.
    let rows = crate::runtime_flags::prefix_extend_resident_enabled();
    let limit = if phase == "ram-rows" { 24 } else { 6 };
    for len in [48, 49] {
        assert!(prefix_extension_worthwhile(len, limit, rows));
        assert!(!prefix_extension_worthwhile(len, limit + 1, rows));
    }
}

#[cfg(gpu_metal)]
#[test]
#[ignore = "requires a Metal device and the GPU lock, synthetic RAM admission"]
fn shared_ssd_metal_ram_admission() {
    const NAME: &str = "decoder::state_snapshot::persistent::tests::shared_ssd_metal_ram_admission";
    let Ok(phase) = std::env::var("SSD_TEST_PHASE") else {
        return run_phases(NAME, true, &["ram-per-op", "ram-rows"]);
    };
    let root = PathBuf::from(std::env::var_os("SSD_TEST_ROOT").unwrap());
    configure_serve_prefix_disk_cache(&root.join("cache"), 64 << 20, 0, None, Some([7; 32]))
        .unwrap();
    let (model, tokens) = crate::decoder::tests::mtp_seed_synthetic_model().unwrap();
    let model =
        model.with_snapshot_sources(SnapshotSources::capture([root.join("weights").as_path()]));
    assert!(crate::runtime_flags::prefix_cache_enabled());
    assert!(model.prefix_extend_as_cheap_as_cold(577));
    assert_eq!(model.prefix_resume_align(), Some((64, 64)));
    let kv = |rows| model.cold_prefill_kv_bytes(rows);
    let seed = |len| {
        let _scope = PrefixDiskSession::enter(None);
        let state = model.prefill_prompt_state_uncached(&tokens[..len]).unwrap();
        model
            .prefix_cache_put(
                &tokens[..len],
                &(state.cache, state.final_state),
                None,
                None,
            )
            .unwrap();
    };
    let run = |decoder: &CausalDecoder, len, budget| {
        decoder
            .clone()
            .with_memory_guard(fixed_budget(budget))
            .prefill_cache_state_reused(&tokens[..len])
    };
    let refused = |error, bytes| {
        assert!(matches!(error, Some(InferError::MemoryGuard(e)) if e.requested == bytes));
    };
    if phase == "ram-rows" {
        let mut rows = model.clone();
        rows.prefix_align = None;
        assert!(rows.prefix_extend_resident_available());
        let _scope = PrefixDiskSession::enter_with_prefix(None, &tokens[..8]);
        // Both suffixes are below the 32-token chunked prefill threshold.
        // Stop at admission, before the arena needs its own allocation.
        seed(23);
        refused(run(&rows, 48, kv(25)).err(), kv(48));
        seed(24);
        refused(run(&rows, 48, kv(24) - 1).err(), kv(24));
        return;
    }
    // Force f32 on both Steel and NAX. Its in-place reserve is 256 rows.
    crate::metal_backend::with_prefill_kv_layout_override(512, usize::MAX, || {
        {
            let _scope = PrefixDiskSession::enter_with_prefix(None, &tokens[..256]);
            // Descending insertion keeps all three entries. 576 leaves too
            // short a tail, 513 is misaligned, 512 can extend in place.
            for len in [576, 513, 512] {
                seed(len);
            }
            let entries = model
                .prefix_cache
                .lock()
                .unwrap()
                .entries
                .iter()
                .map(|entry| entry.tokens.len())
                .collect::<Vec<_>>();
            assert_eq!(entries, [512, 513, 576]);
            refused(run(&model, 577, kv(65) - 1).err(), kv(65));
            // The second check covers f32 writes and the owned f32 readback.
            let in_place = 4 * kv(65);
            refused(run(&model, 577, in_place - 1).err(), in_place);
            let (warm, last, reused) = run(&model, 577, in_place).unwrap();
            assert_eq!(reused, 512);
            let cold = model.prefill_prompt_state_uncached(&tokens[..577]).unwrap();
            assert_eq!(warm.layer_kv_for_test(0), cold.cache.layer_kv_for_test(0));
            assert_eq!(last.data(), cold.final_state.data());
        }
        {
            // An exact boundary hit followed by 384 rows exhausts the
            // reserve. Its f32 copy must fit while the original is live.
            model.clear_prefix_cache();
            seed(512);
            let _scope = PrefixDiskSession::enter_with_prefix(None, &tokens[..512]);
            let copied = 2 * kv(896);
            refused(run(&model, 896, copied - 1).err(), copied);
            assert_eq!(run(&model, 896, copied).unwrap().2, 512);
            wait(store().unwrap());
            assert_eq!(super::super::HITS.get(), 0);
        }
        // Without alignment or the row arena, suffixes below the resident
        // prefill threshold are eligible up to one eighth of the prompt.
        let mut per_op = model.clone();
        per_op.prefix_align = None;
        assert!(!per_op.prefix_extend_resident_available());
        let _scope = PrefixDiskSession::enter_with_prefix(None, &tokens[..64]);
        model.clear_prefix_cache();
        seed(111);
        refused(run(&per_op, 128, kv(17)).err(), kv(128));
        seed(112);
        refused(run(&per_op, 128, kv(16) - 1).err(), kv(16));
        assert_eq!(run(&per_op, 128, kv(16)).unwrap().2, 112);
    });
}

#[cfg(gpu_metal)]
#[test]
#[ignore = "requires a Metal device and the GPU lock, synthetic MTP weights"]
fn shared_ssd_metal_mtp_matches_cold_after_restart() {
    const NAME: &str =
        "decoder::state_snapshot::persistent::tests::shared_ssd_metal_mtp_matches_cold_after_restart";
    let Ok(phase) = std::env::var("SSD_TEST_PHASE") else {
        return run_phases(NAME, true, &["baseline", "publish", "restart"]);
    };
    let root = shared_phase(&phase);
    let (model, mut prompt) = crate::decoder::tests::mtp_seed_synthetic_model().unwrap();
    let model =
        model.with_snapshot_sources(SnapshotSources::capture([root.join("weights").as_path()]));
    let prefix = 1024;
    prompt.extend((0..100).map(|i| (i * 13 + 5) % 97));
    let generate = |session: &str| {
        let _scope = PrefixDiskSession::enter_with_prefix(Some(session), &prompt[..prefix]);
        crate::metal_backend::with_prefill_kv_layout_override(512, usize::MAX, || {
            model.generate_greedy_mtp_batched_with_options(
                &prompt,
                24,
                &GenerationOptions::default(),
                2,
            )
        })
        .unwrap()
    };
    let output = generate(if phase == "publish" { "A" } else { "B" });
    assert_eq!(output.tokens.len(), 24);
    assert_eq!(
        output.stats.reused_prefix_tokens,
        if phase == "restart" { prefix } else { 0 }
    );
    let oracle = root.join("cold.json");
    if phase == "baseline" {
        fs::write(oracle, serde_json::to_vec(&output.tokens).unwrap()).unwrap();
    } else {
        let expected: Vec<usize> = serde_json::from_slice(&fs::read(oracle).unwrap()).unwrap();
        assert_eq!(output.tokens, expected);
        wait(store().unwrap());
        if phase == "publish" {
            let warm = generate("B");
            assert_eq!(warm.stats.reused_prefix_tokens, prefix);
            assert_eq!(warm.tokens, expected);
        }
    }
}

#[test]
fn shared_ssd_covers_only_the_authorized_tokens() {
    const NAME: &str =
        "decoder::state_snapshot::persistent::tests::shared_ssd_covers_only_the_authorized_tokens";
    let Ok(phase) = std::env::var("SSD_TEST_PHASE") else {
        return run_phases(NAME, false, &["baseline", "cold", "restart"]);
    };
    let root = shared_phase(&phase);
    let mut model = CausalDecoder::from_tensors(
        crate::decoder::tests::test_weights(),
        CausalDecoderConfig::default(),
    )
    .unwrap();
    super::super::tests::with_tiny_mtp(&mut model).unwrap();
    let model =
        model.with_snapshot_sources(SnapshotSources::capture([root.join("weights").as_path()]));
    let prefix = [0, 1, 2, 0];
    let prompt = [0, 1, 2, 0, 2, 1];
    let _scope = PrefixDiskSession::enter_with_prefix(Some(&phase), &prefix);
    if phase != "baseline" {
        let allowed = |tokens: &[usize]| {
            model
                .snapshot_request(tokens, SnapshotMode::Ar)
                .unwrap()
                .is_some()
        };
        for private in [&prompt[..], &prefix[..3], &[0, 1, 2, 1]] {
            assert!(!allowed(private));
        }
        {
            let _nested = PrefixDiskSession::enter(None);
            assert!(!allowed(&prefix));
        }
        assert!(allowed(&prefix));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(!allowed(&prefix));
                let other = [0, 1, 2, 1];
                let _guard = PrefixDiskSession::enter_with_prefix(Some("other"), &other);
                assert!(allowed(&other));
                assert!(!allowed(&prefix));
            });
        });
        assert!(allowed(&prefix));
    }
    let mut calls = 0;
    let (cache, last, history, reused) = model
        .prefill_cache_state_with_mtp_history(&prompt, &mut |_| {
            calls += 1;
            Ok(true)
        })
        .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(reused, if phase == "restart" { prefix.len() } else { 0 });
    let bytes = mtp_state_bytes(&cache, &last, &history);
    if phase == "baseline" {
        fs::write(root.join("oracle"), bytes).unwrap();
    } else {
        assert_eq!(bytes, fs::read(root.join("oracle")).unwrap());
        wait(store().unwrap());
    }
    #[cfg(feature = "devtools")]
    {
        super::super::HITS.set(0);
        let (_, last, hidden, from) = model
            .prefill_cache_state_with_layer_capture_cached(&prompt, &[0], 4, None)
            .unwrap();
        assert_eq!(from, 2);
        let bits: Vec<u8> = hidden
            .data()
            .iter()
            .chain(last.data())
            .flat_map(|x| x.to_le_bytes())
            .collect();
        assert_eq!(super::super::HITS.get(), usize::from(phase == "restart"));
        if phase == "baseline" {
            fs::write(root.join("captures"), bits).unwrap();
        } else {
            assert_eq!(bits, fs::read(root.join("captures")).unwrap());
            wait(store().unwrap());
        }
    }
    if let Some(store) = store() {
        let disk = store.disk.lock().unwrap();
        assert!(!disk.entries.is_empty());
        assert!(disk
            .entries
            .iter()
            .all(|entry| entry.tokens == prefix.len()));
    }
}

#[test]
#[cfg(feature = "devtools")]
fn process_restart_dflash_preserves_captures() {
    process_oracle(true);
}

fn process_oracle(dflash: bool) {
    let phase = std::env::var("SSD_TEST_PHASE").ok();
    if let Some(phase) = phase {
        let root = PathBuf::from(std::env::var_os("SSD_TEST_ROOT").unwrap());
        if phase != "baseline" {
            configure_prefix_disk_cache(&root.join("cache"), 64 << 20, 0).unwrap();
        }
        let model = CausalDecoder::from_tensors(
            crate::decoder::tests::test_weights(),
            CausalDecoderConfig::default(),
        )
        .unwrap()
        .with_snapshot_sources(SnapshotSources::capture([root.join("weights").as_path()]));
        let _scope = PrefixDiskSession::enter(Some("session"));
        let generate_ar = || {
            model
                .generate_greedy_timed_with_options(&[0, 1], 12, &GenerationOptions::default())
                .unwrap()
                .tokens
        };
        #[cfg(feature = "devtools")]
        let tokens = if dflash {
            let mut draft = crate::decoder::tests::tiny_dflash_draft();
            draft.snapshot_sources = SnapshotSources::capture([root.join("weights").as_path()]);
            model
                .generate_greedy_dflash_batched_with_options(
                    &[0, 1],
                    12,
                    &GenerationOptions::default(),
                    &draft,
                    2,
                )
                .unwrap()
                .tokens
        } else {
            generate_ar()
        };
        #[cfg(not(feature = "devtools"))]
        let tokens = generate_ar();
        if let Some(store) = store() {
            wait(store);
        }
        assert_eq!(super::super::HITS.get(), usize::from(phase == "warm"));
        if !dflash && phase != "baseline" {
            model.clear_prefix_cache();
            let prefix = model
                .load_persistent_prefix(&[0, 1, 2], 1, 0)
                .unwrap()
                .unwrap();
            assert_eq!(prefix.position(), 2, "SSD boundary after RAM eviction");
            {
                let _other = PrefixDiskSession::enter(Some("session-B"));
                assert!(
                    model
                        .load_persistent_prefix(&[0, 1, 2], 1, 0)
                        .unwrap()
                        .is_none(),
                    "session A boundary must be invisible to B"
                );
            }
            assert!(
                model
                    .load_persistent_prefix(&[0, 1, 2], 1, 0)
                    .unwrap()
                    .is_some(),
                "returning to session A must find the same boundary"
            );
            assert!(model
                .load_persistent_prefix(&[0, 1, 2], 1, 2)
                .unwrap()
                .is_none());
        }
        fs::write(
            root.join(format!("{phase}.json")),
            serde_json::to_vec(&tokens).unwrap(),
        )
        .unwrap();
        return;
    }
    let root = private_dir();
    fs::write(root.path().join("weights"), b"synthetic weights identity").unwrap();
    for phase in ["baseline", "cold", "warm"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                if dflash { "decoder::state_snapshot::persistent::tests::process_restart_dflash_preserves_captures" } else { "decoder::state_snapshot::persistent::tests::process_restart_uses_persistent_hooks" },
                "--nocapture",
            ])
            .env("SSD_TEST_ROOT", root.path())
            .env("SSD_TEST_PHASE", phase)
            .env_remove("SARAGOSSA_RUST_STATE_SNAPSHOT")
            .env_remove("RETI_RUST_STATE_SNAPSHOT")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    assert_eq!(
        fs::read(root.path().join("baseline.json")).unwrap(),
        fs::read(root.path().join("cold.json")).unwrap()
    );
    assert_eq!(
        fs::read(root.path().join("baseline.json")).unwrap(),
        fs::read(root.path().join("warm.json")).unwrap()
    );
}

#[test]
fn concurrent_producers_admit_only_one_snapshot() {
    let root = private_dir();
    let store = Store::open(root.path(), 1 << 20, 0).unwrap();
    let ready = std::sync::Barrier::new(8);
    let hold = std::sync::Barrier::new(8);
    let admitted = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                ready.wait();
                let permit = store.reserve();
                if permit.is_some() {
                    admitted.fetch_add(1, Ordering::Relaxed);
                }
                hold.wait();
                drop(permit);
            });
        }
    });
    assert_eq!(admitted.load(Ordering::Relaxed), 1);
    assert!(store.reserve().is_some());
}

#[test]
fn default_staging_admits_32k_and_128k_on_128_gib_host() {
    // Sizes only: no multi-GiB allocation and no GPU access.
    let host = 128 << 30;
    let staging = crate::runtime_flags::prefix_ssd_staging_bytes(None, Some(host), None).unwrap();
    assert_eq!(staging, 32 << 30);
    let guard = crate::memory_guard::MemoryGuard::from_limits(
        true,
        crate::memory_guard::MemoryLimits {
            static_cap: Some(host * 9 / 10),
            host_memory: Some(host),
            headroom_bytes: 2 << 30,
            metal_cap: None,
        },
        Arc::new(|| Some(48 << 30)),
    );
    for scale in [1, 4] {
        // 5.3 GiB at 32k, then four times more at 128k; include the manifest
        // margin and 1 GiB of extra temporaries in the RAM peak.
        let blobs = (53 * (1u64 << 30) / 10) * scale;
        let disk = blobs + MAX_MANIFEST_BYTES + 64;
        let ram = blobs + MAX_MANIFEST_BYTES * 8 + (1 << 30);
        assert!(check_staging_limits(disk, ram, 32 << 30, staging, 64 << 30).is_ok());
        let reservation = guard.reserve_allocation(ram).unwrap();
        drop(reservation);
    }
    assert!(check_staging_limits(1, staging + 1, 32 << 30, staging, 64 << 30).is_err());
}

#[test]
fn staging_budget_respects_memory_cap_override_and_fallback() {
    use crate::runtime_flags::prefix_ssd_staging_bytes as limit;
    assert_eq!(
        limit(None, Some(128 << 30), Some(64 << 30)).unwrap(),
        16 << 30
    );
    assert_eq!(
        limit(None, Some(128 << 30), Some(256 << 30)).unwrap(),
        32 << 30
    );
    assert_eq!(limit(None, None, Some(64 << 30)).unwrap(), 16 << 30);
    assert_eq!(limit(None, None, None).unwrap(), 512 << 20);
    let explicit = limit(Some("512"), Some(128 << 30), None).unwrap();
    assert_eq!(explicit, 512 << 20);
    assert!(check_staging_limits(5 << 30, 6 << 30, 32 << 30, explicit, 64 << 30).is_err());
    assert_eq!(
        limit(Some("32768"), Some(16 << 30), Some(8 << 30)).unwrap(),
        32 << 30
    );
    for invalid in ["0", "", "-1", "abc", "18446744073709551615"] {
        assert!(limit(Some(invalid), Some(128 << 30), None).is_err());
    }
}

#[test]
fn staging_reclaims_lru_space_without_counting_protected_entries() {
    let root = private_dir();
    let initial = Store::open(root.path(), 1 << 20, 0).unwrap();
    let (model, first, state) = fixture(&initial, 1);
    let size = payload(&model, &first, &state).bytes();
    drop(initial);
    let mut store = Store::open(root.path(), size * 2, 0).unwrap();
    let (_, second, _) = fixture(&store, 2);
    let (_, mut candidate, _) = fixture(&store, 3);
    publish(&store, &first, payload(&model, &first, &state));
    publish(&store, &second, payload(&model, &second, &state));
    store.disk.lock().unwrap().entries[0].used = SystemTime::UNIX_EPOCH;

    // The volume is full, but eviction before the write frees the LRU.
    let reservation = store
        .admit_staging_with_space(&candidate, size, 1, 0)
        .unwrap();
    publish(&store, &candidate, payload(&model, &candidate, &state));
    drop(reservation);
    assert!(!first.root.exists());
    assert!(second.root.exists());
    assert!(store.read(&model, &candidate).is_some());

    // Isolate physical capacity from the cache limit: even with an available
    // budget, an ordinary candidate cannot reclaim the priority ones.
    store.budget = size * 4;
    for entry in &mut store.disk.lock().unwrap().entries {
        entry.priority = true;
    }
    let error = store
        .admit_staging_with_space(&candidate, size, 1, 0)
        .unwrap_err();
    assert!(error.to_string().contains("free space"));
    candidate.key.tokens = 0;
    assert!(store
        .admit_staging_with_space(&candidate, size, 1, 0)
        .is_ok());
    assert!(store
        .admit_staging_with_space(&candidate, size * 3, 1, 0)
        .is_err());
    assert!(store
        .admit_staging_with_space(&candidate, size, 1, u64::MAX)
        .is_ok());
}

#[test]
fn staging_limits_and_memory_guard_refuse_before_copy() {
    assert!(check_staging_limits(11, 20, 10, 30, 100).is_err());
    assert!(check_staging_limits(10, 20, 10, 30, 9).is_err());
    assert!(check_staging_limits(10, 31, 10, 30, 100).is_err());
    assert!(check_staging_limits(10, 30, 10, 30, 10).is_ok());
    let root = private_dir();
    let mut store = Store::open(root.path(), 64 << 20, 0).unwrap();
    let (model, request, state) = fixture(&store, 1);
    let (disk, ram) = staging_estimate(&state.cache, &state.final_state, None, None);
    assert!(disk >= payload(&model, &request, &state).bytes());
    store.memory_guard = crate::memory_guard::MemoryGuard::from_limits(
        true,
        crate::memory_guard::MemoryLimits {
            static_cap: Some(ram - 1),
            host_memory: None,
            headroom_bytes: 0,
            metal_cap: None,
        },
        Arc::new(|| Some(0)),
    );
    assert!(store.admit_staging(&request, disk, ram).is_err());
    assert!(!request.root.exists());
    assert!(!store.busy.load(Ordering::Acquire));
}

#[test]
fn concurrent_reads_pin_the_same_publication_without_blocking_eviction() {
    let root = private_dir();
    let mut store = Store::open(root.path(), 1 << 20, 0).unwrap();
    let (model, first, state) = fixture(&store, 1);
    let (_, second, _) = fixture(&store, 2);
    publish(&store, &first, payload(&model, &first, &state));
    publish(&store, &second, payload(&model, &second, &state));
    let budget = tree_bytes(&first.root).unwrap();
    let (entered, ready) = mpsc::channel();
    let (release, resume) = mpsc::channel();
    let resume = Mutex::new(Some(resume));
    // Stop the first reader just after lookup. A second reader and an
    // eviction must both make progress before the first read resumes.
    store.read_copies = CONCURRENT_READ_COPIES;
    store.memory_guard = MemoryGuard::from_limits(
        true,
        crate::memory_guard::MemoryLimits {
            static_cap: Some(1 << 20),
            host_memory: None,
            headroom_bytes: 0,
            metal_cap: None,
        },
        Arc::new(move || {
            let first = resume.lock().unwrap().take();
            if let Some(resume) = first {
                entered.send(()).unwrap();
                resume
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .unwrap();
            }
            Some(0)
        }),
    );
    std::thread::scope(|scope| {
        let reader = scope.spawn(|| store.read(&model, &first).is_some());
        ready
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap();
        let evicted = store
            .disk
            .try_lock()
            .is_ok_and(|mut disk| disk.evict(budget, 0, false).is_ok() && !second.root.exists());
        let hit = store.read(&model, &first).is_some();
        release.send(()).unwrap();
        assert!(reader.join().unwrap() && hit && evicted);
    });
}

#[test]
fn single_engine_reads_an_entry_larger_than_half_the_available_memory() {
    let root = private_dir();
    let mut store = Store::open(root.path(), 1 << 20, 0).unwrap();
    let (model, mut request, _) = fixture(&store, 1);
    let prompt = [1; 128];
    request.key.tokens = prompt.len();
    let state = model.prefill_prompt_state_uncached(&prompt).unwrap();
    publish(&store, &request, payload(&model, &request, &state));
    let bytes = tree_bytes(&request.root).unwrap();
    let index = Arc::clone(&store.disk);
    store.memory_guard = MemoryGuard::from_limits(
        true,
        crate::memory_guard::MemoryLimits {
            static_cap: Some(bytes),
            host_memory: None,
            headroom_bytes: 0,
            metal_cap: None,
        },
        Arc::new(move || {
            // Even the allocation probe must run outside the index lock.
            assert!(index.try_lock().is_ok());
            Some(0)
        }),
    );
    let restored = store.read(&model, &request).unwrap();
    assert_eq!(restored.cache.position, prompt.len());
    assert_eq!(store.memory_guard.projection(0).unwrap().reserved, 0);
    store.read_copies = CONCURRENT_READ_COPIES;
    assert!(store.read(&model, &request).is_none());
    assert!(request.root.exists());
}

#[test]
fn shared_guard_defers_reads_without_evicting_the_entry() {
    let root = private_dir();
    let mut store = Store::open(root.path(), 1 << 20, 0).unwrap();
    let (model, request, state) = fixture(&store, 1);
    publish(&store, &request, payload(&model, &request, &state));
    let guard = MemoryGuard::from_limits(
        true,
        crate::memory_guard::MemoryLimits {
            static_cap: Some(1 << 20),
            host_memory: None,
            headroom_bytes: 0,
            metal_cap: None,
        },
        Arc::new(|| Some(0)),
    );
    store.memory_guard = guard.clone();
    store.read_copies = CONCURRENT_READ_COPIES;
    let engine = guard.reserve_allocation(1 << 20).unwrap();
    assert!(store.read(&model, &request).is_none());
    assert!(request.root.exists());
    drop(engine);
    assert!(store.read(&model, &request).is_some());
}

#[test]
fn sealing_failure_is_memoized_until_expiry() {
    let root = private_dir();
    let store = Store::open(root.path(), 1 << 20, 0).unwrap();
    let (model, request, state) = fixture(&store, 1);
    let mut data = payload(&model, &request, &state);
    data.manifest = b"{invalid".to_vec();
    publish(&store, &request, data);

    assert!(!request.root.exists());
    assert!(!store.root.join("pending").exists());
    assert!(store.reserve().is_some());
    for _ in 0..3 {
        assert!(store.skip_save(&request));
    }
    {
        let mut disk = store.disk.lock().unwrap();
        assert!(!disk.write_failed);
        assert_eq!(disk.refused.len(), 1);
        assert!(disk
            .refusal(&request.root, Instant::now())
            .unwrap()
            .contains("key must be a string"));
        assert!(disk
            .refusal(&request.root, Instant::now() + REFUSAL_TTL)
            .is_none());
    }
    assert!(!store.skip_save(&request));
    publish(&store, &request, payload(&model, &request, &state));
    assert!(store.read(&model, &request).is_some());
}

#[test]
fn negative_memo_is_bounded_expires_and_covers_worker_refusals() {
    let root = private_dir();
    let store = Store::open(root.path(), 1, 0).unwrap();
    let (model, request, state) = fixture(&store, 1);
    publish(&store, &request, payload(&model, &request, &state));
    assert!(store.skip_save(&request));
    let now = Instant::now();
    {
        let mut disk = store.disk.lock().unwrap();
        assert!(disk
            .refusal(&request.root, now)
            .unwrap()
            .contains("SSD budget"));
        assert!(disk.refusal(&request.root, now + REFUSAL_TTL).is_none());
        for index in 0..REFUSAL_CAPACITY + 10 {
            disk.remember_refusal(&PathBuf::from(format!("entry-{index}")), "priority", now);
        }
        assert_eq!(disk.refused.len(), REFUSAL_CAPACITY);
        assert!(disk.refusal(Path::new("entry-0"), now).is_none());
        disk.write_failed = true;
    }
    assert!(
        store.skip_save(&request),
        "writer stopped, even after expiry"
    );
}

#[test]
fn priority_refusal_is_memoized_before_staging() {
    let root = private_dir();
    let store = Store::open(root.path(), 64 << 20, 2).unwrap();
    let (model, first, state) = fixture(&store, 1);
    publish(&store, &first, payload(&model, &first, &state));
    let (_, mut candidate, _) = fixture(&store, 2);
    candidate.key.tokens = 3;
    let error = store
        .admit_staging(&candidate, store.budget, 1)
        .unwrap_err();
    assert!(error.to_string().contains("priority"));
    store.refuse(&candidate, &error.to_string());
    for _ in 0..5 {
        assert!(store.skip_save(&candidate));
    }
    assert!(!candidate.root.exists());
    assert_eq!(store.disk.lock().unwrap().refused.len(), 1);
}

/// Without external weights: the KV is rounded once then placed in
/// shared Metal memory. Baseline and resume see the same bf16 bits.
#[cfg(gpu_metal)]
#[test]
#[ignore = "requires a Metal device and the GPU lock, synthetic hybrid model"]
fn synthetic_metal_bf16_greedy_survives_restart() -> Result<()> {
    crate::force_resident_full_linear_decode();
    let root = private_dir();
    let store = Store::open(root.path(), 64 << 20, 0)?;
    let (_, request, _) = fixture(&store, 1);
    let load = || {
        let mut weights = crate::decoder::tests::hybrid_weights(2, 2);
        for layer in 0..2 {
            weights.insert(
                format!("layers.{layer}.post_attention_layernorm.weight"),
                Tensor::from_vec(vec![2], vec![1.0; 2])?,
            );
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                weights.insert(
                    format!("layers.{layer}.mlp.{projection}.weight"),
                    Tensor::from_vec(vec![2, 2], vec![0.25, 0.0, 0.0, 0.25])?,
                );
            }
        }
        for norm in ["q_norm", "k_norm"] {
            weights.insert(
                format!("layers.1.self_attn.{norm}.weight"),
                Tensor::from_vec(vec![2], vec![1.0; 2])?,
            );
        }
        CausalDecoder::from_tensors(
            weights,
            CausalDecoderConfig {
                head_dim: Some(2),
                rope_theta: Some(10_000.0),
                ..crate::decoder::tests::hybrid_config(2)
            },
        )?
        .with_metal_runtime()
    };
    let model = load()?;
    let mut state = model.prefill_prompt_state_uncached(&[0, 1])?;
    let metal = model.forward_runtime().metal_executor().unwrap();
    assert!(state.cache.layers[0].linear.metal_state().is_some());
    for layer in &mut state.cache.layers {
        for rows in [&mut layer.keys, &mut layer.values] {
            if rows.len() == 0 {
                continue;
            }
            let bits: Vec<u16> = rows
                .to_vec()
                .iter()
                .map(|value| {
                    let bits = value.to_bits();
                    ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
                })
                .collect();
            let buffer = metal.weight_buffer_from_bf16_bytes(bytemuck::cast_slice(&bits))?;
            // SAFETY: shared buffer of bits.len() initialized, aligned u16;
            // no GPU write in flight and no other view, the view owns the buffer.
            #[expect(unsafe_code, reason = "shared view over the fixture's bf16 bits")]
            let shared =
                unsafe { crate::metal_backend::SharedBf16Rows::new(buffer, 0, bits.len())? };
            *rows = kv_rows::KvRows::default();
            rows.push_prefill(crate::metal_backend::PrefillKvRows::SharedBf16(shared));
            assert!(rows.adoptable_bf16_prefix().is_some());
        }
    }
    let data = payload(&model, &request, &state);
    let (disk_estimate, _) = staging_estimate(&state.cache, &state.final_state, None, None);
    assert!(disk_estimate >= data.bytes());
    publish(&store, &request, data);
    let generate = |model: &CausalDecoder, mut state: CausalDecoderPromptState| {
        assert!(model.supports_resident_full_decode());
        assert!(model.setup_resident_full_decode(&mut state.cache, 12, 0, true)?);
        crate::decode_resident::with_kv_format_override(
            crate::decode_resident::KvFormat::Bf16,
            || {
                model
                    .generate_greedy_timed_from_prompt_state_with_options(
                        state,
                        std::time::Duration::ZERO,
                        12,
                        &GenerationOptions::default(),
                    )
                    .map(|output| output.tokens)
            },
        )
    };
    let expected_linear = state.cache.layers[0]
        .linear
        .metal_state()
        .unwrap()
        .disk_parts(metal)?;
    let expected_kv = state.cache.layers[1].keys.snapshot_segments()[0].1.to_vec();
    let expected = generate(&model, state)?;
    assert_eq!(expected.len(), 12);
    drop(model);
    drop(store);
    let restarted = Store::open(root.path(), 64 << 20, 0)?;
    let model = load()?;
    let restored = restarted
        .read(&model, &request)
        .expect("invariant: valid Metal snapshot");
    let restored_linear = restored.cache.layers[0]
        .linear
        .metal_state()
        .expect("invariant: recurrence rebuilt on Metal")
        .disk_parts(model.forward_runtime().metal_executor().unwrap())?;
    assert_eq!(expected_linear.1, restored_linear.1);
    assert_eq!(expected_linear.2, restored_linear.2);
    assert!(restored.cache.layers[1].keys.has_bf16());
    assert_eq!(
        expected_kv,
        restored.cache.layers[1].keys.snapshot_segments()[0].1
    );
    assert_eq!(
        expected,
        generate(
            &model,
            CausalDecoderPromptState::new(restored.cache, restored.final_state)
        )?
    );
    Ok(())
}

#[test]
fn missing_blob_removes_entry_from_disk_and_index() {
    let root = private_dir();
    let store = Store::open(root.path(), 1 << 20, 0).unwrap();
    let (model, request, state) = fixture(&store, 1);
    publish(&store, &request, payload(&model, &request, &state));
    let manifest = verify_manifest(&request.root).unwrap();
    fs::remove_file(request.root.join(&manifest.final_state.data.file)).unwrap();
    assert!(verify_manifest(&request.root).is_ok());

    assert!(store.read(&model, &request).is_none());
    assert!(!request.root.exists());
    assert!(store.disk.lock().unwrap().entries.is_empty());
    assert!(store.boundaries(2, 1, 0).is_empty());
    assert!(store.read(&model, &request).is_none());
    assert!(!store.skip_save(&request));
}

#[test]
#[cfg(unix)]
fn transient_read_error_keeps_entry_for_retry() {
    use std::os::unix::fs::PermissionsExt;

    let root = private_dir();
    let store = Store::open(root.path(), 64 << 20, 0).unwrap();
    let (model, request, state) = fixture(&store, 1);
    publish(&store, &request, payload(&model, &request, &state));
    let checksum = request.root.join("manifest.sha256");
    let permissions = fs::metadata(&checksum).unwrap().permissions();
    let bytes = store.disk.lock().unwrap().entries[0].bytes;
    fs::set_permissions(&checksum, fs::Permissions::from_mode(0o000)).unwrap();
    let inaccessible = fs::read(&checksum).is_err();
    let restored = store.read(&model, &request);
    fs::set_permissions(&checksum, permissions).unwrap();
    // Under root, permissions do not cause read denials.
    if inaccessible {
        assert!(restored.is_none());
    }
    assert!(request.root.exists());
    assert_eq!(store.disk.lock().unwrap().entries[0].bytes, bytes);
    assert!(store.read(&model, &request).is_some());
    for kind in [
        std::io::ErrorKind::PermissionDenied,
        std::io::ErrorKind::Interrupted,
    ] {
        assert!(!invalidates_entry(&InferError::Io {
            path: checksum.clone(),
            source: std::io::Error::from(kind),
        }));
    }
    assert!(!invalidates_entry(&InferError::Metal(
        "device temporarily unavailable".into()
    )));
    let json_io =
        serde_json::from_reader::<_, serde_json::Value>(std::io::Read::take(UnavailableReader, 1))
            .unwrap_err();
    assert!(!invalidates_entry(&InferError::Json {
        path: "manifest.json".into(),
        source: json_io
    }));
}

struct UnavailableReader;
impl std::io::Read for UnavailableReader {
    fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
        Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied))
    }
}

#[test]
fn repeated_persistent_hits_do_not_copy_refused_states() {
    if let Ok(failure) = std::env::var("SSD_REFUSAL_CHILD") {
        let root = private_dir();
        let source = root.path().join("weights");
        fs::write(&source, b"synthetic identity").unwrap();
        configure_prefix_disk_cache(
            &root.path().join("cache"),
            if failure == "budget" { 1 } else { 64 << 20 },
            0,
        )
        .unwrap();
        let store = store().unwrap();
        let model = CausalDecoder::from_tensors(
            crate::decoder::tests::test_weights(),
            CausalDecoderConfig::default(),
        )
        .unwrap()
        .with_snapshot_sources(SnapshotSources::capture([source.as_path()]));
        let _session = PrefixDiskSession::enter(Some("refused"));
        let state = {
            let _warmup = crate::runtime_flags::StateSnapshotWarmup::enter();
            model.prefill_prompt_state_uncached(&[0, 1]).unwrap()
        };
        let request = model
            .snapshot_request(&[0, 1], SnapshotMode::Ar)
            .unwrap()
            .unwrap();
        if failure == "writer" {
            store.disk.lock().unwrap().write_failed = true;
        } else if failure == "priority" {
            store.disk.lock().unwrap().entries.push(Entry {
                readers: Arc::default(),
                path: store.root.join("protected"),
                tokens: 1,
                bytes: store.budget,
                priority: true,
                used: SystemTime::now(),
            });
        }
        storage::BUFFERED_BYTES.set(0);
        for _ in 0..4 {
            model.persist_prompt(&[0, 1], &state).unwrap();
        }
        assert_eq!(
            storage::BUFFERED_BYTES.get(),
            0,
            "no byte copied for {failure}"
        );
        assert!(!request.root.exists());
        if failure != "writer" {
            let disk = store.disk.lock().unwrap();
            assert_eq!(disk.refused.len(), 1);
            assert!(disk.refused[0].reason.contains(if failure == "budget" {
                "budget"
            } else {
                "priority"
            }));
        }
        return;
    }
    for failure in ["budget", "priority", "writer"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "decoder::state_snapshot::persistent::tests::repeated_persistent_hits_do_not_copy_refused_states", "--nocapture"])
            .env("SSD_REFUSAL_CHILD", failure)
            .env_remove("SARAGOSSA_RUST_STATE_SNAPSHOT")
            .env_remove("RETI_RUST_STATE_SNAPSHOT")
            .output().unwrap();
        assert!(
            output.status.success(),
            "{failure}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[cfg(unix)]
#[test]
fn remove_refuses_entries_behind_a_moved_root() {
    let dir = private_dir();
    let base = std::fs::canonicalize(dir.path()).unwrap();
    let entry = base.join("real").join("entry-x");
    std::fs::create_dir_all(entry.join("gen")).unwrap();
    std::os::unix::fs::symlink(base.join("real"), base.join("link")).unwrap();
    assert!(remove(&base.join("link").join("entry-x")).is_err());
    assert!(entry.join("gen").is_dir());
    remove(&entry).unwrap();
    assert!(!entry.exists());
}
