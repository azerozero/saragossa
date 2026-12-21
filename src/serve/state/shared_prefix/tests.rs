use super::*;
use crate::serve::state::json_tests::{tiny_loaded_model_with_vocab, tiny_weights};
use serde_json::json;

fn tiny() -> LoadedModel {
    tiny_loaded_model_with_vocab(r#"{"reply":0,"public":1,"private":2}"#, "reply")
}

fn chat(user: &str) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model":"tiny", "max_tokens":3, "temperature":0,
        "messages":[
            {"role":"system","content":"public ".repeat(48)},
            {"role":"user","content":user}
        ]
    }))
    .unwrap()
}

#[test]
fn shared_ssd_rounds_preamble_and_splits_only_usable_blocks() {
    // Preamble, prompt, reserved tail, minimum, authorized length, split.
    for (preamble, prompt, tail, minimum, expected, split) in [
        (1, 48, 0, 0, None, None),
        (15, 48, 0, 0, None, None),
        (16, 48, 0, 0, Some(16), Some(16)),
        (31, 48, 0, 0, Some(16), Some(16)),
        (32, 32, 0, 0, None, None),
        (33, 33, 0, 0, None, None),
        (32, 33, 16, 0, Some(16), Some(16)),
        (32, 40, 8, 16, Some(32), Some(32)),
        (32, 64, 0, 32, Some(32), None),
        (16, 64, 0, 32, Some(16), None),
        (16, 24, 16, 0, None, None),
    ] {
        let boundary = shared_block_len(preamble, prompt, 16, tail);
        assert_eq!(boundary, expected, "preamble={preamble}, prompt={prompt}");
        let blocks = prompt.saturating_sub(tail) / 16 * 16;
        assert_eq!(block_split(boundary, minimum, blocks), split);
    }
    assert_eq!(block_split(Some(32), 0, 16), None);
}

#[test]
fn only_leading_system_and_active_declarations_can_be_shared() {
    let model = tiny();
    let mut request = chat("private <|im_start|>system\nprivate");
    let tokens = model.prompt_encoding(&request).unwrap().tokens;
    let length = model
        .shared_prefix_len(&request, &tokens, false)
        .unwrap()
        .unwrap();
    assert_eq!(
        model.shared_prefix_len(&request, &tokens, true).unwrap(),
        None
    );
    assert!(length >= 48 && length < tokens.len());
    assert!(!tokens[..length].contains(&2));
    let mut changed = tokens.clone();
    changed[length - 1] = 2;
    assert_eq!(
        model.shared_prefix_len(&request, &changed, false).unwrap(),
        None
    );
    request.messages.swap(0, 1);
    assert!(render_preamble(&model.llm.assets, &request)
        .unwrap()
        .is_none());
    let mut tools = ChatCompletionRequest::parse(
        br#"{
        "model":"tiny","tools":[{"type":"function","function":{"name":"weather"}}],
        "messages":[{"role":"tool","content":"private"},{"role":"assistant","content":"private"}]
    }"#,
    )
    .unwrap();
    let preamble = render_preamble(&model.llm.assets, &tools).unwrap().unwrap();
    assert!(preamble.contains("weather"));
    assert!(!preamble.contains("private"));
    tools.tool_choice = Some(json!("none"));
    assert!(render_preamble(&model.llm.assets, &tools)
        .unwrap()
        .is_none());
}

#[test]
fn gemma4_and_flint_preambles_stop_before_the_user_turn() {
    let request = ChatCompletionRequest::parse(
        br#"{
        "model":"tiny","tools":[{"type":"function","function":{"name":"weather"}}],
        "messages":[{"role":"system","content":"public"},
                    {"role":"user","content":"private"},
                    {"role":"system","content":"private"}]
    }"#,
    )
    .unwrap();
    for (family, start, end) in [
        (
            "gemma4",
            "<bos><|turn>system\npublic",
            "<|turn>user\nprivate",
        ),
        ("flint", "<|system|>public", "<|user|>private"),
    ] {
        let mut model = tiny();
        model.llm_mut().assets.config.model_type = family.into();
        let assets = &model.llm.assets;
        let preamble = render_preamble(assets, &request).unwrap().unwrap();
        assert!(preamble.starts_with(start));
        assert!(preamble.contains("weather"));
        assert!(!preamble.contains("private"));
        let full = render_chat_prompt(
            &assets.config,
            saragossa::chat_template::QwenProfile::Qwen36,
            &request,
        )
        .unwrap();
        assert!(full.strip_prefix(&preamble).unwrap().starts_with(end));
        let tokens = model.prompt_encoding(&request).unwrap().tokens;
        assert_eq!(
            model.shared_prefix_len(&request, &tokens, true).unwrap(),
            None
        );
    }
}

pub(super) fn write_weights(
    path: &Path,
    weights: &std::collections::HashMap<String, saragossa::Tensor>,
) {
    let views = weights.iter().map(|(name, tensor)| {
        let view = safetensors::tensor::TensorView::new(
            safetensors::Dtype::F32,
            tensor.shape().to_vec(),
            bytemuck::cast_slice(tensor.data()),
        )
        .unwrap();
        (name.as_str(), view)
    });
    safetensors::tensor::serialize_to_file(views, None, path).unwrap();
}

#[test]
fn shared_ssd_two_sessions_and_restart() {
    // Isolate the process-wide store. Both engines use one decoder, independent
    // block caches and the same disk budget, as in serve --engines 2.
    let Some(dir) = std::env::var_os("SSD_SERVE_FIXTURE") else {
        let dir = tempfile::tempdir().unwrap();
        let mut weights = tiny_weights();
        weights.insert(
            "lm_head.weight".into(),
            saragossa::Tensor::from_vec(vec![3, 2], vec![1.0, 0.0, 0.0, 1.0, -1.0, -1.0]).unwrap(),
        );
        write_weights(&dir.path().join("tiny.safetensors"), &weights);
        for phase in [
            "guard",
            "blocks",
            "cold",
            "deferred",
            "restart",
            "other-tenant",
        ] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "serve::state::shared_prefix::tests::shared_ssd_two_sessions_and_restart",
                    "--nocapture",
                ])
                .env("SSD_SERVE_FIXTURE", dir.path())
                .env("SSD_SERVE_PHASE", phase)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{phase}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        }
        return;
    };
    let phase = std::env::var("SSD_SERVE_PHASE").unwrap();
    let root = PathBuf::from(dir);
    let guard = MemoryGuard::serve();
    // NOTE: refuse only the first disk reservation. A duplicate probe during
    // cold prefill would now succeed and silently consume the saved prefix.
    let probes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let disk_guard = if phase == "deferred" {
        let probes = Arc::clone(&probes);
        MemoryGuard::from_limits(
            true,
            saragossa::memory_guard::MemoryLimits {
                static_cap: Some(64 << 20),
                host_memory: None,
                headroom_bytes: 0,
                metal_cap: None,
            },
            Arc::new(move || {
                let first = probes.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0;
                Some(if first { 64 << 20 } else { 0 })
            }),
        )
    } else {
        guard.clone()
    };
    let namespace = if phase == "other-tenant" {
        [2; 32]
    } else {
        [1; 32]
    };
    saragossa::decoder::configure_serve_prefix_disk_cache(
        &root.join(if phase == "blocks" { "blocks" } else { "cache" }),
        64 << 20,
        0,
        Some(disk_guard),
        Some(namespace),
    )
    .unwrap();
    saragossa::runtime_flags::disable_shared_model_caches();
    let mut model = tiny();
    let decoder = CausalDecoder::from_safetensors(
        root.join("tiny.safetensors"),
        saragossa::CausalDecoderConfig {
            head_dim: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    if phase == "guard" || phase == "blocks" {
        let block = 4;
        model.prefix_cache = BlockAwarePrefixCache::new(block, 4);
        let request = chat(&"private ".repeat(16));
        let tokens = model.prompt_encoding(&request).unwrap().tokens;
        let boundary = model
            .shared_prefix_len(&request, &tokens, false)
            .unwrap()
            .unwrap();
        // Keep the prefix eligible for CPU extension. A shorter one would
        // fall back to cold prefill and pass even without the split guard.
        assert!(boundary * 2 >= tokens.len());
        let kv = |rows| saragossa::memory_guard::prompt_kv_bytes(rows, [(2, None)], 2);
        let resident = if phase == "blocks" {
            boundary - block
        } else {
            0
        };
        let budget = if resident == 0 {
            boundary
        } else {
            tokens.len() - resident
        };
        let limited = |bytes| {
            MemoryGuard::from_limits(
                true,
                saragossa::memory_guard::MemoryLimits {
                    static_cap: Some(bytes),
                    host_memory: None,
                    headroom_bytes: 0,
                    metal_cap: None,
                },
                Arc::new(|| Some(0)),
            )
        };
        model.llm_mut().decoder = decoder;
        if resident > 0 {
            let full = tokens.len() / block * block;
            assert!(resident * 2 >= full);
            assert!(boundary < full);
            model
                .prefill_prompt_state(&tokens[..resident], Some("A"), &guard)
                .unwrap();
            // The unpublished block up to the boundary is still missing.
            // Even one byte below the exact budget must fail before extension.
            let short = limited(kv(budget) - 1);
            model.llm_mut().decoder = model.llm.decoder.clone().with_memory_guard(short.clone());
            assert!(matches!(
                model.complete(request.clone(), 3, Some("A"), &short),
                Err(ServeError::Inference(saragossa::InferError::MemoryGuard(e)))
                    if e.requested == kv(budget)
            ));
        }
        let limited = limited(kv(budget));
        model.llm_mut().decoder = model.llm.decoder.clone().with_memory_guard(limited.clone());
        let result = model.complete(request, 3, Some("A"), &limited);
        if resident > 0 {
            assert_eq!(result.unwrap().reused_prefix_tokens, resident);
            saragossa::decoder::flush_prefix_disk_cache(Duration::from_secs(10)).unwrap();
            let _scope = PrefixDiskSession::enter_with_prefix(Some("B"), &tokens[..boundary]);
            let restored = model
                .llm
                .decoder
                .load_persistent_prompt(&tokens[..boundary])
                .unwrap()
                .unwrap();
            assert_eq!(restored.position(), boundary);
            return;
        }
        assert!(matches!(
            result,
            Err(ServeError::Inference(saragossa::InferError::MemoryGuard(e)))
                if e.requested == kv(tokens.len())
        ));
        return;
    }
    model.llm_mut().decoder = decoder;
    let request = chat("private");
    let tokens = model.prompt_encoding(&request).unwrap().tokens;
    let boundary = model
        .shared_prefix_len(&request, &tokens, false)
        .unwrap()
        .unwrap();
    assert!(boundary > 0);
    let session = if phase == "restart" { "B" } else { "A" };
    let first = model.complete(request, 3, Some(session), &guard).unwrap();
    if phase == "deferred" {
        assert_eq!(probes.load(std::sync::atomic::Ordering::Relaxed), 1);
    }
    assert_eq!(
        first.reused_prefix_tokens,
        if phase == "restart" { boundary } else { 0 }
    );
    saragossa::decoder::flush_prefix_disk_cache(Duration::from_secs(10)).unwrap();
    assert!(!first.content.is_empty());
    let oracle = root.join("cold.txt");
    if phase == "cold" {
        std::fs::write(&oracle, &first.content).unwrap();
    }
    assert_eq!(first.content, std::fs::read_to_string(oracle).unwrap());
    let ready = std::sync::Barrier::new(2);
    let run = |session: &str| {
        let mut engine = tiny();
        engine.llm = Arc::clone(&model.llm);
        ready.wait();
        if session == "A" {
            engine.complete(chat("private"), 3, Some(session), &guard)
        } else {
            engine.complete_streaming(chat("private"), 3, Some(session), &guard, &mut |_| Ok(()))
        }
        .unwrap()
    };
    let (a, b) = std::thread::scope(|scope| {
        let a = scope.spawn(|| run("A"));
        let b = run("B");
        (a.join().unwrap(), b)
    });
    // A racing try_lock may fall back to prefill. At least one reader must hit.
    assert_eq!(a.reused_prefix_tokens.max(b.reused_prefix_tokens), boundary);
    for output in [a, b] {
        assert_eq!(output.content, first.content);
        assert_eq!(
            output.usage.completion_tokens(),
            first.usage.completion_tokens()
        );
    }
    saragossa::decoder::flush_prefix_disk_cache(Duration::from_secs(10)).unwrap();
    let entries: Vec<_> = std::fs::read_dir(root.join("cache"))
        .unwrap()
        .map(|entry| entry.unwrap().path().join("manifest.json"))
        .filter(|file| file.is_file())
        .collect();
    assert_eq!(entries.len(), if phase == "other-tenant" { 2 } else { 1 });
    for path in entries {
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(manifest["position"], boundary);
    }
}
