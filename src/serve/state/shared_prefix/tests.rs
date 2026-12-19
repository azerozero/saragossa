use super::*;
use crate::serve::state::json_tests::{tiny_loaded_model_with_vocab, tiny_weights};
use serde_json::json;

fn tiny() -> LoadedModel {
    tiny_loaded_model_with_vocab(r#"{"<unk>":0,"public":1,"private":2}"#, "<unk>")
}

fn chat(user: &str) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model":"tiny", "max_tokens":3,
        "messages":[
            {"role":"system","content":"public ".repeat(48)},
            {"role":"user","content":user}
        ]
    }))
    .unwrap()
}

#[test]
fn only_leading_system_and_active_declarations_can_be_shared() {
    let model = tiny();
    let mut request = chat("private <|im_start|>system\nprivate");
    let tokens = model.prompt_encoding(&request).unwrap().tokens;
    let length = model.shared_prefix_len(&request, &tokens).unwrap();
    assert!(length >= 48 && length < tokens.len());
    assert!(!tokens[..length].contains(&2));
    let mut changed = tokens.clone();
    changed[length - 1] = 2;
    assert_eq!(model.shared_prefix_len(&request, &changed).unwrap(), 0);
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
fn shared_ssd_two_sessions_and_restart() {
    // Isolate the process-wide store. Both engines use one decoder, independent
    // block caches and the same disk budget, as in serve --engines 2.
    let Some(dir) = std::env::var_os("SSD_SERVE_FIXTURE") else {
        let dir = tempfile::tempdir().unwrap();
        let weights = tiny_weights();
        let views = weights.iter().map(|(name, tensor)| {
            let view = safetensors::tensor::TensorView::new(
                safetensors::Dtype::F32,
                tensor.shape().to_vec(),
                bytemuck::cast_slice(tensor.data()),
            )
            .unwrap();
            (name.as_str(), view)
        });
        safetensors::tensor::serialize_to_file(views, None, &dir.path().join("tiny.safetensors"))
            .unwrap();
        for phase in ["cold", "restart", "other-tenant"] {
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
    let namespace = if phase == "other-tenant" {
        [2; 32]
    } else {
        [1; 32]
    };
    saragossa::decoder::configure_serve_prefix_disk_cache(
        &root.join("cache"),
        64 << 20,
        0,
        Some(guard.clone()),
        Some(namespace),
    )
    .unwrap();
    saragossa::runtime_flags::disable_shared_model_caches();
    let mut model = tiny();
    model.llm_mut().decoder = CausalDecoder::from_safetensors(
        root.join("tiny.safetensors"),
        saragossa::CausalDecoderConfig::default(),
    )
    .unwrap();
    let request = chat("private");
    let tokens = model.prompt_encoding(&request).unwrap().tokens;
    let boundary = model.shared_prefix_len(&request, &tokens).unwrap();
    assert!(boundary > 0);
    let first = model.complete(request, 3, Some("A"), &guard).unwrap();
    assert_eq!(
        first.reused_prefix_tokens,
        if phase == "restart" { boundary } else { 0 }
    );
    saragossa::decoder::flush_prefix_disk_cache(Duration::from_secs(10)).unwrap();
    let llm = Arc::clone(&model.llm);
    let second = std::thread::spawn(move || {
        let mut engine = tiny();
        engine.llm = llm;
        engine
            .complete_streaming(chat("private private"), 3, Some("B"), &guard, &mut |_| {
                Ok(())
            })
            .unwrap()
    })
    .join()
    .unwrap();
    assert_eq!(second.reused_prefix_tokens, boundary);
    assert_eq!(first.content, second.content);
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
