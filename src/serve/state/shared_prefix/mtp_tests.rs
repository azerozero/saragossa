//! Exercise the server's own rendering, tokenization and MTP routing.
use super::tests::write_weights;
use super::*;
use crate::serve::state::json_tests::tiny_loaded_model_with_vocab;
use saragossa::{Result, Tensor};
use serde_json::json;

#[path = "../../../../tests/support/resident_qwen.rs"]
mod resident_qwen;

const VOCAB: usize = 97;
const HIDDEN: usize = 64;

fn write_fixture(dir: &Path) {
    let mut weights = resident_qwen::resident_bf16_qwen_weights(VOCAB, HIDDEN, true).unwrap();
    write_weights(&dir.join("trunk.safetensors"), &weights);
    weights.remove("embed_tokens.weight");
    weights.remove("lm_head.weight");
    for (name, source) in [
        (
            "pre_fc_norm_embedding.weight",
            "layers.0.input_layernorm.weight",
        ),
        ("pre_fc_norm_hidden.weight", "norm.weight"),
    ] {
        weights.insert(name.into(), weights[source].clone());
    }
    let fc = (0..HIDDEN * 2 * HIDDEN)
        .map(|i| ((i * 37 % 257) as f32 - 128.0) / 1280.0)
        .collect();
    weights.insert(
        "fc.weight".into(),
        Tensor::from_vec(vec![HIDDEN, 2 * HIDDEN], fc).unwrap(),
    );
    write_weights(&dir.join("mtp.safetensors"), &weights);
}

fn fixture(dir: &Path) -> LoadedModel {
    let vocab: serde_json::Map<_, _> = (0..VOCAB).map(|id| (format!("t{id}"), json!(id))).collect();
    let mut loaded = tiny_loaded_model_with_vocab(&serde_json::to_string(&vocab).unwrap(), "t0");
    loaded.prefix_cache = BlockAwarePrefixCache::new(256, 0);
    let llm = loaded.llm_mut();
    llm.assets.config.eos_token_ids.clear();
    llm.assets.config.vocab_size = VOCAB;
    llm.decoder = CausalDecoder::from_safetensors(
        dir.join("trunk.safetensors"),
        saragossa::CausalDecoderConfig {
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: Some(256),
            rope_theta: Some(10_000_000.0),
            attn_output_gate: true,
            ..Default::default()
        },
    )
    .unwrap()
    .with_mtp_sidecar(dir.join("mtp.safetensors"))
    .unwrap();
    llm.mtp_active = llm.decoder.has_mtp_head();
    loaded
}

fn request() -> ChatCompletionRequest {
    let system = (0..1024)
        .map(|i| format!("t{} ", (i * 31 + 7) % VOCAB))
        .collect::<String>();
    serde_json::from_value(json!({
        "model":"tiny", "max_tokens":24, "temperature":0,
        "messages":[
            {"role":"system","content":system},
            {"role":"user","content":"t4 t5 ".repeat(64)}
        ]
    }))
    .unwrap()
}

#[test]
fn shared_ssd_mtp_fixture_routes_without_resident_sharing_on_cpu() {
    let dir = tempfile::tempdir().unwrap();
    write_fixture(dir.path());
    let loaded = fixture(dir.path());
    let request = request();
    let prepared = loaded.prepare(&request, 24).unwrap();
    assert!(loaded.routes_mtp(&request, &prepared));
    assert!(prepared.options.stop_token_ids.is_empty());
    assert_eq!(
        loaded
            .shared_prefix_len(&request, &prepared.tokens, false)
            .unwrap(),
        Some(1024)
    );
    assert_eq!(
        loaded
            .shared_prefix_len(&request, &prepared.tokens, true)
            .unwrap(),
        None
    );
}

#[cfg(gpu_metal)]
#[test]
#[ignore = "requires a Metal device and the GPU lock, synthetic MTP through serve"]
fn shared_ssd_metal_mtp_complete() {
    let Some(dir) = std::env::var_os("SSD_MTP_SERVE_FIXTURE") else {
        let dir = tempfile::tempdir().unwrap();
        write_fixture(dir.path());
        for phase in ["baseline", "publish", "restart"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--ignored",
                    "--exact",
                    "serve::state::shared_prefix::mtp_tests::shared_ssd_metal_mtp_complete",
                    "--nocapture",
                ])
                .env("SSD_MTP_SERVE_FIXTURE", dir.path())
                .env("SSD_MTP_SERVE_PHASE", phase)
                .env("SARAGOSSA_RUST_MTP_HISTORY", "committed")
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
        return;
    };
    let dir = PathBuf::from(dir);
    let phase = std::env::var("SSD_MTP_SERVE_PHASE").unwrap();
    let guard = MemoryGuard::serve();
    saragossa::runtime_flags::disable_shared_model_caches();
    if phase != "baseline" {
        saragossa::decoder::configure_serve_prefix_disk_cache(
            &dir.join("cache"),
            64 << 20,
            0,
            Some(guard.clone()),
            Some([4; 32]),
        )
        .unwrap();
    }
    let mut loaded = fixture(&dir);
    loaded.llm_mut().decoder = loaded.llm.decoder.clone().with_metal_runtime().unwrap();
    let prepared = loaded.prepare(&request(), 24).unwrap();
    assert!(loaded.routes_mtp(&request(), &prepared));
    let boundary = loaded
        .shared_prefix_len(&request(), &prepared.tokens, true)
        .unwrap()
        .unwrap();
    assert_eq!(boundary, 1024);
    let mut complete = |session| {
        loaded
            .complete(request(), 24, Some(session), &guard)
            .unwrap()
    };
    let output = complete(if phase == "publish" { "A" } else { "B" });
    assert_eq!(
        output.reused_prefix_tokens,
        if phase == "restart" { boundary } else { 0 }
    );
    assert_eq!(output.usage.completion_tokens(), 24);
    assert!(!output.content.is_empty());
    let oracle = dir.join("cold.txt");
    if phase == "baseline" {
        std::fs::write(oracle, output.content).unwrap();
        return;
    }
    assert_eq!(output.content, std::fs::read_to_string(oracle).unwrap());
    if phase == "publish" {
        saragossa::decoder::flush_prefix_disk_cache(Duration::from_secs(10)).unwrap();
        let warm = complete("B");
        assert_eq!(warm.reused_prefix_tokens, boundary);
        assert_eq!(warm.usage.completion_tokens(), 24);
        assert_eq!(warm.content, output.content);
        let manifests: Vec<_> = std::fs::read_dir(dir.join("cache"))
            .unwrap()
            .map(|entry| entry.unwrap().path().join("manifest.json"))
            .filter(|file| file.is_file())
            .collect();
        assert_eq!(manifests.len(), 1);
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&manifests[0]).unwrap()).unwrap();
        assert_eq!(manifest["key"]["mode"], "mtp-committed");
        assert_eq!(manifest["position"], boundary);
    }
}
