use super::gemma4_test_fixtures::*;
use super::*;

use crate::{render_gemma4_chat, ChatTemplateMessage, GenerationOptions, RawModelConfig};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[test]
fn resolves_gemma4_unified_dense_text_config_with_gemma4_flags() {
    let raw = r#"{
        "architectures":["Gemma4UnifiedForConditionalGeneration"],
        "model_type":"gemma4_unified",
        "text_config":{
            "model_type":"gemma4_unified_text",
            "hidden_size":3840,
            "num_hidden_layers":48,
            "num_attention_heads":16,
            "num_key_value_heads":8,
            "num_global_key_value_heads":1,
            "head_dim":256,
            "global_head_dim":512,
            "intermediate_size":15360,
            "rms_norm_eps":1e-06,
            "attention_k_eq_v":true,
            "enable_moe_block":false,
            "layer_types":["sliding_attention","full_attention"],
            "rope_parameters":{
                "full_attention":{
                    "partial_rotary_factor":0.25,
                    "rope_theta":1000000.0
                },
                "sliding_attention":{
                    "rope_theta":10000.0
                }
            }
        }
    }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg
        .resolve()
        .expect("invariant: valid Gemma 4 unified config");

    assert_eq!(cfg.model_type, "gemma4_unified");
    assert!(cfg.is_gemma4());
    assert!(!cfg.enable_moe_block);
    assert_eq!(cfg.num_experts, None);
    assert_eq!(cfg.num_experts_per_tok, None);
    assert!(cfg.tie_word_embeddings);
    assert_eq!(cfg.final_logit_softcapping, Some(30.0));
    assert_eq!(
        crate::decoder::layer_plan::LoaderLayerPlan::build(&cfg, 0).head_dim(),
        256
    );
    assert_eq!(
        crate::decoder::layer_plan::LoaderLayerPlan::build(&cfg, 1).head_dim(),
        512
    );
    assert_eq!(
        crate::decoder::layer_plan::LoaderLayerPlan::build(&cfg, 1).kv_heads,
        1
    );
    assert_eq!(
        crate::decoder::layer_plan::LoaderLayerPlan::build(&cfg, 1).rope_dims(),
        128
    );

    let decoder = crate::CausalDecoderConfig::from(&cfg);
    assert!(decoder.is_gemma4);
    assert!(!decoder.parallel_moe);
    assert!(decoder.attention_value_norm);
    assert_eq!(decoder.query_pre_attn_scalar, Some(1.0));
    assert_eq!(decoder.activation, crate::Activation::GeluTanh);
}

#[test]
fn loads_gemma4_moe_switch_glu_with_all_decoder_keys_mapped() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_gemma4_moe_safetensors(tmp.path());
    let config = gemma4_moe_config();
    let catalog = catalog_for(tmp.path());

    assert_all_decoder_keys_mapped(&config, &catalog);
    verify_decoder_contract_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
        .expect("invariant: tiny Gemma 4 MoE contract valid");

    let model = load_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
        .expect("invariant: Gemma 4 MoE switch_glu loadable");
    let logits = model
        .next_logits(&[0, 1])
        .expect("invariant: Gemma 4 MoE forward valid");

    assert_eq!(logits.shape(), &[1, 3]);
    assert!(logits.data().iter().all(|value| value.is_finite()));

    let full = model
        .generate_greedy_full_with_options(&[0, 1], 3, &GenerationOptions::default())
        .expect("invariant: Gemma 4 MoE full greedy valid");
    let cached = model
        .generate_greedy_cached_with_options(&[0, 1], 3, &GenerationOptions::default())
        .expect("invariant: Gemma 4 MoE cached greedy valid");
    assert_eq!(cached, full);
}

#[test]
fn loads_gemma4_unified_dense_with_all_decoder_keys_mapped() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_gemma4_unified_dense_safetensors(tmp.path());
    let config = gemma4_unified_dense_config();
    let catalog = catalog_for(tmp.path());

    assert_all_decoder_keys_mapped(&config, &catalog);
    verify_decoder_contract_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
        .expect("invariant: tiny Gemma 4 unified contract valid");

    let decoder_config = crate::CausalDecoderConfig::from(&config);
    assert!(decoder_config.is_gemma4);
    assert!(!decoder_config.parallel_moe);
    assert!(decoder_config.attention_value_norm);
    assert_eq!(decoder_config.rope_full_dims, Some(2));
    assert_eq!(decoder_config.rope_sliding_dims, Some(2));
    assert_eq!(decoder_config.query_pre_attn_scalar, Some(1.0));
    assert_eq!(decoder_config.activation, crate::Activation::GeluTanh);

    let model = load_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
        .expect("invariant: dense Gemma 4 unified loadable");
    let logits = model
        .next_logits(&[0, 1])
        .expect("invariant: Gemma 4 unified forward valid");
    assert_eq!(logits.shape(), &[1, 3]);
    assert!(logits.data().iter().all(|value| value.is_finite()));
}

#[test]
fn gemma4_unified_tied_embeddings_match_explicit_lm_head() {
    let tied = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_gemma4_unified_dense_safetensors(tied.path());
    let tied_catalog = catalog_for(tied.path());
    let tied_config = gemma4_unified_dense_config();
    assert!(!tied_catalog.contains("language_model.lm_head.weight"));
    let tied_model =
        load_causal_decoder_from_shards(&tied_config, &[tied.path().to_path_buf()], &tied_catalog)
            .expect("invariant: tied Gemma 4 unified model loadable");

    let explicit = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_gemma4_unified_dense_explicit_lm_head(explicit.path());
    let explicit_catalog = catalog_for(explicit.path());
    let mut explicit_config = gemma4_unified_dense_config();
    explicit_config.tie_word_embeddings = false;
    assert!(explicit_catalog.contains("language_model.lm_head.weight"));
    let explicit_tensors = load_decoder_tensors(
        &explicit_config,
        &[explicit.path().to_path_buf()],
        &explicit_catalog,
        &QwenPrefixes::detect(&explicit_catalog),
    )
    .expect("invariant: explicit tensors loadable");
    let DecoderTensor::Dense(explicit_head) = explicit_tensors
        .get("lm_head.weight")
        .expect("invariant: explicit lm_head present")
    else {
        panic!("invariant: lm_head explicite dense");
    };
    assert_eq!(explicit_head.shape(), &[3, 4]);
    assert_eq!(explicit_head.data(), EMBED_VALUES.as_slice());
    let explicit_model = load_causal_decoder_from_shards(
        &explicit_config,
        &[explicit.path().to_path_buf()],
        &explicit_catalog,
    )
    .expect("invariant: explicit Gemma 4 unified model loadable");

    let tied_logits = tied_model
        .next_logits(&[0, 1])
        .expect("invariant: tied forward valid");
    let explicit_logits = explicit_model
        .next_logits(&[0, 1])
        .expect("invariant: explicit forward valid");
    assert_eq!(tied_logits.shape(), &[1, 3]);
    assert_eq!(tied_logits.data(), explicit_logits.data());
}

#[cfg(gpu_metal)]
#[test]
fn gemma4_moe_greedy_tokens_match_cpu_and_gpu() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_gemma4_moe_safetensors(tmp.path());
    let config = gemma4_moe_config();
    let catalog = catalog_for(tmp.path());
    let cpu = load_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
        .expect("invariant: CPU model loadable");
    let load_gpu = || {
        load_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: GPU model loadable")
            .with_metal_runtime()
    };
    let gpu_per_op = match load_gpu() {
        Ok(model) => model,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return,
        Err(error) => panic!("runtime Metal indisponible: {error:?}"),
    };
    let gpu_resident = load_gpu().expect("invariant: second Metal runtime available");
    assert!(gpu_per_op.supports_resident_full_decode());
    assert!(gpu_resident.supports_resident_full_decode());

    let options = GenerationOptions::default();
    let prompt = [0_usize, 1];
    let cpu_tokens = cpu
        .generate_greedy_cached_with_options(&prompt, 4, &options)
        .expect("invariant: CPU greedy valid");
    let (per_op_cache, per_op_state) = {
        let _flag = crate::runtime_flags::override_prefill_resident_gemma4_for_test(false);
        assert!(gpu_per_op
            .prefill_cache_state_metal_resident_for_test(&prompt)
            .expect("invariant: per-op gate queryable")
            .is_none());
        gpu_per_op
            .prefill_cache_state_batched_for_test(&prompt)
            .expect("invariant: per-op GPU prefill valid")
    };
    let (resident_cache, resident_state) = {
        let _flag = crate::runtime_flags::override_prefill_resident_gemma4_for_test(true);
        gpu_resident
            .prefill_cache_state_metal_resident_for_test(&prompt)
            .expect("invariant: Gemma 4 resident prefill valid")
            .expect("invariant: the Gemma 4 gate reaches the resident prefill")
    };
    let diagnostics = compare_prefill_paths(
        &gpu_per_op,
        &per_op_cache,
        &per_op_state,
        &resident_cache,
        &resident_state,
    );
    let per_op_tokens = gpu_per_op
        .generate_greedy_timed_from_prompt_state_with_options(
            crate::CausalDecoderPromptState::new(per_op_cache, per_op_state),
            std::time::Duration::ZERO,
            4,
            &options,
        )
        .expect("invariant: per-op GPU greedy valid")
        .tokens;
    let resident_tokens = gpu_resident
        .generate_greedy_timed_from_prompt_state_with_options(
            crate::CausalDecoderPromptState::new(resident_cache, resident_state),
            std::time::Duration::ZERO,
            4,
            &options,
        )
        .expect("invariant: resident GPU greedy valid")
        .tokens;
    assert_eq!(per_op_tokens, cpu_tokens);
    assert_eq!(resident_tokens, cpu_tokens, "{diagnostics}");
    assert_eq!(resident_tokens, per_op_tokens, "{diagnostics}");
}

#[cfg(gpu_metal)]
fn compare_prefill_paths(
    decoder: &crate::CausalDecoder,
    per_op_cache: &crate::CausalDecoderCache,
    per_op_state: &crate::Tensor,
    resident_cache: &crate::CausalDecoderCache,
    resident_state: &crate::Tensor,
) -> String {
    let mut first_gross = None;
    let mut largest = (0_usize, "none", 0.0_f32);
    for layer in 0..per_op_cache.layer_count() {
        let Some((per_key, per_value, per_dim)) = per_op_cache.layer_kv_for_test(layer) else {
            continue;
        };
        let Some((resident_key, resident_value, resident_dim)) =
            resident_cache.layer_kv_for_test(layer)
        else {
            continue;
        };
        if per_dim != resident_dim
            || per_key.len() != resident_key.len()
            || per_value.len() != resident_value.len()
        {
            return format!(
                "prefill A/B KV shape mismatch at layer {layer}: per-op dim={per_dim:?} K={} V={}, resident dim={resident_dim:?} K={} V={}",
                per_key.len(),
                per_value.len(),
                resident_key.len(),
                resident_value.len()
            );
        }
        let k_delta = max_abs_delta(&per_key, &resident_key);
        let v_delta = max_abs_delta(&per_value, &resident_value);
        for (kind, delta) in [("K", k_delta), ("V", v_delta)] {
            if delta > largest.2 {
                largest = (layer, kind, delta);
            }
            if first_gross.is_none() && delta > 1.0e-2 {
                first_gross = Some((layer, kind, delta));
            }
        }
    }
    let state_delta = max_abs_delta(per_op_state.data(), resident_state.data());
    assert!(
        first_gross.is_none(),
        "prefill A/B: gross KV divergence {first_gross:?}; max KV=layer {} {} {}",
        largest.0,
        largest.1,
        largest.2
    );
    let logits = decoder
        .logits_from_final_state(per_op_state)
        .and_then(|per_op| {
            decoder
                .logits_from_final_state(resident_state)
                .map(|resident| max_abs_delta(per_op.data(), resident.data()))
        })
        .map_or_else(|error| format!("error={error}"), |delta| delta.to_string());
    format!(
        "prefill A/B first gross divergence={first_gross:?}; max KV=layer {} {} {}; final_state max={state_delta}; logits max={logits}",
        largest.0, largest.1, largest.2
    )
}

#[cfg(gpu_metal)]
fn max_abs_delta(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
#[ignore = "requires the local HF snapshot gemma-4-26b-a4b-it-4bit"]
#[cfg(gpu_metal)]
fn gemma4_resident_prefill_tokens_match_per_op() {
    let Some(model_dir) = real_gemma4_snapshot() else {
        eprintln!("real Gemma 4 snapshot absent, test skipped cleanly");
        return;
    };
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: Gemma 4 assets readable");
    let decoder = load_causal_decoder(&assets)
        .expect("invariant: real Gemma 4 loadable")
        .with_metal_runtime()
        .expect("invariant: Metal runtime available");
    let prompt = render_gemma4_chat(
        &[ChatTemplateMessage::new(
            "user",
            "Explique en français, en deux phrases, pourquoi le ciel est bleu.",
        )],
        true,
        false,
    );
    let prompt_ids = assets
        .encode_prompt(&prompt)
        .expect("invariant: Gemma 4 prompt encodable")
        .into_iter()
        .map(|id| usize::try_from(id).expect("invariant: tokenizer id representable"))
        .collect::<Vec<_>>();
    // Decision of 2026-11-14: long prefills are qualified by KL,
    // but this short check keeps its strict identity assertion and its
    // historical budget of 32 generated tokens. The chat envelope counts too.
    assert!(prompt_ids.len() < 64);
    let options = GenerationOptions {
        stop_token_ids: assets.stop_token_ids(),
        ..GenerationOptions::default()
    };
    let per_op = {
        let _flag = crate::runtime_flags::override_prefill_resident_gemma4_for_test(false);
        decoder
            .generate_greedy_timed_with_options(&prompt_ids, 32, &options)
            .expect("invariant: Gemma 4 per-op generation valid")
            .tokens
    };
    let resident = {
        let _flag = crate::runtime_flags::override_prefill_resident_gemma4_for_test(true);
        let (cache, state) = decoder
            .prefill_cache_state_metal_resident_for_test(&prompt_ids)
            .expect("invariant: Gemma 4 resident gate queryable")
            .expect("invariant: the real Gemma 4 gate reaches the resident prefill");
        decoder
            .generate_greedy_timed_from_prompt_state_with_options(
                crate::CausalDecoderPromptState::new(cache, state),
                std::time::Duration::ZERO,
                32,
                &options,
            )
            .expect("invariant: Gemma 4 resident generation valid")
            .tokens
    };
    let first_div = per_op
        .iter()
        .zip(&resident)
        .position(|(left, right)| left != right);
    eprintln!(
        "TOKENS prompt={} per_op.len={} resident.len={} first_div={first_div:?}",
        prompt_ids.len(),
        per_op.len(),
        resident.len()
    );
    assert_eq!(
        per_op, resident,
        "the Gemma 4 resident prefill tokens must equal the per-op path"
    );
}

#[test]
#[ignore = "requires the local HF snapshot gemma-4-26b-a4b-it-4bit"]
fn generates_coherent_french_gemma4_moe() {
    let Some(model_dir) = real_gemma4_snapshot() else {
        eprintln!("real Gemma 4 snapshot absent, test skipped cleanly");
        return;
    };
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: Gemma 4 assets readable");
    let contract =
        verify_decoder_contract(&assets).expect("invariant: real Gemma 4 contract valid");
    assert_eq!(contract.shard_count, 3);
    assert!(contract.required_specs > 0);
    assert!(contract.present_specs >= contract.required_specs);

    let decoder = load_causal_decoder(&assets).expect("invariant: real Gemma 4 loadable");
    let prompt = render_gemma4_chat(
        &[ChatTemplateMessage::new(
            "user",
            "Explique en français, en deux phrases, pourquoi le ciel est bleu.",
        )],
        true,
        false,
    );
    let prompt_ids = assets
        .encode_prompt(&prompt)
        .expect("invariant: Gemma 4 prompt encodable")
        .into_iter()
        .map(|id| usize::try_from(id).expect("invariant: tokenizer id representable"))
        .collect::<Vec<_>>();
    let options = GenerationOptions {
        stop_token_ids: assets.stop_token_ids(),
        ..GenerationOptions::default()
    };
    // NOTE: 80 tokens let the sentence reach "bleu". With the corrected proportional
    // RoPE, Gemma 4 elaborates on scattering before concluding.
    let output = decoder
        .generate_greedy_timed_with_options(&prompt_ids, 80, &options)
        .expect("invariant: real Gemma 4 generation valid");
    let tokens = output
        .tokens
        .into_iter()
        .map(|id| u32::try_from(id).expect("invariant: generated id representable"))
        .collect::<Vec<_>>();
    let text = assets
        .decode_tokens(&tokens, true)
        .expect("invariant: Gemma 4 output decodable");
    println!("gemma4_output={}", text.trim());
    let normalized = text.to_lowercase();
    assert!(
        normalized.contains("bleu")
            && ["lumière", "diffus", "rayleigh"]
                .iter()
                .any(|keyword| normalized.contains(keyword)),
        "the answer must explain the blue sky by light or its scattering: {text:?}"
    );
    assert!(!text.contains('\u{FFFD}'));
}

#[test]
#[ignore = "requires a local HF gemma4_unified coder snapshot"]
fn generates_if_present_gemma4_unified_dense() {
    let Some(model_dir) = real_gemma4_unified_snapshot() else {
        eprintln!("Gemma 4 unified coder snapshot absent, test skipped cleanly");
        return;
    };
    let assets =
        ModelAssets::load_local(&model_dir).expect("invariant: Gemma 4 unified assets readable");
    assert!(assets.config.is_gemma4());
    assert!(!assets.config.enable_moe_block);
    let contract =
        verify_decoder_contract(&assets).expect("invariant: Gemma 4 unified contract valid");
    assert!(contract.required_specs > 0);
    assert!(contract.present_specs >= contract.required_specs);

    let decoder = load_causal_decoder(&assets).expect("invariant: Gemma 4 unified loadable");
    let prompt = render_gemma4_chat(
        &[ChatTemplateMessage::new(
            "user",
            "Réponds en français en une phrase courte.",
        )],
        true,
        false,
    );
    let prompt_ids = assets
        .encode_prompt(&prompt)
        .expect("invariant: Gemma 4 unified prompt encodable")
        .into_iter()
        .map(|id| usize::try_from(id).expect("invariant: tokenizer id representable"))
        .collect::<Vec<_>>();
    let options = GenerationOptions {
        stop_token_ids: assets.stop_token_ids(),
        ..GenerationOptions::default()
    };
    let output = decoder
        .generate_greedy_timed_with_options(&prompt_ids, 16, &options)
        .expect("invariant: Gemma 4 unified generation valid");
    assert!(!output.tokens.is_empty());
}

fn catalog_for(path: &Path) -> WeightCatalog {
    WeightCatalog::from_shards(&[path.to_path_buf()]).expect("invariant: catalog loadable")
}

fn assert_all_decoder_keys_mapped(config: &ModelConfig, catalog: &WeightCatalog) {
    let prefixes = QwenPrefixes::detect(catalog);
    let specs = decoder_specs(config, &prefixes, catalog);
    let sources = specs
        .iter()
        .map(|spec| spec.source.as_str())
        .collect::<HashSet<_>>();
    for key in catalog.keys() {
        // NOTE: the affine .scales/.biases sidecars are consumed indirectly by
        // the loader through their sibling .weight (see quantized_tensor_from_entry), so they
        // do not appear as a spec source but are still mapped.
        if let Some(base) = key
            .strip_suffix(".scales")
            .or_else(|| key.strip_suffix(".biases"))
        {
            let weight_key = format!("{base}.weight");
            assert!(
                sources.contains(weight_key.as_str()),
                "orphan quantized sidecar: {key}"
            );
            continue;
        }
        assert!(sources.contains(key.as_str()), "unmapped key: {key}");
    }
}

/// Returns the local HF hub configured like the production resolver.
fn hf_hub() -> Option<PathBuf> {
    crate::hf_resolve::hf_cache_dir_from_env()
}

fn real_gemma4_snapshot() -> Option<PathBuf> {
    let snapshot = hf_hub()
        .map(|hub| {
            hub.join(
                "models--mlx-community--gemma-4-26b-a4b-it-4bit/snapshots/efbeee6e582ebfd06abc9d65e90839c4b5d2116b",
            )
        })
        .filter(|path| path.is_dir());
    crate::test_support::require_real_model(snapshot, "snapshot Gemma 4 MoE")
}

fn real_gemma4_unified_snapshot() -> Option<PathBuf> {
    let snapshot = hf_hub().and_then(|hub| {
        [
            "models--mlx-community--gemma-4-12b-coder-fable5-composer2.5-8bit/snapshots",
            "models--mlx-community--gemma-4-12b-coder-fable5-composer2.5-4bit/snapshots",
        ]
        .into_iter()
        .find_map(|relative| first_snapshot_dir(&hub.join(relative)))
    });
    crate::test_support::require_real_model(snapshot, "snapshot Gemma 4 unified")
}

fn first_snapshot_dir(path: &Path) -> Option<PathBuf> {
    let mut dirs = std::fs::read_dir(path)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_dir())
        .collect::<Vec<_>>();
    dirs.sort();
    dirs.into_iter().next()
}

#[test]
#[cfg(feature = "devtools")]
fn gemma4_layer_dump_is_passive_complete_and_preserves_residual_boundaries(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    // Synthetic weights only; no Metal executor, even with --all-features.
    let tmp = tempfile::NamedTempFile::new()?;
    write_gemma4_moe_safetensors(tmp.path());
    let config = gemma4_moe_config();
    let model = load_causal_decoder_from_shards(
        &config,
        &[tmp.path().to_path_buf()],
        &catalog_for(tmp.path()),
    )?;
    let prompt = [0, 1, 2];
    let (_, expected) = model.prefill_cache_uncached(&prompt)?;
    let root = tempfile::tempdir()?;
    let directory = root.path().join("capture");
    let actual = model.dump_gemma4_layers(&prompt, &directory)?;
    assert_eq!(actual, expected, "the capture changes no computation");
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("index.json"))?)?;
    assert_eq!(index["prompt_ids"], serde_json::json!(prompt));
    assert_eq!(index["backend"], "cpu-f32");
    let entries = index["entries"].as_array().ok_or("entries absent")?;
    assert_eq!(entries.len(), 2 * 19 + 3);
    let read = |name: &str| -> std::result::Result<Vec<f32>, Box<dyn std::error::Error>> {
        let bytes = std::fs::read(directory.join(format!("{name}.f32")))?;
        assert_eq!(bytes.len() % 4, 0);
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    };
    assert_eq!(read("logits")?, expected.data());
    let scale = crate::CausalDecoderConfig::from(&config)
        .embed_scale
        .ok_or("scale missing")?;
    let scaled: Vec<_> = EMBED_VALUES.iter().map(|v| v * scale).collect();
    assert_eq!(read("embeddings")?, scaled);
    assert_eq!(read("layers.000.input")?, scaled);
    for entry in entries {
        let shape = entry["shape"].as_array().ok_or("shape absent")?;
        let rows = shape[0].as_u64().ok_or("rows absent")?;
        let cols = shape[1].as_u64().ok_or("cols absent")?;
        let file = entry["file"].as_str().ok_or("file absent")?;
        assert_eq!(
            std::fs::metadata(directory.join(file))?.len(),
            rows * cols * 4
        );
        assert_eq!(
            rows,
            if matches!(entry["point"].as_str(), Some("logits" | "final_norm")) {
                1
            } else {
                prompt.len() as u64
            }
        );
    }
    for layer in 0..config.num_hidden_layers {
        let prefix = format!("layers.{layer:03}");
        for (a, b, out) in [
            ("input", "attention_out", "post_attention_residual"),
            ("dense_out", "moe_out", "ffn_sum"),
            ("post_attention_residual", "ffn_out", "pre_scalar"),
        ] {
            let sum: Vec<_> = read(&format!("{prefix}.{a}"))?
                .iter()
                .zip(read(&format!("{prefix}.{b}"))?)
                .map(|(a, b)| a + b)
                .collect();
            assert_eq!(read(&format!("{prefix}.{out}"))?, sum, "{prefix}.{out}");
        }
    }
    assert!(
        model.dump_gemma4_layers(&prompt, &directory).is_err(),
        "refuses overwriting"
    );
    // A failure must not leave an active capture in this thread.
    assert_eq!(
        model.dump_gemma4_layers(&prompt, &root.path().join("second"))?,
        expected
    );
    Ok(())
}
