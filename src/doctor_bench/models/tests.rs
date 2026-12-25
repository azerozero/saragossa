use super::super::{load_model_summary, CliResult};
use super::*;
use serde_json::json;

fn write_config(path: &Path, config: &Value) -> CliResult<()> {
    std::fs::write(path.join("config.json"), config.to_string())?;
    Ok(())
}

fn write_shard(path: &Path, key: &str) -> CliResult<()> {
    // Only the header is read by doctor, as in the engine's asset checks.
    let header = json!({(key): {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&0_f32.to_le_bytes());
    std::fs::write(path, bytes)?;
    Ok(())
}

fn write_tokenizer(path: &Path) -> CliResult<()> {
    tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default())
        .save(path.join("tokenizer.json"), false)
        .map_err(|error| crate::cli_error(error.to_string()))?;
    Ok(())
}

fn llm_config() -> Value {
    json!({"model_type": "qwen3", "hidden_size": 8, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 1,
        "intermediate_size": 16, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "vocab_size": 16, "max_position_embeddings": 32})
}

#[test]
fn roles_use_config_metadata_and_never_default_to_llm() {
    for (config, expected) in [
        (json!({"model_type":"qwen3"}), ModelRole::Llm),
        (
            json!({"architectures":["Qwen3ForCausalLM"]}),
            ModelRole::Llm,
        ),
        (json!({"model_type":"whisper"}), ModelRole::Whisper),
        (
            json!({"architectures":["WhisperForConditionalGeneration"]}),
            ModelRole::Whisper,
        ),
        (json!({"model_type":"qwen3_tts"}), ModelRole::Tts),
        (json!({"model_type":"bert"}), ModelRole::Embedder),
        (json!({"model_type":"voxtral"}), ModelRole::Unsupported),
        (json!({"model_type":"chatterbox"}), ModelRole::Unsupported),
        (
            json!({"architectures":["XLMRobertaModel"]}),
            ModelRole::Unsupported,
        ),
        (json!({}), ModelRole::Unsupported),
    ] {
        assert_eq!(
            ModelRole::detect("org/arbitrary-name@12345678", &config),
            expected
        );
    }
    assert_eq!(
        ModelRole::detect("org/whisper@12345678", &json!({"model_type":"voxtral"})),
        ModelRole::Unsupported
    );
}

#[test]
fn qwen4_inventory_follows_the_runtime_without_opening_weights() -> CliResult<()> {
    let temp = tempfile::tempdir()?;
    let path = temp.path();
    // Only named checks should parse these files.
    std::fs::write(path.join("tiktoken.model"), b"inventory only")?;
    std::fs::write(path.join("tokenizer_config.json"), b"{}")?;
    std::fs::write(path.join("model.safetensors"), b"inventory only")?;
    std::fs::write(
        path.join("model.safetensors.index.json"),
        r#"{"weight_map":{"weight":"model.safetensors"}}"#,
    )?;
    for model_type in ["qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"] {
        write_config(path, &json!({"model_type": model_type}))?;
        assert!(saragossa::qwen4_generation::is_model_dir(path)?);
        let summary = load_model_summary(path, ModelScope::Inventory)?;
        assert_eq!(summary.role.label(), "LLM");
        assert_eq!(summary.model_type, model_type);
        assert_eq!(summary.arch, "Qwen4 Flash-Next MoE");
        assert!(summary.warnings.is_empty(), "{:?}", summary.warnings);
        assert!(summary.validation_errors.is_empty());
    }

    let named = load_model_summary(path, ModelScope::Named)?;
    for label in ["Qwen4 config", "Qwen4 tokenizer", "safetensors catalog"] {
        assert!(named.validation_errors.iter().any(|e| e.starts_with(label)));
    }

    write_config(
        path,
        &json!({"model_type": "qwen4_unknown", "text_config": {"model_type": "qwen4_moe_text"}}),
    )?;
    assert!(!saragossa::qwen4_generation::is_model_dir(path)?);
    let summary = load_model_summary(path, ModelScope::Inventory)?;
    assert_eq!(summary.role, ModelRole::Unsupported);
    assert_eq!(summary.arch, "unknown");
    Ok(())
}

#[test]
fn inventory_names_include_repo_and_short_revision() {
    for revision in ["123456789abcdef", "fedcba987654321", "short"] {
        let path = PathBuf::from(format!("hub/models--org--repo/snapshots/{revision}"));
        let short: String = revision.chars().take(8).collect();
        assert_eq!(model_name(&path), format!("org/repo@{short}"));
    }
    assert_eq!(model_name(Path::new("models/local-model")), "local-model");
}

#[test]
fn disabled_role_validators_are_warnings() -> CliResult<()> {
    let temp = tempfile::tempdir()?;
    for (family, role) in [
        ("whisper", ModelRole::Whisper),
        ("qwen3_tts", ModelRole::Tts),
        ("bert", ModelRole::Embedder),
    ] {
        if role.is_supported() {
            continue;
        }
        write_config(temp.path(), &json!({"model_type":family}))?;
        let summary = load_model_summary(temp.path(), ModelScope::Named)?;
        assert!(summary.validation_errors.is_empty());
        assert!(summary
            .warnings
            .iter()
            .any(|warning| warning.contains("unsupported")));
    }
    Ok(())
}

#[test]
fn named_llm_checks_config_and_incomplete_downloads() -> CliResult<()> {
    let temp = tempfile::tempdir()?;
    write_config(temp.path(), &llm_config())?;
    write_tokenizer(temp.path())?;
    write_shard(
        &temp.path().join("model.safetensors"),
        "model.embed_tokens.weight",
    )?;
    let summary = load_model_summary(temp.path(), ModelScope::Named)?;
    assert_eq!(summary.role, ModelRole::Llm);
    assert!(
        summary.validation_errors.is_empty(),
        "{:?}",
        summary.validation_errors
    );

    std::fs::remove_file(temp.path().join("tokenizer.json"))?;
    let named = load_model_summary(temp.path(), ModelScope::Named)?;
    let inventory = load_model_summary(temp.path(), ModelScope::Inventory)?;
    assert!(named
        .validation_errors
        .iter()
        .any(|error| error.contains("tokenizer.json")));
    assert!(inventory.validation_errors.is_empty());
    assert!(inventory
        .warnings
        .iter()
        .any(|warning| warning.contains("tokenizer.json")));

    write_tokenizer(temp.path())?;
    let mut config = llm_config();
    config["num_key_value_heads"] = json!(0);
    write_config(temp.path(), &config)?;
    assert!(load_model_summary(temp.path(), ModelScope::Named)?
        .validation_errors
        .iter()
        .any(|error| error.starts_with("LLM config:")));
    assert!(load_model_summary(temp.path(), ModelScope::Inventory)?
        .validation_errors
        .is_empty());
    Ok(())
}

#[cfg(feature = "stt")]
#[test]
fn named_whisper_uses_whisper_config_without_llm_fields() -> CliResult<()> {
    let temp = tempfile::tempdir()?;
    let mut config = json!({"model_type":"whisper", "d_model": 8,
        "encoder_attention_heads":2, "encoder_layers":1,
        "decoder_attention_heads":2, "decoder_layers":1,
        "num_mel_bins":80, "max_target_positions":16, "vocab_size":32});
    write_config(temp.path(), &config)?;
    write_tokenizer(temp.path())?;
    write_shard(
        &temp.path().join("model.safetensors"),
        "model.encoder.conv1.weight",
    )?;
    let summary = load_model_summary(temp.path(), ModelScope::Named)?;
    assert_eq!(summary.role, ModelRole::Whisper);
    assert!(
        summary.validation_errors.is_empty(),
        "{:?}",
        summary.validation_errors
    );
    config["num_mel_bins"] = json!(7);
    write_config(temp.path(), &config)?;
    let summary = load_model_summary(temp.path(), ModelScope::Named)?;
    assert!(summary
        .validation_errors
        .iter()
        .any(|error| error.starts_with("Whisper config:")));
    assert!(summary
        .validation_errors
        .iter()
        .all(|error| !error.contains("num_key_value_heads")));
    Ok(())
}

#[cfg(feature = "stt")]
#[test]
fn whisper_requires_a_runtime_weights_filename() -> CliResult<()> {
    let temp = tempfile::tempdir()?;
    write_config(
        temp.path(),
        &json!({"model_type":"whisper", "d_model": 8,
            "encoder_attention_heads":2, "encoder_layers":1,
            "decoder_attention_heads":2, "decoder_layers":1,
            "num_mel_bins":80, "max_target_positions":16, "vocab_size":32}),
    )?;
    write_tokenizer(temp.path())?;
    let backup = temp.path().join("backup.safetensors");
    write_shard(&backup, "model.encoder.conv1.weight")?;
    for scope in [ModelScope::Named, ModelScope::Inventory] {
        let summary = load_model_summary(temp.path(), scope)?;
        let issues = if scope == ModelScope::Named {
            &summary.validation_errors
        } else {
            assert!(summary.validation_errors.is_empty());
            &summary.warnings
        };
        assert_eq!(issues.len(), 1, "{issues:?}");
        assert!(issues[0].starts_with("Whisper weights:"));
        assert!(issues[0].contains("model.safetensors or weights.safetensors"));
    }
    for filename in ["model.safetensors", "weights.safetensors"] {
        let weights = temp.path().join(filename);
        std::fs::rename(&backup, &weights)?;
        let summary = load_model_summary(temp.path(), ModelScope::Named)?;
        assert!(
            summary.validation_errors.is_empty(),
            "{:?}",
            summary.validation_errors
        );
        std::fs::rename(&weights, &backup)?;
    }
    Ok(())
}

#[cfg(feature = "embed")]
#[test]
fn named_embedder_uses_bert_config_without_llm_fields() -> CliResult<()> {
    let temp = tempfile::tempdir()?;
    let mut config = json!({"model_type":"bert", "hidden_size":384,
        "num_hidden_layers":1, "num_attention_heads":12});
    write_config(temp.path(), &config)?;
    write_tokenizer(temp.path())?;
    write_shard(
        &temp.path().join("model.safetensors"),
        "embeddings.word_embeddings.weight",
    )?;
    let summary = load_model_summary(temp.path(), ModelScope::Named)?;
    assert_eq!(summary.role, ModelRole::Embedder);
    assert!(
        summary.validation_errors.is_empty(),
        "{:?}",
        summary.validation_errors
    );
    for (field, value) in [
        ("hidden_size", 128),
        ("num_hidden_layers", 0),
        ("num_attention_heads", 0),
    ] {
        let previous = config[field].clone();
        config[field] = json!(value);
        write_config(temp.path(), &config)?;
        assert!(load_model_summary(temp.path(), ModelScope::Named)?
            .validation_errors
            .iter()
            .any(|error| error.starts_with("embedder config:")));
        config[field] = previous;
    }
    Ok(())
}

#[cfg(feature = "tts")]
#[test]
fn named_tts_uses_talker_and_codec_contract_without_llm_config() -> CliResult<()> {
    let temp = tempfile::tempdir()?;
    let speech = temp.path().join("speech_tokenizer");
    std::fs::create_dir(&speech)?;
    let predictor = json!({"head_dim":64, "hidden_size":64, "intermediate_size":128,
        "num_attention_heads":1, "num_key_value_heads":1, "num_hidden_layers":1,
        "num_code_groups":16, "rms_norm_eps":1e-6, "rope_theta":10000.0, "vocab_size":3072});
    let mut talker = predictor.clone();
    talker["text_vocab_size"] = json!(151936);
    talker["text_hidden_size"] = json!(64);
    talker["rope_scaling"] = json!({"mrope_section":[16,24,24]});
    talker["code_predictor_config"] = predictor;
    for (index, key) in [
        "codec_bos_id",
        "codec_eos_token_id",
        "codec_pad_id",
        "codec_think_id",
        "codec_nothink_id",
        "codec_think_bos_id",
        "codec_think_eos_id",
    ]
    .iter()
    .enumerate()
    {
        talker[*key] = json!(index);
    }
    let mut config = json!({"model_type":"qwen3_tts", "talker_config":talker,
        "quantization":{"group_size":64,"bits":6}, "tts_bos_token_id":10,
        "tts_eos_token_id":11, "tts_pad_token_id":12});
    write_config(temp.path(), &config)?;
    write_config(
        &speech,
        &json!({"decode_upsample_rate":1920, "output_sample_rate":24000,
        "encoder_valid_num_quantizers":16, "decoder_config":{
            "latent_dim":64, "codebook_dim":8, "codebook_size":16, "decoder_dim":64,
            "hidden_size":64, "intermediate_size":128, "head_dim":64,
            "num_attention_heads":1, "num_key_value_heads":1, "num_hidden_layers":1,
            "num_quantizers":16, "num_semantic_quantizers":1, "rms_norm_eps":1e-6,
            "rope_theta":10000.0, "layer_scale_initial_scale":0.01,
            "upsample_rates":[8,5,4,3], "upsampling_ratios":[8,6,5,4]}}),
    )?;
    std::fs::write(temp.path().join("vocab.json"), b"{}")?;
    std::fs::write(temp.path().join("merges.txt"), b"#version: 0.2\n")?;
    write_shard(
        &temp.path().join("model.safetensors"),
        "talker.model.text_embedding.weight",
    )?;
    write_shard(
        &speech.join("model.safetensors"),
        "decoder.model.layers.0.weight",
    )?;
    let summary = load_model_summary(temp.path(), ModelScope::Named)?;
    assert_eq!(summary.role, ModelRole::Tts);
    assert!(
        summary.validation_errors.is_empty(),
        "{:?}",
        summary.validation_errors
    );
    config["talker_config"] = json!({});
    write_config(temp.path(), &config)?;
    assert!(load_model_summary(temp.path(), ModelScope::Named)?
        .validation_errors
        .iter()
        .any(|error| error.starts_with("TTS assets:")));
    std::fs::remove_file(speech.join("model.safetensors"))?;
    assert!(load_model_summary(temp.path(), ModelScope::Inventory)?
        .warnings
        .iter()
        .any(|warning| warning.contains("speech_tokenizer/model.safetensors")));
    Ok(())
}

#[test]
fn partial_sharded_download_is_reported_in_inventory() -> CliResult<()> {
    let temp = tempfile::tempdir()?;
    write_config(temp.path(), &llm_config())?;
    write_tokenizer(temp.path())?;
    write_shard(
        &temp.path().join("model-00001.safetensors"),
        "model.embed_tokens.weight",
    )?;
    std::fs::write(
        temp.path().join("model.safetensors.index.json"),
        json!({"weight_map":{
        "a":"model-00001.safetensors", "b":"model-00002.safetensors"}})
        .to_string(),
    )?;
    let inventory = load_model_summary(temp.path(), ModelScope::Inventory)?;
    assert!(inventory.validation_errors.is_empty());
    assert!(inventory
        .warnings
        .iter()
        .any(|warning| warning.contains("model-00002.safetensors")));
    assert!(load_model_summary(temp.path(), ModelScope::Named)?
        .validation_errors
        .iter()
        .any(|error| error.contains("model-00002.safetensors")));
    Ok(())
}

#[cfg(unix)]
#[test]
fn broken_cache_links_do_not_hide_other_inventory_entries() -> CliResult<()> {
    let temp = tempfile::tempdir()?;
    for revision in ["111111111111", "222222222222"] {
        let snapshot = temp
            .path()
            .join(format!("models--org--repo/snapshots/{revision}"));
        std::fs::create_dir_all(&snapshot)?;
        write_config(&snapshot, &llm_config())?;
        std::os::unix::fs::symlink("../../blobs/missing", snapshot.join("tokenizer.json"))?;
        std::os::unix::fs::symlink("../../blobs/missing", snapshot.join("model.safetensors"))?;
    }
    let mut checks = Vec::new();
    let snapshots = cached_snapshots(temp.path(), &mut checks);
    assert_eq!(snapshots.len(), 2);
    for snapshot in snapshots {
        let summary = load_model_summary(&snapshot, ModelScope::Inventory)?;
        assert!(summary.validation_errors.is_empty());
        assert!(summary
            .warnings
            .iter()
            .any(|warning| warning.contains("tokenizer.json")));
    }
    Ok(())
}
