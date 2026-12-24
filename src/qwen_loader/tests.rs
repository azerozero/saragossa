use super::test_fixtures::*;
use super::*;

use crate::{GenerationOptions, QuantConfig};
use safetensors::serialize;
use std::collections::HashMap;

#[cfg(feature = "devtools")]
fn check_layer_limit(
    mut config: ModelConfig,
    write: fn(&Path),
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    use crate::runtime_flags::with_dev_layer_limit;

    // Build an independent one-layer checkpoint and a two-layer version.
    // Gemma 4 already has two different attention geometries.
    let file = tempfile::NamedTempFile::new()?;
    write(file.path());
    let bytes = std::fs::read(file.path())?;
    let source = safetensors::SafeTensors::deserialize(&bytes)?;
    let first = source
        .iter()
        .filter(|(name, _)| !name.contains(".layers.1."));
    let second = source.iter().filter_map(|(name, tensor)| {
        if config.num_hidden_layers == 1 && name.contains(".layers.0.") {
            Some((name.replace(".layers.0.", ".layers.1."), tensor))
        } else if name.contains(".layers.1.") {
            Some((name.to_owned(), tensor))
        } else {
            None
        }
    });
    let tail = tempfile::NamedTempFile::new()?;
    std::fs::write(tail.path(), serialize(second, None)?)?;
    std::fs::write(file.path(), serialize(first, None)?)?;
    let shards = [file.path().to_path_buf(), tail.path().to_path_buf()];
    let load = |config: &ModelConfig, shards: &[PathBuf]| {
        load_causal_decoder_from_shards(config, shards, &WeightCatalog::from_shards(shards)?)
    };
    config.num_hidden_layers = 2;
    let limited = with_dev_layer_limit("1", || load(&config, &shards))?;
    let mut cache = limited.empty_cache();
    assert_eq!(cache.layer_count(), 1);
    assert_eq!(load(&config, &shards)?.empty_cache().layer_count(), 2);
    // The omitted layer must still pass the native header contract.
    let missing = with_dev_layer_limit("1", || load(&config, &shards[..1]));
    assert!(matches!(missing, Err(InferError::MissingWeight(_))));
    config.num_hidden_layers = 1;
    config.layer_types.truncate(1);
    let oracle = load(&config, &shards[..1])?;
    let mut expected = oracle.empty_cache();
    for token in [0, 1, 2, 1] {
        let actual = limited.next_logits_cached(&mut cache, token)?;
        let reference = oracle.next_logits_cached(&mut expected, token)?;
        assert!(actual.data().iter().all(|v| v.is_finite()));
        assert_eq!(
            bytemuck::cast_slice::<f32, u32>(actual.data()),
            bytemuck::cast_slice::<f32, u32>(reference.data())
        );
    }
    Ok(())
}

#[cfg(feature = "devtools")]
#[test]
fn layer_limit_reserves_only_retained_payloads(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    use crate::memory_guard::MemoryLimits;
    use crate::runtime_flags::with_dev_layer_limit;

    let file = tempfile::NamedTempFile::new()?;
    write_layered_safetensors(file.path(), 2);
    let shards = [file.path().to_path_buf()];
    let catalog = WeightCatalog::from_shards(&shards)?;
    let config = ModelConfig {
        num_hidden_layers: 2,
        ..test_config()
    };
    // Both layers share one shard with the embeddings, final norm and head.
    let bytes = std::fs::read(file.path())?;
    let retained = safetensors::SafeTensors::deserialize(&bytes)?
        .iter()
        .filter(|(name, _)| !name.starts_with("model.layers.1."))
        .map(|(_, tensor)| tensor.data().len() as u64)
        .sum::<u64>();
    let load = |cap| {
        let guard = MemoryGuard::from_limits(
            true,
            MemoryLimits {
                static_cap: Some(cap),
                host_memory: None,
                headroom_bytes: 0,
                metal_cap: None,
            },
            std::sync::Arc::new(|| Some(0)),
        );
        load_causal_decoder_from_shards_with_memory_guard(&config, &shards, &catalog, &guard)
    };
    assert!(matches!(load(retained), Err(InferError::MemoryGuard(error))
        if error.requested == bytes.len() as u64));
    with_dev_layer_limit("1", || -> Result<()> {
        assert!(
            matches!(load(retained - 1), Err(InferError::MemoryGuard(error))
            if error.requested == retained)
        );
        assert_eq!(load(retained)?.empty_cache().layer_count(), 1);
        Ok(())
    })?;
    Ok(())
}

#[cfg(feature = "devtools")]
#[test]
fn layer_limit_matches_physical_qwen_and_gemma_prefixes(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    use super::gemma4_test_fixtures::{gemma4_moe_config, write_gemma4_moe_safetensors};

    check_layer_limit(test_config(), write_safetensors_with_mlp)?;
    let moe = ModelConfig {
        model_type: "qwen3_5_moe".into(),
        num_experts: Some(2),
        num_experts_per_tok: Some(1),
        moe_intermediate_size: Some(2),
        shared_expert_intermediate_size: Some(2),
        ..test_config()
    };
    check_layer_limit(moe, write_moe_safetensors)?;
    check_layer_limit(gemma_test_config(), write_gemma_safetensors)?;
    check_layer_limit(gemma4_moe_config(), write_gemma4_moe_safetensors)
}

#[test]
fn prefill_context_limit_survives_decoder_config_resolution() -> Result<()> {
    for nested in [false, true] {
        for limit in [None, Some(262_144)] {
            let mut text = serde_json::json!({
                "hidden_size": 2,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "rms_norm_eps": 0.000001,
                "rope_theta": 10000.0,
                "vocab_size": 3
            });
            if let Some(limit) = limit {
                text["max_position_embeddings"] = limit.into();
            }
            let raw = if nested {
                serde_json::json!({"model_type": "qwen3_5", "text_config": text})
            } else {
                text
            };
            let raw: crate::RawModelConfig =
                serde_json::from_value(raw).expect("invariant: valid synthetic config");
            let model = raw.resolve()?;
            let decoder = crate::CausalDecoderConfig::from(&model);
            assert_eq!(model.max_position_embeddings, limit);
            assert_eq!(decoder.max_position_embeddings, limit);
        }
    }
    Ok(())
}

#[test]
fn accepts_affine_u2_quantization_config() {
    let quant = QuantConfig {
        group_size: Some(64),
        bits: Some(2),
        quant_method: Some("mx".to_string()),
        fmt: None,
        extra: HashMap::new(),
    };

    validate_affine_quantization(&quant).expect("invariant: affine u2 gs64 quantization supported");
}

#[test]
fn accepts_affine_u3_quantization_config() {
    let quant = QuantConfig {
        group_size: Some(64),
        bits: Some(3),
        quant_method: Some("mx".to_string()),
        fmt: None,
        extra: HashMap::new(),
    };

    validate_affine_quantization(&quant).expect("invariant: affine u3 gs64 quantization supported");
}

#[test]
fn accepts_affine_u5_global_quantization_config() -> Result<()> {
    let quant: QuantConfig = serde_json::from_str(r#"{"group_size":64,"bits":5,"mode":"affine"}"#)
        .expect("invariant: valid synthetic affine u5 config");
    validate_affine_quantization(&quant)?;
    assert_eq!(
        quant_params_for(&quant, "model.layers.0.self_attn.q_proj.weight")?,
        (64, 5)
    );
    Ok(())
}

#[test]
fn accepts_affine_u6_quantization_config() {
    // mlx-community/*-oQ6 : base bits=6, kernels fast_affine_qmv_u6 existants.
    let quant = QuantConfig {
        group_size: Some(64),
        bits: Some(6),
        quant_method: None,
        fmt: None,
        extra: HashMap::from([("mode".to_string(), serde_json::json!("affine"))]),
    };

    validate_affine_quantization(&quant).expect("invariant: affine u6 gs64 quantization supported");
}

#[test]
fn rejects_unknown_quantization_mode() {
    let quant = QuantConfig {
        group_size: Some(32),
        bits: Some(4),
        quant_method: None,
        fmt: None,
        extra: HashMap::from([("mode".to_string(), serde_json::json!("unknown"))]),
    };

    let err = validate_affine_quantization(&quant).expect_err("unknown mode refused");
    assert!(matches!(err, InferError::UnsupportedQuantization(_)));
}

#[test]
fn rejects_unknown_output_gate_type() {
    let mut config = test_config();
    config.full_attention_interval = Some(4);
    config.linear_num_key_heads = Some(1);
    config.linear_num_value_heads = Some(1);
    config.linear_key_head_dim = Some(4);
    config.linear_value_head_dim = Some(4);
    config.linear_conv_kernel_dim = Some(4);

    config.output_gate_type = Some("swish".to_string());
    validate_hybrid_config(&config).expect("invariant: swish = SiLU implemented");

    config.output_gate_type = Some("sigmoid".to_string());
    let err = validate_hybrid_config(&config).expect_err("sigmoid must be refused");
    assert!(
        err.to_string().contains("output_gate_type sigmoid"),
        "{err}"
    );
}

#[test]
fn loads_model_prefixed_qwen_weights() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(tmp.path(), "model.", "lm_head.", None);
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let model =
        load_qwen_causal_decoder_from_shards(&test_config(), &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: minimal Qwen model loadable");

    let logits = model
        .next_logits(&[0])
        .expect("invariant: minimal forward valid");
    assert_eq!(logits.shape(), &[1, 3]);
}

#[test]
fn loads_tied_model_substituting_embeddings_for_lm_head() {
    // Tied model (Llama-3.2, Qwen3-0.6B…): no lm_head.weight on disk.
    let tied = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_tied_safetensors(tied.path());
    let tied_catalog = WeightCatalog::from_shards(&[tied.path().to_path_buf()])
        .expect("invariant: tied catalog loadable");
    assert!(!tied_catalog.contains("lm_head.weight"));
    let tied_model = load_causal_decoder_from_shards(
        &tied_test_config(),
        &[tied.path().to_path_buf()],
        &tied_catalog,
    )
    .expect("invariant: tied model loadable via embeddings substitution");

    // Explicit equivalent: lm_head.weight == embed_tokens.weight, untied.
    let explicit = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_explicit_tied_equivalent(explicit.path());
    let explicit_catalog = WeightCatalog::from_shards(&[explicit.path().to_path_buf()])
        .expect("invariant: explicit catalog loadable");
    let explicit_model = load_causal_decoder_from_shards(
        &test_config(),
        &[explicit.path().to_path_buf()],
        &explicit_catalog,
    )
    .expect("invariant: explicit model loadable");

    // Byte-identical oracle: the tied head reproduces the explicit head.
    let tied_logits = tied_model
        .next_logits(&[0])
        .expect("invariant: tied forward valid");
    let explicit_logits = explicit_model
        .next_logits(&[0])
        .expect("invariant: explicit forward valid");
    assert_eq!(tied_logits.shape(), &[1, 3]);
    assert_eq!(tied_logits.data(), explicit_logits.data());
}

#[test]
fn tied_contract_reports_lm_head_present() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_tied_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");

    let contract = verify_decoder_contract_from_shards(
        &tied_test_config(),
        &[tmp.path().to_path_buf()],
        &catalog,
    )
    .expect("invariant: tied contract valid");

    // The tied head counts as present (substituted), without being required.
    assert_eq!(contract.present_specs, 8);
    assert_eq!(contract.required_specs, 7);
}

#[test]
fn untied_model_without_lm_head_is_rejected() {
    // Without tie_word_embeddings, a missing lm_head stays a hard error.
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_tied_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");

    let err =
        load_causal_decoder_from_shards(&test_config(), &[tmp.path().to_path_buf()], &catalog)
            .expect_err("invariant: missing lm_head rejected outside tying");
    assert!(matches!(err, InferError::MissingWeight(_)));
}

#[test]
fn loads_gemma_model_with_baked_norms() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_gemma_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let model = load_causal_decoder_from_shards(
        &gemma_test_config(),
        &[tmp.path().to_path_buf()],
        &catalog,
    )
    .expect("invariant: minimal Gemma model loadable");

    let logits = model
        .next_logits(&[0])
        .expect("invariant: Gemma forward valid");
    assert_eq!(logits.shape(), &[1, 3]);
    assert!(logits.data().iter().all(|value| value.is_finite()));
}

#[test]
fn gemma_requires_feedforward_norms() {
    // Without pre/post_feedforward_layernorm, the Gemma contract fails outright.
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors_with_mlp(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");

    let err = load_causal_decoder_from_shards(
        &gemma_test_config(),
        &[tmp.path().to_path_buf()],
        &catalog,
    )
    .expect_err("invariant: missing FFN norms rejected");
    assert!(matches!(err, InferError::MissingWeight(_)));
}

#[test]
fn rejects_gemma2_softcapping_config() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(tmp.path(), "model.", "lm_head.", None);
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = gemma_test_config();
    config.model_type = "gemma2".to_string();
    config.attn_logit_softcapping = Some(50.0);
    config.final_logit_softcapping = Some(30.0);

    let err = load_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
        .expect_err("invariant: Gemma 2 softcapping rejected");
    assert!(matches!(err, InferError::Config(_)));
    assert!(err.to_string().contains("softcapping"));
}

#[test]
fn rejects_unsupported_rope_scaling_type_for_gemma() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(tmp.path(), "model.", "lm_head.", None);
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = gemma_test_config();
    config.rope_scaling = Some(crate::RopeScalingConfig {
        rope_type: Some("yarn".to_string()),
        legacy_type: None,
        factor: Some(8.0),
        ..Default::default()
    });

    let err = load_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
        .expect_err("invariant: Gemma yarn rope_scaling rejected");
    assert!(matches!(err, InferError::Config(_)));
    assert!(err.to_string().contains("rope_scaling"));
}

#[test]
fn rejects_linear_rope_scaling_without_usable_factor() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(tmp.path(), "model.", "lm_head.", None);
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.rope_scaling = Some(crate::RopeScalingConfig {
        rope_type: Some("linear".to_string()),
        legacy_type: None,
        factor: Some(0.0),
        ..Default::default()
    });

    let err = load_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
        .expect_err("invariant: linear without factor rejected");
    assert!(matches!(err, InferError::Config(_)));
    assert!(err.to_string().contains("factor"));
}

fn load_with_rope_scaling(scaling: crate::RopeScalingConfig) -> Result<CausalDecoder> {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(tmp.path(), "model.", "lm_head.", None);
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.rope_scaling = Some(scaling);
    load_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
}

fn llama3_scaling() -> crate::RopeScalingConfig {
    crate::RopeScalingConfig {
        rope_type: Some("llama3".to_string()),
        factor: Some(32.0),
        low_freq_factor: Some(1.0),
        high_freq_factor: Some(4.0),
        original_max_position_embeddings: Some(8192),
        ..Default::default()
    }
}

#[test]
fn llama3_rope_scaling_reaches_the_decoder_config() {
    load_with_rope_scaling(llama3_scaling()).expect("invariant: llama3 accepted");
    let mut config = test_config();
    config.rope_scaling = Some(llama3_scaling());
    let decoder = crate::CausalDecoderConfig::from(&config);
    let llama3 = decoder
        .rope_llama3
        .expect("invariant: llama3 scaling passed through");
    assert_eq!(llama3.factor, 32.0);
    assert_eq!(llama3.original_max_position_embeddings, 8192.0);
    assert_eq!(decoder.rope_position_scale, None);
}

#[test]
fn rejects_unimplemented_or_invalid_rope_scaling() {
    for kind in ["yarn", "longrope", "dynamic", "mrope"] {
        let err = load_with_rope_scaling(crate::RopeScalingConfig {
            rope_type: Some(kind.to_string()),
            factor: Some(4.0),
            ..Default::default()
        })
        .expect_err("invariant: unimplemented type refused");
        assert!(err.to_string().contains("not supported"), "{kind}: {err}");
    }
    let invalid = [
        crate::RopeScalingConfig {
            factor: None,
            ..llama3_scaling()
        },
        crate::RopeScalingConfig {
            high_freq_factor: Some(1.0),
            ..llama3_scaling()
        },
        crate::RopeScalingConfig {
            original_max_position_embeddings: Some(0),
            ..llama3_scaling()
        },
        crate::RopeScalingConfig {
            legacy_type: Some("linear".to_string()),
            ..llama3_scaling()
        },
    ];
    for scaling in invalid {
        let err = load_with_rope_scaling(scaling).expect_err("invariant: invalid llama3 refused");
        assert!(err.to_string().contains("rope_scaling"), "{err}");
    }
}

#[test]
fn rejects_declared_bias_without_tensors() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(tmp.path(), "model.", "lm_head.", None);
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    for field in ["attention_bias", "mlp_bias"] {
        let mut config = test_config();
        config.attention_bias = field == "attention_bias";
        config.mlp_bias = field == "mlp_bias";
        let err = load_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect_err("invariant: declared but missing bias refused");
        assert!(err.to_string().contains(field), "{err}");
    }
}

#[test]
fn bake_gemma_norm_offset_targets_norm_weights_only() {
    let dense = |values: &[f32]| {
        DecoderTensor::Dense(
            Tensor::from_vec(vec![values.len()], values.to_vec()).expect("invariant: valid tensor"),
        )
    };
    let data = |tensors: &HashMap<String, DecoderTensor>, key: &str| -> Vec<f32> {
        match tensors.get(key) {
            Some(DecoderTensor::Dense(tensor)) => tensor.data().to_vec(),
            other => panic!("invariant: dense tensor expected for {key}, got {other:?}"),
        }
    };
    let mut tensors = HashMap::from([
        ("norm.weight".to_string(), dense(&[0.5, -0.25])),
        (
            "layers.0.input_layernorm.weight".to_string(),
            dense(&[0.0, 0.0]),
        ),
        (
            "layers.0.self_attn.q_norm.weight".to_string(),
            dense(&[1.0, 1.0]),
        ),
        (
            "layers.0.pre_feedforward_layernorm.weight".to_string(),
            dense(&[-1.0, 2.0]),
        ),
        ("lm_head.weight".to_string(), dense(&[3.0, 4.0])),
        (
            "layers.0.mlp.gate_proj.weight".to_string(),
            dense(&[5.0, 6.0]),
        ),
    ]);

    bake_gemma_norm_offset(&gemma_test_config(), &mut tensors);
    assert_eq!(data(&tensors, "norm.weight"), vec![1.5, 0.75]);
    assert_eq!(
        data(&tensors, "layers.0.input_layernorm.weight"),
        vec![1.0, 1.0]
    );
    assert_eq!(
        data(&tensors, "layers.0.self_attn.q_norm.weight"),
        vec![2.0, 2.0]
    );
    assert_eq!(
        data(&tensors, "layers.0.pre_feedforward_layernorm.weight"),
        vec![0.0, 3.0]
    );
    assert_eq!(data(&tensors, "lm_head.weight"), vec![3.0, 4.0]);
    assert_eq!(
        data(&tensors, "layers.0.mlp.gate_proj.weight"),
        vec![5.0, 6.0]
    );

    // Gemma 4 stores direct RMSNorm scales: no historical offset.
    let mut gemma4 = HashMap::from([("norm.weight".to_string(), dense(&[1.0, 0.5]))]);
    let mut gemma4_config = gemma_test_config();
    gemma4_config.model_type = "gemma4".to_string();
    bake_gemma_norm_offset(&gemma4_config, &mut gemma4);
    assert_eq!(data(&gemma4, "norm.weight"), vec![1.0, 0.5]);

    // Outside Gemma: no offset, byte-identical.
    let mut untouched = HashMap::from([("norm.weight".to_string(), dense(&[0.5, -0.25]))]);
    bake_gemma_norm_offset(&test_config(), &mut untouched);
    assert_eq!(data(&untouched, "norm.weight"), vec![0.5, -0.25]);
}

#[test]
fn verifies_qwen_contract_from_headers() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(tmp.path(), "model.", "lm_head.", None);
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");

    let contract = verify_qwen_decoder_contract_from_shards(
        &test_config(),
        &[tmp.path().to_path_buf()],
        &catalog,
    )
    .expect("invariant: minimal Qwen contract valid");

    assert_eq!(contract.shard_count, 1);
    assert_eq!(contract.required_specs, 8);
    assert_eq!(contract.present_specs, 8);
    assert!(contract.optional_specs > 0);
}

#[test]
fn contract_rejects_bad_header_shape() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(
        tmp.path(),
        "model.",
        "lm_head.",
        Some((
            "model.layers.0.self_attn.q_proj.weight",
            TensorFixture::ones(vec![1, 2]),
        )),
    );
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");

    let err = verify_qwen_decoder_contract_from_shards(
        &test_config(),
        &[tmp.path().to_path_buf()],
        &catalog,
    )
    .expect_err("invariant: invalid q_proj shape rejected");

    assert!(matches!(err, InferError::Dimension(_)));
}

#[test]
fn loads_language_model_prefixed_qwen_weights() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(
        tmp.path(),
        "language_model.model.",
        "language_model.lm_head.",
        None,
    );
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let model =
        load_qwen_causal_decoder_from_shards(&test_config(), &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: language_model variant loadable");

    let generated = model
        .generate_greedy(&[0], 1)
        .expect("invariant: minimal generation valid");
    assert_eq!(generated.len(), 1);
}

#[test]
fn loads_grouped_query_attention_shapes() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_gqa_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.hidden_size = 4;
    config.num_attention_heads = 2;
    config.num_key_value_heads = 1;
    config.head_dim = Some(2);

    let model =
        load_qwen_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: GQA supported when the shapes match");
    let logits = model
        .next_logits(&[0, 1])
        .expect("invariant: GQA forward valid");

    assert_eq!(logits.shape(), &[1, 3]);
    assert!(logits.data().iter().all(|value| value.is_finite()));
}

#[test]
fn loads_partial_rope_when_rotary_dims_are_even() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_head4_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.hidden_size = 4;
    config.num_attention_heads = 1;
    config.num_key_value_heads = 1;
    config.head_dim = Some(4);
    config.partial_rotary_factor = Some(0.5);

    let model =
        load_qwen_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: even partial RoPE supported");
    let logits = model
        .next_logits(&[0, 1])
        .expect("invariant: partial RoPE forward valid");

    assert_eq!(logits.shape(), &[1, 3]);
    assert!(logits.data().iter().all(|value| value.is_finite()));
}

#[test]
fn loads_qk_norm_when_present() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_qk_norm_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");

    let model =
        load_qwen_causal_decoder_from_shards(&test_config(), &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: q_norm/k_norm loadable");
    let logits = model
        .next_logits(&[0, 1])
        .expect("invariant: q_norm/k_norm forward valid");

    assert_eq!(logits.shape(), &[1, 3]);
    assert!(logits.data().iter().all(|value| value.is_finite()));
}

#[test]
fn rejects_partial_qk_norm() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    let mut tensors = base_tensors("model.", "lm_head.");
    tensors.push((
        "model.layers.0.self_attn.q_norm.weight".to_string(),
        TensorFixture::ones(vec![2]),
    ));
    let buffer = serialize(tensors, None).expect("invariant: safetensors serializable");
    std::fs::write(tmp.path(), buffer).expect("invariant: safetensors write");
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");

    let err =
        load_qwen_causal_decoder_from_shards(&test_config(), &[tmp.path().to_path_buf()], &catalog)
            .expect_err("invariant: partial q_norm/k_norm rejected");
    assert!(matches!(err, InferError::Config(_)));
}

#[test]
fn loads_dense_qwen_mlp_when_present() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors_with_mlp(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");

    let model =
        load_qwen_causal_decoder_from_shards(&test_config(), &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: dense MLP loadable");
    let logits = model
        .next_logits(&[0])
        .expect("invariant: MLP forward valid");

    assert_eq!(logits.shape(), &[1, 3]);
    assert!(logits.data().iter().all(|value| value.is_finite()));
}

#[test]
fn loads_dense_qwen_layer_counts() {
    for layer_count in [1_usize, 2, 3, 4, 5, 6] {
        let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
        write_layered_safetensors(tmp.path(), layer_count);
        let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
            .expect("invariant: catalog loadable");
        let mut config = test_config();
        config.num_hidden_layers = layer_count;

        let model =
            load_qwen_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
                .expect("invariant: multi-layer dense model loadable");
        let logits = model
            .next_logits(&[0, 1])
            .expect("invariant: multi-layer forward valid");

        assert_eq!(logits.shape(), &[1, 3]);
        assert!(logits.data().iter().all(|value| value.is_finite()));
    }
}

#[test]
fn loader_cached_greedy_matches_full_sequence_for_layered_shards() {
    for layer_count in [1_usize, 2, 3, 4, 5, 6] {
        let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
        write_layered_safetensors(tmp.path(), layer_count);
        let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
            .expect("invariant: catalog loadable");
        let mut config = test_config();
        config.num_hidden_layers = layer_count;
        let model =
            load_qwen_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
                .expect("invariant: sharded multi-layer model loadable");

        let full = model
            .generate_greedy_full_with_options(&[0, 1], 4, &GenerationOptions::default())
            .expect("invariant: sharded full greedy valid");
        let cached = model
            .generate_greedy_cached_with_options(&[0, 1], 4, &GenerationOptions::default())
            .expect("invariant: sharded cached greedy valid");

        assert_eq!(cached, full, "layer_count={layer_count}");
    }
}

#[test]
fn rejects_extra_layer_weights() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(
        tmp.path(),
        "model.",
        "lm_head.",
        Some((
            "model.layers.1.input_layernorm.weight",
            TensorFixture::ones(vec![2]),
        )),
    );
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");

    let err =
        load_qwen_causal_decoder_from_shards(&test_config(), &[tmp.path().to_path_buf()], &catalog)
            .expect_err("invariant: layer 1 weight rejected");
    assert!(matches!(err, InferError::Config(_)));
}

#[test]
fn loads_dense_weights_even_when_quant_config_is_present() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(tmp.path(), "model.", "lm_head.", None);
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.quantization = Some(QuantConfig {
        group_size: Some(64),
        bits: Some(4),
        quant_method: Some("mx".to_string()),
        fmt: None,
        extra: HashMap::new(),
    });

    let model =
        load_qwen_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: dense weights compatible with quantized config");
    let logits = model
        .next_logits(&[0])
        .expect("invariant: dense forward with quant config valid");
    assert_eq!(logits.shape(), &[1, 3]);
}

#[test]
fn loads_affine_quantized_linear_weight_compactly() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_quantized_q_proj_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.hidden_size = 4;
    config.num_attention_heads = 1;
    config.num_key_value_heads = 1;
    config.head_dim = Some(4);
    config.quantization = Some(QuantConfig {
        group_size: Some(4),
        bits: Some(8),
        quant_method: Some("mx".to_string()),
        fmt: None,
        extra: HashMap::new(),
    });

    let prefixes = QwenPrefixes::detect(&catalog);
    let tensors = load_decoder_tensors(&config, &[tmp.path().to_path_buf()], &catalog, &prefixes)
        .expect("invariant: quantized affine weight loadable");
    assert!(matches!(
        tensors.get("layers.0.self_attn.q_proj.weight"),
        Some(DecoderTensor::LinearWeight(LinearWeight::AffineQuantized(
            _
        )))
    ));

    let model =
        load_qwen_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: compact quantized affine weight");
    let logits = model
        .next_logits(&[0, 1])
        .expect("invariant: compact affine quant forward valid");

    assert_eq!(logits.shape(), &[1, 3]);
    assert!(logits.data().iter().all(|value| value.is_finite()));
}

#[test]
fn verifies_affine_quantized_contract_compactly() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_quantized_q_proj_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.hidden_size = 4;
    config.num_attention_heads = 1;
    config.num_key_value_heads = 1;
    config.head_dim = Some(4);
    config.quantization = Some(QuantConfig {
        group_size: Some(4),
        bits: Some(8),
        quant_method: Some("mx".to_string()),
        fmt: None,
        extra: HashMap::new(),
    });

    let contract =
        verify_qwen_decoder_contract_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: compact quantized contract valid");

    assert!(contract.required_specs >= 8);
    assert!(contract.present_specs >= contract.required_specs);
}

#[test]
fn verifies_per_tensor_quantization_override() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_quantized_q_proj_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.hidden_size = 4;
    config.num_attention_heads = 1;
    config.num_key_value_heads = 1;
    config.head_dim = Some(4);
    config.quantization = Some(QuantConfig {
        group_size: Some(4),
        bits: Some(4),
        quant_method: Some("mx".to_string()),
        fmt: None,
        extra: HashMap::from([(
            "model.layers.0.self_attn.q_proj".to_string(),
            serde_json::json!({"bits": 8, "group_size": 4}),
        )]),
    });

    verify_qwen_decoder_contract_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
        .expect("invariant: per-tensor quantization override applied");
}

#[test]
fn loads_quantized_companions_from_other_shard() {
    let dir = tempfile::tempdir().expect("invariant: tempdir");
    let weights = dir.path().join("weights.safetensors");
    let companions = dir.path().join("companions.safetensors");
    write_quantized_q_proj_split_safetensors(&weights, &companions);

    let shards = vec![weights, companions];
    let catalog = WeightCatalog::from_shards(&shards).expect("invariant: catalog loadable");
    let mut config = test_config();
    config.hidden_size = 4;
    config.num_attention_heads = 1;
    config.num_key_value_heads = 1;
    config.head_dim = Some(4);
    config.quantization = Some(QuantConfig {
        group_size: Some(4),
        bits: Some(8),
        quant_method: Some("mx".to_string()),
        fmt: None,
        extra: HashMap::new(),
    });

    let model = load_qwen_causal_decoder_from_shards(&config, &shards, &catalog)
        .expect("invariant: cross-shard quantized companions loadable");
    let logits = model
        .next_logits(&[0, 1])
        .expect("invariant: cross-shard forward valid");
    assert_eq!(logits.shape(), &[1, 3]);
}

#[test]
fn loads_affine_quantized_embedding_compactly() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_quantized_embedding_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.hidden_size = 4;
    config.num_attention_heads = 1;
    config.num_key_value_heads = 1;
    config.head_dim = Some(4);
    config.quantization = Some(QuantConfig {
        group_size: Some(4),
        bits: Some(8),
        quant_method: Some("mx".to_string()),
        fmt: None,
        extra: HashMap::new(),
    });

    let prefixes = QwenPrefixes::detect(&catalog);
    let tensors = load_decoder_tensors(&config, &[tmp.path().to_path_buf()], &catalog, &prefixes)
        .expect("invariant: quantized embedding loadable");
    assert!(matches!(
        tensors.get("embed_tokens.weight"),
        Some(DecoderTensor::LinearWeight(LinearWeight::AffineQuantized(
            _
        )))
    ));

    let model =
        load_qwen_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: compact quantized embedding");
    let logits = model
        .next_logits(&[0, 1])
        .expect("invariant: compact embedding forward valid");

    assert_eq!(logits.shape(), &[1, 3]);
    assert!(logits.data().iter().all(|value| value.is_finite()));
}

#[test]
fn accepts_fp8_quantized_config_for_dense_weights() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(tmp.path(), "model.", "lm_head.", None);
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.quantization = Some(QuantConfig {
        group_size: None,
        bits: None,
        quant_method: Some("fp8".to_string()),
        fmt: Some("e4m3".to_string()),
        extra: HashMap::new(),
    });

    let model =
        load_qwen_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: FP8 config accepted");
    let logits = model
        .next_logits(&[0])
        .expect("invariant: FP8 config forward valid");
    assert_eq!(logits.shape(), &[1, 3]);
}

#[test]
fn loads_fp8_weight_with_scalar_scale_inv() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_fp8_q_proj_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.quantization = Some(QuantConfig {
        group_size: None,
        bits: None,
        quant_method: Some("fp8".to_string()),
        fmt: Some("e4m3".to_string()),
        extra: HashMap::new(),
    });

    let model =
        load_qwen_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: FP8 weights loadable");
    let logits = model
        .next_logits(&[0, 1])
        .expect("invariant: FP8 forward valid");

    assert_eq!(logits.shape(), &[1, 3]);
    assert!(logits.data().iter().all(|value| value.is_finite()));
}

#[test]
fn applies_fp8_block_scale_inv() {
    let tensor = Tensor::from_vec(
        vec![3, 3],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
    )
    .expect("invariant: valid test tensor");
    let scaled = apply_fp8_scales(
        tensor,
        &[10.0, 20.0, 30.0, 40.0],
        &[2, 2],
        "test.weight_scale_inv",
        2,
    )
    .expect("invariant: valid block scales");

    assert_eq!(
        scaled.data(),
        &[10.0, 20.0, 60.0, 40.0, 50.0, 120.0, 210.0, 240.0, 360.0]
    );
}

#[test]
fn loads_dense_moe_qwen_layer() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_moe_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.model_type = "qwen3_5_moe".to_string();
    config.num_experts = Some(2);
    config.num_experts_per_tok = Some(1);
    config.moe_intermediate_size = Some(2);
    config.shared_expert_intermediate_size = Some(2);

    let model =
        load_qwen_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: dense MoE loadable");
    let logits = model
        .next_logits(&[0, 1])
        .expect("invariant: dense MoE forward valid");

    assert_eq!(logits.shape(), &[1, 3]);
    assert!(logits.data().iter().all(|value| value.is_finite()));
}

#[test]
fn loads_moe_qwen_without_shared_expert() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_moe_safetensors_without_shared(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.model_type = "qwen3_moe".to_string();
    config.num_experts = Some(2);
    config.num_experts_per_tok = Some(1);
    config.moe_intermediate_size = Some(2);
    config.shared_expert_intermediate_size = None;

    let model =
        load_qwen_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: MoE without shared expert loadable");
    let logits = model
        .next_logits(&[0, 1])
        .expect("invariant: MoE forward without shared expert valid");

    assert_eq!(logits.shape(), &[1, 3]);
    verify_qwen_decoder_contract_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
        .expect("invariant: MoE contract without shared expert valid");
}

#[test]
fn loads_affine_quantized_moe_expert_weights_compactly() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_quantized_moe_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.model_type = "qwen3_5_moe".to_string();
    config.hidden_size = 4;
    config.num_attention_heads = 1;
    config.num_key_value_heads = 1;
    config.head_dim = Some(4);
    config.intermediate_size = 0;
    config.num_experts = Some(2);
    config.num_experts_per_tok = Some(1);
    config.moe_intermediate_size = Some(4);
    config.shared_expert_intermediate_size = Some(4);
    config.quantization = Some(QuantConfig {
        group_size: Some(4),
        bits: Some(8),
        quant_method: Some("mx".to_string()),
        fmt: None,
        extra: HashMap::new(),
    });

    let prefixes = QwenPrefixes::detect(&catalog);
    let tensors = load_decoder_tensors(&config, &[tmp.path().to_path_buf()], &catalog, &prefixes)
        .expect("invariant: quantized MoE weights loadable");
    assert!(matches!(
        tensors.get("layers.0.mlp.switch_mlp.gate_proj.weight"),
        Some(DecoderTensor::ExpertLinearWeights { weights, .. })
            if matches!(weights.first(), Some(LinearWeight::AffineQuantized(_)))
    ));

    let model =
        load_qwen_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: compact quantized MoE loadable");
    let logits = model
        .next_logits(&[0, 1])
        .expect("invariant: quantized MoE forward valid");

    assert_eq!(logits.shape(), &[1, 3]);
    assert!(logits.data().iter().all(|value| value.is_finite()));
}

#[test]
fn loads_hybrid_linear_attention_qwen_layers() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_hybrid_safetensors(tmp.path());
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");

    let mut hybrid = test_config();
    hybrid.num_hidden_layers = 2;
    hybrid.full_attention_interval = Some(2);
    hybrid.attn_output_gate = Some(true);
    hybrid.linear_num_key_heads = Some(1);
    hybrid.linear_num_value_heads = Some(1);
    hybrid.linear_key_head_dim = Some(2);
    hybrid.linear_value_head_dim = Some(2);
    hybrid.linear_conv_kernel_dim = Some(2);
    #[cfg(feature = "devtools")]
    {
        let limited = crate::runtime_flags::with_dev_layer_limit("1", || {
            load_causal_decoder_from_shards(&hybrid, &[tmp.path().to_path_buf()], &catalog)
        })
        .expect("invariant: linear-only prefix loadable");
        let mut cache = limited.empty_cache();
        assert_eq!(cache.layer_count(), 1);
        for token in [0, 1, 2] {
            let logits = limited
                .next_logits_cached(&mut cache, token)
                .expect("invariant: recurrent prefix without KV");
            assert!(logits.data().iter().all(|v| v.is_finite()));
        }
        assert_eq!(cache.position(), 3);
    }
    let model =
        load_qwen_causal_decoder_from_shards(&hybrid, &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: hybrid linear-attn loadable");
    let logits = model
        .next_logits(&[0, 1])
        .expect("invariant: hybrid forward valid");

    assert_eq!(logits.shape(), &[1, 3]);
    assert!(logits.data().iter().all(|value| value.is_finite()));
}

#[test]
fn loads_f16_required_weight_by_dense_dequantization() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(
        tmp.path(),
        "model.",
        "lm_head.",
        Some((
            "model.layers.0.self_attn.q_proj.weight",
            TensorFixture::f16_zeros(vec![2, 2]),
        )),
    );
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");

    let model =
        load_qwen_causal_decoder_from_shards(&test_config(), &[tmp.path().to_path_buf()], &catalog)
            .expect("invariant: dense F16 dequantized to F32 loadable");
    let logits = model
        .next_logits(&[0])
        .expect("invariant: dense F16 forward valid");
    assert_eq!(logits.shape(), &[1, 3]);
}

#[test]
fn rejects_non_float_required_weight() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(
        tmp.path(),
        "model.",
        "lm_head.",
        Some((
            "model.layers.0.self_attn.q_proj.weight",
            TensorFixture::i32_zeros(vec![2, 2]),
        )),
    );
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");

    let err =
        load_qwen_causal_decoder_from_shards(&test_config(), &[tmp.path().to_path_buf()], &catalog)
            .expect_err("invariant: integer dtype rejected");
    assert!(matches!(err, InferError::UnsupportedDtype { .. }));
}

#[test]
fn accepts_micro_modes_and_checks_overrides() -> Result<()> {
    for mode in [
        crate::MicroMode::Mxfp4,
        crate::MicroMode::Nvfp4,
        crate::MicroMode::Mxfp8,
    ] {
        let mut quant: QuantConfig = serde_json::from_value(serde_json::json!({"mode": mode.name(), "bits": mode.bits(), "group_size": mode.group_size()})).expect("invariant: synthetic config");
        validate_affine_quantization(&quant)?;
        assert_eq!(micro_mode_for(&quant, "model.proj.weight")?, Some(mode));
        quant.bits = Some(3);
        assert!(validate_affine_quantization(&quant).is_err());
        quant.extra.insert(
            "model.proj".into(),
            serde_json::json!({"mode":"nvfp4","bits":4,"group_size":16}),
        );
        assert_eq!(
            micro_mode_for(&quant, "model.proj.weight")?,
            Some(crate::MicroMode::Nvfp4)
        );
        validate_micro_params(&quant, "model.proj.weight", crate::MicroMode::Nvfp4)?;
        quant.extra.insert(
            "model.proj".into(),
            serde_json::json!({"mode":"unsupported"}),
        );
        assert!(matches!(
            micro_mode_for(&quant, "model.proj.weight"),
            Err(InferError::UnsupportedQuantization(_))
        ));
        // MLX override without `mode`: affine, without inheriting the global mode.
        quant.extra.insert(
            "model.proj".into(),
            serde_json::json!({"bits":8,"group_size":64}),
        );
        assert_eq!(micro_mode_for(&quant, "model.proj.weight")?, None);
    }
    Ok(())
}

#[cfg(feature = "devtools")]
#[test]
fn llama_and_mistral_reject_dev_layer_limit() -> std::result::Result<(), Box<dyn std::error::Error>>
{
    use crate::runtime_flags::{with_dev_layer_limit, DEV_LAYER_LIMIT};

    let file = tempfile::NamedTempFile::new()?;
    write_layered_safetensors(file.path(), 2);
    let shards = [file.path().to_path_buf()];
    let catalog = WeightCatalog::from_shards(&shards)?;
    for family in ["llama", "mistral"] {
        let config = ModelConfig {
            model_type: family.into(),
            num_hidden_layers: 2,
            ..test_config()
        };
        let load = || load_causal_decoder_from_shards(&config, &shards, &catalog);
        assert_eq!(load()?.empty_cache().layer_count(), 2);
        assert!(
            matches!(with_dev_layer_limit("1", load), Err(InferError::Config(message))
            if message.contains(DEV_LAYER_LIMIT) && message.contains(family))
        );
    }
    Ok(())
}

#[test]
fn rejects_llama_family_sliding_window_set() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    write_safetensors(tmp.path(), "model.", "lm_head.", None);
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let load = |window: Option<usize>| {
        let mut config = test_config();
        config.model_type = "mistral".to_string();
        config.max_position_embeddings = Some(32768);
        config.sliding_window = window;
        load_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
    };
    let err = load(Some(4096)).expect_err("invariant: short window refused");
    assert!(err.to_string().contains("sliding_window"), "{err}");
    load(None).expect("invariant: null sliding_window accepted (Mistral v0.3)");
    let err = load(Some(32768)).expect_err("invariant: window equal to the context refused");
    assert!(err.to_string().contains("sliding_window"), "{err}");
}

#[test]
fn rejects_partial_bias_tensors() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    let bias = TensorFixture::f32(vec![2], vec![0.0, 0.0]);
    write_safetensors(
        tmp.path(),
        "model.",
        "lm_head.",
        Some(("model.layers.0.self_attn.q_proj.bias", bias)),
    );
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    // Declared but only q_proj has one; not declared but present (Mistral).
    for (declared, model_type) in [(true, "qwen3"), (false, "mistral")] {
        let mut config = test_config();
        config.model_type = model_type.to_string();
        config.attention_bias = declared;
        let err = load_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
            .expect_err("invariant: partial bias refused");
        assert!(err.to_string().contains("attention_bias"), "{err}");
    }
}

#[test]
fn rejects_llama3_scaling_with_qk_norm() {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    let norm = TensorFixture::ones(vec![2]);
    write_safetensors(
        tmp.path(),
        "model.",
        "lm_head.",
        Some(("model.layers.0.self_attn.q_norm.weight", norm)),
    );
    let catalog = WeightCatalog::from_shards(&[tmp.path().to_path_buf()])
        .expect("invariant: catalog loadable");
    let mut config = test_config();
    config.rope_scaling = Some(llama3_scaling());
    let err = load_causal_decoder_from_shards(&config, &[tmp.path().to_path_buf()], &catalog)
        .expect_err("invariant: llama3 with QK-norm refused");
    assert!(err.to_string().contains("QK-norm"), "{err}");
}

/// The real `config.json` files of the golden families (Qwen dense and MoE, Gemma 3 and 4)
/// go through RoPE scaling resolution and validation without error.
#[test]
fn supported_family_configs_still_resolve() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/configs");
    for name in ["qwen_dense", "qwen_moe", "gemma3", "gemma4"] {
        let text = std::fs::read_to_string(root.join(format!("{name}.json")))
            .expect("invariant: config fixture");
        let raw: crate::RawModelConfig =
            serde_json::from_str(&text).expect("invariant: config JSON");
        let config = raw
            .resolve()
            .unwrap_or_else(|error| panic!("{name}: resolve: {error}"));
        validate_rope_scaling(&config)
            .unwrap_or_else(|error| panic!("{name}: validate_rope_scaling: {error}"));
    }
}
