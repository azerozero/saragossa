use super::*;
use proptest::prelude::*;

#[test]
fn preserves_outer_vision_config_when_resolving_text() -> crate::Result<()> {
    let mut value = serde_json::json!({
        "model_type": "qwen3_5",
        "vision_config": {"depth": 27},
        "text_config": {
            "hidden_size": 4, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 2,
            "rms_norm_eps": 0.000001, "rope_theta": 10000, "vocab_size": 3
        }
    });
    let raw: RawModelConfig = serde_json::from_value(value.clone())
        .map_err(|e| crate::InferError::Config(e.to_string()))?;
    assert_eq!(
        raw.resolve()?.vision_config,
        Some(value["vision_config"].clone())
    );
    value
        .as_object_mut()
        .expect("invariant: literal JSON object")
        .remove("vision_config");
    let raw: RawModelConfig =
        serde_json::from_value(value).map_err(|e| crate::InferError::Config(e.to_string()))?;
    assert!(raw.resolve()?.vision_config.is_none());
    Ok(())
}

#[test]
fn resolves_flat_qwen_config() {
    let raw = r#"{
            "model_type":"qwen3",
            "hidden_size":1024,
            "num_hidden_layers":28,
            "num_attention_heads":16,
            "num_key_value_heads":8,
            "head_dim":128,
            "intermediate_size":3072,
            "rms_norm_eps":0.000001,
            "rope_theta":1000000.0,
            "vocab_size":151936
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg.resolve().expect("invariant: config is valid");
    assert_eq!(cfg.model_type, "qwen3");
    assert_eq!(cfg.head_dim(), 128);
    assert_eq!(cfg.rope_dims(), 128);
    assert!(cfg.eos_token_ids.is_empty());
}

#[test]
fn resolves_zero_shared_expert_as_absent() {
    let raw = r#"{
            "model_type":"qwen3_moe",
            "hidden_size":2048,
            "num_hidden_layers":48,
            "num_attention_heads":32,
            "num_key_value_heads":4,
            "head_dim":128,
            "intermediate_size":5472,
            "moe_intermediate_size":768,
            "num_experts":128,
            "num_experts_per_tok":8,
            "shared_expert_intermediate_size":0,
            "rms_norm_eps":0.000001,
            "rope_theta":10000000.0,
            "vocab_size":151936
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg.resolve().expect("invariant: MoE config is valid");
    assert_eq!(cfg.shared_expert_intermediate_size, None);
}

proptest! {
    #[test]
    fn parses_single_eos_token_id(id in 0_usize..1_000_000) {
        let raw = format!(
            r#"{{
                    "model_type":"qwen3",
                    "hidden_size":1024,
                    "num_hidden_layers":2,
                    "num_attention_heads":16,
                    "num_key_value_heads":8,
                    "head_dim":64,
                    "intermediate_size":3072,
                    "rms_norm_eps":0.000001,
                    "rope_theta":1000000.0,
                    "vocab_size":151936,
                    "eos_token_id":{id}
                }}"#
        );
        let cfg: RawModelConfig = serde_json::from_str(&raw)
            .expect("invariant: generated JSON is valid");
        let cfg = cfg.resolve().expect("invariant: generated config is valid");
        prop_assert_eq!(cfg.eos_token_ids, vec![id]);
    }

    #[test]
    fn parses_eos_token_id_arrays(ids in proptest::collection::vec(0_usize..1_000_000, 0..8)) {
        let ids_json = serde_json::to_string(&ids).expect("invariant: ids are serializable");
        let raw = format!(
            r#"{{
                    "model_type":"qwen3",
                    "hidden_size":1024,
                    "num_hidden_layers":2,
                    "num_attention_heads":16,
                    "num_key_value_heads":8,
                    "head_dim":64,
                    "intermediate_size":3072,
                    "rms_norm_eps":0.000001,
                    "rope_theta":1000000.0,
                    "vocab_size":151936,
                    "eos_token_id":{ids_json}
                }}"#
        );
        let cfg: RawModelConfig = serde_json::from_str(&raw)
            .expect("invariant: generated JSON is valid");
        let cfg = cfg.resolve().expect("invariant: generated config is valid");
        prop_assert_eq!(cfg.eos_token_ids, ids);
    }
}

#[test]
fn resolves_nested_text_config_and_rope_parameters() {
    let raw = r#"{
            "model_type":"qwen3_5_moe",
            "quantization_config":{
                "group_size":64,
                "bits":4,
                "quant_method":"mx",
                "model.layers.0.self_attn.q_proj":{"group_size":64,"bits":8}
            },
            "text_config":{
                "model_type":"qwen3_5_moe_text",
                "hidden_size":2048,
                "num_hidden_layers":40,
                "num_attention_heads":16,
                "num_key_value_heads":4,
                "attn_output_gate":true,
                "head_dim":128,
                "intermediate_size":6144,
                "rms_norm_eps":0.000001,
                "vocab_size":152064,
                "eos_token_id":248044,
                "rope_parameters":{
                    "rope_theta":1000000.0,
                    "partial_rotary_factor":0.25
                },
                "full_attention_interval":4,
                "linear_conv_kernel_dim":4,
                "linear_key_head_dim":128,
                "linear_num_key_heads":16,
                "linear_num_value_heads":32,
                "linear_value_head_dim":128
            }
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg.resolve().expect("invariant: config is valid");
    assert_eq!(cfg.model_type, "qwen3_5_moe");
    assert_eq!(cfg.eos_token_ids, vec![248044]);
    assert_eq!(cfg.rope_theta, 1_000_000.0);
    assert_eq!(cfg.attn_output_gate, Some(true));
    assert_eq!(cfg.rope_dims(), 32);
    assert!(cfg.is_hybrid());
    assert!(!cfg.is_full_attention_layer(0));
    assert!(cfg.is_full_attention_layer(3));
    assert_eq!(cfg.linear_num_key_heads, Some(16));
    assert_eq!(cfg.linear_num_value_heads, Some(32));
    assert_eq!(
        cfg.quantization
            .as_ref()
            .and_then(|q| q.group_size)
            .expect("invariant: quantization is present"),
        64
    );
    assert_eq!(
        cfg.quantization
            .as_ref()
            .and_then(|q| q.extra.get("model.layers.0.self_attn.q_proj"))
            .and_then(|v| v.get("bits"))
            .and_then(serde_json::Value::as_u64),
        Some(8)
    );
}

#[test]
fn resolves_moe_config_without_dense_intermediate_size() {
    let raw = r#"{
            "model_type":"qwen3_5_moe",
            "text_config":{
                "hidden_size":2048,
                "num_hidden_layers":40,
                "num_attention_heads":16,
                "num_key_value_heads":4,
                "head_dim":128,
                "moe_intermediate_size":512,
                "rms_norm_eps":0.000001,
                "vocab_size":248320,
                "rope_parameters":{"rope_theta":10000000.0}
            }
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg.resolve().expect("invariant: MoE config is valid");
    assert_eq!(cfg.intermediate_size, 0);
    assert_eq!(cfg.mlp_intermediate_size(), 512);
}

#[test]
fn resolves_gemma3_text_config_with_local_layers() {
    // Mirrors the config.json of mlx-community/gemma-3-1b-it-4bit.
    let raw = r#"{
            "model_type":"gemma3_text",
            "attn_logit_softcapping":null,
            "final_logit_softcapping":null,
            "head_dim":256,
            "hidden_activation":"gelu_pytorch_tanh",
            "hidden_size":1152,
            "intermediate_size":6912,
            "num_attention_heads":4,
            "num_hidden_layers":26,
            "num_key_value_heads":1,
            "query_pre_attn_scalar":256,
            "rms_norm_eps":1e-06,
            "rope_local_base_freq":10000,
            "rope_scaling":null,
            "rope_theta":1000000,
            "sliding_window":512,
            "sliding_window_pattern":6,
            "eos_token_id":1,
            "vocab_size":262144
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg.resolve().expect("invariant: Gemma 3 config is valid");
    assert!(cfg.is_gemma());
    assert!(cfg.uses_gelu_tanh());
    // √1152 = 33.941… rounded to bf16 → 34.0 (the constant seen during training).
    assert_eq!(cfg.embed_scale(), Some(34.0));
    assert_eq!(cfg.rope_local_base_freq, Some(10_000.0));
    assert_eq!(cfg.sliding_window, Some(512));
    assert_eq!(cfg.sliding_window_pattern, Some(6));
    assert_eq!(cfg.query_pre_attn_scalar, Some(256.0));
    assert_eq!(cfg.attn_logit_softcapping, None);
    assert_eq!(cfg.final_logit_softcapping, None);
    // `rope_scaling: null` (1B) → no position scale.
    assert_eq!(cfg.rope_scaling, None);
    assert_eq!(cfg.rope_position_scale(), None);
    assert_eq!(cfg.eos_token_ids, vec![1]);
}

#[test]
fn resolves_minimal_gemma3_multimodal_config_with_mlx_defaults() {
    // Exact mirror of the config.json of mlx-community/gemma-3-4b-it-4bit: the
    // text_config lists only the non-default keys, the rest comes from the
    // mlx_lm defaults (gemma3.py wrapper + gemma3_text.ModelArgs).
    let raw = r#"{
            "architectures":["Gemma3ForConditionalGeneration"],
            "boi_token_index":255999,
            "eoi_token_index":256000,
            "eos_token_id":[1,106],
            "image_token_index":262144,
            "model_type":"gemma3",
            "quantization":{"group_size":64,"bits":4},
            "text_config":{
                "hidden_size":2560,
                "intermediate_size":10240,
                "model_type":"gemma3_text",
                "num_hidden_layers":34,
                "rope_scaling":{"factor":8.0,"rope_type":"linear"},
                "sliding_window":1024
            },
            "vision_config":{"model_type":"siglip_vision_model","skip_vision":true}
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg.resolve().expect("invariant: 4B config is valid");
    assert_eq!(cfg.model_type, "gemma3");
    assert!(cfg.is_gemma());
    assert_eq!(cfg.hidden_size, 2560);
    assert_eq!(cfg.num_hidden_layers, 34);
    // gemma3.py wrapper defaults: vocab 262208, 8 Q heads, 4 KV.
    assert_eq!(cfg.vocab_size, 262_208);
    assert_eq!(cfg.num_attention_heads, 8);
    assert_eq!(cfg.num_key_value_heads, 4);
    // gemma3_text.ModelArgs defaults: head_dim, RoPE bases, sliding pattern.
    assert_eq!(cfg.head_dim(), 256);
    assert_eq!(cfg.rms_norm_eps, 1.0e-6);
    assert_eq!(cfg.rope_theta, 1_000_000.0);
    assert_eq!(cfg.rope_local_base_freq, Some(10_000.0));
    assert_eq!(cfg.query_pre_attn_scalar, Some(256.0));
    assert_eq!(cfg.sliding_window, Some(1024));
    assert_eq!(cfg.sliding_window_pattern, Some(6));
    // GeLU tanh: hard-wired by gemma3_text, no key declared.
    assert!(cfg.uses_gelu_tanh());
    assert_eq!(cfg.rope_position_scale(), Some(0.125));
    assert_eq!(cfg.eos_token_ids, vec![1, 106]);
    assert_eq!(cfg.quantization.as_ref().and_then(|q| q.bits), Some(4));
}

#[test]
fn resolves_gemma4_moe_text_config_with_layer_specific_defaults() {
    // Compact mirror of the config.json of mlx-community/gemma-4-26b-a4b-it-4bit.
    let raw = r#"{
            "architectures":["Gemma4ForConditionalGeneration"],
            "model_type":"gemma4",
            "text_config":{
                "model_type":"gemma4_text",
                "hidden_size":2816,
                "num_hidden_layers":30,
                "num_attention_heads":16,
                "num_key_value_heads":8,
                "num_global_key_value_heads":2,
                "head_dim":256,
                "global_head_dim":512,
                "intermediate_size":2112,
                "num_experts":128,
                "top_k_experts":8,
                "moe_intermediate_size":704,
                "rms_norm_eps":1e-06,
                "final_logit_softcapping":30.0,
                "attention_k_eq_v":true,
                "enable_moe_block":true,
                "layer_types":[
                    "sliding_attention","sliding_attention","sliding_attention",
                    "sliding_attention","sliding_attention","full_attention"
                ],
                "rope_parameters":{
                    "full_attention":{
                        "partial_rotary_factor":0.25,
                        "rope_theta":1000000.0,
                        "rope_type":"proportional"
                    },
                    "sliding_attention":{
                        "rope_theta":10000.0,
                        "rope_type":"default"
                    }
                }
            }
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg.resolve().expect("invariant: Gemma 4 config is valid");

    assert!(cfg.is_gemma());
    assert!(cfg.is_gemma4());
    assert!(cfg.uses_gelu_tanh());
    assert_eq!(cfg.vocab_size, 262_144);
    assert_eq!(cfg.num_experts_per_tok, Some(8));
    assert_eq!(cfg.top_k_experts, Some(8));
    assert_eq!(cfg.final_logit_softcapping, Some(30.0));
    assert!(cfg.attention_k_eq_v);
    assert!(cfg.enable_moe_block);
    assert!(cfg.tie_word_embeddings);
    assert_eq!(cfg.rope_theta, 1_000_000.0);
    assert_eq!(cfg.rope_local_base_freq, Some(10_000.0));
    assert_eq!(cfg.rope_full_base_freq, Some(1_000_000.0));
    assert_eq!(cfg.rope_full_partial_rotary_factor, Some(0.25));
    assert_eq!(cfg.rope_sliding_partial_rotary_factor, Some(1.0));
    assert!(crate::decoder::layer_plan::LoaderLayerPlan::build(&cfg, 0).gemma_sliding);
    assert!(crate::decoder::layer_plan::LoaderLayerPlan::build(&cfg, 5).gemma_full);
    assert_eq!(
        crate::decoder::layer_plan::LoaderLayerPlan::build(&cfg, 0).head_dim(),
        256
    );
    assert_eq!(
        crate::decoder::layer_plan::LoaderLayerPlan::build(&cfg, 5).head_dim(),
        512
    );
    assert_eq!(
        crate::decoder::layer_plan::LoaderLayerPlan::build(&cfg, 0).kv_heads,
        8
    );
    assert_eq!(
        crate::decoder::layer_plan::LoaderLayerPlan::build(&cfg, 5).kv_heads,
        2
    );
    assert_eq!(
        crate::decoder::layer_plan::LoaderLayerPlan::build(&cfg, 0).rope_dims(),
        256
    );
    assert_eq!(
        crate::decoder::layer_plan::LoaderLayerPlan::build(&cfg, 5).rope_dims(),
        128
    );
}

#[test]
fn gemma3_wrapper_vocab_overrides_text_config_value() {
    // gemma3.py __post_init__: the wrapper's vocab (top-level, default
    // 262208) ALWAYS overrides the text_config one.
    let raw = r#"{
            "model_type":"gemma3",
            "vocab_size":262145,
            "text_config":{
                "hidden_size":2560,
                "num_hidden_layers":34,
                "vocab_size":7
            }
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg.resolve().expect("invariant: config is valid");
    assert_eq!(cfg.vocab_size, 262_145);
}

#[test]
fn gemma3_defaults_do_not_leak_outside_gemma3() {
    // An incomplete Qwen config is still rejected: the defaults only
    // apply to the gemma3/gemma3_text model_types.
    let raw = r#"{"model_type":"qwen3","hidden_size":1024,"num_hidden_layers":2}"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    assert!(cfg.resolve().is_err());

    // gemma2 (flat, complete) does not get the Gemma 3 defaults either.
    let raw = r#"{
            "model_type":"gemma2",
            "head_dim":256,
            "hidden_act":"gelu_pytorch_tanh",
            "hidden_size":2304,
            "intermediate_size":9216,
            "num_attention_heads":8,
            "num_hidden_layers":26,
            "num_key_value_heads":4,
            "rms_norm_eps":1e-06,
            "rope_theta":10000.0,
            "sliding_window":4096,
            "vocab_size":256000
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg.resolve().expect("invariant: Gemma 2 config is valid");
    assert_eq!(cfg.rope_local_base_freq, None);
    assert_eq!(cfg.sliding_window_pattern, None);
}

#[test]
fn rope_position_scale_follows_linear_rope_scaling() {
    // Mirrors the text_config of mlx-community/gemma-3-4b-it-4bit (global
    // layers: linear ×8 → positions multiplied by 1/8).
    let raw = r#"{
            "model_type":"gemma3_text",
            "head_dim":256,
            "hidden_size":2560,
            "intermediate_size":10240,
            "num_attention_heads":8,
            "num_hidden_layers":34,
            "num_key_value_heads":4,
            "rms_norm_eps":1e-06,
            "rope_local_base_freq":10000,
            "rope_scaling":{"factor":8.0,"rope_type":"linear"},
            "rope_theta":1000000,
            "sliding_window":1024,
            "sliding_window_pattern":6,
            "vocab_size":262208
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg
        .resolve()
        .expect("invariant: Gemma 3 4B config is valid");
    assert_eq!(cfg.rope_position_scale(), Some(0.125));
}

#[test]
fn rope_position_scale_ignores_non_linear_types() {
    // Llama 3.2 declares a `llama3` type (not implemented): no scale,
    // status quo of the generic loader (scaling ignored outside Gemma).
    let scaling: RopeScalingConfig = serde_json::from_str(
        r#"{"factor":32.0,"high_freq_factor":4.0,"low_freq_factor":1.0,
                "original_max_position_embeddings":8192,"rope_type":"llama3"}"#,
    )
    .expect("invariant: llama3 rope_scaling is parsable");
    assert_eq!(scaling.scaling_type(), "llama3");

    let mut cfg = reference_qwen_config();
    cfg.rope_scaling = Some(scaling);
    assert_eq!(cfg.rope_position_scale(), None);
}

#[test]
fn rope_scaling_legacy_type_key_takes_precedence() {
    // HF configs mid-migration: `type` (legacy) wins over `rope_type`,
    // as in mlx_lm's `initialize_rope`.
    let scaling: RopeScalingConfig =
        serde_json::from_str(r#"{"type":"linear","rope_type":"default","factor":4.0}"#)
            .expect("invariant: double-key rope_scaling is parsable");
    assert_eq!(scaling.scaling_type(), "linear");

    let mut cfg = reference_qwen_config();
    cfg.rope_scaling = Some(scaling);
    assert_eq!(cfg.rope_position_scale(), Some(0.25));
}

#[test]
fn rope_position_scale_rejects_invalid_factors() {
    let mut cfg = reference_qwen_config();
    for factor in [None, Some(0.0), Some(-8.0), Some(f32::NAN)] {
        cfg.rope_scaling = Some(RopeScalingConfig {
            rope_type: Some("linear".to_string()),
            legacy_type: None,
            factor,
            ..Default::default()
        });
        assert_eq!(cfg.rope_position_scale(), None, "factor={factor:?}");
    }
}

fn reference_qwen_config() -> ModelConfig {
    let raw = r#"{
            "model_type":"qwen3",
            "hidden_size":1024,
            "num_hidden_layers":28,
            "num_attention_heads":16,
            "num_key_value_heads":8,
            "head_dim":128,
            "intermediate_size":3072,
            "rms_norm_eps":0.000001,
            "rope_theta":1000000.0,
            "vocab_size":151936
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    cfg.resolve().expect("invariant: Qwen config is valid")
}

#[test]
fn parses_gemma2_duplicate_activation_keys() {
    // Gemma 2 configs serialize both `hidden_act` and `hidden_activation`:
    // two separate fields (a serde alias would break with `duplicate field`).
    let raw = r#"{
            "model_type":"gemma2",
            "attn_logit_softcapping":50.0,
            "final_logit_softcapping":30.0,
            "head_dim":256,
            "hidden_act":"gelu_pytorch_tanh",
            "hidden_activation":"gelu_pytorch_tanh",
            "hidden_size":2304,
            "intermediate_size":9216,
            "num_attention_heads":8,
            "num_hidden_layers":26,
            "num_key_value_heads":4,
            "query_pre_attn_scalar":256,
            "rms_norm_eps":1e-06,
            "rope_theta":10000.0,
            "sliding_window":4096,
            "vocab_size":256000
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg
        .resolve()
        .expect("invariant: Gemma 2 config is parsable");
    assert!(cfg.is_gemma());
    assert!(cfg.uses_gelu_tanh());
    assert_eq!(cfg.attn_logit_softcapping, Some(50.0));
    assert_eq!(cfg.final_logit_softcapping, Some(30.0));
}

#[test]
fn uses_gelu_tanh_falls_back_to_hidden_act_key() {
    let raw = r#"{
            "model_type":"gemma",
            "hidden_act":"gelu_pytorch_tanh",
            "hidden_size":2048,
            "num_hidden_layers":18,
            "num_attention_heads":8,
            "num_key_value_heads":1,
            "head_dim":256,
            "intermediate_size":16384,
            "rms_norm_eps":0.000001,
            "rope_theta":10000.0,
            "vocab_size":256000
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg.resolve().expect("invariant: config is valid");
    assert!(cfg.uses_gelu_tanh());
}

#[test]
fn embed_scale_is_none_outside_gemma() {
    let raw = r#"{
            "model_type":"qwen3",
            "hidden_size":1024,
            "num_hidden_layers":28,
            "num_attention_heads":16,
            "num_key_value_heads":8,
            "head_dim":128,
            "intermediate_size":3072,
            "rms_norm_eps":0.000001,
            "rope_theta":1000000.0,
            "vocab_size":151936,
            "hidden_act":"silu"
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg.resolve().expect("invariant: config is valid");
    assert_eq!(cfg.embed_scale(), None);
    assert!(!cfg.uses_gelu_tanh());
}

#[test]
fn bf16_round_matches_reference_values() {
    assert_eq!(bf16_round(1.0), 1.0);
    assert_eq!(bf16_round(33.941_125), 34.0);
    assert_eq!(bf16_round(50.596_443), 50.5);
}

#[test]
fn resolves_top_level_eos_list_into_nested_text_config() {
    let raw = r#"{
            "model_type":"qwen3_5_moe",
            "eos_token_id":[248044,248045],
            "text_config":{
                "hidden_size":2048,
                "num_hidden_layers":40,
                "num_attention_heads":16,
                "num_key_value_heads":4,
                "head_dim":128,
                "moe_intermediate_size":512,
                "rms_norm_eps":0.000001,
                "vocab_size":248320,
                "rope_theta":10000000.0
            }
        }"#;
    let cfg: RawModelConfig = serde_json::from_str(raw).expect("invariant: valid JSON");
    let cfg = cfg.resolve().expect("invariant: config is valid");
    assert_eq!(cfg.eos_token_ids, vec![248044, 248045]);
}

#[test]
fn gemma4_explicit_rope_parameters_precede_defaults() {
    for model_type in [
        "gemma4",
        "gemma4_text",
        "gemma4_unified",
        "gemma4_unified_text",
    ] {
        for sliding_factor in [None, Some(0.5)] {
            let mut value = serde_json::json!({
                "model_type": model_type,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 500000.0},
                    "sliding_attention": {"rope_theta": 20000.0}
                }
            });
            if let Some(factor) = sliding_factor {
                value["rope_parameters"]["sliding_attention"]["partial_rotary_factor"] =
                    serde_json::json!(factor);
            }
            let raw: RawModelConfig = serde_json::from_value(value).expect("invariant: valid JSON");
            let cfg = raw.resolve().expect("invariant: Gemma 4 config is valid");
            assert_eq!(cfg.rope_full_partial_rotary_factor, Some(0.5));
            assert_eq!(cfg.rope_theta, 500_000.0);
            assert_eq!(cfg.rope_full_base_freq, Some(500_000.0));
            assert_eq!(cfg.rope_local_base_freq, Some(20_000.0));
            assert_eq!(
                cfg.rope_sliding_partial_rotary_factor,
                Some(sliding_factor.unwrap_or(1.0))
            );
            assert_eq!(cfg.layer_rope_dims(1), 256);
            assert_eq!(
                cfg.layer_rope_dims(0),
                if sliding_factor.is_some() { 128 } else { 256 }
            );
        }
        let raw: RawModelConfig =
            serde_json::from_value(serde_json::json!({"model_type": model_type}))
                .expect("invariant: valid JSON");
        let cfg = raw
            .resolve()
            .expect("invariant: Gemma 4 defaults are valid");
        assert_eq!(cfg.rope_full_partial_rotary_factor, Some(0.25));
        assert_eq!(cfg.rope_local_base_freq, Some(10_000.0));
        assert_eq!(cfg.rope_sliding_partial_rotary_factor, Some(1.0));
    }
}

fn llama_with_rope(scaling: &str, rope_parameters: &str) -> RawModelConfig {
    serde_json::from_str(&format!(
        r#"{{"model_type":"llama","hidden_size":64,"num_hidden_layers":2,
        "num_attention_heads":4,"num_key_value_heads":2,"intermediate_size":128,
        "vocab_size":100,"rms_norm_eps":0.000001,"rope_scaling":{scaling},"rope_parameters":{rope_parameters}}}"#
    ))
    .expect("invariant: valid JSON")
}

#[test]
fn null_rope_scaling_is_replaced_by_rope_parameters() {
    let cfg = llama_with_rope(
        "null",
        r#"{"rope_type":"llama3","rope_theta":500000.0,"factor":8.0,"low_freq_factor":1.0,
        "high_freq_factor":4.0,"original_max_position_embeddings":8192}"#,
    )
    .resolve()
    .expect("invariant: config is valid");
    assert_eq!(
        cfg.rope_scaling
            .expect("invariant: scaling carried over")
            .scaling_type(),
        "llama3"
    );
}

#[test]
fn contradictory_rope_scaling_and_parameters_are_rejected() {
    let err = llama_with_rope(
        r#"{"rope_type":"linear","factor":2.0}"#,
        r#"{"rope_type":"llama3","rope_theta":500000.0,"factor":8.0}"#,
    )
    .resolve()
    .expect_err("invariant: contradiction rejected");
    assert!(err.to_string().contains("conflict"), "{err}");
}

#[test]
fn every_rope_field_mismatch_is_rejected() {
    let scaling = r#"{"rope_type":"llama3","factor":8.0,"low_freq_factor":1.0,
        "high_freq_factor":4.0,"original_max_position_embeddings":8192}"#;
    let divergent = r#"{"rope_theta":500000.0,"rope_type":"llama3","factor":8.0,
        "low_freq_factor":1.0,"high_freq_factor":2.0,"original_max_position_embeddings":8192}"#;
    let same = r#"{"rope_theta":500000.0,"rope_type":"llama3","factor":8.0,
        "low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":8192}"#;
    let err = llama_with_rope(scaling, divergent)
        .resolve()
        .expect_err("invariant: diverging high_freq_factor rejected");
    assert!(err.to_string().contains("conflict"), "{err}");
    llama_with_rope(scaling, same)
        .resolve()
        .expect("invariant: identical scalings accepted");
    let integer = r#"{"rope_theta":500000.0,"rope_type":"llama3","factor":8,
        "low_freq_factor":1,"high_freq_factor":4,"original_max_position_embeddings":8192}"#;
    llama_with_rope(scaling, integer)
        .resolve()
        .expect("invariant: 8 and 8.0 are equivalent");
    let big = |n: &str| {
        format!(
            r#"{{"rope_type":"llama3","rope_theta":500000.0,"factor":8.0,"low_freq_factor":1.0,
        "high_freq_factor":4.0,"original_max_position_embeddings":{n}}}"#
        )
    };
    let err = llama_with_rope(&big("9007199254740992"), &big("9007199254740993"))
        .resolve()
        .expect_err("invariant: distinct integers beyond 2^53 rejected");
    assert!(err.to_string().contains("conflict"), "{err}");
    let err = llama_with_rope(&big("9007199254740993"), &big("9007199254740992.0"))
        .resolve()
        .expect_err("invariant: unrepresentable integer and neighbouring float rejected");
    assert!(err.to_string().contains("conflict"), "{err}");
}
