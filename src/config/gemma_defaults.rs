/// Fills in a Gemma 3 config with mlx_lm's defaults.
///
/// The mlx-community configs of multimodal Gemma 3 (4B/12B/27B) are
/// minimal: their `text_config` lists only the non-default keys
/// (hidden_size, intermediate_size, num_hidden_layers, rope_scaling,
/// sliding_window). mlx_lm rebuilds the rest at two levels: the wrapper
/// `gemma3.py` (vocab 262208 overriding the text_config one, 8 Q heads / 4 KV)
/// then `gemma3_text.ModelArgs` (head_dim 256, rope_theta 1e6, local base
/// 1e4, query_pre_attn_scalar 256, sliding pattern 6, GeLU tanh hard-wired).
/// Without these defaults, parsing fails (required fields missing) or the forward
/// silently diverges (local base, sliding pattern, activation).
pub(super) fn apply_gemma3_defaults(
    map: &mut serde_json::Map<String, serde_json::Value>,
    top_vocab_size: Option<serde_json::Value>,
) {
    let model_type = map.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
    let multimodal = model_type == "gemma3";
    if !multimodal && model_type != "gemma3_text" {
        return;
    }
    if multimodal {
        // gemma3.py __post_init__: the wrapper's vocab (top-level, default
        // 262208) OVERRIDES the text_config one; default Q/KV heads.
        let vocab = top_vocab_size.unwrap_or_else(|| serde_json::json!(262_208));
        map.insert("vocab_size".to_string(), vocab);
        map.entry("num_attention_heads".to_string())
            .or_insert(serde_json::json!(8));
        map.entry("num_key_value_heads".to_string())
            .or_insert(serde_json::json!(4));
    }
    // gemma3_text.ModelArgs: text trunk defaults (1B values);
    // the activation is `gelu_approx`, hard-wired in mlx_lm's MLP.
    for (key, value) in [
        ("hidden_size", serde_json::json!(1152)),
        ("num_hidden_layers", serde_json::json!(26)),
        ("intermediate_size", serde_json::json!(6912)),
        ("num_attention_heads", serde_json::json!(4)),
        ("num_key_value_heads", serde_json::json!(1)),
        ("head_dim", serde_json::json!(256)),
        ("rms_norm_eps", serde_json::json!(1.0e-6)),
        ("vocab_size", serde_json::json!(262_144)),
        ("rope_theta", serde_json::json!(1_000_000.0)),
        ("rope_local_base_freq", serde_json::json!(10_000.0)),
        ("query_pre_attn_scalar", serde_json::json!(256)),
        ("sliding_window", serde_json::json!(512)),
        ("sliding_window_pattern", serde_json::json!(6)),
        ("hidden_activation", serde_json::json!("gelu_pytorch_tanh")),
    ] {
        map.entry(key.to_string()).or_insert(value);
    }
}

/// Fills in a Gemma 4 config with mlx_lm/HF defaults and aliases.
///
/// Gemma 4 splits RoPE parameters by layer type and names the MoE top-k
/// `top_k_experts`. The Saragossa decoder keeps a flat normalized config:
/// this function keeps the original fields while adding the aliases
/// consumed by the loader and the forward.
pub(super) fn apply_gemma4_defaults(
    map: &mut serde_json::Map<String, serde_json::Value>,
    top_vocab_size: Option<serde_json::Value>,
) {
    let model_type = map.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
    if !matches!(
        model_type,
        "gemma4" | "gemma4_text" | "gemma4_unified" | "gemma4_unified_text"
    ) {
        return;
    }

    let vocab = top_vocab_size.unwrap_or_else(|| serde_json::json!(262_144));
    map.entry("vocab_size".to_string()).or_insert(vocab);

    if let Some(top_k) = map.get("top_k_experts").cloned() {
        map.entry("num_experts_per_tok".to_string())
            .or_insert(top_k);
    }

    let rope_parameters = map
        .get("rope_parameters")
        .and_then(|value| value.as_object())
        .cloned()
        .unwrap_or_default();
    if let Some(full) = rope_parameters
        .get("full_attention")
        .and_then(|value| value.as_object())
    {
        if let Some(theta) = full.get("rope_theta").cloned() {
            map.insert("rope_theta".to_string(), theta.clone());
            map.entry("rope_full_base_freq".to_string())
                .or_insert(theta);
        }
        if let Some(factor) = full.get("partial_rotary_factor").cloned() {
            map.entry("rope_full_partial_rotary_factor".to_string())
                .or_insert(factor);
        }
    }
    if let Some(sliding) = rope_parameters
        .get("sliding_attention")
        .and_then(|value| value.as_object())
    {
        if let Some(theta) = sliding.get("rope_theta").cloned() {
            map.entry("rope_local_base_freq".to_string())
                .or_insert(theta);
        }
        if let Some(factor) = sliding.get("partial_rotary_factor").cloned() {
            map.entry("rope_sliding_partial_rotary_factor".to_string())
                .or_insert(factor);
        }
    }

    // Explicit aliases are resolved before the defaults are filled in.
    for (key, value) in [
        ("hidden_size", serde_json::json!(1536)),
        ("num_hidden_layers", serde_json::json!(35)),
        ("intermediate_size", serde_json::json!(6144)),
        ("num_attention_heads", serde_json::json!(8)),
        ("num_key_value_heads", serde_json::json!(1)),
        ("head_dim", serde_json::json!(256)),
        ("global_head_dim", serde_json::json!(512)),
        ("rms_norm_eps", serde_json::json!(1.0e-6)),
        ("rope_theta", serde_json::json!(1_000_000.0)),
        ("rope_local_base_freq", serde_json::json!(10_000.0)),
        ("rope_full_partial_rotary_factor", serde_json::json!(0.25)),
        ("rope_sliding_partial_rotary_factor", serde_json::json!(1.0)),
        ("sliding_window", serde_json::json!(512)),
        ("sliding_window_pattern", serde_json::json!(5)),
        ("hidden_activation", serde_json::json!("gelu_pytorch_tanh")),
        ("final_logit_softcapping", serde_json::json!(30.0)),
        ("tie_word_embeddings", serde_json::json!(true)),
    ] {
        map.entry(key.to_string()).or_insert(value);
    }
}
