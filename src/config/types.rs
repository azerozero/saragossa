use serde::{Deserialize, Deserializer};
use std::collections::HashMap;

#[derive(Clone, Debug, Deserialize, PartialEq)]
/// Describes the normalized configuration of a Qwen model.
pub struct ModelConfig {
    /// Declares the model type.
    #[serde(default)]
    pub model_type: String,
    /// Vision configuration kept to validate Qwen weights.
    /// Other families keep their own multimodal contract.
    #[serde(default)]
    pub vision_config: Option<serde_json::Value>,
    /// Sets the main hidden dimension.
    pub hidden_size: usize,
    /// Sets the number of decoder layers.
    pub num_hidden_layers: usize,
    /// Sets the number of query attention heads.
    pub num_attention_heads: usize,
    /// Sets the number of key/value heads.
    pub num_key_value_heads: usize,
    /// Overrides the K/V heads of Gemma 4 global layers.
    #[serde(default)]
    pub num_global_key_value_heads: Option<usize>,
    /// Overrides the computed head dimension.
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Overrides the head dimension of Gemma 4 global layers.
    #[serde(default)]
    pub global_head_dim: Option<usize>,
    /// Sets the dense MLP intermediate dimension.
    #[serde(default)]
    pub intermediate_size: usize,
    /// Sets the epsilon of the RMS norms.
    pub rms_norm_eps: f32,
    /// Sets the RoPE angular base.
    pub rope_theta: f32,
    /// Declared context bound, absent when the model does not specify one.
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    /// Sets the vocabulary size.
    pub vocab_size: usize,
    /// Lists the end-of-sequence tokens.
    #[serde(
        default,
        rename = "eos_token_id",
        deserialize_with = "deserialize_token_ids"
    )]
    pub eos_token_ids: Vec<usize>,
    /// Tells whether lm_head shares the embeddings.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Declares biases on Q/K/V/O (`attention_bias` HF Llama/Mistral).
    #[serde(default)]
    pub attention_bias: bool,
    /// Declares biases on the MLP (`mlp_bias` HF Llama).
    #[serde(default)]
    pub mlp_bias: bool,
    /// Describes the declared quantization.
    #[serde(default)]
    pub quantization: Option<QuantConfig>,
    /// Sets the interval between full-attention layers.
    #[serde(default)]
    pub full_attention_interval: Option<usize>,
    /// Enables the attention output gate.
    #[serde(default)]
    pub attn_output_gate: Option<bool>,
    /// Names the activation of the DeltaNet output gate (`swish` = SiLU, the only one implemented).
    #[serde(default)]
    pub output_gate_type: Option<String>,
    /// Sets the RoPE fraction applied.
    #[serde(default)]
    pub partial_rotary_factor: Option<f32>,
    /// Sets the number of linear value heads.
    #[serde(default)]
    pub linear_num_value_heads: Option<usize>,
    /// Sets the number of linear key heads.
    #[serde(default)]
    pub linear_num_key_heads: Option<usize>,
    /// Sets the dimension of the linear key heads.
    #[serde(default)]
    pub linear_key_head_dim: Option<usize>,
    /// Sets the dimension of the linear value heads.
    #[serde(default)]
    pub linear_value_head_dim: Option<usize>,
    /// Sets the linear convolution width.
    #[serde(default)]
    pub linear_conv_kernel_dim: Option<usize>,
    /// Sets the number of MoE experts.
    #[serde(default)]
    pub num_experts: Option<usize>,
    /// Sets the number of experts selected per token.
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    /// Sets the number of experts selected per token (Gemma 4 name).
    #[serde(default)]
    pub top_k_experts: Option<usize>,
    /// Sets the intermediate dimension of the MoE experts.
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    /// Sets the intermediate dimension of the shared expert.
    #[serde(default)]
    pub shared_expert_intermediate_size: Option<usize>,
    /// Sets the number of MTP sidecar layers.
    #[serde(default)]
    pub mtp_num_hidden_layers: Option<usize>,
    /// Declares the MLP activation (`gelu_pytorch_tanh` for Gemma).
    ///
    /// Separate field from `hidden_act` (not a serde alias): Gemma 2 configs
    /// serialize BOTH keys, and an alias would trigger `duplicate field`.
    #[serde(default)]
    pub hidden_activation: Option<String>,
    /// Declares the MLP activation under the legacy `hidden_act` key.
    #[serde(default)]
    pub hidden_act: Option<String>,
    /// Sets the RoPE base of Gemma 3 local (sliding-window) layers.
    #[serde(default)]
    pub rope_local_base_freq: Option<f32>,
    /// Sets the RoPE base of Gemma 4 global layers.
    #[serde(default)]
    pub rope_full_base_freq: Option<f32>,
    /// Sets the RoPE fraction of Gemma 4 global layers.
    #[serde(default)]
    pub rope_full_partial_rotary_factor: Option<f32>,
    /// Sets the RoPE fraction of Gemma 4 local layers.
    #[serde(default)]
    pub rope_sliding_partial_rotary_factor: Option<f32>,
    /// Sets the window size of sliding-window layers (Gemma 3).
    #[serde(default)]
    pub sliding_window: Option<usize>,
    /// Sets the period of the Gemma 3 global layer (1 global per N local).
    #[serde(default)]
    pub sliding_window_pattern: Option<usize>,
    /// Lists the attention type of each Gemma 4 layer.
    #[serde(default)]
    pub layer_types: Vec<String>,
    /// Tells whether Gemma 4 global layers share K and V.
    #[serde(default)]
    pub attention_k_eq_v: bool,
    /// Enables the Gemma 4 parallel MoE block.
    #[serde(default)]
    pub enable_moe_block: bool,
    /// Overrides the scale factor of Gemma attention scores.
    #[serde(default)]
    pub query_pre_attn_scalar: Option<f32>,
    /// Declares softcapping of attention scores (Gemma 2, unsupported).
    #[serde(default)]
    pub attn_logit_softcapping: Option<f32>,
    /// Softcapping of the final logits (Gemma 4; Gemma 2 remains unsupported).
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
    /// Describes the declared RoPE scaling (`null`/absent means no scaling).
    #[serde(default)]
    pub rope_scaling: Option<RopeScalingConfig>,
    /// Lists the dense-MLP layers of a MoE model (flint: layers 0-1).
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,
    /// Lists the layers without positional encoding (NoPE, flint).
    #[serde(default)]
    pub no_rope_layer_indices: Vec<usize>,
    /// Names the MoE router score function (`softmax` when absent).
    #[serde(default)]
    pub router_score_function: Option<String>,
    /// Declares an expert-selection bias (flint; unsupported).
    #[serde(default)]
    pub router_expert_bias: Option<bool>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
/// Describes the `rope_scaling` section of an HF configuration.
pub struct RopeScalingConfig {
    /// Declares the scaling type under the modern `rope_type` key.
    #[serde(default)]
    pub rope_type: Option<String>,
    /// Declares the scaling type under the legacy `type` key.
    ///
    /// Separate field from `rope_type` (not a serde alias): HF configs
    /// mid-migration serialize BOTH keys, and an alias would trigger
    /// `duplicate field`.
    #[serde(default, rename = "type")]
    pub legacy_type: Option<String>,
    /// Sets the position stretch factor.
    #[serde(default)]
    pub factor: Option<f32>,
    /// Low-frequency factor of the `llama3` type.
    #[serde(default)]
    pub low_freq_factor: Option<f32>,
    /// High-frequency factor of the `llama3` type.
    #[serde(default)]
    pub high_freq_factor: Option<f32>,
    /// Original training context of the `llama3` type.
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
/// Describes the quantization parameters of a model.
pub struct QuantConfig {
    /// Sets the quantization group size.
    #[serde(default)]
    pub group_size: Option<usize>,
    /// Sets the number of bits per weight.
    #[serde(default)]
    pub bits: Option<usize>,
    /// Declares the quantization method.
    #[serde(default)]
    pub quant_method: Option<String>,
    /// Declares the quantization format.
    #[serde(default)]
    pub fmt: Option<String>,
    /// Keeps the unknown fields of the source file.
    #[serde(default, flatten)]
    pub extra: HashMap<String, serde_json::Value>,
}

#[derive(Debug, Deserialize)]
/// Represents the raw configuration read from JSON.
pub struct RawModelConfig {
    #[serde(default)]
    pub(super) model_type: String,
    #[serde(default)]
    pub(super) text_config: Option<serde_json::Value>,
    #[serde(default)]
    pub(super) quantization: Option<QuantConfig>,
    #[serde(default)]
    pub(super) quantization_config: Option<QuantConfig>,
    #[serde(flatten)]
    pub(super) rest: serde_json::Value,
}

fn deserialize_token_ids<'de, D>(deserializer: D) -> std::result::Result<Vec<usize>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<serde_json::Value>::deserialize(deserializer)?;
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    match value {
        serde_json::Value::Null => Ok(Vec::new()),
        serde_json::Value::Number(n) => n
            .as_u64()
            .and_then(|id| usize::try_from(id).ok())
            .map(|id| vec![id])
            .ok_or_else(|| serde::de::Error::custom("eos_token_id invalide")),
        serde_json::Value::Array(items) => items
            .into_iter()
            .map(|item| match item {
                serde_json::Value::Number(n) => n
                    .as_u64()
                    .and_then(|id| usize::try_from(id).ok())
                    .ok_or_else(|| serde::de::Error::custom("eos_token_id invalide")),
                _ => Err(serde::de::Error::custom("eos_token_id is not numeric")),
            })
            .collect(),
        _ => Err(serde::de::Error::custom(
            "eos_token_id must be a number or a list",
        )),
    }
}
