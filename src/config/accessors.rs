use super::resolve::bf16_round;
use super::types::{ModelConfig, RawModelConfig, RopeScalingConfig};
use crate::decoder::layer_plan::LoaderLayerFields;
use crate::{InferError, Result};
use std::path::Path;

impl RopeScalingConfig {
    /// Returns the effective scaling type.
    ///
    /// Same resolution as mlx_lm's `initialize_rope`: the legacy
    /// `type` key wins over `rope_type`, defaulting to `default` (no scaling).
    #[must_use]
    pub fn scaling_type(&self) -> &str {
        self.legacy_type
            .as_deref()
            .or(self.rope_type.as_deref())
            .unwrap_or("default")
    }
}

impl ModelConfig {
    /// Loads and normalizes a configuration from a JSON file.
    ///
    /// # Errors
    ///
    /// Returns an error if reading, JSON parsing or validation fails.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|source| InferError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let raw: RawModelConfig =
            serde_json::from_reader(file).map_err(|source| InferError::Json {
                path: path.to_path_buf(),
                source,
            })?;
        raw.resolve()
    }

    #[must_use]
    /// Returns the dimension of an attention head.
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads)
    }

    #[must_use]
    /// Returns the number of RoPE dimensions.
    pub fn rope_dims(&self) -> usize {
        match self.partial_rotary_factor {
            Some(factor) => (self.head_dim() as f32 * factor) as usize,
            None => self.head_dim(),
        }
    }

    #[must_use]
    /// Returns the effective MLP intermediate dimension.
    pub fn mlp_intermediate_size(&self) -> usize {
        if self.intermediate_size > 0 {
            self.intermediate_size
        } else {
            self.moe_intermediate_size.unwrap_or(0)
        }
    }

    #[must_use]
    /// Tells whether the model alternates linear attention and full attention.
    pub fn is_hybrid(&self) -> bool {
        self.full_attention_interval.is_some()
    }

    #[must_use]
    /// Tells whether a layer uses full attention.
    pub fn is_full_attention_layer(&self, layer_index: usize) -> bool {
        match self.full_attention_interval {
            Some(interval) if interval > 0 => (layer_index + 1).is_multiple_of(interval),
            _ => true,
        }
    }

    #[must_use]
    /// Tells whether the configuration describes a MoE.
    pub fn is_moe(&self) -> bool {
        self.model_type.contains("moe") || self.num_experts.unwrap_or(0) > 0
    }

    #[must_use]
    /// Tells whether the model follows a Gemma architecture.
    pub fn is_gemma(&self) -> bool {
        self.model_type.starts_with("gemma")
    }

    #[must_use]
    /// Tells whether the configuration follows the text-only Gemma 4 architecture.
    pub fn is_gemma4(&self) -> bool {
        matches!(
            self.model_type.as_str(),
            "gemma4" | "gemma4_text" | "gemma4_unified" | "gemma4_unified_text"
        )
    }

    #[must_use]
    /// Tells whether this is a Llama 3.x (`model_type` `llama`, header-based template).
    pub fn is_llama(&self) -> bool {
        self.model_type == "llama"
    }

    #[must_use]
    /// Tells whether this is a dense Mistral (`model_type` `mistral`, `[INST]` template).
    pub fn is_mistral(&self) -> bool {
        self.model_type == "mistral"
    }

    #[must_use]
    /// Tells whether the configuration follows the flint architecture (RecursiveSI).
    pub fn is_flint(&self) -> bool {
        self.model_type == "flint"
    }

    #[must_use]
    /// Tells whether the layer carries a dense MLP in a MoE model.
    pub fn is_mlp_only_layer(&self, layer_index: usize) -> bool {
        self.mlp_only_layers.contains(&layer_index)
    }

    #[must_use]
    /// Tells whether attention layers carry a learned per-head sink
    /// (`self_attn.softmax_offset`). Only flint declares one.
    pub fn has_attention_sinks(&self) -> bool {
        self.is_flint()
    }

    /// Returns the declared MoE router score function.
    ///
    /// # Errors
    ///
    /// Returns an error if the declared function is not implemented.
    pub fn router_score(&self) -> Result<crate::RouterScore> {
        match self.router_score_function.as_deref() {
            // Default of `FlintConfig` in the reference: sigmoid; softmax
            // for all other families.
            None if self.is_flint() => Ok(crate::RouterScore::Sigmoid),
            None | Some("softmax") => Ok(crate::RouterScore::Softmax),
            Some("sigmoid") => Ok(crate::RouterScore::Sigmoid),
            Some(other) => Err(InferError::Config(format!(
                "router_score_function {other} is unsupported (expected softmax or sigmoid)"
            ))),
        }
    }

    #[must_use]
    /// Tells whether the shared expert is weighted by `shared_expert_gate`.
    ///
    /// flint adds its shared expert as is: a simulated zero gate
    /// would give `sigmoid(0) = 0.5`, hence an explicit variant.
    pub fn shared_expert_gated(&self) -> bool {
        !self.is_flint()
    }

    #[must_use]
    /// Tells whether the declared layer is a Gemma 4 global layer.
    ///
    /// The loader's historical classification depends on the label,
    /// with no guard on the model family.
    pub fn is_gemma4_full_layer(&self, layer_index: usize) -> bool {
        LoaderLayerFields::build(self, layer_index).gemma_full
    }

    #[must_use]
    /// Tells whether the declared layer is a Gemma 4 local layer.
    ///
    /// The loader's historical classification depends on the label,
    /// with no guard on the model family.
    pub fn is_gemma4_sliding_layer(&self, layer_index: usize) -> bool {
        LoaderLayerFields::build(self, layer_index).gemma_sliding
    }

    #[must_use]
    /// Returns the effective head dimension of the layer.
    pub fn layer_head_dim(&self, layer_index: usize) -> usize {
        LoaderLayerFields::build(self, layer_index).head_dim()
    }

    #[must_use]
    /// Returns the effective number of K/V heads of the layer.
    pub fn layer_num_key_value_heads(&self, layer_index: usize) -> usize {
        LoaderLayerFields::build(self, layer_index).kv_heads
    }

    #[must_use]
    /// Returns the rotated RoPE dimensions of the layer.
    pub fn layer_rope_dims(&self, layer_index: usize) -> usize {
        LoaderLayerFields::build(self, layer_index).rope_dims()
    }

    #[must_use]
    /// Tells whether the MLP activation is a tanh-approximated GeLU (Gemma).
    pub fn uses_gelu_tanh(&self) -> bool {
        self.hidden_activation
            .as_deref()
            .or(self.hidden_act.as_deref())
            .is_some_and(|act| act.contains("gelu"))
    }

    #[must_use]
    /// Returns the multiplicative scale of RoPE positions (`1/factor`), or `None`.
    ///
    /// Only the `linear` type stretches positions (`scale = 1/factor`, as in the
    /// `initialize_rope` of mlx_lm: Gemma 3 ≥4B, linear ×8 on global
    /// layers). `default`, `null`, absent or an invalid factor → `None`
    /// (raw positions, byte-identical); other types (yarn, llama3…)
    /// also return `None`; any refusal is the loader's job.
    pub fn rope_position_scale(&self) -> Option<f32> {
        let scaling = self.rope_scaling.as_ref()?;
        if scaling.scaling_type() != "linear" {
            return None;
        }
        scaling
            .factor
            .filter(|factor| factor.is_finite() && *factor > 0.0)
            .map(|factor| 1.0 / factor)
    }

    #[must_use]
    /// Returns the `llama3` scaling parameters, or `None` for any other type.
    ///
    /// Defaults from transformers and mlx-lm for absent keys
    /// (low 1, high 4, context 8192); the loader validates them.
    pub fn rope_llama3_scaling(&self) -> Option<crate::rope::Llama3RopeScaling> {
        let scaling = self.rope_scaling.as_ref()?;
        (scaling.scaling_type() == "llama3").then(|| crate::rope::Llama3RopeScaling {
            factor: scaling.factor.unwrap_or(f32::NAN),
            low_freq_factor: scaling.low_freq_factor.unwrap_or(1.0),
            high_freq_factor: scaling.high_freq_factor.unwrap_or(4.0),
            original_max_position_embeddings: scaling
                .original_max_position_embeddings
                .unwrap_or(8192) as f32,
        })
    }

    #[must_use]
    /// Returns the scale factor of the input embeddings (`√hidden` for Gemma).
    ///
    /// The scale is rounded to bf16 as in the reference implementations
    /// (HF and mlx_lm cast `hidden_size**0.5` to the model's bf16 dtype):
    /// this is the constant seen during training, not the exact f32 `√hidden`.
    pub fn embed_scale(&self) -> Option<f32> {
        self.is_gemma()
            .then(|| bf16_round((self.hidden_size as f32).sqrt()))
    }
}
