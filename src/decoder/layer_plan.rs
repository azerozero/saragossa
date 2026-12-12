//! Per-layer decisions frozen at load time, without validating the weights.
//!
//! Missing dimensions stay optional: assembly keeps its
//! inference from Q and the resident paths produce their errors at the
//! same place as before. The assembled and resident classifications are distinct.

use super::*;
use std::fmt;
use std::ops::Deref;

#[derive(Clone)]
pub(crate) struct ModelPlan {
    pub(crate) layers: Vec<LayerPlan>,
    pub(crate) fingerprint: String,
    pub(crate) attention_sinks: bool,
}

// The fingerprint does not take part in its own Debug: the hash is that
// of the full plan shown, with no circular dependency or provisional state.
impl fmt::Debug for ModelPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelPlan")
            .field("layers", &self.layers)
            .field("attention_sinks", &self.attention_sinks)
            .finish()
    }
}

impl ModelPlan {
    pub(crate) fn build(config: &CausalDecoderConfig) -> Self {
        let mut plan = Self {
            layers: (0..config.num_hidden_layers)
                .map(|index| LayerPlan::build(config, index))
                .collect(),
            fingerprint: String::new(),
            attention_sinks: config.attention_sinks,
        };
        plan.fingerprint = format!("{:x}", md5::compute(format!("{plan:?}")));
        plan
    }

    pub(super) fn log(&self) {
        let full = self.layers.iter().filter(|layer| layer.is_full()).count();
        let sliding = self
            .layers
            .iter()
            .filter(|layer| layer.resident.sliding_window.is_some())
            .count();
        let nope = self
            .layers
            .iter()
            .filter(|layer| layer.resident.no_rope)
            .count();
        eprintln!(
            "model_plan layers={} full={} linear={} sliding={} nope={} sinks={} fingerprint={}",
            self.layers.len(),
            full,
            self.layers.len() - full,
            sliding,
            nope,
            self.attention_sinks,
            self.fingerprint
        );
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LayerPlan {
    pub(crate) index: usize,
    pub(crate) mixer: MixerPlan,
    pub(crate) resident_full: bool,
    pub(crate) dense_mlp_expected: Option<bool>,
    // The resident path uses the configured dimensions even if the interval
    // picks Linear at assembly (contradictory Gemma 4 configuration).
    pub(crate) resident: FullPlan,
}

#[derive(Clone, Debug)]
pub(crate) enum MixerPlan {
    Full(FullPlan),
    Linear,
}

#[derive(Clone, Copy)]
pub(crate) struct FullPlan {
    pub(crate) head_dim: Option<usize>,
    pub(crate) kv_heads: usize,
    pub(crate) kv_dim: Option<usize>,
    pub(crate) rope_dims: Option<usize>,
    // None keeps the fallback on the head_dim inferred during assembly.
    pub(crate) rope_frequency_dim: Option<usize>,
    pub(crate) rope_theta_override: Option<f32>,
    pub(crate) rope_position_scale: Option<f32>,
    pub(crate) sliding_window: Option<usize>,
    pub(crate) no_rope: bool,
    pub(crate) v_shared_with_k: bool,
    pub(crate) gemma_full: bool,
    pub(crate) gemma_sliding: bool,
    pub(crate) local_sliding: bool,
    pub(crate) q_heads: usize,
    pub(crate) query_pre_attn_scalar: Option<f32>,
    pub(crate) attn_output_gate: bool,
}

// These descriptive fields take part in Debug even without being read by an executor.
impl fmt::Debug for FullPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FullPlan")
            .field("head_dim", &self.head_dim)
            .field("kv_heads", &self.kv_heads)
            .field("kv_dim", &self.kv_dim)
            .field("rope_dims", &self.rope_dims)
            .field("rope_frequency_dim", &self.rope_frequency_dim)
            .field("rope_theta_override", &self.rope_theta_override)
            .field("rope_position_scale", &self.rope_position_scale)
            .field("sliding_window", &self.sliding_window)
            .field("no_rope", &self.no_rope)
            .field("v_shared_with_k", &self.v_shared_with_k)
            .field("gemma_full", &self.gemma_full)
            .field("gemma_sliding", &self.gemma_sliding)
            .field("local_sliding", &self.local_sliding)
            .field("q_heads", &self.q_heads)
            .field("query_pre_attn_scalar", &self.query_pre_attn_scalar)
            .field("attn_output_gate", &self.attn_output_gate)
            .finish()
    }
}

impl LayerPlan {
    pub(crate) fn build(config: &CausalDecoderConfig, index: usize) -> Self {
        let resolver = LayerResolver(config);
        let head_dim = resolver.layer_head_dim(index).ok();
        let kv_heads = resolver.layer_num_key_value_heads(index);
        let gemma_full = resolver.is_gemma4_full_layer(index);
        let gemma_sliding = resolver.is_gemma4_sliding_layer(index);
        // Only resolves the option choice; unwrap_or(head_dim) stays
        // deferred until the dimension (configured or inferred) exists.
        let rope_dims = if gemma_full {
            config.rope_full_dims
        } else if gemma_sliding {
            config.rope_sliding_dims
        } else {
            config.rope_dims
        };
        let full = FullPlan {
            head_dim,
            kv_heads,
            kv_dim: head_dim.and_then(|dim| kv_heads.checked_mul(dim)),
            rope_dims,
            rope_frequency_dim: if gemma_full { None } else { rope_dims },
            rope_theta_override: resolver.layer_rope_theta_override(index),
            rope_position_scale: resolver.layer_rope_position_scale(index),
            sliding_window: resolver.layer_sliding_window(index),
            no_rope: resolver.is_no_rope_layer(index),
            v_shared_with_k: config.attention_k_eq_v && gemma_full,
            gemma_full,
            gemma_sliding,
            local_sliding: resolver.is_local_sliding_layer(index),
            q_heads: config.num_attention_heads,
            query_pre_attn_scalar: config.query_pre_attn_scalar,
            attn_output_gate: config.attn_output_gate,
        };
        Self {
            index,
            mixer: if resolver.is_full_attention_layer(index) {
                MixerPlan::Full(full)
            } else {
                MixerPlan::Linear
            },
            resident_full: resolver.is_resident_full_attention_layer(index),
            dense_mlp_expected: (!config.mlp_only_layers.is_empty())
                .then(|| config.mlp_only_layers.contains(&index)),
            resident: full,
        }
    }

    pub(crate) fn is_full(&self) -> bool {
        matches!(self.mixer, MixerPlan::Full(_))
    }
}

impl FullPlan {
    pub(crate) fn head_dim(&self) -> Result<usize> {
        self.head_dim
            .ok_or_else(|| InferError::Dimension("head_dim missing".to_string()))
    }

    pub(crate) fn rope_dims(&self, head_dim: usize) -> usize {
        self.rope_dims.unwrap_or(head_dim)
    }

    pub(crate) fn rope_frequency_dim(&self, head_dim: usize) -> usize {
        self.rope_frequency_dim.unwrap_or(head_dim)
    }

    #[cfg(gpu_metal)]
    pub(crate) fn kv_dim(&self) -> Result<usize> {
        self.head_dim()?;
        self.kv_dim
            .ok_or_else(|| InferError::Dimension("resident kv_dim overflows".to_string()))
    }

    #[cfg(gpu_metal)]
    pub(crate) fn resident_full_attn_layer_dims(
        &self,
        hidden: usize,
        position: usize,
        eps: f32,
        theta: f32,
    ) -> Result<FullAttnLayerDims> {
        let head_dim = self.head_dim()?;
        Ok(FullAttnLayerDims {
            hidden,
            q_heads: self.q_heads,
            kv_heads: self.kv_heads,
            head_dim,
            attn_scalar: self.query_pre_attn_scalar.unwrap_or(head_dim as f32),
            // NoPE keeps the fused kernel's QK-RMSNorm and skips the rotation.
            rope_dims: if self.no_rope {
                0
            } else {
                self.rope_dims(head_dim)
            },
            rope_frequency_dim: self.rope_frequency_dim(head_dim),
            position,
            window_start: 0,
            eps,
            theta: self.rope_theta_override.unwrap_or(theta),
            attn_output_gate: self.attn_output_gate,
        })
    }
}

// Transitional resolver at load time: the historical bodies stay here
// to keep their guards, priorities and fallbacks exactly.
struct LayerResolver<'a>(&'a CausalDecoderConfig);
impl Deref for LayerResolver<'_> {
    type Target = CausalDecoderConfig;
    fn deref(&self) -> &Self::Target {
        self.0
    }
}
impl LayerResolver<'_> {
    fn layer_kind(&self, layer_index: usize) -> Option<&str> {
        self.layer_types.get(layer_index).map(String::as_str)
    }

    fn is_gemma4_full_layer(&self, layer_index: usize) -> bool {
        // GUARD: `full_attention` is also a layer type of qwen3_5_moe
        // (hybrid Qwen3.5/3.6). Without the `is_gemma4` flag, these
        // layers were treated as Gemma, giving full RoPE (`rope_dims = head_dim`) instead of the
        // correct partial RoPE, corrupting Q/K and therefore the attention.
        self.is_gemma4 && self.layer_kind(layer_index) == Some("full_attention")
    }

    fn is_gemma4_sliding_layer(&self, layer_index: usize) -> bool {
        self.is_gemma4 && self.layer_kind(layer_index) == Some("sliding_attention")
    }

    fn is_full_attention_layer(&self, layer_index: usize) -> bool {
        match self.full_attention_interval {
            Some(interval) if interval > 0 => (layer_index + 1).is_multiple_of(interval),
            _ => true,
        }
    }

    fn is_resident_full_attention_layer(&self, layer_index: usize) -> bool {
        if self.is_gemma4 {
            self.is_gemma4_full_layer(layer_index) || self.is_gemma4_sliding_layer(layer_index)
        } else {
            self.is_full_attention_layer(layer_index)
        }
    }

    /// Tells whether a layer is local (sliding-window) in the Gemma 3 pattern.
    ///
    /// Gemma 3 alternates local and global layers: one global layer every
    /// `sliding_window_pattern` layers (the `pattern`-th), local otherwise.
    /// Without a declared pattern, no layer is local.
    fn is_local_sliding_layer(&self, layer_index: usize) -> bool {
        if !self.layer_types.is_empty() {
            // NOTE: Outside Gemma 2/3, the label is enough (flint); Gemma 4 goes
            // through the same label. Only Gemma 3 keeps its historical pattern.
            return (self.is_gemma4 || self.sliding_from_layer_types)
                && self.layer_kind(layer_index) == Some("sliding_attention");
        }
        matches!(
            self.sliding_window_pattern,
            Some(pattern) if pattern > 0 && !(layer_index + 1).is_multiple_of(pattern)
        )
    }

    fn layer_head_dim(&self, layer_index: usize) -> Result<usize> {
        let head_dim = if self.is_gemma4_full_layer(layer_index) {
            self.global_head_dim.or(self.head_dim)
        } else {
            self.head_dim
        };
        head_dim.ok_or_else(|| InferError::Dimension("head_dim missing".to_string()))
    }

    fn layer_num_key_value_heads(&self, layer_index: usize) -> usize {
        if self.is_gemma4_full_layer(layer_index) {
            self.num_global_key_value_heads
                .unwrap_or(self.num_key_value_heads)
        } else {
            self.num_key_value_heads
        }
    }

    /// Tells whether the layer skips RoPE (NoPE) while keeping the QK-RMSNorm.
    fn is_no_rope_layer(&self, layer_index: usize) -> bool {
        self.no_rope_layers.contains(&layer_index)
    }

    /// Returns the local RoPE base of a Gemma 3 layer, or `None` (global base).
    ///
    /// Local layers use `rope_local_base_freq`, global ones
    /// `rope_theta`. Outside Gemma 3 it returns `None` and the single `rope_theta` base
    /// applies (byte-identical).
    fn layer_rope_theta_override(&self, layer_index: usize) -> Option<f32> {
        if self.is_gemma4_full_layer(layer_index) {
            return self.rope_full_base_freq.or(self.rope_theta);
        }
        self.rope_local_base_freq
            .filter(|_| self.is_local_sliding_layer(layer_index))
    }

    /// Returns the attention window of a local Gemma 3 layer, or `None`.
    ///
    /// Only the local layers of the `sliding_window_pattern` pattern restrict
    /// their attention to the last `sliding_window` tokens; global layers
    /// (and all non-Gemma models) attend over the whole context.
    fn layer_sliding_window(&self, layer_index: usize) -> Option<usize> {
        self.sliding_window
            .filter(|window| *window > 0 && self.is_local_sliding_layer(layer_index))
    }

    /// Returns the RoPE position scale of a layer, or `None` (raw positions).
    ///
    /// Gemma 3 >=4B only stretches the global layers (linear x8): the local
    /// layers of the sliding pattern keep their raw positions on
    /// `rope_local_base_freq`, like `initialize_rope` of mlx_lm. Without a sliding
    /// pattern (historical linear, Llama 2 style), the scale applies everywhere.
    fn layer_rope_position_scale(&self, layer_index: usize) -> Option<f32> {
        if !self.layer_types.is_empty() {
            return None;
        }
        self.rope_position_scale
            .filter(|_| !self.is_local_sliding_layer(layer_index))
    }
}

/// Loader view: the old Gemma labels had no family guard.
/// It stays distinct from the decoder view, including for the
/// dimension and RoPE factor fallbacks.
#[derive(Clone, Copy)]
pub(crate) struct LoaderLayerPlan {
    pub(crate) full: bool,
    fields: LoaderLayerFields,
}

/// Fields shared by the public facades and the loader plan.
/// Their construction computes neither the attention interval nor the fallback
/// division, to keep the historical accesses even out of range.
#[derive(Clone, Copy)]
pub(crate) struct LoaderLayerFields {
    pub(crate) gemma_full: bool,
    pub(crate) gemma_sliding: bool,
    pub(crate) v_shared_with_k: bool,
    pub(crate) kv_heads: usize,
    head_dim: Option<usize>,
    hidden_size: usize,
    num_attention_heads: usize,
    rope_factor: Option<f32>,
}

// These descriptive fields take part in Debug even without being read by an executor.
impl fmt::Debug for LoaderLayerPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoaderLayerPlan")
            .field("full", &self.full)
            .field("gemma_full", &self.gemma_full)
            .field("gemma_sliding", &self.gemma_sliding)
            .field("v_shared_with_k", &self.v_shared_with_k)
            .field("kv_heads", &self.kv_heads)
            .field("head_dim", &self.head_dim)
            .field("hidden_size", &self.hidden_size)
            .field("num_attention_heads", &self.num_attention_heads)
            .field("rope_factor", &self.rope_factor)
            .finish()
    }
}

impl LoaderLayerPlan {
    pub(crate) fn build(config: &ModelConfig, index: usize) -> Self {
        Self {
            full: config.is_full_attention_layer(index),
            fields: LoaderLayerFields::build(config, index),
        }
    }
}

impl Deref for LoaderLayerPlan {
    type Target = LoaderLayerFields;

    fn deref(&self) -> &Self::Target {
        &self.fields
    }
}

impl LoaderLayerFields {
    pub(crate) fn build(config: &ModelConfig, index: usize) -> Self {
        let gemma_full = config
            .layer_types
            .get(index)
            .is_some_and(|kind| kind == "full_attention");
        let gemma_sliding = config
            .layer_types
            .get(index)
            .is_some_and(|kind| kind == "sliding_attention");
        Self {
            gemma_full,
            gemma_sliding,
            v_shared_with_k: config.attention_k_eq_v && gemma_full,
            head_dim: if gemma_full {
                config.global_head_dim.or(config.head_dim)
            } else {
                config.head_dim
            },
            hidden_size: config.hidden_size,
            num_attention_heads: config.num_attention_heads,
            kv_heads: if gemma_full {
                config
                    .num_global_key_value_heads
                    .unwrap_or(config.num_key_value_heads)
            } else {
                config.num_key_value_heads
            },
            rope_factor: if gemma_full {
                config
                    .rope_full_partial_rotary_factor
                    .or(config.partial_rotary_factor)
            } else if gemma_sliding {
                config
                    .rope_sliding_partial_rotary_factor
                    .or(config.partial_rotary_factor)
            } else {
                config.partial_rotary_factor
            },
        }
    }

    pub(crate) fn head_dim(&self) -> usize {
        // Keeps the fallback at the point of use: decoder_specs did not ask for it.
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads)
    }

    pub(crate) fn rope_dims(&self) -> usize {
        let head_dim = self.head_dim();
        self.rope_factor
            .map_or(head_dim, |value| (head_dim as f32 * value) as usize)
    }
}
