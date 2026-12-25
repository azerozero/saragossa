//! Loading of Qwen weights from safetensors and configuration.

use crate::decoder::layer_plan::LoaderLayerPlan;
use crate::{
    decoder::DecoderTensor,
    memory_guard::{estimate_paths_bytes, MemoryGuard},
    safetensor::{bytes_to_dense_f32, tensor_from_safetensor_parts},
    AffineQuantizedTensor, CausalDecoder, InferError, LinearWeight, ModelAssets, ModelConfig,
    QuantConfig, Result, Tensor, WeightCatalog,
};
use safetensors::Dtype;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const REQUIRED_DECODER_WEIGHTS: &[&str] = &["embed_tokens.weight", "norm.weight"];

/// Target key of the LM head, shared between loading and contract checking.
const LM_HEAD_WEIGHT: &str = "lm_head.weight";

/// Target key of the input embeddings, source of the LM head tying.
const EMBED_TOKENS_WEIGHT: &str = "embed_tokens.weight";

const FULL_ATTENTION_LAYER_WEIGHTS: &[&str] = &[
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
];

const LINEAR_ATTENTION_LAYER_WEIGHTS: &[&str] = &[
    "input_layernorm.weight",
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight",
    "linear_attn.in_proj_b.weight",
    "linear_attn.in_proj_a.weight",
    "linear_attn.out_proj.weight",
    "linear_attn.conv1d.weight",
    "linear_attn.A_log",
    "linear_attn.dt_bias",
    "linear_attn.norm.weight",
];

const OPTIONAL_LAYER_WEIGHTS: &[&str] = &[
    "self_attn.q_proj.bias",
    "self_attn.k_proj.bias",
    "self_attn.v_proj.bias",
    "self_attn.o_proj.bias",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "mlp.gate_proj.bias",
    "mlp.up_proj.bias",
    "mlp.down_proj.bias",
    "lm_head.bias",
];

const MLP_LAYER_WEIGHTS: &[&str] = &[
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
];

// Gemma's double feed-forward norm (wraps the MLP, in addition to the shared
// post_attention_layernorm).
const GEMMA_FFN_NORM_WEIGHTS: &[&str] = &[
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
];

const GEMMA4_PARALLEL_MOE_WEIGHTS: &[&str] = &[
    "router.proj.weight",
    "router.scale",
    "router.per_expert_scale",
    "experts.switch_glu.gate_proj.weight",
    "experts.switch_glu.up_proj.weight",
    "experts.switch_glu.down_proj.weight",
    "pre_feedforward_layernorm_2.weight",
    "post_feedforward_layernorm_1.weight",
    "post_feedforward_layernorm_2.weight",
];

const MOE_LAYER_WEIGHTS: &[&str] = &[
    "post_attention_layernorm.weight",
    "mlp.gate.weight",
    "mlp.switch_mlp.gate_proj.weight",
    "mlp.switch_mlp.up_proj.weight",
    "mlp.switch_mlp.down_proj.weight",
];

const SHARED_EXPERT_GATE_WEIGHT: &str = "mlp.shared_expert_gate.weight";

const SHARED_EXPERT_LAYER_WEIGHTS: &[&str] = &[
    SHARED_EXPERT_GATE_WEIGHT,
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
];

// Mandatory attention tensors of models with sinks (flint).
const FLINT_ATTENTION_LAYER_WEIGHTS: &[&str] = &[
    "self_attn.softmax_offset",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
];

use crate::safetensor::FP8_SCALE_BLOCK;

struct DecoderLoadContext<'a> {
    #[cfg(gpu_metal)]
    metal: Option<&'a crate::MetalExecutor>,
    /// LoRA adapter to merge into the targeted weights, see [`lora`].
    lora: Option<&'a LoraAdapter>,
    guard: Option<&'a MemoryGuard>,
}

impl DecoderLoadContext<'_> {
    fn cpu() -> Self {
        Self {
            #[cfg(gpu_metal)]
            metal: None,
            lora: None,
            guard: None,
        }
    }

    #[cfg(gpu_metal)]
    fn metal(executor: &crate::MetalExecutor) -> DecoderLoadContext<'_> {
        DecoderLoadContext {
            metal: Some(executor),
            lora: None,
            guard: None,
        }
    }
}

impl<'a> DecoderLoadContext<'a> {
    fn with_guard(self, guard: &'a MemoryGuard) -> Self {
        Self {
            guard: Some(guard),
            ..self
        }
    }

    fn with_lora(self, lora: &'a LoraAdapter) -> Self {
        Self {
            lora: Some(lora),
            ..self
        }
    }
}

pub mod lora;
pub mod olala;
mod quantized;
pub mod qwen4_exp;
mod shape_validation;
pub mod vision;

pub use self::lora::LoraAdapter;
#[cfg(test)]
use self::quantized::apply_fp8_scales;
use self::quantized::{
    is_fp8_weight, packed_u32_entry, quantized_contract_shape, tensor_from_entry,
    validate_dense_contract_dtype, validate_optional_fp8_scale_inv,
};
use self::shape_validation::{validate_decoder_meta_shapes, validate_decoder_shapes};

/// Backward-compatible alias of [`DecoderContract`].
pub type QwenDecoderContract = DecoderContract;

/// Header-only validation summary of a causal decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderContract {
    /// Recognized and validated vision tensors, excluded from text loading.
    pub vision_tensor_count: usize,
    /// Number of safetensors shards inspected.
    pub shard_count: usize,
    /// Number of tensors cataloged in the safetensors headers.
    pub catalog_tensors: usize,
    /// Number of mandatory specs expected by the config.
    pub required_specs: usize,
    /// Number of optional specs known to the loader.
    pub optional_specs: usize,
    /// Number of specs present in the headers.
    pub present_specs: usize,
    /// The config announces at least one MTP layer.
    pub mtp_declared: bool,
    /// A usable MTP sidecar is present (`mtp.fc.weight` + `mtp.*` tensors).
    pub mtp_weights_present: bool,
    /// Number of MTP tensors detected in the sidecar.
    pub mtp_tensor_count: usize,
}

/// Loads a causal decoder from local assets.
///
/// Generic for the SwiGLU + RMSNorm + RoPE + GQA family (Qwen, Llama,
/// Mistral, Mixtral): the features (MoE, hybrid linear attention, q/k-norm,
/// biases, embedding tying) are detected from the config and the presence
/// of the weights, with no `model_type` assumption.
///
/// # Errors
///
/// Returns an error if the model falls outside the minimal supported scope.
pub fn load_causal_decoder(assets: &ModelAssets) -> Result<CausalDecoder> {
    load_causal_decoder_from_shards(&assets.config, &assets.shards, &assets.catalog)
}

/// Loads a decoder, directly creating the shared quantized payloads.
///
/// # Errors
///
/// Returns an error if the weights are invalid or if the Metal allocation fails.
#[cfg(gpu_metal)]
pub fn load_causal_decoder_for_metal(
    assets: &ModelAssets,
    executor: &crate::MetalExecutor,
) -> Result<CausalDecoder> {
    load_causal_decoder_from_shards_for_metal(
        &assets.config,
        &assets.shards,
        &assets.catalog,
        executor,
    )
}

/// Loads a CPU decoder, merging `lora` into the weights it targets.
///
/// # Errors
///
/// Returns an error if an adapter module matches no unquantized base weight
/// of the same shape, or if loading fails.
pub fn load_causal_decoder_with_lora(
    assets: &ModelAssets,
    lora: &LoraAdapter,
) -> Result<CausalDecoder> {
    load_from_shards_with_context(
        &assets.config,
        &assets.shards,
        &assets.catalog,
        &DecoderLoadContext::cpu().with_lora(lora),
    )
}

/// Loads a Metal decoder, merging `lora` into the weights it targets.
/// The base must be unquantized (BF16, F16 or F32). A BF16 base keeps
/// its single-copy bf16 storage after the merge; F16 and F32 stay in f32.
///
/// # Errors
///
/// Same errors as [`load_causal_decoder_with_lora`], plus the Metal allocation.
#[cfg(gpu_metal)]
pub fn load_causal_decoder_for_metal_with_lora(
    assets: &ModelAssets,
    executor: &crate::MetalExecutor,
    lora: &LoraAdapter,
) -> Result<CausalDecoder> {
    load_from_shards_with_context(
        &assets.config,
        &assets.shards,
        &assets.catalog,
        &DecoderLoadContext::metal(executor).with_lora(lora),
    )
}

/// Loads a causal decoder under the memory guard.
///
/// # Errors
///
/// Returns an error if the model falls outside the scope or if the guard refuses.
pub fn load_causal_decoder_with_memory_guard(
    assets: &ModelAssets,
    guard: &MemoryGuard,
) -> Result<CausalDecoder> {
    load_causal_decoder_from_shards_with_memory_guard(
        &assets.config,
        &assets.shards,
        &assets.catalog,
        guard,
    )
}

/// Loads a single-copy Metal decoder under the memory guard.
///
/// # Errors
///
/// Returns an error if the weights are invalid or if the guard refuses.
#[cfg(gpu_metal)]
pub fn load_causal_decoder_for_metal_with_memory_guard(
    assets: &ModelAssets,
    executor: &crate::MetalExecutor,
    guard: &MemoryGuard,
) -> Result<CausalDecoder> {
    load_from_shards_with_context(
        &assets.config,
        &assets.shards,
        &assets.catalog,
        &DecoderLoadContext::metal(executor).with_guard(guard),
    )
}

/// Backward-compatible alias of [`load_causal_decoder`] (old Qwen-specific name).
///
/// # Errors
///
/// Returns an error if the model falls outside the minimal supported scope.
pub fn load_qwen_causal_decoder(assets: &ModelAssets) -> Result<CausalDecoder> {
    load_causal_decoder(assets)
}

/// Backward-compatible alias of [`load_causal_decoder_with_memory_guard`].
///
/// # Errors
///
/// Returns an error if the model falls outside the scope or if the guard refuses.
pub fn load_qwen_causal_decoder_with_memory_guard(
    assets: &ModelAssets,
    guard: &MemoryGuard,
) -> Result<CausalDecoder> {
    load_causal_decoder_with_memory_guard(assets, guard)
}

/// Checks the decoder contract without loading the weight payloads.
///
/// # Errors
///
/// Returns an error if a required weight, a shape or a dtype is incompatible.
pub fn verify_decoder_contract(assets: &ModelAssets) -> Result<DecoderContract> {
    let mut contract =
        verify_decoder_contract_from_shards(&assets.config, &assets.shards, &assets.catalog)?;
    contract.mtp_declared = assets.config.mtp_num_hidden_layers.unwrap_or(0) > 0;
    contract.mtp_weights_present = assets.mtp.is_available();
    contract.mtp_tensor_count = assets.mtp.tensor_count;
    Ok(contract)
}

/// Backward-compatible alias of [`verify_decoder_contract`].
///
/// # Errors
///
/// Returns an error if a required weight, a shape or a dtype is incompatible.
pub fn verify_qwen_decoder_contract(assets: &ModelAssets) -> Result<DecoderContract> {
    verify_decoder_contract(assets)
}

/// Checks a decoder contract from safetensors shards.
///
/// # Errors
///
/// Returns an error if the headers do not satisfy the decoder contract.
pub fn verify_decoder_contract_from_shards(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
) -> Result<DecoderContract> {
    validate_supported_config(config, catalog)?;
    let prefixes = QwenPrefixes::detect(catalog);
    let specs = decoder_specs(config, &prefixes, catalog);
    let headers = read_shard_headers(shards)?;
    let metas = decoder_contract_metas(config, &specs, &headers, catalog)?;
    validate_decoder_meta_shapes(config, &metas)?;
    let required_specs = specs.iter().filter(|spec| spec.required).count();
    let present_specs = metas.len();
    Ok(DecoderContract {
        vision_tensor_count: headers
            .iter()
            .flat_map(|header| header.tensors.keys())
            .filter(|name| vision::tensor_name(name).is_some())
            .count(),
        shard_count: shards.len(),
        catalog_tensors: catalog.tensor_count(),
        required_specs,
        optional_specs: specs.len().saturating_sub(required_specs),
        present_specs,
        mtp_declared: config.mtp_num_hidden_layers.unwrap_or(0) > 0,
        mtp_weights_present: false,
        mtp_tensor_count: 0,
    })
}

/// Backward-compatible alias of [`verify_decoder_contract_from_shards`].
///
/// # Errors
///
/// Returns an error if the headers do not satisfy the decoder contract.
pub fn verify_qwen_decoder_contract_from_shards(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
) -> Result<DecoderContract> {
    verify_decoder_contract_from_shards(config, shards, catalog)
}

/// Loads a causal decoder from safetensors shards.
///
/// # Errors
///
/// Returns an error if the expected weights are missing or are not F32/BF16/F16.
pub fn load_causal_decoder_from_shards(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
) -> Result<CausalDecoder> {
    load_from_shards_with_context(config, shards, catalog, &DecoderLoadContext::cpu())
}

fn load_from_shards_with_context(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
    context: &DecoderLoadContext<'_>,
) -> Result<CausalDecoder> {
    #[cfg(feature = "devtools")]
    let limit = crate::runtime_flags::dev_layer_limit(config.num_hidden_layers)?;
    #[cfg(not(feature = "devtools"))]
    let limit: Option<usize> = None;
    // Keep full-depth admission ahead of all header reads. A limited load
    // needs the native headers to count retained layers and shared tensors.
    let _full_reservation = context
        .guard
        .filter(|_| limit.is_none())
        .map(|guard| guard.reserve_allocation(estimate_paths_bytes(shards)))
        .transpose()
        .map_err(InferError::MemoryGuard)?;
    // NOTE: the adapter enters the identity of the snapshots, since a state of the
    // base does not serve the merged model. Its fingerprint covers the bytes
    // read and merged by `LoraAdapter::load`, never a re-read.
    let lora_sources = context.lora.map_or(&[][..], LoraAdapter::sources);
    let sources = crate::decoder::SnapshotSources::capture_with_read(
        shards.iter().map(PathBuf::as_path),
        lora_sources,
    );
    validate_supported_config(config, catalog)?;
    let prefixes = QwenPrefixes::detect(catalog);
    let headers = read_shard_headers(shards)?;
    #[cfg(feature = "devtools")]
    let limited = limit
        .map(|n| dev_decoder_config(config, &headers, catalog, &prefixes, n))
        .transpose()?;
    #[cfg(feature = "devtools")]
    let _prefix_reservation = context
        .guard
        .zip(limit)
        .map(|(guard, n)| guard.reserve_allocation(prefix_payload_bytes(&headers, &prefixes, n)))
        .transpose()
        .map_err(InferError::MemoryGuard)?;
    #[cfg(feature = "devtools")]
    let config = if let Some(prefix) = limited.as_ref() {
        crate::runtime_flags::report_dev_layer_limit(
            prefix.num_hidden_layers,
            config.num_hidden_layers,
        );
        prefix
    } else {
        config
    };
    let tensors = load_decoder_tensors_with_context(config, &headers, catalog, &prefixes, context)?;
    validate_decoder_shapes(config, &tensors)?;
    let hf_raw = qwen35_hf_raw(config, &tensors);
    let decoder = CausalDecoder::from_decoder_tensors(tensors, config.into())?
        .with_snapshot_sources(sources)
        .with_trunk_hf_raw_norms(hf_raw);
    Ok(match context.guard {
        Some(guard) => decoder.with_memory_guard(guard.clone()),
        None => decoder,
    })
}

#[cfg(feature = "devtools")]
fn prefix_payload_bytes(headers: &[ShardHeader], prefixes: &QwenPrefixes, n: usize) -> u64 {
    // Exclude only the omitted trunk layers, including their quantization
    // companions. Global tensors and sidecars keep their full byte counts.
    let layers = prefixes.source_for("layers.");
    headers
        .iter()
        .flat_map(|header| &header.tensors)
        .filter(|(name, _)| {
            name.strip_prefix(&layers)
                .and_then(|tail| tail.split_once('.'))
                .and_then(|(index, _)| index.parse::<usize>().ok())
                .is_none_or(|index| index < n)
        })
        .map(|(_, entry)| (entry.data_offsets[1] - entry.data_offsets[0]) as u64)
        .fold(0, u64::saturating_add)
}

#[cfg(feature = "devtools")]
fn dev_decoder_config(
    config: &ModelConfig,
    headers: &[ShardHeader],
    catalog: &WeightCatalog,
    prefixes: &QwenPrefixes,
    n: usize,
) -> Result<ModelConfig> {
    use crate::runtime_flags::DEV_LAYER_LIMIT;

    if !config.model_type.starts_with("qwen") && !config.is_gemma() {
        return Err(InferError::Config(format!(
            "{DEV_LAYER_LIMIT} is not supported for model type {}",
            config.model_type
        )));
    }
    // Validate the native inventory, including the omitted suffix, before
    // selecting the tensors to materialize. The plan, KV and recurrent state
    // then all derive from the same prefix. Keep MTP and the final norm intact.
    let specs = decoder_specs(config, prefixes, catalog);
    let metas = decoder_contract_metas(config, &specs, headers, catalog)?;
    validate_decoder_meta_shapes(config, &metas)?;
    let mut prefix = config.clone();
    prefix.num_hidden_layers = n;
    prefix.layer_types.truncate(n);
    Ok(prefix)
}

#[cfg(gpu_metal)]
fn load_causal_decoder_from_shards_for_metal(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
    executor: &crate::MetalExecutor,
) -> Result<CausalDecoder> {
    // NOTE: A model outside the per-op paths (flint, see
    // `CausalDecoderConfig::metal_unsupported_reason`) still loads:
    // its prefill stays on CPU and only the full resident decode uses Metal.
    load_from_shards_with_context(
        config,
        shards,
        catalog,
        &DecoderLoadContext::metal(executor),
    )
}

/// Loads a causal decoder from shards under the memory guard.
///
/// # Errors
///
/// Returns an error if the weights are invalid or if the guard refuses.
pub fn load_causal_decoder_from_shards_with_memory_guard(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
    guard: &MemoryGuard,
) -> Result<CausalDecoder> {
    load_from_shards_with_context(
        config,
        shards,
        catalog,
        &DecoderLoadContext::cpu().with_guard(guard),
    )
}

/// Backward-compatible alias of [`load_causal_decoder_from_shards`].
///
/// # Errors
///
/// Returns an error if the expected weights are missing or are not F32/BF16/F16.
pub fn load_qwen_causal_decoder_from_shards(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
) -> Result<CausalDecoder> {
    load_causal_decoder_from_shards(config, shards, catalog)
}

/// Backward-compatible alias of [`load_causal_decoder_from_shards_with_memory_guard`].
///
/// # Errors
///
/// Returns an error if the weights are invalid or if the guard refuses.
pub fn load_qwen_causal_decoder_from_shards_with_memory_guard(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
    guard: &MemoryGuard,
) -> Result<CausalDecoder> {
    load_causal_decoder_from_shards_with_memory_guard(config, shards, catalog, guard)
}

/// Requires attention (q/k/v/o) and MLP (gate/up/down) biases to be present on all
/// layers or absent everywhere, in line with `attention_bias`/`mlp_bias`.
///
/// The loader detects biases by presence: a partial bias, or one announced but
/// absent, would be ignored without an error. Check limited to Llama/Mistral and to
/// the families that declare a bias.
fn validate_bias_tensors(config: &ModelConfig, catalog: &WeightCatalog) -> Result<()> {
    let keys = catalog.keys();
    for (declared, field, suffixes) in [
        (
            config.attention_bias,
            "attention_bias",
            &[
                "self_attn.q_proj.bias",
                "self_attn.k_proj.bias",
                "self_attn.v_proj.bias",
                "self_attn.o_proj.bias",
            ][..],
        ),
        (
            config.mlp_bias,
            "mlp_bias",
            &[
                "mlp.gate_proj.bias",
                "mlp.up_proj.bias",
                "mlp.down_proj.bias",
            ][..],
        ),
    ] {
        if !(declared || config.is_llama() || config.is_mistral()) {
            continue;
        }
        let expected = config.num_hidden_layers * suffixes.len();
        let present = (0..config.num_hidden_layers)
            .flat_map(|layer| suffixes.iter().map(move |suffix| (layer, suffix)))
            .filter(|(layer, suffix)| {
                let tail = format!("layers.{layer}.{suffix}");
                keys.iter().any(|key| key.ends_with(&tail))
            })
            .count();
        let coherent = if declared {
            present == expected
        } else {
            present == 0
        };
        if !coherent {
            return Err(InferError::Config(format!(
                "{field}={declared} inconsistent with the bias tensors ({present}/{expected} present)"
            )));
        }
    }
    Ok(())
}

fn validate_supported_config(config: &ModelConfig, catalog: &WeightCatalog) -> Result<()> {
    if crate::runtime_flags::vision_enabled()? {
        vision::require_implementation(catalog)?;
    }
    // Gemma 2 declares a softcapping (tanh) of the attention scores and final
    // logits that the forward does not implement: refuse outright rather than generate
    // gibberish. Gemma 3 serializes these keys as `null` (qk-norm replaced the cap).
    if config.attn_logit_softcapping.is_some_and(|cap| cap != 0.0)
        || (!config.is_gemma4() && config.final_logit_softcapping.is_some_and(|cap| cap != 0.0))
    {
        return Err(InferError::Config(format!(
            "logit softcapping not supported (Gemma 2): attn={:?}, final={:?}",
            config.attn_logit_softcapping, config.final_logit_softcapping
        )));
    }
    validate_rope_scaling(config)?;
    // NOTE: the sliding window is not implemented for Llama/Mistral and
    // generation can exceed `max_position_embeddings`: any nonzero
    // `sliding_window` is refused (Mistral v0.3 declares it null).
    if let Some(window) = config
        .sliding_window
        .filter(|window| *window > 0 && (config.is_llama() || config.is_mistral()))
    {
        return Err(InferError::Config(format!(
            "sliding_window {window} not supported for Llama/Mistral"
        )));
    }
    // NOTE: The fused Metal paths (QK-norm + RoPE) read a frequency table
    // without llama3 scaling. Without QK-norm (Llama, Mistral), RoPE
    // stays on the scaled CPU table; no published model combines the two.
    if config.rope_llama3_scaling().is_some()
        && catalog
            .keys()
            .iter()
            .any(|key| key.ends_with("q_norm.weight"))
    {
        return Err(InferError::Config(
            "rope_scaling llama3 with QK-norm: fused Metal paths not wired".to_string(),
        ));
    }
    validate_bias_tensors(config, catalog)?;
    config.router_score()?;
    if config.router_expert_bias == Some(true) {
        return Err(InferError::Config(
            "router_expert_bias not supported (expert selection bias)".to_string(),
        ));
    }
    if config.is_flint() {
        validate_flint_config(config)?;
    }
    if let Some(quant) = &config.quantization {
        validate_affine_quantization(quant)?;
    }
    if config.is_hybrid() {
        validate_hybrid_config(config)?;
    }
    if let Some(layer) = first_layer_outside_config(catalog.keys(), config.num_hidden_layers) {
        return Err(InferError::Config(format!(
            "layer weight outside config: layer {layer}, num_hidden_layers={}",
            config.num_hidden_layers
        )));
    }
    Ok(())
}

/// Validates flint's per-layer description: attention types, window and
/// NoPE / dense MLP indices within bounds.
fn validate_flint_config(config: &ModelConfig) -> Result<()> {
    let layers = config.num_hidden_layers;
    if config.layer_types.len() != layers {
        return Err(InferError::Config(format!(
            "flint: layer_types has {} entries for {layers} layers",
            config.layer_types.len()
        )));
    }
    if let Some(kind) = config
        .layer_types
        .iter()
        .find(|kind| !matches!(kind.as_str(), "full_attention" | "sliding_attention"))
    {
        return Err(InferError::Config(format!(
            "flint: layer type {kind} not supported"
        )));
    }
    let has_sliding = config
        .layer_types
        .iter()
        .any(|kind| kind == "sliding_attention");
    if has_sliding && config.sliding_window.unwrap_or(0) == 0 {
        return Err(InferError::Config(
            "flint: sliding_attention layers without sliding_window".to_string(),
        ));
    }
    for (name, indices) in [
        ("no_rope_layer_indices", &config.no_rope_layer_indices),
        ("mlp_only_layers", &config.mlp_only_layers),
    ] {
        if let Some(layer) = indices.iter().find(|layer| **layer >= layers) {
            return Err(InferError::Config(format!(
                "flint: {name} contains layer {layer} outside the {layers} layers"
            )));
        }
    }
    Ok(())
}

/// Refuses the tensors that the loader would not consume (flint).
///
/// An ignored `softmax_offset` or `expert_bias` would give gibberish without an
/// error: any tensor outside the specs (and outside the affine scales/biases of a
/// spec weight) is an explicit error.
fn validate_no_orphan_tensors(
    config: &ModelConfig,
    specs: &[TensorSpec],
    entries: &HashMap<String, TensorEntryRef>,
) -> Result<()> {
    vision::validate_headers(config, entries)?;
    if !config.is_flint() {
        return Ok(());
    }
    let mut known = std::collections::HashSet::with_capacity(specs.len() * 3);
    for spec in specs {
        known.insert(spec.source.clone());
        // Affine scales and biases only for a weight that is actually packed.
        let packed = match entries.get(&spec.source) {
            Some(entry_ref) => packed_u32_entry(&entry_ref.entry, &spec.source)?.is_some(),
            None => false,
        };
        if let Some(base) = spec.source.strip_suffix(".weight").filter(|_| packed) {
            known.insert(format!("{base}.scales"));
            known.insert(format!("{base}.biases"));
        }
    }
    let mut orphans = entries
        .keys()
        .filter(|name| !known.contains(*name))
        .collect::<Vec<_>>();
    if orphans.is_empty() {
        return Ok(());
    }
    orphans.sort();
    Err(InferError::Config(format!(
        "{} tensors not consumed by the flint loader, e.g. {:?}",
        orphans.len(),
        orphans.iter().take(5).collect::<Vec<_>>()
    )))
}

/// Validates the `rope_scaling` section declared by the config.
///
/// Implemented types: `default`, `linear` (Gemma 3 ≥4B: ×8 on the positions of
/// global layers) and `llama3` (Llama 3.1+ frequency table). Any
/// other type (`yarn`, `longrope`, `dynamic`…) would produce a wrong RoPE without an
/// error: refused outright, like the Gemma 2 softcapping. Gemma accepts only
/// `default` and `linear`.
fn validate_rope_scaling(config: &ModelConfig) -> Result<()> {
    let Some(scaling) = config.rope_scaling.as_ref() else {
        return Ok(());
    };
    if let (Some(legacy), Some(modern)) = (&scaling.legacy_type, &scaling.rope_type) {
        if legacy != modern {
            return Err(InferError::Config(format!(
                "rope_scaling: type {legacy} and rope_type {modern} contradict each other"
            )));
        }
    }
    let scaling_type = scaling.scaling_type();
    if config.is_gemma() && !matches!(scaling_type, "linear" | "default") {
        return Err(InferError::Config(format!(
            "rope_scaling type {scaling_type} not supported for Gemma"
        )));
    }
    match scaling_type {
        "default" => Ok(()),
        "linear" if config.rope_position_scale().is_none() => Err(InferError::Config(format!(
            "rope_scaling linear without a usable factor: {:?}",
            scaling.factor
        ))),
        "linear" => Ok(()),
        "llama3" => {
            let valid = config.rope_llama3_scaling().is_some_and(|llama3| {
                let positive = |value: f32| value.is_finite() && value > 0.0;
                positive(llama3.factor)
                    && positive(llama3.low_freq_factor)
                    && positive(llama3.original_max_position_embeddings)
                    && llama3.high_freq_factor.is_finite()
                    && llama3.high_freq_factor > llama3.low_freq_factor
            });
            if valid {
                Ok(())
            } else {
                Err(InferError::Config(format!(
                    "invalid rope_scaling llama3 (factor > 0, high > low > 0, context > 0): {scaling:?}"
                )))
            }
        }
        other => Err(InferError::Config(format!(
            "rope_scaling type {other} not supported (default, linear, llama3)"
        ))),
    }
}

fn validate_hybrid_config(config: &ModelConfig) -> Result<()> {
    let interval = config
        .full_attention_interval
        .ok_or_else(|| InferError::Config("hybrid without full_attention_interval".to_string()))?;
    if interval == 0 {
        return Err(InferError::Config(
            "zero full_attention_interval".to_string(),
        ));
    }
    // Qwen3.8 names the activation of the DeltaNet output gate; only `swish`
    // (SiLU, implicit before Qwen3.8) is implemented by `linear_attention`.
    if let Some(gate) = config
        .output_gate_type
        .as_deref()
        .filter(|gate| !matches!(*gate, "swish" | "silu"))
    {
        return Err(InferError::Config(format!(
            "output_gate_type {gate} not supported (expected swish)"
        )));
    }
    for (name, value) in [
        ("linear_num_key_heads", config.linear_num_key_heads),
        ("linear_num_value_heads", config.linear_num_value_heads),
        ("linear_key_head_dim", config.linear_key_head_dim),
        ("linear_value_head_dim", config.linear_value_head_dim),
        ("linear_conv_kernel_dim", config.linear_conv_kernel_dim),
    ] {
        if value.unwrap_or(0) == 0 {
            return Err(InferError::Config(format!(
                "hybrid config without usable {name}"
            )));
        }
    }
    Ok(())
}

fn validate_affine_quantization(quant: &QuantConfig) -> Result<()> {
    if quant
        .quant_method
        .as_deref()
        .is_some_and(|method| method.eq_ignore_ascii_case("fp8"))
    {
        if !matches!(quant.fmt.as_deref(), None | Some("e4m3") | Some("E4M3")) {
            return Err(InferError::Config(format!(
                "FP8 format not supported: {:?}",
                quant.fmt
            )));
        }
        return Ok(());
    }
    if let Some(mode) = micro_mode_for(quant, "")? {
        validate_micro_params(quant, "", mode)?;
        return Ok(());
    }
    let (group_size, bits) = quant_params(quant)?;
    if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
        return Err(InferError::Config(format!(
            "affine quantization bits={bits} not supported"
        )));
    }
    if group_size == 0 {
        return Err(InferError::Config(
            "affine quantization with zero group_size".to_string(),
        ));
    }
    Ok(())
}

fn micro_mode_for(quant: &QuantConfig, source: &str) -> Result<Option<crate::MicroMode>> {
    let base = source.strip_suffix(".weight").unwrap_or(source);
    // Like `to_quantized(**override)` in MLX: a per-layer override
    // without `mode` means affine, it does not inherit the global mode.
    let value = match quant.extra.get(base) {
        Some(entry) if entry.is_object() => entry.get("mode"),
        _ => quant.extra.get("mode"),
    };
    let mode = match value {
        None => "affine",
        Some(value) => value
            .as_str()
            .ok_or_else(|| InferError::Config("quantification mode non textuel".into()))?,
    };
    crate::MicroMode::parse(mode)
}

fn validate_micro_params(quant: &QuantConfig, source: &str, mode: crate::MicroMode) -> Result<()> {
    let (group, bits) = quant_params_for(quant, source)?;
    if (group, bits) != (mode.group_size(), mode.bits()) {
        return Err(InferError::Config(format!(
            "{} requires group_size={} bits={}, got {group}/{bits}",
            mode.name(),
            mode.group_size(),
            mode.bits()
        )));
    }
    Ok(())
}

fn quant_params(quant: &QuantConfig) -> Result<(usize, usize)> {
    quant_params_for(quant, "")
}

fn quant_params_for(quant: &QuantConfig, source: &str) -> Result<(usize, usize)> {
    let base = source.strip_suffix(".weight").unwrap_or(source);
    let group_size = quant_override_usize(quant, base, "group_size")?
        .or(quant.group_size)
        .ok_or_else(|| InferError::Config("affine quantization without group_size".to_string()))?;
    let bits = quant_override_usize(quant, base, "bits")?
        .or(quant.bits)
        .ok_or_else(|| InferError::Config("affine quantization without bits".to_string()))?;
    Ok((group_size, bits))
}

fn quant_override_usize(quant: &QuantConfig, base: &str, field: &str) -> Result<Option<usize>> {
    let Some(value) = quant.extra.get(base).and_then(|entry| entry.get(field)) else {
        return Ok(None);
    };
    let Some(raw) = value.as_u64() else {
        return Err(InferError::Config(format!(
            "quantization {base}.{field} is not numeric"
        )));
    };
    usize::try_from(raw).map(Some).map_err(|_| {
        InferError::Config(format!(
            "quantization {base}.{field} out of usize range: {raw}"
        ))
    })
}

fn first_layer_outside_config(keys: &[String], num_hidden_layers: usize) -> Option<usize> {
    keys.iter()
        .filter_map(|key| layer_index(key))
        .find(|layer| *layer >= num_hidden_layers)
}

fn layer_index(key: &str) -> Option<usize> {
    let marker = ".layers.";
    let start = key.find(marker)? + marker.len();
    let tail = key.get(start..)?;
    let end = tail.find('.')?;
    tail.get(..end)?.parse::<usize>().ok()
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct QwenPrefixes {
    weight: String,
    lm_head: String,
}

impl QwenPrefixes {
    fn detect(catalog: &WeightCatalog) -> Self {
        if !catalog.weight_prefix().is_empty() || !catalog.lm_head_prefix().is_empty() {
            return Self {
                weight: catalog.weight_prefix().to_string(),
                lm_head: catalog.lm_head_prefix().to_string(),
            };
        }

        for (weight, lm_head) in [
            ("language_model.model.", "language_model.lm_head."),
            ("model.language_model.", "lm_head."),
            ("model.", "lm_head."),
            ("", ""),
        ] {
            if catalog.contains(&format!("{weight}embed_tokens.weight"))
                || catalog.contains(&format!("{weight}layers.0.input_layernorm.weight"))
            {
                return Self {
                    weight: weight.to_string(),
                    lm_head: lm_head.to_string(),
                };
            }
        }

        Self {
            weight: String::new(),
            lm_head: String::new(),
        }
    }

    fn source_for(&self, target: &str) -> String {
        if target.starts_with("lm_head.") {
            if self.lm_head.is_empty() {
                target.to_string()
            } else {
                format!(
                    "{}{}",
                    self.lm_head,
                    target.strip_prefix("lm_head.").unwrap_or(target)
                )
            }
        } else {
            format!("{}{}", self.weight, target)
        }
    }
}

#[derive(Debug, Clone)]
struct TensorSpec {
    source: String,
    target: String,
    required: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorMeta {
    shape: Vec<usize>,
}

#[derive(Debug)]
pub(crate) struct ShardHeader {
    pub(crate) path: PathBuf,
    pub(crate) data_start: u64,
    pub(crate) tensors: HashMap<String, ShardTensorEntry>,
}

#[derive(Debug, Clone)]
struct TensorEntryRef {
    shard_index: usize,
    entry: ShardTensorEntry,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct ShardTensorEntry {
    pub(crate) dtype: Dtype,
    pub(crate) shape: Vec<usize>,
    pub(crate) data_offsets: [usize; 2],
}

impl ShardTensorEntry {
    /// Checks the serialized size before any allocation or payload read.
    pub(crate) fn payload_len(&self, name: &str) -> Result<usize> {
        if !self.dtype.bitsize().is_multiple_of(8) {
            return Err(InferError::UnsupportedDtype {
                name: name.to_string(),
                dtype: self.dtype,
            });
        }
        let expected = self
            .shape
            .iter()
            .try_fold(self.dtype.bitsize() / 8, |n, dim| n.checked_mul(*dim))
            .ok_or_else(|| InferError::Shape(format!("size too large for {name}")))?;
        let actual = self.data_offsets[1].checked_sub(self.data_offsets[0]);
        if actual != Some(expected) {
            return Err(InferError::Shape(format!(
                "tensor {name} {:?} shape={:?} expects {expected} bytes, offsets={:?}",
                self.dtype, self.shape, self.data_offsets
            )));
        }
        Ok(expected)
    }
}

#[cfg(test)]
fn load_decoder_tensors(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
    prefixes: &QwenPrefixes,
) -> Result<HashMap<String, DecoderTensor>> {
    load_decoder_tensors_with_context(
        config,
        &read_shard_headers(shards)?,
        catalog,
        prefixes,
        &DecoderLoadContext::cpu(),
    )
}

fn load_decoder_tensors_with_context(
    config: &ModelConfig,
    headers: &[ShardHeader],
    catalog: &WeightCatalog,
    prefixes: &QwenPrefixes,
    context: &DecoderLoadContext<'_>,
) -> Result<HashMap<String, DecoderTensor>> {
    let specs = decoder_specs(config, prefixes, catalog);
    let entries = index_shard_entries(headers)?;
    validate_no_orphan_tensors(config, &specs, &entries)?;
    if let Some(lora) = context.lora {
        validate_lora_targets(lora, &specs, &entries)?;
    }
    let mut out = HashMap::new();

    for spec in &specs {
        let Some(entry_ref) = entries.get(&spec.source) else {
            if spec.required {
                let missing = if catalog.contains(&spec.source) {
                    spec.source.clone()
                } else {
                    spec.target.clone()
                };
                return Err(InferError::MissingWeight(missing));
            }
            continue;
        };
        if out.contains_key(&spec.target) {
            return Err(InferError::Config(format!(
                "duplicate weight for {} from {}",
                spec.target, spec.source
            )));
        }
        let tensor = tensor_from_entry(config, spec, entry_ref, headers, &entries, context)?;
        out.insert(spec.target.clone(), tensor);
    }

    tie_lm_head_to_embeddings(config, &mut out);
    bake_gemma_norm_offset(config, &mut out);
    bake_qwen35_norm_offset(config, &mut out);
    Ok(out)
}

/// Checks before any read that each LoRA module corrects a loaded base weight
/// that is 2D and unquantized (BF16, F16 or F32). A module with no target would be silently ignored.
fn validate_lora_targets(
    lora: &LoraAdapter,
    specs: &[TensorSpec],
    entries: &HashMap<String, TensorEntryRef>,
) -> Result<()> {
    for name in lora.module_names() {
        let entry = specs
            .iter()
            .any(|spec| spec.source == name)
            .then(|| entries.get(name))
            .flatten()
            .ok_or_else(|| {
                InferError::Config(format!("LoRA: {name} missing from the loaded base weights"))
            })?;
        let dense = matches!(entry.entry.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32);
        if !dense || entry.entry.shape.len() != 2 {
            return Err(InferError::Config(format!(
                "LoRA: {name} must be an unquantized base matrix (BF16, F16 \
                 or F32), got {:?} {:?}; merging into a quantized base is not \
                 supported",
                entry.entry.dtype, entry.entry.shape
            )));
        }
    }
    Ok(())
}

/// Raw transformers Qwen3.5 checkpoint (conv1d `[channels, 1, kernel]`), whose
/// norms receive `1 + weight`; the conv1d is not modified by the offset.
fn qwen35_hf_raw(config: &ModelConfig, tensors: &HashMap<String, DecoderTensor>) -> bool {
    matches!(
        config.model_type.as_str(),
        "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text"
    ) && tensors.iter().any(|(key, tensor)| {
        key.ends_with(".linear_attn.conv1d.weight")
            && matches!(tensor.shape(), [_, 1, kernel] if *kernel > 1)
    })
}

/// HF Qwen3.5 checkpoints store RMSNorm as `1 + weight`.
/// MLX already folds this offset into `sanitize()` and transposes the convolutions
/// from `[channels, 1, kernel]` to `[channels, kernel, 1]`. Like MLX, use this
/// layout to tell raw weights from already converted exports, whatever
/// their prefix or dtype. Our kernels accept both conv1d layouts.
fn bake_qwen35_norm_offset(config: &ModelConfig, tensors: &mut HashMap<String, DecoderTensor>) {
    if !qwen35_hf_raw(config, tensors) {
        return;
    }
    for (key, tensor) in tensors.iter_mut() {
        // The gated RMSNorm of linear_attn uses weight directly, without offset.
        if key != "norm.weight"
            && ![
                ".input_layernorm.weight",
                ".post_attention_layernorm.weight",
                ".self_attn.q_norm.weight",
                ".self_attn.k_norm.weight",
            ]
            .iter()
            .any(|suffix| key.ends_with(suffix))
        {
            continue;
        }
        if let DecoderTensor::Dense(weight) = tensor {
            if weight.shape().len() == 1 {
                *weight = weight.map(|value| value + 1.0);
            }
        }
    }
}

/// Folds the `1 + weight` offset of Gemma 2/3 RMSNorms into the weights.
///
/// Gemma 4 serializes direct RMSNorm weights (`normed_x · weight`), so it
/// takes the same path as Qwen/Llama to avoid doubling the scales.
fn bake_gemma_norm_offset(config: &ModelConfig, tensors: &mut HashMap<String, DecoderTensor>) {
    if !config.is_gemma() || config.is_gemma4() {
        return;
    }
    for (key, tensor) in tensors.iter_mut() {
        if !key.ends_with("norm.weight") {
            continue;
        }
        if let DecoderTensor::Dense(weight) = tensor {
            *weight = weight.map(|value| value + 1.0);
        }
    }
}

/// Substitutes the input embeddings for the LM head on models with
/// tied embeddings (`tie_word_embeddings`) that do not store `lm_head.weight`.
///
/// Llama-3.2-1B/3B, Qwen3-0.6B, Gemma… reuse `embed_tokens.weight` as the
/// final projection; mlx_lm therefore serializes no separate head. The clone is
/// limited to tied models: the prod Qwens (27B/30B/35B) store their `lm_head`
/// and take this path with no copy at all (byte-identity preserved).
fn tie_lm_head_to_embeddings<T: Clone>(config: &ModelConfig, tensors: &mut HashMap<String, T>) {
    if !config.tie_word_embeddings
        || tensors.contains_key(LM_HEAD_WEIGHT)
        || crate::runtime_flags::decision_headless()
    {
        return;
    }
    if let Some(embed) = tensors.get(EMBED_TOKENS_WEIGHT).cloned() {
        tensors.insert(LM_HEAD_WEIGHT.to_string(), embed);
    }
}

fn read_shard_headers(shards: &[PathBuf]) -> Result<Vec<ShardHeader>> {
    shards
        .iter()
        .map(|shard| read_shard_header(shard))
        .collect()
}

fn index_shard_entries(headers: &[ShardHeader]) -> Result<HashMap<String, TensorEntryRef>> {
    let mut entries = HashMap::new();
    for (shard_index, header) in headers.iter().enumerate() {
        for (name, entry) in &header.tensors {
            if entries
                .insert(
                    name.clone(),
                    TensorEntryRef {
                        shard_index,
                        entry: entry.clone(),
                    },
                )
                .is_some()
            {
                return Err(InferError::Config(format!(
                    "duplicate weight in the headers: {name}"
                )));
            }
        }
    }
    Ok(entries)
}

pub(crate) fn read_shard_header(path: &Path) -> Result<ShardHeader> {
    let mut file = std::fs::File::open(path).map_err(|source| InferError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut len_bytes = [0_u8; 8];
    file.read_exact(&mut len_bytes)
        .map_err(|source| InferError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let header_len = u64::from_le_bytes(len_bytes);
    if header_len == 0 || header_len > 128 * 1024 * 1024 {
        return Err(InferError::SafetensorsHeader {
            path: path.to_path_buf(),
            message: format!("invalid header size: {header_len}"),
        });
    }
    let header_len_usize =
        usize::try_from(header_len).map_err(|_| InferError::SafetensorsHeader {
            path: path.to_path_buf(),
            message: format!("unrepresentable header size: {header_len}"),
        })?;
    crate::safetensor::check_file_range(&file, 8, header_len_usize, "header safetensors")?;
    let mut header = vec![0_u8; header_len_usize];
    file.read_exact(&mut header)
        .map_err(|source| InferError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let raw: HashMap<String, serde_json::Value> =
        serde_json::from_slice(&header).map_err(|source| InferError::Json {
            path: path.to_path_buf(),
            source,
        })?;
    let mut tensors = HashMap::with_capacity(raw.len());
    for (name, value) in raw {
        if name == "__metadata__" {
            continue;
        }
        let entry: ShardTensorEntry =
            serde_json::from_value(value).map_err(|source| InferError::Json {
                path: path.to_path_buf(),
                source,
            })?;
        if entry.data_offsets[1] < entry.data_offsets[0] {
            return Err(InferError::SafetensorsHeader {
                path: path.to_path_buf(),
                message: format!("invalid offsets for {name}: {:?}", entry.data_offsets),
            });
        }
        if vision::tensor_name(&name).is_some() {
            // Vision payloads stay unloaded, but their range must
            // exist: a truncated export is not a valid encoder.
            let offset = (8 + header_len)
                .checked_add(entry.data_offsets[0] as u64)
                .ok_or_else(|| InferError::Shape("vision offset too large".into()))?;
            crate::safetensor::check_file_range(&file, offset, entry.payload_len(&name)?, &name)?;
        }
        tensors.insert(name, entry);
    }
    Ok(ShardHeader {
        path: path.to_path_buf(),
        data_start: 8 + header_len,
        tensors,
    })
}

fn decoder_contract_metas(
    config: &ModelConfig,
    specs: &[TensorSpec],
    headers: &[ShardHeader],
    catalog: &WeightCatalog,
) -> Result<HashMap<String, TensorMeta>> {
    let entries = index_shard_entries(headers)?;
    validate_no_orphan_tensors(config, specs, &entries)?;
    let mut out = HashMap::new();
    for spec in specs {
        let Some(entry_ref) = entries.get(&spec.source) else {
            if spec.required {
                let missing = if catalog.contains(&spec.source) {
                    spec.source.clone()
                } else {
                    spec.target.clone()
                };
                return Err(InferError::MissingWeight(missing));
            }
            continue;
        };
        let shape = logical_contract_shape(config, spec, entry_ref, &entries)?;
        out.insert(spec.target.clone(), TensorMeta { shape });
    }
    tie_lm_head_to_embeddings(config, &mut out);
    Ok(out)
}

fn logical_contract_shape(
    config: &ModelConfig,
    spec: &TensorSpec,
    entry_ref: &TensorEntryRef,
    entries: &HashMap<String, TensorEntryRef>,
) -> Result<Vec<usize>> {
    let entry = &entry_ref.entry;
    if let Some(packed) = packed_u32_entry(entry, &spec.source)? {
        return quantized_contract_shape(config, spec, &packed, entries);
    }
    validate_dense_contract_dtype(&spec.source, entry.dtype)?;
    if is_fp8_weight(entry.dtype, &spec.source) {
        validate_optional_fp8_scale_inv(spec, entry, entries)?;
    }
    Ok(entry.shape.clone())
}

fn decoder_specs(
    config: &ModelConfig,
    prefixes: &QwenPrefixes,
    catalog: &WeightCatalog,
) -> Vec<TensorSpec> {
    let mut specs = specs_for(
        prefixes,
        REQUIRED_DECODER_WEIGHTS
            .iter()
            .map(|target| (*target).to_string()),
        true,
    )
    .collect::<Vec<_>>();
    // The LM head is required only for untied models; `tie_word_embeddings`
    // models reuse `embed_tokens.weight` (substituted after loading).
    specs.extend(specs_for(
        prefixes,
        [LM_HEAD_WEIGHT.to_string()],
        !config.tie_word_embeddings && !crate::runtime_flags::decision_headless(),
    ));
    for layer in 0..config.num_hidden_layers {
        let plan = LoaderLayerPlan::build(config, layer);
        let required_weights = if plan.full {
            FULL_ATTENTION_LAYER_WEIGHTS
        } else {
            LINEAR_ATTENTION_LAYER_WEIGHTS
        };
        let layer_required = required_weights
            .iter()
            .filter(|suffix| !(plan.v_shared_with_k && **suffix == "self_attn.v_proj.weight"))
            .map(|suffix| layer_target(layer, suffix))
            .collect::<Vec<_>>();
        specs.extend(specs_for(prefixes, layer_required, true));

        let layer_mlp = MLP_LAYER_WEIGHTS
            .iter()
            .map(|suffix| layer_target(layer, suffix))
            .collect::<Vec<_>>();
        let mlp_only = config.is_mlp_only_layer(layer);
        let has_mlp = mlp_only
            || layer_mlp
                .iter()
                .filter(|target| !target.ends_with("post_attention_layernorm.weight"))
                .any(|target| catalog.contains(&prefixes.source_for(target)));
        if has_mlp {
            specs.extend(specs_for(prefixes, layer_mlp, true));
        }

        let layer_gemma4_moe = GEMMA4_PARALLEL_MOE_WEIGHTS
            .iter()
            .map(|suffix| layer_target(layer, suffix))
            .collect::<Vec<_>>();
        let has_gemma4_moe = config.enable_moe_block
            || layer_gemma4_moe
                .iter()
                .any(|target| catalog.contains(&prefixes.source_for(target)));
        if has_gemma4_moe {
            specs.extend(specs_for(prefixes, layer_gemma4_moe, true));
        }

        let layer_moe = MOE_LAYER_WEIGHTS
            .iter()
            .map(|suffix| layer_target(layer, suffix))
            .collect::<Vec<_>>();
        let has_moe = !config.enable_moe_block
            && !mlp_only
            && (config.is_moe()
                || layer_moe
                    .iter()
                    .filter(|target| !target.ends_with("post_attention_layernorm.weight"))
                    .any(|target| catalog.contains(&prefixes.source_for(target))));
        if has_moe {
            specs.extend(specs_for(prefixes, layer_moe, true));
        }
        let layer_shared_expert = SHARED_EXPERT_LAYER_WEIGHTS
            .iter()
            .filter(|suffix| config.shared_expert_gated() || **suffix != SHARED_EXPERT_GATE_WEIGHT)
            .map(|suffix| layer_target(layer, suffix))
            .collect::<Vec<_>>();
        let has_shared_expert = !mlp_only
            && (config.shared_expert_intermediate_size.is_some()
                || layer_shared_expert
                    .iter()
                    .any(|target| catalog.contains(&prefixes.source_for(target))));
        if has_shared_expert {
            specs.extend(specs_for(prefixes, layer_shared_expert, true));
        }

        // Gemma: double feed-forward norm, required when the architecture is Gemma.
        let gemma_ffn_norms = GEMMA_FFN_NORM_WEIGHTS
            .iter()
            .map(|suffix| layer_target(layer, suffix))
            .collect::<Vec<_>>();
        specs.extend(specs_for(prefixes, gemma_ffn_norms, config.is_gemma()));

        let gemma4_layer_weights = [layer_target(layer, "layer_scalar")];
        specs.extend(specs_for(
            prefixes,
            gemma4_layer_weights,
            config.is_gemma4(),
        ));

        // flint: sinks and QK-norms mandatory (the QK-norm alone carries the
        // normalization of the NoPE layers); they therefore leave the optionals.
        if config.has_attention_sinks() {
            let flint_attention = FLINT_ATTENTION_LAYER_WEIGHTS
                .iter()
                .map(|suffix| layer_target(layer, suffix))
                .collect::<Vec<_>>();
            specs.extend(specs_for(prefixes, flint_attention, true));
        }

        let layer_optional = OPTIONAL_LAYER_WEIGHTS
            .iter()
            .filter(|suffix| plan.full || !suffix.starts_with("self_attn."))
            .filter(|suffix| {
                !(config.has_attention_sinks() && FLINT_ATTENTION_LAYER_WEIGHTS.contains(suffix))
            })
            .filter(|suffix| !suffix.starts_with("lm_head."))
            .map(|suffix| layer_target(layer, suffix))
            .collect::<Vec<_>>();
        specs.extend(specs_for(prefixes, layer_optional, false));
    }
    specs.extend(specs_for(
        prefixes,
        ["lm_head.bias"].iter().map(|target| (*target).to_string()),
        false,
    ));
    specs
}

fn specs_for<'a>(
    prefixes: &'a QwenPrefixes,
    targets: impl IntoIterator<Item = String> + 'a,
    required: bool,
) -> impl Iterator<Item = TensorSpec> + 'a {
    targets.into_iter().map(move |target| TensorSpec {
        source: prefixes.source_for(&target),
        target,
        required,
    })
}

fn layer_target(layer: usize, suffix: &str) -> String {
    format!("layers.{layer}.{suffix}")
}

#[cfg(test)]
mod dense_bf16_tests;
#[cfg(test)]
pub(crate) mod flint_tests;
#[cfg(test)]
pub(crate) mod gemma4_test_fixtures;
#[cfg(test)]
mod gemma4_tests;
#[cfg(test)]
mod lora_tests;
#[cfg(test)]
mod qwen35_sanitize_tests;
#[cfg(all(test, gpu_metal))]
mod qwen_kv_x3_tests;
#[cfg(test)]
pub(crate) mod test_fixtures;
#[cfg(test)]
mod tests;

#[cfg(all(test, gpu_metal))]
mod direct_file_tests;

#[cfg(all(test, gpu_metal))]
mod prefill_variants_tests;

#[cfg(all(test, gpu_metal))]
mod mmap_weights_tests;
