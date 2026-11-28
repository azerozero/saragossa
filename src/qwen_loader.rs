//! Chargement des poids Qwen depuis safetensors et configuration.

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

/// Clé cible de la tête LM, partagée entre chargement et vérification de contrat.
const LM_HEAD_WEIGHT: &str = "lm_head.weight";

/// Clé cible des embeddings d'entrée, source du tying de la tête LM.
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

// Double norme feed-forward propre à Gemma (encadre le MLP, en plus de la
// post_attention_layernorm partagée).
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

// Tenseurs d'attention obligatoires des modèles à sinks (flint).
const FLINT_ATTENTION_LAYER_WEIGHTS: &[&str] = &[
    "self_attn.softmax_offset",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
];

use crate::safetensor::FP8_SCALE_BLOCK;

struct DecoderLoadContext<'a> {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal: Option<&'a crate::MetalExecutor>,
    /// Adaptateur LoRA à fusionner dans les poids ciblés, cf. [`lora`].
    lora: Option<&'a LoraAdapter>,
    marker: std::marker::PhantomData<&'a ()>,
}

impl DecoderLoadContext<'_> {
    fn cpu() -> Self {
        Self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            metal: None,
            lora: None,
            marker: std::marker::PhantomData,
        }
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn metal(executor: &crate::MetalExecutor) -> DecoderLoadContext<'_> {
        DecoderLoadContext {
            metal: Some(executor),
            lora: None,
            marker: std::marker::PhantomData,
        }
    }
}

impl<'a> DecoderLoadContext<'a> {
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

/// Alias rétro-compatible de [`DecoderContract`].
pub type QwenDecoderContract = DecoderContract;

/// Résumé de validation header-only d'un décodeur causal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderContract {
    /// Tenseurs vision reconnus et validés, exclus du chargement texte.
    pub vision_tensor_count: usize,
    /// Nombre de shards safetensors inspectés.
    pub shard_count: usize,
    /// Nombre de tenseurs catalogués dans les headers safetensors.
    pub catalog_tensors: usize,
    /// Nombre de specs obligatoires attendues par la config.
    pub required_specs: usize,
    /// Nombre de specs optionnelles connues par le chargeur.
    pub optional_specs: usize,
    /// Nombre de specs présentes dans les headers.
    pub present_specs: usize,
    /// La config annonce au moins une couche MTP.
    pub mtp_declared: bool,
    /// Un sidecar MTP exploitable est présent (`mtp.fc.weight` + tenseurs `mtp.*`).
    pub mtp_weights_present: bool,
    /// Nombre de tenseurs MTP détectés dans le sidecar.
    pub mtp_tensor_count: usize,
}

/// Charge un décodeur causal depuis les assets locaux.
///
/// Générique pour la famille SwiGLU + RMSNorm + RoPE + GQA (Qwen, Llama,
/// Mistral, Mixtral) : les features (MoE, attention linéaire hybride, q/k-norm,
/// biais, tying des embeddings) sont détectées depuis la config et la présence
/// des poids, sans hypothèse `model_type`.
///
/// # Errors
///
/// Renvoie une erreur si le modèle sort du périmètre minimal supporté.
pub fn load_causal_decoder(assets: &ModelAssets) -> Result<CausalDecoder> {
    load_causal_decoder_from_shards(&assets.config, &assets.shards, &assets.catalog)
}

/// Charge un décodeur en créant directement les payloads quantifiés partagés.
///
/// # Errors
///
/// Renvoie une erreur si les poids sont invalides ou si l'allocation Metal échoue.
#[cfg(all(target_os = "macos", feature = "metal"))]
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

/// Charge un décodeur CPU en fusionnant `lora` dans les poids qu'il cible.
///
/// # Errors
///
/// Renvoie une erreur si un module de l'adaptateur ne correspond à aucun poids
/// de base non quantifié de même forme, ou si le chargement échoue.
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

/// Charge un décodeur Metal en fusionnant `lora` dans les poids qu'il cible.
/// La base doit être non quantifiée (BF16, F16 ou F32). Une base BF16 garde
/// son stockage single-copy bf16 après fusion ; F16 et F32 restent en f32.
///
/// # Errors
///
/// Mêmes erreurs que [`load_causal_decoder_with_lora`], plus l'allocation Metal.
#[cfg(all(target_os = "macos", feature = "metal"))]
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

/// Charge un décodeur causal sous garde mémoire.
///
/// # Errors
///
/// Renvoie une erreur si le modèle sort du périmètre ou si la garde refuse.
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

/// Charge un décodeur Metal single-copy sous garde mémoire.
///
/// # Errors
///
/// Renvoie une erreur si les poids sont invalides ou si la garde refuse.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn load_causal_decoder_for_metal_with_memory_guard(
    assets: &ModelAssets,
    executor: &crate::MetalExecutor,
    guard: &MemoryGuard,
) -> Result<CausalDecoder> {
    let _reservation = guard
        .reserve_allocation(estimate_paths_bytes(&assets.shards))
        .map_err(InferError::MemoryGuard)?;
    Ok(load_causal_decoder_for_metal(assets, executor)?.with_memory_guard(guard.clone()))
}

/// Alias rétro-compatible de [`load_causal_decoder`] (ancien nom Qwen-spécifique).
///
/// # Errors
///
/// Renvoie une erreur si le modèle sort du périmètre minimal supporté.
pub fn load_qwen_causal_decoder(assets: &ModelAssets) -> Result<CausalDecoder> {
    load_causal_decoder(assets)
}

/// Alias rétro-compatible de [`load_causal_decoder_with_memory_guard`].
///
/// # Errors
///
/// Renvoie une erreur si le modèle sort du périmètre ou si la garde refuse.
pub fn load_qwen_causal_decoder_with_memory_guard(
    assets: &ModelAssets,
    guard: &MemoryGuard,
) -> Result<CausalDecoder> {
    load_causal_decoder_with_memory_guard(assets, guard)
}

/// Vérifie le contrat du décodeur sans charger les payloads de poids.
///
/// # Errors
///
/// Renvoie une erreur si un poids requis, une forme ou un dtype est incompatible.
pub fn verify_decoder_contract(assets: &ModelAssets) -> Result<DecoderContract> {
    let mut contract =
        verify_decoder_contract_from_shards(&assets.config, &assets.shards, &assets.catalog)?;
    contract.mtp_declared = assets.config.mtp_num_hidden_layers.unwrap_or(0) > 0;
    contract.mtp_weights_present = assets.mtp.is_available();
    contract.mtp_tensor_count = assets.mtp.tensor_count;
    Ok(contract)
}

/// Alias rétro-compatible de [`verify_decoder_contract`].
///
/// # Errors
///
/// Renvoie une erreur si un poids requis, une forme ou un dtype est incompatible.
pub fn verify_qwen_decoder_contract(assets: &ModelAssets) -> Result<DecoderContract> {
    verify_decoder_contract(assets)
}

/// Vérifie un contrat de décodeur depuis des shards safetensors.
///
/// # Errors
///
/// Renvoie une erreur si les headers ne satisfont pas le contrat du décodeur.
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

/// Alias rétro-compatible de [`verify_decoder_contract_from_shards`].
///
/// # Errors
///
/// Renvoie une erreur si les headers ne satisfont pas le contrat du décodeur.
pub fn verify_qwen_decoder_contract_from_shards(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
) -> Result<DecoderContract> {
    verify_decoder_contract_from_shards(config, shards, catalog)
}

/// Charge un décodeur causal depuis des shards safetensors.
///
/// # Errors
///
/// Renvoie une erreur si les poids attendus manquent ou ne sont pas F32/BF16/F16.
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
    // NOTE: l'adaptateur entre dans l'identité des instantanés, un état de la
    // base ne servant pas au modèle fusionné. Son empreinte porte sur les octets
    // lus et fusionnés par `LoraAdapter::load`, jamais sur une relecture.
    let lora_sources = context.lora.map_or(&[][..], LoraAdapter::sources);
    let sources = crate::decoder::SnapshotSources::capture_with_read(
        shards.iter().map(PathBuf::as_path),
        lora_sources,
    );
    validate_supported_config(config, catalog)?;
    let prefixes = QwenPrefixes::detect(catalog);
    let tensors = load_decoder_tensors_with_context(config, shards, catalog, &prefixes, context)?;
    validate_decoder_shapes(config, &tensors)?;
    let hf_raw = qwen35_hf_raw(config, &tensors);
    Ok(CausalDecoder::from_decoder_tensors(tensors, config.into())?
        .with_snapshot_sources(sources)
        .with_trunk_hf_raw_norms(hf_raw))
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn load_causal_decoder_from_shards_for_metal(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
    executor: &crate::MetalExecutor,
) -> Result<CausalDecoder> {
    // NOTE: Un modèle hors chemins per-op (flint, cf.
    // `CausalDecoderConfig::metal_unsupported_reason`) se charge quand même :
    // son prefill reste CPU et seul le decode résident complet emploie Metal.
    load_from_shards_with_context(
        config,
        shards,
        catalog,
        &DecoderLoadContext::metal(executor),
    )
}

/// Charge un décodeur causal depuis des shards sous garde mémoire.
///
/// # Errors
///
/// Renvoie une erreur si les poids sont invalides ou si la garde refuse.
pub fn load_causal_decoder_from_shards_with_memory_guard(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
    guard: &MemoryGuard,
) -> Result<CausalDecoder> {
    let _reservation = guard
        .reserve_allocation(estimate_paths_bytes(shards))
        .map_err(InferError::MemoryGuard)?;
    Ok(load_causal_decoder_from_shards(config, shards, catalog)?.with_memory_guard(guard.clone()))
}

/// Alias rétro-compatible de [`load_causal_decoder_from_shards`].
///
/// # Errors
///
/// Renvoie une erreur si les poids attendus manquent ou ne sont pas F32/BF16/F16.
pub fn load_qwen_causal_decoder_from_shards(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
) -> Result<CausalDecoder> {
    load_causal_decoder_from_shards(config, shards, catalog)
}

/// Alias rétro-compatible de [`load_causal_decoder_from_shards_with_memory_guard`].
///
/// # Errors
///
/// Renvoie une erreur si les poids sont invalides ou si la garde refuse.
pub fn load_qwen_causal_decoder_from_shards_with_memory_guard(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
    guard: &MemoryGuard,
) -> Result<CausalDecoder> {
    load_causal_decoder_from_shards_with_memory_guard(config, shards, catalog, guard)
}

/// Exige des biais attention (q/k/v/o) et MLP (gate/up/down) présents sur toutes
/// les couches ou absents partout, en accord avec `attention_bias`/`mlp_bias`.
///
/// Le chargeur détecte les biais par présence : un biais partiel ou annoncé mais
/// absent serait ignoré sans erreur. Contrôle limité à Llama/Mistral et aux
/// familles qui déclarent un biais.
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
                "{field}={declared} incohérent avec les tenseurs de biais ({present}/{expected} présents)"
            )));
        }
    }
    Ok(())
}

fn validate_supported_config(config: &ModelConfig, catalog: &WeightCatalog) -> Result<()> {
    if crate::runtime_flags::vision_enabled()? {
        vision::require_implementation(catalog)?;
    }
    // Gemma 2 déclare un softcapping (tanh) des scores d'attention et des logits
    // finaux que le forward n'implémente pas : refuser net plutôt que générer du
    // charabia. Gemma 3 sérialise ces clés à `null` (qk-norm a remplacé le cap).
    if config.attn_logit_softcapping.is_some_and(|cap| cap != 0.0)
        || (!config.is_gemma4() && config.final_logit_softcapping.is_some_and(|cap| cap != 0.0))
    {
        return Err(InferError::Config(format!(
            "logit softcapping non supporté (Gemma 2): attn={:?}, final={:?}",
            config.attn_logit_softcapping, config.final_logit_softcapping
        )));
    }
    validate_rope_scaling(config)?;
    // NOTE: la fenêtre glissante n'est pas implémentée pour Llama/Mistral et la
    // génération peut dépasser `max_position_embeddings` : tout `sliding_window`
    // non nul est refusé (Mistral v0.3 le déclare null).
    if let Some(window) = config
        .sliding_window
        .filter(|window| *window > 0 && (config.is_llama() || config.is_mistral()))
    {
        return Err(InferError::Config(format!(
            "sliding_window {window} non supporté pour Llama/Mistral"
        )));
    }
    // NOTE: Les chemins Metal fusionnés (QK-norm + RoPE) lisent une table de
    // fréquences sans scaling llama3. Sans QK-norm (Llama, Mistral), la RoPE
    // reste sur la table CPU scalée ; aucun modèle publié ne combine les deux.
    if config.rope_llama3_scaling().is_some()
        && catalog
            .keys()
            .iter()
            .any(|key| key.ends_with("q_norm.weight"))
    {
        return Err(InferError::Config(
            "rope_scaling llama3 avec QK-norm : chemins Metal fusionnés non câblés".to_string(),
        ));
    }
    validate_bias_tensors(config, catalog)?;
    config.router_score()?;
    if config.router_expert_bias == Some(true) {
        return Err(InferError::Config(
            "router_expert_bias non supporté (biais de sélection des experts)".to_string(),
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
            "poids de couche hors config: layer {layer}, num_hidden_layers={}",
            config.num_hidden_layers
        )));
    }
    Ok(())
}

/// Valide la description par couche de flint : types d'attention, fenêtre et
/// indices NoPE / MLP dense dans les bornes.
fn validate_flint_config(config: &ModelConfig) -> Result<()> {
    let layers = config.num_hidden_layers;
    if config.layer_types.len() != layers {
        return Err(InferError::Config(format!(
            "flint: layer_types a {} entrées pour {layers} couches",
            config.layer_types.len()
        )));
    }
    if let Some(kind) = config
        .layer_types
        .iter()
        .find(|kind| !matches!(kind.as_str(), "full_attention" | "sliding_attention"))
    {
        return Err(InferError::Config(format!(
            "flint: type de couche {kind} non supporté"
        )));
    }
    let has_sliding = config
        .layer_types
        .iter()
        .any(|kind| kind == "sliding_attention");
    if has_sliding && config.sliding_window.unwrap_or(0) == 0 {
        return Err(InferError::Config(
            "flint: couches sliding_attention sans sliding_window".to_string(),
        ));
    }
    for (name, indices) in [
        ("no_rope_layer_indices", &config.no_rope_layer_indices),
        ("mlp_only_layers", &config.mlp_only_layers),
    ] {
        if let Some(layer) = indices.iter().find(|layer| **layer >= layers) {
            return Err(InferError::Config(format!(
                "flint: {name} contient la couche {layer} hors des {layers} couches"
            )));
        }
    }
    Ok(())
}

/// Refuse les tenseurs que le chargeur ne consommerait pas (flint).
///
/// Un `softmax_offset` ou un `expert_bias` ignoré donnerait du charabia sans
/// erreur : tout tenseur hors specs (et hors scales/biases affines d'un
/// poids des specs) est une erreur explicite.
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
        // Scales et biases affines seulement pour un poids réellement empaqueté.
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
        "{} tenseurs non consommés par le chargeur flint, ex. {:?}",
        orphans.len(),
        orphans.iter().take(5).collect::<Vec<_>>()
    )))
}

/// Valide la section `rope_scaling` déclarée par la config.
///
/// Types implémentés : `default`, `linear` (Gemma 3 ≥4B : ×8 des positions des
/// couches globales) et `llama3` (table de fréquences de Llama 3.1+). Tout
/// autre type (`yarn`, `longrope`, `dynamic`…) produirait une RoPE fausse sans
/// erreur : refus net, comme le softcapping Gemma 2. Gemma n'accepte que
/// `default` et `linear`.
fn validate_rope_scaling(config: &ModelConfig) -> Result<()> {
    let Some(scaling) = config.rope_scaling.as_ref() else {
        return Ok(());
    };
    if let (Some(legacy), Some(modern)) = (&scaling.legacy_type, &scaling.rope_type) {
        if legacy != modern {
            return Err(InferError::Config(format!(
                "rope_scaling: type {legacy} et rope_type {modern} contradictoires"
            )));
        }
    }
    let scaling_type = scaling.scaling_type();
    if config.is_gemma() && !matches!(scaling_type, "linear" | "default") {
        return Err(InferError::Config(format!(
            "rope_scaling type {scaling_type} non supporté pour Gemma"
        )));
    }
    match scaling_type {
        "default" => Ok(()),
        "linear" if config.rope_position_scale().is_none() => Err(InferError::Config(format!(
            "rope_scaling linear sans facteur exploitable: {:?}",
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
                    "rope_scaling llama3 invalide (facteur > 0, high > low > 0, contexte > 0): {scaling:?}"
                )))
            }
        }
        other => Err(InferError::Config(format!(
            "rope_scaling type {other} non supporté (default, linear, llama3)"
        ))),
    }
}

fn validate_hybrid_config(config: &ModelConfig) -> Result<()> {
    let interval = config
        .full_attention_interval
        .ok_or_else(|| InferError::Config("hybride sans full_attention_interval".to_string()))?;
    if interval == 0 {
        return Err(InferError::Config(
            "full_attention_interval nul".to_string(),
        ));
    }
    // Qwen3.8 nomme l'activation du gate de sortie DeltaNet ; seul `swish`
    // (SiLU, implicite avant Qwen3.8) est implémenté par `linear_attention`.
    if let Some(gate) = config
        .output_gate_type
        .as_deref()
        .filter(|gate| !matches!(*gate, "swish" | "silu"))
    {
        return Err(InferError::Config(format!(
            "output_gate_type {gate} non supporté (attendu swish)"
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
                "config hybride sans {name} exploitable"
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
                "format FP8 non supporté: {:?}",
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
            "quantification affine bits={bits} non supportée"
        )));
    }
    if group_size == 0 {
        return Err(InferError::Config(
            "quantification affine avec group_size nul".to_string(),
        ));
    }
    Ok(())
}

fn micro_mode_for(quant: &QuantConfig, source: &str) -> Result<Option<crate::MicroMode>> {
    let base = source.strip_suffix(".weight").unwrap_or(source);
    // Comme `to_quantized(**override)` dans MLX : un override par couche
    // sans `mode` vaut affine, il n'hérite pas du mode global.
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
            "{} exige group_size={} bits={}, reçu {group}/{bits}",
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
        .ok_or_else(|| InferError::Config("quantification affine sans group_size".to_string()))?;
    let bits = quant_override_usize(quant, base, "bits")?
        .or(quant.bits)
        .ok_or_else(|| InferError::Config("quantification affine sans bits".to_string()))?;
    Ok((group_size, bits))
}

fn quant_override_usize(quant: &QuantConfig, base: &str, field: &str) -> Result<Option<usize>> {
    let Some(value) = quant.extra.get(base).and_then(|entry| entry.get(field)) else {
        return Ok(None);
    };
    let Some(raw) = value.as_u64() else {
        return Err(InferError::Config(format!(
            "quantification {base}.{field} non numérique"
        )));
    };
    usize::try_from(raw).map(Some).map_err(|_| {
        InferError::Config(format!(
            "quantification {base}.{field} hors plage usize: {raw}"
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
    /// Vérifie la taille sérialisée avant toute allocation ou lecture du payload.
    pub(crate) fn payload_len(&self, name: &str) -> Result<usize> {
        if self.dtype.bitsize() % 8 != 0 {
            return Err(InferError::UnsupportedDtype {
                name: name.to_string(),
                dtype: self.dtype,
            });
        }
        let expected = self
            .shape
            .iter()
            .try_fold(self.dtype.bitsize() / 8, |n, dim| n.checked_mul(*dim))
            .ok_or_else(|| InferError::Shape(format!("taille trop grande pour {name}")))?;
        let actual = self.data_offsets[1].checked_sub(self.data_offsets[0]);
        if actual != Some(expected) {
            return Err(InferError::Shape(format!(
                "tensor {name} {:?} shape={:?} attend {expected} octets, offsets={:?}",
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
        shards,
        catalog,
        prefixes,
        &DecoderLoadContext::cpu(),
    )
}

fn load_decoder_tensors_with_context(
    config: &ModelConfig,
    shards: &[PathBuf],
    catalog: &WeightCatalog,
    prefixes: &QwenPrefixes,
    context: &DecoderLoadContext<'_>,
) -> Result<HashMap<String, DecoderTensor>> {
    let specs = decoder_specs(config, prefixes, catalog);
    let headers = read_shard_headers(shards)?;
    let entries = index_shard_entries(&headers)?;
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
                "poids dupliqué pour {} depuis {}",
                spec.target, spec.source
            )));
        }
        let tensor = tensor_from_entry(config, spec, entry_ref, &headers, &entries, context)?;
        out.insert(spec.target.clone(), tensor);
    }

    tie_lm_head_to_embeddings(config, &mut out);
    bake_gemma_norm_offset(config, &mut out);
    bake_qwen35_norm_offset(config, &mut out);
    Ok(out)
}

/// Vérifie avant toute lecture que chaque module LoRA corrige un poids de base
/// chargé, 2D et non quantifié (BF16, F16 ou F32). Un module sans cible serait ignoré en silence.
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
                InferError::Config(format!("LoRA : {name} absent des poids chargés de la base"))
            })?;
        let dense = matches!(entry.entry.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32);
        if !dense || entry.entry.shape.len() != 2 {
            return Err(InferError::Config(format!(
                "LoRA : {name} doit être une matrice de base non quantifiée (BF16, F16 \
                 ou F32), reçu {:?} {:?} ; la fusion sur une base quantifiée n'est pas \
                 prise en charge",
                entry.entry.dtype, entry.entry.shape
            )));
        }
    }
    Ok(())
}

/// Checkpoint Qwen3.5 transformers brut (conv1d `[canaux, 1, noyau]`), dont
/// les normes reçoivent `1 + weight` ; la conv1d n'est pas modifiée par l'offset.
fn qwen35_hf_raw(config: &ModelConfig, tensors: &HashMap<String, DecoderTensor>) -> bool {
    matches!(
        config.model_type.as_str(),
        "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text"
    ) && tensors.iter().any(|(key, tensor)| {
        key.ends_with(".linear_attn.conv1d.weight")
            && matches!(tensor.shape(), [_, 1, kernel] if *kernel > 1)
    })
}

/// Les checkpoints HF Qwen3.5 stockent les RMSNorm comme `1 + weight`.
/// MLX intègre déjà cet offset dans `sanitize()` et transpose les convolutions
/// de `[canaux, 1, noyau]` vers `[canaux, noyau, 1]`. Comme MLX, utiliser ce
/// layout pour distinguer les poids bruts des exports déjà convertis, quel que
/// soit leur préfixe ou dtype. Nos kernels acceptent les deux layouts conv1d.
fn bake_qwen35_norm_offset(config: &ModelConfig, tensors: &mut HashMap<String, DecoderTensor>) {
    if !qwen35_hf_raw(config, tensors) {
        return;
    }
    for (key, tensor) in tensors.iter_mut() {
        // La RMSNorm gated de linear_attn utilise directement weight, sans offset.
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

/// Intègre l'offset `1 + weight` des RMSNorm Gemma 2/3 dans les poids.
///
/// Gemma 4 sérialise des poids RMSNorm directs (`x_normé · weight`), donc il
/// emprunte le même chemin que Qwen/Llama pour éviter de doubler les échelles.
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

/// Substitue les embeddings d'entrée à la tête LM pour les modèles à
/// embeddings liés (`tie_word_embeddings`) qui ne stockent pas de `lm_head.weight`.
///
/// Llama-3.2-1B/3B, Qwen3-0.6B, Gemma… réutilisent `embed_tokens.weight` comme
/// projection finale ; mlx_lm ne sérialise donc pas de tête séparée. Le clone est
/// borné aux modèles tied : les Qwen prod (27B/30B/35B) stockent leur `lm_head`
/// et empruntent ce chemin sans aucune copie (byte-identité préservée).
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
                    "poids dupliqué dans les headers: {name}"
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
            message: format!("taille header invalide: {header_len}"),
        });
    }
    let header_len_usize =
        usize::try_from(header_len).map_err(|_| InferError::SafetensorsHeader {
            path: path.to_path_buf(),
            message: format!("taille header non représentable: {header_len}"),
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
                message: format!("offsets invalides pour {name}: {:?}", entry.data_offsets),
            });
        }
        if vision::tensor_name(&name).is_some() {
            // Les payloads vision restent non chargés, mais leur plage doit
            // exister : un export tronqué n'est pas un encodeur valide.
            let offset = (8 + header_len)
                .checked_add(entry.data_offsets[0] as u64)
                .ok_or_else(|| InferError::Shape("offset vision trop grand".into()))?;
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
    // La tête LM n'est requise que pour les modèles non liés ; les modèles
    // `tie_word_embeddings` réutilisent `embed_tokens.weight` (substitué après chargement).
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

        // Gemma : double norme feed-forward, requise quand l'architecture est Gemma.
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

        // flint : sinks et QK-norms obligatoires (la QK-norm porte seule la
        // normalisation des couches NoPE) ; ils sortent donc des optionnels.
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
#[cfg(all(test, target_os = "macos", feature = "metal"))]
mod qwen_kv_x3_tests;
#[cfg(test)]
pub(crate) mod test_fixtures;
#[cfg(test)]
mod tests;

#[cfg(all(test, target_os = "macos", feature = "metal"))]
mod direct_file_tests;

#[cfg(all(test, target_os = "macos", feature = "metal"))]
mod prefill_variants_tests;

#[cfg(all(test, target_os = "macos", feature = "metal"))]
mod mmap_weights_tests;
