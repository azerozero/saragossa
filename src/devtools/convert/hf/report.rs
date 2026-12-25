//! Header-only projection of an HF conversion. Counts are output matrices,
//! so one fused gate/up source contributes two affine stacks.

use std::collections::BTreeMap;

use serde::Serialize;

use super::super::rules::EXPERT_BITS;
use super::{prepare, qwen4, shard_size, AffineFit, HfConvertOptions, Job, Prepared, Tokenizer};
use crate::Result;

/// Dry plan. Byte counts include the safetensors headers and exclude side files.
#[derive(Debug, Serialize)]
pub struct HfPlanReport {
    model_type: serde_json::Value,
    tokenizer: Tokenizer,
    #[serde(skip_serializing_if = "Option::is_none")]
    recipe: Option<String>,
    fit: AffineFit,
    quantization: serde_json::Value,
    source_shards: usize,
    source_tensors: usize,
    excluded_vision: usize,
    output_tensors: usize,
    /// Physical tensors, including each affine matrix's scales and biases.
    output_by_dtype: BTreeMap<String, usize>,
    affine_matrices: BTreeMap<usize, usize>,
    affine_by_role: BTreeMap<&'static str, usize>,
    non_affine: BTreeMap<String, Vec<String>>,
    /// Width option to protected source names, before MLX renaming.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    skipped_bf16: BTreeMap<String, Vec<String>>,
    shard_bytes: u64,
    planned_bytes: BTreeMap<String, u64>,
}

fn role(base: &str) -> &'static str {
    if base.contains(".ngram_embedding.shards.") {
        "ngram"
    } else if base.contains(".switch_mlp.") {
        "expert_stacks"
    } else if base.ends_with(".mlp.gate") || base.ends_with(".shared_expert_gate") {
        "router_and_shared_gate"
    } else if base.contains("hyper_connection") {
        "hyper_connection"
    } else if base.ends_with("embed_tokens") || base.ends_with("lm_head") {
        "embedding_and_lm_head"
    } else if base.contains(".shared_expert.") {
        "shared_expert"
    } else if base.contains(".ple.") {
        "ple"
    } else if base.contains(".self_attn.") || base.contains(".linear_attn.") {
        "attention"
    } else if base.starts_with("mtp.fc_") {
        "mtp_fc"
    } else {
        "other"
    }
}

fn copy_reason(name: &str) -> &'static str {
    if super::is_router(name) {
        "MoE routing"
    } else if name.ends_with(".indexer.index_qk_proj.weight") {
        "QSA indexer"
    } else if name.ends_with("conv1d.weight") {
        "depthwise convolution"
    } else if name.ends_with(".A_log") || name.ends_with(".dt_bias") {
        "DeltaNet vector"
    } else if name.contains("norm") {
        "normalization gain"
    } else if name.ends_with(".ngram_embedding.weight_scale") {
        "n-gram multiplier"
    } else if name.contains(".ple_embedding.") {
        "n-gram hash metadata"
    } else {
        "copied by conversion policy"
    }
}

/// Validate the conversion and project the output without reading weight
/// payloads, hashing shards, locking the destination or writing any files.
///
/// # Errors
/// Returns an error for invalid options, side files, headers or layout.
pub fn plan_hf(options: &HfConvertOptions) -> Result<HfPlanReport> {
    let Prepared {
        source,
        plans,
        skipped_bf16,
        identity,
        tokenizer,
        config,
    } = prepare(options)?;
    let mut report = HfPlanReport {
        model_type: config["model_type"].clone(),
        tokenizer,
        recipe: identity.recipe,
        fit: identity.fit,
        quantization: config["quantization"].clone(),
        source_shards: source.headers.len(),
        source_tensors: source.headers.iter().map(|h| h.tensors.len()).sum(),
        excluded_vision: source
            .headers
            .iter()
            .flat_map(|h| h.tensors.keys())
            .filter(|name| qwen4::applies(&config) && super::is_vision(name))
            .count(),
        output_tensors: plans.iter().map(|p| p.tensors.len()).sum(),
        output_by_dtype: BTreeMap::new(),
        affine_matrices: BTreeMap::new(),
        affine_by_role: BTreeMap::new(),
        non_affine: BTreeMap::new(),
        skipped_bf16,
        shard_bytes: 0,
        planned_bytes: BTreeMap::new(),
    };
    for plan in &plans {
        let size = shard_size(plan)?;
        report.shard_bytes += size;
        report.planned_bytes.insert(plan.file.clone(), size);
        for tensor in &plan.tensors {
            *report
                .output_by_dtype
                .entry(tensor.dtype.clone())
                .or_default() += 1;
        }
        for job in &plan.jobs {
            let mut affine = |base: &str, bits: usize| {
                *report.affine_matrices.entry(bits).or_default() += 1;
                *report.affine_by_role.entry(role(base)).or_default() += 1;
            };
            match job {
                Job::Affine { out_base, bits, .. } => affine(out_base, *bits),
                Job::Stacked { outs, bits, .. } => {
                    for (base, _) in outs {
                        if *bits == 16 {
                            report
                                .non_affine
                                .entry("BF16 expert stack".into())
                                .or_default()
                                .push(format!("{base}.weight"));
                        } else {
                            affine(base, *bits);
                        }
                    }
                }
                Job::Copy { src, out } => report
                    .non_affine
                    .entry(format!("{:?} {}", src.dtype, copy_reason(out)))
                    .or_default()
                    .push(out.clone()),
                Job::UnitScale { out } => report
                    .non_affine
                    .entry("BF16 n-gram multiplier (generated 1.0)".into())
                    .or_default()
                    .push(out.clone()),
                Job::Experts { out_base, .. } => affine(out_base, EXPERT_BITS),
            }
        }
    }
    Ok(report)
}
