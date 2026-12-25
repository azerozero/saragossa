//! BF16 Qwen4-MoE uses HF names and fused experts. Its text loader expects
//! the MLX namespace, indexed MTP and affine n-gram fragments.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use serde_json::Value;

use super::super::json_err;
use super::super::plan::{build_header, Job, OutTensor, ShardPlan, TensorRef};
use super::super::rules::output_name;
use super::HfConvertOptions;
use crate::qwen_loader::{qwen4_exp::validate_mlx_headers, ShardTensorEntry};
use crate::{InferError, Result};

pub(super) const RECIPE: &str = "qwen4-moe-bf16-routing-v1";

/// llama.cpp 3f463db4e, src/llama-quant.cpp:292-305,359,370-372.
/// The rank/weight test already skips norms, A_log, dt_bias and convolutions.
/// The shared gate is a vector in GGUF (src/models/qwen4exp.cpp:330).
/// Both halves of the fused indexer are excluded (conversion/qwen4exp.py:203-207).
/// The 2-D in_proj_a/b pair is quantizable as ssm_beta_alpha (lines 224-229).
pub(super) fn keep_bf16(name: &str) -> bool {
    super::is_router(name) || name.ends_with(".self_attn.indexer.index_qk_proj.weight")
}

/// Match each override independently against HF names across all shards.
/// A broad pattern can reach a quantizable matrix in a different shard.
pub(super) fn skipped_bf16(
    plans: &[ShardPlan],
    options: &HfConvertOptions,
) -> Result<BTreeMap<String, Vec<String>>> {
    let mut skipped = BTreeMap::new();
    let widths = options.bits_for.iter().map(|(p, bits)| (p, Some(bits)));
    let keep_8bit = options.keep_8bit.iter().map(|p| (p, None));
    for (pattern, width) in widths.chain(keep_8bit) {
        let mut protected = Vec::new();
        let mut quantizable = false;
        for job in plans.iter().flat_map(|plan| &plan.jobs) {
            match job {
                Job::Copy { src, .. } if keep_bf16(&src.name) && src.name.contains(pattern) => {
                    protected.push(src.name.clone());
                }
                Job::Affine { src, .. } => quantizable |= src.name.contains(pattern),
                // Only --keep-8bit applies to fused expert stacks.
                Job::Stacked { src, bits, .. } if width.is_none() && *bits != 16 => {
                    quantizable |= src.name.contains(pattern);
                }
                _ => {}
            }
        }
        if protected.is_empty() {
            continue;
        }
        let option = match width {
            Some(bits) => format!("--bits-for {pattern}={bits}"),
            None => format!("--keep-8bit {pattern}"),
        };
        protected.sort_unstable();
        if !quantizable {
            return Err(InferError::Config(format!(
                "{option} matches {} (kept in BF16 by Qwen4) and no quantizable tensor",
                protected[0]
            )));
        }
        // Explicit keeps affect reporting only, after validating the width pattern.
        protected.retain(|name| !super::explicitly_kept_bf16(name, options));
        if !protected.is_empty() {
            skipped.insert(option, protected);
        }
    }
    Ok(skipped)
}

pub(super) fn applies(config: &Value) -> bool {
    matches!(
        config["model_type"].as_str(),
        Some("qwen4_moe" | "qwen4_moe_text")
    )
}

pub(super) fn mlx_name(name: &str) -> Result<String> {
    let (mapped, _) = output_name(name)?;
    Ok(mapped.replace(".ngram_embedding.shard_", ".ngram_embedding.shards."))
}

pub(super) fn copy_shape(src: &TensorRef) -> Result<Vec<usize>> {
    if src.name.ends_with(".conv1d.weight") {
        // Moving the singleton axis changes the shape but not the byte order.
        let [channels, 1, kernel] = src.shape[..] else {
            return Err(InferError::Shape(format!(
                "{}: expected [C, 1, K]",
                src.name
            )));
        };
        return Ok(vec![channels, kernel, 1]);
    }
    if src.name.ends_with(".ngram_embedding.weight_scale") && src.dtype != safetensors::Dtype::BF16
    {
        return Err(InferError::Config(format!(
            "{}: expected BF16 scale",
            src.name
        )));
    }
    Ok(src.shape.clone())
}

pub(super) fn add_unit_scale(plans: &mut [ShardPlan]) {
    const SUFFIX: &str = ".ngram_embedding.weight_scale";
    if plans
        .iter()
        .flat_map(|p| &p.tensors)
        .any(|t| t.name.ends_with(SUFFIX))
    {
        return;
    }
    for plan in plans {
        if let Some(prefix) = plan
            .tensors
            .iter()
            .find_map(|t| t.name.strip_suffix(".ngram_embedding.shards.0.weight"))
        {
            // The BF16 table already contains the final values, unlike scaled FP8.
            let out = format!("{prefix}{SUFFIX}");
            plan.tensors.push(OutTensor {
                name: out.clone(),
                dtype: "BF16".into(),
                shape: vec![1],
                nbytes: 2,
            });
            plan.jobs.push(Job::UnitScale { out });
            break;
        }
    }
}

/// Feed the serialized output headers to the same checks used by checkpoint open.
pub(super) fn validate(config: &Value, plans: &[ShardPlan]) -> Result<()> {
    let mut index = HashMap::new();
    for (shard, plan) in plans.iter().enumerate() {
        let (header, _) = build_header(plan)?;
        let parse_error = |e| json_err(Path::new(&plan.file), e);
        let entries: serde_json::Map<String, Value> =
            serde_json::from_slice(&header[8..]).map_err(parse_error)?;
        for (name, value) in entries {
            if name == "__metadata__" {
                continue;
            }
            let entry: ShardTensorEntry = serde_json::from_value(value).map_err(parse_error)?;
            entry.payload_len(&name)?;
            if index.insert(name.clone(), (shard, entry)).is_some() {
                return Err(InferError::Config(format!(
                    "duplicate output tensor: {name}"
                )));
            }
        }
    }
    validate_mlx_headers(config, &index)
}
