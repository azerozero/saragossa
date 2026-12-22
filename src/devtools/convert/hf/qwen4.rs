//! BF16 Qwen4-MoE uses HF names and fused experts. Its text loader expects
//! the MLX namespace, indexed MTP and affine n-gram fragments.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use super::super::json_err;
use super::super::plan::{build_header, Job, OutTensor, ShardPlan, TensorRef};
use super::super::rules::output_name;
use crate::qwen_loader::{qwen4_exp::validate_mlx_headers, ShardTensorEntry};
use crate::{InferError, Result};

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
