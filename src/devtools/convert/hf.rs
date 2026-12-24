//! `saragossa convert`: official BF16 HF checkpoint → affine u4/u8 gs64, streamed.
//!
//! Qwen4-MoE uses the MLX text layout (see `qwen4`). Its MoE routing
//! weights and QSA indexer stay BF16 in both the trunk and the MTP head.
//! Width patterns that also match quantizable tensors skip these weights.
//! The plan, manifest and conversion report list the skipped HF names under
//! `skipped_bf16`, excluding explicit `--keep-bf16` matches.
//! A pattern that hits protected weights without a quantizable match fails.
//!
//! Other families follow the contract of MLX conversions (`mlx_lm.convert -q`): every rank-2 BF16
//! `.weight` matrix whose width is a multiple of 64 is quantized
//! (embeddings and `lm_head` included), except the vision tower; norms, `A_log`,
//! `dt_bias` and `conv1d` stay bf16. The MoE router and `shared_expert_gate`
//! go to 8 bits like the `quant_predicate` of mlx-lm. Unlike
//! mlx-community conversions, the `mtp.*` head is kept and quantized.
//!
//! Raw HF names and layouts are kept (the loader itself applies the
//! `1 + w` offset of the norms and accepts conv1d `[C, 1, K]`): one output shard
//! per source shard, same file names, so the MTP head stays in a
//! single shard and the loader finds it without a sidecar.
//!
//! MoE (Qwen3.5/3.6-A3B): the fused experts `experts.gate_up_proj`
//! `[E, 2I, H]` and `experts.down_proj` `[E, H, I]` become the loader's
//! `switch_mlp.{gate,up,down}_proj` stacks (gate = rows `0..I` of each
//! expert, up = `I..2I`), like the `sanitize` of mlx-lm. An MoE MTP head is
//! copied as bf16: the loader quantizes it itself at load time (fc and
//! attention u8, experts u4), the only format it accepts for it. With
//! `--keep-bf16`, the expert stacks stay bf16: `--keep-bf16 .` thus gives
//! a BF16 reference that the loader can load (KL). A tensor is read in
//! bounded blocks (~64 MB), quantized in parallel by rows and written at its
//! offset: memory does not depend on the model size. Deterministic output,
//! per-shard resume (journal), `--verify` rehashes the shards.

mod qwen4;
mod report;
pub use report::{plan_hf, HfPlanReport};

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use safetensors::Dtype;
use serde::{Deserialize, Serialize};

use super::imatrix::Imatrix;
use super::plan::{
    affine_outputs, dtype_name, file_sha256, io_err, shard_size, strip_weight, write_shard,
    AffineFit, Job, OutTensor, PeakTracker, ShardPlan, Source, TensorRef,
};
use super::rules::GROUP_SIZE;
use super::side_files::Tokenizer;
use super::{
    check_done, check_shard, json_err, read_json, refuse_in_place, resolved, sha256_bytes,
    sync_dir, write_json, DestLock, OutputFile, ShardRecord, CONFIG_DROPPED, JOURNAL,
};
use crate::assets::is_mtp_key;
use crate::{InferError, Result};

const FORMAT: &str = "saragossa-convert-hf/1";

fn is_zero(value: &u32) -> bool {
    *value == 0
}
const MANIFEST: &str = "convert_manifest.json";
/// Additional side files for JSON tokenizers.
const SIDE_FILES: &[(&str, bool)] = &[
    ("vocab.json", false),
    ("merges.txt", false),
    ("special_tokens_map.json", false),
    ("added_tokens.json", false),
    ("chat_template.jinja", false),
    ("chat_template.json", false),
    ("generation_config.json", false),
    ("preprocessor_config.json", false),
    ("video_preprocessor_config.json", false),
    ("processor_config.json", false),
    ("LICENSE", false),
];

/// Options of `saragossa convert`.
#[derive(Clone, Debug)]
pub struct HfConvertOptions {
    /// BF16 HF checkpoint (`config.json`, index, shards).
    pub src: PathBuf,
    /// Output directory (resumed if a compatible journal exists).
    pub dst: PathBuf,
    /// Default width: 4 or 8.
    pub bits: usize,
    /// bf16 min-max only instead of least squares.
    pub minmax: bool,
    /// Substrings of tensor names kept at 8 bits.
    pub keep_8bit: Vec<String>,
    /// Substrings of tensor names copied as bf16.
    pub keep_bf16: Vec<String>,
    /// Rehash the already finished shards instead of checking their size.
    pub verify: bool,
    /// Imatrix (`tools/quant/imatrix.py`): least squares weighted by `E[x²]`.
    pub imatrix: Option<PathBuf>,
    /// `(substring, width)`: first match, before `keep_8bit`
    /// (2, 3, 4, 5, 6 or 8 bits; the MTP head stays u4).
    pub bits_for: Vec<(String, usize)>,
    /// JSON report of the input columns that concentrate the error (see
    /// `audit`), for the shards written by this run.
    pub audit_report: Option<PathBuf>,
}

/// Conversion summary.
#[derive(Clone, Debug, Serialize)]
pub struct HfConvertReport {
    /// Source tensors quantized, by width. A fused gate/up counts once.
    pub quantized: BTreeMap<usize, usize>,
    /// Tensors copied as is.
    pub copied: usize,
    /// Width option to protected source names, before MLX renaming.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub skipped_bf16: BTreeMap<String, Vec<String>>,
    pub units_written: Vec<String>,
    pub units_resumed: Vec<String>,
    pub elapsed_s: f64,
    /// Peak physical footprint, sampled (`phys_footprint`).
    pub peak_footprint_bytes: u64,
    pub output_bytes: u64,
    pub files: Vec<OutputFile>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Identity {
    format: String,
    source_index_sha256: String,
    source_config_sha256: String,
    // Legacy jobs always used tokenizer.json. Only Qwen4 pins ranks and config.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tokenizer: Option<Tokenizer>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    recipe: Option<String>,
    bits: usize,
    fit: AffineFit,
    keep_8bit: Vec<String>,
    keep_bf16: Vec<String>,
    // Absent from earlier journals and omitted when empty: a
    // conversion without these options keeps a byte-identical manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    imatrix_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    bits_for: Vec<(String, usize)>,
    // Least-squares revision (1: zero grid, proxy importance of the
    // small columns reserved for conversions without an imatrix): a journal
    // of another revision (missing field = 0) is not resumed.
    #[serde(default, skip_serializing_if = "is_zero")]
    ls_revision: u32,
}

/// Full fingerprint of a source shard: a resume on other weights with the
/// same names and shapes is rejected, even if the modification date is preserved.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct SourceShard {
    file: String,
    size: u64,
    sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Journal {
    identity: Identity,
    sources: Vec<SourceShard>,
    shards: BTreeMap<String, ShardRecord>,
}

/// sha256 of every source shard, at every launch: one more sequential read
/// (the shard is read in blocks during the conversion anyway).
fn source_shards(source: &Source) -> Result<Vec<SourceShard>> {
    source
        .headers
        .par_iter()
        .map(|header| {
            let path = &header.path;
            let meta = std::fs::metadata(path).map_err(|e| io_err(path, e))?;
            Ok(SourceShard {
                file: path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                size: meta.len(),
                sha256: file_sha256(path)?,
            })
        })
        .collect()
}

fn is_vision(name: &str) -> bool {
    name.starts_with("model.visual.")
        || name.starts_with("visual.")
        || name.contains("vision_tower")
}

fn is_router(name: &str) -> bool {
    name.ends_with(".mlp.gate.weight") || name.ends_with(".shared_expert_gate.weight")
}

fn explicitly_kept_bf16(name: &str, options: &HfConvertOptions) -> bool {
    options
        .keep_bf16
        .iter()
        .any(|pattern| name.contains(pattern))
}

fn keep_bf16(name: &str, options: &HfConvertOptions, qwen4: bool) -> bool {
    (qwen4 && qwen4::keep_bf16(name)) || explicitly_kept_bf16(name, options)
}

/// Quantization width of a source tensor, `None` for a copy.
fn width(tensor: &TensorRef, options: &HfConvertOptions, qwen4: bool) -> Result<Option<usize>> {
    let name = tensor.name.as_str();
    // Fused experts are handled by `fused_experts`; one-by-one experts
    // (Qwen3-MoE format) are not supported.
    if name.contains(".mlp.experts.") {
        return Err(InferError::Config(format!(
            "MoE experts outside the fused `gate_up_proj`/`down_proj` format: {name}"
        )));
    }
    let quantizable = tensor.dtype == Dtype::BF16
        && name.ends_with(".weight")
        && matches!(tensor.shape[..], [rows, cols] if rows > 0 && cols % GROUP_SIZE == 0 && cols > 0)
        && !is_vision(name);
    if !quantizable || keep_bf16(name, options, qwen4) {
        return Ok(None);
    }
    let keep_8bit = options
        .keep_8bit
        .iter()
        .any(|pattern| name.contains(pattern));
    // The MTP loader (`decoder/mtp.rs`, `load_mtp_linear`) only accepts u4 or
    // bf16: the head stays u4 whatever `--bits` is.
    if !qwen4 && is_mtp_key(name) {
        if keep_8bit {
            return Err(InferError::Config(format!(
                "MTP head: u4 or bf16 only (--keep-bf16), not 8 bits: {name}"
            )));
        }
        return Ok(Some(4));
    }
    if let Some((_, bits)) = options
        .bits_for
        .iter()
        .find(|(pattern, _)| name.contains(pattern))
    {
        return Ok(Some(*bits));
    }
    Ok(Some(if keep_8bit || is_router(name) {
        8
    } else {
        options.bits
    }))
}

/// Fused experts → segments `(switch_mlp base, rows)` in the output namespace.
fn fused_experts(tensor: &TensorRef, name: &str) -> Result<Option<Vec<(String, usize)>>> {
    // Olala stacks `[E, R, C]` keep their name and layout: one segment.
    if name.ends_with(".mlp.experts.experts.weight")
        || name.ends_with(".mlp.experts.output_experts.weight")
    {
        let valid = tensor.dtype == Dtype::BF16
            && matches!(tensor.shape[..], [experts, rows, cols]
                if experts > 0 && rows > 0 && cols > 0 && cols % GROUP_SIZE == 0);
        let (&[_, rows, _], true) = (&tensor.shape[..], valid) else {
            return Err(InferError::Config(format!(
                "olala experts {name}: BF16 [E, R, C] with C a multiple of {GROUP_SIZE} expected, \
                 got {:?} {:?}",
                tensor.dtype, tensor.shape
            )));
        };
        return Ok(Some(vec![(strip_weight(name)?.to_string(), rows)]));
    }
    let (prefix, gate_up) = if let Some(prefix) = name.strip_suffix(".mlp.experts.gate_up_proj") {
        (prefix, true)
    } else if let Some(prefix) = name.strip_suffix(".mlp.experts.down_proj") {
        (prefix, false)
    } else {
        return Ok(None);
    };
    let valid = tensor.dtype == Dtype::BF16
        && matches!(tensor.shape[..], [experts, rows, cols]
            if experts > 0 && rows > 0 && cols > 0 && cols % GROUP_SIZE == 0
                && (!gate_up || rows % 2 == 0));
    let &[_, rows, _] = &tensor.shape[..] else {
        return Err(InferError::Dimension(name.to_string()));
    };
    if !valid {
        return Err(InferError::Config(format!(
            "fused experts {name}: BF16 [E, R, C] expected with C a multiple of {GROUP_SIZE}, \
             got {:?} {:?}",
            tensor.dtype, tensor.shape
        )));
    }
    let base = |proj: &str| format!("{prefix}.mlp.switch_mlp.{proj}");
    Ok(Some(if gate_up {
        vec![(base("gate_proj"), rows / 2), (base("up_proj"), rows / 2)]
    } else {
        vec![(base("down_proj"), rows)]
    }))
}

/// Output shard that receives the whole `mtp.*` head: the one holding `mtp.fc.weight`,
/// otherwise the first one that has any. The loader only reads an embedded head from
/// a single shard (`assets::embedded_mtp_weights`).
fn mtp_shard(refs: &[TensorRef]) -> Option<usize> {
    let mtp = || refs.iter().filter(|t| is_mtp_key(&t.name));
    mtp()
        .find(|t| t.name.ends_with("mtp.fc.weight"))
        .or_else(|| mtp().min_by_key(|t| t.shard))
        .map(|t| t.shard)
}

/// One output shard per source shard (MTP head regrouped), tensors sorted
/// by name.
fn plan(
    source: &Source,
    refs: &[TensorRef],
    options: &HfConvertOptions,
    imatrix: Option<&Imatrix>,
    qwen4: bool,
) -> Result<Vec<ShardPlan>> {
    let fit = if options.minmax {
        AffineFit::MinMax
    } else {
        AffineFit::LeastSquares
    };
    let mut plans = source
        .headers
        .iter()
        .map(|header| {
            let file = header
                .path
                .file_name()
                .and_then(|name| name.to_str())
                .ok_or_else(|| {
                    InferError::Config(format!("shard without a name: {:?}", header.path))
                })?;
            Ok(ShardPlan {
                file: file.to_string(),
                jobs: Vec::new(),
                tensors: Vec::new(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mtp = if qwen4 { None } else { mtp_shard(refs) };
    let moe_mtp = mtp.is_some()
        && refs
            .iter()
            .any(|t| is_mtp_key(&t.name) && t.name.ends_with(".mlp.experts.gate_up_proj"));
    for tensor in refs {
        if qwen4 && is_vision(&tensor.name) {
            continue;
        }
        // Only older loaders special-case MTP placement and formats. Qwen4
        // reads indexed MTP projections and expert stacks just like the trunk.
        let legacy_mtp = !qwen4 && is_mtp_key(&tensor.name);
        let out = if qwen4 {
            qwen4::mlx_name(&tensor.name)?
        } else {
            tensor.name.clone()
        };
        let shard = match mtp {
            Some(shard) if legacy_mtp => shard,
            _ => tensor.shard,
        };
        let plan = &mut plans[shard];
        let fused = if legacy_mtp {
            None
        } else {
            fused_experts(tensor, &out)?
        };
        if let Some(outs) = fused {
            let [experts, _, cols] = tensor.shape[..] else {
                return Err(InferError::Dimension(tensor.name.clone()));
            };
            let keep = |list: &[String]| {
                list.iter()
                    .any(|pattern| tensor.name.contains(pattern.as_str()))
            };
            // 16: stacks copied as bf16 (loadable BF16 reference).
            let bits = if keep(&options.keep_bf16) {
                16
            } else if keep(&options.keep_8bit) {
                8
            } else {
                options.bits
            };
            for (base, rows) in &outs {
                if bits == 16 {
                    plan.tensors.push(OutTensor {
                        name: format!("{base}.weight"),
                        dtype: "BF16".to_string(),
                        shape: vec![experts, *rows, cols],
                        nbytes: (experts * rows * cols * 2) as u64,
                    });
                } else {
                    plan.tensors
                        .extend(affine_outputs(base, &[experts], *rows, cols, bits));
                }
            }
            plan.jobs.push(Job::Stacked {
                src: tensor.clone(),
                outs,
                bits,
                fit,
            });
            continue;
        }
        let width = if legacy_mtp && moe_mtp {
            None
        } else {
            width(tensor, options, qwen4)?
        };
        match width {
            Some(bits) => {
                let [rows, cols] = tensor.shape[..] else {
                    return Err(InferError::Dimension(tensor.name.clone()));
                };
                let base = strip_weight(&out)?.to_string();
                plan.tensors
                    .extend(affine_outputs(&base, &[], rows, cols, bits));
                let weight = match imatrix {
                    Some(matrix) => matrix.for_tensor(&tensor.name, cols)?,
                    None => None,
                };
                plan.jobs.push(Job::Affine {
                    src: tensor.clone(),
                    out_base: base,
                    bits,
                    fit,
                    weight,
                    proxy: imatrix.is_none() && fit == AffineFit::LeastSquares,
                });
            }
            None => {
                plan.tensors.push(OutTensor {
                    name: out.clone(),
                    dtype: dtype_name(tensor.dtype),
                    shape: if qwen4 {
                        qwen4::copy_shape(tensor)?
                    } else {
                        tensor.shape.clone()
                    },
                    nbytes: tensor.len as u64,
                });
                plan.jobs.push(Job::Copy {
                    src: tensor.clone(),
                    out,
                });
            }
        }
    }
    if qwen4 {
        qwen4::add_unit_scale(&mut plans);
        plans.retain(|p| !p.jobs.is_empty());
    }
    Ok(plans)
}

/// Source config + `quantization` (and its alias) with the per-tensor
/// exceptions: `{bits: 8}` for high widths, `false` for the kept
/// bf16 tensors (MLX convention).
fn output_config(
    src_config: &serde_json::Value,
    plans: &[ShardPlan],
    options: &HfConvertOptions,
) -> Result<serde_json::Value> {
    let qwen4 = qwen4::applies(src_config);
    let mut quant = serde_json::Map::new();
    quant.insert("group_size".into(), GROUP_SIZE.into());
    quant.insert("bits".into(), options.bits.into());
    quant.insert("mode".into(), "affine".into());
    for job in plans.iter().flat_map(|plan| &plan.jobs) {
        match job {
            Job::Affine { out_base, bits, .. } if *bits != options.bits => {
                quant.insert(
                    out_base.clone(),
                    serde_json::json!({ "group_size": GROUP_SIZE, "bits": bits }),
                );
            }
            Job::Stacked { outs, bits, .. } if *bits != options.bits => {
                for (base, _) in outs {
                    let entry = if *bits == 16 {
                        false.into()
                    } else {
                        serde_json::json!({ "group_size": GROUP_SIZE, "bits": bits })
                    };
                    quant.insert(base.clone(), entry);
                }
            }
            Job::Copy { src, out } if src.shape.len() == 2 && !is_vision(out) => {
                if let Some(base) = out.strip_suffix(".weight") {
                    if keep_bf16(&src.name, options, qwen4) {
                        quant.insert(base.to_string(), false.into());
                    }
                }
            }
            _ => {}
        }
    }
    let mut config = src_config.clone();
    let map = config
        .as_object_mut()
        .ok_or_else(|| InferError::Config("config.json is not an object".to_string()))?;
    if qwen4 {
        for key in CONFIG_DROPPED {
            map.remove(*key);
        }
        map.insert("language_model_only".into(), true.into());
    }
    map.insert("quantization".into(), quant.clone().into());
    map.insert("quantization_config".into(), quant.into());
    Ok(config)
}

struct Prepared {
    source: Source,
    plans: Vec<ShardPlan>,
    skipped_bf16: BTreeMap<String, Vec<String>>,
    identity: Identity,
    tokenizer: Tokenizer,
    config: serde_json::Value,
}

fn prepare(options: &HfConvertOptions) -> Result<Prepared> {
    if !matches!(options.bits, 4 | 8) {
        return Err(InferError::Config(format!(
            "--bits {}: 4 or 8 expected",
            options.bits
        )));
    }
    if let Some((pattern, bits)) = options
        .bits_for
        .iter()
        .find(|(_, bits)| !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8))
    {
        return Err(InferError::Config(format!(
            "--bits-for {pattern}={bits}: 2, 3, 4, 5, 6 or 8 expected"
        )));
    }
    if options.minmax && options.imatrix.is_some() {
        return Err(InferError::Config(
            "--imatrix weights the least squares: incompatible with --minmax".to_string(),
        ));
    }
    refuse_in_place(&options.src, &options.dst)?;
    if let Some(report) = &options.audit_report {
        // The report and its `*.tmp-write` temporary replace their target:
        // inside the source or the output, they would overwrite a shard, the index, the
        // tokenizer or the journal. Rejected before any conversion. Each path
        // is tested resolved (target of a link, which `File::create` follows) and as
        // an entry of its resolved folder (which `rename` replaces).
        let roots = [resolved(&options.src)?, resolved(&options.dst)?];
        let mut spots = Vec::new();
        for path in [report.clone(), report.with_extension("tmp-write")] {
            spots.push(resolved(&path)?);
            if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
                let parent = if parent.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    parent
                };
                spots.push(resolved(parent)?.join(name));
            }
        }
        if spots
            .iter()
            .any(|spot| roots.iter().any(|root| spot.starts_with(root)))
        {
            return Err(InferError::Config(format!(
                "--audit-report {}: expected outside the source and destination directories",
                report.display()
            )));
        }
    }
    let imatrix = options.imatrix.as_deref().map(Imatrix::load).transpose()?;
    let config_path = options.src.join("config.json");
    let src_config = read_json(&config_path)?;
    let (source, refs) = Source::open(&options.src)?;
    let qwen4 = qwen4::applies(&src_config);
    let tokenizer = if qwen4 {
        Tokenizer::tiktoken(&options.src)?
    } else {
        Tokenizer::json(&options.src, false)?
    };
    let plans = plan(&source, &refs, options, imatrix.as_ref(), qwen4)?;
    let skipped_bf16 = if qwen4 {
        qwen4::skipped_bf16(&plans, options)?
    } else {
        BTreeMap::new()
    };
    let config = output_config(&src_config, &plans, options)?;
    if qwen4 {
        qwen4::validate(&config, &plans)?;
    }
    let read = |path: &Path| std::fs::read(path).map_err(|e| io_err(path, e));
    let identity = Identity {
        format: FORMAT.to_string(),
        source_index_sha256: sha256_bytes(&source.index),
        source_config_sha256: sha256_bytes(&read(&config_path)?),
        tokenizer: qwen4.then(|| tokenizer.clone()),
        recipe: qwen4.then(|| qwen4::RECIPE.to_owned()),
        bits: options.bits,
        fit: if options.minmax {
            AffineFit::MinMax
        } else {
            AffineFit::LeastSquares
        },
        keep_8bit: options.keep_8bit.clone(),
        keep_bf16: options.keep_bf16.clone(),
        imatrix_sha256: imatrix.as_ref().map(|m| m.sha256.clone()),
        bits_for: options.bits_for.clone(),
        ls_revision: u32::from(!options.minmax),
    };

    Ok(Prepared {
        source,
        plans,
        skipped_bf16,
        identity,
        tokenizer,
        config,
    })
}

/// Starts (or resumes) the conversion.
///
/// # Errors
///
/// Returns an error if the source is inconsistent or contains MoE experts
/// outside the fused format,
/// if the width is neither 4 nor 8, if the identity differs from a resume, if the
/// destination is locked, or on any read, quantization
/// or write error.
pub fn convert_hf(options: &HfConvertOptions) -> Result<HfConvertReport> {
    let started = Instant::now();
    let peak = PeakTracker::default();
    let Prepared {
        source,
        plans,
        skipped_bf16,
        identity,
        tokenizer,
        config,
    } = prepare(options)?;
    let dst = &options.dst;
    let convert_dir = dst.join(".convert");
    std::fs::create_dir_all(&convert_dir).map_err(|e| io_err(&convert_dir, e))?;
    let _lock = DestLock::acquire(dst)?;
    let journal_path = dst.join(JOURNAL);
    let mut journal = if journal_path.exists() {
        let mut journal: Journal = serde_json::from_value(read_json(&journal_path)?)
            .map_err(|e| json_err(&journal_path, e))?;
        tokenizer.normalize_json_pin(&mut journal.identity.tokenizer);
        if journal.identity != identity {
            return Err(InferError::Config(format!(
                "resume refused: different identity (journal {:?}, work {:?})",
                journal.identity, identity
            )));
        }
        if journal.sources != source_shards(&source)? {
            return Err(InferError::Config(
                "resume refused: source shards modified (size or sha256) since the journal"
                    .to_string(),
            ));
        }
        journal
    } else {
        Journal {
            identity: identity.clone(),
            sources: source_shards(&source)?,
            shards: BTreeMap::new(),
        }
    };

    let mut written = Vec::new();
    let mut resumed = Vec::new();
    let mut audits = Vec::new();
    for plan in &plans {
        let path = dst.join(&plan.file);
        let size = shard_size(plan)?;
        if let Some(done) = journal.shards.get(&plan.file) {
            if done.size == size && check_done(&path, size, &done.sha256, options.verify)? {
                resumed.push(plan.file.clone());
                continue;
            }
        }
        let tmp = dst.join(format!("{}.tmp", plan.file));
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)
            .map_err(|e| io_err(&tmp, e))?;
        file.set_len(size).map_err(|e| io_err(&tmp, e))?;
        let audit = options.audit_report.is_some().then_some(&mut audits);
        let tensors = write_shard(&source, &BTreeMap::new(), plan, &file, &tmp, &peak, audit)?;
        file.sync_all().map_err(|e| io_err(&tmp, e))?;
        drop(file);
        std::fs::rename(&tmp, &path).map_err(|e| io_err(&path, e))?;
        sync_dir(dst)?;
        let sha256 = file_sha256(&path)?;
        journal.shards.insert(
            plan.file.clone(),
            ShardRecord {
                file: plan.file.clone(),
                size,
                sha256,
                tensors,
            },
        );
        write_json(&journal_path, &journal)?;
        written.push(plan.file.clone());
        peak.sample();
    }

    let mut files = Vec::new();
    let mut weight_map = serde_json::Map::new();
    for plan in &plans {
        let done = journal
            .shards
            .get(&plan.file)
            .ok_or_else(|| InferError::Config(format!("shard {} not finished", plan.file)))?;
        let path = dst.join(&plan.file);
        let sha256 = match check_shard(&path, plan, &done.sha256) {
            Ok(sha256) => sha256,
            Err(error) => {
                journal.shards.remove(&plan.file);
                write_json(&journal_path, &journal)?;
                return Err(InferError::Config(format!(
                    "{}: {error}; shard invalidated, restart the conversion",
                    plan.file
                )));
            }
        };
        for tensor in &plan.tensors {
            weight_map.insert(tensor.name.clone(), plan.file.clone().into());
        }
        files.push(OutputFile {
            name: plan.file.clone(),
            size: done.size,
            sha256,
        });
    }
    let total: u64 = files.iter().map(|f| f.size).sum();
    write_json(
        &dst.join("model.safetensors.index.json"),
        &serde_json::json!({ "metadata": { "total_size": total }, "weight_map": weight_map }),
    )?;
    tokenizer.copy(&options.src, dst, SIDE_FILES, &mut files)?;
    let records: Vec<_> = journal.shards.values().flat_map(|s| &s.tensors).collect();
    let mut manifest = serde_json::json!({
        "format": FORMAT,
        "identity": identity,
        "sources": journal.sources,
        "files": files,
        "tensors": records,
    });
    if !skipped_bf16.is_empty() {
        manifest["skipped_bf16"] = serde_json::json!(skipped_bf16);
    }
    write_json(&dst.join(MANIFEST), &manifest)?;
    if let Some(path) = &options.audit_report {
        write_json(
            path,
            &serde_json::json!({
                "hot_share": super::audit::HOT_SHARE,
                "small_ratio": super::audit::SMALL_RATIO,
                "weighted": options.imatrix.is_some(),
                "units_resumed": &resumed,
                "tensors": audits,
            }),
        )?;
    }
    // The config last: without it, the output cannot be loaded.
    write_json(&dst.join("config.json"), &config)?;
    if options.verify && qwen4::applies(&config) {
        crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint::open_full(dst)?;
    }

    let mut quantized = BTreeMap::new();
    let mut copied = 0;
    for job in plans.iter().flat_map(|plan| &plan.jobs) {
        match job {
            Job::UnitScale { .. } => {}
            Job::Stacked { bits: 16, .. } => copied += 1,
            Job::Affine { bits, .. } | Job::Stacked { bits, .. } => {
                *quantized.entry(*bits).or_insert(0) += 1;
            }
            _ => copied += 1,
        }
    }
    peak.sample();
    Ok(HfConvertReport {
        quantized,
        copied,
        skipped_bf16,
        units_written: written,
        units_resumed: resumed,
        elapsed_s: started.elapsed().as_secs_f64(),
        peak_footprint_bytes: peak.peak(),
        output_bytes: files.iter().map(|f| f.size).sum(),
        files,
    })
}
