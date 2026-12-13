//! Text loading of Flash-Next q4e8 and affine MLX Qwen4-MoE.
//!
//! Reads are bounded by `pread`: only the requested ranges are read, and the
//! affine tensors are dequantized on demand (dense matrix, block of rows,
//! chosen rows or one expert of a `switch_mlp` stack). Opening checks the
//! config, the exact tensor inventory, the weight/scales/biases triplets and
//! the bits, the n-gram table and its hash parameters. The MTP head is
//! validated on its metadata only.

mod mlx;
#[cfg(all(test, feature = "devtools"))]
mod mlx_tests;

use mlx::AffineNgrams;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};

use safetensors::Dtype;

use super::{read_shard_header, ShardHeader, ShardTensorEntry};
use crate::qwen4_exp::ngram::{head_vocab_sizes, layer_multipliers, NGRAM_SEED};
use crate::safetensor::pread_exact;
use crate::safetensor::{bytes_to_dense_f32, f8_e4m3_to_f32};
use crate::{dequantize_affine_u32, AffineQuantizedTensor, InferError, Result, Tensor};

const TRUNK: &str = "language_model.model.";
/// Bound on config dimensions (2^20): products stay representable.
const MAX_DIM: usize = 1 << 20;
const LM_HEAD: &str = "language_model.lm_head";

/// Type of a trunk layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4ExpLayerKind {
    /// Gated DeltaNet.
    Linear,
    /// QSA attention (indexer + GQA attention with a sigmoid gate).
    Full,
}

/// Text config of `qwen4_exp`, reduced to what the reference forward uses.
#[derive(Clone, Debug)]
pub struct Qwen4ExpConfig {
    pub hidden: usize,
    pub layer_kinds: Vec<Qwen4ExpLayerKind>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub linear_key_heads: usize,
    pub linear_value_heads: usize,
    pub linear_key_dim: usize,
    pub linear_value_dim: usize,
    pub conv_kernel: usize,
    pub experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    pub norm_topk_prob: bool,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub indexer_budget: usize,
    pub indexer_compress: usize,
    pub indexer_head_dim: usize,
    pub indexer_heads: usize,
    pub ple_layer: usize,
    pub ple_dim: usize,
    pub ple_conv_kernel: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_base: u64,
    pub vocab: usize,
    pub eos: u64,
    pub rms_eps: f32,
    /// DeltaNet output gate: `σ(z)` (Flash-Next) or `SiLU(z)`.
    pub sigmoid_output_gate: bool,
    pub mtp_layers: usize,
}

/// Path of the n-gram table named by `ngram/meta.json`: relative and under
/// `ngram/`. An absolute path or one containing `..` would escape provenance.
pub(crate) fn ngram_table_path(dir: &Path, file: &str) -> Result<PathBuf> {
    let relative = Path::new(file);
    let contained = contained_relative(relative);
    if !contained {
        return Err(cfg_err(format!(
            "ngram/meta.json: file {file:?} outside ngram/"
        )));
    }
    Ok(dir.join("ngram").join(relative))
}

fn contained_relative(path: &Path) -> bool {
    path.components().next().is_some()
        && path
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
}

fn cfg_err(message: impl Into<String>) -> InferError {
    InferError::Config(format!("qwen4_exp: {}", message.into()))
}

fn field<'a>(text: &'a serde_json::Value, key: &str) -> Result<&'a serde_json::Value> {
    text.get(key)
        .ok_or_else(|| cfg_err(format!("{key} missing")))
}

fn usize_of(text: &serde_json::Value, key: &str) -> Result<usize> {
    field(text, key)?
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| cfg_err(format!("{key} integer expected")))
}

fn usize_or(text: &serde_json::Value, key: &str, default: usize) -> Result<usize> {
    match text.get(key) {
        None | Some(serde_json::Value::Null) => Ok(default),
        Some(_) => usize_of(text, key),
    }
}

impl Qwen4ExpConfig {
    /// Reads the config (root or `text_config`) and rejects only the invariants
    /// the code assumes (see upstream `validate_architecture`).
    ///
    /// # Errors
    ///
    /// Returns an error if a field is missing or violates an invariant.
    pub fn from_json(config: &serde_json::Value) -> Result<Self> {
        let model_type = config.get("model_type").and_then(|v| v.as_str());
        if !matches!(
            model_type,
            Some("qwen4_exp" | "qwen4_exp_text" | "qwen4_moe" | "qwen4_moe_text")
        ) {
            return Err(cfg_err(format!("model_type={model_type:?}")));
        }
        let text = config.get("text_config").unwrap_or(config);
        let layers = usize_of(text, "num_hidden_layers")?;
        let kinds = field(text, "layer_types")?
            .as_array()
            .ok_or_else(|| cfg_err("layer_types not a list"))?
            .iter()
            .map(|v| match v.as_str() {
                Some("linear_attention") => Ok(Qwen4ExpLayerKind::Linear),
                Some("full_attention" | "indexed_attention") => Ok(Qwen4ExpLayerKind::Full),
                other => Err(cfg_err(format!("layer type {other:?}"))),
            })
            .collect::<Result<Vec<_>>>()?;
        if kinds.len() != layers || layers == 0 {
            return Err(cfg_err(format!(
                "{} types for {layers} layers",
                kinds.len()
            )));
        }
        let head_dim = usize_of(text, "head_dim")?;
        let rope = text.get("rope_parameters");
        let partial = rope
            .and_then(|r| r.get("partial_rotary_factor"))
            .or_else(|| text.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let rope_theta = rope
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| text.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .ok_or_else(|| cfg_err("rope_theta missing"))?;
        // Upstream `int(head_dim * partial)`, rounded down to even for RoPE.
        let rotary_dim = ((head_dim as f64 * partial) as usize) & !1;
        let ple_ids = field(text, "ple_layer_ids")?
            .as_array()
            .ok_or_else(|| cfg_err("ple_layer_ids not a list"))?;
        let ple_layer = match ple_ids[..] {
            [ref id] => id
                .as_u64()
                .filter(|id| *id >= 1 && *id as usize <= layers)
                .map(|id| id as usize - 1)
                .ok_or_else(|| cfg_err(format!("ple_layer_ids={ple_ids:?}")))?,
            _ => {
                return Err(cfg_err(format!(
                    "ple_layer_ids={ple_ids:?}: one layer expected"
                )))
            }
        };
        let gate = text
            .get("output_gate_type")
            .and_then(|v| v.as_str())
            .unwrap_or("silu");
        let eos = match field(text, "eos_token_id")? {
            serde_json::Value::Array(ids) => ids.first().and_then(|v| v.as_u64()),
            value => value.as_u64(),
        }
        .ok_or_else(|| cfg_err("eos_token_id"))?;
        let cfg = Self {
            hidden: usize_of(text, "hidden_size")?,
            layer_kinds: kinds,
            heads: usize_of(text, "num_attention_heads")?,
            kv_heads: usize_of(text, "num_key_value_heads")?,
            head_dim,
            rotary_dim,
            rope_theta,
            linear_key_heads: usize_of(text, "linear_num_key_heads")?,
            linear_value_heads: usize_of(text, "linear_num_value_heads")?,
            linear_key_dim: usize_of(text, "linear_key_head_dim")?,
            linear_value_dim: usize_of(text, "linear_value_head_dim")?,
            conv_kernel: usize_of(text, "linear_conv_kernel_dim")?,
            experts: usize_of(text, "num_experts")?,
            top_k: usize_of(text, "num_experts_per_tok")?,
            moe_inter: usize_of(text, "moe_intermediate_size")?,
            shared_inter: usize_of(text, "shared_expert_intermediate_size")?,
            norm_topk_prob: text
                .get("norm_topk_prob")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            hc_count: usize_of(text, "hc_count")?,
            hc_lowrank: usize_of(text, "hc_lowrank")?,
            indexer_budget: usize_of(text, "indexer_budget")?,
            indexer_compress: usize_of(text, "indexer_compress_ratio")?,
            indexer_head_dim: usize_of(text, "indexer_head_dim")?,
            indexer_heads: usize_of(text, "indexer_n_heads")?,
            ple_layer,
            ple_dim: usize_of(text, "ple_embed_dim")?,
            ple_conv_kernel: usize_or(text, "ple_conv_kernel_size", 4)?,
            ngram_size: usize_of(text, "ngram_size")?,
            heads_per_ngram: usize_of(text, "heads_per_ngram")?,
            ngram_vocab_base: usize_of(text, "ngram_vocab_size_base")? as u64,
            vocab: usize_of(text, "vocab_size")?,
            eos,
            rms_eps: text
                .get("rms_norm_eps")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0e-6) as f32,
            sigmoid_output_gate: match gate {
                "sigmoid" => true,
                "silu" | "swish" => false,
                other => return Err(cfg_err(format!("output_gate_type={other}"))),
            },
            mtp_layers: usize_or(text, "mtp_num_hidden_layers", 0)?,
        };
        cfg.validate(usize_or(text, "indexer_kv_heads", 1)?)?;
        Ok(cfg)
    }

    /// Invariants checked **in order**: each condition is evaluated only if the
    /// previous ones hold (no division by zero or overflow).
    fn validate(&self, indexer_kv_heads: usize) -> Result<()> {
        let fail = |what: &str| Err(cfg_err(format!("invariant violated: {what}")));
        // Bounds: products of three dimensions stay < 2^60.
        let dims = [
            self.hidden,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.linear_key_heads,
            self.linear_value_heads,
            self.linear_key_dim,
            self.linear_value_dim,
            self.conv_kernel,
            self.experts,
            self.moe_inter,
            self.shared_inter,
            self.hc_count,
            self.hc_lowrank,
            self.indexer_budget,
            self.indexer_compress,
            self.indexer_head_dim,
            self.indexer_heads,
            self.ple_dim,
            self.ple_conv_kernel,
            self.vocab,
        ];
        if dims.iter().any(|d| *d == 0 || *d > MAX_DIM) {
            return fail("dimensions in 1..=2^20");
        }
        if self.hc_count < 2 {
            return fail("hc_count > 1");
        }
        if indexer_kv_heads != 1 {
            return fail("indexer_kv_heads = 1");
        }
        if !self.indexer_budget.is_multiple_of(self.indexer_compress) {
            return fail("indexer_budget multiple of indexer_compress_ratio");
        }
        if self.layer_kinds[self.ple_layer] != Qwen4ExpLayerKind::Linear {
            return fail("PLE layer of type linear_attention");
        }
        if self.rotary_dim > self.indexer_head_dim || self.rotary_dim > self.head_dim {
            return fail("rotary_dim ≤ indexer_head_dim and head_dim");
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return fail("GQA heads");
        }
        if !self
            .linear_value_heads
            .is_multiple_of(self.linear_key_heads)
        {
            return fail("DeltaNet heads");
        }
        if self.top_k == 0 || self.top_k > self.experts {
            return fail("1 ≤ top_k ≤ experts");
        }
        if self.ngram_size < 2 || self.ngram_size > 8 || self.heads_per_ngram == 0 {
            return fail("ngram_size in 2..=8 and heads_per_ngram ≥ 1");
        }
        let heads = (self.ngram_size - 1)
            .checked_mul(self.heads_per_ngram)
            .filter(|h| *h <= MAX_DIM);
        if heads.is_none_or(|h| !self.ple_dim.is_multiple_of(h)) {
            return fail("ple_embed_dim divisible by the number of n-gram heads");
        }
        if !(1..=u32::MAX as u64).contains(&self.ngram_vocab_base) {
            return fail("ngram_vocab_size_base out of range");
        }
        if self.mtp_layers > 1 {
            return fail("mtp_num_hidden_layers ≤ 1");
        }
        Ok(())
    }

    /// Number of n-gram heads (bigrams, then trigrams, ...).
    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Width of the widened residual `hc_count × hidden`.
    pub fn hc_width(&self) -> usize {
        self.hc_count * self.hidden
    }
}

/// Storage of the n-gram rows: E4M3 file or indexed affine fragments.
enum NgramStorage {
    E4m3 { path: PathBuf, file: File },
    Affine(AffineNgrams),
}

struct NgramTable {
    storage: NgramStorage,
    rows: u64,
    width: usize,
    scale: f32,
}

/// Verified n-gram hash parameters.
#[derive(Clone, Debug)]
pub struct Qwen4ExpNgramParams {
    pub multipliers: Vec<i64>,
    pub vocab_sizes: Vec<i64>,
    pub offsets: Vec<i64>,
}

/// Background n-gram prefetch started by
/// [`Qwen4ExpCheckpoint::prefetch_ngrams`]; dropping it stops the reads.
pub struct NgramPrefetch {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only tests join the prefetch thread")
    )]
    thread: Option<std::thread::JoinHandle<u64>>,
}

impl NgramPrefetch {
    /// Waits for the prefetch and returns the bytes it read.
    #[cfg(test)]
    fn join(mut self) -> u64 {
        self.thread
            .take()
            .and_then(|thread| thread.join().ok())
            .unwrap_or(0)
    }
}

impl Drop for NgramPrefetch {
    fn drop(&mut self) {
        // Not joined: the caller holds the handle while the table is useful
        // (a failed load drops it early); pending reads then stop.
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Opened and validated `qwen4_exp` q4e8 checkpoint.
pub struct Qwen4ExpCheckpoint {
    pub config: Qwen4ExpConfig,
    dir: PathBuf,
    shards: Vec<ShardHeader>,
    files: Vec<File>,
    index: HashMap<String, (usize, ShardTensorEntry)>,
    group_size: usize,
    default_bits: usize,
    overrides: HashMap<String, (usize, usize)>,
    ngram: NgramTable,
    pub ngram_params: Qwen4ExpNgramParams,
}

fn io(path: &Path, source: std::io::Error) -> InferError {
    InferError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn read_json(path: &Path) -> Result<serde_json::Value> {
    let raw = std::fs::read(path).map_err(|e| io(path, e))?;
    serde_json::from_slice(&raw).map_err(|source| InferError::Json {
        path: path.to_path_buf(),
        source,
    })
}

/// Expected role of an output tensor name (no suffix for affine tensors).
#[derive(Clone, Debug)]
enum Expect {
    /// Affine `[rows, cols]` (or stacked `[E, rows, cols]` if `stack`).
    Affine {
        rows: usize,
        cols: usize,
        stack: Option<usize>,
    },
    /// Copied (float) tensor, exact shape.
    Float(Vec<usize>),
    /// I64 metadata.
    Int(Vec<usize>),
}

fn affine(rows: usize, cols: usize) -> Expect {
    Expect::Affine {
        rows,
        cols,
        stack: None,
    }
}

/// Hyper-connection mixer (grouped norm, `W_down`, `W_up`) under `p`.
fn push_mixer(c: &Qwen4ExpConfig, p: &str, out: &mut Vec<(String, Expect)>) {
    let hc = c.hc_width();
    out.push((format!("{p}hc_norm.weight"), Expect::Float(vec![hc])));
    out.push((
        format!("{p}input_mix_weight_down"),
        affine(c.hc_lowrank, hc),
    ));
    out.push((format!("{p}input_mix_weight_up"), affine(hc, c.hc_lowrank)));
}

/// Tensors of a layer (trunk or MTP) under prefix `p`.
fn push_layer(
    c: &Qwen4ExpConfig,
    p: &str,
    kind: Qwen4ExpLayerKind,
    with_ple: bool,
    out: &mut Vec<(String, Expect)>,
) {
    let (h, hc) = (c.hidden, c.hc_width());
    for hcn in ["attn_hyper_connection.", "mlp_hyper_connection."] {
        push_mixer(c, &format!("{p}{hcn}"), out);
        out.push((
            format!("{p}{hcn}block_inject_weight.weight"),
            Expect::Float(vec![c.hc_count, hc]),
        ));
    }
    out.push((
        format!("{p}mlp.gate.weight"),
        Expect::Float(vec![c.experts, h]),
    ));
    out.push((
        format!("{p}mlp.shared_expert_gate.weight"),
        Expect::Float(vec![1, h]),
    ));
    out.push((
        format!("{p}mlp.shared_expert.gate_proj"),
        affine(c.shared_inter, h),
    ));
    out.push((
        format!("{p}mlp.shared_expert.up_proj"),
        affine(c.shared_inter, h),
    ));
    out.push((
        format!("{p}mlp.shared_expert.down_proj"),
        affine(h, c.shared_inter),
    ));
    for (proj, rows, cols) in [
        ("gate_proj", c.moe_inter, h),
        ("up_proj", c.moe_inter, h),
        ("down_proj", h, c.moe_inter),
    ] {
        out.push((
            format!("{p}mlp.switch_mlp.{proj}"),
            Expect::Affine {
                rows,
                cols,
                stack: Some(c.experts),
            },
        ));
    }
    let key_dim = c.linear_key_heads * c.linear_key_dim;
    let value_dim = c.linear_value_heads * c.linear_value_dim;
    match kind {
        Qwen4ExpLayerKind::Linear => {
            let l = format!("{p}linear_attn.");
            let vh = c.linear_value_heads;
            out.push((
                format!("{l}in_proj_qkv"),
                affine(2 * key_dim + value_dim, h),
            ));
            out.push((format!("{l}in_proj_z"), affine(value_dim, h)));
            out.push((format!("{l}out_proj"), affine(h, value_dim)));
            out.push((format!("{l}in_proj_a.weight"), Expect::Float(vec![vh, h])));
            out.push((format!("{l}in_proj_b.weight"), Expect::Float(vec![vh, h])));
            out.push((
                format!("{l}conv1d.weight"),
                Expect::Float(vec![2 * key_dim + value_dim, 1, c.conv_kernel]),
            ));
            out.push((format!("{l}A_log"), Expect::Float(vec![vh])));
            out.push((format!("{l}dt_bias"), Expect::Float(vec![vh])));
            out.push((
                format!("{l}norm.weight"),
                Expect::Float(vec![c.linear_value_dim]),
            ));
        }
        Qwen4ExpLayerKind::Full => {
            let a = format!("{p}self_attn.");
            let ihd = c.indexer_head_dim;
            out.push((format!("{a}q_proj"), affine(2 * c.heads * c.head_dim, h)));
            out.push((format!("{a}k_proj"), affine(c.kv_heads * c.head_dim, h)));
            out.push((format!("{a}v_proj"), affine(c.kv_heads * c.head_dim, h)));
            out.push((format!("{a}o_proj"), affine(h, c.heads * c.head_dim)));
            out.push((format!("{a}q_norm.weight"), Expect::Float(vec![c.head_dim])));
            out.push((format!("{a}k_norm.weight"), Expect::Float(vec![c.head_dim])));
            out.push((
                format!("{a}indexer.index_qk_proj"),
                affine((c.indexer_heads + 1) * ihd, h),
            ));
            out.push((
                format!("{a}indexer.q_layernorm.weight"),
                Expect::Float(vec![ihd]),
            ));
            out.push((
                format!("{a}indexer.k_layernorm.weight"),
                Expect::Float(vec![ihd]),
            ));
        }
    }
    if with_ple {
        let e = format!("{p}ple.");
        let heads = c.ngram_heads();
        out.push((format!("{e}key_proj"), affine(hc, c.ple_dim)));
        out.push((format!("{e}value_proj"), affine(h, c.ple_dim)));
        for norm in ["norm_conv", "norm_key", "norm_query"] {
            out.push((format!("{e}{norm}.weight"), Expect::Float(vec![hc])));
        }
        out.push((
            format!("{e}conv1d.weight"),
            Expect::Float(vec![hc, 1, c.ple_conv_kernel]),
        ));
        let pe = format!("{e}ple_embedding.");
        out.push((
            format!("{pe}layer_multipliers"),
            Expect::Int(vec![c.ngram_size]),
        ));
        out.push((
            format!("{pe}ngram_heads_vocab_sizes"),
            Expect::Int(vec![heads]),
        ));
        out.push((format!("{pe}ngram_heads_offsets"), Expect::Int(vec![heads])));
        out.push((
            format!("{pe}ngram_embedding.weight_scale"),
            Expect::Float(vec![1]),
        ));
    }
}

/// Expected trunk inventory (indexed shards).
fn expected_tensors(c: &Qwen4ExpConfig) -> Vec<(String, Expect)> {
    let mut out = vec![
        (format!("{TRUNK}embed_tokens"), affine(c.vocab, c.hidden)),
        (LM_HEAD.to_string(), affine(c.vocab, c.hidden)),
    ];
    push_mixer(c, &format!("{TRUNK}hyper_connection_mixer."), &mut out);
    for (layer, kind) in c.layer_kinds.iter().enumerate() {
        push_layer(
            c,
            &format!("{TRUNK}layers.{layer}."),
            *kind,
            layer == c.ple_layer,
            &mut out,
        );
    }
    out
}

/// Expected inventory of the `mtp.safetensors` sidecar (one QSA + MoE layer).
fn expected_mtp_tensors(c: &Qwen4ExpConfig) -> Vec<(String, Expect)> {
    let (h, hc) = (c.hidden, c.hc_width());
    let mut out = vec![
        ("mtp.fc_embedding".to_string(), affine(h, h)),
        ("mtp.fc_hidden".to_string(), affine(h, h)),
        (
            "mtp.pre_fc_norm_embedding.weight".to_string(),
            Expect::Float(vec![h]),
        ),
        (
            "mtp.pre_fc_norm_hidden.weight".to_string(),
            Expect::Float(vec![hc]),
        ),
    ];
    push_mixer(c, "mtp.hyper_connection_mixer.", &mut out);
    push_layer(c, "mtp.layers.0.", Qwen4ExpLayerKind::Full, false, &mut out);
    out
}

/// Indexes the tensors of a shard after a physical check: known dtype,
/// length = product(shape) × size, range within the file.
fn index_shard(
    header: &ShardHeader,
    file_len: u64,
    shard: usize,
    entries: &mut HashMap<String, (usize, ShardTensorEntry)>,
) -> Result<()> {
    for (tensor, entry) in &header.tensors {
        let size = dtype_size(entry.dtype)
            .ok_or_else(|| cfg_err(format!("{tensor}: unexpected dtype {:?}", entry.dtype)))?;
        let expected = entry
            .shape
            .iter()
            .try_fold(size, |acc, d| acc.checked_mul(*d))
            .ok_or_else(|| cfg_err(format!("{tensor}: shape too large")))?;
        let [start, end] = entry.data_offsets;
        let physical = header.data_start.checked_add(end as u64);
        if end.checked_sub(start) != Some(expected) || physical.is_none_or(|p| p > file_len) {
            return Err(cfg_err(format!("{tensor}: inconsistent range")));
        }
        if entries
            .insert(tensor.clone(), (shard, entry.clone()))
            .is_some()
        {
            return Err(cfg_err(format!("{tensor}: duplicate")));
        }
    }
    Ok(())
}

fn dtype_size(dtype: Dtype) -> Option<usize> {
    match dtype {
        Dtype::U8 | Dtype::F8_E4M3 => Some(1),
        Dtype::BF16 | Dtype::F16 => Some(2),
        Dtype::F32 | Dtype::U32 => Some(4),
        Dtype::I64 => Some(8),
        _ => None,
    }
}

impl Qwen4ExpCheckpoint {
    /// Opens a Flash-Next folder from `convert-qwen4exp` or an MLX Qwen4-MoE checkpoint.
    ///
    /// # Errors
    ///
    /// Returns an error on an invalid config, a missing, unexpected or
    /// malformed tensor, bits inconsistent with the config, a range outside
    /// the file, or an inconsistent n-gram table or hash parameters.
    pub fn open(dir: &Path) -> Result<Self> {
        let config_json = read_json(&dir.join("config.json"))?;
        let config = Qwen4ExpConfig::from_json(&config_json)?;
        let mlx = matches!(
            config_json["model_type"].as_str(),
            Some("qwen4_moe" | "qwen4_moe_text")
        );
        let quant = config_json
            .get("quantization")
            .and_then(|q| q.as_object())
            .ok_or_else(|| cfg_err("quantization block missing"))?;
        let group_size = quant
            .get("group_size")
            .and_then(|v| v.as_u64())
            .filter(|gs| *gs > 0 && *gs as usize <= MAX_DIM)
            .ok_or_else(|| cfg_err("quantization.group_size in 1..=2^20"))?
            as usize;
        let default_bits = quant
            .get("bits")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| cfg_err("quantization.bits"))? as usize;
        let valid_bits = |bits: u64| matches!(bits, 2 | 3 | 4 | 5 | 6 | 8);
        if !valid_bits(default_bits as u64) {
            return Err(cfg_err(format!(
                "quantization.bits={default_bits} not in {{2,3,4,5,6,8}}"
            )));
        }
        if quant.get("mode").is_some_and(|mode| mode != "affine") {
            return Err(cfg_err("affine quantization required"));
        }
        let mut overrides = HashMap::new();
        for (key, value) in quant {
            if value.is_object() {
                let bits = value
                    .get("bits")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| cfg_err(format!("{key}: invalid bits")))?;
                if !valid_bits(bits) {
                    return Err(cfg_err(format!(
                        "{key}: bits={bits} not in {{2,3,4,5,6,8}}"
                    )));
                }
                let gs = value.get("group_size").and_then(|v| v.as_u64());
                let gs = gs
                    .filter(|gs| (1..=MAX_DIM as u64).contains(gs))
                    .ok_or_else(|| cfg_err(format!("{key}: invalid group_size")))?
                    as usize;
                if (!mlx && gs != group_size)
                    || value.get("mode").is_some_and(|mode| mode != "affine")
                {
                    return Err(cfg_err(format!("{key}: incompatible group_size or mode")));
                }
                overrides.insert(key.clone(), (bits as usize, gs));
            }
        }
        let index = read_json(&dir.join("model.safetensors.index.json"))?;
        let weight_map = index
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| cfg_err("index without weight_map"))?;
        let names: BTreeSet<String> = weight_map
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        let mut shards = Vec::new();
        let mut files = Vec::new();
        let mut entries = HashMap::new();
        for (shard_index, name) in names.iter().enumerate() {
            if !contained_relative(Path::new(name)) {
                return Err(cfg_err(format!("invalid shard name: {name}")));
            }
            let path = dir.join(name);
            let header = read_shard_header(&path)?;
            let file = File::open(&path).map_err(|e| io(&path, e))?;
            let len = file.metadata().map_err(|e| io(&path, e))?.len();
            for tensor in header.tensors.keys() {
                if weight_map.get(tensor).and_then(|v| v.as_str()) != Some(name.as_str()) {
                    return Err(cfg_err(format!("{tensor}: index and header disagree")));
                }
            }
            index_shard(&header, len, shard_index, &mut entries)?;
            shards.push(header);
            files.push(file);
        }
        if entries.len() != weight_map.len() {
            return Err(cfg_err("index and headers have different sizes"));
        }
        let ngram = if mlx {
            // The text path reads only the trunk. Vision and the MTP head have
            // their own weights in these same files.
            entries.retain(|name, _| !name.starts_with("vision_tower."));
            let text = config_json.get("text_config").unwrap_or(&config_json);
            AffineNgrams::table(&config, text, &entries)?
        } else {
            Self::open_ngram(dir, &config)?
        };
        let mut checkpoint = Self {
            config,
            dir: dir.to_path_buf(),
            shards,
            files,
            index: entries,
            group_size,
            default_bits,
            overrides,
            ngram,
            ngram_params: Qwen4ExpNgramParams {
                multipliers: Vec::new(),
                vocab_sizes: Vec::new(),
                offsets: Vec::new(),
            },
        };
        checkpoint.validate_inventory()?;
        checkpoint.ngram_params = checkpoint.verify_ngram_params()?;
        if !mlx && checkpoint.config.mtp_layers == 1 {
            checkpoint.attach_mtp_sidecar()?;
        }
        Ok(checkpoint)
    }

    fn open_ngram(dir: &Path, config: &Qwen4ExpConfig) -> Result<NgramTable> {
        let meta = read_json(&dir.join("ngram/meta.json"))?;
        let shape = meta
            .get("shape")
            .and_then(|v| v.as_array())
            .and_then(|s| Some((s.first()?.as_u64()?, s.get(1)?.as_u64()?)))
            .ok_or_else(|| cfg_err("ngram/meta.json: shape"))?;
        let scale = meta
            .get("weight_scale")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| cfg_err("ngram/meta.json: weight_scale"))? as f32;
        let file_name = meta
            .get("file")
            .and_then(|v| v.as_str())
            .ok_or_else(|| cfg_err("ngram/meta.json: file"))?;
        let width = usize::try_from(shape.1)
            .ok()
            .filter(|w| *w <= MAX_DIM)
            .ok_or_else(|| cfg_err(format!("ngram/meta.json: width {}", shape.1)))?;
        if width.checked_mul(config.ngram_heads()) != Some(config.ple_dim)
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Err(cfg_err(format!(
                "n-gram table width {width}, scale {scale} inconsistent"
            )));
        }
        let expected_len = shape
            .0
            .checked_mul(shape.1)
            .ok_or_else(|| cfg_err("ngram/meta.json: shape too large"))?;
        let path = ngram_table_path(dir, file_name)?;
        let file = File::open(&path).map_err(|e| io(&path, e))?;
        let len = file.metadata().map_err(|e| io(&path, e))?.len();
        if len != expected_len {
            return Err(cfg_err(format!(
                "n-gram table: {len} bytes, {expected_len} expected"
            )));
        }
        Ok(NgramTable {
            storage: NgramStorage::E4m3 { path, file },
            rows: shape.0,
            width,
            scale,
        })
    }

    fn validate_inventory(&self) -> Result<()> {
        let mut expected = expected_tensors(&self.config);
        if let NgramStorage::Affine(table) = &self.ngram.storage {
            if self.config.mtp_layers == 1 {
                expected.extend(expected_mtp_tensors(&self.config));
            }
            table.extend_inventory(&mut expected, self.ngram.width);
            mlx::adapt_inventory(&mut expected, &self.index)?;
        }
        self.validate_entries(&self.index, &expected)
    }

    /// Checks that `index` contains exactly `expected` (shapes, dtypes, triplets).
    fn validate_entries(
        &self,
        index: &HashMap<String, (usize, ShardTensorEntry)>,
        expected: &[(String, Expect)],
    ) -> Result<()> {
        let entry = |name: &str| {
            index
                .get(name)
                .map(|(_, e)| e)
                .ok_or_else(|| InferError::MissingWeight(name.to_string()))
        };
        let expect_entry = |name: &str, dtype: Dtype, shape: &[usize]| -> Result<()> {
            let e = entry(name)?;
            if e.dtype != dtype || e.shape != shape {
                return Err(cfg_err(format!(
                    "{name}: {:?} {:?}, expected {dtype:?} {shape:?}",
                    e.dtype, e.shape
                )));
            }
            Ok(())
        };
        let mut seen = BTreeSet::new();
        for (name, expect) in expected.iter().cloned() {
            match expect {
                Expect::Affine { rows, cols, stack } => {
                    let (bits, group_size) = self.quantization_of(&name);
                    let groups = cols / group_size;
                    // bits ∈ {2,3,4,5,6,8} (checked at open): bounded product.
                    let packed_bits = cols
                        .checked_mul(bits)
                        .ok_or_else(|| cfg_err(format!("{name}: {cols}×{bits} overflows")))?;
                    if cols % group_size != 0 || packed_bits % 32 != 0 {
                        return Err(cfg_err(format!("{name}: {cols} columns / u{bits}")));
                    }
                    let lead: Vec<usize> = stack.into_iter().collect();
                    let shape = |last| {
                        let mut s = lead.clone();
                        s.extend([rows, last]);
                        s
                    };
                    expect_entry(
                        &format!("{name}.weight"),
                        Dtype::U32,
                        &shape(packed_bits / 32),
                    )?;
                    expect_entry(&format!("{name}.scales"), Dtype::BF16, &shape(groups))?;
                    expect_entry(&format!("{name}.biases"), Dtype::BF16, &shape(groups))?;
                    for suffix in [".weight", ".scales", ".biases"] {
                        seen.insert(format!("{name}{suffix}"));
                    }
                }
                Expect::Float(shape) => {
                    let entry = entry(&name)?;
                    if !matches!(entry.dtype, Dtype::BF16 | Dtype::F32 | Dtype::F16)
                        || entry.shape != shape
                    {
                        return Err(cfg_err(format!(
                            "{name}: {:?} {:?}, expected float {shape:?}",
                            entry.dtype, entry.shape
                        )));
                    }
                    seen.insert(name);
                }
                Expect::Int(shape) => {
                    expect_entry(&name, Dtype::I64, &shape)?;
                    seen.insert(name);
                }
            }
        }
        if let Some(extra) = index.keys().find(|name| !seen.contains(*name)) {
            return Err(cfg_err(format!("unexpected tensor: {extra}")));
        }
        Ok(())
    }

    fn verify_ngram_params(&mut self) -> Result<Qwen4ExpNgramParams> {
        let c = &self.config;
        let p = format!("{TRUNK}layers.{}.ple.ple_embedding.", c.ple_layer);
        let multipliers = self.i64s(&format!("{p}layer_multipliers"))?;
        let vocab_sizes = self.i64s(&format!("{p}ngram_heads_vocab_sizes"))?;
        let offsets = self.i64s(&format!("{p}ngram_heads_offsets"))?;
        if multipliers != layer_multipliers(c.vocab as u64, c.ngram_size, 0, NGRAM_SEED)
            || vocab_sizes != head_vocab_sizes(c.ngram_vocab_base, c.ngram_heads())
        {
            return Err(cfg_err(
                "n-gram hash buffers differ from the SplitMix64 recomputation (seed 1234)",
            ));
        }
        let mut running = 0_i64;
        for (offset, size) in offsets.iter().zip(&vocab_sizes) {
            if *offset != running {
                return Err(cfg_err("ngram_heads_offsets inconsistent"));
            }
            running += size;
        }
        if running as u64 > self.ngram.rows {
            return Err(cfg_err("n-gram table shorter than the heads vocabulary"));
        }
        let name = format!("{p}ngram_embedding.weight_scale");
        let scale = self.floats(&name)?[0]; // the inventory requires shape [1]
        if let NgramStorage::Affine(table) = &self.ngram.storage {
            table.validate_padding(running as u64, self.ngram.rows)?;
            if self.entry(&name)?.1.dtype != Dtype::BF16 || !scale.is_finite() || scale <= 0.0 {
                return Err(cfg_err("invalid MLX n-gram BF16 scale"));
            }
            // NOTE: mlx-vlm 0.8.4 ignores weight_scale when the table is stored as
            // affine fragments. The oQ4e-mtp checkpoint (rev. 1818a05) sets it to 1,
            // so both readings coincide. A different scale must be rechecked against MLX.
            self.ngram.scale = scale;
        } else if scale != self.ngram.scale {
            return Err(cfg_err("shard weight_scale differs from ngram/meta.json"));
        }
        Ok(Qwen4ExpNgramParams {
            multipliers,
            vocab_sizes,
            offsets,
        })
    }

    /// Validates the full MTP sidecar inventory on metadata only (shapes,
    /// dtypes, triplets, physical ranges), then adds it as an extra shard:
    /// its `mtp.*` tensors read like the trunk's.
    fn attach_mtp_sidecar(&mut self) -> Result<()> {
        let path = self.dir.join("mtp.safetensors");
        let header = read_shard_header(&path)?;
        let file = File::open(&path).map_err(|e| io(&path, e))?;
        let len = file.metadata().map_err(|e| io(&path, e))?.len();
        let shard = self.shards.len();
        let mut index = HashMap::new();
        index_shard(&header, len, shard, &mut index)?;
        self.validate_entries(&index, &expected_mtp_tensors(&self.config))
            .map_err(|e| cfg_err(format!("MTP: {e}")))?;
        if let Some(name) = index.keys().find(|name| self.index.contains_key(*name)) {
            return Err(cfg_err(format!("MTP: {name} already present in the trunk")));
        }
        self.index.extend(index);
        self.shards.push(header);
        self.files.push(file);
        Ok(())
    }

    fn entry(&self, name: &str) -> Result<(usize, &ShardTensorEntry)> {
        self.index
            .get(name)
            .map(|(shard, entry)| (*shard, entry))
            .ok_or_else(|| InferError::MissingWeight(name.to_string()))
    }

    fn read(&self, name: &str, start: usize, len: usize) -> Result<Vec<u8>> {
        let (shard, entry) = self.entry(name)?;
        let total = entry.data_offsets[1] - entry.data_offsets[0];
        if start.checked_add(len).is_none_or(|end| end > total) {
            return Err(InferError::Shape(format!(
                "{name}: read outside the tensor"
            )));
        }
        let offset = self.shards[shard].data_start + (entry.data_offsets[0] + start) as u64;
        let mut buf = vec![0_u8; len];
        pread_exact(&self.files[shard], &mut buf, offset)
            .map_err(|e| io(&self.shards[shard].path, e))?;
        Ok(buf)
    }

    fn quantization_of(&self, base: &str) -> (usize, usize) {
        self.overrides
            .get(base)
            .copied()
            .unwrap_or((self.default_bits, self.group_size))
    }

    /// Copied float tensor (BF16/F32), converted to f32.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing or not a float.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let (_, entry) = self.entry(name)?;
        if entry.dtype == Dtype::U32 {
            let base = name
                .strip_suffix(".weight")
                .ok_or_else(|| cfg_err(format!("{name}: affine weight expected")))?;
            return Ok(self.affine(base)?.into_data());
        }
        let len = entry.data_offsets[1] - entry.data_offsets[0];
        bytes_to_dense_f32(&self.read(name, 0, len)?, entry.dtype, name)
    }

    /// I64 metadata.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing or not I64.
    pub fn i64s(&self, name: &str) -> Result<Vec<i64>> {
        let (_, entry) = self.entry(name)?;
        if entry.dtype != Dtype::I64 {
            return Err(cfg_err(format!("{name}: I64 expected")));
        }
        let len = entry.data_offsets[1] - entry.data_offsets[0];
        Ok(self
            .read(name, 0, len)?
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect())
    }

    /// Rows `rows` of an affine tensor (optionally expert `stack` of a stack),
    /// dequantized to f32 `[rows.len(), cols]`.
    ///
    /// # Errors
    ///
    /// Returns an error if the affine tensor is missing or the range leaves the tensor.
    pub fn affine_rows(
        &self,
        base: &str,
        stack: Option<usize>,
        rows: Range<usize>,
    ) -> Result<Tensor> {
        let (_, weight) = self.entry(&format!("{base}.weight"))?;
        let (_, scales) = self.entry(&format!("{base}.scales"))?;
        let rank = weight.shape.len();
        if !(2..=3).contains(&rank)
            || (rank == 3) != stack.is_some()
            || stack.is_some_and(|index| index >= weight.shape[0])
        {
            return Err(cfg_err(format!("{base}: invalid rank or expert")));
        }
        let (total_rows, packed) = (weight.shape[rank - 2], weight.shape[rank - 1]);
        let groups = scales.shape[rank - 1];
        let (bits, group_size) = self.quantization_of(base);
        if rows.end > total_rows || rows.is_empty() {
            return Err(InferError::Shape(format!(
                "{base}: rows {rows:?} outside [0, {total_rows})"
            )));
        }
        let row0 = stack.unwrap_or(0) * total_rows + rows.start;
        let n = rows.len();
        let words = self.read(&format!("{base}.weight"), row0 * packed * 4, n * packed * 4)?;
        let words: Vec<u32> = words
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let s = self.read(&format!("{base}.scales"), row0 * groups * 2, n * groups * 2)?;
        let b = self.read(&format!("{base}.biases"), row0 * groups * 2, n * groups * 2)?;
        let s = Tensor::from_vec(vec![n, groups], bytes_to_dense_f32(&s, Dtype::BF16, base)?)?;
        let b = Tensor::from_vec(vec![n, groups], bytes_to_dense_f32(&b, Dtype::BF16, base)?)?;
        dequantize_affine_u32(&[n, packed], &words, &s, &b, group_size, bits)
    }

    /// Raw affine triplet (packed, bf16 scales and biases), without
    /// dequantization: one expert of a `switch_mlp` stack if `stack` is given.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing, if the expert is outside the
    /// stack, or on a read failure.
    pub fn quantized(&self, base: &str, stack: Option<usize>) -> Result<AffineQuantizedTensor> {
        let (_, weight) = self.entry(&format!("{base}.weight"))?;
        let (_, scales) = self.entry(&format!("{base}.scales"))?;
        let rank = weight.shape.len();
        let stacked = rank == 3;
        if stacked != stack.is_some() || stack.is_some_and(|e| e >= weight.shape[0]) {
            return Err(InferError::Shape(format!(
                "{base}: expert {stack:?} outside the stack"
            )));
        }
        let (rows, packed) = (weight.shape[rank - 2], weight.shape[rank - 1]);
        let groups = scales.shape[rank - 1];
        let row0 = stack.unwrap_or(0) * rows;
        let words: Vec<u32> = self
            .read(
                &format!("{base}.weight"),
                row0 * packed * 4,
                rows * packed * 4,
            )?
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let s = self.read(
            &format!("{base}.scales"),
            row0 * groups * 2,
            rows * groups * 2,
        )?;
        let b = self.read(
            &format!("{base}.biases"),
            row0 * groups * 2,
            rows * groups * 2,
        )?;
        AffineQuantizedTensor::new(
            &[rows, packed],
            words,
            Tensor::from_vec(
                vec![rows, groups],
                bytes_to_dense_f32(&s, Dtype::BF16, base)?,
            )?,
            Tensor::from_vec(
                vec![rows, groups],
                bytes_to_dense_f32(&b, Dtype::BF16, base)?,
            )?,
            self.quantization_of(base).1,
            self.quantization_of(base).0,
        )
    }

    /// Full affine tensor dequantized to f32 `[rows, cols]`.
    ///
    /// # Errors
    ///
    /// See [`Self::affine_rows`].
    pub fn affine(&self, base: &str) -> Result<Tensor> {
        let (_, weight) = self.entry(&format!("{base}.weight"))?;
        let rows = weight.shape[weight.shape.len() - 2];
        self.affine_rows(base, None, 0..rows)
    }

    /// Expert `index` of a `switch_mlp` stack, dequantized to f32.
    ///
    /// # Errors
    ///
    /// See [`Self::affine_rows`].
    pub fn expert(&self, base: &str, index: usize) -> Result<Tensor> {
        let (_, weight) = self.entry(&format!("{base}.weight"))?;
        if weight.shape.len() != 3 || index >= weight.shape[0] {
            return Err(InferError::Shape(format!(
                "{base}: expert {index} outside the stack"
            )));
        }
        self.affine_rows(base, Some(index), 0..weight.shape[1])
    }

    /// Rows `ids` of the n-gram table, `[ids.len(), width]`, scale applied.
    ///
    /// # Errors
    ///
    /// Returns an error if an id is outside the table, on a truncated read or
    /// a NaN byte.
    pub fn ngram_rows(&self, ids: &[u64]) -> Result<Vec<f32>> {
        let NgramStorage::E4m3 { file, path } = &self.ngram.storage else {
            return self.affine_ngram_rows(ids);
        };
        let width = self.ngram.width;
        let mut out = vec![0.0_f32; ids.len() * width];
        let mut row = vec![0_u8; width];
        for (slot, &id) in out.chunks_exact_mut(width).zip(ids) {
            if id >= self.ngram.rows {
                return Err(InferError::Shape(format!(
                    "n-gram row {id} outside the table"
                )));
            }
            pread_exact(file, &mut row, id * width as u64).map_err(|e| io(path, e))?;
            for (value, &byte) in slot.iter_mut().zip(&row) {
                *value = f8_e4m3_to_f32(byte)
                    .ok_or_else(|| cfg_err(format!("n-gram row {id}: NaN")))?
                    * self.ngram.scale;
            }
        }
        Ok(out)
    }

    /// Stored bytes of the tensors whose name starts with `prefix`, by kind:
    /// `(packed, scales and biases, copied floats)`.
    pub fn tensor_bytes_by_kind(&self, prefix: &str) -> (u64, u64, u64) {
        self.weight_bytes(prefix, false)
    }

    /// Budget of the resident load: excludes tables read from disk and counts
    /// the small MLX projections the loader expands into floats.
    #[cfg(gpu_metal)]
    pub(crate) fn resident_bytes_by_kind(&self, prefix: &str) -> (u64, u64, u64) {
        self.weight_bytes(prefix, true)
    }

    /// Optional u8 source for a prefill GEMM; non-u8 matrices keep their path.
    #[cfg(gpu_metal)]
    pub(crate) fn prefill_int8_dense_source(
        &self,
        base: &str,
    ) -> Result<Option<AffineQuantizedTensor>> {
        let (_, entry) = self.entry(&format!("{base}.weight"))?;
        if entry.dtype == Dtype::U32 && self.quantization_of(base).0 == 8 {
            self.quantized(base, None).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Header-only extra resident payload for the selected trunk copies.
    #[cfg(gpu_metal)]
    pub(crate) fn prefill_int8_bytes(&self, prefix: &str) -> (u64, u64) {
        let mode = crate::runtime_flags::qwen4_int8::mode();
        let (mut moe, mut dense) = (0_u64, 0_u64);
        if !mode.moe() && !mode.dense() {
            return (0, 0);
        }
        for (name, (_, entry)) in self
            .index
            .iter()
            .filter(|(name, _)| name.starts_with(prefix))
        {
            let Some(stem) = name.strip_suffix(".weight") else {
                continue;
            };
            let Some(tail) = stem.strip_prefix("language_model.model.layers.") else {
                continue;
            };
            let Some((_, projection)) = tail.split_once('.') else {
                continue;
            };
            if entry.dtype != Dtype::U32 {
                continue;
            }
            let (bits, gs) = self.quantization_of(stem);
            match entry.shape.as_slice() {
                [e, n, words]
                    if mode.moe()
                        && !mode.moe_exact()
                        && bits == 4
                        && gs == 64
                        && projection.starts_with("mlp.switch_mlp.") =>
                {
                    moe = moe.saturating_add(
                        (*e as u64)
                            .saturating_mul(*n as u64)
                            .saturating_mul((*words as u64) / 8 + 4),
                    );
                }
                [n, words]
                    if mode.dense_exact()
                        && !mode.keeps_dense_projection(projection)
                        && bits == 8
                        && matches!(
                            projection,
                            "linear_attn.in_proj_a"
                                | "linear_attn.in_proj_b"
                                | "mlp.shared_expert_gate"
                                | "mlp.gate"
                        ) =>
                {
                    // Decode retains its expanded f32 tensors. Only these
                    // projections, including a u8 router, need original
                    // u8/bf16 prefill copies.
                    let cells = (*n as u64).saturating_mul((*words as u64).saturating_mul(4));
                    dense = dense.saturating_add(
                        cells.saturating_add((cells / gs as u64).saturating_mul(4)),
                    );
                }
                [n, words]
                    if mode.dense()
                        && !mode.dense_exact()
                        && !mode.keeps_dense_projection(projection)
                        && bits == 8
                        && (mode.replaces_dense()
                            || words
                                .checked_mul(4)
                                .is_some_and(prefill_int8_dense_width_supported))
                        && prefill_int8_dense_projection(projection, gs, *words) =>
                {
                    dense = dense.saturating_add(
                        (*n as u64)
                            .saturating_mul((*words as u64).saturating_mul(4).saturating_add(4)),
                    );
                }
                _ => {}
            }
        }
        (moe, dense)
    }

    /// Header-only replaced u8 payload, new int8 payload, and expanded f32
    /// bytes that the ordinary load plan budgets for these same projections.
    #[cfg(gpu_metal)]
    pub(crate) fn dense_replacement_bytes(&self, prefix: &str) -> (u64, u64, u64) {
        if !crate::runtime_flags::qwen4_int8::mode().replaces_dense() {
            return (0, 0, 0);
        }
        let (mut removed, mut added, mut expanded) = (0, 0, 0);
        for (name, (_, entry)) in self
            .index
            .iter()
            .filter(|(name, _)| name.starts_with(prefix))
        {
            let Some(base) = name.strip_suffix(".weight") else {
                continue;
            };
            let Some((_, projection)) = base
                .strip_prefix("language_model.model.layers.")
                .and_then(|tail| tail.split_once('.'))
            else {
                continue;
            };
            let [n, words] = entry.shape.as_slice() else {
                continue;
            };
            let (bits, gs) = self.quantization_of(base);
            if entry.dtype != Dtype::U32
                || bits != 8
                || !prefill_int8_dense_projection(projection, gs, *words)
            {
                continue;
            }
            let cells = *n as u64 * *words as u64 * 4;
            removed += cells + cells / gs as u64 * 4;
            added += cells + *n as u64 * 4;
            if self.has_affine_ngrams() && mlx::expanded_projection(base) {
                // weight_bytes contributes 2 bytes/value to floats; the load
                // plan budgets 4*floats for the CPU/GPU expanded copies.
                expanded += cells * 8;
            }
        }
        (removed, added, expanded)
    }

    fn weight_bytes(&self, prefix: &str, resident: bool) -> (u64, u64, u64) {
        let mut sizes = (0_u64, 0_u64, 0_u64);
        for (name, (_, entry)) in self
            .index
            .iter()
            .filter(|(name, _)| name.starts_with(prefix))
        {
            if resident && name.contains(".ngram_embedding.shards.") {
                continue;
            }
            let bytes = (entry.data_offsets[1] - entry.data_offsets[0]) as u64;
            if name.ends_with(".scales") || name.ends_with(".biases") {
                sizes.1 += bytes;
            } else if entry.dtype == Dtype::U32 {
                sizes.0 += bytes;
                if resident && self.has_affine_ngrams() {
                    if let Some(base) = name.strip_suffix(".weight") {
                        if mlx::expanded_projection(base) {
                            // The budget treats floats as BF16, then counts the two f32
                            // copies at the load stage.
                            sizes.2 += bytes * 8 / self.quantization_of(base).0 as u64 * 2;
                        }
                    }
                }
            } else {
                sizes.2 += bytes;
            }
        }
        sizes
    }

    /// Number of values in a dequantized n-gram row.
    pub fn ngram_width(&self) -> usize {
        self.ngram.width
    }

    /// Values of the 256 E4M3 bytes multiplied by the per-tensor scale; NaN
    /// for the two NaN codes (rejected on read).
    pub fn ngram_lut(&self) -> Vec<f32> {
        (0..=255_u8)
            .map(|byte| f8_e4m3_to_f32(byte).map_or(f32::NAN, |v| v * self.ngram.scale))
            .collect()
    }

    /// Reads the raw rows `ids` (E4M3) into `out` (`ids.len()·width` bytes),
    /// one positional read per row, in parallel. Rejects a row outside the
    /// table or containing a NaN, like [`Self::ngram_rows`].
    ///
    /// # Errors
    ///
    /// Returns a read, size, index or NaN error.
    pub fn ngram_rows_raw(&self, ids: &[u64], out: &mut [u8]) -> Result<()> {
        use rayon::prelude::*;
        let NgramStorage::E4m3 { file, path } = &self.ngram.storage else {
            return Err(cfg_err("affine MLX n-gram rows: E4M3 read impossible"));
        };
        let width = self.ngram.width;
        if ids.len().checked_mul(width) != Some(out.len()) {
            return Err(InferError::Shape(format!(
                "n-gram rows: {} bytes for {} rows of {width}",
                out.len(),
                ids.len()
            )));
        }
        out.par_chunks_mut(width)
            .zip(ids.par_iter())
            .try_for_each(|(slot, &id)| {
                if id >= self.ngram.rows {
                    return Err(InferError::Shape(format!(
                        "n-gram row {id} outside the table"
                    )));
                }
                pread_exact(file, slot, id * width as u64).map_err(|e| io(path, e))?;
                if slot.iter().any(|b| b & 0x7f == 0x7f) {
                    return Err(cfg_err(format!("n-gram row {id}: NaN")));
                }
                Ok(())
            })
    }

    /// Starts a background thread that reads the n-gram table once, so its
    /// pages are in the page cache when the first prefill needs them.
    ///
    /// NOTE: with a cold page cache the prefill reads every n-gram row from
    /// disk, +41 % end to end at 4k and +27 % at 32k on an M5 Max. Plain
    /// sequential reads, not `madvise`/`F_RDADVISE`: the table is read with
    /// `pread`, never mapped, and a read is the only way to be sure the pages
    /// land. The thread never blocks the caller; a failed read only ends the
    /// prefetch, and dropping the returned handle stops it (failed load).
    /// `SARAGOSSA_QWEN4_NGRAM_PREFETCH=0` turns it off (`None`).
    pub fn prefetch_ngrams(&self) -> Option<NgramPrefetch> {
        if !crate::runtime_flags::env_flag("SARAGOSSA_QWEN4_NGRAM_PREFETCH", true) {
            return None;
        }
        let ranges = match self.ngram_file_ranges() {
            Ok(ranges) => ranges,
            Err(error) => {
                eprintln!("qwen4 n-gram prefetch skipped: {error}");
                return None;
            }
        };
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stopped = stop.clone();
        let spawned = std::thread::Builder::new()
            .name("qwen4-ngram-prefetch".into())
            .spawn(move || {
                // NOTE: 8 MiB of scratch outside the memory guard, negligible
                // next to the trunk it overlaps.
                let mut buf = vec![0_u8; 8 << 20];
                let mut read = 0_u64;
                for (file, mut at, end) in ranges {
                    while at < end {
                        if stopped.load(std::sync::atomic::Ordering::Relaxed) {
                            return read;
                        }
                        let len = usize::try_from(end - at).map_or(buf.len(), |n| n.min(buf.len()));
                        if pread_exact(&file, &mut buf[..len], at).is_err() {
                            return read;
                        }
                        at += len as u64;
                        read += len as u64;
                    }
                }
                read
            });
        match spawned {
            Ok(thread) => Some(NgramPrefetch {
                stop,
                thread: Some(thread),
            }),
            Err(error) => {
                eprintln!("qwen4 n-gram prefetch not started: {error}");
                None
            }
        }
    }

    /// Base names of the MLX n-gram fragments (empty for an E4M3 table).
    #[cfg(test)]
    fn ngram_fragment_bases(&self) -> impl Iterator<Item = &str> {
        match &self.ngram.storage {
            NgramStorage::Affine(table) => Some(table.bases()),
            NgramStorage::E4m3 { .. } => None,
        }
        .into_iter()
        .flatten()
    }

    /// `(file, start, end)` byte ranges holding the n-gram table.
    fn ngram_file_ranges(&self) -> Result<Vec<(File, u64, u64)>> {
        match &self.ngram.storage {
            NgramStorage::E4m3 { file, path } => {
                let len = file.metadata().map_err(|e| io(path, e))?.len();
                Ok(vec![(file.try_clone().map_err(|e| io(path, e))?, 0, len)])
            }
            NgramStorage::Affine(table) => {
                let mut ranges = Vec::new();
                for base in table.bases() {
                    for suffix in ["weight", "scales", "biases"] {
                        let (shard, entry) = self.entry(&format!("{base}.{suffix}"))?;
                        let start = self.shards[shard].data_start + entry.data_offsets[0] as u64;
                        let end = self.shards[shard].data_start + entry.data_offsets[1] as u64;
                        let file = self.files[shard]
                            .try_clone()
                            .map_err(|e| io(&self.shards[shard].path, e))?;
                        ranges.push((file, start, end));
                    }
                }
                Ok(ranges)
            }
        }
    }

    /// Prefix of an output trunk layer.
    pub fn layer_prefix(layer: usize) -> String {
        format!("{TRUNK}layers.{layer}.")
    }

    /// Base name of a global trunk tensor.
    pub fn trunk(name: &str) -> String {
        format!("{TRUNK}{name}")
    }

    /// Base name of the lm_head.
    pub fn lm_head() -> &'static str {
        LM_HEAD
    }
}

/// Activation widths supported by dense-copy registration and its load budget.
#[cfg(gpu_metal)]
pub(crate) fn prefill_int8_dense_width_supported(k: usize) -> bool {
    k != 0 && k.is_multiple_of(64) && k <= 8192
}

/// Matrix calls of the Flash-Next row prefill, excluding gathers, dedicated
/// HC kernels, PLE's single-row calls, the final mixer and MTP.
#[cfg(gpu_metal)]
pub(crate) fn prefill_int8_dense_projection(projection: &str, gs: usize, words: usize) -> bool {
    match projection {
        "linear_attn.in_proj_qkv"
        | "linear_attn.in_proj_z"
        | "linear_attn.in_proj_a"
        | "linear_attn.in_proj_b"
        | "linear_attn.out_proj"
        | "self_attn.q_proj"
        | "self_attn.k_proj"
        | "self_attn.v_proj"
        | "self_attn.o_proj"
        | "self_attn.indexer.index_qk_proj"
        | "mlp.gate"
        | "mlp.shared_expert_gate"
        | "mlp.shared_expert.gate_proj"
        | "mlp.shared_expert.up_proj"
        | "mlp.shared_expert.down_proj"
        | "attn_hyper_connection.input_mix_weight_up"
        | "mlp_hyper_connection.input_mix_weight_up" => true,
        "attn_hyper_connection.input_mix_weight_down"
        | "mlp_hyper_connection.input_mix_weight_down" => !(gs == 64 && words.is_multiple_of(8)),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mini_config() -> serde_json::Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen4exp_mini/source/config.json");
        read_json(&path).expect("invariant: fixture config")
    }

    fn with_text(edit: impl FnOnce(&mut serde_json::Value)) -> Result<Qwen4ExpConfig> {
        let mut config = mini_config();
        edit(&mut config["text_config"]);
        Qwen4ExpConfig::from_json(&config)
    }

    #[cfg(all(gpu_metal, feature = "devtools"))]
    #[test]
    fn qwen4_dense_copy_payload_skips_unsupported_widths() -> Result<()> {
        use crate::runtime_flags::qwen4_int8::{with_mode, PrefillInt8};
        let dst = converted_fixture();
        let mut ckpt = Qwen4ExpCheckpoint::open(dst.path())?;
        let base = Qwen4ExpCheckpoint::layer_prefix(0) + "mlp.gate";
        let name = format!("{base}.weight");
        ckpt.index.retain(|key, _| key == &name);
        ckpt.overrides.insert(base, (8, 64));
        for (k, eligible) in [
            (0, false),
            (64, true),
            (8192, true),
            (8256, false),
            (10240, false),
            (8196, false),
        ] {
            assert_eq!(prefill_int8_dense_width_supported(k), eligible);
            let (_, entry) = ckpt
                .index
                .get_mut(&name)
                .ok_or_else(|| cfg_err("fixture router missing"))?;
            entry.dtype = Dtype::U32;
            entry.shape = vec![256, k / 4];
            for mode in [
                PrefillInt8::Dense,
                PrefillInt8::All,
                PrefillInt8::AllExact,
                PrefillInt8::AllExactG64,
                PrefillInt8::AllExactG64Keep,
            ] {
                with_mode(mode, || {
                    let expected = if eligible { 256 * (k as u64 + 4) } else { 0 };
                    assert_eq!(
                        ckpt.prefill_int8_bytes("language_model.model.layers."),
                        (0, expected)
                    );
                });
            }
            // Dense-replace has its existing conversion and accounting rules.
            with_mode(PrefillInt8::DenseReplace, || {
                assert_eq!(
                    ckpt.prefill_int8_bytes("language_model.model.layers."),
                    (0, 256 * (k as u64 + 4))
                );
            });
        }
        Ok(())
    }

    #[cfg(all(gpu_metal, feature = "devtools"))]
    #[test]
    fn qwen4_dense_exact_payload_counts_u8_router() -> Result<()> {
        use crate::runtime_flags::qwen4_int8::{with_mode, PrefillInt8};
        let dst = converted_fixture();
        let mut ckpt = Qwen4ExpCheckpoint::open(dst.path())?;
        let base = Qwen4ExpCheckpoint::layer_prefix(0) + "mlp.gate";
        let name = format!("{base}.weight");
        // Header-only estimate: isolate a 256x2048 gs64 router without
        // allocating or uploading its payload.
        ckpt.index.retain(|key, _| key == &name);
        let (_, entry) = ckpt
            .index
            .get_mut(&name)
            .ok_or_else(|| cfg_err("fixture router missing"))?;
        entry.dtype = Dtype::U32;
        entry.shape = vec![256, 2048 / 4];
        ckpt.overrides.insert(base.clone(), (8, 64));
        for mode in [
            PrefillInt8::AllExactG64Dx,
            PrefillInt8::AllExactG64DxKeep,
            PrefillInt8::AllExactG64DxKeepSink,
        ] {
            with_mode(mode, || {
                assert_eq!(
                    ckpt.prefill_int8_bytes("language_model.model.layers."),
                    (0, 544 * 1024)
                );
            });
        }
        with_mode(PrefillInt8::Off, || {
            assert_eq!(
                ckpt.prefill_int8_bytes("language_model.model.layers."),
                (0, 0)
            );
        });
        let (_, entry) = ckpt
            .index
            .get_mut(&name)
            .ok_or_else(|| cfg_err("fixture router missing"))?;
        entry.dtype = Dtype::BF16;
        entry.shape = vec![256, 2048];
        with_mode(PrefillInt8::AllExactG64Dx, || {
            assert_eq!(
                ckpt.prefill_int8_bytes("language_model.model.layers."),
                (0, 0)
            );
        });
        Ok(())
    }

    #[test]
    fn degenerate_ngram_configs_are_errors_not_panics() {
        for (key, value) in [
            ("ngram_size", 1),
            ("ngram_size", 0),
            ("heads_per_ngram", 0),
            ("indexer_compress_ratio", 0),
            ("num_key_value_heads", 0),
            ("linear_num_key_heads", 0),
            ("hidden_size", 0),
            ("hc_count", 1),
        ] {
            let result = with_text(|t| t[key] = value.into());
            assert!(result.is_err(), "{key}={value} accepted");
        }
        assert!(with_text(|t| t["ple_embed_dim"] = 63.into()).is_err());
        assert!(with_text(|t| t["hidden_size"] = (1_u64 << 40).into()).is_err());
    }

    #[test]
    fn both_output_gates_are_accepted() {
        let sigmoid = with_text(|_| {}).expect("invariant: fixture config");
        assert!(sigmoid.sigmoid_output_gate);
        let silu = with_text(|t| t["output_gate_type"] = "silu".into()).expect("invariant: silu");
        assert!(!silu.sigmoid_output_gate);
        assert!(with_text(|t| t["output_gate_type"] = "relu".into()).is_err());
    }

    #[cfg(feature = "devtools")]
    #[test]
    fn ngram_raw_rows_with_lut_match_dequantized_rows() {
        let dst = converted_fixture();
        let ckpt = Qwen4ExpCheckpoint::open(dst.path()).expect("invariant: fixture opened");
        let width = ckpt.ngram_width();
        let ids = [0_u64, 5, 3, 0, 17];
        let mut raw = vec![0_u8; ids.len() * width];
        ckpt.ngram_rows_raw(&ids, &mut raw)
            .expect("invariant: raw read");
        let lut = ckpt.ngram_lut();
        let decoded: Vec<f32> = raw.iter().map(|&b| lut[usize::from(b)]).collect();
        assert_eq!(decoded, ckpt.ngram_rows(&ids).expect("invariant: rows"));
        let mut one = vec![0_u8; width];
        assert!(ckpt.ngram_rows_raw(&[u64::MAX], &mut one).is_err());
        assert!(ckpt.ngram_rows_raw(&ids, &mut one).is_err());
    }

    #[cfg(feature = "devtools")]
    #[test]
    fn raw_quantized_triplets_dequantize_like_affine_reads() {
        let dst = converted_fixture();
        let ckpt = Qwen4ExpCheckpoint::open(dst.path()).expect("invariant: fixture opened");
        let dense = Qwen4ExpCheckpoint::layer_prefix(0) + "mlp.shared_expert.down_proj";
        let raw = ckpt.quantized(&dense, None).expect("invariant: triplet");
        assert_eq!(
            raw.dequantize().expect("invariant: dequant").data(),
            ckpt.affine(&dense).expect("invariant: affine").data()
        );
        let stack = Qwen4ExpCheckpoint::layer_prefix(0) + "mlp.switch_mlp.down_proj";
        let raw = ckpt.quantized(&stack, Some(3)).expect("invariant: expert");
        assert_eq!(
            raw.dequantize().expect("invariant: dequant").data(),
            ckpt.expert(&stack, 3).expect("invariant: expert").data()
        );
        assert!(ckpt.quantized(&stack, None).is_err());
        assert!(ckpt.quantized(&stack, Some(ckpt.config.experts)).is_err());
        assert!(ckpt.quantized(&dense, Some(0)).is_err());
    }

    /// Converts the N1 fixture into a temporary folder.
    #[cfg(feature = "devtools")]
    pub(super) fn converted_fixture() -> tempfile::TempDir {
        use crate::devtools::convert::{convert_qwen4exp, ConvertOptions};
        let dst = tempfile::tempdir().expect("invariant: temporary folder");
        convert_qwen4exp(&ConvertOptions {
            src: Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4exp_mini/source"),
            dst: dst.path().to_path_buf(),
            source_revision: "fixture".to_string(),
            source_repo: None,
            converter_commit: None,
            only: None,
            verify: false,
            plan_only: false,
        })
        .expect("invariant: conversion");
        dst
    }

    #[cfg(feature = "devtools")]
    fn edit_json(path: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
        let mut value = read_json(path).expect("invariant: json");
        edit(&mut value);
        std::fs::write(path, value.to_string()).expect("invariant: write");
    }

    #[cfg(feature = "devtools")]
    #[test]
    fn hostile_quantization_and_ngram_metadata_are_errors_not_panics() {
        type Edit = fn(&mut serde_json::Value);
        let config_cases: [(Edit, &str); 4] = [
            (|c| c["quantization"]["group_size"] = 0.into(), "group_size"),
            (|c| c["quantization"]["bits"] = (1_u64 << 63).into(), "bits"),
            (|c| c["quantization"]["bits"] = 7.into(), "bits"),
            (
                |c| c["quantization"]["language_model.lm_head"]["bits"] = (1_u64 << 62).into(),
                "bits",
            ),
        ];
        for (edit, needle) in config_cases {
            let dst = converted_fixture();
            edit_json(&dst.path().join("config.json"), edit);
            let error = Qwen4ExpCheckpoint::open(dst.path())
                .err()
                .unwrap_or_else(|| panic!("{needle}: hostile config accepted"));
            assert!(error.to_string().contains(needle), "{error}");
        }
        let meta_cases: [Edit; 6] = [
            |m| m["shape"] = serde_json::json!([u64::MAX, u64::MAX]),
            |m| m["shape"] = serde_json::json!([4, u64::MAX]),
            |m| m["shape"][1] = 17.into(),
            |m| m["file"] = "/etc/hosts".into(),
            |m| m["file"] = "../config.json".into(),
            |m| m["file"] = "".into(),
        ];
        for edit in meta_cases {
            let dst = converted_fixture();
            edit_json(&dst.path().join("ngram/meta.json"), edit);
            assert!(
                Qwen4ExpCheckpoint::open(dst.path()).is_err(),
                "hostile meta accepted"
            );
        }
    }

    /// Writes a minimal safetensors file (zero data) from an inventory.
    #[cfg(feature = "devtools")]
    fn write_inventory(path: &Path, expected: &[(String, Expect)], group_size: usize, skip: &str) {
        let mut header = serde_json::Map::new();
        let mut offset = 0_usize;
        let mut push = |name: String, dtype: &str, shape: Vec<usize>, size: usize| {
            if name == skip {
                return;
            }
            let bytes = shape.iter().product::<usize>() * size;
            header.insert(
                name,
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes]}),
            );
            offset += bytes;
        };
        for (name, expect) in expected {
            match expect {
                Expect::Affine { rows, cols, stack } => {
                    let lead: Vec<usize> = stack.iter().copied().collect();
                    let shape = |last: usize| {
                        let mut s = lead.clone();
                        s.extend([*rows, last]);
                        s
                    };
                    push(format!("{name}.weight"), "U32", shape(cols * 4 / 32), 4);
                    push(
                        format!("{name}.scales"),
                        "BF16",
                        shape(cols / group_size),
                        2,
                    );
                    push(
                        format!("{name}.biases"),
                        "BF16",
                        shape(cols / group_size),
                        2,
                    );
                }
                Expect::Float(shape) => push(name.clone(), "BF16", shape.clone(), 2),
                Expect::Int(shape) => push(name.clone(), "I64", shape.clone(), 8),
            }
        }
        let mut json = serde_json::to_vec(&header).expect("invariant: json");
        while !json.len().is_multiple_of(8) {
            json.push(b' ');
        }
        let mut out = (json.len() as u64).to_le_bytes().to_vec();
        out.extend(json);
        out.resize(out.len() + offset, 0);
        std::fs::write(path, out).expect("invariant: write");
    }

    #[cfg(feature = "devtools")]
    #[test]
    fn mtp_sidecar_inventory_is_fully_validated() {
        use crate::devtools::convert::{convert_qwen4exp, ConvertOptions};
        let dst = tempfile::tempdir().expect("invariant: temporary folder");
        convert_qwen4exp(&ConvertOptions {
            src: Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4exp_mini/source"),
            dst: dst.path().to_path_buf(),
            source_revision: "fixture".to_string(),
            source_repo: None,
            converter_commit: None,
            only: None,
            verify: false,
            plan_only: false,
        })
        .expect("invariant: conversion");
        let config_path = dst.path().join("config.json");
        let mut config = read_json(&config_path).expect("invariant: config");
        config["text_config"]["mtp_num_hidden_layers"] = 1.into();
        std::fs::write(&config_path, config.to_string()).expect("invariant: write");
        let parsed = Qwen4ExpConfig::from_json(&config).expect("invariant: MTP config");
        let mtp = dst.path().join("mtp.safetensors");
        let expected = expected_mtp_tensors(&parsed);
        write_inventory(&mtp, &expected, 64, "");
        let checkpoint =
            Qwen4ExpCheckpoint::open(dst.path()).expect("invariant: full MTP accepted");
        // Attached: the `mtp.*` tensors can be read, and only under their prefix.
        let norm = checkpoint
            .floats("mtp.pre_fc_norm_hidden.weight")
            .expect("invariant: MTP norm readable");
        assert_eq!(norm.len(), parsed.hc_width());
        let (packed, _, _) = checkpoint.tensor_bytes_by_kind("mtp.");
        assert!(packed > 0, "MTP bytes missing from the attachment");

        write_inventory(&mtp, &expected, 64, "mtp.layers.0.self_attn.o_proj.scales");
        let error = Qwen4ExpCheckpoint::open(dst.path())
            .err()
            .map(|e| e.to_string());
        assert!(
            error.as_deref().is_some_and(|e| e.contains("MTP")),
            "{error:?}"
        );

        write_inventory(&mtp, &expected, 64, "");
        let bytes = std::fs::read(&mtp).expect("invariant: read");
        std::fs::write(&mtp, &bytes[..bytes.len() - 16]).expect("invariant: truncation");
        assert!(
            Qwen4ExpCheckpoint::open(dst.path()).is_err(),
            "truncated MTP accepted"
        );
    }
}
