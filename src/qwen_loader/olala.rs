//! Reader for an HF `olala` checkpoint (OVH Olala-v1.0, BF16/F32, single file).
//!
//! The config is reduced to the active forward of `modeling_olala.py` (revision
//! `94836be2`): Mamba-3 MIMO (`M`), differential TPA attention (`V`), MoE
//! relu² with latent, geodesic update without block norms. Any flag
//! that would enable an untranscribed branch is refused on open. The
//! `mamba3_*` flags other than `mamba3_postgate_norm` are not read by
//! the upstream code: their behavior is fixed by the code and they are ignored.
//!
//! Reads are bounded by `pread`: only the requested ranges are read.

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

use safetensors::Dtype;

use super::{read_shard_header, ShardHeader, ShardTensorEntry};
use crate::safetensor::{bytes_to_dense_f32, pread_exact};
use crate::{InferError, Result, Tensor};

/// Bound on config dimensions (2^20): products stay representable.
const MAX_DIM: usize = 1 << 20;
const WEIGHTS: &str = "model.safetensors";

/// Type of a trunk layer (`layers_config`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OlalaLayerKind {
    /// `M` : Mamba-3 MIMO.
    Mamba,
    /// `V`: differential TPA attention.
    Attention,
}

/// `olala` config as read by the reference.
#[derive(Clone, Debug)]
pub struct OlalaConfig {
    pub hidden: usize,
    pub layer_kinds: Vec<OlalaLayerKind>,
    pub vocab: usize,
    pub norm_eps: f32,
    /// Mamba-3: head dimension `P`, state `N`, MIMO rank `R`.
    pub mamba_headdim: usize,
    pub mamba_state: usize,
    pub mimo: usize,
    /// Attention: q heads, signal heads, head dimension, TPA rank.
    pub heads: usize,
    pub signal_heads: usize,
    pub head_dim: usize,
    pub tpa_rank: usize,
    pub softcap: f32,
    /// Sliding window of the keys (`slw_wsize`), also the bound of `log(pos+1)`.
    pub window: usize,
    /// `1/d` (completed-P) or `1/√d`.
    pub softmax_scale: f32,
    /// Output gate bias (`zero_centered_gate`: 1.15).
    pub gate_bias: f32,
    pub experts: usize,
    pub top_k: usize,
    pub routed_dim: usize,
    pub routed_inter: usize,
    pub shared_inter: usize,
    pub routed_scale: f32,
    pub eos: u64,
    /// Maximum context (`max_position_embeddings`, default window).
    pub max_positions: usize,
}

impl OlalaConfig {
    /// Mamba `d_inner` (`2·hidden`, fixed by the upstream code).
    pub fn d_inner(&self) -> usize {
        2 * self.hidden
    }

    /// Mamba heads.
    pub fn mamba_heads(&self) -> usize {
        self.d_inner() / self.mamba_headdim
    }

    /// Mamba rotation angles: `⌊N/2⌋` rounded to even, divided by 2.
    pub fn mamba_angles(&self) -> usize {
        ((self.mamba_state / 2) & !1) / 2
    }

    /// Noise heads = KV heads.
    pub fn noise_heads(&self) -> usize {
        self.heads - self.signal_heads
    }

    /// Mamba `in_proj` projection width.
    pub fn in_proj_width(&self) -> usize {
        self.mamba_heads() * (2 * self.mamba_headdim + 3)
    }

    /// Mamba `in_proj_dyn` projection width.
    pub fn in_proj_dyn_width(&self) -> usize {
        2 * self.mimo * self.mamba_state + self.mamba_angles()
    }
}

fn cfg_err(message: impl Into<String>) -> InferError {
    InferError::Config(format!("olala: {}", message.into()))
}

fn usize_of(c: &serde_json::Value, key: &str) -> Result<usize> {
    c.get(key)
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|v| (1..=MAX_DIM).contains(v))
        .ok_or_else(|| cfg_err(format!("{key}: integer in 1..=2^20 expected")))
}

fn f64_of(c: &serde_json::Value, key: &str) -> Result<f64> {
    c.get(key)
        .and_then(serde_json::Value::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| cfg_err(format!("{key}: finite number expected")))
}

/// Missing boolean → `false` (default value of upstream `OlalaConfig`).
fn flag(c: &serde_json::Value, key: &str) -> Result<bool> {
    match c.get(key) {
        None | Some(serde_json::Value::Null) => Ok(false),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| cfg_err(format!("{key}: boolean expected"))),
    }
}

fn text<'a>(c: &'a serde_json::Value, key: &str) -> &'a str {
    c.get(key).and_then(serde_json::Value::as_str).unwrap_or("")
}

/// Branches of `modeling_olala.py` not transcribed: refused when enabled.
const DEAD_IF_TRUE: &[&str] = &[
    "cosnet",
    "mixer_gn",
    "mamba3_postgate_norm",
    "use_value_embedding",
    "normalize_embeddings",
    "normalize_lm_head",
    "logits_scaling_ngpt",
    "patch_level_training",
    "final_norm",
    "complete_slw",
    "xsa",
    "tie_lm_head",
    "tie_word_embeddings",
    "moe_shared_expert_gate",
    "layer_norm_scaling",
    "intra_doc_masking",
    "token_conv1d_attn",
];

/// Branches transcribed only in their published state: refused when absent.
const REQUIRED_TRUE: &[&str] = &[
    "geodesic_update",
    "normalize_embeddings_ngpt",
    "moe",
    "scalable_softmax",
    "qk_norm",
    "token_shift_attn",
    "gate_attn",
    "zero_centered_gamma",
];

impl OlalaConfig {
    /// Reads and validates the HF config.
    ///
    /// # Errors
    ///
    /// Returns an error if a field is missing, violates an invariant or enables an
    /// untranscribed branch.
    pub fn from_json(c: &serde_json::Value) -> Result<Self> {
        if c.get("model_type").and_then(serde_json::Value::as_str) != Some("olala") {
            return Err(cfg_err(format!("model_type={:?}", c.get("model_type"))));
        }
        for key in DEAD_IF_TRUE {
            if flag(c, key)? {
                return Err(cfg_err(format!("{key}=true not supported")));
            }
        }
        for key in REQUIRED_TRUE {
            if !flag(c, key)? {
                return Err(cfg_err(format!("{key}=false not supported")));
            }
        }
        for (key, want) in [
            ("normalization_type", "rmsnorm"),
            ("gate_type", "elementwise"),
            ("gate_act", "silu"),
            ("rope_type", ""),
            ("layers_stem_config", ""),
        ] {
            if text(c, key) != want {
                return Err(cfg_err(format!(
                    "{key}={:?}, {want:?} expected",
                    text(c, key)
                )));
            }
        }
        if f64_of(c, "rope_theta").unwrap_or(0.0) != 0.0 {
            return Err(cfg_err("rope_theta≠0: RoPE not supported (NoPE)"));
        }
        for key in ["skip_moe_layers", "skip_mixer_layers", "layer_idx_map"] {
            let empty = match c.get(key) {
                None | Some(serde_json::Value::Null) => true,
                Some(serde_json::Value::Array(a)) => a.is_empty(),
                Some(_) => false,
            };
            if !empty {
                return Err(cfg_err(format!("{key} not supported (pruning)")));
            }
        }
        let layers = text(c, "layers_config");
        let layer_kinds = layers
            .chars()
            .map(|ch| match ch {
                'M' => Ok(OlalaLayerKind::Mamba),
                'V' => Ok(OlalaLayerKind::Attention),
                other => Err(cfg_err(format!("layer type {other:?}"))),
            })
            .collect::<Result<Vec<_>>>()?;
        if layer_kinds.is_empty() || layer_kinds.len() != usize_of(c, "num_hidden_layers")? {
            return Err(cfg_err("layers_config and num_hidden_layers disagree"));
        }
        let mlp = text(c, "layers_mlp_config");
        if !(mlp.is_empty() || (mlp.len() == layers.len() && mlp.chars().all(|ch| ch == 'm'))) {
            return Err(cfg_err(format!(
                "layers_mlp_config={mlp:?}: MoE everywhere expected"
            )));
        }
        if usize_of(c, "mamba_ngroups")? != 1 {
            return Err(cfg_err("mamba_ngroups≠1 not supported"));
        }
        let head_dim = usize_of(c, "head_dim")?;
        let window = usize_of(c, "slw_wsize")?;
        let max_positions = match c.get("max_position_embeddings") {
            None | Some(serde_json::Value::Null) => window,
            Some(_) => usize_of(c, "max_position_embeddings")?,
        };
        let cfg = Self {
            hidden: usize_of(c, "hidden_size")?,
            layer_kinds,
            vocab: usize_of(c, "vocab_size")?,
            norm_eps: f64_of(c, "norm_epsilon")? as f32,
            mamba_headdim: usize_of(c, "mamba_headdim")?,
            mamba_state: usize_of(c, "mamba_d_state")?,
            mimo: usize_of(c, "mamba_mimo_dim")?,
            heads: usize_of(c, "num_attention_heads")?,
            signal_heads: usize_of(c, "num_signal_heads_diff")?,
            head_dim,
            tpa_rank: usize_of(c, "tpa_rank")?,
            softcap: f64_of(c, "softcap_attn")? as f32,
            window,
            softmax_scale: if flag(c, "use_completed_p")? {
                1.0 / head_dim as f32
            } else {
                (head_dim as f32).powf(-0.5)
            },
            gate_bias: if flag(c, "zero_centered_gate")? {
                1.15
            } else {
                0.0
            },
            experts: usize_of(c, "moe_num_routed_experts")?,
            top_k: usize_of(c, "moe_num_active_experts")?,
            routed_dim: usize_of(c, "moe_routed_input_dim")?,
            routed_inter: usize_of(c, "moe_routed_intermediate_size")?,
            shared_inter: usize_of(c, "moe_shared_intermediate_size")?,
            routed_scale: f64_of(c, "moe_routed_scaling_factor")? as f32,
            eos: c
                .get("eos_token_id")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| cfg_err("eos_token_id"))?,
            max_positions,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        let noise = self.heads.saturating_sub(self.signal_heads);
        if noise == 0 || !self.signal_heads.is_multiple_of(noise) {
            return Err(cfg_err(
                "signal heads must be a nonzero multiple of the noise heads",
            ));
        }
        if !self.d_inner().is_multiple_of(self.mamba_headdim) || self.mamba_angles() == 0 {
            return Err(cfg_err("inconsistent Mamba dimensions"));
        }
        if self.top_k > self.experts || self.softcap <= 0.0 || self.norm_eps <= 0.0 {
            return Err(cfg_err("top_k, softcap_attn or norm_epsilon out of domain"));
        }
        Ok(())
    }
}

/// Opened `olala` checkpoint: validated config and exact inventory.
pub struct OlalaCheckpoint {
    pub config: OlalaConfig,
    header: ShardHeader,
    file: File,
    quant: Option<Quant>,
    /// Converted checkpoint (`saragossa convert`): logical shape and width
    /// of each stored affine `.weight`, read from its `.scales`/`.biases`.
    stored: HashMap<String, (Vec<usize>, usize)>,
}

/// Affine gs64 group size, the MLX layout read by the Qwen kernels.
pub const OLALA_GROUP_SIZE: usize = 64;

/// Load-time quantization: width and memoized affine tensors.
struct Quant {
    bits: usize,
    cache: Mutex<HashMap<String, Arc<OlalaAffine>>>,
}

/// Affine u4/u8 gs64 tensor, rows flattened (`[E, R, C]` gives `E·R` rows):
/// codes packed LSB first per `u32`, bf16 scales and biases per group of 64
/// columns. Value `w = code·scale + bias`, product then sum in f32.
#[derive(Clone, Debug)]
pub struct OlalaAffine {
    pub rows: usize,
    pub cols: usize,
    pub bits: usize,
    pub packed: Vec<u32>,
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
}

impl OlalaAffine {
    /// `u32` words per row.
    pub fn packed_cols(&self) -> usize {
        self.cols * self.bits / 32
    }

    /// Groups per row.
    pub fn groups(&self) -> usize {
        self.cols / OLALA_GROUP_SIZE
    }

    /// Dequantized values of rows `rows`, the oracle of the GPU kernels.
    pub fn dequantize(&self, rows: Range<usize>) -> Vec<f32> {
        let (per_word, mask) = (32 / self.bits, (1_u32 << self.bits) - 1);
        let (words, groups) = (self.packed_cols(), self.groups());
        let mut out = Vec::with_capacity(rows.len() * self.cols);
        for row in rows {
            for col in 0..self.cols {
                let word = self.packed[row * words + col / per_word];
                let code = (word >> ((col % per_word) * self.bits)) & mask;
                let group = row * groups + col / OLALA_GROUP_SIZE;
                let scale = f32::from_bits(u32::from(self.scales[group]) << 16);
                let bias = f32::from_bits(u32::from(self.biases[group]) << 16);
                out.push(code as f32 * scale + bias);
            }
        }
        out
    }

    /// Rows of `parts` concatenated, then zero rows (code, scale and bias
    /// 0, value 0) up to `stride` rows: same layout as quantizing the fused
    /// matrix, since groups never cross a row.
    ///
    /// # Errors
    ///
    /// Returns an error if widths or columns differ, or `stride` is short.
    pub fn concat(parts: &[&Self], stride: usize) -> Result<Self> {
        let first = parts
            .first()
            .ok_or_else(|| InferError::Shape("olala affine: no part".into()))?;
        let (cols, bits) = (first.cols, first.bits);
        if parts.iter().any(|p| p.cols != cols || p.bits != bits) {
            return Err(InferError::Shape(
                "olala affine: parts differ in columns or width".into(),
            ));
        }
        let rows: usize = parts.iter().map(|p| p.rows).sum();
        if stride < rows {
            return Err(InferError::Shape(format!(
                "olala affine: stride {stride} < {rows} rows"
            )));
        }
        let mut out = Self {
            rows: stride,
            cols,
            bits,
            packed: Vec::with_capacity(stride * cols * bits / 32),
            scales: Vec::with_capacity(stride * cols / OLALA_GROUP_SIZE),
            biases: Vec::with_capacity(stride * cols / OLALA_GROUP_SIZE),
        };
        for part in parts {
            out.packed.extend_from_slice(&part.packed);
            out.scales.extend_from_slice(&part.scales);
            out.biases.extend_from_slice(&part.biases);
        }
        out.packed.resize(stride * out.packed_cols(), 0);
        out.scales.resize(stride * out.groups(), 0);
        out.biases.resize(stride * out.groups(), 0);
        Ok(out)
    }
}

/// Affine quantization of `data` (`[rows, cols]`) as `saragossa convert`
/// writes it (`quantize_as_convert`: least squares, proxy importance in the
/// same row blocks for a dense matrix `dense`); bf16 min-max without the
/// `devtools` feature.
pub(crate) fn quantize_rows(
    data: &[f32],
    cols: usize,
    bits: usize,
    dense: bool,
) -> Result<OlalaAffine> {
    let rows = data.len() / cols.max(1);
    #[cfg(feature = "devtools")]
    let (packed, scales, biases) =
        crate::devtools::convert::quantize_as_convert(data, cols, bits, dense)?;
    #[cfg(not(feature = "devtools"))]
    let (packed, scales, biases) = {
        let _ = dense;
        minmax(data, cols, bits)?
    };
    Ok(OlalaAffine {
        rows,
        cols,
        bits,
        packed,
        scales,
        biases,
    })
}

#[cfg(not(feature = "devtools"))]
fn minmax(data: &[f32], cols: usize, bits: usize) -> Result<(Vec<u32>, Vec<u16>, Vec<u16>)> {
    let rows = data.len() / cols.max(1);
    let groups = rows * cols / OLALA_GROUP_SIZE;
    let mut out = (
        vec![0; rows * cols * bits / 32],
        vec![0; groups],
        vec![0; groups],
    );
    #[cfg(gpu_metal)]
    crate::quantization::quantize_affine_bitstream_bf16(
        data,
        cols,
        OLALA_GROUP_SIZE,
        bits,
        &mut out.0,
        &mut out.1,
        &mut out.2,
    )?;
    #[cfg(not(gpu_metal))]
    return Err(cfg_err("quantization needs the metal or devtools feature"));
    #[cfg(gpu_metal)]
    Ok(out)
}

fn io(path: &Path, source: std::io::Error) -> InferError {
    InferError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Expected inventory `name → shape`.
fn expected_tensors(c: &OlalaConfig) -> HashMap<String, Vec<usize>> {
    let (d, nh, r, n, p) = (
        c.hidden,
        c.mamba_heads(),
        c.mimo,
        c.mamba_state,
        c.mamba_headdim,
    );
    let (hd, noise) = (c.head_dim, c.noise_heads());
    let mut map = HashMap::new();
    let mut put = |name: String, shape: &[usize]| {
        map.insert(name, shape.to_vec());
    };
    put("model.embedding.weight".into(), &[c.vocab, d]);
    put("lm_head.weight".into(), &[c.vocab, d]);
    for (i, kind) in c.layer_kinds.iter().enumerate() {
        let l = format!("model.layers.{i}.");
        for g in ["geodesic_mixer", "geodesic_mlp"] {
            for s in ["scale", "bias", "prosres_scalar"] {
                put(format!("{l}{g}.{s}"), &[]);
            }
        }
        let m = format!("{l}mlp.");
        put(format!("{m}moe_gate.weight"), &[c.experts, d]);
        put(format!("{m}expert_bias"), &[c.experts]);
        put(format!("{m}down_proj.weight"), &[c.routed_dim, d]);
        put(format!("{m}up_proj.weight"), &[d, c.routed_dim]);
        put(
            format!("{m}experts.experts.weight"),
            &[c.experts, c.routed_inter, c.routed_dim],
        );
        put(
            format!("{m}experts.output_experts.weight"),
            &[c.experts, c.routed_dim, c.routed_inter],
        );
        put(
            format!("{m}shared_experts.fc_1.weight"),
            &[c.shared_inter, d],
        );
        put(
            format!("{m}shared_experts.fc_2.weight"),
            &[d, c.shared_inter],
        );
        let x = format!("{l}mixer.");
        match kind {
            OlalaLayerKind::Mamba => {
                put(format!("{l}mixer_proj.weight"), &[d, c.d_inner()]);
                for b in ["B_bias", "C_bias"] {
                    put(format!("{x}{b}"), &[nh, r, n]);
                }
                for b in ["B_norm", "C_norm"] {
                    put(format!("{x}{b}.norm.weight"), &[n]);
                }
                put(format!("{x}D"), &[nh]);
                put(format!("{x}dt_bias"), &[nh]);
                put(format!("{x}in_proj.weight"), &[c.in_proj_width(), d]);
                put(
                    format!("{x}in_proj_dyn.weight"),
                    &[c.in_proj_dyn_width(), d],
                );
                for m in ["in_proj_mimo_x", "in_proj_mimo_z", "out_proj_mimo"] {
                    put(format!("{x}{m}"), &[nh, r, p]);
                }
            }
            OlalaLayerKind::Attention => {
                put(format!("{l}mixer_proj.weight"), &[d, c.signal_heads * hd]);
                put(format!("{l}gate_proj.weight"), &[c.signal_heads * hd, d]);
                put(format!("{x}c_q.weight"), &[c.heads * hd, d]);
                for w in ["W_A_k", "W_A_v"] {
                    put(format!("{x}{w}.weight"), &[noise * c.tpa_rank, d]);
                }
                for w in ["W_B_k", "W_B_v"] {
                    put(format!("{x}{w}.weight"), &[c.tpa_rank * hd, d]);
                }
                for w in ["lambda_proj", "shift_proj_k", "shift_proj_v"] {
                    put(format!("{x}{w}.weight"), &[noise, d]);
                }
                for w in ["q_norm", "k_norm"] {
                    put(format!("{x}{w}.norm.weight"), &[hd]);
                }
                put(format!("{x}softmax_scaler"), &[c.heads]);
            }
        }
    }
    map
}

/// Estimated resident bytes of an Olala checkpoint loaded on Metal: f32 weights
/// except experts, embeddings and lm_head kept in bf16, bf16 KV ring of the
/// V layers (`W + chunk` rows), f32 intermediates of one prefill
/// chunk and the transient conversion of the largest tensor to f32. The
/// chunk is counted at its maximum (1024 tokens). Upper bound when the dense
/// weights stay in bf16 (fast kernels). Lives here rather than in
/// `olala_chat`: the Metal session calls it without depending on the chat.
pub fn resident_bytes(ckpt: &OlalaCheckpoint) -> u64 {
    resident_bytes_with(ckpt, true)
}

/// [`resident_bytes`] for an execution path: `affine_kernels` (default
/// levers) keeps quantized tensors compressed, counted twice for the loading
/// peak (CPU cache and Metal copy, the cache is dropped once the session is
/// built); otherwise the GPU holds them dequantized in f32 beside the cache.
pub fn resident_bytes_with(ckpt: &OlalaCheckpoint, affine_kernels: bool) -> u64 {
    let c = &ckpt.config;
    let mut total = 0_u64;
    let mut largest = 0_u64;
    for (name, shape) in ckpt.tensor_shapes() {
        let elems = shape.iter().product::<usize>() as u64;
        let bf16 = name.contains(".experts.")
            || name == "model.embedding.weight"
            || name == "lm_head.weight";
        total += match ckpt.affine_bits(name) {
            // Codes, then a bf16 scale and bias per group of 64.
            Some(bits) => {
                let compressed = elems * bits as u64 / 8 + elems / OLALA_GROUP_SIZE as u64 * 4;
                if affine_kernels {
                    2 * compressed
                } else {
                    compressed + elems * 4
                }
            }
            None => elems * if bf16 { 2 } else { 4 },
        };
        largest = largest.max(elems * 4);
    }
    let attention = c
        .layer_kinds
        .iter()
        .filter(|k| **k == OlalaLayerKind::Attention)
        .count() as u64;
    const CHUNK: u64 = crate::runtime_flags::OLALA_PREFILL_MAX_ROWS as u64;
    let kv = 2 * (c.window as u64 + CHUNK) * (c.noise_heads() * c.head_dim) as u64 * 2;
    // Per token of a chunk: projection, q, ctx and V gate (at most
    // 5·heads·head_dim), Mamba projection and q/k/x, block tail.
    let mamba_rows = (c.in_proj_width() + c.in_proj_dyn_width()) as u64
        + 2 * (c.mamba_heads() * c.mimo * c.mamba_state) as u64
        + 2 * (c.mamba_heads() * c.mamba_headdim) as u64;
    let moe_rows = (6 * c.hidden + 2 * c.routed_dim + c.top_k * (c.routed_inter + 1)) as u64
        + c.shared_inter as u64;
    let per_token = 4 * (mamba_rows + moe_rows + (5 * c.heads * c.head_dim) as u64);
    let scores = 4 * (16_u64 << 20).max((c.heads * (c.window + 1)) as u64);
    total + attention * kv + CHUNK * per_token + scores + largest
}

fn strip_suffix_weight(name: &str) -> Result<&str> {
    name.strip_suffix(".weight")
        .ok_or_else(|| cfg_err(format!("{name}: `.weight` expected")))
}

/// Affine tensors of a converted checkpoint: every expected `.weight` with a
/// `.scales` sibling, at the `quantization` width of `config.json` (MLX
/// convention, per-tensor `{bits}` overrides). Only 4 and 8 bits, gs64.
fn stored_affine(
    json: &serde_json::Value,
    header: &ShardHeader,
    expected: &HashMap<String, Vec<usize>>,
) -> Result<HashMap<String, (Vec<usize>, usize)>> {
    let mut out = HashMap::new();
    let Some(quant) = json.get("quantization") else {
        return Ok(out);
    };
    let width = |v: &serde_json::Value| -> Result<usize> {
        let group = v.get("group_size").and_then(serde_json::Value::as_u64);
        let bits = v.get("bits").and_then(serde_json::Value::as_u64);
        match (group, bits) {
            (Some(64), Some(b @ (4 | 8))) => Ok(b as usize),
            _ => Err(cfg_err(format!("quantization {v}: gs64 u4 or u8 only"))),
        }
    };
    let default = width(quant)?;
    for name in header.tensors.keys() {
        let Some(base) = name.strip_suffix(".scales") else {
            continue;
        };
        let weight = format!("{base}.weight");
        if weight == "model.embedding.weight" || weight == "lm_head.weight" {
            return Err(cfg_err(format!(
                "{weight}: kept bf16 by the Olala session, convert with \
                 --keep-bf16 model.embedding.weight,lm_head.weight"
            )));
        }
        let logical = expected
            .get(&weight)
            .filter(|s| {
                matches!(s.len(), 2 | 3) && s.last().is_some_and(|c| c % OLALA_GROUP_SIZE == 0)
            })
            .ok_or_else(|| cfg_err(format!("{name}: no quantizable {weight}")))?;
        if !header.tensors.contains_key(&format!("{base}.biases")) {
            return Err(InferError::MissingWeight(format!("{base}.biases")));
        }
        let bits = match quant.get(base) {
            Some(v) if v.is_object() => width(v)?,
            _ => default,
        };
        out.insert(weight, (logical.clone(), bits));
    }
    // One width, both expert stacks of a layer together: every fused
    // projection and expert pair then runs affine, which is what
    // `resident_bytes_with` counts.
    let first = out.values().map(|(_, b)| *b).next();
    if out.values().any(|(_, b)| Some(*b) != first) {
        return Err(cfg_err("converted checkpoint: mixed widths not supported"));
    }
    for name in out.keys() {
        let pair = name
            .strip_suffix(".mlp.experts.experts.weight")
            .map(|p| format!("{p}.mlp.experts.output_experts.weight"))
            .or_else(|| {
                name.strip_suffix(".mlp.experts.output_experts.weight")
                    .map(|p| format!("{p}.mlp.experts.experts.weight"))
            });
        if let Some(pair) = pair.filter(|pair| !out.contains_key(pair)) {
            return Err(cfg_err(format!("{name} quantized without {pair}")));
        }
    }
    check_fused_groups(&out, expected)?;
    Ok(out)
}

/// Members of each fused projection (attention `V` and Mamba `M` layers).
const FUSED_GROUPS: [&[&str]; 2] = [
    &[
        "mixer.c_q",
        "mixer.W_A_k",
        "mixer.W_B_k",
        "mixer.W_A_v",
        "mixer.W_B_v",
        "mixer.shift_proj_k",
        "mixer.shift_proj_v",
        "mixer.lambda_proj",
        "gate_proj",
    ],
    &["mixer.in_proj", "mixer.in_proj_dyn"],
];

/// A fused projection is quantized as a whole or not at all: a partial group
/// would run on dequantized f32 that memory admission does not count.
fn check_fused_groups<T>(
    stored: &HashMap<String, T>,
    expected: &HashMap<String, Vec<usize>>,
) -> Result<()> {
    let layers = expected
        .keys()
        .filter_map(|n| {
            n.strip_prefix("model.layers.")?
                .split('.')
                .next()?
                .parse::<usize>()
                .ok()
        })
        .max()
        .map_or(0, |m| m + 1);
    for layer in 0..layers {
        for group in FUSED_GROUPS {
            let names: Vec<String> = group
                .iter()
                .map(|n| format!("model.layers.{layer}.{n}.weight"))
                .filter(|n| expected.contains_key(n))
                .collect();
            let quantized = names.iter().filter(|n| stored.contains_key(*n)).count();
            if quantized != 0 && quantized != names.len() {
                return Err(cfg_err(format!(
                    "layer {layer}: fused projection partly quantized ({quantized}/{})",
                    names.len()
                )));
            }
        }
    }
    Ok(())
}

impl OlalaCheckpoint {
    /// Opens `dir/config.json` and `dir/model.safetensors`, validates the config,
    /// the exact inventory (names, shapes, float dtypes) and the ranges.
    ///
    /// # Errors
    ///
    /// Returns an error on a refused config, a missing, unexpected, malformed
    /// or out-of-file tensor.
    pub fn open(dir: &Path) -> Result<Self> {
        let config_path = dir.join("config.json");
        let raw = std::fs::read(&config_path).map_err(|e| io(&config_path, e))?;
        let json: serde_json::Value =
            serde_json::from_slice(&raw).map_err(|source| InferError::Json {
                path: config_path.clone(),
                source,
            })?;
        let config = OlalaConfig::from_json(&json)?;
        let path = dir.join(WEIGHTS);
        let header = read_shard_header(&path)?;
        let file = File::open(&path).map_err(|e| io(&path, e))?;
        let len = file.metadata().map_err(|e| io(&path, e))?.len();
        let expected = expected_tensors(&config);
        let stored = stored_affine(&json, &header, &expected)?;
        for (name, entry) in &header.tensors {
            let base = name
                .strip_suffix(".scales")
                .or_else(|| name.strip_suffix(".biases"))
                .map(|b| format!("{b}.weight"));
            if let Some((logical, bits)) = stored.get(name) {
                let mut packed = logical.clone();
                if let Some(last) = packed.last_mut() {
                    *last = *last * bits / 32;
                }
                if entry.dtype != Dtype::U32 || entry.shape != packed {
                    return Err(cfg_err(format!(
                        "{name}: affine U32 {packed:?} expected, got {:?} {:?}",
                        entry.dtype, entry.shape
                    )));
                }
            } else if let Some((logical, _)) = base.as_ref().and_then(|b| stored.get(b)) {
                let mut groups = logical.clone();
                if let Some(last) = groups.last_mut() {
                    *last /= OLALA_GROUP_SIZE;
                }
                if entry.dtype != Dtype::BF16 || entry.shape != groups {
                    return Err(cfg_err(format!(
                        "{name}: BF16 {groups:?} expected, got {:?} {:?}",
                        entry.dtype, entry.shape
                    )));
                }
            } else {
                let Some(shape) = expected.get(name) else {
                    return Err(cfg_err(format!("{name}: unexpected tensor")));
                };
                if &entry.shape != shape {
                    return Err(cfg_err(format!(
                        "{name}: shape {:?} ≠ {shape:?}",
                        entry.shape
                    )));
                }
                if !matches!(entry.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
                    return Err(cfg_err(format!("{name}: dtype {:?}", entry.dtype)));
                }
            }
            let end = header.data_start.checked_add(entry.data_offsets[1] as u64);
            if entry.payload_len(name).is_err() || end.is_none_or(|e| e > len) {
                return Err(cfg_err(format!("{name}: inconsistent range")));
            }
        }
        if let Some(name) = expected.keys().find(|n| !header.tensors.contains_key(*n)) {
            return Err(InferError::MissingWeight(name.clone()));
        }
        let quant = stored
            .values()
            .map(|(_, bits)| *bits)
            .max()
            .map(|bits| Quant {
                bits,
                cache: Mutex::new(HashMap::new()),
            });
        Ok(Self {
            config,
            header,
            file,
            quant,
            stored,
        })
    }

    /// Quantizes at load time, affine u4 or u8 gs64, every BF16 matrix or
    /// expert stack whose rows are a multiple of 64 columns, except the
    /// embedding and `lm_head` (kept bf16). F32 tensors (router, biases,
    /// MIMO, scalars) and norms are never quantized. Every reader then sees
    /// the dequantized values: the CPU reference is the oracle.
    ///
    /// # Errors
    ///
    /// Returns an error for a width other than 4 or 8.
    pub fn with_quant_bits(mut self, bits: usize) -> Result<Self> {
        if !matches!(bits, 4 | 8) {
            return Err(cfg_err(format!("quantization: 4 or 8 bits, not {bits}")));
        }
        if !self.stored.is_empty() {
            return Err(cfg_err("checkpoint already quantized by convert"));
        }
        self.quant = Some(Quant {
            bits,
            cache: Mutex::new(HashMap::new()),
        });
        // Same rule as converted checkpoints: a fused projection whose
        // members differ in dtype would be quantized only in part.
        let quantized: HashMap<String, ()> = self
            .header
            .tensors
            .keys()
            .filter(|n| self.is_quantized(n))
            .map(|n| (n.clone(), ()))
            .collect();
        let shapes: HashMap<String, Vec<usize>> = self
            .header
            .tensors
            .iter()
            .map(|(n, e)| (n.clone(), e.shape.clone()))
            .collect();
        check_fused_groups(&quantized, &shapes)?;
        Ok(self)
    }

    /// Width of `name` if it is quantized (stored per-tensor width, or the
    /// load-time width).
    pub fn affine_bits(&self, name: &str) -> Option<usize> {
        if let Some((_, bits)) = self.stored.get(name) {
            return Some(*bits);
        }
        self.quant_bits().filter(|_| self.is_quantized(name))
    }

    /// Drops the memoized affine tensors (the GPU holds its own copies);
    /// later reads quantize or read them again.
    pub fn clear_quant_cache(&self) {
        if let Some(mut cache) = self.quant.as_ref().and_then(|q| q.cache.lock().ok()) {
            cache.clear();
        }
    }

    /// Load-time quantization width, if any.
    pub fn quant_bits(&self) -> Option<usize> {
        self.quant.as_ref().map(|q| q.bits)
    }

    /// True if `name` is quantized under the current width.
    pub fn is_quantized(&self, name: &str) -> bool {
        if !self.stored.is_empty() {
            return self.stored.contains_key(name);
        }
        self.quant.is_some()
            && name != "model.embedding.weight"
            && name != "lm_head.weight"
            && self.header.tensors.get(name).is_some_and(|entry| {
                entry.dtype == Dtype::BF16
                    && matches!(entry.shape.len(), 2 | 3)
                    && entry
                        .shape
                        .last()
                        .is_some_and(|&c| c > 0 && c % OLALA_GROUP_SIZE == 0)
            })
    }

    /// Affine form of `name`, `None` if it is not quantized. Quantized once,
    /// then shared.
    ///
    /// # Errors
    ///
    /// Returns an error on read or quantization failure.
    pub fn affine(&self, name: &str) -> Result<Option<Arc<OlalaAffine>>> {
        let Some(quant) = self.quant.as_ref().filter(|_| self.is_quantized(name)) else {
            return Ok(None);
        };
        let cached = quant
            .cache
            .lock()
            .map_err(|_| cfg_err("quantization cache poisoned"))?
            .get(name)
            .cloned();
        if let Some(affine) = cached {
            return Ok(Some(affine));
        }
        let affine = Arc::new(match self.stored.get(name) {
            Some((logical, bits)) => self.read_stored(name, logical, *bits)?,
            None => {
                let entry = self.entry(name)?;
                let cols = entry.shape.last().copied().unwrap_or(0);
                let count = entry.shape.iter().product();
                quantize_rows(
                    &self.read_raw(name, 0..count)?,
                    cols,
                    quant.bits,
                    entry.shape.len() == 2,
                )?
            }
        });
        quant
            .cache
            .lock()
            .map_err(|_| cfg_err("quantization cache poisoned"))?
            .insert(name.to_string(), Arc::clone(&affine));
        Ok(Some(affine))
    }

    /// Names and logical shapes of all checkpoint tensors (affine
    /// `.scales`/`.biases` omitted, `.weight` at its unpacked shape).
    pub fn tensor_shapes(&self) -> impl Iterator<Item = (&str, &[usize])> {
        self.header.tensors.iter().filter_map(|(name, entry)| {
            if let Some((logical, _)) = self.stored.get(name) {
                return Some((name.as_str(), logical.as_slice()));
            }
            let side = [".scales", ".biases"].iter().any(|suffix| {
                name.strip_suffix(suffix)
                    .is_some_and(|b| self.stored.contains_key(&format!("{b}.weight")))
            });
            (!side).then_some((name.as_str(), entry.shape.as_slice()))
        })
    }

    /// Logical shape of `name`.
    fn shape(&self, name: &str) -> Result<&[usize]> {
        match self.stored.get(name) {
            Some((logical, _)) => Ok(logical),
            None => Ok(&self.entry(name)?.shape),
        }
    }

    /// Stored affine triplet of `name` (`.weight` codes, `.scales`,
    /// `.biases`), shapes checked at open.
    fn read_stored(&self, name: &str, logical: &[usize], bits: usize) -> Result<OlalaAffine> {
        let base = strip_suffix_weight(name)?;
        let bytes = |tensor: &str| -> Result<Vec<u8>> {
            let entry = self.entry(tensor)?;
            let mut buf = vec![0_u8; entry.data_offsets[1] - entry.data_offsets[0]];
            let offset = self.header.data_start + entry.data_offsets[0] as u64;
            pread_exact(&self.file, &mut buf, offset).map_err(|e| io(&self.header.path, e))?;
            Ok(buf)
        };
        let words = |b: Vec<u8>| -> Vec<u32> {
            b.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let halves = |b: Vec<u8>| -> Vec<u16> {
            b.chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        };
        let cols = logical.last().copied().unwrap_or(0);
        Ok(OlalaAffine {
            rows: logical.iter().product::<usize>() / cols.max(1),
            cols,
            bits,
            packed: words(bytes(name)?),
            scales: halves(bytes(&format!("{base}.scales"))?),
            biases: halves(bytes(&format!("{base}.biases"))?),
        })
    }

    fn entry(&self, name: &str) -> Result<&ShardTensorEntry> {
        self.header
            .tensors
            .get(name)
            .ok_or_else(|| InferError::MissingWeight(name.to_string()))
    }

    /// Elements `elems` (element range, flattened tensor) converted to f32,
    /// dequantized when the tensor is quantized.
    fn read_elems(&self, name: &str, elems: Range<usize>) -> Result<Vec<f32>> {
        if let Some(affine) = self.affine(name)? {
            let cols = affine.cols;
            if elems.start > elems.end || elems.end > affine.rows * cols {
                return Err(InferError::Shape(format!("{name}: read outside tensor")));
            }
            let first = elems.start / cols;
            let values = affine.dequantize(first..elems.end.div_ceil(cols));
            let skip = elems.start - first * cols;
            return Ok(values[skip..skip + elems.len()].to_vec());
        }
        self.read_raw(name, elems)
    }

    /// Stored elements `elems` converted to f32, never dequantized.
    fn read_raw(&self, name: &str, elems: Range<usize>) -> Result<Vec<f32>> {
        let entry = self.entry(name)?;
        let size = entry.dtype.bitsize() / 8;
        let total = entry.data_offsets[1] - entry.data_offsets[0];
        let (start, end) = (elems.start * size, elems.end * size);
        if start > end || end > total {
            return Err(InferError::Shape(format!("{name}: read outside tensor")));
        }
        let mut buf = vec![0_u8; end - start];
        let offset = self.header.data_start + (entry.data_offsets[0] + start) as u64;
        pread_exact(&self.file, &mut buf, offset).map_err(|e| io(&self.header.path, e))?;
        bytes_to_dense_f32(&buf, entry.dtype, name)
    }

    /// Full tensor flattened to f32.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing or on read failure.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let count = self.shape(name)?.iter().product();
        self.read_elems(name, 0..count)
    }

    /// Scalaire 0-dim.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing or on read failure.
    pub fn scalar(&self, name: &str) -> Result<f32> {
        self.floats(name)?
            .first()
            .copied()
            .ok_or_else(|| InferError::Shape(format!("{name}: empty scalar")))
    }

    /// Matrice 2-D `[rows, cols]`.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing, is not 2-D, or on read failure.
    pub fn matrix(&self, name: &str) -> Result<Tensor> {
        let shape = self.shape(name)?.to_vec();
        if shape.len() != 2 {
            return Err(InferError::Shape(format!("{name}: 2-D expected")));
        }
        Tensor::from_vec(shape, self.floats(name)?)
    }

    /// Rows `rows` of a 2-D matrix, `[rows.len(), cols]`.
    ///
    /// # Errors
    ///
    /// Returns an error if the range leaves the tensor or on read failure.
    pub fn rows(&self, name: &str, rows: Range<usize>) -> Result<Tensor> {
        let shape = self.shape(name)?;
        let [total, cols] = shape[..] else {
            return Err(InferError::Shape(format!("{name}: 2-D expected")));
        };
        if rows.end > total || rows.is_empty() {
            return Err(InferError::Shape(format!(
                "{name}: rows {rows:?} outside [0,{total})"
            )));
        }
        let n = rows.len();
        Tensor::from_vec(
            vec![n, cols],
            self.read_elems(name, rows.start * cols..rows.end * cols)?,
        )
    }

    /// Matrix `stack` of a 3-D stack `[E, rows, cols]`.
    ///
    /// # Errors
    ///
    /// Returns an error if the index leaves the stack or on read failure.
    pub fn stacked(&self, name: &str, stack: usize) -> Result<Tensor> {
        let shape = self.shape(name)?;
        let [count, rows, cols] = shape[..] else {
            return Err(InferError::Shape(format!("{name}: 3-D expected")));
        };
        if stack >= count {
            return Err(InferError::Shape(format!(
                "{name}: indice {stack} ≥ {count}"
            )));
        }
        let size = rows * cols;
        Tensor::from_vec(
            vec![rows, cols],
            self.read_elems(name, stack * size..(stack + 1) * size)?,
        )
    }
}

#[cfg(test)]
mod quant_group_tests {
    use super::*;

    fn mini() -> OlalaCheckpoint {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/olala_mini");
        OlalaCheckpoint::open(&dir).expect("invariant: fixture olala_mini")
    }

    #[test]
    fn partly_quantized_fused_projection_is_refused() {
        // Whole BF16 groups quantize together.
        assert!(mini().with_quant_bits(4).is_ok());
        // An F32 member leaves in_proj_dyn unquantized while in_proj would be
        // quantized: with_quant_bits must refuse the split group.
        let mut ckpt = mini();
        ckpt.header
            .tensors
            .get_mut("model.layers.0.mixer.in_proj_dyn.weight")
            .expect("invariant: mini has in_proj_dyn")
            .dtype = Dtype::F32;
        assert!(ckpt.with_quant_bits(4).is_err());
    }
}
