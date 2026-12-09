//! Lecture d'un checkpoint HF `olala` (OVH Olala-v1.0, BF16/F32, un seul fichier).
//!
//! La config est réduite au forward actif de `modeling_olala.py` (révision
//! `94836be2`) : Mamba-3 MIMO (`M`), attention TPA différentielle (`V`), MoE
//! relu² à latent, mise à jour géodésique sans normes de bloc. Tout drapeau
//! qui activerait une branche non transcrite est refusé à l'ouverture. Les
//! drapeaux `mamba3_*` autres que `mamba3_postgate_norm` ne sont pas lus par
//! le code amont : leur comportement est figé par le code et ils sont ignorés.
//!
//! Lecture bornée par `pread` : seules les plages demandées sont lues.

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;

use safetensors::Dtype;

use super::{read_shard_header, ShardHeader, ShardTensorEntry};
use crate::safetensor::{bytes_to_dense_f32, pread_exact};
use crate::{InferError, Result, Tensor};

/// Borne des dimensions de config (2^20) : les produits restent représentables.
const MAX_DIM: usize = 1 << 20;
const WEIGHTS: &str = "model.safetensors";

/// Type d'une couche du tronc (`layers_config`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OlalaLayerKind {
    /// `M` : Mamba-3 MIMO.
    Mamba,
    /// `V` : attention TPA différentielle.
    Attention,
}

/// Config `olala` lue par la référence.
#[derive(Clone, Debug)]
pub struct OlalaConfig {
    pub hidden: usize,
    pub layer_kinds: Vec<OlalaLayerKind>,
    pub vocab: usize,
    pub norm_eps: f32,
    /// Mamba-3 : dimension de tête `P`, état `N`, rang MIMO `R`.
    pub mamba_headdim: usize,
    pub mamba_state: usize,
    pub mimo: usize,
    /// Attention : têtes q, têtes signal, dimension de tête, rang TPA.
    pub heads: usize,
    pub signal_heads: usize,
    pub head_dim: usize,
    pub tpa_rank: usize,
    pub softcap: f32,
    /// Fenêtre glissante des clés (`slw_wsize`), aussi borne de `log(pos+1)`.
    pub window: usize,
    /// `1/d` (completed-P) ou `1/√d`.
    pub softmax_scale: f32,
    /// Biais de la gate de sortie (`zero_centered_gate` : 1,15).
    pub gate_bias: f32,
    pub experts: usize,
    pub top_k: usize,
    pub routed_dim: usize,
    pub routed_inter: usize,
    pub shared_inter: usize,
    pub routed_scale: f32,
    pub eos: u64,
    /// Contexte maximal (`max_position_embeddings`, fenêtre à défaut).
    pub max_positions: usize,
}

impl OlalaConfig {
    /// `d_inner` Mamba (`2·hidden`, figé par le code amont).
    pub fn d_inner(&self) -> usize {
        2 * self.hidden
    }

    /// Têtes Mamba.
    pub fn mamba_heads(&self) -> usize {
        self.d_inner() / self.mamba_headdim
    }

    /// Angles de rotation Mamba : `⌊N/2⌋` arrondi au pair, divisé par 2.
    pub fn mamba_angles(&self) -> usize {
        ((self.mamba_state / 2) & !1) / 2
    }

    /// Têtes bruit = têtes KV.
    pub fn noise_heads(&self) -> usize {
        self.heads - self.signal_heads
    }

    /// Largeur de projection `in_proj` Mamba.
    pub fn in_proj_width(&self) -> usize {
        self.mamba_heads() * (2 * self.mamba_headdim + 3)
    }

    /// Largeur de projection `in_proj_dyn` Mamba.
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
        .ok_or_else(|| cfg_err(format!("{key}: entier dans 1..=2^20 attendu")))
}

fn f64_of(c: &serde_json::Value, key: &str) -> Result<f64> {
    c.get(key)
        .and_then(serde_json::Value::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| cfg_err(format!("{key}: nombre fini attendu")))
}

/// Booléen absent → `false` (valeur par défaut de `OlalaConfig` amont).
fn flag(c: &serde_json::Value, key: &str) -> Result<bool> {
    match c.get(key) {
        None | Some(serde_json::Value::Null) => Ok(false),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| cfg_err(format!("{key}: booléen attendu"))),
    }
}

fn text<'a>(c: &'a serde_json::Value, key: &str) -> &'a str {
    c.get(key).and_then(serde_json::Value::as_str).unwrap_or("")
}

/// Branches de `modeling_olala.py` non transcrites : refusées si activées.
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

/// Branches transcrites seulement dans leur état publié : refusées si absentes.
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
    /// Lit et valide la config HF.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si un champ manque, viole un invariant ou active une
    /// branche non transcrite.
    pub fn from_json(c: &serde_json::Value) -> Result<Self> {
        if c.get("model_type").and_then(serde_json::Value::as_str) != Some("olala") {
            return Err(cfg_err(format!("model_type={:?}", c.get("model_type"))));
        }
        for key in DEAD_IF_TRUE {
            if flag(c, key)? {
                return Err(cfg_err(format!("{key}=true non supporté")));
            }
        }
        for key in REQUIRED_TRUE {
            if !flag(c, key)? {
                return Err(cfg_err(format!("{key}=false non supporté")));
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
                    "{key}={:?}, {want:?} attendu",
                    text(c, key)
                )));
            }
        }
        if f64_of(c, "rope_theta").unwrap_or(0.0) != 0.0 {
            return Err(cfg_err("rope_theta≠0 : RoPE non supportée (NoPE)"));
        }
        for key in ["skip_moe_layers", "skip_mixer_layers", "layer_idx_map"] {
            let empty = match c.get(key) {
                None | Some(serde_json::Value::Null) => true,
                Some(serde_json::Value::Array(a)) => a.is_empty(),
                Some(_) => false,
            };
            if !empty {
                return Err(cfg_err(format!("{key} non supporté (élagage)")));
            }
        }
        let layers = text(c, "layers_config");
        let layer_kinds = layers
            .chars()
            .map(|ch| match ch {
                'M' => Ok(OlalaLayerKind::Mamba),
                'V' => Ok(OlalaLayerKind::Attention),
                other => Err(cfg_err(format!("type de couche {other:?}"))),
            })
            .collect::<Result<Vec<_>>>()?;
        if layer_kinds.is_empty() || layer_kinds.len() != usize_of(c, "num_hidden_layers")? {
            return Err(cfg_err("layers_config et num_hidden_layers divergent"));
        }
        let mlp = text(c, "layers_mlp_config");
        if !(mlp.is_empty() || (mlp.len() == layers.len() && mlp.chars().all(|ch| ch == 'm'))) {
            return Err(cfg_err(format!(
                "layers_mlp_config={mlp:?} : MoE partout attendu"
            )));
        }
        if usize_of(c, "mamba_ngroups")? != 1 {
            return Err(cfg_err("mamba_ngroups≠1 non supporté"));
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
                "têtes signal multiple non nul des têtes bruit attendu",
            ));
        }
        if !self.d_inner().is_multiple_of(self.mamba_headdim) || self.mamba_angles() == 0 {
            return Err(cfg_err("dimensions Mamba incohérentes"));
        }
        if self.top_k > self.experts || self.softcap <= 0.0 || self.norm_eps <= 0.0 {
            return Err(cfg_err("top_k, softcap_attn ou norm_epsilon hors domaine"));
        }
        Ok(())
    }
}

/// Checkpoint `olala` ouvert : config validée et inventaire exact.
pub struct OlalaCheckpoint {
    pub config: OlalaConfig,
    header: ShardHeader,
    file: File,
}

fn io(path: &Path, source: std::io::Error) -> InferError {
    InferError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Inventaire attendu `nom → forme`.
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

/// Octets résidents estimés d'un checkpoint Olala chargé sur Metal : poids f32
/// sauf experts, embeddings et lm_head gardés en bf16, anneau KV bf16 des
/// couches V (`W + morceau` lignes), intermédiaires f32 d'un morceau de
/// prefill et transitoire de conversion du plus gros tenseur en f32. Le
/// morceau est compté à son maximum (1024 tokens). Majorant quand les poids
/// denses restent en bf16 (kernels rapides). Ici plutôt que dans
/// `olala_chat` : la session Metal l'appelle sans dépendre du chat.
pub fn resident_bytes(ckpt: &OlalaCheckpoint) -> u64 {
    let c = &ckpt.config;
    let mut total = 0_u64;
    let mut largest = 0_u64;
    for (name, shape) in ckpt.tensor_shapes() {
        let elems = shape.iter().product::<usize>() as u64;
        let bf16 = name.contains(".experts.")
            || name == "model.embedding.weight"
            || name == "lm_head.weight";
        total += elems * if bf16 { 2 } else { 4 };
        largest = largest.max(elems * 4);
    }
    let attention = c
        .layer_kinds
        .iter()
        .filter(|k| **k == OlalaLayerKind::Attention)
        .count() as u64;
    const CHUNK: u64 = 1024;
    let kv = 2 * (c.window as u64 + CHUNK) * (c.noise_heads() * c.head_dim) as u64 * 2;
    // Par token d'un morceau : projection, q, ctx et gate V (au plus
    // 5·heads·head_dim), projection et q/k/x Mamba, fin de bloc.
    let mamba_rows = (c.in_proj_width() + c.in_proj_dyn_width()) as u64
        + 2 * (c.mamba_heads() * c.mimo * c.mamba_state) as u64
        + 2 * (c.mamba_heads() * c.mamba_headdim) as u64;
    let moe_rows = (6 * c.hidden + 2 * c.routed_dim + c.top_k * (c.routed_inter + 1)) as u64
        + c.shared_inter as u64;
    let per_token = 4 * (mamba_rows + moe_rows + (5 * c.heads * c.head_dim) as u64);
    let scores = 4 * (16_u64 << 20).max((c.heads * (c.window + 1)) as u64);
    total + attention * kv + CHUNK * per_token + scores + largest
}

impl OlalaCheckpoint {
    /// Ouvre `dir/config.json` et `dir/model.safetensors`, valide la config,
    /// l'inventaire exact (noms, formes, dtypes flottants) et les plages.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur config refusée, tenseur manquant, inattendu, mal
    /// formé ou hors fichier.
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
        for (name, entry) in &header.tensors {
            let Some(shape) = expected.get(name) else {
                return Err(cfg_err(format!("{name}: tenseur inattendu")));
            };
            if &entry.shape != shape {
                return Err(cfg_err(format!(
                    "{name}: forme {:?} ≠ {shape:?}",
                    entry.shape
                )));
            }
            if !matches!(entry.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
                return Err(cfg_err(format!("{name}: dtype {:?}", entry.dtype)));
            }
            let end = header.data_start.checked_add(entry.data_offsets[1] as u64);
            if entry.payload_len(name).is_err() || end.is_none_or(|e| e > len) {
                return Err(cfg_err(format!("{name}: plage incohérente")));
            }
        }
        if let Some(name) = expected.keys().find(|n| !header.tensors.contains_key(*n)) {
            return Err(InferError::MissingWeight(name.clone()));
        }
        Ok(Self {
            config,
            header,
            file,
        })
    }

    /// Noms et formes de tous les tenseurs du checkpoint.
    pub fn tensor_shapes(&self) -> impl Iterator<Item = (&str, &[usize])> {
        self.header
            .tensors
            .iter()
            .map(|(name, entry)| (name.as_str(), entry.shape.as_slice()))
    }

    fn entry(&self, name: &str) -> Result<&ShardTensorEntry> {
        self.header
            .tensors
            .get(name)
            .ok_or_else(|| InferError::MissingWeight(name.to_string()))
    }

    /// Éléments `elems` (plage en éléments, tenseur aplati) convertis en f32.
    fn read_elems(&self, name: &str, elems: Range<usize>) -> Result<Vec<f32>> {
        let entry = self.entry(name)?;
        let size = entry.dtype.bitsize() / 8;
        let total = entry.data_offsets[1] - entry.data_offsets[0];
        let (start, end) = (elems.start * size, elems.end * size);
        if start > end || end > total {
            return Err(InferError::Shape(format!("{name}: lecture hors tenseur")));
        }
        let mut buf = vec![0_u8; end - start];
        let offset = self.header.data_start + (entry.data_offsets[0] + start) as u64;
        pread_exact(&self.file, &mut buf, offset).map_err(|e| io(&self.header.path, e))?;
        bytes_to_dense_f32(&buf, entry.dtype, name)
    }

    /// Tenseur complet aplati en f32.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le tenseur manque ou sur lecture.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let entry = self.entry(name)?;
        let count = entry.shape.iter().product();
        self.read_elems(name, 0..count)
    }

    /// Scalaire 0-dim.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le tenseur manque ou sur lecture.
    pub fn scalar(&self, name: &str) -> Result<f32> {
        self.floats(name)?
            .first()
            .copied()
            .ok_or_else(|| InferError::Shape(format!("{name}: scalaire vide")))
    }

    /// Matrice 2-D `[rows, cols]`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le tenseur manque, n'est pas 2-D ou sur lecture.
    pub fn matrix(&self, name: &str) -> Result<Tensor> {
        let shape = self.entry(name)?.shape.clone();
        if shape.len() != 2 {
            return Err(InferError::Shape(format!("{name}: 2-D attendu")));
        }
        Tensor::from_vec(shape, self.floats(name)?)
    }

    /// Lignes `rows` d'une matrice 2-D, `[rows.len(), cols]`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la plage sort du tenseur ou sur lecture.
    pub fn rows(&self, name: &str, rows: Range<usize>) -> Result<Tensor> {
        let shape = &self.entry(name)?.shape;
        let [total, cols] = shape[..] else {
            return Err(InferError::Shape(format!("{name}: 2-D attendu")));
        };
        if rows.end > total || rows.is_empty() {
            return Err(InferError::Shape(format!(
                "{name}: lignes {rows:?} hors [0,{total})"
            )));
        }
        let n = rows.len();
        Tensor::from_vec(
            vec![n, cols],
            self.read_elems(name, rows.start * cols..rows.end * cols)?,
        )
    }

    /// Matrice `stack` d'une pile 3-D `[E, rows, cols]`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si l'indice sort de la pile ou sur lecture.
    pub fn stacked(&self, name: &str, stack: usize) -> Result<Tensor> {
        let shape = &self.entry(name)?.shape;
        let [count, rows, cols] = shape[..] else {
            return Err(InferError::Shape(format!("{name}: 3-D attendu")));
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
