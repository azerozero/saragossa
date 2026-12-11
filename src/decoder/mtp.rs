//! Chargement et forward de la tête MTP.
//!
//! Supporte le format **OptiQ int4 + MLP dense** (27B-OptiQ : `.weight` u32 packé
//! 4-bit gs64 + `.scales`/`.biases` bf16, MLP `gate/up/down_proj`) en plus des
//! normes/`fc` bf16 (27B), et la tête **officielle transformers à MLP MoE**
//! (35B-A3B : experts fusionnés `gate_up_proj`, bf16), quantifiée à la charge
//! en affine gs64 comme le tronc, normes en `1 + weight`.

use super::*;
use crate::qwen_loader::{read_shard_header, ShardHeader, ShardTensorEntry};
#[cfg(test)]
use crate::safetensor::pread_exact;
use crate::safetensor::{read_dense_f32_at, read_u32_at};
use crate::AffineQuantizedTensor;
#[cfg(gpu_metal)]
use safetensors::Dtype;
use std::collections::HashMap;

pub(super) struct MtpLoadContext<'a> {
    #[cfg(gpu_metal)]
    metal: Option<&'a crate::MetalExecutor>,
    marker: std::marker::PhantomData<&'a ()>,
}

impl MtpLoadContext<'_> {
    pub(super) fn cpu() -> Self {
        Self {
            #[cfg(gpu_metal)]
            metal: None,
            marker: std::marker::PhantomData,
        }
    }

    #[cfg(gpu_metal)]
    pub(super) fn metal(executor: &crate::MetalExecutor) -> MtpLoadContext<'_> {
        MtpLoadContext {
            metal: Some(executor),
            marker: std::marker::PhantomData,
        }
    }
}

/// Convention de stockage des normes de la tête.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MtpNormConvention {
    /// Sidecars 27B à clés nues (mlx-community, OptiQ) : décalage détecté par
    /// la moyenne, chemin historique conservé tel quel.
    MeanHeuristic,
    /// Checkpoint transformers officiel Qwen3.5/3.6 : chaque `RMSNorm` applique
    /// `1 + weight`, quelle que soit la moyenne stockée (une norme finale
    /// stockée à 1,9 vaut 2,9) ; l'heuristique en manquerait quatre sur sept.
    UnitOffset,
    /// MLX export (unstacked experts, MTPLX): `1 + weight` already folded in
    /// at conversion (`mtp.norm` stored at 2.9), like the MLX trunk.
    AsStored,
}

/// Quantification appliquée à la charge d'une tête MoE bf16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MtpMoeQuant {
    /// Affine gs64 comme le tronc mlx-community : u4, routeur et gate de
    /// l'expert partagé en u8. Seul format accepté par le MoE résident.
    Affine,
    /// Poids f32 non quantifiés : oracle CPU de la perte de quantification.
    #[cfg(test)]
    Dense,
}

const MTP_DENSE_MARKER: &str = "mtp.layers.0.mlp.gate_proj.weight";
const MTP_MOE_MARKER: &str = "mtp.layers.0.mlp.experts.gate_up_proj";
/// `down_proj` des experts fusionnés, lus expert par expert.
const MTP_MOE_DOWN: &str = "mtp.layers.0.mlp.experts.down_proj";
/// Unstacked MLX experts (`experts.{N}.{gate,up,down}_proj`), as shipped by
/// the MTPLX Qwen3.6-35B-A3B heads.
const MTP_MOE_UNSTACKED_PREFIX: &str = "mtp.layers.0.mlp.experts.";
const MTP_MOE_UNSTACKED_MARKER: &str = "mtp.layers.0.mlp.experts.0.gate_proj.weight";
const MTP_QUANT_GROUP: usize = 64;

impl MtpHead {
    /// Déplace les poids quantifiés dans des `MTLBuffer` partagés, experts en
    /// stacks contigus (`contiguous_metal_expert_stacks`) : une seule copie.
    #[cfg(gpu_metal)]
    pub(super) fn move_packed_to_metal_shared(
        &mut self,
        metal: &crate::MetalExecutor,
    ) -> Result<()> {
        self.fc.move_packed_to_metal_shared(metal)?;
        self.layer.attention.move_packed_to_metal_shared(metal)?;
        self.layer.mlp.move_packed_to_metal_shared(metal)
    }

    pub(super) fn from_sidecar(
        path: impl AsRef<Path>,
        config: &CausalDecoderConfig,
        hidden: usize,
        context: &MtpLoadContext<'_>,
        hf_norm_offset: bool,
    ) -> Result<Self> {
        Self::from_sidecar_with_norms(
            path,
            config,
            hidden,
            context,
            MtpMoeQuant::Affine,
            hf_norm_offset,
        )
    }

    /// `hidden` est la largeur du tronc (norme finale) : toutes les formes de la
    /// tête sont validées contre elle et la config avant tout encodage GPU,
    /// dont les kernels lisent `hidden` coefficients sans borner le buffer.
    #[cfg(test)]
    pub(super) fn from_sidecar_with(
        path: impl AsRef<Path>,
        config: &CausalDecoderConfig,
        hidden: usize,
        context: &MtpLoadContext<'_>,
        moe_quant: MtpMoeQuant,
    ) -> Result<Self> {
        Self::from_sidecar_with_norms(path, config, hidden, context, moe_quant, false)
    }

    /// `hf_norm_offset` : la tête dense vient des shards d'un tronc dont le
    /// loader a appliqué l'offset transformers (`1 + weight`), décidé par
    /// l'appelant (`CausalDecoder::with_mtp_head`) ; sinon heuristique de moyenne.
    pub(super) fn from_sidecar_with_norms(
        path: impl AsRef<Path>,
        config: &CausalDecoderConfig,
        hidden: usize,
        context: &MtpLoadContext<'_>,
        moe_quant: MtpMoeQuant,
        hf_norm_offset: bool,
    ) -> Result<Self> {
        let sidecar = LazySidecar::open(path.as_ref())?;
        // Résout les clés normalisées (sans préfixe `language_model.`) → clé réelle.
        let mut resolve: HashMap<String, String> = HashMap::new();
        // Shard du tronc à tête embarquée : seules ses clés `mtp.*` comptent,
        // ses clés nues (`layers.*` du tronc) ne sont pas une tête MTP.
        let prefixed = crate::assets::is_mtp_key;
        let embedded = sidecar.header.tensors.keys().any(|name| prefixed(name))
            && sidecar.header.tensors.keys().any(|name| !prefixed(name));
        for name in sidecar.header.tensors.keys() {
            if embedded && !prefixed(name) {
                continue;
            }
            let normalized = normalize_mtp_sidecar_key(name);
            if let Some(previous) = resolve.insert(normalized.clone(), name.to_string()) {
                // Deux clés réelles pour une même clé normalisée : laquelle
                // charger serait arbitraire.
                return Err(InferError::Config(format!(
                    "sidecar MTP : `{previous}` et `{name}` se normalisent en `{normalized}`"
                )));
            }
        }
        let q_rows = st_view(&sidecar, &resolve, "mtp.layers.0.self_attn.q_proj.weight")?
            .shape()
            .first()
            .copied()
            .unwrap_or(0);
        let dims = MtpDims::new(config, hidden, q_rows)?;
        match (
            resolve.contains_key(MTP_DENSE_MARKER),
            resolve.contains_key(MTP_MOE_MARKER) || resolve.contains_key(MTP_MOE_UNSTACKED_MARKER),
        ) {
            (true, false) => {
                let convention = if hf_norm_offset {
                    MtpNormConvention::UnitOffset
                } else {
                    MtpNormConvention::MeanHeuristic
                };
                Self::dense_from_tensors(&sidecar, &resolve, config, &dims, context, convention)
            }
            (false, true) => {
                Self::moe_from_tensors(&sidecar, &resolve, config, &dims, context, moe_quant)
            }
            (true, true) => Err(InferError::Config(
                "sidecar MTP ambigu : MLP dense et experts MoE présents".to_string(),
            )),
            (false, false) => Err(InferError::MissingWeight(format!(
                "{MTP_DENSE_MARKER} ou {MTP_MOE_MARKER} ou {MTP_MOE_UNSTACKED_MARKER}"
            ))),
        }
    }

    /// Tête 27B : normes, attention et MLP dense, quantifiés ou bf16 tels que
    /// stockés (chemin historique inchangé).
    fn dense_from_tensors(
        st: &LazySidecar,
        resolve: &HashMap<String, String>,
        config: &CausalDecoderConfig,
        dims: &MtpDims,
        context: &MtpLoadContext<'_>,
        convention: MtpNormConvention,
    ) -> Result<Self> {
        let norms = MtpNorms::load(st, resolve, convention)?;
        let fc = load_mtp_linear(st, resolve, "mtp.fc", context)?;
        let attention = mtp_attention(
            [
                load_mtp_linear(st, resolve, "mtp.layers.0.self_attn.q_proj", context)?,
                load_mtp_linear(st, resolve, "mtp.layers.0.self_attn.k_proj", context)?,
                load_mtp_linear(st, resolve, "mtp.layers.0.self_attn.v_proj", context)?,
                load_mtp_linear(st, resolve, "mtp.layers.0.self_attn.o_proj", context)?,
            ],
            norms.q_norm.clone(),
            norms.k_norm.clone(),
            config,
        );
        let mlp = GatedMlp::new(
            load_mtp_linear(st, resolve, "mtp.layers.0.mlp.gate_proj", context)?,
            load_mtp_linear(st, resolve, "mtp.layers.0.mlp.up_proj", context)?,
            load_mtp_linear(st, resolve, "mtp.layers.0.mlp.down_proj", context)?,
        );
        dims.check_gated_mlp(&mlp, "mtp.layers.0.mlp")?;
        let head = norms.into_head(fc, attention, FeedForward::Dense(Box::new(mlp)));
        dims.check_common(&head)?;
        Ok(head)
    }

    /// Tête officielle Qwen3.6-35B-A3B : attention complète avec porte de
    /// sortie et MoE softmax top-k à expert partagé gated, tout en bf16.
    fn moe_from_tensors(
        sidecar: &LazySidecar,
        resolve: &HashMap<String, String>,
        config: &CausalDecoderConfig,
        dims: &MtpDims,
        context: &MtpLoadContext<'_>,
        quant: MtpMoeQuant,
    ) -> Result<Self> {
        if !config.attn_output_gate {
            // `encode_full_attn_layer` (queue MoE résidente) suppose une Q à porte.
            return Err(InferError::Config(
                "tête MTP MoE : attn_output_gate requis".to_string(),
            ));
        }
        let fused = resolve.contains_key(MTP_MOE_MARKER);
        if fused && resolve.contains_key(MTP_MOE_UNSTACKED_MARKER) {
            return Err(InferError::Config(
                "ambiguous MTP sidecar: fused and unstacked experts both present".to_string(),
            ));
        }
        // ponytail: the layout stands in for the producer (transformers fused,
        // MLX unstacked); read the safetensors `format` metadata if a fused MLX
        // or unstacked transformers head ever shows up.
        let convention = if fused {
            MtpNormConvention::UnitOffset
        } else {
            MtpNormConvention::AsStored
        };
        let norms = MtpNorms::load(sidecar, resolve, convention)?;
        let linear = |prefix: &str, bits: usize| -> Result<Linear> {
            load_mtp_moe_linear(sidecar, resolve, prefix, context, quant, bits)
        };
        // fc et attention en u8 : +18 Mio par draft (≈ 40 µs) contre 1,5 point
        // d'accord perdu en u4 (porte G1, 1200 positions) ; experts et
        // expert partagé en u4, format du stack MoE résident.
        let fc = linear("mtp.fc", 8)?;
        let attention = mtp_attention(
            [
                linear("mtp.layers.0.self_attn.q_proj", 8)?,
                linear("mtp.layers.0.self_attn.k_proj", 8)?,
                linear("mtp.layers.0.self_attn.v_proj", 8)?,
                linear("mtp.layers.0.self_attn.o_proj", 8)?,
            ],
            norms.q_norm.clone(),
            norms.k_norm.clone(),
            config,
        );
        let (gate_weights, up_weights, down_weights) = if fused {
            load_mtp_fused_experts(sidecar, resolve, dims.hidden, quant, context)?
        } else {
            load_mtp_unstacked_experts(sidecar, resolve, dims.hidden, quant)?
        };
        let expert_count = gate_weights.len();
        if config
            .num_experts
            .is_some_and(|expected| expected != expert_count)
        {
            return Err(InferError::Dimension(format!(
                "tête MTP MoE : {expert_count} experts, config {:?}",
                config.num_experts
            )));
        }
        let top_k = config.num_experts_per_tok;
        if top_k == 0 || top_k > expert_count {
            return Err(InferError::Config(format!(
                "tête MTP MoE : top_k={top_k} hors de 1..={expert_count}"
            )));
        }
        let experts = split_experts(gate_weights, up_weights, down_weights, expert_count)?;
        let shared_expert = GatedMlp::new(
            linear("mtp.layers.0.mlp.shared_expert.gate_proj", 4)?,
            linear("mtp.layers.0.mlp.shared_expert.up_proj", 4)?,
            linear("mtp.layers.0.mlp.shared_expert.down_proj", 4)?,
        );
        dims.check_gated_mlp(&shared_expert, "mtp.layers.0.mlp.shared_expert")?;
        // Routeur et gate partagée en u8, comme dans le tronc mlx-community.
        let router = linear("mtp.layers.0.mlp.gate", 8)?;
        expect_shape(
            &router,
            [expert_count, dims.hidden],
            "mtp.layers.0.mlp.gate",
        )?;
        let shared_gate = linear("mtp.layers.0.mlp.shared_expert_gate", 8)?;
        expect_shape(
            &shared_gate,
            [1, dims.hidden],
            "mtp.layers.0.mlp.shared_expert_gate",
        )?;
        let moe = crate::MoeMlp::new(
            router,
            experts,
            Some(shared_expert),
            Some(shared_gate),
            top_k,
        )?
        .with_router_score(config.router_score);
        let head = norms.into_head(fc, attention, FeedForward::Moe(Box::new(moe)));
        dims.check_common(&head)?;
        Ok(head)
    }
}

/// Formes attendues de la tête, tirées du tronc et de sa config.
pub(super) struct MtpDims {
    hidden: usize,
    head_dim: usize,
    q_out: usize,
    kv_out: usize,
    o_in: usize,
}

impl MtpDims {
    /// `q_rows` : sorties de `q_proj` dans le sidecar. Sans `head_dim` dans la
    /// config, il en est déduit comme pour l'attention du tronc
    /// (`infer_attention_head_dim`).
    fn new(config: &CausalDecoderConfig, hidden: usize, q_rows: usize) -> Result<Self> {
        let gate = if config.attn_output_gate { 2 } else { 1 };
        let head_dim = match config.head_dim {
            Some(head_dim) => head_dim,
            None => {
                let divisor = config.num_attention_heads * gate;
                if divisor == 0 || !q_rows.is_multiple_of(divisor) {
                    return Err(InferError::Dimension(format!(
                        "tête MTP : q_proj {q_rows} sorties, incompatible avec {} têtes (porte={})",
                        config.num_attention_heads, config.attn_output_gate
                    )));
                }
                q_rows / divisor
            }
        };
        let product = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| InferError::Dimension("tête MTP : dimension déborde".into()))
        };
        let o_in = product(config.num_attention_heads, head_dim)?;
        // Q porte la gate de sortie concaténée par tête quand elle existe.
        let q_out = product(o_in, gate)?;
        Ok(Self {
            hidden,
            head_dim,
            q_out,
            kv_out: product(config.num_key_value_heads, head_dim)?,
            o_in,
        })
    }

    /// Normes, `fc` et attention, communes aux têtes dense et MoE.
    fn check_common(&self, head: &MtpHead) -> Result<()> {
        let hidden = self.hidden;
        for (norm, name) in [
            (&head.pre_fc_norm_embedding, "mtp.pre_fc_norm_embedding"),
            (&head.pre_fc_norm_hidden, "mtp.pre_fc_norm_hidden"),
            (&head.layer.input_norm, "mtp.layers.0.input_layernorm"),
            (
                &head.layer.post_attention_norm,
                "mtp.layers.0.post_attention_layernorm",
            ),
            (&head.norm, "mtp.norm"),
        ] {
            expect_len(norm, hidden, name)?;
        }
        let attention = &head.layer.attention;
        for (norm, name) in [
            (&attention.q_norm, "mtp.layers.0.self_attn.q_norm"),
            (&attention.k_norm, "mtp.layers.0.self_attn.k_norm"),
        ] {
            let norm = norm
                .as_ref()
                .ok_or_else(|| InferError::MissingWeight(name.to_string()))?;
            expect_len(norm, self.head_dim, name)?;
        }
        let double = hidden
            .checked_mul(2)
            .ok_or_else(|| InferError::Dimension("tête MTP : fc déborde".into()))?;
        expect_shape(&head.fc, [hidden, double], "mtp.fc")?;
        expect_shape(
            &attention.q_proj,
            [self.q_out, hidden],
            "mtp.layers.0.self_attn.q_proj",
        )?;
        expect_shape(
            &attention.k_proj,
            [self.kv_out, hidden],
            "mtp.layers.0.self_attn.k_proj",
        )?;
        let v_proj = attention
            .v_proj
            .as_ref()
            .ok_or_else(|| InferError::MissingWeight("mtp.layers.0.self_attn.v_proj".into()))?;
        expect_shape(
            v_proj,
            [self.kv_out, hidden],
            "mtp.layers.0.self_attn.v_proj",
        )?;
        expect_shape(
            &attention.o_proj,
            [hidden, self.o_in],
            "mtp.layers.0.self_attn.o_proj",
        )
    }

    /// MLP SwiGLU : gate et up `[I, hidden]`, down `[hidden, I]`.
    fn check_gated_mlp(&self, mlp: &GatedMlp, prefix: &str) -> Result<()> {
        let (gate, up, down) = mlp.projections();
        let inter = gate.weight().shape().first().copied().unwrap_or(0);
        expect_shape(gate, [inter, self.hidden], &format!("{prefix}.gate_proj"))?;
        expect_shape(up, [inter, self.hidden], &format!("{prefix}.up_proj"))?;
        expect_shape(down, [self.hidden, inter], &format!("{prefix}.down_proj"))
    }
}

fn expect_shape(linear: &Linear, expected: [usize; 2], name: &str) -> Result<()> {
    let shape = linear.weight().shape();
    if shape != expected.as_slice() || expected.contains(&0) {
        return Err(InferError::Dimension(format!(
            "tête MTP {name} : forme {shape:?}, attendu {expected:?}"
        )));
    }
    Ok(())
}

fn expect_len(norm: &Tensor, len: usize, name: &str) -> Result<()> {
    if norm.shape() != [len] {
        return Err(InferError::Dimension(format!(
            "tête MTP {name} : forme {:?}, attendu [{len}]",
            norm.shape()
        )));
    }
    Ok(())
}

/// Normes de la tête, chargées selon une même convention.
struct MtpNorms {
    pre_fc_norm_embedding: Tensor,
    pre_fc_norm_hidden: Tensor,
    input_norm: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    post_attention_norm: Tensor,
    norm: Tensor,
}

impl MtpNorms {
    fn load(
        st: &LazySidecar,
        resolve: &HashMap<String, String>,
        convention: MtpNormConvention,
    ) -> Result<Self> {
        let norm = |key: &str| load_mtp_norm(st, resolve, key, convention);
        Ok(Self {
            pre_fc_norm_embedding: norm("mtp.pre_fc_norm_embedding.weight")?,
            pre_fc_norm_hidden: norm("mtp.pre_fc_norm_hidden.weight")?,
            input_norm: norm("mtp.layers.0.input_layernorm.weight")?,
            q_norm: norm("mtp.layers.0.self_attn.q_norm.weight")?,
            k_norm: norm("mtp.layers.0.self_attn.k_norm.weight")?,
            post_attention_norm: norm("mtp.layers.0.post_attention_layernorm.weight")?,
            norm: norm("mtp.norm.weight")?,
        })
    }

    fn into_head(self, fc: Linear, attention: FullAttention, mlp: FeedForward) -> MtpHead {
        MtpHead {
            pre_fc_norm_embedding: self.pre_fc_norm_embedding,
            pre_fc_norm_hidden: self.pre_fc_norm_hidden,
            fc,
            layer: MtpLayer {
                input_norm: self.input_norm,
                attention,
                post_attention_norm: self.post_attention_norm,
                mlp,
            },
            norm: self.norm,
        }
    }
}

fn mtp_attention(
    [q_proj, k_proj, v_proj, o_proj]: [Linear; 4],
    q_norm: Tensor,
    k_norm: Tensor,
    config: &CausalDecoderConfig,
) -> FullAttention {
    FullAttention {
        q_proj,
        k_proj,
        v_proj: Some(v_proj),
        o_proj,
        q_norm: Some(q_norm),
        k_norm: Some(k_norm),
        num_key_value_heads: None,
        head_dim: None,
        // RoPE partielle : fréquences sur les `rope_dims` tournées, comme les
        // couches du tronc et le decode résident. Sans ce réglage, le forward
        // CPU et le semis de l'historique retombaient sur `head_dim` (256 au
        // lieu de 64 sur Qwen3.5/3.6) et divergeaient du draft résident.
        rope_dims: config.rope_dims,
        rope_frequency_dim: config.rope_dims,
        value_norm: false,
        // MTP = sidecar Qwen, base RoPE unique de la config, positions
        // brutes, attention pleine.
        rope_theta: None,
        rope_position_scale: None,
        sliding_window: None,
        sinks: None,
        no_rope: false,
    }
}

/// Quantifie à la charge une linéaire dense de la tête MoE. Une linéaire déjà
/// quantifiée dans le sidecar est gardée telle quelle.
fn quantize_mtp_linear(linear: Linear, quant: MtpMoeQuant, bits: usize) -> Result<Linear> {
    match (quant, linear.weight()) {
        (MtpMoeQuant::Affine, LinearWeight::Dense(dense)) => Linear::from_weight(
            LinearWeight::AffineQuantized(AffineQuantizedTensor::quantize(
                dense,
                MTP_QUANT_GROUP,
                bits,
            )?),
            None,
        ),
        _ => Ok(linear),
    }
}

/// Quantifie les linéaires MoE par lignes vers leurs buffers définitifs.
/// Les codes et paramètres suivent exactement la quantification CPU puis
/// l'arrondi bf16 du transfert historique.
fn load_mtp_moe_linear(
    sidecar: &LazySidecar,
    resolve: &HashMap<String, String>,
    prefix: &str,
    context: &MtpLoadContext<'_>,
    quant: MtpMoeQuant,
    bits: usize,
) -> Result<Linear> {
    if resolve.contains_key(&format!("{prefix}.scales")) {
        return load_mtp_linear(sidecar, resolve, prefix, context);
    }
    #[cfg(gpu_metal)]
    if let (MtpMoeQuant::Affine, Some(metal)) = (quant, context.metal) {
        if crate::runtime_flags::single_copy_weights_enabled() {
            let key = format!("{prefix}.weight");
            let view = st_view(sidecar, resolve, &key)?;
            let &[rows, cols] = view.shape() else {
                return Err(InferError::Shape(format!(
                    "matrice MTP attendue pour {key}"
                )));
            };
            let weights = quantize_matrices_into_metal(
                metal,
                sidecar,
                ExpertSlices {
                    offset: sidecar.data_offset(resolve, &key)?,
                    stride: view.len_bytes(),
                    rows,
                    cols,
                    dtype: view.dtype(),
                    key: &key,
                },
                1,
                bits,
            )?;
            let weight = weights
                .into_iter()
                .next()
                .ok_or_else(|| InferError::Shape(format!("matrice MTP vide pour {key}")))?;
            return Linear::from_weight(weight, None);
        }
    }
    quantize_mtp_linear(
        load_mtp_linear(sidecar, resolve, prefix, &MtpLoadContext::cpu())?,
        quant,
        bits,
    )
}

/// Experts fusionnés au format transformers : `gate_up_proj` `[E, 2I, H]`
/// (sortie découpée par `chunk(2)` : gate = lignes `0..I`, up = `I..2I`) et
/// `down_proj` `[E, H, I]`, sans suffixe `.weight`. Convertis expert par
/// expert pour ne jamais tenir les 256 experts en f32 (≈ 3,2 Go).
#[allow(
    clippy::type_complexity,
    reason = "triplet gate/up/down consommé immédiatement par split_experts"
)]
fn load_mtp_fused_experts(
    sidecar: &LazySidecar,
    resolve: &HashMap<String, String>,
    expected_hidden: usize,
    quant: MtpMoeQuant,
    #[cfg_attr(
        not(gpu_metal),
        expect(unused_variables, reason = "quantification Metal seulement")
    )]
    context: &MtpLoadContext<'_>,
) -> Result<(Vec<LinearWeight>, Vec<LinearWeight>, Vec<LinearWeight>)> {
    let gate_up = st_view(sidecar, resolve, MTP_MOE_MARKER)?;
    let down_key = MTP_MOE_DOWN;
    let down = st_view(sidecar, resolve, down_key)?;
    let (&[experts, two_inter, hidden], &[down_experts, down_hidden, inter]) =
        (gate_up.shape(), down.shape())
    else {
        return Err(InferError::Dimension(format!(
            "experts MTP : gate_up={:?}, down={:?}, rang 3 attendu",
            gate_up.shape(),
            down.shape()
        )));
    };
    if experts == 0
        || inter == 0
        || hidden != expected_hidden
        || Some(two_inter) != inter.checked_mul(2)
        || down_experts != experts
        || down_hidden != hidden
        || gate_up.len_bytes() % experts != 0
        || down.len_bytes() % experts != 0
    {
        return Err(InferError::Dimension(format!(
            "experts MTP incohérents : gate_up={:?}, down={:?}",
            gate_up.shape(),
            down.shape()
        )));
    }
    let weight = |tensor: Tensor| -> Result<LinearWeight> {
        match quant {
            MtpMoeQuant::Affine => Ok(LinearWeight::AffineQuantized(
                AffineQuantizedTensor::quantize(&tensor, MTP_QUANT_GROUP, 4)?,
            )),
            #[cfg(test)]
            MtpMoeQuant::Dense => Ok(LinearWeight::Dense(tensor)),
        }
    };
    let gate_up_stride = gate_up.len_bytes() / experts;
    let down_stride = down.len_bytes() / experts;
    let gate_up_offset = sidecar.data_offset(resolve, MTP_MOE_MARKER)?;
    let down_offset = sidecar.data_offset(resolve, down_key)?;
    #[cfg(gpu_metal)]
    if let (MtpMoeQuant::Affine, Some(metal)) = (quant, context.metal) {
        if crate::runtime_flags::single_copy_weights_enabled() {
            // gate = première moitié de chaque expert `gate_up`, up = seconde.
            let half_bytes = gate_up_stride / 2;
            let projection =
                |offset: usize, stride: usize, rows: usize, cols: usize, dtype, key| {
                    quantize_matrices_into_metal(
                        metal,
                        sidecar,
                        ExpertSlices {
                            offset,
                            stride,
                            rows,
                            cols,
                            dtype,
                            key,
                        },
                        experts,
                        4,
                    )
                };
            return Ok((
                projection(
                    gate_up_offset,
                    gate_up_stride,
                    inter,
                    hidden,
                    gate_up.dtype(),
                    MTP_MOE_MARKER,
                )?,
                projection(
                    gate_up_offset + half_bytes,
                    gate_up_stride,
                    inter,
                    hidden,
                    gate_up.dtype(),
                    MTP_MOE_MARKER,
                )?,
                projection(
                    down_offset,
                    down_stride,
                    hidden,
                    inter,
                    down.dtype(),
                    down_key,
                )?,
            ));
        }
    }
    // Experts indépendants : quantifiés en parallèle (≈ 800 M poids), chacun lu
    // depuis le fichier, jamais les 1,6 Go d'experts bf16 d'un coup.
    let triples = (0..experts)
        .into_par_iter()
        .map(|expert| -> Result<_> {
            let mut rows = read_dense_f32_at(
                &sidecar.file,
                (gate_up_offset + expert * gate_up_stride) as u64,
                gate_up_stride,
                gate_up.dtype(),
                MTP_MOE_MARKER,
            )?;
            // Garde explicite : `split_off` paniquerait sur un expert tronqué.
            let half = inter * hidden;
            if rows.len() != 2 * half {
                return Err(InferError::Dimension(format!(
                    "expert MTP {expert} : {} valeurs gate_up, attendu {}",
                    rows.len(),
                    2 * half
                )));
            }
            let up_rows = rows.split_off(half);
            let gate = weight(Tensor::from_vec(vec![inter, hidden], rows)?)?;
            let up = weight(Tensor::from_vec(vec![inter, hidden], up_rows)?)?;
            let rows = read_dense_f32_at(
                &sidecar.file,
                (down_offset + expert * down_stride) as u64,
                down_stride,
                down.dtype(),
                down_key,
            )?;
            let down = weight(Tensor::from_vec(vec![hidden, inter], rows)?)?;
            Ok((gate, up, down))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut gates = Vec::with_capacity(experts);
    let mut ups = Vec::with_capacity(experts);
    let mut downs = Vec::with_capacity(experts);
    for (gate, up, down) in triples {
        gates.push(gate);
        ups.push(up);
        downs.push(down);
    }
    Ok((gates, ups, downs))
}

/// Unstacked experts `experts.{N}.{gate,up,down}_proj`, dense or affine
/// quantized with any group size. Each projection is dequantized to f32 and
/// requantized like the fused path, because the resident MoE stack only
/// serves affine u4 gs64 experts.
// ponytail: CPU requantization then `move_packed_to_metal_shared`, without the
// direct-to-Metal single copy of the fused path; port it if load time or the
// load-time footprint of these heads matters.
#[allow(
    clippy::type_complexity,
    reason = "gate/up/down triple consumed right away by split_experts"
)]
fn load_mtp_unstacked_experts(
    sidecar: &LazySidecar,
    resolve: &HashMap<String, String>,
    expected_hidden: usize,
    quant: MtpMoeQuant,
) -> Result<(Vec<LinearWeight>, Vec<LinearWeight>, Vec<LinearWeight>)> {
    // Experts are numbered 0..E: a gap makes the load below fail on the
    // missing index.
    let experts = resolve
        .keys()
        .filter_map(|key| {
            key.strip_prefix(MTP_MOE_UNSTACKED_PREFIX)?
                .strip_suffix(".gate_proj.weight")?
                .parse::<usize>()
                .ok()
        })
        .count();
    let projection = |expert: usize, name: &str| -> Result<(Vec<usize>, LinearWeight)> {
        let prefix = format!("{MTP_MOE_UNSTACKED_PREFIX}{expert}.{name}");
        let linear = load_mtp_linear(sidecar, resolve, &prefix, &MtpLoadContext::cpu())?;
        let dense = match linear.weight() {
            LinearWeight::Dense(tensor) => tensor.clone(),
            LinearWeight::AffineQuantized(weight) => weight.dequantize()?,
            _ => {
                return Err(InferError::Config(format!(
                    "MTP expert {prefix}: unsupported weight format"
                )))
            }
        };
        let shape = dense.shape().to_vec();
        let weight =
            match quant {
                MtpMoeQuant::Affine => LinearWeight::AffineQuantized(
                    AffineQuantizedTensor::quantize(&dense, MTP_QUANT_GROUP, 4)?,
                ),
                #[cfg(test)]
                MtpMoeQuant::Dense => LinearWeight::Dense(dense),
            };
        Ok((shape, weight))
    };
    let triples = (0..experts)
        .into_par_iter()
        .map(|expert| -> Result<_> {
            let (gate_shape, gate) = projection(expert, "gate_proj")?;
            let (up_shape, up) = projection(expert, "up_proj")?;
            let (down_shape, down) = projection(expert, "down_proj")?;
            Ok(([gate_shape, up_shape, down_shape], (gate, up, down)))
        })
        .collect::<Result<Vec<_>>>()?;
    let inter = triples
        .first()
        .and_then(|([gate, _, _], _)| gate.first().copied())
        .unwrap_or(0);
    let expected = [
        vec![inter, expected_hidden],
        vec![inter, expected_hidden],
        vec![expected_hidden, inter],
    ];
    let mut gates = Vec::with_capacity(experts);
    let mut ups = Vec::with_capacity(experts);
    let mut downs = Vec::with_capacity(experts);
    for (expert, (shapes, (gate, up, down))) in triples.into_iter().enumerate() {
        if inter == 0 || shapes != expected {
            return Err(InferError::Dimension(format!(
                "MTP expert {expert}: shapes {shapes:?}, expected {expected:?}"
            )));
        }
        gates.push(gate);
        ups.push(up);
        downs.push(down);
    }
    Ok((gates, ups, downs))
}

/// Une projection des experts dans le fichier : expert `e` à
/// `offset + e·stride`, matrice `[rows, cols]` de type `dtype`.
#[cfg(gpu_metal)]
struct ExpertSlices<'a> {
    offset: usize,
    stride: usize,
    rows: usize,
    cols: usize,
    dtype: Dtype,
    key: &'a str,
}

/// Quantifie des matrices en affine gs64 directement dans des
/// `MTLBuffer` partagés contigus, au format que `contiguous_metal_expert_stacks`
/// sert sans copie. Passer par des poids CPU puis `move_packed_to_metal_shared`
/// laissait ≈ 0,6 Go dans l'empreinte : malloc garde les blocs libérés.
#[cfg(gpu_metal)]
fn quantize_matrices_into_metal(
    metal: &crate::MetalExecutor,
    sidecar: &LazySidecar,
    slices: ExpertSlices<'_>,
    experts: usize,
    bits: usize,
) -> Result<Vec<LinearWeight>> {
    let ExpertSlices {
        offset,
        stride,
        rows,
        cols,
        dtype,
        key,
    } = slices;
    let (packed_cols, groups) =
        crate::quantization::affine_layout(rows, cols, MTP_QUANT_GROUP, bits)?;
    let packed_len = rows
        .checked_mul(packed_cols)
        .filter(|&len| len > 0)
        .ok_or_else(|| InferError::Shape(format!("codes MTP invalides pour {key}")))?;
    let affine_len = rows
        .checked_mul(groups)
        .filter(|&len| len > 0)
        .ok_or_else(|| InferError::Shape(format!("paramètres MTP invalides pour {key}")))?;
    let total = |len: usize| {
        len.checked_mul(experts)
            .ok_or_else(|| InferError::Shape(format!("experts MTP {key} trop grands")))
    };
    let matrix_bytes = rows
        .checked_mul(cols)
        .and_then(|len| len.checked_mul(dtype.bitsize() / 8))
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| {
            InferError::Dimension(format!("experts MTP {key} : dtype {dtype:?} non supporté"))
        })?;
    if matrix_bytes > stride {
        return Err(InferError::Dimension(format!(
            "experts MTP {key} : matrice [{rows}, {cols}] de {matrix_bytes} octets, stride de {stride}"
        )));
    }
    let source_end = experts
        .checked_sub(1)
        .and_then(|last| last.checked_mul(stride))
        .and_then(|last| last.checked_add(matrix_bytes))
        .ok_or_else(|| InferError::Shape(format!("plage MTP trop grande pour {key}")))?;
    crate::safetensor::check_file_range(&sidecar.file, offset as u64, source_end, key)?;
    let (packed, scales, biases) = metal.weight_buffers_affine_with(
        total(packed_len)?,
        total(affine_len)?,
        |packed, scales, biases| {
            packed
                .par_chunks_mut(packed_cols)
                .zip(scales.par_chunks_mut(groups))
                .zip(biases.par_chunks_mut(groups))
                .enumerate()
                .try_for_each_init(
                    || (vec![0.0_f32; groups], vec![0.0_f32; groups]),
                    |(scales_f32, biases_f32), (index, ((packed, scales), biases))| -> Result<()> {
                        let (expert, row) = (index / rows, index % rows);
                        let row_bytes = matrix_bytes / rows;
                        let data = read_dense_f32_at(
                            &sidecar.file,
                            (offset + expert * stride + row * row_bytes) as u64,
                            row_bytes,
                            dtype,
                            key,
                        )?;
                        crate::quantization::quantize_affine_into(
                            &data,
                            cols,
                            MTP_QUANT_GROUP,
                            bits,
                            packed,
                            scales_f32,
                            biases_f32,
                        )?;
                        for (out, value) in scales.iter_mut().zip(scales_f32) {
                            *out = crate::quantization::bf16_bits(*value);
                        }
                        for (out, value) in biases.iter_mut().zip(biases_f32) {
                            *out = crate::quantization::bf16_bits(*value);
                        }
                        Ok(())
                    },
                )
        },
    )?;
    (0..experts)
        .map(|expert| {
            AffineQuantizedTensor::new_metal_shared_bf16(
                &[rows, packed_cols],
                packed.clone(),
                expert * packed_len,
                packed_len,
                &[rows, groups],
                scales.clone(),
                expert * affine_len,
                affine_len,
                &[rows, groups],
                biases.clone(),
                expert * affine_len,
                affine_len,
                MTP_QUANT_GROUP,
                bits,
            )
            .map(LinearWeight::AffineQuantized)
        })
        .collect()
}

/// Seuls le header et le descripteur restent en mémoire ; chaque payload
/// est lu à son offset, directement dans son stockage final lorsque possible.
struct LazySidecar {
    file: std::fs::File,
    header: ShardHeader,
}

impl LazySidecar {
    fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path).map_err(|source| InferError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let header = read_shard_header(path)?;
        let file_len = file
            .metadata()
            .map_err(|source| InferError::Io {
                path: path.to_path_buf(),
                source,
            })?
            .len();
        // Même contrat que safetensors : payloads contigus, sans trous ni
        // chevauchements, et taille exacte jusqu'à la fin du fichier.
        let mut entries: Vec<_> = header.tensors.iter().collect();
        entries.sort_by_key(|(_, entry)| entry.data_offsets);
        let mut end = 0;
        for (name, entry) in entries {
            entry.payload_len(name)?;
            if entry.data_offsets[0] != end {
                return Err(InferError::Shape(format!(
                    "offsets sidecar MTP non contigus pour {name}"
                )));
            }
            end = entry.data_offsets[1];
        }
        if header.data_start.checked_add(end as u64) != Some(file_len) {
            return Err(InferError::Shape(
                "taille sidecar MTP incohérente".to_string(),
            ));
        }
        Ok(Self { file, header })
    }

    fn data_offset(&self, resolve: &HashMap<String, String>, norm_key: &str) -> Result<usize> {
        let view = st_view(self, resolve, norm_key)?;
        usize::try_from(view.offset()?)
            .map_err(|_| InferError::Shape("offset MTP trop grand".to_string()))
    }

    #[cfg(test)]
    fn read(&self, offset: usize, len: usize) -> Result<Vec<u8>> {
        let mut out = vec![0_u8; len];
        pread_exact(&self.file, &mut out, offset as u64)
            .map_err(|source| InferError::Config(format!("lecture tenseur MTP: {source}")))?;
        Ok(out)
    }
}

struct SidecarTensor<'a> {
    sidecar: &'a LazySidecar,
    entry: &'a ShardTensorEntry,
}

impl SidecarTensor<'_> {
    fn shape(&self) -> &[usize] {
        &self.entry.shape
    }
    fn dtype(&self) -> safetensors::Dtype {
        self.entry.dtype
    }
    fn len_bytes(&self) -> usize {
        self.entry.data_offsets[1] - self.entry.data_offsets[0]
    }
    fn offset(&self) -> Result<u64> {
        self.sidecar
            .header
            .data_start
            .checked_add(self.entry.data_offsets[0] as u64)
            .ok_or_else(|| InferError::Shape("offset MTP trop grand".to_string()))
    }
    fn dense(&self, name: &str) -> Result<Vec<f32>> {
        let len = self.entry.payload_len(name)?;
        read_dense_f32_at(&self.sidecar.file, self.offset()?, len, self.dtype(), name)
    }
    fn packed(&self, name: &str) -> Result<Vec<u32>> {
        let len = self.entry.payload_len(name)?;
        if self.dtype() != safetensors::Dtype::U32 {
            return Err(InferError::UnsupportedDtype {
                name: name.to_string(),
                dtype: self.dtype(),
            });
        }
        read_u32_at(&self.sidecar.file, self.offset()?, len, name)
    }
}

/// Concatène ligne à ligne deux matrices de même hauteur : `[n, a] ++ [n, b] -> [n, a+b]`.
pub(super) fn concat_rows(left: &Tensor, right: &Tensor) -> Result<Tensor> {
    let (rows, a) = left.as_matrix()?;
    let (rows_right, b) = right.as_matrix()?;
    if rows != rows_right {
        return Err(InferError::Dimension(format!(
            "concat_rows: {rows} lignes contre {rows_right}"
        )));
    }
    let mut out = Vec::with_capacity(rows * (a + b));
    for row in 0..rows {
        out.extend_from_slice(left.row_slice(row)?);
        out.extend_from_slice(right.row_slice(row)?);
    }
    Tensor::from_vec(vec![rows, a + b], out)
}

pub(super) fn concat_row_pair(left: &Tensor, right: &Tensor) -> Result<Tensor> {
    let left = left.as_row()?;
    let right = right.as_row()?;
    let mut out = Vec::with_capacity(left.len() + right.len());
    out.extend_from_slice(left);
    out.extend_from_slice(right);
    Tensor::row(out)
}

fn normalize_mtp_sidecar_key(key: &str) -> String {
    if let Some(rest) = key.strip_prefix("language_model.mtp.") {
        format!("mtp.{rest}")
    } else if key.starts_with("mtp.") {
        key.to_string()
    } else if is_bare_mtp_sidecar_key(key) {
        format!("mtp.{key}")
    } else {
        key.to_string()
    }
}

fn is_bare_mtp_sidecar_key(key: &str) -> bool {
    key.starts_with("fc.")
        || key.starts_with("layers.")
        || key.starts_with("pre_fc_norm_")
        || key.starts_with("norm.")
}

/// Résout une vue tensor par clé normalisée.
fn st_view<'a>(
    st: &'a LazySidecar,
    resolve: &HashMap<String, String>,
    norm_key: &str,
) -> Result<SidecarTensor<'a>> {
    let actual = resolve
        .get(norm_key)
        .ok_or_else(|| InferError::MissingWeight(norm_key.to_string()))?;
    let entry = st
        .header
        .tensors
        .get(actual)
        .ok_or_else(|| InferError::MissingWeight(norm_key.to_string()))?;
    entry.payload_len(norm_key)?;
    Ok(SidecarTensor { sidecar: st, entry })
}

/// Charge une norme `[dim]` selon la convention du sidecar.
fn load_mtp_norm(
    st: &LazySidecar,
    resolve: &HashMap<String, String>,
    key: &str,
    convention: MtpNormConvention,
) -> Result<Tensor> {
    let view = st_view(st, resolve, key)?;
    let data = view.dense(key)?;
    let tensor = Tensor::from_vec(view.shape().to_vec(), data)?;
    match convention {
        MtpNormConvention::MeanHeuristic => {
            if tensor.rank() == 1 && !tensor.is_empty() {
                let mean = tensor.data().iter().sum::<f32>() / tensor.len() as f32;
                if mean < 0.5 {
                    return Ok(tensor.map(|value| value + 1.0));
                }
            }
            Ok(tensor)
        }
        MtpNormConvention::UnitOffset | MtpNormConvention::AsStored => {
            if tensor.rank() != 1 || tensor.is_empty() {
                return Err(InferError::Dimension(format!(
                    "norme MTP {key} : forme {:?}, rang 1 attendu",
                    tensor.shape()
                )));
            }
            if tensor.data().iter().any(|value| !value.is_finite()) {
                return Err(InferError::Config(format!(
                    "norme MTP {key} : valeur non finie"
                )));
            }
            if convention == MtpNormConvention::AsStored {
                return Ok(tensor);
            }
            Ok(tensor.map(|value| value + 1.0))
        }
    }
}

/// Charge un Linear MTP : quantifié 4-bit gs64 si `.scales` présent, sinon dense bf16.
fn load_mtp_linear(
    st: &LazySidecar,
    resolve: &HashMap<String, String>,
    prefix: &str,
    _context: &MtpLoadContext<'_>,
) -> Result<Linear> {
    let weight = st_view(st, resolve, &format!("{prefix}.weight"))?;
    let scales_key = format!("{prefix}.scales");
    if resolve.contains_key(&scales_key) {
        // Quantifié affine 4-bit (.weight u32 packé, .scales/.biases bf16).
        let packed_shape = weight.shape().to_vec();
        let scales_view = st_view(st, resolve, &scales_key)?;
        let biases_key = format!("{prefix}.biases");
        let biases_view = st_view(st, resolve, &biases_key)?;
        let (_, group_size) = infer_mtp_affine_layout(
            &packed_shape,
            scales_view.shape(),
            Some(4),
            None,
            &scales_key,
        )?;
        #[cfg(gpu_metal)]
        if let Some(quant) = mtp_affine_from_file(
            &weight,
            &scales_view,
            &biases_view,
            group_size,
            4,
            _context,
            prefix,
        )? {
            return Linear::from_weight(LinearWeight::AffineQuantized(quant), None);
        }
        let packed = weight.packed(&format!("{prefix}.weight"))?;
        let scales = Tensor::from_vec(
            scales_view.shape().to_vec(),
            scales_view.dense(&scales_key)?,
        )?;
        let biases = Tensor::from_vec(
            biases_view.shape().to_vec(),
            biases_view.dense(&biases_key)?,
        )?;
        let quant =
            AffineQuantizedTensor::new(&packed_shape, packed, scales, biases, group_size, 4)?;
        Linear::from_weight(LinearWeight::AffineQuantized(quant), None)
    } else {
        load_mtp_dense_linear(&weight, _context, prefix)
    }
}

/// Le stockage reste f32 : bf16 natif changerait le kernel du chemin dense.
fn load_mtp_dense_linear(
    weight: &SidecarTensor<'_>,
    _context: &MtpLoadContext<'_>,
    prefix: &str,
) -> Result<Linear> {
    #[cfg(gpu_metal)]
    if crate::runtime_flags::single_copy_weights_enabled() {
        if let Some(metal) = _context.metal {
            if !matches!(weight.shape(), [rows, cols] if *rows > 0 && *cols > 0) {
                return Err(InferError::Shape(format!(
                    "matrice MTP invalide pour {prefix}"
                )));
            }
            let buffer = metal.weight_buffer_dense_f32_file(
                &weight.sidecar.file,
                weight.offset()?,
                weight.entry.payload_len(prefix)?,
                weight.dtype(),
                prefix,
            )?;
            return Linear::from_weight(
                LinearWeight::DenseShared(crate::linear::DenseSharedTensor::new(
                    weight.shape(),
                    buffer,
                )?),
                None,
            );
        }
    }
    Linear::new(
        Tensor::from_vec(weight.shape().to_vec(), weight.dense(prefix)?)?,
        None,
    )
}

/// Tête de draft MTP u4 gs64 tirée du lm_head bf16 du tronc, au chargement.
///
/// POURQUOI : sur une cible bf16, chaque draft relit le lm_head plein
/// vocabulaire (2,5 Go sur le 27B) ; en u4 il pèse 0,64 Go. La vérification
/// reste faite par le lm_head bf16 du tronc : la sortie greedy ne change pas,
/// seule l'acceptance des drafts peut bouger. `None` hors lm_head bf16 dense
/// sans biais. Scales et minimums arrondis en bf16 avant le calcul des codes,
/// comme les poids MLX que lisent les kernels u4.
#[cfg(gpu_metal)]
pub(super) fn quantize_draft_lm_head_u4(lm_head: &Linear) -> Result<Option<Linear>> {
    const GROUP: usize = 64;
    const BITS: usize = 4;
    const BLOCK_ROWS: usize = 256;
    let LinearWeight::DenseBf16(weight) = lm_head.weight() else {
        return Ok(None);
    };
    let &[rows, cols] = weight.shape() else {
        return Ok(None);
    };
    if lm_head.bias().is_some() || cols % GROUP != 0 {
        return Ok(None);
    }
    let packed_cols = cols * BITS / 32;
    let groups = cols / GROUP;
    let data = weight.data();
    let mut packed = vec![0_u32; rows * packed_cols];
    let mut scales = vec![0_u16; rows * groups];
    let mut biases = vec![0_u16; rows * groups];
    packed
        .par_chunks_mut(BLOCK_ROWS * packed_cols)
        .zip(scales.par_chunks_mut(BLOCK_ROWS * groups))
        .zip(biases.par_chunks_mut(BLOCK_ROWS * groups))
        .enumerate()
        .try_for_each(|(block, ((packed, scales), biases))| -> Result<()> {
            let start = block * BLOCK_ROWS * cols;
            let len = packed.len() / packed_cols * cols;
            let values = data[start..start + len]
                .iter()
                .map(|&bits| f32::from_bits(u32::from(bits) << 16))
                .collect::<Vec<_>>();
            crate::quantization::quantize_affine_bitstream_bf16(
                &values, cols, GROUP, BITS, packed, scales, biases,
            )
            .map(|_| ())
        })?;
    let to_f32 = |bits: Vec<u16>| -> Result<Tensor> {
        Tensor::from_vec(
            vec![rows, groups],
            bits.into_iter()
                .map(|bits| f32::from_bits(u32::from(bits) << 16))
                .collect(),
        )
    };
    let quantized = AffineQuantizedTensor::new(
        &[rows, packed_cols],
        packed,
        to_f32(scales)?,
        to_f32(biases)?,
        GROUP,
        BITS,
    )?;
    Linear::new_quantized(quantized, None).map(Some)
}

pub(super) fn load_mtp_draft_lm_head(
    path: impl AsRef<Path>,
    expected_in_dim: usize,
    _context: &MtpLoadContext<'_>,
) -> Result<Linear> {
    let st = LazySidecar::open(path.as_ref())?;
    let resolve: HashMap<String, String> = st
        .header
        .tensors
        .keys()
        .map(|name| (normalize_mtp_draft_lm_head_key(name), name.to_string()))
        .collect();
    let head = load_mtp_draft_linear(&st, &resolve, "lm_head", expected_in_dim, _context)?;
    let shape = head.weight().shape();
    if shape.len() != 2 || shape[1] != expected_in_dim {
        return Err(InferError::Dimension(format!(
            "draft lm_head MTP input={}, attendu {expected_in_dim}",
            shape.get(1).copied().unwrap_or(0)
        )));
    }
    Ok(head)
}

fn normalize_mtp_draft_lm_head_key(key: &str) -> String {
    for prefix in [
        "language_model._mtplx_draft_lm_head.",
        "model._mtplx_draft_lm_head.",
        "_mtplx_draft_lm_head.",
        "language_model.lm_head.",
        "model.lm_head.",
        "lm_head.",
    ] {
        if let Some(rest) = key.strip_prefix(prefix) {
            return format!("lm_head.{rest}");
        }
    }
    if matches!(key, "weight" | "scales" | "biases") {
        format!("lm_head.{key}")
    } else {
        key.to_string()
    }
}

fn load_mtp_draft_linear(
    st: &LazySidecar,
    resolve: &HashMap<String, String>,
    prefix: &str,
    expected_in_dim: usize,
    _context: &MtpLoadContext<'_>,
) -> Result<Linear> {
    let weight = st_view(st, resolve, &format!("{prefix}.weight"))?;
    let scales_key = format!("{prefix}.scales");
    if resolve.contains_key(&scales_key) {
        let packed_shape = weight.shape().to_vec();
        let scales_view = st_view(st, resolve, &scales_key)?;
        let biases_key = format!("{prefix}.biases");
        let biases_view = st_view(st, resolve, &biases_key)?;
        let (bits, group_size) = infer_mtp_affine_layout(
            &packed_shape,
            scales_view.shape(),
            None,
            Some(expected_in_dim),
            &scales_key,
        )?;
        #[cfg(gpu_metal)]
        if let Some(quant) = mtp_affine_from_file(
            &weight,
            &scales_view,
            &biases_view,
            group_size,
            bits,
            _context,
            prefix,
        )? {
            return Linear::from_weight(LinearWeight::AffineQuantized(quant), None);
        }
        let packed = weight.packed(&format!("{prefix}.weight"))?;
        let scales = Tensor::from_vec(
            scales_view.shape().to_vec(),
            scales_view.dense(&scales_key)?,
        )?;
        let biases = Tensor::from_vec(
            biases_view.shape().to_vec(),
            biases_view.dense(&biases_key)?,
        )?;
        let quant =
            AffineQuantizedTensor::new(&packed_shape, packed, scales, biases, group_size, bits)?;
        Linear::from_weight(LinearWeight::AffineQuantized(quant), None)
    } else {
        load_mtp_dense_linear(&weight, _context, prefix)
    }
}

#[cfg(gpu_metal)]
fn mtp_affine_from_file(
    weight: &SidecarTensor<'_>,
    scales: &SidecarTensor<'_>,
    biases: &SidecarTensor<'_>,
    group_size: usize,
    bits: usize,
    context: &MtpLoadContext<'_>,
    prefix: &str,
) -> Result<Option<AffineQuantizedTensor>> {
    if !crate::runtime_flags::single_copy_weights_enabled() {
        return Ok(None);
    }
    let Some(metal) = context.metal else {
        return Ok(None);
    };
    if weight.dtype() != Dtype::U32 {
        return Err(InferError::UnsupportedDtype {
            name: format!("{prefix}.weight"),
            dtype: weight.dtype(),
        });
    }
    let packed_len = weight.entry.payload_len(prefix)? / 4;
    let packed = metal.weight_buffer_from_u32_file(
        &weight.sidecar.header.path,
        weight.offset()?,
        weight.len_bytes(),
    )?;
    if scales.dtype() != Dtype::BF16 || biases.dtype() != Dtype::BF16 {
        return Ok(Some(AffineQuantizedTensor::new_metal_shared(
            weight.shape(),
            packed,
            0,
            packed_len,
            Tensor::from_vec(scales.shape().to_vec(), scales.dense(prefix)?)?,
            Tensor::from_vec(biases.shape().to_vec(), biases.dense(prefix)?)?,
            group_size,
            bits,
        )?));
    }
    let scales_len = scales.entry.payload_len(prefix)? / 2;
    let biases_len = biases.entry.payload_len(prefix)? / 2;
    Ok(Some(AffineQuantizedTensor::new_metal_shared_bf16(
        weight.shape(),
        packed,
        0,
        packed_len,
        scales.shape(),
        metal.weight_buffer_from_bf16_file(
            &scales.sidecar.header.path,
            scales.offset()?,
            scales.len_bytes(),
        )?,
        0,
        scales_len,
        biases.shape(),
        metal.weight_buffer_from_bf16_file(
            &biases.sidecar.header.path,
            biases.offset()?,
            biases.len_bytes(),
        )?,
        0,
        biases_len,
        group_size,
        bits,
    )?))
}

fn infer_mtp_affine_layout(
    packed_shape: &[usize],
    scales_shape: &[usize],
    fixed_bits: Option<usize>,
    expected_cols: Option<usize>,
    key: &str,
) -> Result<(usize, usize)> {
    let &[rows, packed_cols] = packed_shape else {
        return Err(InferError::Dimension(format!(
            "MTP {key} poids quantifié attendu rang 2, reçu {packed_shape:?}"
        )));
    };
    let &[scale_rows, groups] = scales_shape else {
        return Err(InferError::Dimension(format!(
            "MTP {key} scales attendues rang 2, reçu {scales_shape:?}"
        )));
    };
    if scale_rows != rows {
        return Err(InferError::Dimension(format!(
            "MTP {key} scales rows={scale_rows}, poids rows={rows}"
        )));
    }
    if groups == 0 {
        return Err(InferError::Shape(format!("MTP {key} scales sans groupe")));
    }
    let packed_bits = packed_cols
        .checked_mul(32)
        .ok_or_else(|| InferError::Shape(format!("MTP {key} poids trop large")))?;
    let bits = match (fixed_bits, expected_cols) {
        (Some(bits), _) => bits,
        (None, Some(cols)) if cols > 0 && packed_bits % cols == 0 => packed_bits / cols,
        (None, Some(cols)) => {
            return Err(InferError::Dimension(format!(
                "MTP {key} packed_bits={packed_bits} non divisible par input={cols}"
            )))
        }
        (None, None) => {
            return Err(InferError::Config(format!(
                "MTP {key} bits ou input attendu requis"
            )))
        }
    };
    if bits == 0 || bits > 16 {
        return Err(InferError::Config(format!(
            "MTP {key} bits inférés invalides: {bits}"
        )));
    }
    let cols = match expected_cols {
        Some(cols) => cols,
        None if packed_bits % bits == 0 => packed_bits / bits,
        None => {
            return Err(InferError::Shape(format!(
                "MTP {key} packed_cols={packed_cols} incompatible avec bits={bits}"
            )))
        }
    };
    if cols == 0 || cols % groups != 0 {
        return Err(InferError::Dimension(format!(
            "MTP {key} cols={cols} incompatibles avec groups={groups}"
        )));
    }
    Ok((bits, cols / groups))
}

/// Fixtures de `quantize_draft_lm_head_u4` : lm_head bf16 partagé Metal (le seul
/// usage du Metal est le stockage ; la quantification est calculée sur CPU).
#[cfg(all(test, gpu_metal))]
mod draft_head_u4_tests {
    use super::quantize_draft_lm_head_u4;
    use crate::{DenseBf16Tensor, Linear, LinearWeight, Tensor};

    fn bf16_head(rows: usize, cols: usize, bias: bool) -> Option<(Linear, Vec<f32>)> {
        let device = metal::Device::system_default()?;
        let bits: Vec<u16> = (0..rows * cols)
            .map(|i| {
                let x = i as f32;
                let v = ((x * 0.37).sin() * 3.0 + (x * 0.011).cos())
                    * if i % 7 == 0 { 0.01 } else { 1.0 };
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let buffer = device.new_buffer_with_data(
            bits.as_ptr().cast(),
            (bits.len() * 2) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        let weight = DenseBf16Tensor::new(&[rows, cols], buffer).expect("invariant: forme valide");
        let bias =
            bias.then(|| Tensor::from_vec(vec![rows], vec![0.0; rows]).expect("invariant: biais"));
        let values = bits
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();
        Some((
            Linear::from_weight(LinearWeight::DenseBf16(weight), bias).expect("invariant: linear"),
            values,
        ))
    }

    /// 300 lignes : deux blocs de 256 lignes, dont un partiel ; le résultat doit
    /// être celui d'une quantification en une passe, bit à bit.
    #[test]
    fn draft_head_u4_matches_reference_quantizer() {
        let (rows, cols) = (300, 128);
        let Some((head, values)) = bf16_head(rows, cols, false) else {
            return;
        };
        let draft = quantize_draft_lm_head_u4(&head)
            .expect("invariant: quantification valide")
            .expect("invariant: tête quantifiable");
        let LinearWeight::AffineQuantized(got) = draft.weight() else {
            panic!("tête u4 affine attendue");
        };
        let groups = cols / 64;
        let mut packed = vec![0_u32; rows * cols * 4 / 32];
        let mut scales = vec![0_u16; rows * groups];
        let mut biases = vec![0_u16; rows * groups];
        crate::quantization::quantize_affine_bitstream_bf16(
            &values,
            cols,
            64,
            4,
            &mut packed,
            &mut scales,
            &mut biases,
        )
        .expect("invariant: référence valide");
        let bf16 = |bits: &[u16]| {
            bits.iter()
                .map(|&b| f32::from_bits(u32::from(b) << 16))
                .collect::<Vec<_>>()
        };
        assert_eq!(got.packed_data(), packed.as_slice());
        assert_eq!(got.scales_f32().as_ref(), bf16(&scales).as_slice());
        assert_eq!(got.biases_f32().as_ref(), bf16(&biases).as_slice());
        // Aller-retour : erreur bornée par le demi-pas de la scale bf16.
        let restored = got
            .dequantize()
            .expect("invariant: déquantification valide");
        for (idx, (&w, &r)) in values.iter().zip(restored.data()).enumerate() {
            let scale = f32::from_bits(u32::from(scales[idx / 64]) << 16);
            assert!(
                (w - r).abs() <= scale * 0.5 + scale * 1.0e-2 + 1.0e-6,
                "idx={idx} w={w} r={r}"
            );
        }
    }

    /// Hors contrat (cols non multiple de 64, biais, poids non bf16) : la tête
    /// du tronc reste utilisée, sans erreur.
    #[test]
    fn draft_head_u4_declines_outside_contract() {
        // 96 colonnes : 96 * 4 % 32 == 0 mais 96 % 64 != 0.
        if let Some((head, _)) = bf16_head(4, 96, false) {
            assert!(quantize_draft_lm_head_u4(&head)
                .expect("invariant: pas d'erreur")
                .is_none());
        }
        if let Some((head, _)) = bf16_head(4, 128, true) {
            assert!(quantize_draft_lm_head_u4(&head)
                .expect("invariant: pas d'erreur")
                .is_none());
        }
        let dense = Linear::new(
            Tensor::from_vec(vec![2, 64], vec![0.5; 128]).expect("invariant: poids"),
            None,
        )
        .expect("invariant: linear");
        assert!(quantize_draft_lm_head_u4(&dense)
            .expect("invariant: pas d'erreur")
            .is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::{concat_rows, infer_mtp_affine_layout, normalize_mtp_sidecar_key};
    use crate::tensor::Tensor;

    #[test]
    fn concat_rows_interleaves_each_row() {
        let left = Tensor::from_vec(vec![2, 2], vec![1.0, 2.0, 5.0, 6.0])
            .expect("invariant: forme valide");
        let right = Tensor::from_vec(vec![2, 1], vec![3.0, 7.0]).expect("invariant: forme valide");
        let out = concat_rows(&left, &right).expect("invariant: hauteurs égales");
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.data(), &[1.0, 2.0, 3.0, 5.0, 6.0, 7.0]);
        let short = Tensor::from_vec(vec![1, 1], vec![0.0]).expect("invariant: forme valide");
        assert!(concat_rows(&left, &short).is_err());
    }

    #[test]
    fn normalizes_bare_quantized_fc_sidecar_keys() {
        // Sidecar mlx-community/*-MTP-4bit : `fc` quantifié (weight + scales + biases).
        for key in ["fc.weight", "fc.scales", "fc.biases"] {
            assert_eq!(normalize_mtp_sidecar_key(key), format!("mtp.{key}"));
        }
        assert_eq!(normalize_mtp_sidecar_key("mtp.fc.weight"), "mtp.fc.weight");
        assert_eq!(
            normalize_mtp_sidecar_key("lm_head.weight"),
            "lm_head.weight"
        );
    }

    #[test]
    fn infer_mtp_affine_group_size_accepts_gs32_and_gs64() {
        let (_, gs32) = infer_mtp_affine_layout(&[12_288, 640], &[12_288, 160], Some(4), None, "q")
            .expect("invariant: gs32 MTPLX valide");
        let (_, gs64) = infer_mtp_affine_layout(&[12_288, 640], &[12_288, 80], Some(4), None, "q")
            .expect("invariant: gs64 OptiQ valide");
        assert_eq!(gs32, 32);
        assert_eq!(gs64, 64);
    }

    #[test]
    fn infer_mtp_affine_layout_accepts_q3_draft_head() {
        let (bits, group_size) =
            infer_mtp_affine_layout(&[152_064, 480], &[152_064, 80], None, Some(5120), "head")
                .expect("invariant: q3 gs64 draft head valide");
        assert_eq!(bits, 3);
        assert_eq!(group_size, 64);
    }

    mod moe_head {
        use super::super::{MtpHead, MtpLoadContext, MtpMoeQuant};
        use crate::decoder::CausalDecoderConfig;
        use crate::{AffineQuantizedTensor, FeedForward, InferError, LinearWeight, Tensor};
        use safetensors::{tensor::TensorView, Dtype};

        const H: usize = 64;
        const I: usize = 64;
        const E: usize = 4;

        type Raw = (Vec<usize>, Vec<u8>);

        /// Tenseur f32 sérialisable : valeurs `f(index)`.
        fn tensor(shape: &[usize], f: impl Fn(usize) -> f32) -> Raw {
            let len = shape.iter().product::<usize>();
            let bytes = (0..len).flat_map(|i| f(i).to_le_bytes()).collect();
            (shape.to_vec(), bytes)
        }

        fn ramp(i: usize) -> f32 {
            (i % H) as f32 * 1e-3
        }

        /// Tête MoE synthétique au format transformers : gate de l'expert `e`
        /// = `1 + e`, up = `-(1 + e)`, plus une rampe par colonne pour que les
        /// groupes restent quantifiables.
        fn moe_tensors() -> Vec<(String, Raw)> {
            let mut out: Vec<(String, Raw)> = vec![
                ("mtp.fc.weight".into(), tensor(&[H, 2 * H], ramp)),
                (
                    "mtp.pre_fc_norm_embedding.weight".into(),
                    tensor(&[H], |_| 0.25),
                ),
                (
                    "mtp.pre_fc_norm_hidden.weight".into(),
                    tensor(&[H], |_| 0.5),
                ),
                ("mtp.norm.weight".into(), tensor(&[H], |_| 1.875)),
                (
                    "mtp.layers.0.input_layernorm.weight".into(),
                    tensor(&[H], |_| 0.0),
                ),
                (
                    "mtp.layers.0.post_attention_layernorm.weight".into(),
                    tensor(&[H], |_| 0.75),
                ),
                (
                    "mtp.layers.0.self_attn.q_norm.weight".into(),
                    tensor(&[16], |_| 0.625),
                ),
                (
                    "mtp.layers.0.self_attn.k_norm.weight".into(),
                    tensor(&[16], |_| 0.625),
                ),
                ("mtp.layers.0.mlp.gate.weight".into(), tensor(&[E, H], ramp)),
                (
                    "mtp.layers.0.mlp.shared_expert_gate.weight".into(),
                    tensor(&[1, H], ramp),
                ),
                (
                    "mtp.layers.0.mlp.experts.gate_up_proj".into(),
                    tensor(&[E, 2 * I, H], |i| {
                        let expert = i / (2 * I * H);
                        let row = (i / H) % (2 * I);
                        let sign = if row < I { 1.0 } else { -1.0 };
                        sign * (1 + expert) as f32 + ramp(i)
                    }),
                ),
                (
                    "mtp.layers.0.mlp.experts.down_proj".into(),
                    tensor(&[E, H, I], |i| (i / (H * I)) as f32 + ramp(i)),
                ),
                (
                    "mtp.layers.0.mlp.shared_expert.down_proj.weight".into(),
                    tensor(&[H, I], ramp),
                ),
            ];
            // 4 têtes Q à porte (4 × 16 × 2 = 128 sorties), 4 têtes KV de 16.
            out.push((
                "mtp.layers.0.self_attn.q_proj.weight".into(),
                tensor(&[2 * H, H], ramp),
            ));
            for name in ["k_proj", "v_proj"] {
                out.push((
                    format!("mtp.layers.0.self_attn.{name}.weight"),
                    tensor(&[H, H], ramp),
                ));
            }
            out.push((
                "mtp.layers.0.self_attn.o_proj.weight".into(),
                tensor(&[H, H], ramp),
            ));
            for name in ["gate_proj", "up_proj"] {
                out.push((
                    format!("mtp.layers.0.mlp.shared_expert.{name}.weight"),
                    tensor(&[I, H], ramp),
                ));
            }
            out
        }

        fn load(tensors: &[(String, Raw)], quant: MtpMoeQuant) -> crate::Result<MtpHead> {
            load_with_head_dim(tensors, quant, Some(16))
        }

        fn load_with_head_dim(
            tensors: &[(String, Raw)],
            quant: MtpMoeQuant,
            head_dim: Option<usize>,
        ) -> crate::Result<MtpHead> {
            load_in(tensors, quant, head_dim, &MtpLoadContext::cpu())
        }

        /// Tenseur typé d'un sidecar de test.
        type Typed = (String, Dtype, Vec<usize>, Vec<u8>);

        fn f32_typed(tensors: &[(String, Raw)]) -> Vec<Typed> {
            tensors
                .iter()
                .map(|(name, (shape, bytes))| {
                    (name.clone(), Dtype::F32, shape.clone(), bytes.clone())
                })
                .collect()
        }

        fn write_sidecar(tensors: &[Typed]) -> tempfile::NamedTempFile {
            let views = tensors
                .iter()
                .map(|(name, dtype, shape, bytes)| {
                    TensorView::new(*dtype, shape.clone(), bytes).map(|view| (name.clone(), view))
                })
                .collect::<Result<Vec<_>, _>>()
                .expect("invariant: vues safetensors valides");
            let buffer = safetensors::serialize(views, None).expect("invariant: sérialisation");
            let tmp = tempfile::NamedTempFile::new().expect("invariant: fichier temporaire");
            std::fs::write(tmp.path(), buffer).expect("invariant: écriture sidecar");
            tmp
        }

        fn moe_config(head_dim: Option<usize>, experts: usize) -> CausalDecoderConfig {
            CausalDecoderConfig {
                attn_output_gate: true,
                head_dim,
                num_attention_heads: 4,
                num_key_value_heads: 4,
                num_experts: Some(experts),
                num_experts_per_tok: 2,
                ..CausalDecoderConfig::default()
            }
        }

        fn load_in(
            tensors: &[(String, Raw)],
            quant: MtpMoeQuant,
            head_dim: Option<usize>,
            context: &MtpLoadContext<'_>,
        ) -> crate::Result<MtpHead> {
            let tmp = write_sidecar(&f32_typed(tensors));
            MtpHead::from_sidecar_with(tmp.path(), &moe_config(head_dim, E), H, context, quant)
        }

        fn first(weight: &LinearWeight) -> Option<f32> {
            match weight {
                LinearWeight::Dense(tensor) => tensor.data().first().copied(),
                #[cfg(gpu_metal)]
                LinearWeight::DenseBf16(tensor) => tensor.row(0).ok()?.first().copied(),
                #[cfg(gpu_metal)]
                LinearWeight::DenseShared(tensor) => tensor.data().first().copied(),
                LinearWeight::AffineQuantized(_) | LinearWeight::MicroScaled(_) => None,
            }
        }

        #[test]
        fn fused_experts_split_gate_first_and_norms_get_unit_offset() {
            let head = load(&moe_tensors(), MtpMoeQuant::Dense).expect("invariant: tête MoE");
            let FeedForward::Moe(moe) = &head.layer.mlp else {
                panic!("MLP MoE attendue");
            };
            let (_, experts, top_k) = moe.routed_parts_for_test();
            assert_eq!((experts.len(), top_k), (E, 2));
            for (expert, mlp) in experts.iter().enumerate() {
                let (gate, up, down) = mlp.projections();
                let base = (1 + expert) as f32;
                assert_eq!(first(gate.weight()), Some(base), "gate = première moitié");
                assert_eq!(first(up.weight()), Some(-base), "up = seconde moitié");
                assert_eq!(down.weight().shape(), &[H, I]);
                assert_eq!(first(down.weight()), Some(expert as f32));
            }
            // Convention officielle : `1 + weight` partout, même au-delà de 0,5.
            assert_eq!(head.pre_fc_norm_embedding.data()[0], 1.25);
            assert_eq!(head.pre_fc_norm_hidden.data()[0], 1.5);
            assert_eq!(head.layer.input_norm.data()[0], 1.0);
            assert_eq!(head.layer.post_attention_norm.data()[0], 1.75);
            assert_eq!(head.norm.data()[0], 2.875);
            let q_norm = head.layer.attention.q_norm.as_ref().map(|n| n.data()[0]);
            assert_eq!(q_norm, Some(1.625));
        }

        /// Tête dense : la tête MoE sans ses experts, MLP dense à la place.
        fn dense_tensors(prefix: &str) -> Vec<(String, Raw)> {
            let mut out: Vec<(String, Raw)> = moe_tensors()
                .into_iter()
                .filter(|(name, _)| !name.contains(".mlp."))
                .collect();
            for name in ["gate_proj", "up_proj"] {
                out.push((
                    format!("mtp.layers.0.mlp.{name}.weight"),
                    tensor(&[I, H], ramp),
                ));
            }
            out.push((
                "mtp.layers.0.mlp.down_proj.weight".into(),
                tensor(&[H, I], ramp),
            ));
            out.into_iter()
                .map(|(name, raw)| (name.replacen("mtp.", prefix, 1), raw))
                .collect()
        }

        fn dense_config() -> CausalDecoderConfig {
            CausalDecoderConfig {
                num_experts: None,
                ..moe_config(Some(16), E)
            }
        }

        fn load_dense_at(path: &std::path::Path, hf_norm_offset: bool) -> crate::Result<MtpHead> {
            MtpHead::from_sidecar_with_norms(
                path,
                &dense_config(),
                H,
                &MtpLoadContext::cpu(),
                MtpMoeQuant::Dense,
                hf_norm_offset,
            )
        }

        /// Les 7 normes : embedding, hidden, entrée, post-attention, q, k, finale.
        fn norms(head: &MtpHead) -> [f32; 7] {
            let first = |t: Option<&Tensor>| t.map_or(f32::NAN, |t| t.data()[0]);
            [
                head.pre_fc_norm_embedding.data()[0],
                head.pre_fc_norm_hidden.data()[0],
                head.layer.input_norm.data()[0],
                head.layer.post_attention_norm.data()[0],
                first(head.layer.attention.q_norm.as_ref()),
                first(head.layer.attention.k_norm.as_ref()),
                head.norm.data()[0],
            ]
        }

        /// Fixture stockée centrée sur zéro, avec `1 + weight` puis par la moyenne.
        const UNIT_OFFSET: [f32; 7] = [1.25, 1.5, 1.0, 1.75, 1.625, 1.625, 2.875];
        const MEAN_HEURISTIC: [f32; 7] = [1.25, 0.5, 1.0, 0.75, 0.625, 0.625, 1.875];

        #[test]
        fn sidecars_keep_mean_heuristic_whatever_the_prefix() {
            // OptiQ : clés `mtp.*`, normes déjà décalées à 1,0 → restent à 1,0.
            for prefix in ["mtp.", "language_model.mtp.", ""] {
                let tensors: Vec<_> = dense_tensors(prefix)
                    .into_iter()
                    .map(|(name, raw)| {
                        let shape = raw.0.clone();
                        if name.contains("norm") {
                            (name, tensor(&shape, |_| 1.0))
                        } else {
                            (name, raw)
                        }
                    })
                    .collect();
                let tmp = write_sidecar(&f32_typed(&tensors));
                let head = load_dense_at(tmp.path(), false).expect("invariant: tête dense");
                assert_eq!(norms(&head), [1.0; 7], "préfixe `{prefix}`");
                let tmp = write_sidecar(&f32_typed(&dense_tensors(prefix)));
                let head = load_dense_at(tmp.path(), false).expect("invariant: tête dense");
                assert_eq!(norms(&head), MEAN_HEURISTIC, "préfixe `{prefix}`");
            }
        }

        #[test]
        fn sidecar_with_lm_head_beside_raw_index_keeps_mean_heuristic() {
            // Clés MTP + `lm_head.weight` à côté d'un index transformers brut :
            // seul l'appelant décide, le fichier voisin n'est plus lu.
            let dir = tempfile::tempdir().expect("invariant: répertoire temporaire");
            let mut tensors = dense_tensors("mtp.");
            tensors.push(("lm_head.weight".into(), tensor(&[4, H], ramp)));
            let path = dir.path().join("mtp.safetensors");
            let tmp = write_sidecar(&f32_typed(&tensors));
            std::fs::copy(tmp.path(), &path).expect("invariant: copie");
            let conv = "model.language_model.layers.0.linear_attn.conv1d.weight";
            std::fs::write(
                dir.path().join("model.safetensors.index.json"),
                serde_json::json!({ "weight_map": { conv: "model-00001-of-00002.safetensors" } })
                    .to_string(),
            )
            .expect("invariant: index");
            assert_eq!(
                norms(&load_dense_at(&path, false).expect("tête")),
                MEAN_HEURISTIC
            );
        }

        #[test]
        fn embedded_head_of_raw_trunk_gets_unit_offset_on_all_norms() {
            let tmp = write_sidecar(&f32_typed(&dense_tensors("mtp.")));
            assert_eq!(
                norms(&load_dense_at(tmp.path(), true).expect("tête")),
                UNIT_OFFSET
            );
        }

        #[test]
        fn head_dim_is_inferred_from_q_proj_without_override() {
            // `CausalDecoderConfig::head_dim` facultatif : déduit de q_proj
            // (128 sorties, 4 têtes à porte → 16), comme l'attention du tronc.
            let head = load_with_head_dim(&moe_tensors(), MtpMoeQuant::Dense, None)
                .expect("invariant: head_dim déductible");
            let q_norm = head.layer.attention.q_norm.as_ref().map(Tensor::len);
            assert_eq!(q_norm, Some(16));
        }

        /// MTPLX layout: the fused expert tensors split into per-expert
        /// `experts.{N}.{gate,up,down}_proj`, dense or affine u4 at
        /// `group_size` (the 35B-A3B MTPLX head ships gs32).
        fn unstacked_tensors(group_size: Option<usize>) -> Vec<Typed> {
            let f32s = |bytes: &[u8]| -> Vec<f32> {
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect()
            };
            let mut out = Vec::new();
            let mut push = |prefix: String, shape: Vec<usize>, values: Vec<f32>| {
                let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect();
                let Some(group_size) = group_size else {
                    out.push((
                        format!("{prefix}.weight"),
                        Dtype::F32,
                        shape,
                        bytes(&values),
                    ));
                    return;
                };
                let dense = Tensor::from_vec(shape.clone(), values).expect("invariant: shape");
                let q = AffineQuantizedTensor::quantize(&dense, group_size, 4)
                    .expect("invariant: quantizable");
                let groups = shape[1] / group_size;
                let packed = q
                    .packed_data()
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect();
                out.push((
                    format!("{prefix}.weight"),
                    Dtype::U32,
                    vec![shape[0], shape[1] / 8],
                    packed,
                ));
                for (name, values) in [("scales", q.scales_f32()), ("biases", q.biases_f32())] {
                    out.push((
                        format!("{prefix}.{name}"),
                        Dtype::F32,
                        vec![shape[0], groups],
                        bytes(&values),
                    ));
                }
            };
            let mut rest = Vec::new();
            for (name, (shape, raw)) in moe_tensors() {
                let values = f32s(&raw);
                let per_expert = values.len() / E;
                match name.as_str() {
                    "mtp.layers.0.mlp.experts.gate_up_proj" => {
                        for (e, chunk) in values.chunks(per_expert).enumerate() {
                            let (gate, up) = chunk.split_at(I * H);
                            push(
                                format!("mtp.layers.0.mlp.experts.{e}.gate_proj"),
                                vec![I, H],
                                gate.to_vec(),
                            );
                            push(
                                format!("mtp.layers.0.mlp.experts.{e}.up_proj"),
                                vec![I, H],
                                up.to_vec(),
                            );
                        }
                    }
                    "mtp.layers.0.mlp.experts.down_proj" => {
                        for (e, chunk) in values.chunks(per_expert).enumerate() {
                            push(
                                format!("mtp.layers.0.mlp.experts.{e}.down_proj"),
                                shape[1..].to_vec(),
                                chunk.to_vec(),
                            );
                        }
                    }
                    _ => rest.push((name, (shape, raw))),
                }
            }
            out.extend(f32_typed(&rest));
            out
        }

        fn expert_weights(head: &MtpHead) -> Vec<[LinearWeight; 3]> {
            let FeedForward::Moe(moe) = &head.layer.mlp else {
                panic!("MLP MoE attendue");
            };
            let (_, experts, _) = moe.routed_parts_for_test();
            experts
                .iter()
                .map(|mlp| {
                    let (gate, up, down) = mlp.projections();
                    [
                        gate.weight().clone(),
                        up.weight().clone(),
                        down.weight().clone(),
                    ]
                })
                .collect()
        }

        fn dense_data(weight: &LinearWeight) -> Vec<f32> {
            match weight {
                LinearWeight::Dense(tensor) => tensor.data().to_vec(),
                LinearWeight::AffineQuantized(q) => q
                    .dequantize()
                    .expect("invariant: dequantizable")
                    .data()
                    .to_vec(),
                _ => panic!("dense or affine expert expected"),
            }
        }

        #[test]
        fn unstacked_experts_match_fused_experts() {
            let load_typed = |tensors: &[Typed], quant| {
                let tmp = write_sidecar(tensors);
                MtpHead::from_sidecar_with(
                    tmp.path(),
                    &moe_config(Some(16), E),
                    H,
                    &MtpLoadContext::cpu(),
                    quant,
                )
                .expect("invariant: MoE head")
            };
            // Dense per-expert tensors: bit-identical to the fused split.
            let fused = expert_weights(&load(&moe_tensors(), MtpMoeQuant::Dense).expect("head"));
            let unstacked =
                expert_weights(&load_typed(&unstacked_tensors(None), MtpMoeQuant::Dense));
            assert_eq!(unstacked.len(), E);
            for (a, b) in fused.iter().zip(&unstacked) {
                for (a, b) in a.iter().zip(b) {
                    assert_eq!(dense_data(a), dense_data(b));
                }
            }
            // Affine u4 gs32 experts: dequantized exactly in the Dense
            // oracle, requantized to the resident u4 gs64 format otherwise.
            let gs32 = unstacked_tensors(Some(32));
            let dequantized = expert_weights(&load_typed(&gs32, MtpMoeQuant::Dense));
            let requantized = expert_weights(&load_typed(&gs32, MtpMoeQuant::Affine));
            for ((f, d), r) in fused.iter().zip(&dequantized).zip(&requantized) {
                for ((f, d), r) in f.iter().zip(d).zip(r) {
                    let LinearWeight::AffineQuantized(q) = r else {
                        panic!("affine expert expected");
                    };
                    assert_eq!((q.group_size(), q.bits()), (64, 4));
                    let shape = f.shape().to_vec();
                    let tensor = Tensor::from_vec(shape, dense_data(f)).expect("shape");
                    let reference = AffineQuantizedTensor::quantize(&tensor, 32, 4)
                        .expect("quantizable")
                        .dequantize()
                        .expect("dequantizable");
                    assert_eq!(dense_data(d), reference.data());
                    let requantized = AffineQuantizedTensor::quantize(&reference, 64, 4)
                        .expect("quantizable")
                        .dequantize()
                        .expect("dequantizable");
                    assert_eq!(dense_data(r), requantized.data());
                }
            }
            // MLX export: norms already carry `1 + weight`.
            let head = load_typed(&gs32, MtpMoeQuant::Dense);
            assert_eq!(norms(&head), [0.25, 0.5, 0.0, 0.75, 0.625, 0.625, 1.875]);
            let mut both = unstacked_tensors(None);
            both.extend(
                f32_typed(&moe_tensors()).into_iter().filter(|(n, ..)| {
                    n.ends_with("gate_up_proj") || n.ends_with("experts.down_proj")
                }),
            );
            let tmp = write_sidecar(&both);
            let ambiguous = MtpHead::from_sidecar_with(
                tmp.path(),
                &moe_config(Some(16), E),
                H,
                &MtpLoadContext::cpu(),
                MtpMoeQuant::Dense,
            );
            assert!(matches!(ambiguous, Err(InferError::Config(_))));
            // A gap in the numbering is a missing expert, not a shorter head.
            let gap: Vec<_> = unstacked_tensors(None)
                .into_iter()
                .filter(|(name, ..)| !name.contains(".experts.1."))
                .collect();
            let tmp = write_sidecar(&gap);
            let err = MtpHead::from_sidecar_with(
                tmp.path(),
                &moe_config(Some(16), E),
                H,
                &MtpLoadContext::cpu(),
                MtpMoeQuant::Dense,
            );
            assert!(
                matches!(err, Err(InferError::MissingWeight(_))),
                "{:?}",
                err.err()
            );
        }

        #[test]
        fn affine_moe_head_is_fully_quantized() {
            let head = load(&moe_tensors(), MtpMoeQuant::Affine).expect("invariant: tête MoE");
            let FeedForward::Moe(moe) = &head.layer.mlp else {
                panic!("MLP MoE attendue");
            };
            let (router, experts, _) = moe.routed_parts_for_test();
            let affine = |weight: &LinearWeight| matches!(weight, LinearWeight::AffineQuantized(_));
            assert!(affine(router.weight()) && affine(head.fc.weight()));
            assert!(affine(head.layer.attention.q_proj.weight()));
            for mlp in experts {
                let (gate, up, down) = mlp.projections();
                assert!(affine(gate.weight()) && affine(up.weight()) && affine(down.weight()));
            }
        }

        /// Chemin Metal de la tête : quantification directe des experts,
        /// single-copy des linéaires par `with_mtp_sidecar` et forward CPU
        /// après conversion. Chaque test suit `SARAGOSSA_RUST_SINGLE_COPY_WEIGHTS`
        /// (mémorisé par processus) : coupé, la tête doit rester sur le CPU.
        #[cfg(gpu_metal)]
        mod metal {
            use super::*;
            use crate::decoder::mtp::{MTP_MOE_DOWN, MTP_MOE_MARKER, MTP_QUANT_GROUP};
            use crate::decoder::{CausalDecoder, LayerKvCache};
            use crate::runtime_flags::single_copy_weights_enabled;
            use crate::{AffineQuantizedTensor, ForwardRuntime, Linear};
            use std::collections::HashMap;

            const H2: usize = 128;
            const I2: usize = 192;
            const E2: usize = 3;
            const VOCAB: usize = 8;

            fn executor() -> crate::Result<Option<crate::MetalExecutor>> {
                crate::test_support::metal_executor()
            }

            /// Arrondi bf16 au plus proche, égalités au pair, par comparaison
            /// des deux voisins en f64 : indépendant de `bf16_bits`.
            fn bf16_oracle(value: f32) -> f32 {
                let bits = value.to_bits();
                let low = f32::from_bits(bits & 0xffff_0000);
                let high = f32::from_bits((bits & 0xffff_0000).wrapping_add(0x1_0000));
                let to_low = (f64::from(value) - f64::from(low)).abs();
                let to_high = (f64::from(high) - f64::from(value)).abs();
                if to_low < to_high || (to_low == to_high && (bits >> 16) & 1 == 0) {
                    low
                } else {
                    high
                }
            }

            fn bf16_round_trip(value: f32) -> f32 {
                f32::from_bits(u32::from(crate::quantization::bf16_bits(value)) << 16)
            }

            #[test]
            fn bf16_bits_matches_independent_oracle_on_ties() {
                // Égalités exactes : au pair, vers le bas puis vers le haut.
                for (input, expected) in [
                    (0x3F80_8000_u32, 0x3F80_u16),
                    (0x3F81_8000, 0x3F82),
                    (0xBF80_8000, 0xBF80),
                    (0xBF81_8000, 0xBF82),
                    (0x3F80_8001, 0x3F81),
                    (0x3F80_7FFF, 0x3F80),
                    (0x0000_8000, 0x0000),
                    (0x0001_8000, 0x0002),
                ] {
                    let value = f32::from_bits(input);
                    assert_eq!(
                        crate::quantization::bf16_bits(value),
                        expected,
                        "{input:#x}"
                    );
                    assert_eq!(bf16_oracle(value).to_bits() >> 16, u32::from(expected));
                }
                // Balayage pseudo-aléatoire des valeurs finies.
                let mut state = 0x9E37_79B9_u32;
                for _ in 0..100_000 {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let value = f32::from_bits(state);
                    // Voisin haut infini : débordement, hors du domaine de l'oracle.
                    let high = f32::from_bits((state & 0xffff_0000).wrapping_add(0x1_0000));
                    if value.is_finite() && high.is_finite() {
                        assert_eq!(
                            bf16_round_trip(value).to_bits(),
                            bf16_oracle(value).to_bits(),
                            "{state:#x}"
                        );
                    }
                }
            }

            /// Valeur distincte par tenseur, expert, ligne et groupe de 64.
            fn distinct(seed: usize, expert: usize, row: usize, col: usize) -> f32 {
                let hash = (seed * 104_729 + expert * 7_919 + row * 131 + col * 17) % 1_009;
                let group = col / MTP_QUANT_GROUP;
                (hash as f32 / 1_009.0 - 0.5) * 0.05 * (1 + group) as f32 + 0.01 * expert as f32
            }

            /// Valeur bf16 stockée (troncature : c'est elle qui fait foi).
            fn stored(value: f32) -> f32 {
                f32::from_bits(value.to_bits() & 0xffff_0000)
            }

            fn bf16_bytes(len: usize, f: impl Fn(usize) -> f32) -> Vec<u8> {
                (0..len)
                    .flat_map(|i| ((f(i).to_bits() >> 16) as u16).to_le_bytes())
                    .collect()
            }

            fn bf16_matrix(name: &str, seed: usize, rows: usize, cols: usize) -> Typed {
                let bytes = bf16_bytes(rows * cols, |i| distinct(seed, 0, i / cols, i % cols));
                (name.to_string(), Dtype::BF16, vec![rows, cols], bytes)
            }

            fn bf16_vector(name: &str, len: usize, value: f32) -> Typed {
                (
                    name.to_string(),
                    Dtype::BF16,
                    vec![len],
                    bf16_bytes(len, |_| value),
                )
            }

            /// Tête MoE bf16 non carrée : hidden 128 (2 groupes), intermédiaire
            /// 192 (3 groupes), 3 experts, valeurs distinctes partout.
            fn bf16_moe_tensors() -> Vec<Typed> {
                let mut out = vec![
                    bf16_matrix("mtp.fc.weight", 10, H2, 2 * H2),
                    bf16_vector("mtp.pre_fc_norm_embedding.weight", H2, 0.25),
                    bf16_vector("mtp.pre_fc_norm_hidden.weight", H2, 0.5),
                    bf16_vector("mtp.norm.weight", H2, 0.875),
                    bf16_vector("mtp.layers.0.input_layernorm.weight", H2, 0.0),
                    bf16_vector("mtp.layers.0.post_attention_layernorm.weight", H2, 0.75),
                    bf16_vector("mtp.layers.0.self_attn.q_norm.weight", 16, 0.625),
                    bf16_vector("mtp.layers.0.self_attn.k_norm.weight", 16, 0.625),
                    bf16_matrix("mtp.layers.0.self_attn.q_proj.weight", 11, 128, H2),
                    bf16_matrix("mtp.layers.0.self_attn.k_proj.weight", 12, 64, H2),
                    bf16_matrix("mtp.layers.0.self_attn.v_proj.weight", 13, 64, H2),
                    bf16_matrix("mtp.layers.0.self_attn.o_proj.weight", 14, H2, 64),
                    bf16_matrix("mtp.layers.0.mlp.gate.weight", 15, E2, H2),
                    bf16_matrix("mtp.layers.0.mlp.shared_expert_gate.weight", 16, 1, H2),
                    bf16_matrix(
                        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
                        17,
                        I2,
                        H2,
                    ),
                    bf16_matrix("mtp.layers.0.mlp.shared_expert.up_proj.weight", 18, I2, H2),
                    bf16_matrix(
                        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
                        19,
                        H2,
                        I2,
                    ),
                ];
                out.push((
                    MTP_MOE_MARKER.to_string(),
                    Dtype::BF16,
                    vec![E2, 2 * I2, H2],
                    bf16_bytes(E2 * 2 * I2 * H2, |i| {
                        distinct(1, i / (2 * I2 * H2), (i / H2) % (2 * I2), i % H2)
                    }),
                ));
                out.push((
                    MTP_MOE_DOWN.to_string(),
                    Dtype::BF16,
                    vec![E2, H2, I2],
                    bf16_bytes(E2 * H2 * I2, |i| {
                        distinct(2, i / (H2 * I2), (i / I2) % H2, i % I2)
                    }),
                ));
                out
            }

            /// Projection `projection` (gate, up, down) de l'expert `expert`,
            /// recalculée depuis la formule du fixture, sans le sidecar.
            fn expected_expert(projection: usize, expert: usize) -> crate::Result<Tensor> {
                // (lignes, colonnes, graine, décalage de ligne dans `gate_up`).
                let (rows, cols, seed, row_offset) = match projection {
                    0 => (I2, H2, 1, 0),
                    1 => (I2, H2, 1, I2),
                    _ => (H2, I2, 2, 0),
                };
                let data = (0..rows * cols)
                    .map(|i| stored(distinct(seed, expert, row_offset + i / cols, i % cols)))
                    .collect();
                Tensor::from_vec(vec![rows, cols], data)
            }

            fn routed(head: &MtpHead) -> &[crate::GatedMlp] {
                match &head.layer.mlp {
                    FeedForward::Moe(moe) => moe.routed_parts_for_test().1,
                    FeedForward::Dense(_) => &[],
                }
            }

            type View = (usize, usize);

            fn views(weight: &AffineQuantizedTensor) -> Option<[View; 3]> {
                let view = |v: Option<(&::metal::Buffer, usize)>| {
                    v.map(|(buffer, offset)| (buffer.contents() as usize, offset))
                };
                Some([
                    view(weight.packed_metal_view())?,
                    view(weight.scales_metal_view())?,
                    view(weight.biases_metal_view())?,
                ])
            }

            fn affine(linear: &Linear) -> &AffineQuantizedTensor {
                linear
                    .affine_quantized()
                    .expect("invariant: linéaire quantifiée attendue")
            }

            /// Scales ou minimums attendus : arrondis bf16 en single-copy,
            /// f32 du CPU sinon.
            fn expected_params(values: &[f32], single_copy: bool) -> Vec<f32> {
                values
                    .iter()
                    .map(|&v| if single_copy { bf16_oracle(v) } else { v })
                    .collect()
            }

            #[test]
            fn bf16_experts_quantize_into_contiguous_metal_stacks() -> crate::Result<()> {
                let Some(executor) = executor()? else {
                    return Ok(());
                };
                let single_copy = single_copy_weights_enabled();
                let tmp = write_sidecar(&bf16_moe_tensors());
                let config = moe_config(Some(16), E2);
                let load = |context: &MtpLoadContext<'_>| {
                    MtpHead::from_sidecar_with(
                        tmp.path(),
                        &config,
                        H2,
                        context,
                        MtpMoeQuant::Affine,
                    )
                };
                let cpu = load(&MtpLoadContext::cpu())?;
                let mut metal = load(&MtpLoadContext::metal(&executor))?;
                assert_eq!((routed(&cpu).len(), routed(&metal).len()), (E2, E2));
                let mut before = Vec::new();
                for (expert, (cpu_mlp, metal_mlp)) in
                    routed(&cpu).iter().zip(routed(&metal)).enumerate()
                {
                    let (cg, cu, cd) = cpu_mlp.projections();
                    let (mg, mu, md) = metal_mlp.projections();
                    for (projection, (cpu_linear, metal_linear)) in
                        [(cg, mg), (cu, mu), (cd, md)].into_iter().enumerate()
                    {
                        let reference = AffineQuantizedTensor::quantize(
                            &expected_expert(projection, expert)?,
                            MTP_QUANT_GROUP,
                            4,
                        )?;
                        let label = format!("expert {expert} projection {projection}");
                        // Lecture paresseuse : offsets gate/up/down et stride exacts.
                        let (cpu_w, metal_w) = (affine(cpu_linear), affine(metal_linear));
                        assert_eq!(cpu_w.packed_data(), reference.packed_data(), "CPU {label}");
                        assert_eq!(metal_w.packed_data(), reference.packed_data(), "{label}");
                        assert_eq!(*cpu_w.scales_f32(), *reference.scales_f32(), "{label}");
                        assert_eq!(
                            *metal_w.scales_f32(),
                            *expected_params(&reference.scales_f32(), single_copy),
                            "scales {label}"
                        );
                        assert_eq!(
                            *metal_w.biases_f32(),
                            *expected_params(&reference.biases_f32(), single_copy),
                            "minimums {label}"
                        );
                        assert!(views(cpu_w).is_none());
                        match views(metal_w) {
                            Some(view) => before.push((projection, expert, view, reference)),
                            None => assert!(!single_copy, "vue Metal attendue {label}"),
                        }
                    }
                }
                if !single_copy {
                    return Ok(());
                }
                // Stacks contigus : l'expert `e` suit le premier à e · stride
                // dans le même buffer, ce qu'exige `contiguous_metal_expert_stacks`.
                for (projection, expert, view, reference) in &before {
                    let (_, _, first, _) = before
                        .iter()
                        .find(|(p, e, _, _)| p == projection && *e == 0)
                        .expect("invariant: premier expert");
                    let strides = [
                        reference.packed_len() * 4,
                        reference.scales_len() * 2,
                        reference.biases_len() * 2,
                    ];
                    for ((got, start), stride) in view.iter().zip(first).zip(strides) {
                        assert_eq!(got.0, start.0, "même buffer");
                        assert_eq!(got.1, start.1 + expert * stride, "offset contigu");
                    }
                }
                // La passe single-copy du décodeur ne recopie rien.
                metal.move_packed_to_metal_shared(&executor)?;
                let after: Vec<_> = routed(&metal)
                    .iter()
                    .flat_map(|mlp| {
                        let (g, u, d) = mlp.projections();
                        [g, u, d].map(|linear| views(affine(linear)))
                    })
                    .collect();
                let mut expected: Vec<_> = before.iter().map(|b| (b.1, b.0, Some(b.2))).collect();
                expected.sort_by_key(|(e, p, _)| (*e, *p));
                assert_eq!(after, expected.into_iter().map(|e| e.2).collect::<Vec<_>>());
                Ok(())
            }

            /// Tronc minimal sans MLP, à la largeur de la tête ; l'attention du
            /// tronc ne tourne pas dans ces tests, d'où la config de la tête
            /// posée après construction.
            fn tiny_trunk(
                hidden: usize,
                experts: Option<usize>,
            ) -> crate::Result<Option<CausalDecoder>> {
                let matrix = |seed: usize, rows: usize, cols: usize| {
                    let data = (0..rows * cols)
                        .map(|i| distinct(seed, 0, i / cols, i % cols))
                        .collect();
                    Tensor::from_vec(vec![rows, cols], data)
                };
                let mut tensors = HashMap::new();
                tensors.insert(
                    "embed_tokens.weight".to_string(),
                    matrix(30, VOCAB, hidden)?,
                );
                tensors.insert("lm_head.weight".to_string(), matrix(31, VOCAB, hidden)?);
                tensors.insert(
                    "layers.0.input_layernorm.weight".to_string(),
                    Tensor::from_vec(vec![hidden], vec![1.0; hidden])?,
                );
                tensors.insert(
                    "norm.weight".to_string(),
                    Tensor::from_vec(vec![hidden], vec![1.0; hidden])?,
                );
                for (name, seed, rows, cols) in [
                    ("q_proj", 32, 64, hidden),
                    ("k_proj", 33, 64, hidden),
                    ("v_proj", 34, 64, hidden),
                    ("o_proj", 35, hidden, 64),
                ] {
                    tensors.insert(
                        format!("layers.0.self_attn.{name}.weight"),
                        matrix(seed, rows, cols)?,
                    );
                }
                let config = CausalDecoderConfig {
                    num_attention_heads: 4,
                    num_key_value_heads: 4,
                    head_dim: Some(16),
                    ..CausalDecoderConfig::default()
                };
                let mut model = CausalDecoder::from_tensors(tensors, config)?;
                model.config.attn_output_gate = true;
                model.config.num_experts = experts;
                model.config.num_experts_per_tok = 2;
                // Cette fixture remplace la config après chargement pour la tête.
                model.plan = std::sync::Arc::new(crate::decoder::layer_plan::ModelPlan::build(
                    &model.config,
                ));
                match model.with_metal_runtime() {
                    Ok(model) => Ok(Some(model)),
                    Err(InferError::Metal(message)) if message.contains("aucun device") => Ok(None),
                    Err(error) => Err(error),
                }
            }

            /// Linéaires quantifiées de la tête, dans un ordre fixe.
            fn quantized_linears(head: &MtpHead) -> Vec<&Linear> {
                let attention = &head.layer.attention;
                let mut out = vec![&head.fc, &attention.q_proj, &attention.k_proj];
                out.extend(attention.v_proj.as_ref());
                out.push(&attention.o_proj);
                match &head.layer.mlp {
                    FeedForward::Moe(moe) => {
                        let (router, _, _, shared, shared_gate) = moe
                            .shared_metal_parts()
                            .expect("invariant: MoE à expert partagé");
                        let (g, u, d) = shared.projections();
                        out.extend([router, g, u, d, shared_gate]);
                    }
                    FeedForward::Dense(mlp) => {
                        let (g, u, d) = mlp.projections();
                        out.extend([g, u, d]);
                    }
                }
                out.retain(|linear| linear.affine_quantized().is_some());
                out
            }

            fn cpu_forward(model: &CausalDecoder, head: &MtpHead) -> crate::Result<Vec<f32>> {
                let hidden = model.final_norm.data().len();
                let mut cache = LayerKvCache::default();
                let mut out = Vec::new();
                for (position, token) in [3_usize, 5].into_iter().enumerate() {
                    let row = Tensor::row(
                        (0..hidden)
                            .map(|c| distinct(40 + position, 0, 0, c))
                            .collect(),
                    )?;
                    let post = model.mtp_head_forward(
                        head,
                        &row,
                        token,
                        position,
                        &mut cache,
                        ForwardRuntime::cpu(),
                    )?;
                    out.extend_from_slice(post.data());
                }
                Ok(out)
            }

            /// Tête MoE par `with_mtp_sidecar` : fc, attention, routeur et expert
            /// partagé passent en single-copy (codes inchangés, paramètres bf16),
            /// et le forward CPU tourne sur les buffers partagés.
            #[test]
            fn with_mtp_sidecar_moves_moe_linears_and_cpu_forward_runs() -> crate::Result<()> {
                let Some(model) = tiny_trunk(H, Some(E))? else {
                    return Ok(());
                };
                let single_copy = single_copy_weights_enabled();
                let tmp = write_sidecar(&f32_typed(&moe_tensors()));
                let cpu_head = MtpHead::from_sidecar_with(
                    tmp.path(),
                    &model.config,
                    H,
                    &MtpLoadContext::cpu(),
                    MtpMoeQuant::Affine,
                )?;
                let model = model.with_mtp_sidecar(tmp.path())?;
                let head = model.mtp.as_ref().expect("invariant: tête chargée");
                let (cpu_linears, linears) =
                    (quantized_linears(&cpu_head), quantized_linears(head));
                assert_eq!((cpu_linears.len(), linears.len()), (10, 10));
                for (index, (cpu_linear, linear)) in cpu_linears.iter().zip(&linears).enumerate() {
                    let (cpu_w, w) = (affine(cpu_linear), affine(linear));
                    assert_eq!(w.packed_data(), cpu_w.packed_data(), "linéaire {index}");
                    assert_eq!(
                        *w.scales_f32(),
                        *expected_params(&cpu_w.scales_f32(), single_copy),
                        "linéaire {index}"
                    );
                    assert_eq!(views(w).is_some(), single_copy, "linéaire {index}");
                }
                let got = cpu_forward(&model, head)?;
                let reference = cpu_forward(&model, &cpu_head)?;
                let scale = reference.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                assert!(got.iter().all(|v| v.is_finite()) && scale > 0.0);
                let diff = got
                    .iter()
                    .zip(&reference)
                    .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
                // Seul écart : scales et minimums arrondis en bf16 (2^-8 relatif).
                assert!(
                    diff <= 2e-2 * scale,
                    "écart {diff} pour une échelle {scale}"
                );
                Ok(())
            }

            /// Linéaire OptiQ u4 gs64 sérialisée comme le sidecar du 27B :
            /// codes `u32`, scales et minimums bf16.
            fn optiq_linear(prefix: &str, seed: usize, rows: usize, cols: usize) -> Vec<Typed> {
                let data = (0..rows * cols)
                    .map(|i| distinct(seed, 0, i / cols, i % cols))
                    .collect();
                let dense =
                    Tensor::from_vec(vec![rows, cols], data).expect("invariant: matrice dense");
                let quant = AffineQuantizedTensor::quantize(&dense, MTP_QUANT_GROUP, 4)
                    .expect("invariant: quantification");
                let groups = cols / MTP_QUANT_GROUP;
                let params = |values: &[f32]| {
                    values
                        .iter()
                        .flat_map(|&v| crate::quantization::bf16_bits(v).to_le_bytes())
                        .collect::<Vec<u8>>()
                };
                vec![
                    (
                        format!("{prefix}.weight"),
                        Dtype::U32,
                        vec![rows, cols / 8],
                        quant
                            .packed_data()
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect(),
                    ),
                    (
                        format!("{prefix}.scales"),
                        Dtype::BF16,
                        vec![rows, groups],
                        params(&quant.scales_f32()),
                    ),
                    (
                        format!("{prefix}.biases"),
                        Dtype::BF16,
                        vec![rows, groups],
                        params(&quant.biases_f32()),
                    ),
                ]
            }

            #[test]
            fn direct_file_mtp_and_draft_match_old_buffers() -> crate::Result<()> {
                use crate::decoder::mtp::{load_mtp_draft_lm_head, load_mtp_linear, LazySidecar};
                use crate::metal_backend::weight_file_tests::buffer_bytes;
                let Some(executor) = executor()? else {
                    return Ok(());
                };
                for dtype in [Dtype::BF16, Dtype::F32] {
                    let mut tensors = optiq_linear("lm_head", 7, 3, 64);
                    if dtype == Dtype::F32 {
                        for (_, stored_dtype, _, bytes) in &mut tensors[1..] {
                            *bytes = crate::safetensor::bytes_to_dense_f32(
                                bytes,
                                *stored_dtype,
                                "fixture",
                            )?
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect();
                            *stored_dtype = dtype;
                        }
                    }
                    let tmp = write_sidecar(&tensors);
                    let sidecar = LazySidecar::open(tmp.path())?;
                    let resolve = tensors
                        .iter()
                        .map(|(name, _, _, _)| (name.clone(), name.clone()))
                        .collect();
                    let cpu =
                        load_mtp_linear(&sidecar, &resolve, "lm_head", &MtpLoadContext::cpu())?;
                    let loaded = [
                        load_mtp_linear(
                            &sidecar,
                            &resolve,
                            "lm_head",
                            &MtpLoadContext::metal(&executor),
                        )?,
                        load_mtp_draft_lm_head(tmp.path(), 64, &MtpLoadContext::metal(&executor))?,
                    ];
                    for linear in &loaded {
                        let (got, reference) = (affine(linear), affine(&cpu));
                        assert_eq!(got.packed_data(), reference.packed_data());
                        assert_eq!(got.scales_f32(), reference.scales_f32());
                        assert_eq!(got.biases_f32(), reference.biases_f32());
                        if single_copy_weights_enabled() {
                            let (buffer, offset) =
                                got.packed_metal_view().expect("invariant: codes Metal");
                            assert_eq!(offset, 0);
                            let old = executor.weight_buffer_from_u32(reference.packed_data())?;
                            assert_eq!(buffer_bytes(buffer), buffer_bytes(&old));
                            assert_eq!(buffer_bytes(buffer), tensors[0].3);
                            if dtype == Dtype::BF16 {
                                for (view, tensor) in
                                    [got.scales_metal_view(), got.biases_metal_view()]
                                        .into_iter()
                                        .zip(&tensors[1..])
                                {
                                    let (buffer, offset) =
                                        view.expect("invariant: paramètres Metal");
                                    assert_eq!(offset, 0);
                                    let old = executor.weight_buffer_from_bf16_bytes(&tensor.3)?;
                                    assert_eq!(buffer_bytes(buffer), buffer_bytes(&old));
                                }
                            }
                        } else {
                            assert!(got.packed_metal_view().is_none());
                        }
                    }
                    // Une lecture réelle après ouverture doit détecter la troncature.
                    tmp.as_file()
                        .set_len(sidecar.header.data_start + 1)
                        .expect("invariant: troncature");
                    assert!(load_mtp_linear(
                        &sidecar,
                        &resolve,
                        "lm_head",
                        &MtpLoadContext::metal(&executor)
                    )
                    .is_err());
                }
                Ok(())
            }

            #[test]
            fn direct_file_mtp_dense_and_quantized_linears_match_old_storage() -> crate::Result<()>
            {
                use crate::decoder::mtp::{load_mtp_linear, load_mtp_moe_linear, LazySidecar};
                use crate::metal_backend::weight_file_tests::buffer_bytes;
                let Some(executor) = executor()? else {
                    return Ok(());
                };
                for dtype in [Dtype::BF16, Dtype::F32, Dtype::F16] {
                    let mut tensor = bf16_matrix("mtp.fc.weight", 19, 5, 128);
                    if dtype == Dtype::F32 {
                        tensor.3 = crate::safetensor::bytes_to_dense_f32(
                            &tensor.3,
                            Dtype::BF16,
                            "fixture",
                        )?
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    } else if dtype == Dtype::F16 {
                        tensor.3 = (0..5 * 128)
                            .flat_map(|i| (0x3000_u16 + (i % 1024) as u16).to_le_bytes())
                            .collect();
                    }
                    tensor.1 = dtype;
                    let tmp = write_sidecar(&[tensor]);
                    let sidecar = LazySidecar::open(tmp.path())?;
                    let resolve = HashMap::from([("mtp.fc.weight".into(), "mtp.fc.weight".into())]);
                    let cpu =
                        load_mtp_linear(&sidecar, &resolve, "mtp.fc", &MtpLoadContext::cpu())?;
                    let direct = load_mtp_linear(
                        &sidecar,
                        &resolve,
                        "mtp.fc",
                        &MtpLoadContext::metal(&executor),
                    )?;
                    if single_copy_weights_enabled() {
                        let (LinearWeight::DenseShared(got), LinearWeight::Dense(reference)) =
                            (direct.weight(), cpu.weight())
                        else {
                            panic!("stockage f32 partagé attendu");
                        };
                        assert_eq!(
                            buffer_bytes(got.buffer()),
                            reference
                                .data()
                                .iter()
                                .flat_map(|v| v.to_le_bytes())
                                .collect::<Vec<_>>()
                        );
                        let resolved =
                            executor.resolve_linear_weight_buffers(direct.weight(), "fixture")?;
                        let crate::metal_backend::MetalLinearWeightBuffers::Dense { rhs, .. } =
                            resolved
                        else {
                            panic!("dispatch f32 attendu");
                        };
                        assert_eq!(rhs.contents(), got.buffer().contents());
                    } else {
                        assert_eq!(direct.weight(), cpu.weight());
                    }
                    for bits in [4, 8] {
                        let mut old = load_mtp_moe_linear(
                            &sidecar,
                            &resolve,
                            "mtp.fc",
                            &MtpLoadContext::cpu(),
                            MtpMoeQuant::Affine,
                            bits,
                        )?;
                        if single_copy_weights_enabled() {
                            old.move_packed_to_metal_shared(&executor)?;
                        }
                        let direct = load_mtp_moe_linear(
                            &sidecar,
                            &resolve,
                            "mtp.fc",
                            &MtpLoadContext::metal(&executor),
                            MtpMoeQuant::Affine,
                            bits,
                        )?;
                        let (got, reference) = (affine(&direct), affine(&old));
                        assert_eq!(got.packed_data(), reference.packed_data());
                        assert_eq!(got.scales_f32(), reference.scales_f32());
                        assert_eq!(got.biases_f32(), reference.biases_f32());
                        assert_eq!(views(got).is_some(), single_copy_weights_enabled());
                        for (actual, expected) in [
                            (got.packed_metal_view(), reference.packed_metal_view()),
                            (got.scales_metal_view(), reference.scales_metal_view()),
                            (got.biases_metal_view(), reference.biases_metal_view()),
                        ] {
                            if let (Some((actual, _)), Some((expected, _))) = (actual, expected) {
                                assert_eq!(buffer_bytes(actual), buffer_bytes(expected));
                            }
                        }
                    }
                    tmp.as_file()
                        .set_len(sidecar.header.data_start + 1)
                        .expect("invariant: troncature");
                    assert!(load_mtp_linear(
                        &sidecar,
                        &resolve,
                        "mtp.fc",
                        &MtpLoadContext::metal(&executor)
                    )
                    .is_err());
                    assert!(load_mtp_moe_linear(
                        &sidecar,
                        &resolve,
                        "mtp.fc",
                        &MtpLoadContext::metal(&executor),
                        MtpMoeQuant::Affine,
                        8
                    )
                    .is_err());
                }
                Ok(())
            }

            /// Tête dense du 27B par `with_mtp_sidecar` : linéaires OptiQ en vues
            /// Metal natives, fc bf16 dense, forward CPU identique au bit près à
            /// la même tête chargée sur le CPU.
            #[test]
            fn with_mtp_sidecar_dense_27b_head_matches_cpu_load() -> crate::Result<()> {
                let Some(model) = tiny_trunk(H, None)? else {
                    return Ok(());
                };
                let single_copy = single_copy_weights_enabled();
                let mut tensors = vec![
                    bf16_matrix("mtp.fc.weight", 20, H, 2 * H),
                    bf16_vector("mtp.pre_fc_norm_embedding.weight", H, 1.0),
                    bf16_vector("mtp.pre_fc_norm_hidden.weight", H, 1.0),
                    bf16_vector("mtp.norm.weight", H, 1.0),
                    bf16_vector("mtp.layers.0.input_layernorm.weight", H, 1.0),
                    bf16_vector("mtp.layers.0.post_attention_layernorm.weight", H, 1.0),
                    bf16_vector("mtp.layers.0.self_attn.q_norm.weight", 16, 1.0),
                    bf16_vector("mtp.layers.0.self_attn.k_norm.weight", 16, 1.0),
                ];
                for (name, seed, rows, cols) in [
                    ("self_attn.q_proj", 21, 2 * H, H),
                    ("self_attn.k_proj", 22, H, H),
                    ("self_attn.v_proj", 23, H, H),
                    ("self_attn.o_proj", 24, H, H),
                    ("mlp.gate_proj", 25, I, H),
                    ("mlp.up_proj", 26, I, H),
                    ("mlp.down_proj", 27, H, I),
                ] {
                    tensors.extend(optiq_linear(
                        &format!("mtp.layers.0.{name}"),
                        seed,
                        rows,
                        cols,
                    ));
                }
                let tmp = write_sidecar(&tensors);
                let cpu_head = MtpHead::from_sidecar_with(
                    tmp.path(),
                    &model.config,
                    H,
                    &MtpLoadContext::cpu(),
                    MtpMoeQuant::Affine,
                )?;
                let model = model.with_mtp_sidecar(tmp.path())?;
                let head = model.mtp.as_ref().expect("invariant: tête chargée");
                assert!(matches!(head.layer.mlp, FeedForward::Dense(_)));
                assert_eq!(
                    matches!(head.fc.weight(), LinearWeight::DenseShared(_)),
                    single_copy
                );
                assert_eq!(
                    matches!(head.fc.weight(), LinearWeight::Dense(_)),
                    !single_copy
                );
                let linears = quantized_linears(head);
                assert_eq!(linears.len(), 7);
                for (index, (cpu_linear, linear)) in quantized_linears(&cpu_head)
                    .iter()
                    .zip(&linears)
                    .enumerate()
                {
                    let (cpu_w, w) = (affine(cpu_linear), affine(linear));
                    assert_eq!(w.packed_data(), cpu_w.packed_data(), "linéaire {index}");
                    assert_eq!(*w.scales_f32(), *cpu_w.scales_f32(), "linéaire {index}");
                    assert_eq!(views(w).is_some(), single_copy, "linéaire {index}");
                }
                assert_eq!(cpu_forward(&model, head)?, cpu_forward(&model, &cpu_head)?);
                Ok(())
            }
        }

        #[test]
        fn ambiguous_colliding_or_incomplete_sidecars_are_rejected() {
            let mut both = moe_tensors();
            both.push((
                "mtp.layers.0.mlp.gate_proj.weight".into(),
                tensor(&[I, H], |_| 0.0),
            ));
            assert!(matches!(
                load(&both, MtpMoeQuant::Dense),
                Err(InferError::Config(_))
            ));

            let mut collision = moe_tensors();
            collision.push((
                "language_model.mtp.fc.weight".into(),
                tensor(&[H, 2 * H], |_| 0.0),
            ));
            assert!(matches!(
                load(&collision, MtpMoeQuant::Dense),
                Err(InferError::Config(_))
            ));

            // Shard du tronc à tête embarquée : ses clés nues ne sont pas
            // normalisées en `mtp.*` et n'entrent pas en collision.
            let mut embedded = moe_tensors();
            embedded.push((
                "layers.0.self_attn.o_proj.weight".into(),
                tensor(&[H, H], |_| 0.0),
            ));
            assert!(load(&embedded, MtpMoeQuant::Dense).is_ok());

            // Norme finale trop courte : refusée avant tout encodage GPU, dont
            // les kernels liraient `hidden` coefficients hors du buffer.
            let mut short = moe_tensors();
            for (name, raw) in &mut short {
                if name == "mtp.norm.weight" {
                    *raw = tensor(&[1], |_| 0.0);
                }
            }
            assert!(matches!(
                load(&short, MtpMoeQuant::Dense),
                Err(InferError::Dimension(_))
            ));

            let mut wide = moe_tensors();
            for (name, raw) in &mut wide {
                if name == "mtp.layers.0.self_attn.o_proj.weight" {
                    *raw = tensor(&[H, 2 * H], ramp);
                }
            }
            assert!(matches!(
                load(&wide, MtpMoeQuant::Dense),
                Err(InferError::Dimension(_))
            ));

            let mut missing = moe_tensors();
            missing.retain(|(name, _)| name != "mtp.layers.0.mlp.experts.down_proj");
            assert!(load(&missing, MtpMoeQuant::Dense).is_err());
        }

        /// Header tronqué, longueur de header hors fichier, offsets invalides
        /// et fichier raccourci : erreur, jamais de panique ni de pages à zéro
        /// acceptées comme poids.
        #[test]
        fn partial_or_corrupt_sidecar_reads_are_errors() {
            use super::super::LazySidecar;
            use std::io::Write;

            let config = moe_config(Some(16), E);
            let load_path = |path: &std::path::Path| {
                MtpHead::from_sidecar_with(
                    path,
                    &config,
                    H,
                    &MtpLoadContext::cpu(),
                    MtpMoeQuant::Affine,
                )
            };
            let write = |bytes: &[u8]| {
                let mut tmp =
                    tempfile::NamedTempFile::new().expect("invariant: fichier temporaire");
                tmp.write_all(bytes).expect("invariant: écriture");
                tmp
            };
            let valid = std::fs::read(write_sidecar(&f32_typed(&moe_tensors())).path())
                .expect("invariant: lecture sidecar");
            let header_len = usize::try_from(u64::from_le_bytes(
                valid[..8].try_into().expect("invariant: 8 octets"),
            ))
            .expect("invariant: header usize");

            // Moins de 8 octets : pas même la longueur du header.
            assert!(load_path(write(&valid[..4]).path()).is_err());
            // Header annoncé plus long que le fichier.
            let mut huge = valid.clone();
            huge[..8].copy_from_slice(&(valid.len() as u64).to_le_bytes());
            assert!(load_path(write(&huge).path()).is_err());
            // Header coupé en plein JSON.
            assert!(load_path(write(&valid[..8 + header_len / 2]).path()).is_err());
            // Données tronquées : les offsets ne couvrent plus le fichier.
            assert!(load_path(write(&valid[..valid.len() - 16]).path()).is_err());
            // Offsets invalides : un tenseur annonce une fin au-delà des données.
            let header =
                std::str::from_utf8(&valid[8..8 + header_len]).expect("invariant: header UTF-8");
            let data_len = valid.len() - 8 - header_len;
            let needle = format!(",{data_len}]");
            assert!(
                header.contains(&needle),
                "fin des données attendue dans le header"
            );
            let bad = header.replacen(&needle, &format!(",{}]", data_len + 64), 1);
            let mut corrupt = Vec::new();
            corrupt.extend_from_slice(&(bad.len() as u64).to_le_bytes());
            corrupt.extend_from_slice(bad.as_bytes());
            corrupt.extend_from_slice(&valid[8 + header_len..]);
            assert!(load_path(write(&corrupt).path()).is_err());

            // Forme et offsets de longueurs différentes : rejet au header,
            // même si le payload existe intégralement sur disque.
            let mut metadata: serde_json::Value =
                serde_json::from_str(header).expect("invariant: header JSON");
            let entry = metadata
                .as_object_mut()
                .expect("invariant: objet")
                .values_mut()
                .find(|value| value.get("shape").is_some())
                .expect("invariant: tenseur");
            let shape = entry["shape"]
                .as_array_mut()
                .expect("invariant: dimensions");
            shape[0] = serde_json::json!(shape[0].as_u64().expect("invariant: dimension") + 1);
            let bad = serde_json::to_vec(&metadata).expect("invariant: header sérialisable");
            let mut corrupt = (bad.len() as u64).to_le_bytes().to_vec();
            corrupt.extend_from_slice(&bad);
            corrupt.extend_from_slice(&valid[8 + header_len..]);
            assert!(load_path(write(&corrupt).path()).is_err());

            // Fichier raccourci après l'ouverture, avant la lecture d'un expert.
            let tmp = write(&valid);
            let sidecar = LazySidecar::open(tmp.path()).expect("invariant: sidecar valide");
            let resolve: std::collections::HashMap<String, String> = sidecar
                .header
                .tensors
                .keys()
                .map(|name| {
                    (
                        super::super::normalize_mtp_sidecar_key(name),
                        name.to_string(),
                    )
                })
                .collect();
            let offset = sidecar
                .data_offset(&resolve, super::super::MTP_MOE_MARKER)
                .expect("invariant: offset des experts");
            std::fs::OpenOptions::new()
                .write(true)
                .open(tmp.path())
                .and_then(|file| file.set_len(offset as u64 + 8))
                .expect("invariant: troncature");
            assert!(
                sidecar.read(offset, 64).is_err(),
                "pages absentes lues comme zéro"
            );
        }
    }
}
