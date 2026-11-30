//! Forward de référence CPU f32 `olala`, couche par couche, avec ou sans cache.
//!
//! Chaque couche est lue, exécutée puis libérée ; les experts routés sont lus
//! un par un et lm_head par blocs de lignes. Le chemin avec cache
//! ([`OlalaCache`]) enchaîne les mêmes calculs ligne par ligne : seuls les
//! arrondis du cache amont (états Mamba `k`/`x` bf16, angle réduit après un
//! prefill) le distinguent du forward complet.

use super::attention::{attention_cached, AttnState, AttnWeights};
#[cfg(test)]
use super::attention::{attention_with, FlipStats, ForcedQkv};
use super::mamba::{mamba, MambaState, MambaWeights};
use super::moe::{moe, MoeOutput, MoeWeights};
use crate::qwen4_exp::math::{linear, silu};
use crate::qwen_loader::olala::{OlalaCheckpoint, OlalaConfig, OlalaLayerKind};
use crate::{InferError, Result, Tensor};

/// Lignes de lm_head converties par bloc (≈ 150 Mo f32 à hidden 1536).
const LM_HEAD_BLOCK_ROWS: usize = 25_600;

/// Crochet de mélangeur : `(couche, entrée [T, hidden], mélangeur CPU)` → sortie
/// du mélangeur `[T, hidden]` (après `mixer_proj`).
pub(crate) type MixerHook<'a> =
    dyn FnMut(usize, &Tensor, &mut dyn FnMut() -> Result<Tensor>) -> Result<Tensor> + 'a;

/// Sortie d'une couche.
pub struct OlalaLayerOutput {
    /// Résiduel `[T, hidden]` après la couche.
    pub hidden: Tensor,
    /// Écart minimal au seuil du top-k du routeur (score biaisé) sur les tokens.
    pub route_margin: f32,
    /// Experts choisis par token (indices croissants).
    pub routes: Vec<Vec<usize>>,
}

/// État d'une couche.
enum LayerCache {
    Mamba(MambaState),
    Attention(AttnState),
}

impl LayerCache {
    fn new(c: &OlalaConfig, kind: OlalaLayerKind) -> Self {
        match kind {
            OlalaLayerKind::Mamba => Self::Mamba(MambaState::new(c)),
            OlalaLayerKind::Attention => Self::Attention(AttnState::default()),
        }
    }
}

/// Cache de decode : états Mamba et KV à fenêtre glissante de chaque couche.
pub struct OlalaCache {
    layers: Vec<LayerCache>,
    /// Arrondis du cache amont (bf16, angle réduit) ; faux = états f32 exacts.
    round: bool,
}

impl OlalaCache {
    /// Cache vide, arrondis amont actifs.
    pub fn new(c: &OlalaConfig) -> Self {
        Self {
            layers: c
                .layer_kinds
                .iter()
                .map(|&k| LayerCache::new(c, k))
                .collect(),
            round: true,
        }
    }

    /// Cache vide sans arrondi : le decode reproduit le forward complet au bit près.
    #[cfg(test)]
    pub(crate) fn exact(c: &OlalaConfig) -> Self {
        Self {
            round: false,
            ..Self::new(c)
        }
    }
}

fn argmax(logits: &[f32]) -> Result<usize> {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map(|(i, _)| i)
        .ok_or_else(|| InferError::Shape("vocabulaire vide".into()))
}

/// Référence CPU f32 sur un checkpoint HF `olala`.
pub struct OlalaReference {
    ckpt: OlalaCheckpoint,
}

/// Mise à jour géodésique (`OlalaGeodesicNorm.forward`, modeling l. 1596-1617) :
/// rotation de `x` vers la composante tangente de `g`, angle
/// `min((min(|g_⊥|/|x|, π/4)·scale + bias)/(couche+1), π/4)`.
pub(super) fn geodesic(
    x: &Tensor,
    g: &Tensor,
    scale: f32,
    bias: f32,
    layer: usize,
) -> Result<Tensor> {
    let (tokens, width) = x.as_matrix()?;
    if g.shape() != x.shape() {
        return Err(InferError::Shape("géodésique : formes divergentes".into()));
    }
    let clamp = std::f32::consts::FRAC_PI_4;
    let mut out = Vec::with_capacity(tokens * width);
    for (xr, gr) in x
        .data()
        .chunks_exact(width)
        .zip(g.data().chunks_exact(width))
    {
        let norm_sq: f32 = xr.iter().map(|v| v * v).sum();
        let proj = xr.iter().zip(gr).map(|(a, b)| a * b).sum::<f32>() / norm_sq.max(1e-12);
        let grad: Vec<f32> = gr.iter().zip(xr).map(|(g, x)| g - proj * x).collect();
        let tangent = grad.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
        let radius = norm_sq.sqrt().max(1e-6);
        let theta = (tangent / radius).min(clamp);
        let theta = ((theta * scale + bias) / (layer + 1) as f32).min(clamp);
        let (sin, cos) = theta.sin_cos();
        out.extend(
            xr.iter()
                .zip(&grad)
                .map(|(x, u)| x * cos + u / tangent * radius * sin),
        );
    }
    Tensor::from_vec(vec![tokens, width], out)
}

impl OlalaReference {
    /// Enveloppe un checkpoint ouvert.
    pub fn new(ckpt: OlalaCheckpoint) -> Self {
        Self { ckpt }
    }

    /// Checkpoint sous-jacent.
    pub fn checkpoint(&self) -> &OlalaCheckpoint {
        &self.ckpt
    }

    /// Embeddings normalisés L2 (`normalize_embeddings_ngpt`) : `[T, hidden]`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si un token sort du vocabulaire ou sur lecture.
    pub fn embed(&self, ids: &[usize]) -> Result<Tensor> {
        let c = &self.ckpt.config;
        let mut out = Vec::with_capacity(ids.len() * c.hidden);
        for &id in ids {
            if id >= c.vocab {
                return Err(InferError::Shape(format!("token {id} hors vocabulaire")));
            }
            let row = self.ckpt.rows("model.embedding.weight", id..id + 1)?;
            let norm = row
                .data()
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt()
                .max(1e-12);
            out.extend(row.data().iter().map(|v| v / norm));
        }
        Tensor::from_vec(vec![ids.len(), c.hidden], out)
    }

    pub(crate) fn mamba_weights(&self, x: &str) -> Result<MambaWeights> {
        let f = |n: &str| self.ckpt.floats(&format!("{x}{n}"));
        Ok(MambaWeights {
            in_proj: self.ckpt.matrix(&format!("{x}in_proj.weight"))?,
            in_proj_dyn: self.ckpt.matrix(&format!("{x}in_proj_dyn.weight"))?,
            b_bias: f("B_bias")?,
            c_bias: f("C_bias")?,
            b_norm: f("B_norm.norm.weight")?,
            c_norm: f("C_norm.norm.weight")?,
            d: f("D")?,
            dt_bias: f("dt_bias")?,
            mimo_x: f("in_proj_mimo_x")?,
            mimo_z: f("in_proj_mimo_z")?,
            mimo_out: f("out_proj_mimo")?,
        })
    }

    pub(crate) fn attn_weights(&self, x: &str) -> Result<AttnWeights> {
        let m = |n: &str| self.ckpt.matrix(&format!("{x}{n}.weight"));
        Ok(AttnWeights {
            c_q: m("c_q")?,
            a_k: m("W_A_k")?,
            a_v: m("W_A_v")?,
            b_k: m("W_B_k")?,
            b_v: m("W_B_v")?,
            shift_k: m("shift_proj_k")?,
            shift_v: m("shift_proj_v")?,
            lambda: m("lambda_proj")?,
            q_norm: self.ckpt.floats(&format!("{x}q_norm.norm.weight"))?,
            k_norm: self.ckpt.floats(&format!("{x}k_norm.norm.weight"))?,
            scaler: self.ckpt.floats(&format!("{x}softmax_scaler"))?,
        })
    }

    /// Bloc `layer` sur le résiduel `x` `[T, hidden]`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la couche n'existe pas ou sur lecture.
    pub fn layer(&self, layer: usize, x: &Tensor) -> Result<OlalaLayerOutput> {
        let c = &self.ckpt.config;
        let kind = *c
            .layer_kinds
            .get(layer)
            .ok_or_else(|| InferError::Shape(format!("couche {layer} absente")))?;
        let mut cache = LayerCache::new(c, kind);
        self.layer_with(
            layer,
            x,
            &mut cache,
            false,
            &mut |w, s| attention_cached(c, w, x, s),
            &mut |_, _, cpu| cpu(),
        )
    }

    /// [`Self::layer`] avec `q/k/v` bf16 imposés et bascules d'arrondi comptées.
    #[cfg(test)]
    pub(super) fn layer_forced(
        &self,
        layer: usize,
        x: &Tensor,
        forced: &ForcedQkv,
    ) -> Result<(OlalaLayerOutput, FlipStats)> {
        let c = &self.ckpt.config;
        let mut flips = FlipStats::default();
        let mut cache = LayerCache::Attention(AttnState::default());
        let out = self.layer_with(
            layer,
            x,
            &mut cache,
            false,
            &mut |w, s| {
                let (y, trace) = attention_with(c, w, x, s, Some(forced))?;
                flips = trace.flips;
                Ok(y)
            },
            &mut |_, _, cpu| cpu(),
        )?;
        Ok((out, flips))
    }

    fn layer_with(
        &self,
        layer: usize,
        x: &Tensor,
        cache: &mut LayerCache,
        round: bool,
        attn: &mut dyn FnMut(&AttnWeights, &mut AttnState) -> Result<Tensor>,
        hook: &mut MixerHook<'_>,
    ) -> Result<OlalaLayerOutput> {
        let c = &self.ckpt.config;
        let l = format!("model.layers.{layer}.");
        let mixer = format!("{l}mixer.");
        let mut cpu = || -> Result<Tensor> {
            let y = match &mut *cache {
                LayerCache::Mamba(state) => {
                    mamba(c, &self.mamba_weights(&mixer)?, x, state, round)?
                }
                LayerCache::Attention(state) => {
                    let y = attn(&self.attn_weights(&mixer)?, state)?;
                    let gate = linear(x, &self.ckpt.matrix(&format!("{l}gate_proj.weight"))?)?;
                    let gate = gate.map(|g| silu(g + c.gate_bias));
                    y.mul_elementwise(&gate)?
                }
            };
            linear(&y, &self.ckpt.matrix(&format!("{l}mixer_proj.weight"))?)
        };
        let y = hook(layer, x, &mut cpu)?;
        self.finish_layer(layer, x, &y)
    }

    /// Fin du bloc `layer` après le mélangeur : géodésique, MoE, géodésique,
    /// à partir de l'entrée `x` et de la sortie `y` du mélangeur (`[T, hidden]`).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur forme ou lecture.
    pub(crate) fn finish_layer(
        &self,
        layer: usize,
        x: &Tensor,
        y: &Tensor,
    ) -> Result<OlalaLayerOutput> {
        let l = format!("model.layers.{layer}.");
        let s = |n: &str| self.ckpt.scalar(&format!("{l}{n}"));
        let x = geodesic(
            x,
            y,
            s("geodesic_mixer.scale")?,
            s("geodesic_mixer.bias")?,
            layer,
        )?;
        let out = self.mlp(layer, &x)?;
        let hidden = geodesic(
            &x,
            &out.output,
            s("geodesic_mlp.scale")?,
            s("geodesic_mlp.bias")?,
            layer,
        )?;
        Ok(OlalaLayerOutput {
            hidden,
            route_margin: out.min_margin,
            routes: out.routes,
        })
    }

    /// MoE de la couche `layer` sur `x` `[T, hidden]`.
    pub(super) fn mlp(&self, layer: usize, x: &Tensor) -> Result<MoeOutput> {
        let c = &self.ckpt.config;
        let m = format!("model.layers.{layer}.mlp.");
        let mat = |n: &str| self.ckpt.matrix(&format!("{m}{n}.weight"));
        let weights = MoeWeights {
            gate: mat("moe_gate")?,
            expert_bias: self.ckpt.floats(&format!("{m}expert_bias"))?,
            down: mat("down_proj")?,
            up: mat("up_proj")?,
            fc_1: mat("shared_experts.fc_1")?,
            fc_2: mat("shared_experts.fc_2")?,
            top_k: c.top_k,
            scale: c.routed_scale,
        };
        moe(x, &weights, |e| {
            Ok((
                self.ckpt
                    .stacked(&format!("{m}experts.experts.weight"), e)?,
                self.ckpt
                    .stacked(&format!("{m}experts.output_experts.weight"), e)?,
            ))
        })
    }

    /// États cachés `[embeddings, sortie couche 0, …, sortie finale]`, comme
    /// `output_hidden_states` (sans `final_norm`).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur token invalide ou lecture.
    pub fn hidden_states(&self, ids: &[usize]) -> Result<Vec<Tensor>> {
        let mut states = vec![self.embed(ids)?];
        for layer in 0..self.ckpt.config.layer_kinds.len() {
            let next = self.layer(layer, &states[layer])?.hidden;
            states.push(next);
        }
        Ok(states)
    }

    /// Logits `[n, vocab]` des lignes de `hidden` `[n, hidden]`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur forme ou lecture.
    pub fn logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let (rows, _) = hidden.as_matrix()?;
        let vocab = self.ckpt.config.vocab;
        let mut out = vec![0.0_f32; rows * vocab];
        for start in (0..vocab).step_by(LM_HEAD_BLOCK_ROWS) {
            let end = (start + LM_HEAD_BLOCK_ROWS).min(vocab);
            let block = linear(hidden, &self.ckpt.rows("lm_head.weight", start..end)?)?;
            for (r, row) in block.data().chunks_exact(end - start).enumerate() {
                out[r * vocab + start..r * vocab + end].copy_from_slice(row);
            }
        }
        Tensor::from_vec(vec![rows, vocab], out)
    }

    /// Ajoute `ids` au cache (prefill si plusieurs, decode si un seul) et
    /// renvoie le résiduel final `[T, hidden]` de ces tokens.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur séquence vide, token invalide, cache d'une autre
    /// config ou lecture.
    pub fn forward_cached(&self, cache: &mut OlalaCache, ids: &[usize]) -> Result<Tensor> {
        self.forward_cached_with(cache, ids, &mut |_, _, cpu| cpu())
    }

    /// [`Self::forward_cached`] dont le mélangeur de chaque couche passe par
    /// `hook(couche, entrée, mélangeur CPU)`, qui renvoie la sortie du
    /// mélangeur (après `mixer_proj`) : chemin GPU hybride ou observation.
    /// Une couche dont le crochet n'appelle pas le mélangeur CPU laisse son
    /// cache CPU intact.
    ///
    /// # Errors
    ///
    /// Mêmes erreurs que [`Self::forward_cached`], plus celles du crochet.
    pub(crate) fn forward_cached_with(
        &self,
        cache: &mut OlalaCache,
        ids: &[usize],
        hook: &mut MixerHook<'_>,
    ) -> Result<Tensor> {
        let c = &self.ckpt.config;
        if ids.is_empty() {
            return Err(InferError::Shape("séquence vide".into()));
        }
        if cache.layers.len() != c.layer_kinds.len() {
            return Err(InferError::Shape("cache d'une autre config".into()));
        }
        let mut x = self.embed(ids)?;
        for (layer, state) in cache.layers.iter_mut().enumerate() {
            let input = x;
            x = self
                .layer_with(
                    layer,
                    &input,
                    state,
                    cache.round,
                    &mut |w, s| attention_cached(c, w, &input, s),
                    hook,
                )?
                .hidden;
        }
        Ok(x)
    }

    /// Génération gloutonne de `steps` tokens avec cache : prefill de `ids`
    /// puis un pas de decode par token.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur séquence vide, token invalide ou lecture.
    pub fn greedy_cached(&self, ids: &[usize], steps: usize) -> Result<Vec<usize>> {
        let mut cache = OlalaCache::new(&self.ckpt.config);
        let mut out = Vec::with_capacity(steps);
        let mut input = ids.to_vec();
        for _ in 0..steps {
            let hidden = self.forward_cached(&mut cache, &input)?;
            let last = hidden.last_row()?.to_vec();
            let next = argmax(
                self.logits(&Tensor::from_vec(vec![1, last.len()], last)?)?
                    .data(),
            )?;
            out.push(next);
            input = vec![next];
        }
        Ok(out)
    }

    /// Logits du dernier token.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur token invalide ou lecture.
    pub fn last_logits(&self, ids: &[usize]) -> Result<Vec<f32>> {
        let states = self.hidden_states(ids)?;
        let last = states
            .last()
            .and_then(|h| h.last_row().ok())
            .ok_or_else(|| InferError::Shape("séquence vide".into()))?;
        Ok(self
            .logits(&Tensor::from_vec(vec![1, last.len()], last.to_vec())?)?
            .into_data())
    }

    /// Génération gloutonne de `steps` tokens, forward complet à chaque pas.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur token invalide ou lecture.
    pub fn greedy(&self, ids: &[usize], steps: usize) -> Result<Vec<usize>> {
        let mut seq = ids.to_vec();
        for _ in 0..steps {
            seq.push(argmax(&self.last_logits(&seq)?)?);
        }
        Ok(seq[ids.len()..].to_vec())
    }
}
