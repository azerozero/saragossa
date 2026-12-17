//! `olala` f32 CPU reference forward, layer by layer, with or without cache.
//!
//! Each layer is read, run, then freed; the routed experts are read one by
//! one and lm_head in blocks of rows. The cached path ([`OlalaCache`]) chains
//! the same computations row by row. [`OlalaCacheMode`] controls the Mamba
//! state written at a call boundary, independently of attention's bf16 casts.

use super::attention::{attention_cached, AttnState, AttnWeights};
#[cfg(test)]
use super::attention::{attention_with, FlipStats, ForcedQkv};
use super::mamba::{mamba, MambaState, MambaWeights, Writeback};
use super::moe::{moe, MoeOutput, MoeWeights};
use crate::qwen4_exp::math::{linear, silu};
use crate::qwen_loader::olala::{OlalaCheckpoint, OlalaConfig, OlalaLayerKind};
use crate::{InferError, Result, Tensor};

/// lm_head rows converted per block (≈ 150 MB f32 at hidden 1536).
const LM_HEAD_BLOCK_ROWS: usize = 25_600;

/// Mixer hook: `(layer, input [T, hidden], CPU mixer)` → mixer output
/// `[T, hidden]` (after `mixer_proj`).
pub(crate) type MixerHook<'a> =
    dyn FnMut(usize, &Tensor, &mut dyn FnMut() -> Result<Tensor>) -> Result<Tensor> + 'a;

/// Output of a layer.
pub struct OlalaLayerOutput {
    /// Residual `[T, hidden]` after the layer.
    pub hidden: Tensor,
    /// Minimal gap to the router's top-k threshold (biased score) over the tokens.
    pub route_margin: f32,
    /// Experts chosen per token (ascending indices).
    pub routes: Vec<Vec<usize>>,
    #[cfg(test)]
    pub(super) route_margins: Vec<f32>,
}

/// State of a layer.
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

/// Mamba cache semantics. Angle and SSM storage always use f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OlalaCacheMode {
    /// Keep the full forward's unreduced angles and f32 factors.
    Exact,
    /// PyTorch f32: reduce angles after a multi-token prefill, keep f32 k/x.
    TorchF32,
    /// Shipping session: also round k/x to bf16 after every call.
    UpstreamBf16,
}

impl OlalaCacheMode {
    pub(super) fn writeback(self, call_tokens: usize) -> Writeback {
        Writeback {
            reduce_angle: call_tokens > 1 && self != Self::Exact,
            bf16_factors: self == Self::UpstreamBf16,
        }
    }
}

/// Decode cache: Mamba states and sliding-window KV of each layer.
pub struct OlalaCache {
    layers: Vec<LayerCache>,
    mode: OlalaCacheMode,
}

impl OlalaCache {
    /// Empty cache, upstream roundings on.
    pub fn new(c: &OlalaConfig) -> Self {
        Self::with_mode(c, OlalaCacheMode::UpstreamBf16)
    }

    /// Empty cache with explicit Mamba state semantics.
    pub fn with_mode(c: &OlalaConfig, mode: OlalaCacheMode) -> Self {
        Self {
            layers: c
                .layer_kinds
                .iter()
                .map(|&k| LayerCache::new(c, k))
                .collect(),
            mode,
        }
    }

    /// Empty cache without rounding: decode reproduces the full forward bit for bit.
    #[cfg(test)]
    pub(crate) fn exact(c: &OlalaConfig) -> Self {
        Self::with_mode(c, OlalaCacheMode::Exact)
    }
}

fn argmax(logits: &[f32]) -> Result<usize> {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map(|(i, _)| i)
        .ok_or_else(|| InferError::Shape("empty vocabulary".into()))
}

/// f32 CPU reference on an HF `olala` checkpoint.
pub struct OlalaReference {
    ckpt: OlalaCheckpoint,
}

/// Geodesic update (`OlalaGeodesicNorm.forward`, modeling l. 1596-1617):
/// rotation of `x` toward the tangent component of `g`, angle
/// `min((min(|g_⊥|/|x|, π/4)·scale + bias)/(layer+1), π/4)`.
pub(crate) fn geodesic(
    x: &Tensor,
    g: &Tensor,
    scale: f32,
    bias: f32,
    layer: usize,
) -> Result<Tensor> {
    let (tokens, width) = x.as_matrix()?;
    if g.shape() != x.shape() {
        return Err(InferError::Shape("geodesic: mismatched shapes".into()));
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
    /// Wraps an open checkpoint.
    pub fn new(ckpt: OlalaCheckpoint) -> Self {
        Self { ckpt }
    }

    /// Underlying checkpoint.
    pub fn checkpoint(&self) -> &OlalaCheckpoint {
        &self.ckpt
    }

    /// L2-normalized embeddings (`normalize_embeddings_ngpt`): `[T, hidden]`.
    ///
    /// # Errors
    ///
    /// Returns an error if a token is outside the vocabulary or on a read failure.
    pub fn embed(&self, ids: &[usize]) -> Result<Tensor> {
        let c = &self.ckpt.config;
        let mut out = Vec::with_capacity(ids.len() * c.hidden);
        for &id in ids {
            if id >= c.vocab {
                return Err(InferError::Shape(format!(
                    "token {id} outside the vocabulary"
                )));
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

    /// Block `layer` on the residual `x` `[T, hidden]`.
    ///
    /// # Errors
    ///
    /// Returns an error if the layer does not exist or on a read failure.
    pub fn layer(&self, layer: usize, x: &Tensor) -> Result<OlalaLayerOutput> {
        let c = &self.ckpt.config;
        let kind = *c
            .layer_kinds
            .get(layer)
            .ok_or_else(|| InferError::Shape(format!("layer {layer} missing")))?;
        let mut cache = LayerCache::new(c, kind);
        self.layer_with(
            layer,
            x,
            &mut cache,
            Writeback::default(),
            &mut |w, s| attention_cached(c, w, x, s),
            &mut |_, _, cpu| cpu(),
        )
    }

    /// [`Self::layer`] with forced bf16 `q/k/v` and rounding flips counted.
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
            Writeback::default(),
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
        writeback: Writeback,
        attn: &mut dyn FnMut(&AttnWeights, &mut AttnState) -> Result<Tensor>,
        hook: &mut MixerHook<'_>,
    ) -> Result<OlalaLayerOutput> {
        let c = &self.ckpt.config;
        let l = format!("model.layers.{layer}.");
        let mixer = format!("{l}mixer.");
        let mut cpu = || -> Result<Tensor> {
            let y = match &mut *cache {
                LayerCache::Mamba(state) => {
                    mamba(c, &self.mamba_weights(&mixer)?, x, state, writeback)?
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

    /// End of block `layer` after the mixer: geodesic, MoE, geodesic,
    /// starting from the input `x` and the mixer output `y` (`[T, hidden]`).
    ///
    /// # Errors
    ///
    /// Returns an error on a shape mismatch or read failure.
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
            #[cfg(test)]
            route_margins: out.margins,
        })
    }

    /// MoE of layer `layer` on `x` `[T, hidden]`.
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

    /// Hidden states `[embeddings, layer 0 output, …, final output]`, like
    /// `output_hidden_states` (without `final_norm`).
    ///
    /// # Errors
    ///
    /// Returns an error on an invalid token or read failure.
    pub fn hidden_states(&self, ids: &[usize]) -> Result<Vec<Tensor>> {
        let mut states = vec![self.embed(ids)?];
        for layer in 0..self.ckpt.config.layer_kinds.len() {
            let next = self.layer(layer, &states[layer])?.hidden;
            states.push(next);
        }
        Ok(states)
    }

    /// Logits `[n, vocab]` of the rows of `hidden` `[n, hidden]`.
    ///
    /// # Errors
    ///
    /// Returns an error on a shape mismatch or read failure.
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

    /// Appends `ids` to the cache (prefill if several, decode if one) and
    /// returns the final residual `[T, hidden]` of these tokens.
    ///
    /// # Errors
    ///
    /// Returns an error on an empty sequence, an invalid token, a cache from another
    /// config or a read failure.
    pub fn forward_cached(&self, cache: &mut OlalaCache, ids: &[usize]) -> Result<Tensor> {
        self.forward_cached_with(cache, ids, &mut |_, _, cpu| cpu())
    }

    /// [`Self::forward_cached`] whose per-layer mixer goes through
    /// `hook(layer, input, CPU mixer)`, which returns the mixer output
    /// (after `mixer_proj`): hybrid GPU path or observation.
    /// A layer whose hook does not call the CPU mixer leaves its
    /// CPU cache untouched.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::forward_cached`], plus those of the hook.
    pub(crate) fn forward_cached_with(
        &self,
        cache: &mut OlalaCache,
        ids: &[usize],
        hook: &mut MixerHook<'_>,
    ) -> Result<Tensor> {
        self.forward_cached_part(cache, ids, Some(ids.len()), hook, |_, _| {})
    }

    /// Only the last part receives the logical call length. In particular a
    /// one-row tail of a multi-row prefill must still reduce its angles.
    pub(super) fn forward_cached_part(
        &self,
        cache: &mut OlalaCache,
        ids: &[usize],
        end_of_call: Option<usize>,
        hook: &mut MixerHook<'_>,
        mut observe: impl FnMut(usize, &OlalaLayerOutput),
    ) -> Result<Tensor> {
        let c = &self.ckpt.config;
        if ids.is_empty() {
            return Err(InferError::Shape("empty sequence".into()));
        }
        if cache.layers.len() != c.layer_kinds.len() {
            return Err(InferError::Shape("cache from another config".into()));
        }
        let mut x = self.embed(ids)?;
        let writeback = end_of_call
            .map(|n| cache.mode.writeback(n))
            .unwrap_or_default();
        for (layer, state) in cache.layers.iter_mut().enumerate() {
            let input = x;
            let output = self.layer_with(
                layer,
                &input,
                state,
                writeback,
                &mut |w, s| attention_cached(c, w, &input, s),
                hook,
            )?;
            observe(layer, &output);
            x = output.hidden;
        }
        Ok(x)
    }

    /// Greedy generation of `steps` tokens with cache: prefill of `ids`
    /// then one decode step per token.
    ///
    /// # Errors
    ///
    /// Returns an error on an empty sequence, an invalid token or a read failure.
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

    /// Logits of the last token.
    ///
    /// # Errors
    ///
    /// Returns an error on an invalid token or read failure.
    pub fn last_logits(&self, ids: &[usize]) -> Result<Vec<f32>> {
        let states = self.hidden_states(ids)?;
        let last = states
            .last()
            .and_then(|h| h.last_row().ok())
            .ok_or_else(|| InferError::Shape("empty sequence".into()))?;
        Ok(self
            .logits(&Tensor::from_vec(vec![1, last.len()], last.to_vec())?)?
            .into_data())
    }

    /// Greedy generation of `steps` tokens, full forward at each step.
    ///
    /// # Errors
    ///
    /// Returns an error on an invalid token or read failure.
    pub fn greedy(&self, ids: &[usize], steps: usize) -> Result<Vec<usize>> {
        let mut seq = ids.to_vec();
        for _ in 0..steps {
            seq.push(argmax(&self.last_logits(&seq)?)?);
        }
        Ok(seq[ids.len()..].to_vec())
    }
}
