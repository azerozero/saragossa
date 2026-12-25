//! Layer-by-layer, uncached f32 CPU reference forward for `qwen4_exp`.
//!
//! Each layer is read, run, then released: dense weights dequantized to
//! f32 for the current layer only, experts dequantized one by one, lm_head
//! in blocks of rows, and embedding limited to the rows needed.

use super::attention::{qsa, QsaDims, QsaWeights};
use super::math::linear;
use super::moe::{moe, MoeWeights};
use super::ngram::ngram_ids;
use super::ple::{ple, PleWeights};
use super::residual::{combine, GatedResidual};
use crate::linear_attention::{LinearAttention, LinearAttentionConfig, LinearAttentionWeights};
use crate::qwen_loader::qwen4_exp::{Qwen4ExpCheckpoint, Qwen4ExpLayerKind};
use crate::{InferError, Linear, Result, Tensor};

/// lm_head rows dequantized per block (≈ 256 MB f32 at hidden 2560).
const LM_HEAD_BLOCK_ROWS: usize = 25_600;

/// SGLang captures the attention HC input at the layer after each declared tap.
pub const DFLASH_TAP_LAYER_OFFSET: usize = 1;

pub(crate) fn dflash_capture_layers(taps: &[usize], layers: usize) -> Result<Vec<usize>> {
    if taps.is_empty() {
        return Err(InferError::Config("DFlash target taps are empty".into()));
    }
    taps.iter()
        .enumerate()
        .map(|(slot, &tap)| {
            if taps[..slot].contains(&tap) {
                return Err(InferError::Config(format!("duplicate DFlash tap {tap}")));
            }
            tap.checked_add(DFLASH_TAP_LAYER_OFFSET)
                .filter(|&layer| layer < layers)
                .ok_or_else(|| {
                    InferError::Config(format!(
                        "DFlash tap {tap} needs the following layer in a {layers}-layer target"
                    ))
                })
        })
        .collect()
}

/// Output of a layer and selection traces.
pub struct LayerOutput {
    /// Widened residual `[T, hc·hidden]` after the layer.
    pub hidden: Tensor,
    /// Attention HC mixed input `[T, hidden]`, before attention (DFlash tap).
    pub attention_input: Tensor,
    /// Routed experts per token (sorted sets).
    pub routing: Vec<Vec<usize>>,
    /// Probability gap to the router's top-k threshold, per token.
    pub routing_margins: Vec<f32>,
    /// Logit gap at the router top-k threshold, per token (the space the
    /// Metal top-k ranks).
    pub routing_logit_margins: Vec<f32>,
    /// `(k-th, (k+1)-th)` experts at the top-k threshold, per token.
    pub routing_boundary: Vec<(usize, usize)>,
    /// QSA trace (attention layers only).
    pub qsa: Option<QsaTrace>,
}

/// Own selection of the indexer (sorted tokens) and block scores per query.
pub struct QsaTrace {
    pub selected: Vec<Vec<usize>>,
    pub scores: Vec<Vec<f32>>,
}

/// f32 CPU reference on a q4e8 checkpoint.
pub struct Qwen4ExpReference {
    ckpt: Qwen4ExpCheckpoint,
}

fn vector(data: Vec<f32>) -> Result<Tensor> {
    Tensor::from_vec(vec![data.len()], data)
}

fn tensor(rows: usize, cols: usize, data: Vec<f32>) -> Result<Tensor> {
    Tensor::from_vec(vec![rows, cols], data)
}

impl Qwen4ExpReference {
    /// Wraps an open checkpoint.
    pub fn new(ckpt: Qwen4ExpCheckpoint) -> Self {
        Self { ckpt }
    }

    /// Number of blocks kept by the QSA indexer (`budget / compress`).
    pub fn budget_blocks(&self) -> usize {
        let c = &self.ckpt.config;
        c.indexer_budget / c.indexer_compress
    }

    /// Block size of the QSA indexer.
    pub fn compress(&self) -> usize {
        self.ckpt.config.indexer_compress
    }

    /// Underlying checkpoint.
    pub fn checkpoint(&self) -> &Qwen4ExpCheckpoint {
        &self.ckpt
    }

    /// Embedding repeated over the `hc` streams: `[T, hc·hidden]`.
    ///
    /// # Errors
    ///
    /// Returns an error if a token is outside the vocabulary or on a read failure.
    pub fn embed(&self, ids: &[usize]) -> Result<Tensor> {
        let c = &self.ckpt.config;
        let rows = self.embed_rows(ids)?;
        let mut out = Vec::with_capacity(ids.len() * c.hc_width());
        for row in rows.data().chunks_exact(c.hidden) {
            for _ in 0..c.hc_count {
                out.extend_from_slice(row);
            }
        }
        tensor(ids.len(), c.hc_width(), out)
    }

    /// Embedding rows `[T, hidden]` (a single stream).
    ///
    /// # Errors
    ///
    /// Returns an error if a token is outside the vocabulary or on a read failure.
    pub(crate) fn embed_rows(&self, ids: &[usize]) -> Result<Tensor> {
        Self::embed_checkpoint_rows(&self.ckpt, ids)
    }

    pub(crate) fn embed_checkpoint_rows(
        ckpt: &Qwen4ExpCheckpoint,
        ids: &[usize],
    ) -> Result<Tensor> {
        let c = &ckpt.config;
        let base = Qwen4ExpCheckpoint::trunk("embed_tokens");
        let mut out = Vec::with_capacity(ids.len() * c.hidden);
        for &id in ids {
            if id >= c.vocab {
                return Err(InferError::Shape(format!(
                    "token {id} outside the vocabulary"
                )));
            }
            out.extend_from_slice(ckpt.affine_rows(&base, None, id..id + 1)?.data());
        }
        tensor(ids.len(), c.hidden, out)
    }

    pub(super) fn residual(&self, prefix: &str, inject: bool) -> Result<GatedResidual> {
        let c = &self.ckpt.config;
        Ok(GatedResidual {
            norm: self.ckpt.floats(&format!("{prefix}hc_norm.weight"))?,
            down: self
                .ckpt
                .affine(&format!("{prefix}input_mix_weight_down"))?,
            up: self.ckpt.affine(&format!("{prefix}input_mix_weight_up"))?,
            inject: if inject {
                Some(tensor(
                    c.hc_count,
                    c.hc_width(),
                    self.ckpt
                        .floats(&format!("{prefix}block_inject_weight.weight"))?,
                )?)
            } else {
                None
            },
        })
    }

    /// Isolate the DFlash tap from earlier layers using the post-PLE GPU streams.
    #[cfg(all(test, gpu_metal, feature = "devtools"))]
    pub(crate) fn attention_hc_input(&self, layer: usize, h: &Tensor) -> Result<Tensor> {
        let c = &self.ckpt.config;
        let prefix = Qwen4ExpCheckpoint::layer_prefix(layer);
        let hc = self.residual(&format!("{prefix}attn_hyper_connection."), false)?;
        Ok(hc.mix(h, c.hc_count, c.hidden, c.rms_eps)?.input)
    }

    fn deltanet(&self, prefix: &str, x: &Tensor) -> Result<Tensor> {
        let c = &self.ckpt.config;
        let l = format!("{prefix}linear_attn.");
        let dense = |name: &str, rows: usize| -> Result<Linear> {
            Linear::new(
                tensor(rows, c.hidden, self.ckpt.floats(&format!("{l}{name}"))?)?,
                None,
            )
        };
        let conv_dim =
            2 * c.linear_key_heads * c.linear_key_dim + c.linear_value_heads * c.linear_value_dim;
        let weights = LinearAttentionWeights {
            in_proj_qkv: Linear::new(self.ckpt.affine(&format!("{l}in_proj_qkv"))?, None)?,
            in_proj_z: Linear::new(self.ckpt.affine(&format!("{l}in_proj_z"))?, None)?,
            in_proj_b: dense("in_proj_b.weight", c.linear_value_heads)?,
            in_proj_a: dense("in_proj_a.weight", c.linear_value_heads)?,
            out_proj: Linear::new(self.ckpt.affine(&format!("{l}out_proj"))?, None)?,
            conv1d_weight: Tensor::from_vec(
                vec![conv_dim, 1, c.conv_kernel],
                self.ckpt.floats(&format!("{l}conv1d.weight"))?,
            )?,
            a_log: vector(self.ckpt.floats(&format!("{l}A_log"))?)?,
            dt_bias: vector(self.ckpt.floats(&format!("{l}dt_bias"))?)?,
            // Direct gain `w` (Qwen4ExpTextRMSNormGated), no added 1.
            norm_weight: vector(self.ckpt.floats(&format!("{l}norm.weight"))?)?,
        };
        let config = LinearAttentionConfig {
            num_key_heads: c.linear_key_heads,
            num_value_heads: c.linear_value_heads,
            key_head_dim: c.linear_key_dim,
            value_head_dim: c.linear_value_dim,
            conv_kernel_dim: c.conv_kernel,
            rms_eps: c.rms_eps,
        };
        LinearAttention::new(weights).forward_flash_next_cpu(config, x, c.sigmoid_output_gate)
    }

    /// QSA attention alone of layer `index` on `x` `[T, hidden]` (oracle).
    ///
    /// # Errors
    ///
    /// Returns an error on a read or shape failure, or if the layer is not QSA.
    #[cfg(all(test, feature = "devtools"))]
    pub(crate) fn attention_layer(
        &self,
        index: usize,
        x: &Tensor,
        forced: Option<&[Vec<usize>]>,
    ) -> Result<(Tensor, QsaTrace)> {
        if self.ckpt.config.layer_kinds.get(index) != Some(&Qwen4ExpLayerKind::Full) {
            return Err(InferError::Config(format!(
                "layer {index}: no QSA attention"
            )));
        }
        self.attention(&Qwen4ExpCheckpoint::layer_prefix(index), x, forced)
    }

    fn attention(
        &self,
        prefix: &str,
        x: &Tensor,
        forced: Option<&[Vec<usize>]>,
    ) -> Result<(Tensor, QsaTrace)> {
        let c = &self.ckpt.config;
        let a = format!("{prefix}self_attn.");
        let w = QsaWeights {
            q_proj: self.ckpt.affine(&format!("{a}q_proj"))?,
            k_proj: self.ckpt.affine(&format!("{a}k_proj"))?,
            v_proj: self.ckpt.affine(&format!("{a}v_proj"))?,
            o_proj: self.ckpt.affine(&format!("{a}o_proj"))?,
            q_norm: self.ckpt.floats(&format!("{a}q_norm.weight"))?,
            k_norm: self.ckpt.floats(&format!("{a}k_norm.weight"))?,
            index_qk: tensor(
                (c.indexer_heads + 1) * c.indexer_head_dim,
                c.hidden,
                self.ckpt
                    .floats(&format!("{a}indexer.index_qk_proj.weight"))?,
            )?,
            index_q_norm: self
                .ckpt
                .floats(&format!("{a}indexer.q_layernorm.weight"))?,
            index_k_norm: self
                .ckpt
                .floats(&format!("{a}indexer.k_layernorm.weight"))?,
        };
        let d = QsaDims {
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            rotary_dim: c.rotary_dim,
            rope_theta: c.rope_theta,
            index_heads: c.indexer_heads,
            index_head_dim: c.indexer_head_dim,
            budget: c.indexer_budget,
            compress: c.indexer_compress,
            eps: c.rms_eps,
        };
        let out = qsa(x, &w, d, forced)?;
        Ok((
            out.output,
            QsaTrace {
                selected: out.selected,
                scores: out.scores,
            },
        ))
    }

    fn ple_contribution(&self, prefix: &str, h: &Tensor, ids: &[usize]) -> Result<Tensor> {
        let c = &self.ckpt.config;
        let p = &self.ckpt.ngram_params;
        let tokens: Vec<u64> = ids.iter().map(|&t| t as u64).collect();
        let rows = ngram_ids(
            &tokens,
            c.eos,
            c.ngram_size,
            c.heads_per_ngram,
            &p.multipliers,
            &p.vocab_sizes,
            &p.offsets,
        );
        let embeddings = tensor(ids.len(), c.ple_dim, self.ckpt.ngram_rows(&rows)?)?;
        let e = format!("{prefix}ple.");
        let w = PleWeights {
            key_proj: self.ckpt.affine(&format!("{e}key_proj"))?,
            value_proj: self.ckpt.affine(&format!("{e}value_proj"))?,
            norm_key: self.ckpt.floats(&format!("{e}norm_key.weight"))?,
            norm_query: self.ckpt.floats(&format!("{e}norm_query.weight"))?,
            norm_conv: self.ckpt.floats(&format!("{e}norm_conv.weight"))?,
            conv: self.ckpt.floats(&format!("{e}conv1d.weight"))?,
            kernel: c.ple_conv_kernel,
            dilation: c.ngram_size,
        };
        ple(h, &embeddings, &w, c.hc_count, c.hidden, c.rms_eps)
    }

    fn moe_block(
        &self,
        prefix: &str,
        x: &Tensor,
        forced: Option<&[Option<Vec<usize>>]>,
    ) -> Result<super::moe::MoeOutput> {
        let c = &self.ckpt.config;
        let m = format!("{prefix}mlp.");
        let w = MoeWeights {
            router: tensor(
                c.experts,
                c.hidden,
                self.ckpt.floats(&format!("{m}gate.weight"))?,
            )?,
            shared_gate: self.ckpt.affine(&format!("{m}shared_expert.gate_proj"))?,
            shared_up: self.ckpt.affine(&format!("{m}shared_expert.up_proj"))?,
            shared_down: self.ckpt.affine(&format!("{m}shared_expert.down_proj"))?,
            shared_expert_gate: tensor(
                1,
                c.hidden,
                self.ckpt.floats(&format!("{m}shared_expert_gate.weight"))?,
            )?,
            top_k: c.top_k,
            norm_topk_prob: c.norm_topk_prob,
        };
        let out = moe(x, &w, forced, |e| {
            Ok((
                self.ckpt.expert(&format!("{m}switch_mlp.gate_proj"), e)?,
                self.ckpt.expert(&format!("{m}switch_mlp.up_proj"), e)?,
                self.ckpt.expert(&format!("{m}switch_mlp.down_proj"), e)?,
            ))
        })?;
        Ok(out)
    }

    /// A complete layer on `h` (`[T, hc·hidden]`), weights read then released.
    ///
    /// # Errors
    ///
    /// Returns an error on a read or shape failure.
    pub fn layer(&self, index: usize, h: &Tensor, ids: &[usize]) -> Result<LayerOutput> {
        self.layer_with_selection(index, h, ids, None)
    }

    /// Like [`Self::layer`], with a forced QSA selection (oracle).
    ///
    /// # Errors
    ///
    /// Returns an error on a read or shape failure, or if the selection is not causal.
    pub fn layer_with_selection(
        &self,
        index: usize,
        h: &Tensor,
        ids: &[usize],
        forced: Option<&[Vec<usize>]>,
    ) -> Result<LayerOutput> {
        self.layer_forced(index, h, ids, forced, None)
    }

    /// Like [`Self::layer_with_selection`], plus forced experts
    /// per token (`Some(set)` at the oracle's near-ties).
    ///
    /// # Errors
    ///
    /// Returns an error on a read or shape failure, or if the selection is not causal.
    pub(crate) fn layer_forced(
        &self,
        index: usize,
        h: &Tensor,
        ids: &[usize],
        forced: Option<&[Vec<usize>]>,
        forced_routing: Option<&[Option<Vec<usize>>]>,
    ) -> Result<LayerOutput> {
        let c = &self.ckpt.config;
        let kind = *c
            .layer_kinds
            .get(index)
            .ok_or_else(|| InferError::Shape(format!("layer {index} outside the model")))?;
        let prefix = Qwen4ExpCheckpoint::layer_prefix(index);
        let ple = (index == c.ple_layer).then_some(ids);
        self.layer_at(&prefix, kind, ple, h, forced, forced_routing)
    }

    /// Layer `prefix` (trunk or MTP) on `h`, PLE added if `ple` carries the
    /// tokens of the sequence.
    pub(super) fn layer_at(
        &self,
        prefix: &str,
        kind: Qwen4ExpLayerKind,
        ple: Option<&[usize]>,
        h: &Tensor,
        forced: Option<&[Vec<usize>]>,
        forced_routing: Option<&[Option<Vec<usize>>]>,
    ) -> Result<LayerOutput> {
        let c = &self.ckpt.config;
        let mut h = h.clone();
        if let Some(ids) = ple {
            // PLE added to the streams BEFORE the attention hyper-connection.
            h = h.add(&self.ple_contribution(prefix, &h, ids)?)?;
        }
        let attn_hc = self.residual(&format!("{prefix}attn_hyper_connection."), true)?;
        let mixed = attn_hc.mix(&h, c.hc_count, c.hidden, c.rms_eps)?;
        let (branch, selected) = match kind {
            Qwen4ExpLayerKind::Linear => (self.deltanet(prefix, &mixed.input)?, None),
            Qwen4ExpLayerKind::Full => {
                let (out, trace) = self.attention(prefix, &mixed.input, forced)?;
                (out, Some(trace))
            }
        };
        let attention_input = mixed.input;
        let inject = mixed
            .inject
            .ok_or_else(|| InferError::Config("hyper-connection without injection".to_string()))?;
        let h = combine(&h, &branch, &inject, c.hc_count)?;
        let mlp_hc = self.residual(&format!("{prefix}mlp_hyper_connection."), true)?;
        let mixed = mlp_hc.mix(&h, c.hc_count, c.hidden, c.rms_eps)?;
        let moe_out = self.moe_block(prefix, &mixed.input, forced_routing)?;
        let inject = mixed
            .inject
            .ok_or_else(|| InferError::Config("hyper-connection without injection".to_string()))?;
        Ok(LayerOutput {
            hidden: combine(&h, &moe_out.output, &inject, c.hc_count)?,
            attention_input,
            routing: moe_out.routing,
            routing_margins: moe_out.margins,
            routing_logit_margins: moe_out.logit_margins,
            routing_boundary: moe_out.boundary,
            qsa: selected,
        })
    }

    /// Final mixer (no injection or extra norm): `[T, hidden]`.
    ///
    /// # Errors
    ///
    /// Returns an error on a read or shape failure.
    pub fn final_mixer(&self, h: &Tensor) -> Result<Tensor> {
        self.head_mixer(&Qwen4ExpCheckpoint::trunk("hyper_connection_mixer."), h)
    }

    /// Head mixer `prefix` (no injection) on `h`: `[T, hidden]`.
    pub(super) fn head_mixer(&self, prefix: &str, h: &Tensor) -> Result<Tensor> {
        let c = &self.ckpt.config;
        let mixer = self.residual(prefix, false)?;
        Ok(mixer.mix(h, c.hc_count, c.hidden, c.rms_eps)?.input)
    }

    /// Full uncached forward: embedding, layers, final mixer, logits.
    ///
    /// # Errors
    ///
    /// Returns an error on a read or shape failure.
    pub fn forward_logits(&self, ids: &[usize]) -> Result<Tensor> {
        let mut h = self.embed(ids)?;
        for index in 0..self.ckpt.config.layer_kinds.len() {
            h = self.layer(index, &h, ids)?.hidden;
        }
        let final_hidden = self.final_mixer(&h)?;
        self.logits(&final_hidden)
    }

    /// Captures the attention HC inputs in declared tap order, packed as
    /// `[rows, taps * hidden]`. Prompt rows use the same capture convention.
    ///
    /// # Errors
    /// Returns an error for invalid taps, tokens, weights or shapes.
    pub fn dflash_taps(&self, ids: &[usize], taps: &[usize]) -> Result<Tensor> {
        let c = &self.ckpt.config;
        let layers = dflash_capture_layers(taps, c.layer_kinds.len())?;
        let width = taps.len() * c.hidden;
        let mut packed = vec![0.0; ids.len() * width];
        let mut h = self.embed(ids)?;
        for index in 0..c.layer_kinds.len() {
            let output = self.layer(index, &h, ids)?;
            if let Some(slot) = layers.iter().position(|&layer| layer == index) {
                for (row, input) in output
                    .attention_input
                    .data()
                    .chunks_exact(c.hidden)
                    .enumerate()
                {
                    let start = row * width + slot * c.hidden;
                    packed[start..start + c.hidden].copy_from_slice(input);
                }
            }
            h = output.hidden;
            if layers.iter().all(|&layer| layer <= index) {
                break;
            }
        }
        tensor(ids.len(), width, packed)
    }

    /// Greedy reference generation on already tokenized ids.
    /// The length is fixed, even if EOS is emitted, to compare two engines.
    ///
    /// # Errors
    ///
    /// Returns an error if the prompt is empty or the forward fails.
    pub fn greedy_ids(&self, prompt: &[usize], count: usize) -> Result<Vec<usize>> {
        if prompt.is_empty() {
            return Err(crate::InferError::Config("empty Qwen4 prompt".into()));
        }
        let mut sequence = prompt.to_vec();
        for _ in 0..count {
            let logits = self.forward_logits(&sequence)?;
            sequence.push(crate::argmax(logits.last_row()?)?);
        }
        Ok(sequence.split_off(prompt.len()))
    }

    /// Logits `[T, vocab]`, lm_head dequantized in blocks of rows.
    ///
    /// # Errors
    ///
    /// Returns an error on a read or shape failure.
    pub fn logits(&self, final_hidden: &Tensor) -> Result<Tensor> {
        Self::checkpoint_logits(&self.ckpt, final_hidden)
    }

    pub(crate) fn checkpoint_logits(
        ckpt: &Qwen4ExpCheckpoint,
        final_hidden: &Tensor,
    ) -> Result<Tensor> {
        let c = &ckpt.config;
        let (tokens, _) = final_hidden.as_matrix()?;
        let mut out = vec![0.0_f32; tokens * c.vocab];
        let mut start = 0;
        while start < c.vocab {
            let end = (start + LM_HEAD_BLOCK_ROWS).min(c.vocab);
            let block = ckpt.affine_rows(Qwen4ExpCheckpoint::lm_head(), None, start..end)?;
            let part = linear(final_hidden, &block)?;
            for t in 0..tokens {
                out[t * c.vocab + start..t * c.vocab + end]
                    .copy_from_slice(&part.data()[t * (end - start)..(t + 1) * (end - start)]);
            }
            start = end;
        }
        tensor(tokens, c.vocab, out)
    }
}
