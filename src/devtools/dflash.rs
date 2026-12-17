//! Validation and loading of DFlash draft checkpoints.

use crate::{
    catalog::read_safetensors_keys, rms_norm, ForwardRuntime, GatedMlp, InferError, Linear,
    ModelConfig, Result, Tensor,
};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[path = "dflash/codebook.rs"]
mod codebook;
#[path = "dflash/discover.rs"]
mod discover;
#[path = "dflash/weights.rs"]
mod weights;
pub use codebook::DFlashCodebook;
pub use discover::{
    dflash_beats_mtp, first_loadable, resolve_dflash_draft, DraftResolution, DFLASH_DRAFT_DIR_ENV,
    DFLASH_SIBLING_DIR, DFLASH_SKIPPED_NOTE,
};
use weights::DraftWeights;

/// Target dimensions needed by the drafter, independent of the decoder family.
#[derive(Debug, Clone, Copy)]
pub struct DFlashTarget {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
}

impl From<&ModelConfig> for DFlashTarget {
    fn from(target: &ModelConfig) -> Self {
        Self {
            hidden_size: target.hidden_size,
            num_hidden_layers: target.num_hidden_layers,
            vocab_size: target.vocab_size,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DFlashDraftInfo {
    /// Root directory of the DFlash draft.
    pub draft_dir: PathBuf,
    /// Main weights file of the draft.
    pub weight_path: PathBuf,
    /// Number of tensors present in the draft checkpoint.
    pub tensor_count: usize,
    /// Speculative block size declared by the draft.
    pub block_size: usize,
    /// Mask token used to fill the tail of the block.
    pub mask_token_id: usize,
    /// Trunk layers whose hidden states feed the draft.
    pub target_layer_ids: Vec<usize>,
    /// Number of layers of the draft mini-decoder.
    pub num_hidden_layers: usize,
    /// Hidden dimension of the draft.
    pub hidden_size: usize,
    /// Hidden dimension of the draft's dense MLP.
    pub intermediate_size: usize,
    /// Number of Q heads of the draft.
    pub num_attention_heads: usize,
    /// Number of KV heads of the draft.
    pub num_key_value_heads: usize,
    /// Dimension of one attention head.
    pub head_dim: usize,
    /// RMSNorm epsilon of the draft.
    pub rms_norm_eps: f32,
    /// RoPE base of the draft.
    pub rope_theta: f32,
    /// Attention type of each draft layer.
    pub layer_types: Vec<String>,
    /// Window of the `sliding_attention` layers.
    pub sliding_window: Option<usize>,
    /// Vocabulary size declared by the draft (selector codebooks).
    pub vocab_size: usize,
    /// DFlash 2: taps of the causal convolution around each sublayer (0 = DFlash 1).
    pub conv_kernel_size: usize,
    /// DFlash 2: channels sharing one dynamic kernel.
    pub conv_group_size: usize,
    /// DFlash 2: rank of the candidate selector transition.
    pub selector_rank: usize,
    /// DFlash 2: unary candidates reranked per position.
    pub selector_top_k: usize,
}

/// Affine quantization applied to the draft projections at load time
/// (fc, q/k/v/o, gate/up/down, dynamic kernels). Norms, static kernels and
/// selector stay in f32; codebooks become bf16 when exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlashQuant {
    pub group_size: usize,
    pub bits: usize,
}

impl DFlashQuant {
    /// `SARAGOSSA_RUST_DFLASH_QUANT_BITS`: absent or `0` -> unquantized; `4` or `8` ->
    /// affine in groups of 64 (format of the trunk's u4/u8 gs64 kernels).
    ///
    /// # Errors
    ///
    /// Returns an error if the variable is neither empty, nor `0`, `4` or `8`.
    pub fn from_env() -> Result<Option<Self>> {
        match crate::runtime_flags::env_var("SARAGOSSA_RUST_DFLASH_QUANT_BITS") {
            None => Ok(None),
            Some(value) => match value.trim() {
                "" | "0" => Ok(None),
                "4" => Ok(Some(Self {
                    group_size: 64,
                    bits: 4,
                })),
                "8" => Ok(Some(Self {
                    group_size: 64,
                    bits: 8,
                })),
                other => Err(InferError::Config(format!(
                    "SARAGOSSA_RUST_DFLASH_QUANT_BITS={other}: expected 0, 4 or 8"
                ))),
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct DFlashDraft {
    #[cfg(feature = "devtools")]
    pub(crate) snapshot_sources: crate::decoder::SnapshotSources,
    pub info: DFlashDraftInfo,
    /// Quantization applied to the projections (None: native bf16 on Metal, f32 on CPU).
    pub quant: Option<DFlashQuant>,
    pub hidden_norm: Tensor,
    pub fc: Linear,
    pub layers: Vec<DFlashDraftLayer>,
    pub norm: Tensor,
    /// DFlash 2: candidate selector (absent in DFlash 1: argmax per position).
    pub selector: Option<DFlashSelector>,
}

/// DFlash 2: grouped causal convolution with a dynamic kernel around a sublayer.
/// `prepare` convolves the input (kernel 0), `finish` the output (kernel 1) with the
/// dynamic kernel produced at the input. Zero-filled at the start of the block: never crosses
/// the anchor/block boundary.
#[derive(Debug, Clone)]
pub struct DFlashConv {
    /// `[2, kernel_size, hidden]`: static input (0) and output (1) kernels.
    pub base_kernel: Tensor,
    /// `[2 * kernel_size * groups, hidden]`: per-token dynamic kernels.
    pub kernel_projection: Linear,
    pub kernel_size: usize,
    pub group_size: usize,
}

/// DFlash 2: reranking of the unary `top_k` candidates by a transition score
/// of rank `rank`: `unary + <pred[previous] ⊙ proj(h), succ[candidate]>`.
#[derive(Debug, Clone)]
pub struct DFlashSelector {
    /// `[rank, hidden]`.
    pub hidden_projection: Linear,
    /// `[vocab, rank]`.
    pub predecessor_codebook: DFlashCodebook,
    /// `[vocab, rank]`.
    pub successor_codebook: DFlashCodebook,
    pub rank: usize,
    pub top_k: usize,
}

#[derive(Debug, Clone)]
pub struct DFlashDraftLayer {
    pub input_norm: Tensor,
    pub attention: DFlashAttentionWeights,
    pub post_attention_norm: Tensor,
    pub mlp: GatedMlp,
    pub attention_conv: Option<DFlashConv>,
    pub mlp_conv: Option<DFlashConv>,
}

#[derive(Debug, Clone)]
pub struct DFlashAttentionWeights {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

impl DFlashDraft {
    /// Projects the target trunk hidden states into the compact DFlash context.
    ///
    /// The expected input is a `[seq, target_layers * hidden]` matrix,
    /// i.e. the hidden states of the target layers concatenated per token.
    ///
    /// # Errors
    ///
    /// Returns an error if the shape does not match the draft or if the
    /// projection fails on the given runtime.
    pub fn project_target_hidden(
        &self,
        target_hidden: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        let (_, cols) = target_hidden.as_matrix()?;
        let expected_cols = self
            .info
            .target_layer_ids
            .len()
            .checked_mul(self.info.hidden_size)
            .ok_or_else(|| InferError::Shape("DFlash draft target hidden overflow".to_string()))?;
        if cols != expected_cols {
            return Err(InferError::Dimension(format!(
                "DFlash draft target_hidden expected [seq,{expected_cols}], got {:?}",
                target_hidden.shape()
            )));
        }
        let projected = self.fc.forward_with_runtime(target_hidden, runtime)?;
        rms_norm(&projected, &self.hidden_norm, self.info.rms_norm_eps)
    }

    /// Runs the DFlash mini-decoder on a block of noised tokens.
    ///
    /// The input `noise_embedding` is `[block, hidden]`, and `draft_context`
    /// is `[ctx, hidden]`, already projected by [`Self::project_target_hidden`].
    /// This cache-less CPU path serves as a functional oracle before the Metal port.
    ///
    /// # Errors
    ///
    /// Returns an error if a shape diverges or if a sub-block fails.
    pub fn forward_projected_context(
        &self,
        noise_embedding: &Tensor,
        draft_context: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        expect_matrix_cols(
            noise_embedding,
            self.info.hidden_size,
            "draft noise_embedding",
        )?;
        expect_matrix_cols(draft_context, self.info.hidden_size, "draft_context")?;
        let mut hidden = noise_embedding.clone();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward(&self.info, layer_idx, &hidden, draft_context, runtime)?;
        }
        rms_norm(&hidden, &self.norm, self.info.rms_norm_eps)
    }
}

impl DFlashDraftLayer {
    fn forward(
        &self,
        info: &DFlashDraftInfo,
        layer_idx: usize,
        hidden_states: &Tensor,
        draft_context: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        let normed = rms_norm(hidden_states, &self.input_norm, info.rms_norm_eps)?;
        let (attn_in, attn_dynamic) = match &self.attention_conv {
            Some(conv) => conv.prepare(&normed, runtime)?,
            None => (normed, Vec::new()),
        };
        let mut attn_out =
            self.attention
                .forward(info, layer_idx, &attn_in, draft_context, runtime)?;
        if let Some(conv) = &self.attention_conv {
            attn_out = conv.finish(&attn_out, &attn_dynamic)?;
        }
        let attention_state = hidden_states.add(&attn_out)?;
        let mlp_normed = rms_norm(
            &attention_state,
            &self.post_attention_norm,
            info.rms_norm_eps,
        )?;
        let (mlp_input, mlp_dynamic) = match &self.mlp_conv {
            Some(conv) => conv.prepare(&mlp_normed, runtime)?,
            None => (mlp_normed, Vec::new()),
        };
        let mut mlp_out = self.mlp.forward_with_runtime(&mlp_input, runtime)?;
        if let Some(conv) = &self.mlp_conv {
            mlp_out = conv.finish(&mlp_out, &mlp_dynamic)?;
        }
        attention_state.add(&mlp_out)
    }
}

impl DFlashConv {
    fn groups(&self, hidden: usize) -> Result<usize> {
        if self.group_size == 0 || !hidden.is_multiple_of(self.group_size) {
            return Err(InferError::Dimension(format!(
                "DFlash draft conv group_size={} does not divide hidden={hidden}",
                self.group_size
            )));
        }
        Ok(hidden / self.group_size)
    }

    /// Per-token dynamic kernel `[len, 2 * kernel_size * groups]` and convolved input.
    pub fn prepare(
        &self,
        hidden: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<(Tensor, Vec<f32>)> {
        let dynamic = self
            .kernel_projection
            .forward_with_runtime(hidden, runtime)?
            .into_data();
        let output = self.convolve(hidden, &dynamic, 0)?;
        Ok((output, dynamic))
    }

    /// Output of the sublayer convolved with the dynamic kernel from `prepare`.
    pub fn finish(&self, hidden: &Tensor, dynamic: &[f32]) -> Result<Tensor> {
        self.convolve(hidden, dynamic, 1)
    }

    /// `out[t, c] = Σ_off (base[which, off, c] + dyn[t, which, off, g(c)]) · x[t - off, c]`,
    /// terms with `t - off < 0` ignored (causal zero-padding).
    fn convolve(&self, hidden: &Tensor, dynamic: &[f32], which: usize) -> Result<Tensor> {
        let (len, width) = hidden.as_matrix()?;
        let groups = self.groups(width)?;
        let per_token = 2 * self.kernel_size * groups;
        if dynamic.len() != len * per_token {
            return Err(InferError::Dimension(format!(
                "DFlash draft dynamic conv {} values, expected {}",
                dynamic.len(),
                len * per_token
            )));
        }
        expect_shape(
            self.base_kernel.shape(),
            &[2, self.kernel_size, width],
            "draft DFlash conv base_kernel",
        )?;
        let base = self.base_kernel.data();
        let x = hidden.data();
        let mut out = vec![0.0f32; len * width];
        for t in 0..len {
            for off in 0..self.kernel_size.min(t + 1) {
                let source = &x[(t - off) * width..(t - off + 1) * width];
                let base_row = &base[(which * self.kernel_size + off) * width..][..width];
                let dyn_row =
                    &dynamic[t * per_token + (which * self.kernel_size + off) * groups..][..groups];
                let target = &mut out[t * width..(t + 1) * width];
                for (c, value) in target.iter_mut().enumerate() {
                    *value += (base_row[c] + dyn_row[c / self.group_size]) * source[c];
                }
            }
        }
        Tensor::from_vec(vec![len, width], out)
    }
}

impl DFlashSelector {
    /// `(token, logit)` candidates of the `top_k` logits of one position, in any order.
    pub fn top_candidates(&self, logits: &[f32]) -> Vec<(usize, f32)> {
        let k = self.top_k.min(logits.len());
        let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        if k < indexed.len() {
            indexed.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            indexed.truncate(k);
        }
        indexed
    }

    /// Walks the block from `anchor`: at each position the candidate with the maximal score
    /// `unary + <pred[previous] ⊙ proj(h), succ[candidate]>` becomes the
    /// previous one of the next. `hidden`: `[positions, hidden]`, `candidates[p]`:
    /// the candidates of position `p`.
    pub fn select(
        &self,
        hidden: &Tensor,
        candidates: &[Vec<(usize, f32)>],
        anchor: usize,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Vec<usize>> {
        self.select_with_gaps(hidden, candidates, anchor, runtime, None)
    }

    pub(crate) fn select_with_gaps(
        &self,
        hidden: &Tensor,
        candidates: &[Vec<(usize, f32)>],
        anchor: usize,
        runtime: ForwardRuntime<'_>,
        gaps: Option<&mut [f32]>,
    ) -> Result<Vec<usize>> {
        let (positions, _) = hidden.as_matrix()?;
        if candidates.len() != positions {
            return Err(InferError::Dimension(format!(
                "DFlash draft selector: {} positions, {} candidate lists",
                positions,
                candidates.len()
            )));
        }
        let projected = self
            .hidden_projection
            .forward_with_runtime(hidden, runtime)?;
        self.select_projected_with_gaps(projected.data(), candidates, anchor, gaps)
    }

    /// Like [`Self::select`], with the `[positions, rank]` projection already computed
    /// (resident path: projection on GPU, codebook traversal on CPU).
    ///
    /// # Errors
    ///
    /// Returns an error if the sizes diverge or if a candidate falls outside the
    /// vocabulary.
    pub fn select_projected(
        &self,
        projected: &[f32],
        candidates: &[Vec<(usize, f32)>],
        anchor: usize,
    ) -> Result<Vec<usize>> {
        self.select_projected_with_gaps(projected, candidates, anchor, None)
    }

    /// Optional top-two margins on the greedy path, after the predecessor
    /// transition. Keep the original strict comparison and first-winner ties.
    pub(crate) fn select_projected_with_gaps(
        &self,
        projected: &[f32],
        candidates: &[Vec<(usize, f32)>],
        anchor: usize,
        mut gaps: Option<&mut [f32]>,
    ) -> Result<Vec<usize>> {
        let positions = candidates.len();
        self.check_projection(projected, positions)?;
        if gaps.as_ref().is_some_and(|out| out.len() != positions) {
            return Err(InferError::Dimension(
                "DFlash selector gap count mismatch".into(),
            ));
        }
        let mut previous = anchor;
        let mut path = Vec::with_capacity(positions);
        for (position, row_candidates) in candidates.iter().enumerate() {
            let gate = self.gate(
                previous,
                &projected[position * self.rank..(position + 1) * self.rank],
            )?;
            let mut best: Option<(usize, f32)> = None;
            let mut runner_up = f32::NEG_INFINITY;
            for &(token, unary) in row_candidates {
                let score = self.edge_score(&gate, token, unary)?;
                if best.is_none_or(|(_, b)| score > b) {
                    if let Some((_, old)) = best {
                        runner_up = old;
                    }
                    best = Some((token, score));
                } else if gaps.is_some() && score > runner_up {
                    runner_up = score;
                }
            }
            let (token, score) = best.ok_or_else(|| {
                InferError::Config("DFlash draft selector without candidate".to_string())
            })?;
            if let Some(out) = gaps.as_deref_mut() {
                out[position] = if row_candidates.len() == 1 {
                    0.0
                } else {
                    score - runner_up
                };
            }
            path.push(token);
            previous = token;
        }
        Ok(path)
    }

    /// Scores of all edges of the candidate lattice, for the tree verification
    /// diagnostic (`SARAGOSSA_RUST_DFLASH_TREE_TRACE`): row 0 gives
    /// `top_k` scores from the anchor, row `p > 0` a flattened `[prev][cand]` matrix
    /// from each candidate of row `p - 1`. Same score as
    /// [`Self::select_projected`], whose greedy walk is one path of this lattice.
    ///
    /// # Errors
    ///
    /// Returns an error if the sizes diverge or if a candidate falls outside the
    /// vocabulary.
    pub fn transition_scores(
        &self,
        projected: &[f32],
        candidates: &[Vec<(usize, f32)>],
        anchor: usize,
    ) -> Result<Vec<Vec<f32>>> {
        self.check_projection(projected, candidates.len())?;
        let mut rows = Vec::with_capacity(candidates.len());
        for (position, row_candidates) in candidates.iter().enumerate() {
            let proj = &projected[position * self.rank..(position + 1) * self.rank];
            let previous: Vec<usize> = match position.checked_sub(1) {
                Some(before) => candidates[before].iter().map(|&(token, _)| token).collect(),
                None => vec![anchor],
            };
            let mut scores = Vec::with_capacity(previous.len() * row_candidates.len());
            for prev in previous {
                scores.extend(self.edge_scores_from(proj, prev, row_candidates)?);
            }
            rows.push(scores);
        }
        Ok(rows)
    }

    /// Scores of the edges `previous -> candidate` of ONE position (projection `proj` of
    /// rank `rank`), in the order of `row_candidates`: one row of the lattice of
    /// [`Self::transition_scores`], computed on demand by the tree
    /// verification (only expanded nodes pay for their row).
    ///
    /// # Errors
    ///
    /// Returns an error if `proj` does not have `rank` values or if a token falls
    /// outside the vocabulary.
    pub(crate) fn edge_scores_from(
        &self,
        proj: &[f32],
        previous: usize,
        row_candidates: &[(usize, f32)],
    ) -> Result<Vec<f32>> {
        self.check_projection(proj, 1)?;
        let gate = self.gate(previous, proj)?;
        row_candidates
            .iter()
            .map(|&(token, unary)| self.edge_score(&gate, token, unary))
            .collect()
    }

    fn check_projection(&self, projected: &[f32], positions: usize) -> Result<()> {
        if projected.len() != positions * self.rank {
            return Err(InferError::Dimension(format!(
                "DFlash draft selector: projection of {} values, expected {positions}×{}",
                projected.len(),
                self.rank
            )));
        }
        Ok(())
    }

    fn codebook_row<'a>(
        &self,
        codebook: &'a DFlashCodebook,
        token: usize,
    ) -> Result<std::borrow::Cow<'a, [f32]>> {
        let vocab = self.predecessor_codebook.shape()[0];
        if token >= vocab {
            return Err(InferError::Dimension(format!(
                "DFlash draft selector token {token} outside vocabulary {vocab}"
            )));
        }
        codebook.row_slice(token)
    }

    /// `pred[previous] ⊙ proj(h)`: depends only on the predecessor, computed once
    /// per row and reused for all candidates.
    fn gate(&self, previous: usize, proj: &[f32]) -> Result<Vec<f32>> {
        let pred = self.codebook_row(&self.predecessor_codebook, previous)?;
        Ok(pred.iter().zip(proj).map(|(p, h)| p * h).collect())
    }

    fn edge_score(&self, gate: &[f32], token: usize, unary: f32) -> Result<f32> {
        Ok(unary + dot(gate, &self.codebook_row(&self.successor_codebook, token)?))
    }
}

impl DFlashAttentionWeights {
    fn forward(
        &self,
        info: &DFlashDraftInfo,
        layer_idx: usize,
        hidden_states: &Tensor,
        draft_context: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        let (block_len, hidden) = hidden_states.as_matrix()?;
        let (ctx_len, ctx_hidden) = draft_context.as_matrix()?;
        if hidden != info.hidden_size || ctx_hidden != info.hidden_size {
            return Err(InferError::Dimension(format!(
                "draft attention hidden mismatch hidden={hidden}, ctx={ctx_hidden}, expected={}",
                info.hidden_size
            )));
        }
        let q = self.q_proj.forward_with_runtime(hidden_states, runtime)?;
        let q = rms_norm_heads(
            &q,
            info.num_attention_heads,
            info.head_dim,
            &self.q_norm,
            info.rms_norm_eps,
        )?;
        let q = apply_rope_heads(
            &q,
            info.num_attention_heads,
            info.head_dim,
            info.rope_theta,
            ctx_len,
        )?;

        let context_k = self.k_proj.forward_with_runtime(draft_context, runtime)?;
        let context_k = rms_norm_heads(
            &context_k,
            info.num_key_value_heads,
            info.head_dim,
            &self.k_norm,
            info.rms_norm_eps,
        )?;
        let context_k = apply_rope_heads(
            &context_k,
            info.num_key_value_heads,
            info.head_dim,
            info.rope_theta,
            0,
        )?;
        let context_v = self.v_proj.forward_with_runtime(draft_context, runtime)?;

        let noise_k = self.k_proj.forward_with_runtime(hidden_states, runtime)?;
        let noise_k = rms_norm_heads(
            &noise_k,
            info.num_key_value_heads,
            info.head_dim,
            &self.k_norm,
            info.rms_norm_eps,
        )?;
        let noise_k = apply_rope_heads(
            &noise_k,
            info.num_key_value_heads,
            info.head_dim,
            info.rope_theta,
            ctx_len,
        )?;
        let noise_v = self.v_proj.forward_with_runtime(hidden_states, runtime)?;

        let q_dim = info.num_attention_heads * info.head_dim;
        let mut out = vec![0.0_f32; block_len * q_dim];
        let sliding_window = info.layer_sliding_window(layer_idx);
        let scale = (info.head_dim as f32).sqrt().recip();
        for query_pos in 0..block_len {
            for head in 0..info.num_attention_heads {
                let kv_head = head / (info.num_attention_heads / info.num_key_value_heads);
                let q_base = query_pos * q_dim + head * info.head_dim;
                let mut scores = Vec::with_capacity(ctx_len + block_len);
                for key_pos in 0..ctx_len {
                    if !attention_position_allowed(ctx_len + query_pos, key_pos, sliding_window) {
                        scores.push(f32::NEG_INFINITY);
                        continue;
                    }
                    let k_base = key_pos * info.num_key_value_heads * info.head_dim
                        + kv_head * info.head_dim;
                    scores.push(
                        dot(
                            &q.data()[q_base..q_base + info.head_dim],
                            &context_k.data()[k_base..k_base + info.head_dim],
                        ) * scale,
                    );
                }
                for key_pos in 0..block_len {
                    let absolute_key_pos = ctx_len + key_pos;
                    if key_pos > query_pos
                        || !attention_position_allowed(
                            ctx_len + query_pos,
                            absolute_key_pos,
                            sliding_window,
                        )
                    {
                        scores.push(f32::NEG_INFINITY);
                        continue;
                    }
                    let k_base = key_pos * info.num_key_value_heads * info.head_dim
                        + kv_head * info.head_dim;
                    scores.push(
                        dot(
                            &q.data()[q_base..q_base + info.head_dim],
                            &noise_k.data()[k_base..k_base + info.head_dim],
                        ) * scale,
                    );
                }
                let weights = softmax_scores(&scores)?;
                let out_base = query_pos * q_dim + head * info.head_dim;
                for (key_pos, &weight) in weights.iter().take(ctx_len).enumerate() {
                    if weight == 0.0 {
                        continue;
                    }
                    let v_base = key_pos * info.num_key_value_heads * info.head_dim
                        + kv_head * info.head_dim;
                    accumulate_scaled(
                        &mut out[out_base..out_base + info.head_dim],
                        &context_v.data()[v_base..v_base + info.head_dim],
                        weight,
                    );
                }
                for key_pos in 0..block_len {
                    let weight = weights[ctx_len + key_pos];
                    if weight == 0.0 {
                        continue;
                    }
                    let v_base = key_pos * info.num_key_value_heads * info.head_dim
                        + kv_head * info.head_dim;
                    accumulate_scaled(
                        &mut out[out_base..out_base + info.head_dim],
                        &noise_v.data()[v_base..v_base + info.head_dim],
                        weight,
                    );
                }
            }
        }
        let context = Tensor::from_vec(vec![block_len, q_dim], out)?;
        self.o_proj.forward_with_runtime(&context, runtime)
    }
}

impl DFlashDraftInfo {
    fn layer_sliding_window(&self, layer_idx: usize) -> Option<usize> {
        self.layer_types
            .get(layer_idx)
            .is_some_and(|kind| kind == "sliding_attention")
            .then_some(self.sliding_window)
            .flatten()
    }
}

#[derive(Debug, Deserialize)]
struct RawDFlashDraftConfig {
    #[serde(default)]
    architectures: Vec<String>,
    hidden_size: usize,
    num_hidden_layers: usize,
    #[serde(default)]
    num_target_layers: Option<usize>,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default)]
    sliding_window: Option<usize>,
    rms_norm_eps: f32,
    #[serde(default)]
    vocab_size: Option<usize>,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    rope_parameters: Option<RawRopeParameters>,
    dflash_config: RawDFlashConfig,
}

#[derive(Debug, Deserialize)]
struct RawDFlashConfig {
    block_size: usize,
    mask_token_id: usize,
    target_layer_ids: Vec<usize>,
    #[serde(default)]
    conv_kernel_size: Option<usize>,
    #[serde(default)]
    conv_group_size: Option<usize>,
    #[serde(default)]
    selector_rank: Option<usize>,
    #[serde(default)]
    selector_top_k: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct RawRopeParameters {
    rope_theta: Option<f32>,
}

/// Loads and validates a DFlash draft against the target trunk.
///
/// # Errors
///
/// Returns an error if the directory is not a DFlash draft compatible
/// with the trunk's layer count and hidden dimension.
pub fn load_dflash_draft_for_target(
    target: impl Into<DFlashTarget>,
    draft_dir: impl AsRef<Path>,
) -> Result<DFlashDraftInfo> {
    let target = target.into();
    let draft_dir = draft_dir.as_ref();
    if !draft_dir.is_dir() {
        return Err(InferError::MissingArtifact {
            path: draft_dir.to_path_buf(),
            what: "dflash draft dir",
        });
    }
    let config_path = draft_dir.join("config.json");
    if !config_path.is_file() {
        return Err(InferError::MissingArtifact {
            path: config_path,
            what: "dflash config.json",
        });
    }
    let file = std::fs::File::open(&config_path).map_err(|source| InferError::Io {
        path: config_path.clone(),
        source,
    })?;
    let raw: RawDFlashDraftConfig =
        serde_json::from_reader(file).map_err(|source| InferError::Json {
            path: config_path.clone(),
            source,
        })?;

    let is_v2 = raw
        .architectures
        .iter()
        .any(|name| name == "DFlash2DraftModel");
    if !is_v2
        && !raw
            .architectures
            .iter()
            .any(|name| name == "DFlashDraftModel")
    {
        return Err(InferError::Config(format!(
            "DFlash draft architecture missing: {:?}",
            raw.architectures
        )));
    }
    let v2 = |value: Option<usize>, name: &str| -> Result<usize> {
        match (is_v2, value) {
            (false, _) => Ok(0),
            (true, Some(value)) if value > 0 => Ok(value),
            (true, _) => Err(InferError::Config(format!(
                "DFlash 2 draft requires dflash_config.{name} > 0"
            ))),
        }
    };
    let conv_kernel_size = v2(raw.dflash_config.conv_kernel_size, "conv_kernel_size")?;
    let conv_group_size = v2(raw.dflash_config.conv_group_size, "conv_group_size")?;
    let selector_rank = v2(raw.dflash_config.selector_rank, "selector_rank")?;
    let selector_top_k = v2(raw.dflash_config.selector_top_k, "selector_top_k")?;
    if is_v2 && !raw.hidden_size.is_multiple_of(conv_group_size) {
        return Err(InferError::Config(format!(
            "DFlash 2 draft conv_group_size={conv_group_size} does not divide hidden_size={}",
            raw.hidden_size
        )));
    }
    let vocab_size = match (is_v2, raw.vocab_size) {
        (true, Some(vocab)) if vocab > 0 => vocab,
        (true, _) => {
            return Err(InferError::Config(
                "DFlash 2 draft requires vocab_size > 0".to_string(),
            ))
        }
        (false, vocab) => vocab.unwrap_or(0),
    };
    if raw.hidden_size != target.hidden_size {
        return Err(InferError::Dimension(format!(
            "DFlash draft hidden_size={} incompatible with trunk hidden_size={}",
            raw.hidden_size, target.hidden_size
        )));
    }
    if raw
        .num_target_layers
        .is_some_and(|layers| layers != target.num_hidden_layers)
    {
        return Err(InferError::Dimension(format!(
            "DFlash draft num_target_layers={:?} incompatible with trunk layers={}",
            raw.num_target_layers, target.num_hidden_layers
        )));
    }
    if raw
        .vocab_size
        .is_some_and(|vocab| vocab != target.vocab_size)
    {
        return Err(InferError::Dimension(format!(
            "DFlash draft vocab_size={vocab_size} incompatible with trunk vocab_size={}",
            target.vocab_size
        )));
    }
    if raw.dflash_config.mask_token_id >= target.vocab_size {
        return Err(InferError::Config(format!(
            "DFlash mask_token_id={} outside trunk vocab_size={}",
            raw.dflash_config.mask_token_id, target.vocab_size
        )));
    }
    if raw.dflash_config.block_size == 0 {
        return Err(InferError::Config(
            "DFlash draft block_size must be > 0".to_string(),
        ));
    }
    if raw.num_hidden_layers == 0 {
        return Err(InferError::Config(
            "DFlash draft num_hidden_layers must be > 0".to_string(),
        ));
    }
    if raw.intermediate_size == 0 {
        return Err(InferError::Config(
            "DFlash draft intermediate_size must be > 0".to_string(),
        ));
    }
    if raw.num_attention_heads == 0 || raw.num_key_value_heads == 0 {
        return Err(InferError::Config(
            "DFlash draft attention heads must be > 0".to_string(),
        ));
    }
    if raw.num_key_value_heads > raw.num_attention_heads {
        return Err(InferError::Config(format!(
            "DFlash draft num_key_value_heads={} > num_attention_heads={}",
            raw.num_key_value_heads, raw.num_attention_heads
        )));
    }
    if !raw
        .num_attention_heads
        .is_multiple_of(raw.num_key_value_heads)
    {
        return Err(InferError::Config(format!(
            "DFlash draft num_attention_heads={} not divisible by num_key_value_heads={}",
            raw.num_attention_heads, raw.num_key_value_heads
        )));
    }
    let head_dim = raw
        .head_dim
        .unwrap_or_else(|| raw.hidden_size / raw.num_attention_heads);
    if head_dim == 0 {
        return Err(InferError::Config(
            "DFlash draft head_dim must be > 0".to_string(),
        ));
    }
    if !raw.layer_types.is_empty() && raw.layer_types.len() != raw.num_hidden_layers {
        return Err(InferError::Config(format!(
            "DFlash draft layer_types={} incompatible with num_hidden_layers={}",
            raw.layer_types.len(),
            raw.num_hidden_layers
        )));
    }
    if raw
        .layer_types
        .iter()
        .any(|kind| kind == "sliding_attention")
        && raw.sliding_window.unwrap_or(0) == 0
    {
        return Err(InferError::Config(
            "DFlash draft sliding_attention requires sliding_window > 0".to_string(),
        ));
    }
    if !raw.rms_norm_eps.is_finite() || raw.rms_norm_eps <= 0.0 {
        return Err(InferError::Config(format!(
            "DFlash draft rms_norm_eps invalid: {}",
            raw.rms_norm_eps
        )));
    }
    let rope_theta = raw
        .rope_theta
        .or_else(|| {
            raw.rope_parameters
                .as_ref()
                .and_then(|rope| rope.rope_theta)
        })
        .ok_or_else(|| InferError::Config("DFlash draft rope_theta missing".to_string()))?;
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(InferError::Config(format!(
            "DFlash draft rope_theta invalid: {rope_theta}"
        )));
    }
    if raw.dflash_config.target_layer_ids.is_empty() {
        return Err(InferError::Config(
            "DFlash draft target_layer_ids empty".to_string(),
        ));
    }
    for (slot, layer_id) in raw.dflash_config.target_layer_ids.iter().enumerate() {
        if raw.dflash_config.target_layer_ids[..slot].contains(layer_id) {
            return Err(InferError::Config(format!(
                "DFlash duplicate target_layer_id {layer_id}"
            )));
        }
        if *layer_id >= target.num_hidden_layers {
            return Err(InferError::Dimension(format!(
                "DFlash draft target_layer_id {layer_id} outside trunk layers={}",
                target.num_hidden_layers
            )));
        }
    }

    let weight_path = draft_dir.join("model.safetensors");
    if !weight_path.is_file() {
        return Err(InferError::MissingArtifact {
            path: weight_path,
            what: "dflash model.safetensors",
        });
    }
    let keys = read_safetensors_keys(&weight_path)?;
    if !keys.iter().any(|key| key == "fc.weight") {
        return Err(InferError::MissingWeight("dflash fc.weight".to_string()));
    }

    Ok(DFlashDraftInfo {
        draft_dir: draft_dir.to_path_buf(),
        weight_path,
        tensor_count: keys.len(),
        block_size: raw.dflash_config.block_size,
        mask_token_id: raw.dflash_config.mask_token_id,
        target_layer_ids: raw.dflash_config.target_layer_ids,
        num_hidden_layers: raw.num_hidden_layers,
        hidden_size: raw.hidden_size,
        intermediate_size: raw.intermediate_size,
        num_attention_heads: raw.num_attention_heads,
        num_key_value_heads: raw.num_key_value_heads,
        head_dim,
        rms_norm_eps: raw.rms_norm_eps,
        rope_theta,
        layer_types: raw.layer_types,
        sliding_window: raw.sliding_window,
        vocab_size,
        conv_kernel_size,
        conv_group_size,
        selector_rank,
        selector_top_k,
    })
}

/// Tensors that [`load_dflash_draft_weights_with_runtime`] reads for `info`:
/// discovery uses them to reject an incomplete checkpoint. A test
/// compares this list to the keys of a checkpoint the loader accepts.
pub(crate) fn dflash_required_keys(info: &DFlashDraftInfo) -> Vec<String> {
    required_keys(
        info.num_hidden_layers,
        info.conv_kernel_size > 0,
        info.selector_rank > 0,
    )
}

fn required_keys(layers: usize, conv: bool, selector: bool) -> Vec<String> {
    let mut keys: Vec<String> = ["hidden_norm.weight", "fc.weight", "norm.weight"]
        .map(String::from)
        .into();
    for layer in 0..layers {
        let p = format!("layers.{layer}");
        for key in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            keys.push(format!("{p}.{key}"));
        }
        if conv {
            for conv in ["attention_conv", "mlp_conv"] {
                keys.push(format!("{p}.{conv}.base_kernel"));
                keys.push(format!("{p}.{conv}.kernel_projection.weight"));
            }
        }
    }
    if selector {
        for key in [
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ] {
            keys.push(key.to_string());
        }
    }
    keys
}

/// Loads the weights of a DFlash draft already validated against the target trunk.
///
/// # Errors
///
/// Returns an error if a required weight is missing, if a dtype cannot be
/// converted to dense f32, or if a shape diverges from the draft config.
pub fn load_dflash_draft_weights_for_target(
    target: impl Into<DFlashTarget>,
    draft_dir: impl AsRef<Path>,
) -> Result<DFlashDraft> {
    load_dflash_draft_weights_quantized(target, draft_dir, None)
}

/// Like [`load_dflash_draft_weights_for_target`], with the projections
/// quantized to affine at load time if `quant` is provided.
///
/// # Errors
///
/// Returns an error if a required weight is missing, if a shape diverges from the
/// draft config or if an input dimension is not a multiple of the group size.
pub fn load_dflash_draft_weights_quantized(
    target: impl Into<DFlashTarget>,
    draft_dir: impl AsRef<Path>,
    quant: Option<DFlashQuant>,
) -> Result<DFlashDraft> {
    load_dflash_draft_weights_with_runtime(target, draft_dir, quant, ForwardRuntime::cpu())
}

pub(crate) fn load_dflash_draft_weights_with_runtime(
    target: impl Into<DFlashTarget>,
    draft_dir: impl AsRef<Path>,
    quant: Option<DFlashQuant>,
    runtime: ForwardRuntime<'_>,
) -> Result<DFlashDraft> {
    #[cfg(feature = "devtools")]
    let sources = if crate::runtime_flags::state_snapshot_dir().is_some()
        || crate::decoder::persistent_prefix_enabled()
    {
        crate::decoder::SnapshotSources::capture([draft_dir
            .as_ref()
            .join("model.safetensors")
            .as_path()])
    } else {
        crate::decoder::SnapshotSources::default()
    };
    let info = load_dflash_draft_for_target(target, draft_dir)?;
    let st = DraftWeights::open(&info.weight_path, runtime)?;
    let hidden = info.hidden_size;
    let fc_in = info
        .target_layer_ids
        .len()
        .checked_mul(hidden)
        .ok_or_else(|| InferError::Shape("DFlash draft fc input overflow".to_string()))?;
    let q_dim = info
        .num_attention_heads
        .checked_mul(info.head_dim)
        .ok_or_else(|| InferError::Shape("DFlash draft q_dim overflow".to_string()))?;
    let kv_dim = info
        .num_key_value_heads
        .checked_mul(info.head_dim)
        .ok_or_else(|| InferError::Shape("DFlash draft kv_dim overflow".to_string()))?;

    let hidden_norm = load_dflash_norm(&st, "hidden_norm.weight", hidden)?;
    let fc = st.linear("fc", hidden, fc_in, quant)?;
    let mut layers = Vec::with_capacity(info.num_hidden_layers);
    for layer_idx in 0..info.num_hidden_layers {
        let prefix = format!("layers.{layer_idx}");
        let attention_prefix = format!("{prefix}.self_attn");
        let mlp_prefix = format!("{prefix}.mlp");
        let attention = DFlashAttentionWeights {
            q_proj: st.linear(&format!("{attention_prefix}.q_proj"), q_dim, hidden, quant)?,
            k_proj: st.linear(&format!("{attention_prefix}.k_proj"), kv_dim, hidden, quant)?,
            v_proj: st.linear(&format!("{attention_prefix}.v_proj"), kv_dim, hidden, quant)?,
            o_proj: st.linear(&format!("{attention_prefix}.o_proj"), hidden, q_dim, quant)?,
            q_norm: load_dflash_norm(
                &st,
                &format!("{attention_prefix}.q_norm.weight"),
                info.head_dim,
            )?,
            k_norm: load_dflash_norm(
                &st,
                &format!("{attention_prefix}.k_norm.weight"),
                info.head_dim,
            )?,
        };
        let mlp = GatedMlp::new(
            st.linear(
                &format!("{mlp_prefix}.gate_proj"),
                info.intermediate_size,
                hidden,
                quant,
            )?,
            st.linear(
                &format!("{mlp_prefix}.up_proj"),
                info.intermediate_size,
                hidden,
                quant,
            )?,
            st.linear(
                &format!("{mlp_prefix}.down_proj"),
                hidden,
                info.intermediate_size,
                quant,
            )?,
        );
        let conv = |name: &str| -> Result<Option<DFlashConv>> {
            if info.conv_kernel_size == 0 {
                return Ok(None);
            }
            let groups = hidden / info.conv_group_size;
            let base_kernel = load_dflash_tensor(&st, &format!("{prefix}.{name}.base_kernel"))?;
            expect_shape(
                base_kernel.shape(),
                &[2, info.conv_kernel_size, hidden],
                &format!("{prefix}.{name}.base_kernel"),
            )?;
            Ok(Some(DFlashConv {
                base_kernel,
                kernel_projection: st.linear(
                    &format!("{prefix}.{name}.kernel_projection"),
                    2 * info.conv_kernel_size * groups,
                    hidden,
                    quant,
                )?,
                kernel_size: info.conv_kernel_size,
                group_size: info.conv_group_size,
            }))
        };
        let attention_conv = conv("attention_conv")?;
        let mlp_conv = conv("mlp_conv")?;
        layers.push(DFlashDraftLayer {
            input_norm: load_dflash_norm(&st, &format!("{prefix}.input_layernorm.weight"), hidden)?,
            attention,
            post_attention_norm: load_dflash_norm(
                &st,
                &format!("{prefix}.post_attention_layernorm.weight"),
                hidden,
            )?,
            mlp,
            attention_conv,
            mlp_conv,
        });
    }
    let norm = load_dflash_norm(&st, "norm.weight", hidden)?;
    let selector = if info.selector_rank > 0 {
        let codebook = |key: &str| -> Result<DFlashCodebook> {
            let tensor = st.codebook(key)?;
            expect_shape(tensor.shape(), &[info.vocab_size, info.selector_rank], key)?;
            Ok(tensor)
        };
        Some(DFlashSelector {
            hidden_projection: st.linear(
                "candidate_selector.hidden_projection",
                info.selector_rank,
                hidden,
                None,
            )?,
            predecessor_codebook: codebook("candidate_selector.predecessor_codebook")?,
            successor_codebook: codebook("candidate_selector.successor_codebook")?,
            rank: info.selector_rank,
            top_k: info.selector_top_k,
        })
    } else {
        None
    };
    Ok(DFlashDraft {
        #[cfg(feature = "devtools")]
        snapshot_sources: sources.finish_loading(),
        info,
        quant,
        hidden_norm,
        fc,
        layers,
        norm,
        selector,
    })
}

fn load_dflash_norm(st: &DraftWeights<'_>, key: &str, expected_dim: usize) -> Result<Tensor> {
    let tensor = load_dflash_tensor(st, key)?;
    expect_shape(tensor.shape(), &[expected_dim], key)?;
    Ok(tensor)
}

fn load_dflash_tensor(st: &DraftWeights<'_>, key: &str) -> Result<Tensor> {
    st.tensor(key)
}

fn expect_shape(actual: &[usize], expected: &[usize], key: &str) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(InferError::Dimension(format!(
            "DFlash draft {key} expected {expected:?}, got {actual:?}"
        )))
    }
}

fn expect_matrix_cols(tensor: &Tensor, expected_cols: usize, label: &str) -> Result<usize> {
    let (rows, cols) = tensor.as_matrix()?;
    if cols != expected_cols {
        return Err(InferError::Dimension(format!(
            "{label} expected [seq,{expected_cols}], got {:?}",
            tensor.shape()
        )));
    }
    Ok(rows)
}

fn rms_norm_heads(
    x: &Tensor,
    heads: usize,
    head_dim: usize,
    weight: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let (rows, cols) = x.as_matrix()?;
    if heads == 0 || head_dim == 0 || cols != heads * head_dim {
        return Err(InferError::Dimension(format!(
            "invalid draft RMSNorm heads x={:?}, heads={heads}, head_dim={head_dim}",
            x.shape()
        )));
    }
    expect_shape(weight.shape(), &[head_dim], "draft qk_norm")?;
    let mut out = vec![0.0_f32; rows * cols];
    for row in 0..rows {
        for head in 0..heads {
            let base = row * cols + head * head_dim;
            let slice = &x.data()[base..base + head_dim];
            let mean_square =
                slice.iter().map(|value| value * value).sum::<f32>() / head_dim as f32;
            let inv = (mean_square + eps).sqrt().recip();
            for dim in 0..head_dim {
                out[base + dim] = slice[dim] * inv * weight.data()[dim];
            }
        }
    }
    Tensor::from_vec(vec![rows, cols], out)
}

fn apply_rope_heads(
    x: &Tensor,
    heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
) -> Result<Tensor> {
    let (rows, cols) = x.as_matrix()?;
    if heads == 0 || head_dim == 0 || cols != heads * head_dim || !head_dim.is_multiple_of(2) {
        return Err(InferError::Dimension(format!(
            "invalid draft RoPE x={:?}, heads={heads}, head_dim={head_dim}",
            x.shape()
        )));
    }
    let half = head_dim / 2;
    let inv = crate::rope::inv_freq(head_dim, theta);
    let mut out = x.data().to_vec();
    for row in 0..rows {
        let pos = (position_offset + row) as f32;
        for head in 0..heads {
            let base = row * cols + head * head_dim;
            for (dim, frequency) in inv.iter().enumerate() {
                let angle = pos * frequency;
                let (sin, cos) = angle.sin_cos();
                let left = x.data()[base + dim];
                let right = x.data()[base + half + dim];
                out[base + dim] = left * cos - right * sin;
                out[base + half + dim] = right * cos + left * sin;
            }
        }
    }
    Tensor::from_vec(vec![rows, cols], out)
}

fn attention_position_allowed(
    query_position: usize,
    key_position: usize,
    sliding_window: Option<usize>,
) -> bool {
    match sliding_window {
        Some(window) => query_position >= key_position && query_position < key_position + window,
        None => true,
    }
}

fn softmax_scores(scores: &[f32]) -> Result<Vec<f32>> {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return Err(InferError::Dimension(
            "draft attention without visible position".to_string(),
        ));
    }
    let mut sum = 0.0_f32;
    let mut out = Vec::with_capacity(scores.len());
    for score in scores {
        let value = if score.is_finite() {
            (*score - max).exp()
        } else {
            0.0
        };
        sum += value;
        out.push(value);
    }
    if sum <= 0.0 || !sum.is_finite() {
        return Err(InferError::Dimension(
            "invalid draft attention softmax".to_string(),
        ));
    }
    for value in &mut out {
        *value /= sum;
    }
    Ok(out)
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

fn accumulate_scaled(target: &mut [f32], source: &[f32], scale: f32) {
    for (left, right) in target.iter_mut().zip(source) {
        *left += right * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuantConfig;
    use safetensors::{
        serialize,
        tensor::{Dtype, View},
    };
    use std::borrow::Cow;
    use std::collections::HashMap;

    fn target_config() -> ModelConfig {
        ModelConfig {
            model_type: "qwen3_5_moe".to_string(),
            vision_config: None,
            hidden_size: 2048,
            num_hidden_layers: 40,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            num_global_key_value_heads: None,
            head_dim: Some(256),
            global_head_dim: None,
            intermediate_size: 0,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            max_position_embeddings: None,
            vocab_size: 248_320,
            eos_token_ids: Vec::new(),
            tie_word_embeddings: false,
            attention_bias: false,
            mlp_bias: false,
            quantization: Option::<QuantConfig>::None,
            full_attention_interval: None,
            attn_output_gate: None,
            output_gate_type: None,
            partial_rotary_factor: None,
            linear_num_value_heads: None,
            linear_num_key_heads: None,
            linear_key_head_dim: None,
            linear_value_head_dim: None,
            linear_conv_kernel_dim: None,
            num_experts: None,
            num_experts_per_tok: None,
            top_k_experts: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            mtp_num_hidden_layers: None,
            hidden_activation: None,
            hidden_act: None,
            rope_local_base_freq: None,
            rope_full_base_freq: None,
            rope_full_partial_rotary_factor: None,
            rope_sliding_partial_rotary_factor: None,
            sliding_window: None,
            sliding_window_pattern: None,
            layer_types: Vec::new(),
            attention_k_eq_v: false,
            enable_moe_block: false,
            query_pre_attn_scalar: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            rope_scaling: None,
            mlp_only_layers: Vec::new(),
            no_rope_layer_indices: Vec::new(),
            router_score_function: None,
            router_expert_bias: None,
        }
    }

    #[test]
    fn validates_qwen4_dflash2_nullable_target_fixture() {
        let temp = tempfile::tempdir().expect("invariant: tempdir");
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/configs/qwen4_dflash2.json"
        ))
        .expect("invariant: fixture JSON");
        let target = DFlashTarget {
            hidden_size: 2048,
            num_hidden_layers: 40,
            vocab_size: 248_320,
        };
        // Only the header is read by the config loader; no real weights are needed.
        let mut tensors = HashMap::new();
        insert_f32(&mut tensors, "fc.weight", &[1, 4]);
        std::fs::write(
            temp.path().join("model.safetensors"),
            serialize(tensors, None).expect("invariant: serialize fixture"),
        )
        .expect("invariant: write fixture weights");
        let load = |config: &serde_json::Value| {
            std::fs::write(temp.path().join("config.json"), config.to_string())
                .expect("invariant: write fixture config");
            load_dflash_draft_for_target(target, temp.path())
        };
        let info = load(&fixture).expect("invariant: nullable target layer count");
        assert_eq!(info.hidden_size, 2048);
        assert_eq!(info.vocab_size, 248_320);
        assert_eq!(info.mask_token_id, 248_077);
        assert_eq!(info.target_layer_ids, [19, 23, 27, 31, 35]);
        assert_eq!(info.block_size, 8);
        assert_eq!(info.num_hidden_layers, 5);
        assert_eq!((info.conv_kernel_size, info.conv_group_size), (2, 16));
        assert_eq!((info.selector_rank, info.selector_top_k), (256, 16));
        let mut explicit = fixture.clone();
        explicit["num_target_layers"] = 40.into();
        assert!(load(&explicit).is_ok());
        for (pointer, value, message) in [
            (
                "/num_target_layers",
                serde_json::json!(39),
                "num_target_layers",
            ),
            ("/vocab_size", serde_json::json!(248_319), "vocab_size"),
            ("/vocab_size", serde_json::Value::Null, "vocab_size"),
            (
                "/dflash_config/mask_token_id",
                serde_json::json!(248_320),
                "mask_token_id",
            ),
            (
                "/dflash_config/target_layer_ids",
                serde_json::json!([]),
                "target_layer_ids",
            ),
            (
                "/dflash_config/target_layer_ids",
                serde_json::json!([19, 40]),
                "outside",
            ),
            (
                "/dflash_config/target_layer_ids",
                serde_json::json!([19, 19]),
                "duplicate",
            ),
        ] {
            let mut invalid = fixture.clone();
            *invalid
                .pointer_mut(pointer)
                .expect("invariant: fixture field") = value;
            let error = load(&invalid).expect_err("invariant: invalid target contract");
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    fn validates_dflash_draft_config_against_target() {
        let temp = tempfile::tempdir().expect("invariant: tempdir");
        let config = r#"{
            "architectures":["DFlashDraftModel"],
            "hidden_size":2048,
            "num_hidden_layers":6,
            "num_target_layers":40,
            "intermediate_size":6144,
            "num_attention_heads":32,
            "num_key_value_heads":8,
            "head_dim":128,
            "rms_norm_eps":0.000001,
            "rope_parameters":{"rope_theta":10000000.0},
            "dflash_config":{
                "block_size":16,
                "mask_token_id":248077,
                "target_layer_ids":[1,6,11,16,22,27,32,37]
            }
        }"#;
        std::fs::write(temp.path().join("config.json"), config).expect("invariant: write config");
        let mut tensors = HashMap::new();
        insert_f32(&mut tensors, "fc.weight", &[1, 4]);
        let buffer = serialize(tensors, None).expect("invariant: serialize safetensors");
        std::fs::write(temp.path().join("model.safetensors"), buffer)
            .expect("invariant: write safetensors");

        let info = load_dflash_draft_for_target(&target_config(), temp.path())
            .expect("invariant: valid dflash draft");

        assert_eq!(info.block_size, 16);
        assert_eq!(info.mask_token_id, 248_077);
        assert_eq!(info.target_layer_ids, vec![1, 6, 11, 16, 22, 27, 32, 37]);
        assert_eq!(info.intermediate_size, 6144);
        assert_eq!(info.num_attention_heads, 32);
        assert_eq!(info.num_key_value_heads, 8);
        assert_eq!(info.head_dim, 128);
        assert_eq!(info.rms_norm_eps, 1e-6);
        assert_eq!(info.rope_theta, 10_000_000.0);
        assert_eq!(info.tensor_count, 1);
    }

    fn write_draft(dir: &Path, target_layers: usize, vocab: Option<usize>) {
        std::fs::create_dir_all(dir).expect("invariant: mkdir");
        let vocab = vocab.map_or(String::new(), |v| format!("\"vocab_size\":{v},"));
        let config = format!(
            r#"{{"architectures":["DFlashDraftModel"],{vocab}"hidden_size":2048,
            "num_hidden_layers":6,"num_target_layers":{target_layers},"intermediate_size":6144,
            "num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
            "rms_norm_eps":0.000001,"rope_parameters":{{"rope_theta":10000000.0}},
            "dflash_config":{{"block_size":16,"mask_token_id":1,"target_layer_ids":[1,6]}}}}"#
        );
        std::fs::write(dir.join("config.json"), config).expect("invariant: write config");
        let mut tensors = HashMap::new();
        for key in required_keys(6, false, false) {
            insert_f32(&mut tensors, &key, &[1, 4]);
        }
        std::fs::write(
            dir.join("model.safetensors"),
            serialize(tensors, None).expect("invariant: serialize"),
        )
        .expect("invariant: write safetensors");
    }

    #[test]
    fn discovery_rejects_incomplete_checkpoint_and_derived_variants() {
        let root = tempfile::tempdir().expect("invariant: tempdir");
        let target = target_config();
        // Checkpoint reduced to fc.weight: rejected.
        let model = root.path().join("m");
        let sibling = model.join("dflash");
        write_draft(&sibling, 40, None);
        let mut tensors = HashMap::new();
        insert_f32(&mut tensors, "fc.weight", &[1, 4]);
        std::fs::write(
            sibling.join("model.safetensors"),
            serialize(tensors, None).expect("invariant: serialize"),
        )
        .expect("invariant: write");
        let r = resolve_dflash_draft(&model, &target, None, None);
        assert_eq!(r.dir, None);
        assert!(r.note.contains("hidden_norm.weight"), "{}", r.note);

        // HF cache: base Qwen3.8-27B does not cover -Instruct.
        let cache = root.path().join("hub");
        let snap = cache.join("models--x--d/snapshots/a");
        write_draft(&snap, 40, None);
        std::fs::write(
            snap.join("README.md"),
            "base_model:\n  - Qwen/Qwen3.8-27B\n",
        )
        .expect("invariant: readme");
        for name in [
            "Qwen3.8-27B-Instruct",
            "Qwen3.8-27B-4bit-distill",
            "Qwen3.8-27B-A3B",
        ] {
            let other = root.path().join(name);
            assert_eq!(
                resolve_dflash_draft(&other, &target, None, Some(&cache)).dir,
                None,
                "{name}"
            );
        }
        // An invalid candidate sorted earlier does not mask the next one.
        let bad = cache.join("models--a--bad/snapshots/a");
        write_draft(&bad, 40, None);
        std::fs::write(bad.join("README.md"), "base_model:\n  - Qwen/Qwen3.8-27B\n")
            .expect("invariant: readme");
        std::fs::remove_file(bad.join("model.safetensors")).expect("invariant: rm");
        let first = root.path().join("Qwen3.8-27B");
        assert_eq!(
            resolve_dflash_draft(&first, &target, None, Some(&cache)).dir,
            Some(snap.clone())
        );
        for name in ["Qwen3.8-27B", "Qwen3.8-27B-BF16", "Qwen3.8-27B-mlx-4bit"] {
            let ok = root.path().join(name);
            assert!(
                resolve_dflash_draft(&ok, &target, None, Some(&cache))
                    .dir
                    .is_some(),
                "{name}"
            );
        }
    }

    #[test]
    fn invalid_shape_candidate_falls_through_to_next() {
        let root = tempfile::tempdir().expect("invariant: tempdir");
        let tiny = tiny_target_config();
        // Two minimal drafters: the first (sorted earlier) has a hidden_norm of shape [1].
        let mk = |name: &str, norm_dim: usize| {
            let dir = root.path().join(name);
            std::fs::create_dir_all(&dir).expect("invariant: mkdir");
            std::fs::write(
                dir.join("config.json"),
                r#"{"architectures":["DFlashDraftModel"],"hidden_size":4,"num_hidden_layers":1,
                "num_target_layers":4,"intermediate_size":8,"num_attention_heads":2,
                "num_key_value_heads":1,"head_dim":2,"rms_norm_eps":0.000001,"rope_theta":10000.0,
                "sliding_window":8,"layer_types":["sliding_attention"],
                "dflash_config":{"block_size":4,"mask_token_id":15,"target_layer_ids":[0,2]}}"#,
            )
            .expect("invariant: config");
            let mut t = HashMap::new();
            insert_f32(&mut t, "hidden_norm.weight", &[norm_dim]);
            insert_f32(&mut t, "fc.weight", &[4, 8]);
            insert_f32(&mut t, "layers.0.input_layernorm.weight", &[4]);
            insert_f32(&mut t, "layers.0.post_attention_layernorm.weight", &[4]);
            insert_f32(&mut t, "layers.0.self_attn.q_proj.weight", &[4, 4]);
            insert_f32(&mut t, "layers.0.self_attn.k_proj.weight", &[2, 4]);
            insert_f32(&mut t, "layers.0.self_attn.v_proj.weight", &[2, 4]);
            insert_f32(&mut t, "layers.0.self_attn.o_proj.weight", &[4, 4]);
            insert_f32(&mut t, "layers.0.self_attn.q_norm.weight", &[2]);
            insert_f32(&mut t, "layers.0.self_attn.k_norm.weight", &[2]);
            insert_f32(&mut t, "layers.0.mlp.gate_proj.weight", &[8, 4]);
            insert_f32(&mut t, "layers.0.mlp.up_proj.weight", &[8, 4]);
            insert_f32(&mut t, "layers.0.mlp.down_proj.weight", &[4, 8]);
            insert_f32(&mut t, "norm.weight", &[4]);
            std::fs::write(
                dir.join("model.safetensors"),
                serialize(t, None).expect("invariant: serialize"),
            )
            .expect("invariant: safetensors");
            dir
        };
        let (bad, good) = (mk("a-bad", 1), mk("b-good", 4));
        let resolution = DraftResolution {
            dir: Some(bad.clone()),
            note: String::new(),
            forced: false,
            fallbacks: vec![good.clone()],
        };
        let (picked, _) = first_loadable(resolution.candidates(), |dir| {
            load_dflash_draft_weights_for_target(&tiny, dir)
        })
        .expect("invariant: the valid one is picked");
        assert_eq!(picked, good.as_path());
    }

    #[test]
    fn discovered_drafter_only_wins_on_dense_bf16() {
        assert!(dflash_beats_mtp(true, false), "variable: forced");
        assert!(dflash_beats_mtp(false, true), "dense BF16: DFlash");
        assert!(!dflash_beats_mtp(false, false), "4-bit or MoE: MTP");
    }

    #[test]
    fn discovery_env_has_priority_and_zero_disables() {
        let model = tempfile::tempdir().expect("invariant: tempdir");
        write_draft(&model.path().join("dflash"), 40, None);
        let target = target_config();
        let forced = resolve_dflash_draft(model.path(), &target, Some("/x/draft".as_ref()), None);
        assert_eq!(forced.dir, Some(PathBuf::from("/x/draft")));
        for off in ["", "0"] {
            let r = resolve_dflash_draft(model.path(), &target, Some(off.as_ref()), None);
            assert_eq!(r.dir, None, "{off:?} disables");
        }
    }

    #[test]
    fn discovery_finds_sibling_and_rejects_incompatible() {
        let model = tempfile::tempdir().expect("invariant: tempdir");
        let target = target_config();
        let none = resolve_dflash_draft(model.path(), &target, None, None);
        assert_eq!(none.dir, None);
        assert!(none.note.contains("no DFlash drafter"));

        let sibling = model.path().join("dflash");
        write_draft(&sibling, 40, None);
        let found = resolve_dflash_draft(model.path(), &target, None, None);
        assert_eq!(found.dir, Some(sibling.clone()));

        write_draft(&sibling, 41, None);
        let bad_layers = resolve_dflash_draft(model.path(), &target, None, None);
        assert_eq!(bad_layers.dir, None);
        assert!(bad_layers.note.contains("ignored"), "{}", bad_layers.note);

        write_draft(&sibling, 40, Some(1234));
        let bad_vocab = resolve_dflash_draft(model.path(), &target, None, None);
        assert_eq!(bad_vocab.dir, None);
        assert!(
            bad_vocab.note.contains("vocab_size=1234"),
            "{}",
            bad_vocab.note
        );
    }

    #[test]
    fn discovery_hf_cache_matches_base_model_name() {
        let root = tempfile::tempdir().expect("invariant: tempdir");
        let cache = root.path().join("hub");
        let snap = cache.join("models--incoai--Qwen3.8-27B-DFlash2/snapshots/abc");
        write_draft(&snap, 40, None);
        std::fs::write(
            snap.join("README.md"),
            "---\nbase_model:\n  - Qwen/Qwen3.8-27B\n---\n",
        )
        .expect("invariant: readme");
        let target = target_config();
        let model = root.path().join("Qwen3.8-27B-4bit");
        let hit = resolve_dflash_draft(&model, &target, None, Some(&cache));
        assert_eq!(hit.dir, Some(snap));
        let other = root.path().join("Qwen3.6-35B-A3B-4bit");
        assert_eq!(
            resolve_dflash_draft(&other, &target, None, Some(&cache)).dir,
            None
        );
        let hf_model = cache.join("models--Qwen--Qwen3.8-27B-8bit/snapshots/r1");
        assert!(resolve_dflash_draft(&hf_model, &target, None, Some(&cache))
            .dir
            .is_some());
    }

    #[test]
    fn loads_typed_dflash_draft_weights() {
        let temp = tempfile::tempdir().expect("invariant: tempdir");
        let config = r#"{
            "architectures":["DFlashDraftModel"],
            "hidden_size":4,
            "num_hidden_layers":1,
            "num_target_layers":4,
            "intermediate_size":8,
            "num_attention_heads":2,
            "num_key_value_heads":1,
            "head_dim":2,
            "rms_norm_eps":0.000001,
            "rope_theta":10000.0,
            "sliding_window":8,
            "layer_types":["sliding_attention"],
            "dflash_config":{
                "block_size":4,
                "mask_token_id":15,
                "target_layer_ids":[0,2]
            }
        }"#;
        std::fs::write(temp.path().join("config.json"), config).expect("invariant: write config");
        let mut tensors = HashMap::new();
        insert_f32(&mut tensors, "hidden_norm.weight", &[4]);
        insert_f32(&mut tensors, "fc.weight", &[4, 8]);
        insert_f32(&mut tensors, "layers.0.input_layernorm.weight", &[4]);
        insert_f32(
            &mut tensors,
            "layers.0.post_attention_layernorm.weight",
            &[4],
        );
        insert_f32(&mut tensors, "layers.0.self_attn.q_proj.weight", &[4, 4]);
        insert_f32(&mut tensors, "layers.0.self_attn.k_proj.weight", &[2, 4]);
        insert_f32(&mut tensors, "layers.0.self_attn.v_proj.weight", &[2, 4]);
        insert_f32(&mut tensors, "layers.0.self_attn.o_proj.weight", &[4, 4]);
        insert_f32(&mut tensors, "layers.0.self_attn.q_norm.weight", &[2]);
        insert_f32(&mut tensors, "layers.0.self_attn.k_norm.weight", &[2]);
        insert_f32(&mut tensors, "layers.0.mlp.gate_proj.weight", &[8, 4]);
        insert_f32(&mut tensors, "layers.0.mlp.up_proj.weight", &[8, 4]);
        insert_f32(&mut tensors, "layers.0.mlp.down_proj.weight", &[4, 8]);
        insert_f32(&mut tensors, "norm.weight", &[4]);
        let buffer = serialize(tensors, None).expect("invariant: serialize safetensors");
        std::fs::write(temp.path().join("model.safetensors"), buffer)
            .expect("invariant: write safetensors");

        let draft = load_dflash_draft_weights_for_target(&tiny_target_config(), temp.path())
            .expect("invariant: valid dflash draft weights");
        let mut present = read_safetensors_keys(&draft.info.weight_path).expect("invariant: keys");
        let mut required = dflash_required_keys(&draft.info);
        present.sort();
        required.sort();
        assert_eq!(present, required, "required list = keys read by the loader");

        assert_eq!(draft.info.hidden_size, 4);
        assert_eq!(draft.info.target_layer_ids, vec![0, 2]);
        assert_eq!(draft.hidden_norm.shape(), &[4]);
        assert_eq!(draft.fc.weight().shape(), &[4, 8]);
        assert_eq!(draft.layers.len(), 1);
        assert_eq!(draft.layers[0].attention.q_proj.weight().shape(), &[4, 4]);
        assert_eq!(draft.layers[0].attention.k_proj.weight().shape(), &[2, 4]);
        assert_eq!(draft.layers[0].attention.v_proj.weight().shape(), &[2, 4]);
        assert_eq!(draft.layers[0].attention.o_proj.weight().shape(), &[4, 4]);
        let (gate, up, down) = draft.layers[0].mlp.projections();
        assert_eq!(gate.weight().shape(), &[8, 4]);
        assert_eq!(up.weight().shape(), &[8, 4]);
        assert_eq!(down.weight().shape(), &[4, 8]);
        assert_eq!(draft.norm.shape(), &[4]);

        let target_hidden =
            Tensor::from_vec(vec![2, 8], (0..16).map(|idx| idx as f32 * 0.02).collect())
                .expect("invariant: valid target hidden");
        let projected = draft
            .project_target_hidden(&target_hidden, ForwardRuntime::cpu())
            .expect("invariant: valid DFlash context projection");
        assert_eq!(projected.shape(), &[2, 4]);

        let noise_embedding =
            Tensor::from_vec(vec![3, 4], (0..12).map(|idx| idx as f32 * 0.03).collect())
                .expect("invariant: valid noise embedding");
        let decoded = draft
            .forward_projected_context(&noise_embedding, &projected, ForwardRuntime::cpu())
            .expect("invariant: valid DFlash CPU forward");
        assert_eq!(decoded.shape(), &[3, 4]);
        assert!(decoded.data().iter().all(|value| value.is_finite()));
    }

    fn tiny_target_config() -> ModelConfig {
        let mut config = target_config();
        config.hidden_size = 4;
        config.num_hidden_layers = 4;
        config.num_attention_heads = 2;
        config.num_key_value_heads = 1;
        config.head_dim = Some(2);
        config.vocab_size = 16;
        config
    }

    fn insert_f32(tensors: &mut HashMap<String, F32View>, key: &str, shape: &[usize]) {
        let len = shape.iter().product::<usize>();
        let data = (0..len)
            .map(|idx| idx as f32 * 0.01)
            .flat_map(f32::to_le_bytes)
            .collect();
        tensors.insert(
            key.to_string(),
            F32View {
                shape: shape.to_vec(),
                data,
            },
        );
    }

    struct F32View {
        shape: Vec<usize>,
        data: Vec<u8>,
    }

    impl View for F32View {
        fn dtype(&self) -> Dtype {
            Dtype::F32
        }

        fn shape(&self) -> &[usize] {
            &self.shape
        }

        fn data(&self) -> Cow<'_, [u8]> {
            Cow::Borrowed(&self.data)
        }

        fn data_len(&self) -> usize {
            self.data.len()
        }
    }
}

#[cfg(test)]
mod dflash2_tests {
    use super::{DFlashConv, DFlashSelector};
    use crate::{ForwardRuntime, Linear, Tensor};

    #[test]
    fn conv_is_causal_grouped_and_dynamic() {
        // hidden 4, groups of 2, 2 taps. Projection zero except for (kernel 0, tap 1, group 1)
        // which equals the sum of the token's inputs: dynamic kernel = Σx.
        let hidden =
            Tensor::from_vec(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, 1.0, 1.0, 1.0, 1.0]).unwrap();
        // base[0]: tap 0 = identity, tap 1 = 0; base[1]: tap 0 = 2, tap 1 = 0.
        let base = Tensor::from_vec(
            vec![2, 2, 4],
            vec![
                1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0,
            ],
        )
        .unwrap();
        // Projection rows: [kernel, tap, group] = (0,0,0) (0,0,1) (0,1,0) (0,1,1) (1,0,0) (1,0,1) (1,1,0) (1,1,1).
        let mut proj = vec![0.0; 8 * 4];
        proj[3 * 4..4 * 4].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
        let conv = DFlashConv {
            base_kernel: base,
            kernel_projection: Linear::new(Tensor::from_vec(vec![8, 4], proj).unwrap(), None)
                .unwrap(),
            kernel_size: 2,
            group_size: 2,
        };
        let (out, dynamic) = conv.prepare(&hidden, ForwardRuntime::cpu()).unwrap();
        // Token 0: identity (no tap 1). Token 1: identity + dynamic tap 1 (Σx = 4) on group 1
        // applied to x[0] = [.., 3, 4].
        assert_eq!(
            out.data(),
            &[
                1.0,
                2.0,
                3.0,
                4.0,
                1.0,
                1.0,
                1.0 + 4.0 * 3.0,
                1.0 + 4.0 * 4.0
            ]
        );
        let finished = conv.finish(&hidden, &dynamic).unwrap();
        assert_eq!(finished.data(), &[2.0, 4.0, 6.0, 8.0, 2.0, 2.0, 2.0, 2.0]);
    }

    #[test]
    fn selector_walks_from_anchor_with_transition_scores() {
        // vocab 3, rank 1. pred = [1, 2, 3], succ = [1, 0, -1], projection = identity on hidden 1.
        let selector = DFlashSelector {
            hidden_projection: Linear::new(Tensor::from_vec(vec![1, 1], vec![1.0]).unwrap(), None)
                .unwrap(),
            predecessor_codebook: Tensor::from_vec(vec![3, 1], vec![1.0, 2.0, 3.0])
                .unwrap()
                .into(),
            successor_codebook: Tensor::from_vec(vec![3, 1], vec![1.0, 0.0, -1.0])
                .unwrap()
                .into(),
            rank: 1,
            top_k: 2,
        };
        let candidates = selector.top_candidates(&[0.5, 0.1, 0.4]);
        assert_eq!(candidates.len(), 2);
        assert!(candidates.iter().any(|&(t, _)| t == 0) && candidates.iter().any(|&(t, _)| t == 2));
        // Position 0 (h = 1, previous = anchor 1, pred 2): token 0 -> 0.5 + 2·1 = 2.5; token 2 -> 0.4 − 2 = −1.6.
        // Position 1 (h = −1, previous 0, pred 1): token 0 -> 0.5 − 1 = −0.5; token 2 -> 0.4 + 1 = 1.4.
        let hidden = Tensor::from_vec(vec![2, 1], vec![1.0, -1.0]).unwrap();
        let path = selector
            .select(
                &hidden,
                &[candidates.clone(), candidates],
                1,
                ForwardRuntime::cpu(),
            )
            .unwrap();
        assert_eq!(path, vec![0, 2]);

        // Full lattice: row 0 from the anchor, row 1 [prev][cand]; the greedy
        // walk over these scores gives back the selector's path.
        let candidates = vec![vec![(0, 0.5), (2, 0.4)], vec![(0, 0.5), (2, 0.4)]];
        let scores = selector
            .transition_scores(&[1.0, -1.0], &candidates, 1)
            .unwrap();
        let close = |left: &[f32], right: &[f32]| {
            left.len() == right.len() && left.iter().zip(right).all(|(l, r)| (l - r).abs() < 1e-6)
        };
        let mut gaps = [0.0; 2];
        let selected = selector
            .select_with_gaps(
                &hidden,
                &candidates,
                1,
                ForwardRuntime::cpu(),
                Some(&mut gaps),
            )
            .unwrap();
        assert_eq!(selected, path);
        assert!(close(&gaps, &[4.1, 1.9]));
        // A tie after reranking has zero margin and keeps the first token.
        let tied = [vec![(2, 4.0), (0, 0.0)], vec![(1, 0.0)]];
        let selected = selector
            .select_projected_with_gaps(&[1., 1.], &tied, 1, Some(&mut gaps))
            .unwrap();
        assert_eq!(selected, [2, 1]);
        assert_eq!(gaps, [0.0, 0.0]);
        assert!(close(&scores[0], &[2.5, -1.6]));
        // prev 0 (pred 1, h −1): 0.5 − 1, 0.4 + 1; prev 2 (pred 3): 0.5 − 3, 0.4 + 3.
        assert!(close(&scores[1], &[-0.5, 1.4, -2.5, 3.4]));
        let greedy0 = if scores[0][0] >= scores[0][1] { 0 } else { 1 };
        let row1 = &scores[1][greedy0 * 2..greedy0 * 2 + 2];
        let greedy1 = if row1[0] >= row1[1] { 0 } else { 1 };
        assert_eq!(
            vec![candidates[0][greedy0].0, candidates[1][greedy1].0],
            selector
                .select_projected(&[1.0, -1.0], &candidates, 1)
                .unwrap()
        );
    }
}
