//! Qwen3-TTS code predictor layer in 8 dispatches (sampled frame).
//!
//! The general path `encode_full_attn_dense_layer` encodes 16 dispatches per
//! layer on this model (separate q, k and v, norm+RoPE of Q then of K, two
//! K/V copies, gate, up, SwiGLU, down, then the residual sum). Here: input
//! norm, concatenated QKV, norm+RoPE of Q and K with K/V append, attention,
//! O, residual + post-norm, gate+up+SwiGLU, down + residual.
//! When q, k and v stay three views of the storage (no concat), a single
//! `affine_qkv3_aligned_u6_gs64_f32` dispatch computes them back to back.
//!
//! NOTE: norms in the prologue of QKV and gate+up (6 dispatches) measured
//! slower (+1.3 ms per frame): each threadgroup recomputes the row norm. They
//! stay as separate dispatches.
//!
//! Each fused kernel keeps the loop and the association order of the kernel
//! it replaces: the layer output is bit-identical to the general path
//! (`tts_cp_fused_kernels_match_general_layers`). Only the fused code
//! predictor frame takes this path; greedy and LLM decode do not.

use super::utils::byte_offset_f32;
use super::*;
use crate::metal_backend::ops::linear::predictor::{self, PredictorLayer};

/// Resolved weights of a code predictor layer for [`DecodeResidentState::encode_tts_cp_layer`].
#[derive(Clone, Copy)]
pub(crate) struct TtsCpLayerWeights<'a> {
    pub rope_frequencies: &'a BufferRef,
    pub input_norm: &'a BufferRef,
    /// Concatenated q, k, v projection (rows in that order).
    /// One concatenated q+k+v weight, or three q, k, v weights (storage views, no copy).
    pub qkv_proj: &'a [MetalLinearWeightBuffers],
    pub q_norm: &'a BufferRef,
    pub k_norm: &'a BufferRef,
    pub o_proj: &'a MetalLinearWeightBuffers,
    pub post_norm: &'a BufferRef,
    pub gate_proj: &'a MetalLinearWeightBuffers,
    pub up_proj: &'a MetalLinearWeightBuffers,
    pub down_proj: &'a MetalLinearWeightBuffers,
}

impl DecodeResidentState {
    /// Encodes a code predictor layer: `layer_in [hidden]` → `layer_out`.
    ///
    /// Qwen3 layer without output gate, V norm or sinks, f32 or bf16 KV, aligned
    /// u6 gs64 weights. Returns `false` without encoding anything if the layer
    /// is outside this scope: the caller then takes the general path.
    ///
    /// # Errors
    ///
    /// Returns an error if a fused kernel rejects the weights after the
    /// upfront check, if the KV overflows or if an encoding fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "layer data flow: executor + KV + weights + dims + ping-pong"
    )]
    pub(crate) fn encode_tts_cp_layer(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        kv: &mut FullAttentionMetalState,
        weights: TtsCpLayerWeights<'_>,
        dims: FullAttnLayerDims,
        layer_in: &BufferRef,
        layer_out: &BufferRef,
    ) -> Result<bool> {
        let hidden = dims.hidden;
        let overflow = || InferError::Dimension("TTS layer dimensions overflow".into());
        let q_dim = dims
            .q_heads
            .checked_mul(dims.head_dim)
            .ok_or_else(overflow)?;
        let kv_dim = dims
            .kv_heads
            .checked_mul(dims.head_dim)
            .ok_or_else(overflow)?;
        let qkv_dim = q_dim
            .checked_add(kv_dim)
            .and_then(|v| v.checked_add(kv_dim))
            .ok_or_else(overflow)?;
        let inter = executor.linear_weight_out_dim(weights.gate_proj);
        // The whole scope is checked before the first dispatch: a refusal
        // after the K/V append could no longer fall back to the general path.
        if dims.attn_output_gate || kv.has_sinks() || !kv.supports_fused_rope_append() {
            return Ok(false);
        }
        let plan = if executor.tts_predictor_ops {
            let Some(plan) = PredictorLayer::plan(
                executor,
                weights.qkv_proj,
                [hidden, q_dim, kv_dim],
                [
                    weights.o_proj,
                    weights.gate_proj,
                    weights.up_proj,
                    weights.down_proj,
                ],
                crate::runtime_flags::tts_merged_dispatches_enabled(),
            )?
            else {
                return Ok(false);
            };
            Some(plan)
        } else {
            let eligible = weights.qkv_proj.iter().all(|w| {
                weights.qkv_proj.len() == 1 || MetalExecutor::is_aligned_u6_weight(w, hidden)
            }) && weights
                .qkv_proj
                .iter()
                .map(|w| executor.linear_weight_out_dim(w))
                .sum::<usize>()
                == qkv_dim
                && MetalExecutor::is_aligned_u6_weight(weights.gate_proj, hidden)
                && MetalExecutor::is_aligned_u6_weight(weights.up_proj, hidden)
                && executor.linear_weight_out_dim(weights.up_proj) == inter
                && MetalExecutor::is_aligned_u6_weight(weights.down_proj, inter)
                && executor.linear_weight_out_dim(weights.down_proj) == hidden;
            if !eligible {
                return Ok(false);
            }
            None
        };
        let score_cells = dims
            .q_heads
            .checked_mul(kv.capacity())
            .ok_or_else(overflow)?;

        let normed = self.scratch().lease(hidden, GpuElement::F32)?;
        let qkv = self.scratch().lease(qkv_dim, GpuElement::F32)?;
        let q_roped = self.scratch().lease(q_dim, GpuElement::F32)?;
        let scores = self.scratch().lease(score_cells, GpuElement::F32)?;
        let ctx = self.scratch().lease(q_dim, GpuElement::F32)?;
        let o_out = self.scratch().lease(hidden, GpuElement::F32)?;
        let summed = self.scratch().lease(hidden, GpuElement::F32)?;
        let post_normed = self.scratch().lease(hidden, GpuElement::F32)?;
        let swiglu = self.scratch().lease(inter, GpuElement::F32)?;

        executor.encode_rms_norm_rows(
            encoder,
            layer_in,
            weights.input_norm,
            normed.tensor().buffer(),
            1,
            hidden,
            dims.eps,
        )?;
        let projected = if let Some(plan) = &plan {
            plan.encode_qkv(
                executor,
                encoder,
                normed.tensor().buffer(),
                qkv.tensor().buffer(),
            )?
        } else {
            match weights.qkv_proj {
                [qkv_proj] => executor.encode_matmul_weight_buffers(
                    encoder,
                    normed.tensor().buffer(),
                    1,
                    hidden,
                    qkv_proj,
                    qkv.tensor().buffer(),
                    false,
                )?,
                [q, k, v] if crate::runtime_flags::tts_merged_dispatches_enabled() => executor
                    .encode_qkv3_u6_buffers(
                        encoder,
                        normed.tensor().buffer(),
                        [q, k, v],
                        qkv.tensor().buffer(),
                        hidden,
                    )?
                    .ok_or_else(|| {
                        InferError::Config(
                            "fused TTS layer: single-dispatch qkv rejected after the check"
                                .to_string(),
                        )
                    })?,
                parts => {
                    let mut rows = 0;
                    for part in parts {
                        if !executor.encode_qmv_u6_at(
                            encoder,
                            normed.tensor().buffer(),
                            part,
                            qkv.tensor().buffer(),
                            byte_offset_f32(rows, "TTS layer qkv offset")?,
                            hidden,
                        )? {
                            return Err(InferError::Config(
                                "fused TTS layer: separate qkv rejected after the check"
                                    .to_string(),
                            ));
                        }
                        rows += executor.linear_weight_out_dim(part);
                    }
                    rows
                }
            }
        };
        if projected != qkv_dim {
            return Err(InferError::Dimension(format!(
                "fused TTS layer: qkv yields {projected}, expected {qkv_dim}"
            )));
        }
        if !kv.encode_rope_qk_append_kv(
            encoder,
            qkv.tensor().buffer(),
            weights.q_norm,
            q_roped.tensor().buffer(),
            byte_offset_f32(q_dim, "TTS layer k offset")?,
            weights.k_norm,
            byte_offset_f32(q_dim + kv_dim, "TTS layer v offset")?,
            &dims,
            weights.rope_frequencies,
        )? {
            return Err(InferError::Config(
                "fused TTS layer: K/V append rejected after the check".to_string(),
            ));
        }
        Self::encode_query_attention_scale(
            executor,
            encoder,
            owned,
            q_roped.tensor().buffer(),
            q_dim,
            dims.head_dim,
            dims.attn_scalar,
        )?;
        kv.encode_attention_decode_windowed(
            encoder,
            q_roped.tensor().buffer(),
            scores.tensor().buffer(),
            ctx.tensor().buffer(),
            dims.window_start,
        )?;
        if plan.is_some() {
            predictor::single(
                executor,
                encoder,
                ctx.tensor().buffer(),
                weights.o_proj,
                o_out.tensor().buffer(),
                q_dim,
            )?;
        } else {
            executor.encode_matmul_weight_buffers(
                encoder,
                ctx.tensor().buffer(),
                1,
                q_dim,
                weights.o_proj,
                o_out.tensor().buffer(),
                false,
            )?;
        }
        executor.encode_add_rms_norm_rows(
            encoder,
            layer_in,
            o_out.tensor().buffer(),
            weights.post_norm,
            summed.tensor().buffer(),
            post_normed.tensor().buffer(),
            1,
            hidden,
            dims.eps,
        )?;
        let fused_mlp = executor.encode_gate_up_swiglu_u6_buffers(
            encoder,
            post_normed.tensor().buffer(),
            weights.gate_proj,
            weights.up_proj,
            swiglu.tensor().buffer(),
            hidden,
            inter,
        )? && executor.encode_qmv_u6_residual_buffers(
            encoder,
            swiglu.tensor().buffer(),
            weights.down_proj,
            summed.tensor().buffer(),
            layer_out,
            inter,
            hidden,
        )?;
        if !fused_mlp {
            return Err(InferError::Config(
                "fused TTS layer: MLP rejected after the check".to_string(),
            ));
        }
        Ok(true)
    }
}
