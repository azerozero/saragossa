//! Encoding of the resident full-attn, linear-attn and MoE layers.

use super::gpu_position::{rope_dims_param, GpuPosition, GpuPositionRows};
use super::utils::{byte_offset_f32, full_rows_fused_enabled};
use super::*;

#[cfg(test)]
thread_local! {
    /// Decode layers that went through the concatenated QKV without an output gate:
    /// proves to the flint tests that the path is taken.
    pub(crate) static QKV_CONCAT_NO_GATE_HITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

impl DecodeResidentState {
    pub(super) fn encode_query_attention_scale(
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        query: &BufferRef,
        query_len: usize,
        head_dim: usize,
        attn_scalar: f32,
    ) -> Result<()> {
        if !attn_scalar.is_finite() || attn_scalar <= 0.0 {
            return Err(InferError::Config(format!(
                "invalid resident attention scalar: {attn_scalar}"
            )));
        }
        let scale = ((head_dim as f32) / attn_scalar).sqrt();
        if scale.to_bits() != 1.0_f32.to_bits() {
            executor.encode_accumulate_scaled(
                encoder,
                owned,
                query,
                query,
                scale - 1.0,
                query_len,
            )?;
        }
        Ok(())
    }

    /// Encodes ONE full-attn layer (resident decode 1c) at position
    /// `dims.position` in the SHARED encoder: `layer_in [hidden]` → `layer_out
    /// [hidden]`, with no commit or readback. Reproduces entirely on the GPU the pair
    /// `full_attention_context_cached` then `full_attention_tail_moe_shared`
    /// (modules `decoder` / `metal_backend`).
    ///
    /// Data flow (1c gotchas): (a) `attn_output_gate=true` → q_proj outputs `2·q_dim`,
    /// split_q_gate BEFORE the RoPE; (b) norm+RoPE AT THE token's POSITION
    /// ([`Self::encode_rms_norm_rope_decode`]), not the prefill one; (c) device KV append
    /// then attention in the same encoder (R3, hazard-tracked); (d) output gate
    /// AFTER the attention; (e) the tail fuses residual + post-norm +
    /// MoE + shared-expert into `layer_out`. NO CPU path in the middle (MAJOR 6,
    /// `supports_resident_full_decode` guard upstream).
    ///
    /// Liveness (R1): the scratch leases are rented from the arena pool and dropped
    /// at the end of the layer; the pool OWNS the buffers (alive until the wait), the
    /// next layer reuses the slots, hazard tracking orders the
    /// reuse (proven by micro-milestone `resident_scratch_drop_reuse_within_one_encoder`).
    ///
    /// # Errors
    ///
    /// Propagates any encoding error (dimension, KV overflow, Metal).
    #[expect(
        clippy::too_many_arguments,
        reason = "layer data flow: executor + KV + weights + dims + ping-pong"
    )]
    pub(crate) fn encode_full_attn_layer(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        kv: &mut FullAttentionMetalState,
        weights: FullAttnLayerWeights<'_>,
        dims: FullAttnLayerDims,
        layer_in: &BufferRef,
        layer_out: &BufferRef,
    ) -> Result<()> {
        let hidden = dims.hidden;
        let q_dim = dims
            .q_heads
            .checked_mul(dims.head_dim)
            .ok_or_else(|| InferError::Dimension("full-attn q_dim overflows".to_string()))?;
        let kv_dim = dims
            .kv_heads
            .checked_mul(dims.head_dim)
            .ok_or_else(|| InferError::Dimension("full-attn kv_dim overflows".to_string()))?;
        let q_gate_dim = q_dim
            .checked_mul(2)
            .ok_or_else(|| InferError::Dimension("full-attn q_gate_dim overflows".to_string()))?;
        let score_cells = dims
            .q_heads
            .checked_mul(kv.capacity())
            .ok_or_else(|| InferError::Dimension("full-attn scores overflow".to_string()))?;

        // Scratch of ONE layer (leased, reused across all layers — R1).
        let normed = self.scratch().lease(hidden, GpuElement::F32)?;
        let qkv_proj_dim = q_gate_dim
            .checked_add(kv_dim)
            .and_then(|value| value.checked_add(kv_dim))
            .ok_or_else(|| InferError::Dimension("full-attn qkv concat overflows".to_string()))?;
        let qkv_proj_out = self.scratch().lease(qkv_proj_dim, GpuElement::F32)?;
        let q_proj_out = self.scratch().lease(q_gate_dim, GpuElement::F32)?;
        let k_raw = self.scratch().lease(kv_dim, GpuElement::F32)?;
        let v_raw = self.scratch().lease(kv_dim, GpuElement::F32)?;
        let q_raw = self.scratch().lease(q_dim, GpuElement::F32)?;
        let gate = self.scratch().lease(q_dim, GpuElement::F32)?;
        let q_roped = self.scratch().lease(q_dim, GpuElement::F32)?;
        let k_roped = self.scratch().lease(kv_dim, GpuElement::F32)?;
        let scores = self.scratch().lease(score_cells, GpuElement::F32)?;
        let ctx = self.scratch().lease(q_dim, GpuElement::F32)?;
        let gated_ctx = self.scratch().lease(q_dim, GpuElement::F32)?;
        let o_out = self.scratch().lease(hidden, GpuElement::F32)?;
        let summed = self.scratch().lease(hidden, GpuElement::F32)?;
        let post_normed = self.scratch().lease(hidden, GpuElement::F32)?;

        // Concatenated Q (gated → 2·q_dim), K, V projections.
        let mut qkv_concat_used = false;
        if let Some(qkv_proj) = weights.qkv_proj {
            qkv_concat_used = executor
                .encode_full_attn_qkv_split_rms_buffers(
                    encoder,
                    layer_in,
                    weights.input_norm,
                    dims.eps,
                    hidden,
                    qkv_proj,
                    qkv_proj_out.tensor().buffer(),
                    q_raw.tensor().buffer(),
                    gate.tensor().buffer(),
                    dims.q_heads,
                    dims.head_dim,
                )?
                .is_some();
        }
        if !qkv_concat_used {
            executor.encode_rms_norm_rows(
                encoder,
                layer_in,
                weights.input_norm,
                normed.tensor().buffer(),
                1,
                hidden,
                dims.eps,
            )?;
            if let Some(qkv_proj) = weights.qkv_proj {
                qkv_concat_used = executor
                    .encode_full_attn_qkv_split_buffers(
                        encoder,
                        normed.tensor().buffer(),
                        hidden,
                        qkv_proj,
                        qkv_proj_out.tensor().buffer(),
                        q_raw.tensor().buffer(),
                        gate.tensor().buffer(),
                        dims.q_heads,
                        dims.head_dim,
                    )?
                    .is_some();
                if !qkv_concat_used {
                    executor.encode_matmul_weight_buffers(
                        encoder,
                        normed.tensor().buffer(),
                        1,
                        hidden,
                        qkv_proj,
                        qkv_proj_out.tensor().buffer(),
                        false,
                    )?;
                    self.encode_split_q_gate_with_offset(
                        encoder,
                        qkv_proj_out.tensor().buffer(),
                        0,
                        q_raw.tensor().buffer(),
                        gate.tensor().buffer(),
                        dims.q_heads,
                        dims.head_dim,
                    )?;
                    qkv_concat_used = true;
                }
            }
            if !qkv_concat_used {
                executor.encode_matmul_weight_buffers(
                    encoder,
                    normed.tensor().buffer(),
                    1,
                    hidden,
                    weights.q_proj,
                    q_proj_out.tensor().buffer(),
                    false,
                )?;
                executor.encode_matmul_weight_buffers(
                    encoder,
                    normed.tensor().buffer(),
                    1,
                    hidden,
                    weights.k_proj,
                    k_raw.tensor().buffer(),
                    false,
                )?;
                executor.encode_matmul_weight_buffers(
                    encoder,
                    normed.tensor().buffer(),
                    1,
                    hidden,
                    weights.v_proj,
                    v_raw.tensor().buffer(),
                    false,
                )?;
                self.encode_split_q_gate(
                    encoder,
                    q_proj_out.tensor().buffer(),
                    q_raw.tensor().buffer(),
                    gate.tensor().buffer(),
                    dims.q_heads,
                    dims.head_dim,
                )?;
            }
        }
        // norm + RoPE AT the token's POSITION (single-query)
        self.encode_rms_norm_rope_decode_with_offset(
            encoder,
            q_raw.tensor().buffer(),
            0,
            Some(weights.q_norm),
            q_roped.tensor().buffer(),
            dims.q_heads,
            dims.head_dim,
            dims.rope_dims,
            weights.rope_frequencies,
            dims.position,
            dims.eps,
        )?;
        Self::encode_query_attention_scale(
            executor,
            encoder,
            owned,
            q_roped.tensor().buffer(),
            q_dim,
            dims.head_dim,
            dims.attn_scalar,
        )?;
        if qkv_concat_used {
            let k_offset = byte_offset_f32(q_gate_dim, "full-attn k offset")?;
            let v_offset = byte_offset_f32(
                q_gate_dim.checked_add(kv_dim).ok_or_else(|| {
                    InferError::Dimension("full-attn v offset overflows".to_string())
                })?,
                "full-attn v offset",
            )?;
            self.encode_rms_norm_rope_decode_with_offset(
                encoder,
                qkv_proj_out.tensor().buffer(),
                k_offset,
                Some(weights.k_norm),
                k_roped.tensor().buffer(),
                dims.kv_heads,
                dims.head_dim,
                dims.rope_dims,
                weights.rope_frequencies,
                dims.position,
                dims.eps,
            )?;
            kv.encode_append_kv_with_offsets(
                encoder,
                k_roped.tensor().buffer(),
                0,
                qkv_proj_out.tensor().buffer(),
                v_offset,
            )?;
        } else {
            self.encode_rms_norm_rope_decode(
                encoder,
                k_raw.tensor().buffer(),
                Some(weights.k_norm),
                k_roped.tensor().buffer(),
                dims.kv_heads,
                dims.head_dim,
                dims.rope_dims,
                weights.rope_frequencies,
                dims.position,
                dims.eps,
            )?;
            kv.encode_append_kv(encoder, k_roped.tensor().buffer(), v_raw.tensor().buffer())?;
        }
        kv.encode_attention_decode_windowed(
            encoder,
            q_roped.tensor().buffer(),
            scores.tensor().buffer(),
            ctx.tensor().buffer(),
            dims.window_start,
        )?;
        let o_proj_fused = executor
            .encode_full_attn_o_proj_gated_buffers(
                encoder,
                ctx.tensor().buffer(),
                gate.tensor().buffer(),
                q_dim,
                weights.o_proj,
                o_out.tensor().buffer(),
            )?
            .is_some();
        if !o_proj_fused {
            // output gate AFTER the attention
            self.encode_attn_gate(
                encoder,
                ctx.tensor().buffer(),
                gate.tensor().buffer(),
                gated_ctx.tensor().buffer(),
                q_dim,
            )?;
            // tail: o_proj + fused residual+post_norm + MoE+shared, into layer_out
            executor.encode_matmul_weight_buffers(
                encoder,
                gated_ctx.tensor().buffer(),
                1,
                q_dim,
                weights.o_proj,
                o_out.tensor().buffer(),
                false,
            )?;
        }
        if weights.pre_feedforward_norm.is_some() {
            executor.encode_rms_norm_rows(
                encoder,
                o_out.tensor().buffer(),
                weights.post_norm,
                post_normed.tensor().buffer(),
                1,
                hidden,
                dims.eps,
            )?;
            executor.encode_add_scaled(
                encoder,
                owned,
                layer_in,
                post_normed.tensor().buffer(),
                summed.tensor().buffer(),
                1.0,
                hidden,
            )?;
        } else {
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
        }
        if crate::runtime_flags::verify_skip("moe_full") {
            executor.encode_copy_with_offsets(
                encoder,
                summed.tensor().buffer(),
                0,
                layer_out,
                0,
                hidden,
            )?;
        } else {
            executor.encode_moe_shared_buffers(
                encoder,
                owned,
                post_normed.tensor().buffer(),
                Some(summed.tensor().buffer()),
                layer_out,
                hidden,
                weights.moe,
                weights.top_k,
            )?;
        }
        // Leases dropped HERE (end of layer); owning pool → buffers alive
        // until the wait, slots reused by the next layer (R1).
        Ok(())
    }

    /// Encodes ONE full-attn MoE routed-only layer in the shared encoder.
    ///
    /// The attention/KV prefix is identical to the shared+routed path; only the
    /// MoE tail calls the routed subset without the shared expert.
    ///
    /// Unlike the shared and dense variants, this path does not carry the
    /// separate Q/K/V weights: the routed-only setup fails before encoding if the
    /// concatenated QKV is not available, then decode falls back to the
    /// per-op global.
    #[expect(
        clippy::too_many_arguments,
        reason = "layer data flow: executor + KV + weights + dims + ping-pong"
    )]
    pub(crate) fn encode_full_attn_routed_layer(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        kv: &mut FullAttentionMetalState,
        weights: FullAttnRoutedLayerWeights<'_>,
        dims: FullAttnLayerDims,
        layer_in: &BufferRef,
        layer_out: &BufferRef,
    ) -> Result<()> {
        let hidden = dims.hidden;
        let q_dim = dims
            .q_heads
            .checked_mul(dims.head_dim)
            .ok_or_else(|| InferError::Dimension("full-attn routed q_dim overflows".to_string()))?;
        let kv_dim = dims.kv_heads.checked_mul(dims.head_dim).ok_or_else(|| {
            InferError::Dimension("full-attn routed kv_dim overflows".to_string())
        })?;
        let q_proj_dim = if dims.attn_output_gate {
            q_dim.checked_mul(2).ok_or_else(|| {
                InferError::Dimension("full-attn routed q_gate_dim overflows".to_string())
            })?
        } else {
            q_dim
        };
        let score_cells = dims
            .q_heads
            .checked_mul(kv.capacity())
            .ok_or_else(|| InferError::Dimension("full-attn routed scores overflow".to_string()))?;

        let normed = self.scratch().lease(hidden, GpuElement::F32)?;
        let qkv_proj_dim = q_proj_dim
            .checked_add(kv_dim)
            .and_then(|value| value.checked_add(kv_dim))
            .ok_or_else(|| {
                InferError::Dimension("full-attn routed qkv concat overflows".to_string())
            })?;
        let qkv_proj_out = self.scratch().lease(qkv_proj_dim, GpuElement::F32)?;
        let q_raw = self.scratch().lease(q_dim, GpuElement::F32)?;
        let gate = self.scratch().lease(q_dim, GpuElement::F32)?;
        let q_roped = self.scratch().lease(q_dim, GpuElement::F32)?;
        let k_roped = self.scratch().lease(kv_dim, GpuElement::F32)?;
        let scores = self.scratch().lease(score_cells, GpuElement::F32)?;
        let ctx = self.scratch().lease(q_dim, GpuElement::F32)?;
        let gated_ctx = self.scratch().lease(q_dim, GpuElement::F32)?;
        let o_out = self.scratch().lease(hidden, GpuElement::F32)?;
        let summed = self.scratch().lease(hidden, GpuElement::F32)?;
        let post_normed = self.scratch().lease(hidden, GpuElement::F32)?;

        if dims.attn_output_gate {
            let qkv_split_fused = executor
                .encode_full_attn_qkv_split_rms_buffers(
                    encoder,
                    layer_in,
                    weights.input_norm,
                    dims.eps,
                    hidden,
                    weights.qkv_proj,
                    qkv_proj_out.tensor().buffer(),
                    q_raw.tensor().buffer(),
                    gate.tensor().buffer(),
                    dims.q_heads,
                    dims.head_dim,
                )?
                .is_some();
            if !qkv_split_fused {
                executor.encode_rms_norm_rows(
                    encoder,
                    layer_in,
                    weights.input_norm,
                    normed.tensor().buffer(),
                    1,
                    hidden,
                    dims.eps,
                )?;
                let qkv_epilogue_fused = executor
                    .encode_full_attn_qkv_split_buffers(
                        encoder,
                        normed.tensor().buffer(),
                        hidden,
                        weights.qkv_proj,
                        qkv_proj_out.tensor().buffer(),
                        q_raw.tensor().buffer(),
                        gate.tensor().buffer(),
                        dims.q_heads,
                        dims.head_dim,
                    )?
                    .is_some();
                if !qkv_epilogue_fused {
                    executor.encode_matmul_weight_buffers(
                        encoder,
                        normed.tensor().buffer(),
                        1,
                        hidden,
                        weights.qkv_proj,
                        qkv_proj_out.tensor().buffer(),
                        false,
                    )?;
                    self.encode_split_q_gate_with_offset(
                        encoder,
                        qkv_proj_out.tensor().buffer(),
                        0,
                        q_raw.tensor().buffer(),
                        gate.tensor().buffer(),
                        dims.q_heads,
                        dims.head_dim,
                    )?;
                }
            }
        } else {
            executor.encode_rms_norm_rows(
                encoder,
                layer_in,
                weights.input_norm,
                normed.tensor().buffer(),
                1,
                hidden,
                dims.eps,
            )?;
            executor.encode_matmul_weight_buffers(
                encoder,
                normed.tensor().buffer(),
                1,
                hidden,
                weights.qkv_proj,
                qkv_proj_out.tensor().buffer(),
                false,
            )?;
        }
        let k_offset = byte_offset_f32(q_proj_dim, "full-attn routed k offset")?;
        let v_offset = byte_offset_f32(
            q_proj_dim.checked_add(kv_dim).ok_or_else(|| {
                InferError::Dimension("full-attn routed v offset overflows".to_string())
            })?,
            "full-attn routed v offset",
        )?;
        let q_source_buffer = if dims.attn_output_gate {
            q_raw.tensor().buffer()
        } else {
            qkv_proj_out.tensor().buffer()
        };
        self.encode_rms_norm_rope_decode_with_offset(
            encoder,
            q_source_buffer,
            0,
            Some(weights.q_norm),
            q_roped.tensor().buffer(),
            dims.q_heads,
            dims.head_dim,
            dims.rope_dims,
            weights.rope_frequencies,
            dims.position,
            dims.eps,
        )?;
        Self::encode_query_attention_scale(
            executor,
            encoder,
            owned,
            q_roped.tensor().buffer(),
            q_dim,
            dims.head_dim,
            dims.attn_scalar,
        )?;
        self.encode_rms_norm_rope_decode_with_offset(
            encoder,
            qkv_proj_out.tensor().buffer(),
            k_offset,
            Some(weights.k_norm),
            k_roped.tensor().buffer(),
            dims.kv_heads,
            dims.head_dim,
            dims.rope_dims,
            weights.rope_frequencies,
            dims.position,
            dims.eps,
        )?;
        kv.encode_append_kv_with_offsets(
            encoder,
            k_roped.tensor().buffer(),
            0,
            qkv_proj_out.tensor().buffer(),
            v_offset,
        )?;
        kv.encode_attention_decode_windowed(
            encoder,
            q_roped.tensor().buffer(),
            scores.tensor().buffer(),
            ctx.tensor().buffer(),
            dims.window_start,
        )?;
        if dims.attn_output_gate {
            let o_proj_fused = executor
                .encode_full_attn_o_proj_gated_buffers(
                    encoder,
                    ctx.tensor().buffer(),
                    gate.tensor().buffer(),
                    q_dim,
                    weights.o_proj,
                    o_out.tensor().buffer(),
                )?
                .is_some();
            if !o_proj_fused {
                self.encode_attn_gate(
                    encoder,
                    ctx.tensor().buffer(),
                    gate.tensor().buffer(),
                    gated_ctx.tensor().buffer(),
                    q_dim,
                )?;
                executor.encode_matmul_weight_buffers(
                    encoder,
                    gated_ctx.tensor().buffer(),
                    1,
                    q_dim,
                    weights.o_proj,
                    o_out.tensor().buffer(),
                    false,
                )?;
            }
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
        if weights.pre_feedforward_norm.is_some() {
            executor.encode_rms_norm_rows(
                encoder,
                o_out.tensor().buffer(),
                weights.post_norm,
                post_normed.tensor().buffer(),
                1,
                hidden,
                dims.eps,
            )?;
            executor.encode_add_scaled(
                encoder,
                owned,
                layer_in,
                post_normed.tensor().buffer(),
                summed.tensor().buffer(),
                1.0,
                hidden,
            )?;
        } else {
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
        }
        match (weights.pre_feedforward_norm, weights.post_feedforward_norm) {
            (Some(pre_feedforward_norm), Some(post_feedforward_norm)) => self
                .encode_gemma_moe_tail(
                    executor,
                    encoder,
                    owned,
                    summed.tensor().buffer(),
                    layer_out,
                    hidden,
                    dims.eps,
                    GemmaMoeTailWeights {
                        pre_feedforward_norm,
                        post_feedforward_norm,
                        layer_scalar: weights.layer_scalar,
                        moe: weights.moe,
                        top_k: weights.top_k,
                    },
                ),
            (None, None) => executor.encode_moe_routed_buffers(
                encoder,
                owned,
                post_normed.tensor().buffer(),
                Some(summed.tensor().buffer()),
                layer_out,
                hidden,
                weights.moe,
                weights.top_k,
            ),
            _ => Err(InferError::Config(
                "resident Gemma feed-forward norms are partial".to_string(),
            )),
        }
    }

    /// Encodes ONE DENSE full-attn layer (resident decode 1c) in the
    /// shared encoder. The attention/KV prefix is identical to the MoE path, but the tail
    /// runs a dense `gate/up/down` MLP then adds the `summed` residual.
    #[expect(
        clippy::too_many_arguments,
        reason = "layer data flow: executor + KV + weights + dims + ping-pong"
    )]
    pub(crate) fn encode_full_attn_dense_layer(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        kv: &mut FullAttentionMetalState,
        weights: FullAttnDenseLayerWeights<'_>,
        dims: FullAttnLayerDims,
        layer_in: &BufferRef,
        layer_out: &BufferRef,
    ) -> Result<()> {
        let hidden = dims.hidden;
        let q_dim = dims
            .q_heads
            .checked_mul(dims.head_dim)
            .ok_or_else(|| InferError::Dimension("full-attn dense q_dim overflows".to_string()))?;
        let kv_dim = dims
            .kv_heads
            .checked_mul(dims.head_dim)
            .ok_or_else(|| InferError::Dimension("full-attn dense kv_dim overflows".to_string()))?;
        let q_proj_dim = if dims.attn_output_gate {
            q_dim.checked_mul(2).ok_or_else(|| {
                InferError::Dimension("full-attn dense q_gate_dim overflows".to_string())
            })?
        } else {
            q_dim
        };
        let qkv_proj_dim = q_proj_dim
            .checked_add(kv_dim)
            .and_then(|value| value.checked_add(kv_dim))
            .ok_or_else(|| {
                InferError::Dimension("full-attn dense qkv concat overflows".to_string())
            })?;
        let score_cells = dims
            .q_heads
            .checked_mul(kv.capacity())
            .ok_or_else(|| InferError::Dimension("full-attn dense scores overflow".to_string()))?;

        let normed = self.scratch().lease(hidden, GpuElement::F32)?;
        let qkv_proj_out = self.scratch().lease(qkv_proj_dim, GpuElement::F32)?;
        let q_proj_out = self.scratch().lease(q_proj_dim, GpuElement::F32)?;
        let k_raw = self.scratch().lease(kv_dim, GpuElement::F32)?;
        let v_raw = self.scratch().lease(kv_dim, GpuElement::F32)?;
        let v_normed = self.scratch().lease(kv_dim, GpuElement::F32)?;
        let q_raw = self.scratch().lease(q_dim, GpuElement::F32)?;
        let gate = self.scratch().lease(q_dim, GpuElement::F32)?;
        let q_roped = self.scratch().lease(q_dim, GpuElement::F32)?;
        let k_roped = self.scratch().lease(kv_dim, GpuElement::F32)?;
        let scores = self.scratch().lease(score_cells, GpuElement::F32)?;
        let ctx = self.scratch().lease(q_dim, GpuElement::F32)?;
        let gated_ctx = self.scratch().lease(q_dim, GpuElement::F32)?;
        let o_out = self.scratch().lease(hidden, GpuElement::F32)?;
        let summed = self.scratch().lease(hidden, GpuElement::F32)?;
        let post_normed = self.scratch().lease(hidden, GpuElement::F32)?;

        let mut qkv_concat_used = false;
        if dims.attn_output_gate {
            if let Some(qkv_proj) = weights.qkv_proj {
                qkv_concat_used = executor
                    .encode_full_attn_qkv_split_rms_buffers(
                        encoder,
                        layer_in,
                        weights.input_norm,
                        dims.eps,
                        hidden,
                        qkv_proj,
                        qkv_proj_out.tensor().buffer(),
                        q_raw.tensor().buffer(),
                        gate.tensor().buffer(),
                        dims.q_heads,
                        dims.head_dim,
                    )?
                    .is_some();
            }
        }
        if !qkv_concat_used {
            executor.encode_rms_norm_rows(
                encoder,
                layer_in,
                weights.input_norm,
                normed.tensor().buffer(),
                1,
                hidden,
                dims.eps,
            )?;
            if dims.attn_output_gate {
                if let Some(qkv_proj) = weights.qkv_proj {
                    qkv_concat_used = executor
                        .encode_full_attn_qkv_split_buffers(
                            encoder,
                            normed.tensor().buffer(),
                            hidden,
                            qkv_proj,
                            qkv_proj_out.tensor().buffer(),
                            q_raw.tensor().buffer(),
                            gate.tensor().buffer(),
                            dims.q_heads,
                            dims.head_dim,
                        )?
                        .is_some();
                    if !qkv_concat_used {
                        executor.encode_matmul_weight_buffers(
                            encoder,
                            normed.tensor().buffer(),
                            1,
                            hidden,
                            qkv_proj,
                            qkv_proj_out.tensor().buffer(),
                            false,
                        )?;
                        self.encode_split_q_gate_with_offset(
                            encoder,
                            qkv_proj_out.tensor().buffer(),
                            0,
                            q_raw.tensor().buffer(),
                            gate.tensor().buffer(),
                            dims.q_heads,
                            dims.head_dim,
                        )?;
                        qkv_concat_used = true;
                    }
                }
            } else if weights.qkv_proj_without_gate {
                if let Some(qkv_proj) = weights.qkv_proj {
                    let projected = executor.encode_matmul_weight_buffers(
                        encoder,
                        normed.tensor().buffer(),
                        1,
                        hidden,
                        qkv_proj,
                        qkv_proj_out.tensor().buffer(),
                        false,
                    )?;
                    if projected != qkv_proj_dim {
                        return Err(InferError::Dimension(format!(
                            "full-attn dense qkv yields {projected}, expected {qkv_proj_dim}"
                        )));
                    }
                    #[cfg(test)]
                    QKV_CONCAT_NO_GATE_HITS.with(|hits| hits.set(hits.get() + 1));
                    qkv_concat_used = true;
                }
            }
            if !qkv_concat_used {
                executor.encode_matmul_weight_buffers(
                    encoder,
                    normed.tensor().buffer(),
                    1,
                    hidden,
                    weights.q_proj,
                    q_proj_out.tensor().buffer(),
                    false,
                )?;
                executor.encode_matmul_weight_buffers(
                    encoder,
                    normed.tensor().buffer(),
                    1,
                    hidden,
                    weights.k_proj,
                    k_raw.tensor().buffer(),
                    false,
                )?;
                executor.encode_matmul_weight_buffers(
                    encoder,
                    normed.tensor().buffer(),
                    1,
                    hidden,
                    weights.v_proj,
                    v_raw.tensor().buffer(),
                    false,
                )?;
                if dims.attn_output_gate {
                    self.encode_split_q_gate(
                        encoder,
                        q_proj_out.tensor().buffer(),
                        q_raw.tensor().buffer(),
                        gate.tensor().buffer(),
                        dims.q_heads,
                        dims.head_dim,
                    )?;
                }
            }
        }
        let q_source_buffer = if dims.attn_output_gate {
            q_raw.tensor().buffer()
        } else if qkv_concat_used {
            qkv_proj_out.tensor().buffer()
        } else {
            q_proj_out.tensor().buffer()
        };
        self.encode_rms_norm_rope_decode_with_offset(
            encoder,
            q_source_buffer,
            0,
            weights.q_norm,
            q_roped.tensor().buffer(),
            dims.q_heads,
            dims.head_dim,
            dims.rope_dims,
            weights.rope_frequencies,
            dims.position,
            dims.eps,
        )?;
        Self::encode_query_attention_scale(
            executor,
            encoder,
            owned,
            q_roped.tensor().buffer(),
            q_dim,
            dims.head_dim,
            dims.attn_scalar,
        )?;
        // K/V sources of the token: sub-views of the concatenated QKV or separate
        // projections; V normed first (independent of the K rotation).
        let (k_source, k_offset, v_offset) = if qkv_concat_used {
            (
                qkv_proj_out.tensor().buffer(),
                byte_offset_f32(q_proj_dim, "full-attn dense k offset")?,
                byte_offset_f32(
                    q_proj_dim.checked_add(kv_dim).ok_or_else(|| {
                        InferError::Dimension("full-attn dense v offset overflows".to_string())
                    })?,
                    "full-attn dense v offset",
                )?,
            )
        } else {
            (k_raw.tensor().buffer(), 0, 0)
        };
        let (v_source, v_offset) = if weights.value_norm {
            if qkv_concat_used {
                executor.encode_copy_with_offsets(
                    encoder,
                    qkv_proj_out.tensor().buffer(),
                    v_offset,
                    v_raw.tensor().buffer(),
                    0,
                    kv_dim,
                )?;
            }
            executor.encode_rms_norm_heads_no_scale_rows(
                encoder,
                v_raw.tensor().buffer(),
                v_normed.tensor().buffer(),
                1,
                dims.kv_heads,
                dims.head_dim,
                dims.eps,
            )?;
            (v_normed.tensor().buffer(), 0)
        } else if qkv_concat_used {
            (qkv_proj_out.tensor().buffer(), v_offset)
        } else {
            (v_raw.tensor().buffer(), 0)
        };
        // TODO: widen the fused append to Qwen and Gemma (value_norm, separate V,
        // K=V) after an integrated A/B at the real dimensions; only flint (sinks)
        // is proven on real weights.
        let fused = if kv.has_sinks() {
            kv.encode_rope_append_kv(
                encoder,
                k_source,
                k_offset,
                weights.k_norm,
                v_source,
                v_offset,
                &dims,
                weights.rope_frequencies,
            )?
        } else {
            false
        };
        if !fused {
            self.encode_rms_norm_rope_decode_with_offset(
                encoder,
                k_source,
                k_offset,
                weights.k_norm,
                k_roped.tensor().buffer(),
                dims.kv_heads,
                dims.head_dim,
                dims.rope_dims,
                weights.rope_frequencies,
                dims.position,
                dims.eps,
            )?;
            kv.encode_append_kv_with_offsets(
                encoder,
                k_roped.tensor().buffer(),
                0,
                v_source,
                v_offset,
            )?;
        }
        kv.encode_attention_decode_windowed(
            encoder,
            q_roped.tensor().buffer(),
            scores.tensor().buffer(),
            ctx.tensor().buffer(),
            dims.window_start,
        )?;
        if dims.attn_output_gate {
            let o_proj_fused = executor
                .encode_full_attn_o_proj_gated_buffers(
                    encoder,
                    ctx.tensor().buffer(),
                    gate.tensor().buffer(),
                    q_dim,
                    weights.o_proj,
                    o_out.tensor().buffer(),
                )?
                .is_some();
            if !o_proj_fused {
                self.encode_attn_gate(
                    encoder,
                    ctx.tensor().buffer(),
                    gate.tensor().buffer(),
                    gated_ctx.tensor().buffer(),
                    q_dim,
                )?;
                executor.encode_matmul_weight_buffers(
                    encoder,
                    gated_ctx.tensor().buffer(),
                    1,
                    q_dim,
                    weights.o_proj,
                    o_out.tensor().buffer(),
                    false,
                )?;
            }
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
        if weights.pre_feedforward_norm.is_some() {
            executor.encode_rms_norm_rows(
                encoder,
                o_out.tensor().buffer(),
                weights.post_norm,
                post_normed.tensor().buffer(),
                1,
                hidden,
                dims.eps,
            )?;
            executor.encode_add_scaled(
                encoder,
                owned,
                layer_in,
                post_normed.tensor().buffer(),
                summed.tensor().buffer(),
                1.0,
                hidden,
            )?;
        } else {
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
        }
        if let Some(parallel_moe) = weights.parallel_moe {
            return self.encode_gemma_parallel_moe_tail(
                executor,
                encoder,
                owned,
                summed.tensor().buffer(),
                layer_out,
                1,
                hidden,
                dims.eps,
                parallel_moe,
            );
        }
        match (weights.pre_feedforward_norm, weights.post_feedforward_norm) {
            (Some(pre_feedforward_norm), Some(post_feedforward_norm)) => self
                .encode_gemma_dense_tail(
                    executor,
                    encoder,
                    owned,
                    summed.tensor().buffer(),
                    layer_out,
                    1,
                    hidden,
                    dims.eps,
                    weights.gate_proj,
                    weights.up_proj,
                    weights.down_proj,
                    GemmaDenseTailWeights {
                        pre_feedforward_norm,
                        post_feedforward_norm,
                        layer_scalar: weights.layer_scalar,
                    },
                ),
            (None, None) => {
                // flint: residual + sigmoid-routed, then the shared expert without
                // gate added by the dense tail (score 1.0), the same sum as
                // the CPU oracle, up to the f32 accumulation order.
                let routed = match weights.sigmoid_moe {
                    Some((moe, top_k)) => {
                        let routed = self.scratch().lease(hidden, GpuElement::F32)?;
                        executor.encode_moe_routed_sigmoid_buffers(
                            encoder,
                            owned,
                            post_normed.tensor().buffer(),
                            Some(summed.tensor().buffer()),
                            routed.tensor().buffer(),
                            hidden,
                            moe,
                            top_k,
                        )?;
                        Some(routed)
                    }
                    None => None,
                };
                let residual = routed
                    .as_ref()
                    .map_or(summed.tensor().buffer(), |routed| routed.tensor().buffer());
                self.encode_dense_tail(
                    executor,
                    encoder,
                    owned,
                    post_normed.tensor().buffer(),
                    residual,
                    layer_out,
                    hidden,
                    weights.gate_proj,
                    weights.up_proj,
                    weights.down_proj,
                    weights.tail_score,
                )
            }
            _ => Err(InferError::Config(
                "resident Gemma feed-forward norms are partial".to_string(),
            )),
        }
    }

    /// Encodes a DENSE full-attn layer over `rows` contiguous positions.
    ///
    /// The QKV/O projections and the dense MLP are batched. The RoPE, the KV append
    /// and the attention stay strictly ordered by position to preserve the
    /// causal mask and the resident KV state.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched data flow of a dense full-attn layer"
    )]
    pub(crate) fn encode_full_attn_dense_layer_rows(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        kv: &mut FullAttentionMetalState,
        weights: FullAttnDenseLayerWeights<'_>,
        dims: FullAttnLayerDims,
        rows: usize,
        layer_in: &BufferRef,
        layer_out: &BufferRef,
    ) -> Result<()> {
        if rows == 1 {
            return self.encode_full_attn_dense_layer(
                executor, encoder, owned, kv, weights, dims, layer_in, layer_out,
            );
        }
        self.encode_full_attn_dense_layer_rows_impl(
            executor, encoder, owned, kv, weights, dims, rows, None, None, layer_in, layer_out,
        )
    }

    /// Encodes a shared full-attn MoE layer (Qwen3.5/3.6 MoE) over `rows`
    /// contiguous positions: row-wise attention of the dense path (output
    /// gate), then row-wise shared MoE tail. `rows == 1` delegates to the
    /// single-row [`Self::encode_full_attn_layer`], like the dense path.
    ///
    /// # Errors
    ///
    /// Returns an error on Gemma feed-forward norms (out of scope) or
    /// if encoding fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched data flow of a full-attn MoE layer"
    )]
    pub(crate) fn encode_full_attn_moe_layer_rows(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        kv: &mut FullAttentionMetalState,
        weights: FullAttnLayerWeights<'_>,
        dims: FullAttnLayerDims,
        rows: usize,
        layer_in: &BufferRef,
        layer_out: &BufferRef,
    ) -> Result<()> {
        if rows == 1 {
            return self.encode_full_attn_layer(
                executor, encoder, owned, kv, weights, dims, layer_in, layer_out,
            );
        }
        if weights.pre_feedforward_norm.is_some() || weights.post_feedforward_norm.is_some() {
            return Err(InferError::Config(
                "batched full-attn MoE without Gemma feed-forward norms".to_string(),
            ));
        }
        // NOTE: filler weights. gate/up/down and `tail_score` only serve the
        // dense tail, which `shared_moe` replaces: `o_proj` and `input_norm`
        // hold their place without ever being read as such.
        let attention = FullAttnDenseLayerWeights {
            rope_frequencies: weights.rope_frequencies,
            input_norm: weights.input_norm,
            qkv_proj: weights.qkv_proj,
            qkv_proj_without_gate: false,
            value_norm: false,
            q_proj: weights.q_proj,
            k_proj: weights.k_proj,
            v_proj: weights.v_proj,
            o_proj: weights.o_proj,
            q_norm: Some(weights.q_norm),
            k_norm: Some(weights.k_norm),
            post_norm: weights.post_norm,
            pre_feedforward_norm: None,
            post_feedforward_norm: None,
            layer_scalar: weights.layer_scalar,
            gate_proj: weights.o_proj,
            up_proj: weights.o_proj,
            down_proj: weights.o_proj,
            tail_score: weights.input_norm,
            parallel_moe: None,
            sigmoid_moe: None,
        };
        self.encode_full_attn_dense_layer_rows_impl(
            executor,
            encoder,
            owned,
            kv,
            attention,
            dims,
            rows,
            None,
            Some((weights.moe, weights.top_k)),
            layer_in,
            layer_out,
        )
    }

    /// Variant of [`Self::encode_full_attn_dense_layer_rows`] whose position is
    /// read on the GPU: row `row` rotated and written at `ctrl[slot] + row`, attention over
    /// `ctrl[slot] + row + 1` rows. `dims.position` and `kv.len()` are ignored;
    /// `kv.len()` is not modified (resync `kv.truncate(...)` after the block).
    /// Preconditions (otherwise `Err` before any dispatch, caller falls back): f32 KV,
    /// `dims.window_start == 0`, `max_position + rows <= kv.capacity()`,
    /// `rows <= GPU_POSITION_MAX_ROWS`, `attn_output_gate`. No commit or wait.
    ///
    /// # Errors
    ///
    /// Returns an error if a precondition fails or if encoding fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched data flow of a dense full-attn layer + GPU position"
    )]
    pub(crate) fn encode_full_attn_dense_layer_rows_gpu_position(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        kv: &mut FullAttentionMetalState,
        weights: FullAttnDenseLayerWeights<'_>,
        dims: FullAttnLayerDims,
        position: GpuPosition<'_>,
        rows: usize,
        layer_in: &BufferRef,
        layer_out: &BufferRef,
    ) -> Result<()> {
        self.encode_full_attn_dense_layer_rows_impl(
            executor,
            encoder,
            owned,
            kv,
            weights,
            dims,
            rows,
            Some(position),
            None,
            layer_in,
            layer_out,
        )
    }

    /// K/V append of one row: GPU position if `gpu_rows`, otherwise host `len`.
    fn encode_append_kv_row(
        encoder: &ComputeCommandEncoderRef,
        kv: &mut FullAttentionMetalState,
        gpu_rows: Option<&GpuPositionRows<'_>>,
        row: usize,
        k_buf: &BufferRef,
        v_buf: &BufferRef,
        v_offset: u64,
    ) -> Result<()> {
        match gpu_rows {
            Some(gpu_rows) => {
                kv.encode_append_kv_gpu_position(encoder, k_buf, 0, v_buf, v_offset, gpu_rows, row)
            }
            None => kv.encode_append_kv_with_offsets(encoder, k_buf, 0, v_buf, v_offset),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "batched data flow of a dense full-attn layer"
    )]
    fn encode_full_attn_dense_layer_rows_impl(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        kv: &mut FullAttentionMetalState,
        weights: FullAttnDenseLayerWeights<'_>,
        dims: FullAttnLayerDims,
        rows: usize,
        gpu_position: Option<GpuPosition<'_>>,
        shared_moe: Option<(&MetalMoeSharedWeights, usize)>,
        layer_in: &BufferRef,
        layer_out: &BufferRef,
    ) -> Result<()> {
        let hidden = dims.hidden;
        let q_dim = dims.q_heads.checked_mul(dims.head_dim).ok_or_else(|| {
            InferError::Dimension("full-attn dense rows q_dim overflows".to_string())
        })?;
        let kv_dim = dims.kv_heads.checked_mul(dims.head_dim).ok_or_else(|| {
            InferError::Dimension("full-attn dense rows kv_dim overflows".to_string())
        })?;
        let q_proj_dim = if dims.attn_output_gate {
            q_dim.checked_mul(2).ok_or_else(|| {
                InferError::Dimension("full-attn dense rows q_gate_dim overflows".to_string())
            })?
        } else {
            q_dim
        };
        if !dims.attn_output_gate {
            return Err(InferError::Config(
                "batched dense full-attn expects attn_output_gate=true".to_string(),
            ));
        }
        if weights.sigmoid_moe.is_some() {
            return Err(InferError::Config(
                "batched dense full-attn without sigmoid MoE (flint)".to_string(),
            ));
        }
        let qkv_proj_dim = q_proj_dim
            .checked_add(kv_dim)
            .and_then(|value| value.checked_add(kv_dim))
            .ok_or_else(|| {
                InferError::Dimension("full-attn dense rows qkv concat overflows".to_string())
            })?;
        let batch_hidden = rows.checked_mul(hidden).ok_or_else(|| {
            InferError::Dimension("full-attn dense rows hidden overflows".to_string())
        })?;
        let batch_qkv = rows.checked_mul(qkv_proj_dim).ok_or_else(|| {
            InferError::Dimension("full-attn dense rows qkv overflows".to_string())
        })?;
        let batch_q_proj = rows.checked_mul(q_proj_dim).ok_or_else(|| {
            InferError::Dimension("full-attn dense rows q_proj overflows".to_string())
        })?;
        let batch_kv = rows.checked_mul(kv_dim).ok_or_else(|| {
            InferError::Dimension("full-attn dense rows kv overflows".to_string())
        })?;
        let batch_q = rows
            .checked_mul(q_dim)
            .ok_or_else(|| InferError::Dimension("full-attn dense rows q overflows".to_string()))?;
        let score_cells = dims.q_heads.checked_mul(kv.capacity()).ok_or_else(|| {
            InferError::Dimension("full-attn dense rows scores overflow".to_string())
        })?;
        // GPU position preconditions checked here, before any dispatch.
        let gpu_rows = match gpu_position {
            Some(position) => Some(self.encode_gpu_position_rows(
                encoder,
                &*kv,
                position,
                dims.q_heads,
                dims.kv_heads,
                dims.rope_dims,
                dims.window_start,
                rows,
            )?),
            None => None,
        };

        let normed = self.scratch().lease(batch_hidden, GpuElement::F32)?;
        let qkv_proj_out = self.scratch().lease(batch_qkv, GpuElement::F32)?;
        let q_proj_out = self.scratch().lease(batch_q_proj, GpuElement::F32)?;
        let k_proj_out = self.scratch().lease(batch_kv, GpuElement::F32)?;
        let v_proj_out = self.scratch().lease(batch_kv, GpuElement::F32)?;
        let v_row = self.scratch().lease(kv_dim, GpuElement::F32)?;
        let v_normed = self.scratch().lease(kv_dim, GpuElement::F32)?;
        let q_raw = self.scratch().lease(batch_q, GpuElement::F32)?;
        let gate = self.scratch().lease(batch_q, GpuElement::F32)?;
        let q_roped = self.scratch().lease(q_dim, GpuElement::F32)?;
        let k_roped = self.scratch().lease(kv_dim, GpuElement::F32)?;
        let scores = self.scratch().lease(score_cells, GpuElement::F32)?;
        let ctx_row = self.scratch().lease(q_dim, GpuElement::F32)?;
        let ctx = self.scratch().lease(batch_q, GpuElement::F32)?;
        let gated_ctx = self.scratch().lease(batch_q, GpuElement::F32)?;
        let o_out = self.scratch().lease(batch_hidden, GpuElement::F32)?;
        let summed = self.scratch().lease(batch_hidden, GpuElement::F32)?;
        let post_normed = self.scratch().lease(batch_hidden, GpuElement::F32)?;

        // The mono path fuses the input norm into the concatenated QKV (`qkv_split_rms`,
        // reduction of `rms_norm_simd`): always in MoE, with output gate in
        // dense. We normalize like it does to keep its bits.
        let mono_tries_fused = shared_moe.is_some() || dims.attn_output_gate;
        let mono_fused_norm = weights
            .qkv_proj
            .filter(|_| mono_tries_fused)
            .filter(|qkv_proj| executor.full_attn_qkv_split_rms_applies(qkv_proj, hidden));
        match mono_fused_norm {
            Some(qkv_proj) => executor.encode_rms_norm_rows_matching_solo(
                encoder,
                layer_in,
                weights.input_norm,
                normed.tensor().buffer(),
                rows,
                hidden,
                dims.eps,
                qkv_proj,
                true,
            )?,
            None => executor.encode_rms_norm_rows(
                encoder,
                layer_in,
                weights.input_norm,
                normed.tensor().buffer(),
                rows,
                hidden,
                dims.eps,
            )?,
        }
        if let Some(qkv_proj) = weights.qkv_proj {
            let out_dim = executor.encode_matmul_weight_buffers(
                encoder,
                normed.tensor().buffer(),
                rows,
                hidden,
                qkv_proj,
                qkv_proj_out.tensor().buffer(),
                false,
            )?;
            if out_dim != qkv_proj_dim {
                return Err(InferError::Dimension(format!(
                    "full-attn dense rows qkv yields {out_dim}, expected {qkv_proj_dim}"
                )));
            }
        } else {
            let q_out_dim = executor.encode_matmul_weight_buffers(
                encoder,
                normed.tensor().buffer(),
                rows,
                hidden,
                weights.q_proj,
                q_proj_out.tensor().buffer(),
                false,
            )?;
            if q_out_dim != q_proj_dim {
                return Err(InferError::Dimension(format!(
                    "full-attn dense rows q_proj yields {q_out_dim}, expected {q_proj_dim}"
                )));
            }
            let k_out_dim = executor.encode_matmul_weight_buffers(
                encoder,
                normed.tensor().buffer(),
                rows,
                hidden,
                weights.k_proj,
                k_proj_out.tensor().buffer(),
                false,
            )?;
            if k_out_dim != kv_dim {
                return Err(InferError::Dimension(format!(
                    "full-attn dense rows k_proj yields {k_out_dim}, expected {kv_dim}"
                )));
            }
            let v_out_dim = executor.encode_matmul_weight_buffers(
                encoder,
                normed.tensor().buffer(),
                rows,
                hidden,
                weights.v_proj,
                v_proj_out.tensor().buffer(),
                false,
            )?;
            if v_out_dim != kv_dim {
                return Err(InferError::Dimension(format!(
                    "full-attn dense rows v_proj yields {v_out_dim}, expected {kv_dim}"
                )));
            }
        }

        executor.encode_split_q_gate_rows_with_stride(
            encoder,
            if weights.qkv_proj.is_some() {
                qkv_proj_out.tensor().buffer()
            } else {
                q_proj_out.tensor().buffer()
            },
            q_raw.tensor().buffer(),
            gate.tensor().buffer(),
            rows,
            dims.q_heads,
            dims.head_dim,
            if weights.qkv_proj.is_some() {
                qkv_proj_dim
            } else {
                q_proj_dim
            },
        )?;

        let k_base = q_proj_dim;
        let v_base = q_proj_dim.checked_add(kv_dim).ok_or_else(|| {
            InferError::Dimension("full-attn dense rows v base overflows".to_string())
        })?;
        // Fused row-wise path (host position, full window, no V norm):
        // RoPE Q, RoPE K, append K, append V, attention → one dispatch each, direct
        // write of `ctx[row]`. Otherwise, historical per-row loop.
        let fused_rows = gpu_rows.is_none()
            && dims.window_start == 0
            && !weights.value_norm
            && full_rows_fused_enabled()
            && kv.rows_fused_supported();
        // The per-row loop assumes a chain (position + row, causal):
        // reject rather than a wrong attention under a verification tree.
        if !fused_rows && crate::metal_backend::verify_tree().is_some() {
            return Err(InferError::Config(
                "tree verification: fused row-wise full-attn path unavailable".to_string(),
            ));
        }
        if fused_rows {
            let kernels = self.rows_kernels()?;
            let q_roped_rows = self.scratch().lease(batch_q, GpuElement::F32)?;
            let k_roped_rows = self.scratch().lease(batch_kv, GpuElement::F32)?;
            self.encode_rms_norm_rope_decode_rows(
                encoder,
                kernels,
                q_raw.tensor().buffer(),
                0,
                q_dim,
                weights.q_norm,
                q_roped_rows.tensor().buffer(),
                q_dim,
                dims.q_heads,
                dims.head_dim,
                dims.rope_dims,
                weights.rope_frequencies,
                dims.position,
                rows,
                dims.eps,
            )?;
            Self::encode_query_attention_scale(
                executor,
                encoder,
                owned,
                q_roped_rows.tensor().buffer(),
                batch_q,
                dims.head_dim,
                dims.attn_scalar,
            )?;
            let (kv_source, k_offset, v_offset, kv_stride) = if weights.qkv_proj.is_some() {
                (
                    qkv_proj_out.tensor().buffer(),
                    byte_offset_f32(k_base, "full-attn dense rows k base")?,
                    byte_offset_f32(v_base, "full-attn dense rows v base")?,
                    qkv_proj_dim,
                )
            } else {
                (k_proj_out.tensor().buffer(), 0, 0, kv_dim)
            };
            self.encode_rms_norm_rope_decode_rows(
                encoder,
                kernels,
                kv_source,
                k_offset,
                kv_stride,
                weights.k_norm,
                k_roped_rows.tensor().buffer(),
                kv_dim,
                dims.kv_heads,
                dims.head_dim,
                dims.rope_dims,
                weights.rope_frequencies,
                dims.position,
                rows,
                dims.eps,
            )?;
            let v_source = if weights.qkv_proj.is_some() {
                kv_source
            } else {
                v_proj_out.tensor().buffer()
            };
            kv.encode_append_kv_rows(
                encoder,
                kernels,
                k_roped_rows.tensor().buffer(),
                0,
                kv_dim,
                v_source,
                v_offset,
                kv_stride,
                rows,
            )?;
            kv.encode_attention_decode_rows(
                encoder,
                kernels,
                q_roped_rows.tensor().buffer(),
                ctx.tensor().buffer(),
                rows,
                None,
            )?;
        }
        let loop_rows = if fused_rows { 0 } else { rows };
        for row in 0..loop_rows {
            let q_row_offset = row
                .checked_mul(q_dim)
                .ok_or_else(|| InferError::Dimension("full-attn dense q row overflows".to_string()))
                .and_then(|offset| byte_offset_f32(offset, "full-attn dense q row offset"))?;
            let rope_q = match &gpu_rows {
                Some(gpu_rows) => gpu_rows.rope_q(row),
                None => rope_dims_param(
                    dims.q_heads,
                    dims.head_dim,
                    dims.rope_dims,
                    dims.position + row,
                )?,
            };
            self.encode_rms_norm_rope_decode_param(
                encoder,
                q_raw.tensor().buffer(),
                q_row_offset,
                weights.q_norm,
                q_roped.tensor().buffer(),
                dims.q_heads,
                rope_q,
                weights.rope_frequencies,
                dims.eps,
            )?;
            Self::encode_query_attention_scale(
                executor,
                encoder,
                owned,
                q_roped.tensor().buffer(),
                q_dim,
                dims.head_dim,
                dims.attn_scalar,
            )?;
            let k_offset = if weights.qkv_proj.is_some() {
                let qkv_row = row.checked_mul(qkv_proj_dim).ok_or_else(|| {
                    InferError::Dimension("full-attn dense rows offset overflows".to_string())
                })?;
                byte_offset_f32(
                    qkv_row.checked_add(k_base).ok_or_else(|| {
                        InferError::Dimension("full-attn dense rows k offset overflows".to_string())
                    })?,
                    "full-attn dense rows k offset",
                )?
            } else {
                let k_row = row.checked_mul(kv_dim).ok_or_else(|| {
                    InferError::Dimension(
                        "full-attn dense rows split k offset overflows".to_string(),
                    )
                })?;
                byte_offset_f32(k_row, "full-attn dense rows split k offset")?
            };
            let rope_k = match &gpu_rows {
                Some(gpu_rows) => gpu_rows.rope_k(row),
                None => rope_dims_param(
                    dims.kv_heads,
                    dims.head_dim,
                    dims.rope_dims,
                    dims.position + row,
                )?,
            };
            self.encode_rms_norm_rope_decode_param(
                encoder,
                if weights.qkv_proj.is_some() {
                    qkv_proj_out.tensor().buffer()
                } else {
                    k_proj_out.tensor().buffer()
                },
                k_offset,
                weights.k_norm,
                k_roped.tensor().buffer(),
                dims.kv_heads,
                rope_k,
                weights.rope_frequencies,
                dims.eps,
            )?;
            let v_offset = if weights.qkv_proj.is_some() {
                let qkv_row = row.checked_mul(qkv_proj_dim).ok_or_else(|| {
                    InferError::Dimension("full-attn dense rows offset overflows".to_string())
                })?;
                byte_offset_f32(
                    qkv_row.checked_add(v_base).ok_or_else(|| {
                        InferError::Dimension("full-attn dense rows v offset overflows".to_string())
                    })?,
                    "full-attn dense rows v offset",
                )?
            } else {
                let v_row = row.checked_mul(kv_dim).ok_or_else(|| {
                    InferError::Dimension(
                        "full-attn dense rows split v offset overflows".to_string(),
                    )
                })?;
                byte_offset_f32(v_row, "full-attn dense rows split v offset")?
            };
            let v_source = if weights.qkv_proj.is_some() {
                qkv_proj_out.tensor().buffer()
            } else {
                v_proj_out.tensor().buffer()
            };
            if weights.value_norm {
                executor.encode_copy_with_offsets(
                    encoder,
                    v_source,
                    v_offset,
                    v_row.tensor().buffer(),
                    0,
                    kv_dim,
                )?;
                executor.encode_rms_norm_heads_no_scale_rows(
                    encoder,
                    v_row.tensor().buffer(),
                    v_normed.tensor().buffer(),
                    1,
                    dims.kv_heads,
                    dims.head_dim,
                    dims.eps,
                )?;
                Self::encode_append_kv_row(
                    encoder,
                    kv,
                    gpu_rows.as_ref(),
                    row,
                    k_roped.tensor().buffer(),
                    v_normed.tensor().buffer(),
                    0,
                )?;
            } else {
                Self::encode_append_kv_row(
                    encoder,
                    kv,
                    gpu_rows.as_ref(),
                    row,
                    k_roped.tensor().buffer(),
                    v_source,
                    v_offset,
                )?;
            }
            match &gpu_rows {
                Some(gpu_rows) => kv.encode_attention_decode_gpu_position(
                    encoder,
                    q_roped.tensor().buffer(),
                    scores.tensor().buffer(),
                    ctx_row.tensor().buffer(),
                    gpu_rows,
                    row,
                )?,
                None => kv.encode_attention_decode_windowed(
                    encoder,
                    q_roped.tensor().buffer(),
                    scores.tensor().buffer(),
                    ctx_row.tensor().buffer(),
                    dims.window_start,
                )?,
            }
            let gated_offset = row
                .checked_mul(q_dim)
                .ok_or_else(|| {
                    InferError::Dimension("full-attn dense rows gated ctx overflows".to_string())
                })
                .and_then(|offset| {
                    byte_offset_f32(offset, "full-attn dense rows gated ctx offset")
                })?;
            executor.encode_copy_with_offsets(
                encoder,
                ctx_row.tensor().buffer(),
                0,
                ctx.tensor().buffer(),
                gated_offset,
                q_dim,
            )?;
        }
        executor.encode_attn_gate_rows(
            encoder,
            ctx.tensor().buffer(),
            gate.tensor().buffer(),
            gated_ctx.tensor().buffer(),
            batch_q,
        )?;
        let o_dim = executor.encode_matmul_weight_buffers(
            encoder,
            gated_ctx.tensor().buffer(),
            rows,
            q_dim,
            weights.o_proj,
            o_out.tensor().buffer(),
            false,
        )?;
        if o_dim != hidden {
            return Err(InferError::Dimension(format!(
                "full-attn dense rows o_proj yields {o_dim}, expected {hidden}"
            )));
        }
        if weights.pre_feedforward_norm.is_some() {
            executor.encode_rms_norm_rows(
                encoder,
                o_out.tensor().buffer(),
                weights.post_norm,
                post_normed.tensor().buffer(),
                rows,
                hidden,
                dims.eps,
            )?;
            executor.encode_add_scaled(
                encoder,
                owned,
                layer_in,
                post_normed.tensor().buffer(),
                summed.tensor().buffer(),
                1.0,
                batch_hidden,
            )?;
        } else {
            executor.encode_add_rms_norm_rows(
                encoder,
                layer_in,
                o_out.tensor().buffer(),
                weights.post_norm,
                summed.tensor().buffer(),
                post_normed.tensor().buffer(),
                rows,
                hidden,
                dims.eps,
            )?;
        }
        if let Some((moe, top_k)) = shared_moe {
            return Self::encode_moe_shared_tail_rows(
                "moe_full",
                executor,
                encoder,
                owned,
                post_normed.tensor().buffer(),
                summed.tensor().buffer(),
                layer_out,
                rows,
                hidden,
                moe,
                top_k,
            );
        }
        if let Some(parallel_moe) = weights.parallel_moe {
            return self.encode_gemma_parallel_moe_tail(
                executor,
                encoder,
                owned,
                summed.tensor().buffer(),
                layer_out,
                rows,
                hidden,
                dims.eps,
                parallel_moe,
            );
        }
        match (weights.pre_feedforward_norm, weights.post_feedforward_norm) {
            (Some(pre_feedforward_norm), Some(post_feedforward_norm)) => self
                .encode_gemma_dense_tail(
                    executor,
                    encoder,
                    owned,
                    summed.tensor().buffer(),
                    layer_out,
                    rows,
                    hidden,
                    dims.eps,
                    weights.gate_proj,
                    weights.up_proj,
                    weights.down_proj,
                    GemmaDenseTailWeights {
                        pre_feedforward_norm,
                        post_feedforward_norm,
                        layer_scalar: weights.layer_scalar,
                    },
                ),
            (None, None) => self.encode_dense_tail_rows(
                executor,
                encoder,
                owned,
                post_normed.tensor().buffer(),
                summed.tensor().buffer(),
                layer_out,
                rows,
                hidden,
                weights.gate_proj,
                weights.up_proj,
                weights.down_proj,
                weights.tail_score,
            ),
            _ => Err(InferError::Config(
                "resident Gemma feed-forward norms are partial".to_string(),
            )),
        }
    }

    /// Encodes ONE linear-attn layer (resident decode 1c) in the SHARED encoder:
    /// `layer_in [hidden]` → `layer_out [hidden]`, with no commit or readback.
    /// Reproduces `linear.forward_cached_with_runtime` + the MoE/shared tail
    /// (decoder.rs) on the GPU: `rms_norm` → [`MetalExecutor::encode_linear_attn_resident`]
    /// (resident conv/ssm) → fused residual+post_norm → MoE+shared into
    /// `layer_out`.
    ///
    /// MAJOR 5 (SSM race): the `linear_attn_gated_delta_f32` kernel partitions
    /// the SSM state per cell (a disjoint block per `value_index`, one cell per
    /// lane) → no inter-thread read-after-write; the phase1→phase2 RAW is
    /// intra-lane (program order). Same disjoint discipline as the conv. No
    /// barrier needed; the state is only read again at the next token (separate CB).
    ///
    /// # Errors
    ///
    /// Propagates any encoding error (dimension, Metal).
    #[expect(
        clippy::too_many_arguments,
        reason = "layer data flow: executor + conv/ssm state + weights + spec + ping-pong"
    )]
    pub(crate) fn encode_linear_attn_layer(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        state: &LinearAttentionMetalState,
        weights: LinearAttnLayerWeights<'_>,
        spec: LinearAttentionStepSpec,
        res_dims: LinearAttnResidentDims,
        hidden: usize,
        eps: f32,
        layer_in: &BufferRef,
        layer_out: &BufferRef,
    ) -> Result<()> {
        // Scratch of ONE layer (reuses the `hidden` slots of the full-attn layers).
        let attn_out = self.scratch().lease(hidden, GpuElement::F32)?;
        let summed = self.scratch().lease(hidden, GpuElement::F32)?;
        let post_normed = self.scratch().lease(hidden, GpuElement::F32)?;

        if crate::runtime_flags::verify_skip("linear_attn") {
            executor.encode_copy_with_offsets(
                encoder,
                layer_in,
                0,
                attn_out.tensor().buffer(),
                0,
                hidden,
            )?;
        } else {
            executor.encode_linear_attn_resident_dense_buffers(
                encoder,
                layer_in,
                Some((weights.input_norm, eps)),
                attn_out.tensor().buffer(),
                weights.linear,
                state,
                spec,
                res_dims,
            )?;
        }
        executor.encode_add_rms_norm_rows(
            encoder,
            layer_in,
            attn_out.tensor().buffer(),
            weights.post_norm,
            summed.tensor().buffer(),
            post_normed.tensor().buffer(),
            1,
            hidden,
            eps,
        )?;
        if crate::runtime_flags::verify_skip("moe_linear") {
            executor.encode_copy_with_offsets(
                encoder,
                summed.tensor().buffer(),
                0,
                layer_out,
                0,
                hidden,
            )?;
        } else {
            executor.encode_moe_shared_buffers(
                encoder,
                owned,
                post_normed.tensor().buffer(),
                Some(summed.tensor().buffer()),
                layer_out,
                hidden,
                weights.moe,
                weights.top_k,
            )?;
        }
        Ok(())
    }

    /// Encodes a linear-attn MoE layer over `rows` contiguous positions.
    ///
    /// The linear-attn projections are batched and the conv/SSM scan keeps
    /// the temporal order. The shared MoE tail uses a router/top-k per row
    /// then gathers over `rows * top_k` slots.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched data flow of a resident linear-attn MoE layer"
    )]
    pub(crate) fn encode_linear_attn_layer_rows(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        state: &LinearAttentionMetalState,
        weights: LinearAttnLayerWeights<'_>,
        spec: LinearAttentionStepSpec,
        res_dims: LinearAttnResidentDims,
        rows: usize,
        hidden: usize,
        eps: f32,
        layer_in: &BufferRef,
        layer_out: &BufferRef,
        captures: Option<&[LinearAttentionMetalState]>,
    ) -> Result<()> {
        if rows == 1 && captures.is_none() {
            return self.encode_linear_attn_layer(
                executor, encoder, owned, state, weights, spec, res_dims, hidden, eps, layer_in,
                layer_out,
            );
        }
        let elements = rows.checked_mul(hidden).ok_or_else(|| {
            InferError::Dimension("linear-attn MoE rows hidden overflows".to_string())
        })?;
        let attn_out = self.scratch().lease(elements, GpuElement::F32)?;
        let summed = self.scratch().lease(elements, GpuElement::F32)?;
        let post_normed = self.scratch().lease(elements, GpuElement::F32)?;

        if crate::runtime_flags::verify_skip("linear_attn") {
            executor.encode_copy_with_offsets(
                encoder,
                layer_in,
                0,
                attn_out.tensor().buffer(),
                0,
                elements,
            )?;
        } else {
            executor.encode_linear_attn_resident_dense_buffers_rows(
                encoder,
                layer_in,
                Some((weights.input_norm, eps)),
                attn_out.tensor().buffer(),
                rows,
                weights.linear,
                state,
                captures,
                spec,
                res_dims,
                None,
                #[cfg(feature = "devtools")]
                None,
            )?;
        }
        executor.encode_add_rms_norm_rows(
            encoder,
            layer_in,
            attn_out.tensor().buffer(),
            weights.post_norm,
            summed.tensor().buffer(),
            post_normed.tensor().buffer(),
            rows,
            hidden,
            eps,
        )?;
        Self::encode_moe_shared_tail_rows(
            "moe_linear",
            executor,
            encoder,
            owned,
            post_normed.tensor().buffer(),
            summed.tensor().buffer(),
            layer_out,
            rows,
            hidden,
            weights.moe,
            weights.top_k,
        )
    }

    /// Row-wise shared MoE tail of verification: post-normed `input`,
    /// `residual` added to the output, single-row structure in 8 dispatches
    /// ([`MetalExecutor::encode_moe_shared_buffers_verify_rows`]). The coop
    /// on tensor cores, slower and out of tolerance here, was dropped
    /// (docs/perf/mtp-pairwise.md).
    #[expect(
        clippy::too_many_arguments,
        reason = "row-wise MoE tail: input, residual and output buffers + weights"
    )]
    fn encode_moe_shared_tail_rows(
        skip_part: &str,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        input: &BufferRef,
        residual: &BufferRef,
        layer_out: &BufferRef,
        rows: usize,
        hidden: usize,
        moe: &MetalMoeSharedWeights,
        top_k: usize,
    ) -> Result<()> {
        if crate::runtime_flags::verify_skip(skip_part) {
            return executor.encode_copy_with_offsets(
                encoder,
                residual,
                0,
                layer_out,
                0,
                rows.checked_mul(hidden).ok_or_else(|| {
                    InferError::Dimension("row-wise MoE ablation: size overflows".to_string())
                })?,
            );
        }
        executor.encode_moe_shared_buffers_verify_rows(
            encoder,
            owned,
            input,
            residual,
            layer_out,
            rows,
            hidden,
            moe,
            top_k,
            false,
            None,
            #[cfg(feature = "devtools")]
            None,
        )
    }

    /// Encodes ONE DENSE linear-attn layer (resident decode 1c) in the
    /// shared encoder.
    #[expect(
        clippy::too_many_arguments,
        reason = "layer data flow: executor + conv/ssm state + weights + spec + ping-pong"
    )]
    pub(crate) fn encode_linear_attn_dense_layer(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        state: &LinearAttentionMetalState,
        weights: LinearAttnDenseLayerWeights<'_>,
        spec: LinearAttentionStepSpec,
        res_dims: LinearAttnResidentDims,
        hidden: usize,
        eps: f32,
        layer_in: &BufferRef,
        layer_out: &BufferRef,
    ) -> Result<()> {
        let attn_out = self.scratch().lease(hidden, GpuElement::F32)?;
        let summed = self.scratch().lease(hidden, GpuElement::F32)?;
        let post_normed = self.scratch().lease(hidden, GpuElement::F32)?;

        executor.encode_linear_attn_resident_dense_buffers(
            encoder,
            layer_in,
            Some((weights.input_norm, eps)),
            attn_out.tensor().buffer(),
            weights.linear,
            state,
            spec,
            res_dims,
        )?;
        executor.encode_add_rms_norm_rows(
            encoder,
            layer_in,
            attn_out.tensor().buffer(),
            weights.post_norm,
            summed.tensor().buffer(),
            post_normed.tensor().buffer(),
            1,
            hidden,
            eps,
        )?;
        self.encode_dense_tail(
            executor,
            encoder,
            owned,
            post_normed.tensor().buffer(),
            summed.tensor().buffer(),
            layer_out,
            hidden,
            weights.gate_proj,
            weights.up_proj,
            weights.down_proj,
            weights.tail_score,
        )
    }

    /// Encodes a DENSE linear-attn layer over `rows` contiguous positions.
    ///
    /// The linear-attn projections and the dense MLP are batched; the conv/SSM
    /// scan stays sequential in [`MetalExecutor`] to keep the exact
    /// temporal order of the resident states.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched data flow of a resident dense layer"
    )]
    pub(crate) fn encode_linear_attn_dense_layer_rows(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        state: &LinearAttentionMetalState,
        weights: LinearAttnDenseLayerWeights<'_>,
        spec: LinearAttentionStepSpec,
        res_dims: LinearAttnResidentDims,
        rows: usize,
        hidden: usize,
        eps: f32,
        layer_in: &BufferRef,
        layer_out: &BufferRef,
        captures: Option<&[LinearAttentionMetalState]>,
    ) -> Result<()> {
        if rows == 1 {
            if captures.is_none() {
                return self.encode_linear_attn_dense_layer(
                    executor, encoder, owned, state, weights, spec, res_dims, hidden, eps,
                    layer_in, layer_out,
                );
            }
            let elements = rows.checked_mul(hidden).ok_or_else(|| {
                InferError::Dimension("linear-attn dense rows hidden overflows".to_string())
            })?;
            let attn_out = self.scratch().lease(elements, GpuElement::F32)?;
            let summed = self.scratch().lease(elements, GpuElement::F32)?;
            let post_normed = self.scratch().lease(elements, GpuElement::F32)?;
            executor.encode_linear_attn_resident_dense_buffers_rows(
                encoder,
                layer_in,
                Some((weights.input_norm, eps)),
                attn_out.tensor().buffer(),
                rows,
                weights.linear,
                state,
                captures,
                spec,
                res_dims,
                None,
                #[cfg(feature = "devtools")]
                None,
            )?;
            executor.encode_add_rms_norm_rows(
                encoder,
                layer_in,
                attn_out.tensor().buffer(),
                weights.post_norm,
                summed.tensor().buffer(),
                post_normed.tensor().buffer(),
                rows,
                hidden,
                eps,
            )?;
            return self.encode_dense_tail_rows(
                executor,
                encoder,
                owned,
                post_normed.tensor().buffer(),
                summed.tensor().buffer(),
                layer_out,
                rows,
                hidden,
                weights.gate_proj,
                weights.up_proj,
                weights.down_proj,
                weights.tail_score,
            );
        }
        let elements = rows.checked_mul(hidden).ok_or_else(|| {
            InferError::Dimension("linear-attn dense rows hidden overflows".to_string())
        })?;
        let attn_out = self.scratch().lease(elements, GpuElement::F32)?;
        let summed = self.scratch().lease(elements, GpuElement::F32)?;
        let post_normed = self.scratch().lease(elements, GpuElement::F32)?;

        executor.encode_linear_attn_resident_dense_buffers_rows(
            encoder,
            layer_in,
            Some((weights.input_norm, eps)),
            attn_out.tensor().buffer(),
            rows,
            weights.linear,
            state,
            captures,
            spec,
            res_dims,
            None,
            #[cfg(feature = "devtools")]
            None,
        )?;
        executor.encode_add_rms_norm_rows(
            encoder,
            layer_in,
            attn_out.tensor().buffer(),
            weights.post_norm,
            summed.tensor().buffer(),
            post_normed.tensor().buffer(),
            rows,
            hidden,
            eps,
        )?;
        self.encode_dense_tail_rows(
            executor,
            encoder,
            owned,
            post_normed.tensor().buffer(),
            summed.tensor().buffer(),
            layer_out,
            rows,
            hidden,
            weights.gate_proj,
            weights.up_proj,
            weights.down_proj,
            weights.tail_score,
        )
    }
}
