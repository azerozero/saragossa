//! Duo layers (light-batch M=2, E2.2): qmm2 batched dense projections,
//! attention/RoPE/KV and MoE PER STREAM on the state of each stream.
//!
//! Each unfused composition is BIT-exact vs the fused solo path
//! (oracles E2.2a): `rms_norm_simd` rows=2 → qmm2 ≡ fused `qkv_split_rms`;
//! `attn_gate` → qmm2 ≡ fused `gated_input`; the per-stream dispatches
//! (RoPE, KV append, attention, conv/SSM, MoE) are the solo kernels on
//! the stream state → byte identity per stream by composition.

use super::utils::byte_offset_f32;
use super::*;

impl DecodeResidentState {
    /// Encodes ONE duo full-attn MoE layer in the shared encoder:
    /// `layer_in [2, hidden]` → `layer_out [2, hidden]`. The RoPE positions and
    /// the KV states are PER STREAM; the qkv/o projections are qmm2 batched.
    ///
    /// # Errors
    ///
    /// Propagates any encoding error (dimension, KV overflow, Metal).
    #[expect(
        clippy::too_many_arguments,
        reason = "duo data flow of one layer: executor + 2 KV + weights + dims + ping-pong"
    )]
    pub(crate) fn encode_full_attn_moe_layer_duo(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        kv: [&mut FullAttentionMetalState; 2],
        weights: FullAttnLayerWeights<'_>,
        dims: FullAttnLayerDims,
        positions: [usize; 2],
        slots: [u64; 2],
        layer_in: &BufferRef,
        layer_out: &BufferRef,
    ) -> Result<()> {
        if !dims.attn_output_gate {
            return Err(InferError::Config(
                "duo full-attn expects attn_output_gate=true".to_string(),
            ));
        }
        let hidden = dims.hidden;
        let q_dim = dims
            .q_heads
            .checked_mul(dims.head_dim)
            .ok_or_else(|| InferError::Dimension("duo q_dim overflows".to_string()))?;
        let kv_dim = dims
            .kv_heads
            .checked_mul(dims.head_dim)
            .ok_or_else(|| InferError::Dimension("duo kv_dim overflows".to_string()))?;
        let q_gate_dim = q_dim
            .checked_mul(2)
            .ok_or_else(|| InferError::Dimension("duo q_gate_dim overflows".to_string()))?;
        let qkv_proj_dim = q_gate_dim
            .checked_add(kv_dim)
            .and_then(|value| value.checked_add(kv_dim))
            .ok_or_else(|| InferError::Dimension("duo qkv concat overflows".to_string()))?;
        let qkv_proj = weights.qkv_proj.ok_or_else(|| {
            InferError::Config("duo full-attn requires a full qkv concat".to_string())
        })?;

        let normed2 = self.scratch().lease(2 * hidden, GpuElement::F32)?;
        let qkv2 = self.scratch().lease(2 * qkv_proj_dim, GpuElement::F32)?;
        let gated2 = self.scratch().lease(2 * q_dim, GpuElement::F32)?;
        let o2 = self.scratch().lease(2 * hidden, GpuElement::F32)?;
        let summed2 = self.scratch().lease(2 * hidden, GpuElement::F32)?;
        let post2 = self.scratch().lease(2 * hidden, GpuElement::F32)?;

        // Input norm mirroring the solo path (rms_simd if solo fuses the
        // 4-bit prologue, rms_norm_rows otherwise: DWQ 8-bit) → qkv qmm2.
        executor.encode_rms_norm_rows_matching_solo(
            encoder,
            layer_in,
            weights.input_norm,
            normed2.tensor().buffer(),
            2,
            hidden,
            dims.eps,
            qkv_proj,
            true,
        )?;
        let projected = executor.encode_matmul_weight_buffers(
            encoder,
            normed2.tensor().buffer(),
            2,
            hidden,
            qkv_proj,
            qkv2.tensor().buffer(),
            false,
        )?;
        if projected != qkv_proj_dim {
            return Err(InferError::Dimension(format!(
                "duo qkv outputs {projected}, expected {qkv_proj_dim}"
            )));
        }

        for (stream, kv_state) in kv.into_iter().enumerate() {
            let _namespace = crate::metal_backend::install_scratch_namespace(slots[stream]);
            let row_base = stream
                .checked_mul(qkv_proj_dim)
                .ok_or_else(|| InferError::Dimension("duo qkv row overflows".to_string()))?;
            let qkv_offset = byte_offset_f32(row_base, "duo qkv row offset")?;
            let k_offset = byte_offset_f32(
                row_base
                    .checked_add(q_gate_dim)
                    .ok_or_else(|| InferError::Dimension("duo k offset overflows".to_string()))?,
                "duo k offset",
            )?;
            let v_offset = byte_offset_f32(
                row_base
                    .checked_add(q_gate_dim)
                    .and_then(|value| value.checked_add(kv_dim))
                    .ok_or_else(|| InferError::Dimension("duo v offset overflows".to_string()))?,
                "duo v offset",
            )?;
            let score_cells = dims
                .q_heads
                .checked_mul(kv_state.capacity())
                .ok_or_else(|| InferError::Dimension("duo scores overflow".to_string()))?;

            let q_raw = self.scratch().lease(q_dim, GpuElement::F32)?;
            let gate = self.scratch().lease(q_dim, GpuElement::F32)?;
            let q_roped = self.scratch().lease(q_dim, GpuElement::F32)?;
            let k_roped = self.scratch().lease(kv_dim, GpuElement::F32)?;
            let scores = self.scratch().lease(score_cells, GpuElement::F32)?;
            let ctx = self.scratch().lease(q_dim, GpuElement::F32)?;
            let gated_row = self.scratch().lease(q_dim, GpuElement::F32)?;

            self.encode_split_q_gate_with_offset(
                encoder,
                qkv2.tensor().buffer(),
                qkv_offset,
                q_raw.tensor().buffer(),
                gate.tensor().buffer(),
                dims.q_heads,
                dims.head_dim,
            )?;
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
                positions[stream],
                dims.eps,
            )?;
            self.encode_rms_norm_rope_decode_with_offset(
                encoder,
                qkv2.tensor().buffer(),
                k_offset,
                Some(weights.k_norm),
                k_roped.tensor().buffer(),
                dims.kv_heads,
                dims.head_dim,
                dims.rope_dims,
                weights.rope_frequencies,
                positions[stream],
                dims.eps,
            )?;
            kv_state.encode_append_kv_with_offsets(
                encoder,
                k_roped.tensor().buffer(),
                0,
                qkv2.tensor().buffer(),
                v_offset,
            )?;
            kv_state.encode_attention_decode(
                encoder,
                q_roped.tensor().buffer(),
                scores.tensor().buffer(),
                ctx.tensor().buffer(),
            )?;
            self.encode_attn_gate(
                encoder,
                ctx.tensor().buffer(),
                gate.tensor().buffer(),
                gated_row.tensor().buffer(),
                q_dim,
            )?;
            let gated_offset = byte_offset_f32(
                stream
                    .checked_mul(q_dim)
                    .ok_or_else(|| InferError::Dimension("duo gated row overflows".to_string()))?,
                "duo gated row offset",
            )?;
            executor.encode_copy_with_offsets(
                encoder,
                gated_row.tensor().buffer(),
                0,
                gated2.tensor().buffer(),
                gated_offset,
                q_dim,
            )?;
        }

        let o_dim = executor.encode_matmul_weight_buffers(
            encoder,
            gated2.tensor().buffer(),
            2,
            q_dim,
            weights.o_proj,
            o2.tensor().buffer(),
            false,
        )?;
        if o_dim != hidden {
            return Err(InferError::Dimension(format!(
                "duo o_proj outputs {o_dim}, expected {hidden}"
            )));
        }
        executor.encode_add_rms_norm_rows(
            encoder,
            layer_in,
            o2.tensor().buffer(),
            weights.post_norm,
            summed2.tensor().buffer(),
            post2.tensor().buffer(),
            2,
            hidden,
            dims.eps,
        )?;
        self.encode_moe_tail_duo(
            executor,
            encoder,
            owned,
            post2.tensor().buffer(),
            summed2.tensor().buffer(),
            layer_out,
            hidden,
            weights.moe,
            weights.top_k,
            slots,
        )
    }

    /// Encodes ONE duo linear-attn MoE layer: per-stream conv/SSM core via
    /// [`MetalExecutor::encode_linear_attn_resident_duo_buffers`], per-stream
    /// MoE tail.
    ///
    /// # Errors
    ///
    /// Propagates any encoding error (dimension, Metal).
    #[expect(
        clippy::too_many_arguments,
        reason = "duo data flow of one layer: executor + 2 states + weights + spec + ping-pong"
    )]
    pub(crate) fn encode_linear_attn_moe_layer_duo(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        states: [&LinearAttentionMetalState; 2],
        weights: LinearAttnLayerWeights<'_>,
        spec: LinearAttentionStepSpec,
        res_dims: LinearAttnResidentDims,
        hidden: usize,
        eps: f32,
        slots: [u64; 2],
        layer_in: &BufferRef,
        layer_out: &BufferRef,
    ) -> Result<()> {
        let attn2 = self.scratch().lease(2 * hidden, GpuElement::F32)?;
        let summed2 = self.scratch().lease(2 * hidden, GpuElement::F32)?;
        let post2 = self.scratch().lease(2 * hidden, GpuElement::F32)?;

        let full_linear = weights.linear.full.as_ref().ok_or_else(|| {
            InferError::Config(
                "linear-attn duo requires a full concat of the projections".to_string(),
            )
        })?;
        executor.encode_linear_attn_resident_duo_buffers(
            encoder,
            layer_in,
            (weights.input_norm, eps),
            attn2.tensor().buffer(),
            full_linear,
            states,
            slots,
            spec,
            res_dims,
        )?;
        executor.encode_add_rms_norm_rows(
            encoder,
            layer_in,
            attn2.tensor().buffer(),
            weights.post_norm,
            summed2.tensor().buffer(),
            post2.tensor().buffer(),
            2,
            hidden,
            eps,
        )?;
        self.encode_moe_tail_duo(
            executor,
            encoder,
            owned,
            post2.tensor().buffer(),
            summed2.tensor().buffer(),
            layer_out,
            hidden,
            weights.moe,
            weights.top_k,
            slots,
        )
    }

    /// Duo MoE tail: qmm2 batched router + shared expert when the weights are
    /// eligible (E2.3, kill-switch `SARAGOSSA_RUST_LIGHTBATCH_MOE2=0`), otherwise fallback
    /// to the per-stream solo composition. Both variants are byte-identical
    /// per stream; the trace `SARAGOSSA_RUST_TRACE_LIGHTBATCH=1` announces the mode ONCE.
    #[expect(
        clippy::too_many_arguments,
        reason = "duo MoE tail: executor + duo buffers + weights + slots"
    )]
    fn encode_moe_tail_duo(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        post2: &BufferRef,
        summed2: &BufferRef,
        layer_out: &BufferRef,
        hidden: usize,
        moe: &MetalMoeSharedWeights,
        top_k: usize,
        slots: [u64; 2],
    ) -> Result<()> {
        let moe_duo = crate::runtime_flags::lightbatch_moe2_enabled()
            && executor.moe_shared_duo_eligible(moe);
        if crate::runtime_flags::trace_lightbatch_enabled() {
            static TRACED: OnceLock<()> = OnceLock::new();
            TRACED.get_or_init(|| {
                eprintln!(
                    "lightbatch: tail MoE {}",
                    if moe_duo {
                        "duo (router+shared qmm2)"
                    } else {
                        "per stream (solo composition)"
                    }
                );
            });
        }
        if moe_duo {
            return executor.encode_moe_shared_duo_buffers(
                encoder, owned, post2, summed2, layer_out, hidden, moe, top_k, slots,
            );
        }
        self.encode_moe_shared_per_stream(
            executor, encoder, owned, post2, summed2, layer_out, hidden, moe, top_k, slots,
        )
    }

    /// Shared MoE tail PER STREAM: copies of the stream row (input + residual)
    /// to dedicated scratch buffers, solo single-token MoE (same kernels, executor
    /// scratch namespaced per slot), copy of the result to the output row.
    /// The copies are bit-exact; the MoE routing of each stream is identical
    /// to solo.
    #[expect(
        clippy::too_many_arguments,
        reason = "duo MoE tail: executor + duo buffers + weights + slots"
    )]
    fn encode_moe_shared_per_stream(
        &self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        post2: &BufferRef,
        summed2: &BufferRef,
        layer_out: &BufferRef,
        hidden: usize,
        moe: &MetalMoeSharedWeights,
        top_k: usize,
        slots: [u64; 2],
    ) -> Result<()> {
        for (stream, slot) in slots.into_iter().enumerate() {
            let _namespace = crate::metal_backend::install_scratch_namespace(slot);
            let row_offset = byte_offset_f32(
                stream
                    .checked_mul(hidden)
                    .ok_or_else(|| InferError::Dimension("duo moe row overflows".to_string()))?,
                "duo moe row offset",
            )?;
            let moe_in = self.scratch().lease(hidden, GpuElement::F32)?;
            let moe_res = self.scratch().lease(hidden, GpuElement::F32)?;
            let moe_out = self.scratch().lease(hidden, GpuElement::F32)?;
            executor.encode_copy_with_offsets(
                encoder,
                post2,
                row_offset,
                moe_in.tensor().buffer(),
                0,
                hidden,
            )?;
            executor.encode_copy_with_offsets(
                encoder,
                summed2,
                row_offset,
                moe_res.tensor().buffer(),
                0,
                hidden,
            )?;
            executor.encode_moe_shared_buffers(
                encoder,
                owned,
                moe_in.tensor().buffer(),
                Some(moe_res.tensor().buffer()),
                moe_out.tensor().buffer(),
                hidden,
                moe,
                top_k,
            )?;
            executor.encode_copy_with_offsets(
                encoder,
                moe_out.tensor().buffer(),
                0,
                layer_out,
                row_offset,
                hidden,
            )?;
        }
        Ok(())
    }
}
