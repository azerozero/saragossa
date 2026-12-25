//! Internal phases of the MoE encoders with a shared expert.

use super::*;

impl MoeSharedBufferEncodeContext<'_, '_> {
    /// Restrict the decode-only dispatches to the Qwen4-35B shared MoE shape.
    fn is_qwen4_decode_shape(&self) -> bool {
        self.in_dim == 2048
            && self.shape.out_dim == 2048
            && self.shape.expert_count == 256
            && self.shape.inter_dim == 512
            && self.shape.shared_inter_dim == 512
            && self.top_k == 8
    }
}

impl MetalExecutor {
    /// Encodes the shared expert from the unresolved linear weights.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension disagrees or if a dispatch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "shared phase: linear weights, buffers and dimensions stay explicit"
    )]
    pub(super) fn encode_moe_shared_linear_expert_phase(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        output_buffer: &BufferRef,
        in_dim: usize,
        shared_gate: &Linear,
        shape: &MoeSharedLinearShape<'_>,
        scratch: &MoeSharedScratch,
    ) -> Result<()> {
        let projected_gate_dim = self.encode_matmul_weight(
            encoder,
            owned_buffers,
            input_buffer,
            1,
            in_dim,
            shared_gate.weight(),
            &scratch.shared_gate,
        )?;
        if projected_gate_dim != 1 {
            return Err(InferError::Dimension(format!(
                "shared gate Metal outputs {projected_gate_dim}, expected 1"
            )));
        }
        // Shared expert: gate_proj + up_proj + swiglu fused into 1 dispatch (slice
        // 3, kill-switch `SARAGOSSA_RUST_FUSED_SHARED_GATE_UP=0`), which targets the dispatch-bound
        // part of the MoE (6 serial micro-QMVs of the shared expert). Otherwise the 2 QMV + swiglu path
        // (identical result; the fused one is ==CPU/tolerance, see the colocated test).
        let fused_shared = self
            .can_fuse_shared_gate_up_weights(shape.shared_gate_proj, shape.shared_up_proj)
            && self.encode_gate_up_swiglu_fast(
                encoder,
                input_buffer,
                shape.shared_gate_proj,
                shape.shared_up_proj,
                &scratch.shared_hidden,
                in_dim,
            )?;
        if !fused_shared {
            let projected_shared_gate_dim = self.encode_matmul_weight(
                encoder,
                owned_buffers,
                input_buffer,
                1,
                in_dim,
                shape.shared_gate_proj.weight(),
                &scratch.shared_proj_gate,
            )?;
            let projected_shared_up_dim = self.encode_matmul_weight(
                encoder,
                owned_buffers,
                input_buffer,
                1,
                in_dim,
                shape.shared_up_proj.weight(),
                &scratch.shared_up,
            )?;
            if projected_shared_gate_dim != shape.shared_inter_dim
                || projected_shared_up_dim != shape.shared_inter_dim
            {
                return Err(InferError::Dimension(format!(
                    "shared expert Metal proj gate={projected_shared_gate_dim}, up={projected_shared_up_dim}, expected {}",
                    shape.shared_inter_dim
                )));
            }
            self.encode_swiglu(
                encoder,
                owned_buffers,
                &scratch.shared_proj_gate,
                &scratch.shared_up,
                &scratch.shared_hidden,
                shape.shared_inter_dim,
            )?;
        }
        let projected_shared_down_dim = self.encode_matmul_weight(
            encoder,
            owned_buffers,
            &scratch.shared_hidden,
            1,
            shape.shared_inter_dim,
            shape.shared_down_proj.weight(),
            &scratch.shared_down,
        )?;
        if projected_shared_down_dim != shape.out_dim {
            return Err(InferError::Dimension(format!(
                "shared expert Metal down outputs {projected_shared_down_dim}, expected {}",
                shape.out_dim
            )));
        }
        self.encode_add_sigmoid_scaled(
            encoder,
            &scratch.shared_down,
            &scratch.shared_gate,
            output_buffer,
            shape.out_dim,
        )?;
        Ok(())
    }

    /// Encodes the router and top-k of the resident shared path.
    ///
    /// # Errors
    ///
    /// Returns an error if the router or the top-k fails.
    pub(super) fn encode_moe_shared_route_phase(
        &self,
        context: &mut MoeSharedBufferEncodeContext<'_, '_>,
    ) -> Result<()> {
        let qwen4_resident_decode =
            context.qwen4_resident_decode && context.is_qwen4_decode_shape();
        let router_out_dim = if context.is_qwen4_decode_shape()
            && self.encode_qwen4_dec_router(
                context.encoder,
                context.input_buffer,
                &context.weights.router,
                &context.scratch.router,
                context.in_dim,
            )? {
            context.shape.expert_count
        } else {
            self.encode_matmul_weight_buffers(
                context.encoder,
                context.input_buffer,
                1,
                context.in_dim,
                &context.weights.router,
                &context.scratch.router,
                false,
            )?
        };
        if router_out_dim != context.shape.expert_count {
            return Err(InferError::Dimension(format!(
                "MoE router shared outputs {router_out_dim}, expected {}",
                context.shape.expert_count
            )));
        }
        self.encode_topk_softmax(
            context.encoder,
            context.owned_buffers,
            &context.scratch.router,
            &context.scratch.indices,
            &context.scratch.scores,
            context.shape.expert_count,
            context.top_k,
            qwen4_resident_decode,
        )
    }

    /// Encodes the overlapped routed and shared phases.
    ///
    /// # Errors
    ///
    /// Returns an error if a phase or a fusion fails.
    #[allow(clippy::needless_lifetimes)]
    pub(super) fn encode_moe_shared_overlap_phases<'encoder>(
        &self,
        context: &mut MoeSharedBufferEncodeContext<'_, 'encoder>,
        #[cfg(feature = "devtools")] stages: &mut Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<()> {
        // The routed‖shared overlap suspends the per-dispatch barriers to let
        // the two experts overlap. It is a no-op in SERIAL (the serial encoder
        // already serializes), but under the CONCURRENT encoder the overlap corrupts
        // the MoE (garbage output) despite disjoint buffers and explicit phase
        // barriers: subtle concurrent semantics. So we ONLY suspend
        // in serial; under concurrent we keep the barriers ACTIVE (routed/shared
        // serialized but correct). The production serial path stays byte-identical.
        let barrier_guard = if resident_concurrent_enabled() {
            install_dispatch_barrier_scope()
        } else {
            suspend_dispatch_barrier_scope()
        };
        #[cfg(feature = "devtools")]
        {
            context.encoder =
                at_encoder_stage(context.encoder, stages, "routed gate/up (may fuse SwiGLU)")?;
        }
        let routed_fused =
            self.encode_moe_shared_routed_gate_up_phase(&mut context.routed_phase())?;
        #[cfg(feature = "devtools")]
        {
            context.encoder = at_encoder_stage(context.encoder, stages, "shared expert")?;
        }
        let shared_fused = self.encode_moe_shared_gate_up_phase(context)?;
        memory_barrier_buffers(context.encoder);
        if !routed_fused {
            #[cfg(feature = "devtools")]
            {
                context.encoder = at_encoder_stage(context.encoder, stages, "activation")?;
            }
            self.encode_swiglu(
                context.encoder,
                context.owned_buffers,
                &context.scratch.gate,
                &context.scratch.up,
                &context.scratch.hidden,
                checked_len(context.top_k, context.shape.inter_dim, "moe shared swiglu")?,
            )?;
        }
        if !shared_fused {
            #[cfg(feature = "devtools")]
            {
                context.encoder = at_encoder_stage(context.encoder, stages, "shared expert")?;
            }
            self.encode_swiglu(
                context.encoder,
                context.owned_buffers,
                &context.scratch.shared_proj_gate,
                &context.scratch.shared_up,
                &context.scratch.shared_hidden,
                context.shape.shared_inter_dim,
            )?;
        }
        memory_barrier_buffers(context.encoder);
        if self.encode_moe_shared_overlap_down_phase(
            context,
            #[cfg(feature = "devtools")]
            stages,
        )? {
            drop(barrier_guard);
            return Ok(());
        }
        memory_barrier_buffers(context.encoder);
        drop(barrier_guard);
        #[cfg(feature = "devtools")]
        {
            context.encoder = at_encoder_stage(context.encoder, stages, "combine")?;
        }
        self.encode_moe_shared_combine_phase(context)
    }

    /// Encodes the sequential routed then shared phases.
    ///
    /// # Errors
    ///
    /// Returns an error if a projection or an activation fails.
    #[allow(clippy::needless_lifetimes)]
    pub(super) fn encode_moe_shared_sequential_phases<'encoder>(
        &self,
        context: &mut MoeSharedBufferEncodeContext<'_, 'encoder>,
        #[cfg(feature = "devtools")] stages: &mut Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<()> {
        #[cfg(feature = "devtools")]
        {
            context.encoder =
                at_encoder_stage(context.encoder, stages, "routed gate/up (may fuse SwiGLU)")?;
        }
        let routed_fused =
            self.encode_moe_shared_routed_gate_up_phase(&mut context.routed_phase())?;
        if !routed_fused {
            #[cfg(feature = "devtools")]
            {
                context.encoder = at_encoder_stage(context.encoder, stages, "activation")?;
            }
            self.encode_swiglu(
                context.encoder,
                context.owned_buffers,
                &context.scratch.gate,
                &context.scratch.up,
                &context.scratch.hidden,
                checked_len(context.top_k, context.shape.inter_dim, "moe shared swiglu")?,
            )?;
        }
        #[cfg(feature = "devtools")]
        {
            context.encoder = at_encoder_stage(context.encoder, stages, "routed down")?;
        }
        self.encode_moe_shared_routed_down_phase(&mut context.routed_phase())?;
        #[cfg(feature = "devtools")]
        {
            context.encoder = at_encoder_stage(context.encoder, stages, "shared expert")?;
        }
        let shared_fused = self.encode_moe_shared_gate_up_phase(context)?;
        if !shared_fused {
            #[cfg(feature = "devtools")]
            {
                context.encoder = at_encoder_stage(context.encoder, stages, "shared expert")?;
            }
            self.encode_swiglu(
                context.encoder,
                context.owned_buffers,
                &context.scratch.shared_proj_gate,
                &context.scratch.shared_up,
                &context.scratch.shared_hidden,
                context.shape.shared_inter_dim,
            )?;
        }
        #[cfg(feature = "devtools")]
        {
            context.encoder = at_encoder_stage(context.encoder, stages, "shared expert")?;
        }
        self.encode_moe_shared_down_phase(context)?;
        #[cfg(feature = "devtools")]
        {
            context.encoder = at_encoder_stage(context.encoder, stages, "combine")?;
        }
        self.encode_moe_shared_combine_phase(context)
    }

    /// Encodes the gate/up projections of the resident shared expert.
    ///
    /// # Errors
    ///
    /// Returns an error if a projection or a fusion fails.
    pub(super) fn encode_moe_shared_gate_up_phase(
        &self,
        context: &mut MoeSharedBufferEncodeContext<'_, '_>,
    ) -> Result<bool> {
        if self.encode_shared_u8(
            context.encoder,
            context.input_buffer,
            &context.weights.shared_gate_proj,
            &context.weights.shared_up_proj,
            &context.weights.shared_gate,
            &context.scratch.shared_hidden,
            &context.scratch.shared_gate,
            1,
            context.in_dim,
            false,
        )? {
            return Ok(true);
        }
        // Ladder of shared fusions (from most to least fused): scalar
        // qmv+gate, then gate+up+SwiGLU+gate, then gate+up+SwiGLU alone;
        // each stage removes serial micro-dispatches of the shared expert;
        // failing that, exact unfolding into separate QMVs.
        let shared_gate_qmv_fused = self.kernel_profile.fused_shared_gate_qmv_u8
            && self.encode_qmv_plus_shared_gate_fast_buffers(
                context.encoder,
                context.input_buffer,
                &context.weights.shared_gate_proj,
                &context.weights.shared_gate,
                &context.scratch.shared_proj_gate,
                &context.scratch.shared_gate,
                context.in_dim,
            )?;
        let fused_shared_with_gate = !shared_gate_qmv_fused
            && self.kernel_profile.fused_shared_gate_scalar_u8
            && self.encode_gate_up_swiglu_shared_gate_fast_buffers(
                context.encoder,
                context.input_buffer,
                &context.weights.shared_gate_proj,
                &context.weights.shared_up_proj,
                &context.weights.shared_gate,
                &context.scratch.shared_hidden,
                &context.scratch.shared_gate,
                context.in_dim,
            )?;
        if !shared_gate_qmv_fused && !fused_shared_with_gate {
            let projected_gate_dim = self.encode_matmul_weight_buffers(
                context.encoder,
                context.input_buffer,
                1,
                context.in_dim,
                &context.weights.shared_gate,
                &context.scratch.shared_gate,
                false,
            )?;
            if projected_gate_dim != 1 {
                return Err(InferError::Dimension(format!(
                    "shared gate Metal outputs {projected_gate_dim}, expected 1"
                )));
            }
        }
        let fused_shared = !shared_gate_qmv_fused
            && (fused_shared_with_gate
                || (self.can_fuse_shared_gate_up_buffers(
                    &context.weights.shared_gate_proj,
                    &context.weights.shared_up_proj,
                ) && self.encode_gate_up_swiglu_fast_buffers(
                    context.encoder,
                    context.input_buffer,
                    &context.weights.shared_gate_proj,
                    &context.weights.shared_up_proj,
                    &context.scratch.shared_hidden,
                    context.in_dim,
                )?));
        if !fused_shared {
            // The qmv+gate fusion already wrote gate_proj: we reuse the
            // dimension validated by check_moe_shared_buffer_shapes instead
            // of re-encoding the projection.
            let projected_shared_gate_dim = if shared_gate_qmv_fused {
                context.shape.shared_inter_dim
            } else {
                self.encode_matmul_weight_buffers(
                    context.encoder,
                    context.input_buffer,
                    1,
                    context.in_dim,
                    &context.weights.shared_gate_proj,
                    &context.scratch.shared_proj_gate,
                    false,
                )?
            };
            let projected_shared_up_dim = self.encode_matmul_weight_buffers(
                context.encoder,
                context.input_buffer,
                1,
                context.in_dim,
                &context.weights.shared_up_proj,
                &context.scratch.shared_up,
                false,
            )?;
            if projected_shared_gate_dim != context.shape.shared_inter_dim
                || projected_shared_up_dim != context.shape.shared_inter_dim
            {
                return Err(InferError::Dimension(format!(
                    "shared expert Metal proj gate={projected_shared_gate_dim}, up={projected_shared_up_dim}, expected {}",
                    context.shape.shared_inter_dim
                )));
            }
        }
        Ok(fused_shared)
    }

    /// Encodes the down projections of the overlapped path.
    ///
    /// # Errors
    ///
    /// Returns an error if a projection or the final fusion fails.
    #[allow(clippy::needless_lifetimes)]
    pub(super) fn encode_moe_shared_overlap_down_phase<'encoder>(
        &self,
        context: &mut MoeSharedBufferEncodeContext<'_, 'encoder>,
        #[cfg(feature = "devtools")] stages: &mut Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<bool> {
        // Fused tail: weighted gather-down + residual + shared in ONE dispatch.
        // The kernel reads shared_down and the scalar gate, so the shared
        // down MUST be encoded (and barriered) before: hence the
        // shared-down-before-routed-down inversion and the early return if the kernel accepts.
        let mut shared_down_done = false;
        if context.residual.is_some() && self.kernel_profile.fused_moe_down_weighted_u8 {
            #[cfg(feature = "devtools")]
            {
                context.encoder = at_encoder_stage(context.encoder, stages, "shared expert")?;
            }
            self.encode_moe_shared_down_phase(context)?;
            shared_down_done = true;
            memory_barrier_buffers(context.encoder);
            if let Some(residual_buffer) = context.residual {
                #[cfg(feature = "devtools")]
                {
                    context.encoder =
                        at_encoder_stage(context.encoder, stages, "routed down/combine (fused)")?;
                }
                if self.encode_gather_down_weighted_shared_u8_gs64(
                    context.encoder,
                    &context.scratch.hidden,
                    &context.weights.stacked.down,
                    &context.scratch.indices,
                    &context.scratch.scores,
                    residual_buffer,
                    &context.scratch.shared_down,
                    &context.scratch.shared_gate,
                    context.output_buffer,
                    context.top_k,
                )? {
                    return Ok(true);
                }
            }
        }
        #[cfg(feature = "devtools")]
        {
            context.encoder = at_encoder_stage(context.encoder, stages, "routed down")?;
        }
        self.encode_moe_shared_routed_down_phase(&mut context.routed_phase())?;
        if !shared_down_done {
            #[cfg(feature = "devtools")]
            {
                context.encoder = at_encoder_stage(context.encoder, stages, "shared expert")?;
            }
            self.encode_moe_shared_down_phase(context)?;
        }
        Ok(false)
    }

    /// Encodes the down projection of the resident shared expert.
    ///
    /// # Errors
    ///
    /// Returns an error if the projection fails or if its dimension disagrees.
    pub(super) fn encode_moe_shared_down_phase(
        &self,
        context: &MoeSharedBufferEncodeContext<'_, '_>,
    ) -> Result<()> {
        let projected_shared_down_dim = self.encode_matmul_weight_buffers(
            context.encoder,
            &context.scratch.shared_hidden,
            1,
            context.shape.shared_inter_dim,
            &context.weights.shared_down_proj,
            &context.scratch.shared_down,
            false,
        )?;
        if projected_shared_down_dim != context.shape.out_dim {
            return Err(InferError::Dimension(format!(
                "shared expert Metal down outputs {projected_shared_down_dim}, expected {}",
                context.shape.out_dim
            )));
        }
        Ok(())
    }

    /// Combines the routed experts, the residual and the shared expert.
    ///
    /// # Errors
    ///
    /// Returns an error if the reduction or the shared add fails.
    pub(super) fn encode_moe_shared_combine_phase(
        &self,
        context: &mut MoeSharedBufferEncodeContext<'_, '_>,
    ) -> Result<()> {
        match context.residual {
            Some(residual_buffer) => self.encode_weighted_sum_add_shared_topk(
                context.encoder,
                &context.scratch.down,
                &context.scratch.scores,
                residual_buffer,
                &context.scratch.shared_down,
                &context.scratch.shared_gate,
                context.output_buffer,
                context.top_k,
                context.shape.out_dim,
            ),
            None => {
                if context.is_qwen4_decode_shape()
                    && self.encode_qwen4_dec_combine(
                        context.encoder,
                        &context.scratch.down,
                        &context.scratch.scores,
                        &context.scratch.shared_down,
                        &context.scratch.shared_gate,
                        context.output_buffer,
                        context.top_k,
                        context.shape.out_dim,
                    )?
                {
                    return Ok(());
                }
                self.encode_weighted_sum_topk(
                    context.encoder,
                    context.owned_buffers,
                    &context.scratch.down,
                    &context.scratch.scores,
                    context.output_buffer,
                    context.top_k,
                    context.shape.out_dim,
                )?;
                self.encode_add_sigmoid_scaled(
                    context.encoder,
                    &context.scratch.shared_down,
                    &context.scratch.shared_gate,
                    context.output_buffer,
                    context.shape.out_dim,
                )
            }
        }
    }

    /// Encodes the batched shared expert.
    ///
    /// # Errors
    ///
    /// Returns an error if a projection or an activation fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched shared phase: weights, buffers and dimensions stay explicit"
    )]
    pub(super) fn encode_moe_shared_rows_expert_phase(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        rows: usize,
        in_dim: usize,
        weights: &MetalMoeSharedWeights,
        scratch: &MoeSharedRowsScratch,
        shared_inter_dim: usize,
        out_dim: usize,
    ) -> Result<()> {
        self.encode_moe_shared_rows_gate_up(
            encoder,
            owned_buffers,
            input_buffer,
            rows,
            in_dim,
            weights,
            scratch,
            shared_inter_dim,
            SharedGateUp::Generic,
        )?;
        let projected_shared_down_dim = self.encode_matmul_weight_buffers(
            encoder,
            &scratch.shared_hidden,
            rows,
            shared_inter_dim,
            &weights.shared_down_proj,
            &scratch.shared_down,
            false,
        )?;
        if projected_shared_down_dim != out_dim {
            return Err(InferError::Dimension(format!(
                "shared expert rows Metal down outputs {projected_shared_down_dim}, expected {out_dim}"
            )));
        }
        Ok(())
    }

    /// Encodes the scalar gate and the batched shared expert up to SwiGLU.
    /// Only verification used the legacy row fusion before the u8 path.
    ///
    /// # Errors
    ///
    /// Returns an error if a projection disagrees or if a dispatch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched shared phase: weights, buffers and dimensions stay explicit"
    )]
    pub(super) fn encode_moe_shared_rows_gate_up(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        rows: usize,
        in_dim: usize,
        weights: &MetalMoeSharedWeights,
        scratch: &MoeSharedRowsScratch,
        shared_inter_dim: usize,
        mode: SharedGateUp,
    ) -> Result<()> {
        let verify = mode != SharedGateUp::Generic;
        let allow_fusion =
            !verify || rows <= crate::runtime_flags::moe_verify_shared_fused_max_rows();
        if allow_fusion
            && self.encode_shared_u8(
                encoder,
                input_buffer,
                &weights.shared_gate_proj,
                &weights.shared_up_proj,
                &weights.shared_gate,
                &scratch.shared_hidden,
                &scratch.shared_gate,
                rows,
                in_dim,
                mode == SharedGateUp::FlashNextVerify,
            )?
        {
            return Ok(());
        }
        let projected_gate_dim = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            rows,
            in_dim,
            &weights.shared_gate,
            &scratch.shared_gate,
            false,
        )?;
        if projected_gate_dim != 1 {
            return Err(InferError::Dimension(format!(
                "shared gate rows Metal outputs {projected_gate_dim}, expected 1"
            )));
        }
        let shared_fused = verify
            && allow_fusion
            && self.can_fuse_shared_gate_up_buffers(
                &weights.shared_gate_proj,
                &weights.shared_up_proj,
            )
            && self.encode_gate_up_swiglu_fast_buffers_rows(
                encoder,
                input_buffer,
                &weights.shared_gate_proj,
                &weights.shared_up_proj,
                &scratch.shared_hidden,
                rows,
                in_dim,
            )?;
        if shared_fused {
            return Ok(());
        }
        let projected_shared_gate_dim = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            rows,
            in_dim,
            &weights.shared_gate_proj,
            &scratch.shared_proj_gate,
            false,
        )?;
        let projected_shared_up_dim = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            rows,
            in_dim,
            &weights.shared_up_proj,
            &scratch.shared_up,
            false,
        )?;
        if projected_shared_gate_dim != shared_inter_dim
            || projected_shared_up_dim != shared_inter_dim
        {
            return Err(InferError::Dimension(format!(
                "shared expert rows Metal proj gate={projected_shared_gate_dim}, up={projected_shared_up_dim}, expected {shared_inter_dim}"
            )));
        }
        self.encode_swiglu(
            encoder,
            owned_buffers,
            &scratch.shared_proj_gate,
            &scratch.shared_up,
            &scratch.shared_hidden,
            checked_len(rows, shared_inter_dim, "moe shared rows shared swiglu")?,
        )?;
        Ok(())
    }

    /// Combines the routed and shared experts of the batch.
    ///
    /// # Errors
    ///
    /// Returns an error if the reduction or the shared add fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched combine: residual, scores and dimensions stay explicit"
    )]
    pub(super) fn encode_moe_shared_rows_combine_phase(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        residual: Option<&BufferRef>,
        output_buffer: &BufferRef,
        rows: usize,
        top_k: usize,
        out_dim: usize,
        scratch: &MoeSharedRowsScratch,
    ) -> Result<()> {
        match residual {
            Some(residual_buffer) => self.encode_weighted_sum_add_grouped_topk(
                encoder,
                owned_buffers,
                &scratch.down,
                &scratch.scores,
                residual_buffer,
                output_buffer,
                rows,
                top_k,
                out_dim,
            )?,
            None => self.encode_weighted_sum_grouped_topk(
                encoder,
                owned_buffers,
                &scratch.down,
                &scratch.scores,
                output_buffer,
                rows,
                top_k,
                out_dim,
            )?,
        }
        self.encode_add_sigmoid_scaled_rows(
            encoder,
            &scratch.shared_down,
            &scratch.shared_gate,
            output_buffer,
            rows,
            out_dim,
        )?;
        Ok(())
    }
}
