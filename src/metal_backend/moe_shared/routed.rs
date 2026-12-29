//! Metal encoding of the routed-only MoE.

use super::*;

impl MetalExecutor {
    /// Encodes the routed-only MoE in a shared encoder.
    ///
    /// Picks up the routed prefix of [`Self::encode_moe_shared_buffers`] without the
    /// shared expert. `residual = Some(buf)` fuses `buf + MoE` via
    /// `weighted_sum_add`, like the resident shared tail.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension is incompatible or if a dispatch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror of the resolved routed MoE weights (router + experts)"
    )]
    pub(crate) fn encode_moe_routed_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        residual: Option<&BufferRef>,
        output_buffer: &BufferRef,
        in_dim: usize,
        weights: &MetalMoeRoutedWeights,
        top_k: usize,
    ) -> Result<()> {
        self.encode_moe_routed_buffers_with_activation(
            encoder,
            owned_buffers,
            input_buffer,
            residual,
            output_buffer,
            in_dim,
            weights,
            top_k,
            crate::Activation::Silu,
        )
    }

    /// Encodes the routed-only MoE with the requested expert activation.
    ///
    /// `Activation::Silu` strictly keeps the historical Qwen path, including
    /// the gate+up+SwiGLU fusion when it is available. `Activation::GeluTanh`
    /// keeps the same routing/top-k/gather and then applies the GeGLU kernel.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension is incompatible or if a dispatch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror of the resolved routed MoE weights with explicit activation"
    )]
    pub(crate) fn encode_moe_routed_buffers_with_activation(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        residual: Option<&BufferRef>,
        output_buffer: &BufferRef,
        in_dim: usize,
        weights: &MetalMoeRoutedWeights,
        top_k: usize,
        activation: crate::Activation,
    ) -> Result<()> {
        self.encode_moe_routed_buffers_with_router_input_and_activation(
            encoder,
            owned_buffers,
            input_buffer,
            input_buffer,
            None,
            residual,
            output_buffer,
            in_dim,
            weights,
            top_k,
            activation,
            crate::RouterScore::Softmax,
        )
    }

    /// Encodes the routed MoE of the flint sigmoid router in a shared encoder.
    ///
    /// Same path as [`Self::encode_moe_routed_buffers`] (SwiGLU gather,
    /// weighted sum, fused residual); only the top-k differs.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension is incompatible or if a dispatch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror of the resolved routed MoE weights (router + experts)"
    )]
    pub(crate) fn encode_moe_routed_sigmoid_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        residual: Option<&BufferRef>,
        output_buffer: &BufferRef,
        in_dim: usize,
        weights: &MetalMoeRoutedWeights,
        top_k: usize,
    ) -> Result<()> {
        self.encode_moe_routed_buffers_with_router_input_and_activation(
            encoder,
            owned_buffers,
            input_buffer,
            input_buffer,
            None,
            residual,
            output_buffer,
            in_dim,
            weights,
            top_k,
            crate::Activation::Silu,
            crate::RouterScore::Sigmoid,
        )
    }

    /// Encodes the routed MoE with a router input and expert scales.
    #[expect(
        clippy::too_many_arguments,
        reason = "Gemma separates the router input from the expert input"
    )]
    fn encode_moe_routed_buffers_with_router_input_and_activation(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        router_input_buffer: &BufferRef,
        per_expert_scale: Option<&BufferRef>,
        residual: Option<&BufferRef>,
        output_buffer: &BufferRef,
        in_dim: usize,
        weights: &MetalMoeRoutedWeights,
        top_k: usize,
        activation: crate::Activation,
        router_score: crate::RouterScore,
    ) -> Result<()> {
        let shape = self.check_moe_routed_buffer_shapes(in_dim, weights, top_k)?;
        let scratch = self.allocate_moe_routed_scratch(
            top_k,
            shape.expert_count,
            shape.inter_dim,
            shape.out_dim,
        )?;

        let router_out_dim = self.encode_matmul_weight_buffers(
            encoder,
            router_input_buffer,
            1,
            in_dim,
            &weights.router,
            &scratch.router,
            false,
        )?;
        if router_out_dim != shape.expert_count {
            return Err(InferError::Dimension(format!(
                "MoE router routed outputs {router_out_dim}, expected {}",
                shape.expert_count
            )));
        }
        match router_score {
            crate::RouterScore::Softmax => self.encode_topk_softmax(
                encoder,
                owned_buffers,
                &scratch.router,
                &scratch.indices,
                &scratch.scores,
                shape.expert_count,
                top_k,
                false,
            )?,
            crate::RouterScore::Sigmoid => self.encode_topk_sigmoid(
                encoder,
                &scratch.router,
                &scratch.indices,
                &scratch.scores,
                shape.expert_count,
                top_k,
            )?,
        }
        if let Some(scale) = per_expert_scale {
            self.encode_scale_topk_scores(
                encoder,
                &scratch.indices,
                &scratch.scores,
                scale,
                top_k,
            )?;
        }
        #[cfg(test)]
        if matches!(activation, crate::Activation::GeluTanh) {
            ops::shadow::gemma::routes(self, encoder, &scratch.indices, &scratch.scores, top_k)?;
        }
        match activation {
            crate::Activation::Silu => {
                if !self.encode_gather_gate_up_swiglu(
                    encoder,
                    owned_buffers,
                    input_buffer,
                    1,
                    &weights.stacked.gate,
                    &weights.stacked.up,
                    &scratch.indices,
                    top_k,
                    &scratch.hidden,
                )? {
                    self.encode_gather_matmul(
                        encoder,
                        owned_buffers,
                        input_buffer,
                        1,
                        &weights.stacked.gate,
                        &scratch.indices,
                        top_k,
                        &scratch.gate,
                    )?;
                    self.encode_gather_matmul(
                        encoder,
                        owned_buffers,
                        input_buffer,
                        1,
                        &weights.stacked.up,
                        &scratch.indices,
                        top_k,
                        &scratch.up,
                    )?;
                    self.encode_swiglu(
                        encoder,
                        owned_buffers,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.hidden,
                        checked_len(top_k, shape.inter_dim, "moe routed swiglu")?,
                    )?;
                }
            }
            crate::Activation::GeluTanh => {
                if !self.encode_gather_gate_up_geglu(
                    encoder,
                    owned_buffers,
                    input_buffer,
                    1,
                    &weights.stacked.gate,
                    &weights.stacked.up,
                    &scratch.indices,
                    top_k,
                    &scratch.hidden,
                )? {
                    self.encode_gather_matmul(
                        encoder,
                        owned_buffers,
                        input_buffer,
                        1,
                        &weights.stacked.gate,
                        &scratch.indices,
                        top_k,
                        &scratch.gate,
                    )?;
                    self.encode_gather_matmul(
                        encoder,
                        owned_buffers,
                        input_buffer,
                        1,
                        &weights.stacked.up,
                        &scratch.indices,
                        top_k,
                        &scratch.up,
                    )?;
                    self.encode_geglu_tanh(
                        encoder,
                        owned_buffers,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.hidden,
                        checked_len(top_k, shape.inter_dim, "moe routed geglu")?,
                    )?;
                }
            }
        }
        self.encode_gather_matmul(
            encoder,
            owned_buffers,
            &scratch.hidden,
            top_k,
            &weights.stacked.down,
            &scratch.indices,
            top_k,
            &scratch.down,
        )?;
        match residual {
            Some(residual_buffer) => self.encode_weighted_sum_add_topk(
                encoder,
                owned_buffers,
                &scratch.down,
                &scratch.scores,
                residual_buffer,
                output_buffer,
                top_k,
                shape.out_dim,
            )?,
            None => self.encode_weighted_sum_topk(
                encoder,
                owned_buffers,
                &scratch.down,
                &scratch.scores,
                output_buffer,
                top_k,
                shape.out_dim,
            )?,
        }
        Ok(())
    }

    /// Encodes the batched routed MoE with the requested expert activation.
    ///
    /// The single-row path delegates to
    /// [`Self::encode_moe_routed_buffers_with_activation`] to strictly preserve
    /// the historical decode encoding. Batches use the same kernels with a
    /// top-k and a reduction grouped per row.
    ///
    /// # Errors
    ///
    /// Returns an error if the batch is empty, if a dimension is incompatible
    /// or if a dispatch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched mirror of the routed MoE weights with explicit activation"
    )]
    pub(crate) fn encode_moe_routed_buffers_rows_with_router_input_and_activation(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        router_input_buffer: &BufferRef,
        per_expert_scale: Option<&BufferRef>,
        residual: Option<&BufferRef>,
        output_buffer: &BufferRef,
        rows: usize,
        in_dim: usize,
        weights: &MetalMoeRoutedWeights,
        top_k: usize,
        activation: crate::Activation,
    ) -> Result<()> {
        if rows == 0 {
            return Err(InferError::Dimension(
                "MoE routed rows: batch vide".to_string(),
            ));
        }
        if rows == 1 {
            return self.encode_moe_routed_buffers_with_router_input_and_activation(
                encoder,
                owned_buffers,
                input_buffer,
                router_input_buffer,
                per_expert_scale,
                residual,
                output_buffer,
                in_dim,
                weights,
                top_k,
                activation,
                crate::RouterScore::Softmax,
            );
        }

        let shape = self.check_moe_routed_buffer_shapes(in_dim, weights, top_k)?;
        let total_topk = checked_len(rows, top_k, "moe routed rows topk total")?;
        let scratch = self.allocate_moe_routed_rows_scratch(
            rows,
            top_k,
            shape.expert_count,
            shape.inter_dim,
            shape.out_dim,
        )?;

        let router_out_dim = self.encode_matmul_weight_buffers(
            encoder,
            router_input_buffer,
            rows,
            in_dim,
            &weights.router,
            &scratch.router,
            false,
        )?;
        if router_out_dim != shape.expert_count {
            return Err(InferError::Dimension(format!(
                "MoE router routed rows outputs {router_out_dim}, expected {}",
                shape.expert_count
            )));
        }
        self.encode_topk_softmax_rows(
            encoder,
            &scratch.router,
            &scratch.indices,
            &scratch.scores,
            rows,
            shape.expert_count,
            top_k,
        )?;
        if let Some(scale) = per_expert_scale {
            self.encode_scale_topk_scores(
                encoder,
                &scratch.indices,
                &scratch.scores,
                scale,
                total_topk,
            )?;
        }
        #[cfg(test)]
        if matches!(activation, crate::Activation::GeluTanh) {
            ops::shadow::gemma::routes(
                self,
                encoder,
                &scratch.indices,
                &scratch.scores,
                total_topk,
            )?;
        }

        match activation {
            crate::Activation::Silu => {
                if !self.encode_gather_gate_up_swiglu(
                    encoder,
                    owned_buffers,
                    input_buffer,
                    rows,
                    &weights.stacked.gate,
                    &weights.stacked.up,
                    &scratch.indices,
                    total_topk,
                    &scratch.hidden,
                )? {
                    self.encode_gather_matmul(
                        encoder,
                        owned_buffers,
                        input_buffer,
                        rows,
                        &weights.stacked.gate,
                        &scratch.indices,
                        total_topk,
                        &scratch.gate,
                    )?;
                    self.encode_gather_matmul(
                        encoder,
                        owned_buffers,
                        input_buffer,
                        rows,
                        &weights.stacked.up,
                        &scratch.indices,
                        total_topk,
                        &scratch.up,
                    )?;
                    self.encode_swiglu(
                        encoder,
                        owned_buffers,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.hidden,
                        checked_len(total_topk, shape.inter_dim, "moe routed rows swiglu")?,
                    )?;
                }
            }
            crate::Activation::GeluTanh => {
                self.encode_gather_matmul(
                    encoder,
                    owned_buffers,
                    input_buffer,
                    rows,
                    &weights.stacked.gate,
                    &scratch.indices,
                    total_topk,
                    &scratch.gate,
                )?;
                self.encode_gather_matmul(
                    encoder,
                    owned_buffers,
                    input_buffer,
                    rows,
                    &weights.stacked.up,
                    &scratch.indices,
                    total_topk,
                    &scratch.up,
                )?;
                self.encode_geglu_tanh(
                    encoder,
                    owned_buffers,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.hidden,
                    checked_len(total_topk, shape.inter_dim, "moe routed rows geglu")?,
                )?;
            }
        }
        self.encode_gather_matmul(
            encoder,
            owned_buffers,
            &scratch.hidden,
            total_topk,
            &weights.stacked.down,
            &scratch.indices,
            total_topk,
            &scratch.down,
        )?;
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
                shape.out_dim,
            ),
            None => self.encode_weighted_sum_grouped_topk(
                encoder,
                owned_buffers,
                &scratch.down,
                &scratch.scores,
                output_buffer,
                rows,
                top_k,
                shape.out_dim,
            ),
        }
    }

    /// Encodes gate/up, activation and down of the routed experts.
    ///
    /// # Errors
    ///
    /// Returns an error if a size overflows or if a dispatch fails.
    pub(super) fn encode_moe_shared_routed_phase(
        &self,
        context: &mut MoeRoutedSharedPhase<'_, impl DispatchEncoder>,
    ) -> Result<()> {
        let fused = self.encode_moe_shared_routed_gate_up_phase(context)?;
        if !fused {
            self.encode_swiglu(
                context.encoder,
                context.owned_buffers,
                context.gate,
                context.up,
                context.hidden,
                checked_len(context.slots, context.inter_dim, context.swiglu_label)?,
            )?;
        }
        self.encode_moe_shared_routed_down_phase(context)
    }

    /// Encodes gate/up of the routed experts and reports whether the activation is fused.
    ///
    /// # Errors
    ///
    /// Returns an error if a gather or a fused dispatch fails.
    pub(super) fn encode_moe_shared_routed_gate_up_phase(
        &self,
        context: &mut MoeRoutedSharedPhase<'_, impl DispatchEncoder>,
    ) -> Result<bool> {
        let fused = self.encode_gather_gate_up_swiglu(
            context.encoder,
            context.owned_buffers,
            context.input_buffer,
            context.rows,
            &context.stacked.gate,
            &context.stacked.up,
            context.indices,
            context.slots,
            context.hidden,
        )?;
        if !fused {
            self.encode_gather_matmul(
                context.encoder,
                context.owned_buffers,
                context.input_buffer,
                context.rows,
                &context.stacked.gate,
                context.indices,
                context.slots,
                context.gate,
            )?;
            self.encode_gather_matmul(
                context.encoder,
                context.owned_buffers,
                context.input_buffer,
                context.rows,
                &context.stacked.up,
                context.indices,
                context.slots,
                context.up,
            )?;
        }
        Ok(fused)
    }

    /// Encodes the down projection of the routed experts.
    ///
    /// # Errors
    ///
    /// Returns an error if the down gather fails.
    pub(super) fn encode_moe_shared_routed_down_phase(
        &self,
        context: &mut MoeRoutedSharedPhase<'_, impl DispatchEncoder>,
    ) -> Result<()> {
        self.encode_gather_matmul(
            context.encoder,
            context.owned_buffers,
            context.hidden,
            context.slots,
            &context.stacked.down,
            context.indices,
            context.slots,
            context.down,
        )
    }
}
