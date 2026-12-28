//! Metal encoding of the routed MoE with a shared expert.

use crate::metal_backend::{at_encoder_stage, EncoderStageHook};

use super::*;
use crate::metal_backend::ops::moe::qwen::{Phase, Plan, Route};

mod phases;

/// Short prefill chunks and other models also use the verification tail.
/// Only Flash-Next target verification may replace a pair of u8 QMM2s.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SharedGateUp {
    Generic,
    Rows,
    FlashNextVerify,
}

struct MoeSharedBufferEncodeContext<'a, E> {
    encoder: E,
    owned_buffers: &'a mut Vec<Buffer>,
    input_buffer: &'a BufferRef,
    residual: Option<&'a BufferRef>,
    output_buffer: &'a BufferRef,
    in_dim: usize,
    weights: &'a MetalMoeSharedWeights,
    top_k: usize,
    qwen4_resident_decode: bool,
    shape: MoeSharedBufferShape,
    scratch: MoeSharedScratch,
}

impl<E: DispatchEncoder> MoeSharedBufferEncodeContext<'_, E> {
    fn routed_phase(&mut self) -> MoeRoutedSharedPhase<'_, E> {
        MoeRoutedSharedPhase {
            encoder: self.encoder,
            owned_buffers: &mut *self.owned_buffers,
            input_buffer: self.input_buffer,
            rows: 1,
            stacked: &self.weights.stacked,
            indices: &self.scratch.indices,
            gate: &self.scratch.gate,
            up: &self.scratch.up,
            hidden: &self.scratch.hidden,
            down: &self.scratch.down,
            slots: self.top_k,
            inter_dim: self.shape.inter_dim,
            swiglu_label: "moe shared swiglu",
        }
    }
}

/// Fewest rows for which the routed gather visits its slots by expert.
const MOE_SLOT_ORDER_MIN_ROWS: usize = 256;

impl MetalExecutor {
    /// Encodes the routed MoE + shared expert into a SHARED encoder, result in
    /// `output_buffer` (RESIDENT, no commit/readback). `residual = Some(buf)`
    /// fuses `buf + MoE` via `weighted_sum_add` (the `attention_state` residual of
    /// the 1c orchestration); `None` reproduces the per-op path (`weighted_sum`).
    ///
    /// Core extracted from [`Self::moe_gated_router_topk_shared`] (now a wrapper,
    /// bit-identical per-op). Reused to chain a layer without a commit.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension is incompatible or if a dispatch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror of the MoE weights (router + experts + shared expert)"
    )]
    pub(crate) fn encode_moe_shared(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        residual: Option<&BufferRef>,
        output_buffer: &BufferRef,
        in_dim: usize,
        router: &Linear,
        experts: &[GatedMlp],
        top_k: usize,
        shared_expert: &GatedMlp,
        shared_gate: &Linear,
    ) -> Result<()> {
        let shape = self.check_moe_shared_linear_shapes(
            in_dim,
            router,
            experts,
            top_k,
            shared_expert,
            shared_gate,
        )?;

        let slots = if self.qwen_ops.moe {
            Plan::new(
                Phase::Owned,
                1,
                [shape.expert_count, top_k, in_dim, shape.inter_dim],
                residual.is_some(),
            )?
            .slots
        } else {
            top_k
        };
        let scratch = self.allocate_moe_shared_scratch(
            slots,
            shape.expert_count,
            shape.inter_dim,
            shape.out_dim,
            shape.shared_inter_dim,
        )?;

        let router_out_dim = self.encode_matmul_weight(
            encoder,
            owned_buffers,
            input_buffer,
            1,
            in_dim,
            router.weight(),
            &scratch.router,
        )?;
        if router_out_dim != shape.expert_count {
            return Err(InferError::Dimension(format!(
                "MoE shared router outputs {router_out_dim}, expected {}",
                shape.expert_count
            )));
        }
        self.encode_topk_softmax(
            encoder,
            owned_buffers,
            &scratch.router,
            &scratch.indices,
            &scratch.scores,
            shape.expert_count,
            top_k,
            false,
        )?;
        let mut routed_phase = MoeRoutedSharedPhase {
            encoder,
            owned_buffers,
            input_buffer,
            rows: 1,
            stacked: &shape.stacked,
            indices: &scratch.indices,
            gate: &scratch.gate,
            up: &scratch.up,
            hidden: &scratch.hidden,
            down: &scratch.down,
            slots,
            inter_dim: shape.inter_dim,
            swiglu_label: "moe shared swiglu",
        };
        self.encode_moe_shared_routed_phase(&mut routed_phase)?;
        // Optional residual: Some -> attention_state + MoE (1c fusion), None -> MoE alone (per-op).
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
        self.encode_moe_shared_linear_expert_phase(
            encoder,
            owned_buffers,
            input_buffer,
            output_buffer,
            in_dim,
            shared_gate,
            &shape,
            &scratch,
        )
    }

    /// Encodes the full routed + shared MoE (resolved weights) into a shared encoder.
    ///
    /// Hot path of resident decode. By default the routed||shared reordering
    /// applies (see module doc); otherwise routed then shared run
    /// sequentially, with the same result. `residual = Some(buf)` fuses
    /// `buf + MoE` into the combine (attention residual of the 1c
    /// orchestration); `None` reproduces the per-op path (`weighted_sum` then
    /// shared add).
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension is incompatible or if a dispatch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror of the resolved MoE weights (router + experts + shared expert)"
    )]
    pub(crate) fn encode_moe_shared_buffers<'encoder>(
        &self,
        encoder: impl StageEncoder<'encoder>,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        residual: Option<&BufferRef>,
        output_buffer: &BufferRef,
        in_dim: usize,
        weights: &MetalMoeSharedWeights,
        top_k: usize,
    ) -> Result<()> {
        self.encode_moe_shared_buffers_staged(
            encoder,
            owned_buffers,
            input_buffer,
            residual,
            output_buffer,
            in_dim,
            weights,
            top_k,
            false,
            None,
        )
    }

    /// Same resident dispatches, with optional stage boundaries.
    /// Only Qwen4 single-row decode may opt into its parallel top-k.
    #[expect(clippy::too_many_arguments, reason = "Explicit resident MoE inputs")]
    pub(crate) fn encode_moe_shared_buffers_staged<'encoder>(
        &self,
        encoder: impl StageEncoder<'encoder>,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        residual: Option<&BufferRef>,
        output_buffer: &BufferRef,
        in_dim: usize,
        weights: &MetalMoeSharedWeights,
        top_k: usize,
        qwen4_resident_decode: bool,
        mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<()> {
        let shape = self.check_moe_shared_buffer_shapes(in_dim, weights, top_k)?;
        let overlap = moe_shared_route_overlap_enabled();
        let overlap = if self.qwen_ops.moe {
            Plan::resolved(
                Phase::Decode { overlap },
                1,
                weights,
                top_k,
                residual.is_some(),
            )?
            .route
                == Route::Overlap
        } else {
            overlap
        };
        let scratch = self.allocate_moe_shared_scratch(
            top_k,
            shape.expert_count,
            shape.inter_dim,
            shape.out_dim,
            shape.shared_inter_dim,
        )?;
        let mut context = MoeSharedBufferEncodeContext {
            encoder,
            owned_buffers,
            input_buffer,
            residual,
            output_buffer,
            in_dim,
            weights,
            top_k,
            qwen4_resident_decode,
            shape,
            scratch,
        };

        use crate::chrome_trace::paths::Choice;
        use crate::metal_backend::decode_profile_thread_dispatches;

        // Only this single-row driver can report legacy7. Count across all
        // its phases so a declined fusion keeps the generic legacy label.
        let before = encoder.observe(|| {
            crate::chrome_trace::paths::enabled().then(decode_profile_thread_dispatches)
        });
        context.encoder = at_encoder_stage(context.encoder, &mut stages, "router/top-k")?;
        self.encode_moe_shared_route_phase(&mut context)?;
        #[cfg(all(test, feature = "devtools"))]
        if context.residual.is_some() && !qwen4_resident_decode {
            crate::metal_backend::ops::shadow::routes(
                self,
                &context.encoder,
                &context.scratch.indices,
                &context.scratch.scores,
                top_k,
            )?;
        }
        #[cfg(test)]
        if !qwen4_resident_decode && context.residual.is_some() {
            ops::shadow::save(
                self,
                &context.encoder,
                &[
                    (
                        "router",
                        &context.scratch.router,
                        context.shape.expert_count,
                    ),
                    ("indices", &context.scratch.indices, top_k),
                    ("scores", &context.scratch.scores, top_k),
                ],
            )?;
        }
        if overlap {
            self.encode_moe_shared_overlap_phases(&mut context, &mut stages)?;
        } else {
            self.encode_moe_shared_sequential_phases(&mut context, &mut stages)?;
        }
        #[cfg(test)]
        if !qwen4_resident_decode && context.residual.is_some() {
            ops::shadow::save(
                self,
                &context.encoder,
                &[("combined", output_buffer, context.shape.out_dim)],
            )?;
        }
        encoder.observe(|| {
            let Some(before) = before else { return };
            if context.is_qwen4_decode_shape()
                && context.residual.is_none()
                && decode_profile_thread_dispatches().wrapping_sub(before) == 7
            {
                Choice::Legacy7.record();
            } else {
                Choice::Legacy.record();
            }
        });
        Ok(())
    }

    /// Encodes the shared MoE for `rows` tokens (prefill, light-batch).
    ///
    /// Batched variant without the overlap or the single-token fusions: per-row
    /// gating (`topk_softmax_rows`), gathers over `rows x top_k` slots, combine
    /// grouped per row then a per-row shared add. `rows == 1` delegates to the
    /// single-token path.
    ///
    /// # Errors
    ///
    /// Returns an error if `rows == 0`, if a dimension is incompatible
    /// or if a dispatch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched mirror of the MoE weights (router + experts + shared expert)"
    )]
    pub(crate) fn encode_moe_shared_buffers_rows<'encoder>(
        &self,
        encoder: impl StageEncoder<'encoder>,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        residual: Option<&BufferRef>,
        output_buffer: &BufferRef,
        rows: usize,
        in_dim: usize,
        weights: &MetalMoeSharedWeights,
        top_k: usize,
        mut pool: Option<&mut ScratchPool>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(InferError::Dimension(
                "MoE shared rows: empty batch".to_string(),
            ));
        }
        if rows == 1 {
            // The single-token path carries the fusions and the routed||shared
            // overlap: delegating to it keeps rows=1 identical to resident decode.
            return self.encode_moe_shared_buffers(
                encoder,
                owned_buffers,
                input_buffer,
                residual,
                output_buffer,
                in_dim,
                weights,
                top_k,
            );
        }

        let shape = self.check_moe_shared_buffer_shapes(in_dim, weights, top_k)?;
        let expert_count = shape.expert_count;
        let inter_dim = shape.inter_dim;
        let out_dim = shape.out_dim;
        let shared_inter_dim = shape.shared_inter_dim;
        encoder.observe(|| trace_dispatch_path("moe_shared_rows", rows, out_dim, in_dim));
        let total_topk = if self.qwen_ops.moe {
            Plan::resolved(
                Phase::Prefill { cooperative: false },
                rows,
                weights,
                top_k,
                residual.is_some(),
            )?
            .slots
        } else {
            checked_len(rows, top_k, "moe shared rows topk total")?
        };
        let scratch =
            self.allocate_moe_shared_rows_scratch(rows, top_k, &shape, pool.as_deref_mut())?;
        let gather = self.allocate_moe_gather_rows_scratch(total_topk, inter_dim, pool)?;

        let router_out_dim = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            rows,
            in_dim,
            &weights.router,
            &scratch.router,
            false,
        )?;
        if router_out_dim != expert_count {
            return Err(InferError::Dimension(format!(
                "MoE shared rows router outputs {router_out_dim}, expected {expert_count}"
            )));
        }
        self.encode_topk_softmax_rows(
            encoder,
            &scratch.router,
            &scratch.indices,
            &scratch.scores,
            rows,
            expert_count,
            top_k,
        )?;
        #[cfg(all(test, feature = "devtools"))]
        crate::metal_backend::ops::shadow::routes(
            self,
            &encoder,
            &scratch.indices,
            &scratch.scores,
            rows * top_k,
        )?;
        #[cfg(test)]
        if residual.is_some() {
            ops::shadow::save(
                self,
                &encoder,
                &[
                    ("router", &scratch.router, rows * expert_count),
                    ("indices", &scratch.indices, total_topk),
                    ("scores", &scratch.scores, total_topk),
                ],
            )?;
        }

        let mut routed_phase = MoeRoutedSharedPhase {
            encoder,
            owned_buffers,
            input_buffer,
            rows,
            stacked: &weights.stacked,
            indices: &scratch.indices,
            gate: &gather.gate,
            up: &gather.up,
            hidden: &gather.hidden,
            down: &scratch.down,
            slots: total_topk,
            inter_dim,
            swiglu_label: "moe shared rows swiglu",
        };
        self.encode_moe_shared_routed_phase(&mut routed_phase)?;

        self.encode_moe_shared_rows_expert_phase(
            encoder,
            owned_buffers,
            input_buffer,
            rows,
            in_dim,
            weights,
            &scratch,
            shared_inter_dim,
            out_dim,
        )?;
        self.encode_moe_shared_rows_combine_phase(
            encoder,
            owned_buffers,
            residual,
            output_buffer,
            rows,
            top_k,
            out_dim,
            &scratch,
        )
    }

    /// Shared MoE tail of the resident row verification (small `rows`).
    ///
    /// Reuses the single-row structure instead of the generic batched prefill
    /// path: per-row parallel top-k, fused shared gate+up+SwiGLU (up to
    /// [`crate::runtime_flags::moe_verify_shared_fused_max_rows`] rows) and a
    /// one-dispatch combine of residual + routed + shared. A fused u8 scalar
    /// takes the reference from eight launches to seven. Eligible depth-one
    /// pairs can use three launches before entering this fallback. Levels of
    /// [`crate::runtime_flags::moe_verify_tail_level`]: 0 delegates to
    /// [`Self::encode_moe_shared_buffers_rows`]. `rows == 1` delegates to the
    /// single-row path.
    ///
    /// # Errors
    ///
    /// Returns an error if `rows == 0`, if a dimension is incompatible
    /// or if a dispatch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched mirror of the MoE weights (router + experts + shared expert)"
    )]
    pub(crate) fn encode_moe_shared_buffers_verify_rows<'encoder>(
        &self,
        encoder: impl StageEncoder<'encoder>,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        residual: &BufferRef,
        output_buffer: &BufferRef,
        rows: usize,
        in_dim: usize,
        weights: &MetalMoeSharedWeights,
        top_k: usize,
        flash_next_verify: bool,
        mut pool: Option<&mut ScratchPool>,
        mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<()> {
        let level = crate::runtime_flags::moe_verify_tail_level();
        let plan = if self.qwen_ops.moe {
            Some(Plan::resolved(
                Phase::Verify { level },
                rows,
                weights,
                top_k,
                true,
            )?)
        } else {
            None
        };
        if plan
            .as_ref()
            .map_or(rows <= 1 || level == 0, |p| p.route == Route::Gather)
        {
            encoder.choice(crate::chrome_trace::paths::Choice::GenericRows);
            let encoder = at_encoder_stage(encoder, &mut stages, "generic MoE (merged)")?;
            return self.encode_moe_shared_buffers_rows(
                encoder,
                owned_buffers,
                input_buffer,
                Some(residual),
                output_buffer,
                rows,
                in_dim,
                weights,
                top_k,
                pool,
            );
        }
        let shape = self.check_moe_shared_buffer_shapes(in_dim, weights, top_k)?;
        let expert_count = shape.expert_count;
        let inter_dim = shape.inter_dim;
        let out_dim = shape.out_dim;
        let shared_inter_dim = shape.shared_inter_dim;
        encoder.observe(|| trace_dispatch_path("moe_shared_verify_rows", rows, out_dim, in_dim));
        let total_topk = match plan {
            Some(p) => p.slots,
            None => checked_len(rows, top_k, "moe shared verify rows topk total")?,
        };
        let scratch =
            self.allocate_moe_shared_rows_scratch(rows, top_k, &shape, pool.as_deref_mut())?;
        let gather = self.allocate_moe_gather_rows_scratch(total_topk, inter_dim, pool)?;

        let encoder = at_encoder_stage(encoder, &mut stages, "router/top-k")?;
        let router_out_dim = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            rows,
            in_dim,
            &weights.router,
            &scratch.router,
            false,
        )?;
        if router_out_dim != expert_count {
            return Err(InferError::Dimension(format!(
                "MoE shared verify rows router outputs {router_out_dim}, expected {expert_count}"
            )));
        }
        self.encode_topk_softmax_verify_rows(
            encoder,
            &scratch.router,
            &scratch.indices,
            &scratch.scores,
            rows,
            expert_count,
            top_k,
        )?;
        #[cfg(all(test, feature = "devtools"))]
        crate::metal_backend::ops::shadow::routes(
            self,
            &encoder,
            &scratch.indices,
            &scratch.scores,
            rows * top_k,
        )?;
        #[cfg(test)]
        if !flash_next_verify {
            ops::shadow::save(
                self,
                &encoder,
                &[
                    ("router", &scratch.router, rows * expert_count),
                    ("indices", &scratch.indices, total_topk),
                    ("scores", &scratch.scores, total_topk),
                ],
            )?;
        }
        if level == 1 {
            encoder.choice(crate::chrome_trace::paths::Choice::TopkRowsOnly);
            let encoder = at_encoder_stage(encoder, &mut stages, "routed expert (merged)")?;
            // Ablation: top-k only, the rest follows the generic batched path.
            let mut routed_phase = MoeRoutedSharedPhase {
                encoder,
                owned_buffers,
                input_buffer,
                rows,
                stacked: &weights.stacked,
                indices: &scratch.indices,
                gate: &gather.gate,
                up: &gather.up,
                hidden: &gather.hidden,
                down: &scratch.down,
                slots: total_topk,
                inter_dim,
                swiglu_label: "moe shared verify rows swiglu",
            };
            self.encode_moe_shared_routed_phase(&mut routed_phase)?;
            let encoder = at_encoder_stage(encoder, &mut stages, "shared expert")?;
            self.encode_moe_shared_rows_expert_phase(
                encoder,
                owned_buffers,
                input_buffer,
                rows,
                in_dim,
                weights,
                &scratch,
                shared_inter_dim,
                out_dim,
            )?;
            let encoder = at_encoder_stage(encoder, &mut stages, "combine")?;
            return self.encode_moe_shared_rows_combine_phase(
                encoder,
                owned_buffers,
                Some(residual),
                output_buffer,
                rows,
                top_k,
                out_dim,
                &scratch,
            );
        }

        encoder.choice(crate::chrome_trace::paths::Choice::VerifyRows);
        // Single-row order: routed gate/up, scalar gate and shared gate/up,
        // then routed down, shared down, combine.
        let mut routed_phase = MoeRoutedSharedPhase {
            encoder,
            owned_buffers,
            input_buffer,
            rows,
            stacked: &weights.stacked,
            indices: &scratch.indices,
            gate: &gather.gate,
            up: &gather.up,
            hidden: &gather.hidden,
            down: &scratch.down,
            slots: total_topk,
            inter_dim,
            swiglu_label: "moe shared verify rows swiglu",
        };
        // Slots visited by expert in the routed gather (same bits, fewer
        // distinct experts in flight); `None` keeps the plain slot order.
        // Prefill chunks only: measured at 256 and 1024 rows (Qwen4-35B-A3B);
        // small verify batches would pay the sort dispatches for little reuse.
        let order =
            if rows >= MOE_SLOT_ORDER_MIN_ROWS && crate::runtime_flags::moe_slot_order_enabled() {
                // NOTE: Match encode_moe_slot_order's availability check so
                // its None fallback does not create an empty profile encoder.
                let encoder = if self.moe_g_fill_u32.is_some()
                    && self.moe_g_histogram.is_some()
                    && self.moe_g_offsets.is_some()
                    && self.moe_g_perm.is_some()
                {
                    at_encoder_stage(encoder, &mut stages, "slot order/sort")?
                } else {
                    encoder
                };
                self.encode_moe_slot_order(
                    encoder,
                    &scratch.indices,
                    total_topk,
                    expert_count,
                    crate::runtime_flags::moe_gather_slots(),
                )?
            } else {
                None
            };
        let encoder = at_encoder_stage(encoder, &mut stages, "routed gate/up (may fuse SwiGLU)")?;
        {
            routed_phase.encoder = encoder;
        }
        let ordered_gate_up = match &order {
            Some(order) => self.encode_gather_gate_up_swiglu_ordered(
                encoder,
                input_buffer,
                rows,
                &weights.stacked.gate,
                &weights.stacked.up,
                &scratch.indices,
                order,
                total_topk,
                &gather.hidden,
            )?,
            None => false,
        };
        let routed_fused =
            ordered_gate_up || self.encode_moe_shared_routed_gate_up_phase(&mut routed_phase)?;
        if !routed_fused {
            let encoder = at_encoder_stage(encoder, &mut stages, "activation")?;
            self.encode_swiglu(
                encoder,
                owned_buffers,
                &gather.gate,
                &gather.up,
                &gather.hidden,
                checked_len(total_topk, inter_dim, "moe shared verify rows swiglu")?,
            )?;
        }
        let encoder = at_encoder_stage(encoder, &mut stages, "shared expert")?;
        self.encode_moe_shared_rows_gate_up(
            encoder,
            owned_buffers,
            input_buffer,
            rows,
            in_dim,
            weights,
            &scratch,
            shared_inter_dim,
            if flash_next_verify {
                SharedGateUp::FlashNextVerify
            } else {
                SharedGateUp::Rows
            },
        )?;
        let encoder = at_encoder_stage(encoder, &mut stages, "routed down")?;
        let mut routed_phase = MoeRoutedSharedPhase {
            encoder,
            owned_buffers,
            input_buffer,
            rows,
            stacked: &weights.stacked,
            indices: &scratch.indices,
            gate: &gather.gate,
            up: &gather.up,
            hidden: &gather.hidden,
            down: &scratch.down,
            slots: total_topk,
            inter_dim,
            swiglu_label: "moe shared verify rows swiglu",
        };
        let ordered_down = match &order {
            Some(order) => self.encode_gather_matmul_ordered(
                encoder,
                &gather.hidden,
                total_topk,
                &weights.stacked.down,
                &scratch.indices,
                order,
                total_topk,
                &scratch.down,
            )?,
            None => false,
        };
        if !ordered_down {
            self.encode_moe_shared_routed_down_phase(&mut routed_phase)?;
        }
        let encoder = at_encoder_stage(encoder, &mut stages, "shared expert")?;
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
                "shared expert verify rows down outputs {projected_shared_down_dim}, expected {out_dim}"
            )));
        }
        let encoder = at_encoder_stage(encoder, &mut stages, "combine")?;
        #[cfg(all(test, feature = "devtools"))]
        crate::metal_backend::row_trace::experts(
            self,
            &encoder,
            &scratch,
            (rows, expert_count, top_k, out_dim),
        )?;
        self.encode_weighted_sum_add_grouped_topk_shared(
            encoder,
            &scratch.down,
            &scratch.scores,
            residual,
            Some((&scratch.shared_down, &scratch.shared_gate)),
            output_buffer,
            rows,
            top_k,
            out_dim,
        )
    }
}
