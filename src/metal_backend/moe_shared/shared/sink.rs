//! Reuse the already computed route and shared expert; replace only routed
//! results, after the same weighted combine as the original row path.
use super::*;

impl MetalExecutor {
    #[expect(
        clippy::too_many_arguments,
        reason = "Original routed tail with shared scratch, route and sink mask"
    )]
    pub(super) fn encode_qwen4_sink_routed_original(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        input: &BufferRef,
        residual: &BufferRef,
        output: &BufferRef,
        rows: usize,
        top_k: usize,
        weights: &MetalMoeSharedWeights,
        scratch: &MoeSharedRowsScratch,
        level: u8,
        mask: &BufferRef,
    ) -> Result<()> {
        let _barriers = install_dispatch_barrier_scope();
        let w = &weights.stacked;
        let slots = checked_len(rows, top_k, "sink routed slots")?;
        let coop = crate::runtime_flags::qwen4_int8::prefill_coop_enabled()
            && self.shared_rows_coop_ready(weights);
        let mut phase = MoeRoutedSharedPhase {
            encoder,
            owned_buffers: owned,
            input_buffer: input,
            rows,
            stacked: w,
            indices: &scratch.indices,
            gate: &scratch.gate,
            up: &scratch.up,
            hidden: &scratch.hidden,
            down: &scratch.down,
            slots,
            inter_dim: w.gate.out_dim,
            swiglu_label: "sink routed swiglu",
        };
        if coop {
            self.encode_qwen4_sink_coop_routed(
                encoder,
                input,
                rows,
                w.gate.in_dim,
                weights,
                top_k,
                scratch,
            )?;
        } else if level <= 1 {
            self.encode_moe_shared_routed_phase(&mut phase)?;
        } else {
            let order = if rows >= MOE_SLOT_ORDER_MIN_ROWS
                && crate::runtime_flags::moe_slot_order_enabled()
            {
                self.encode_moe_slot_order(
                    encoder,
                    &scratch.indices,
                    slots,
                    w.gate.experts,
                    crate::runtime_flags::moe_gather_slots(),
                )?
            } else {
                None
            };
            let ordered = match &order {
                Some(order) => self.encode_gather_gate_up_swiglu_ordered(
                    encoder,
                    input,
                    rows,
                    &w.gate,
                    &w.up,
                    &scratch.indices,
                    order,
                    slots,
                    &scratch.hidden,
                )?,
                None => false,
            };
            if !(ordered || self.encode_moe_shared_routed_gate_up_phase(&mut phase)?) {
                self.encode_swiglu(
                    encoder,
                    phase.owned_buffers,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.hidden,
                    checked_len(slots, w.gate.out_dim, "sink routed hidden")?,
                )?;
            }
            let ordered_down = match &order {
                Some(order) => self.encode_gather_matmul_ordered(
                    encoder,
                    &scratch.hidden,
                    slots,
                    &w.down,
                    &scratch.indices,
                    order,
                    slots,
                    &scratch.down,
                )?,
                None => false,
            };
            if !ordered_down {
                self.encode_moe_shared_routed_down_phase(&mut phase)?;
            }
        }
        let original = self.private_f32_buffer(
            checked_len(rows, w.down.out_dim, "sink routed combined")?,
            "int8_routed_sink_original",
        )?;
        if coop || level <= 1 {
            self.encode_moe_shared_rows_combine_phase(
                encoder,
                owned,
                if coop { None } else { Some(residual) },
                &original,
                rows,
                top_k,
                w.down.out_dim,
                scratch,
            )?;
        } else {
            self.encode_weighted_sum_add_grouped_topk_shared(
                encoder,
                &scratch.down,
                &scratch.scores,
                residual,
                Some((&scratch.shared_down, &scratch.shared_gate)),
                &original,
                rows,
                top_k,
                w.down.out_dim,
            )?;
        }
        self.encode_qwen4_sink_select(encoder, mask, &original, output, rows, w.down.out_dim)
    }
}
