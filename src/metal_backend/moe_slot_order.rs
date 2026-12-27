//! Routed MoE gather over a row batch, slots visited by expert.
//!
//! The u4 gs64 gather runs one threadgroup per (slot, 8 output rows), in slot
//! order. On a prefill batch the slots of one expert are scattered, so the
//! threadgroups running together read different experts. Sorting the slots by
//! expert (GPU histogram, offsets and permutation of the coop grouping) makes
//! them read the same expert weights. Each output keeps its slot, lanes and
//! operation order: the bits are those of the plain gather.
//!
//! With two slots per tile (`SARAGOSSA_RUST_MOE_GATHER_SLOTS=2`, the default),
//! each expert is padded to an even number of positions so a threadgroup runs
//! two slots of one expert and reads each weight word once for both.

use super::*;

/// Slots sorted by expert, in tiles of `per_tile` positions that never cross
/// two experts (padding = `u32::MAX`).
pub(super) struct MoeSlotOrder {
    pub(super) order: Buffer,
    pub(super) per_tile: usize,
    pub(super) tiles: usize,
}

impl MetalExecutor {
    /// Slots of `indices` sorted by expert (`order[i]` = slot), each expert
    /// padded to a multiple of `per_tile` positions (1 or 2), or `None`
    /// when the grouping kernels are not compiled.
    ///
    /// # Errors
    ///
    /// Returns an error if a buffer cannot be allocated or a dispatch fails.
    pub(super) fn encode_moe_slot_order(
        &self,
        encoder: impl DispatchEncoder,
        indices: &BufferRef,
        slots: usize,
        experts: usize,
        per_tile: usize,
    ) -> Result<Option<MoeSlotOrder>> {
        if !matches!(per_tile, 1 | 2) {
            return Err(InferError::Config(format!(
                "moe slot order: {per_tile} slots per tile (1 or 2)"
            )));
        }
        let ready = [
            &self.moe_g_fill_u32,
            &self.moe_g_histogram,
            &self.moe_g_offsets,
            &self.moe_g_perm,
        ]
        .iter()
        .all(|pso| pso.is_some());
        if !ready {
            return Ok(None);
        }
        let counts = self.private_u32_buffer(experts, "moe_slot_order_counts")?;
        let offsets = self.private_u32_buffer(experts, "moe_slot_order_offsets")?;
        let cursor = self.private_u32_buffer(experts, "moe_slot_order_cursor")?;
        // Each non-empty expert adds at most `per_tile - 1` padding positions.
        let padded = experts
            .min(slots)
            .checked_mul(per_tile - 1)
            .and_then(|pad| pad.checked_add(slots))
            .ok_or_else(|| InferError::Dimension("moe slot order overflows".into()))?;
        let tiles = padded.div_ceil(per_tile);
        let tile_expert = self.private_u32_buffer(tiles, "moe_slot_order_tile_expert")?;
        let order = self.private_u32_buffer(tiles * per_tile, "moe_slot_order")?;
        // `dispatch_1d` ends each dispatch with `post_dispatch_barrier`, a real
        // barrier only in a concurrent encoder; a serial encoder already orders
        // the dispatches.
        self.encode_moe_g_fill(encoder, &counts, experts, 0)?;
        if per_tile > 1 {
            // Padding positions and tiles past the last expert stay empty.
            self.encode_moe_g_fill(encoder, &order, tiles * per_tile, u32::MAX)?;
        }
        self.encode_moe_g_histogram(encoder, indices, &counts, slots)?;
        self.encode_moe_g_offsets(
            encoder,
            &counts,
            &offsets,
            &tile_expert,
            &cursor,
            experts,
            per_tile,
        )?;
        self.encode_moe_g_perm(encoder, indices, &cursor, &order, slots)?;
        Ok(Some(MoeSlotOrder {
            order,
            per_tile,
            tiles,
        }))
    }

    /// Fused u4 gs64 gate/up + SwiGLU gather in `order`; `Ok(false)` when the
    /// weights do not take that kernel (the caller keeps the plain gather).
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding wrapper: buffers and dimensions stay explicit"
    )]
    pub(super) fn encode_gather_gate_up_swiglu_ordered(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        lhs_rows: usize,
        gate: &StackedAffineBuffers,
        up: &StackedAffineBuffers,
        indices_buffer: &BufferRef,
        order: &MoeSlotOrder,
        topk: usize,
        output_buffer: &BufferRef,
    ) -> Result<bool> {
        if gate.bits != FAST_QMV_BITS
            || !gate.in_dim.is_multiple_of(512)
            || !valid_gather_lhs_rows(lhs_rows, topk)
            || !self.can_use_fast_gather_pair_qmv(lhs_rows, gate, up)
        {
            return Ok(false);
        }
        let (pipeline, kernel_name) = if order.per_tile == 2 {
            (
                &self.affine_gather_gate_up_swiglu_fast_u4_gs64_multi2_f32,
                "affine_gather_gate_up_swiglu_fast_u4_gs64_multi2_f32",
            )
        } else {
            (
                &self.affine_gather_gate_up_swiglu_fast_u4_gs64_ordered_f32,
                "affine_gather_gate_up_swiglu_fast_u4_gs64_ordered_f32",
            )
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(&gate.packed), gate.packed_offset);
        encoder.set_buffer(2, Some(&gate.scales), gate.scales_offset);
        encoder.set_buffer(3, Some(&gate.biases), gate.biases_offset);
        encoder.set_buffer(4, Some(&up.packed), up.packed_offset);
        encoder.set_buffer(5, Some(&up.scales), up.scales_offset);
        encoder.set_buffer(6, Some(&up.biases), up.biases_offset);
        encoder.set_buffer(7, Some(indices_buffer), 0);
        encoder.set_buffer(8, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 9, &gather_dims(gate, topk)?, "gate_up_dims")?;
        set_u32_bytes(
            &encoder,
            10,
            &gather_quant(gate, lhs_rows)?,
            "gate_up_quant",
        )?;
        set_u32_bytes(&encoder, 11, &[0], "gate_up_activation")?;
        encoder.set_buffer(12, Some(&order.order), 0);
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path(kernel_name, topk, gate.out_dim, gate.in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            gather_grid(order.tiles, gate.out_dim)?,
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(true)
    }

    /// u4 gs64 gather qmv in `order`; `Ok(false)` when the weight does not
    /// take that kernel (the caller keeps the plain gather).
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding wrapper: buffers and dimensions stay explicit"
    )]
    pub(super) fn encode_gather_matmul_ordered(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        lhs_rows: usize,
        weight: &StackedAffineBuffers,
        indices_buffer: &BufferRef,
        order: &MoeSlotOrder,
        topk: usize,
        output_buffer: &BufferRef,
    ) -> Result<bool> {
        if weight.bits != FAST_QMV_BITS
            || !weight.in_dim.is_multiple_of(512)
            || !valid_gather_lhs_rows(lhs_rows, topk)
            || !can_use_fast_gather_qmv(lhs_rows, weight)
        {
            return Ok(false);
        }
        let (pipeline, kernel_name) = if order.per_tile == 2 {
            (
                &self.affine_gather_qmv_fast_u4_gs64_multi2_f32,
                "affine_gather_qmv_fast_u4_gs64_multi2_f32",
            )
        } else {
            (
                &self.affine_gather_qmv_fast_u4_gs64_ordered_f32,
                "affine_gather_qmv_fast_u4_gs64_ordered_f32",
            )
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(&weight.packed), weight.packed_offset);
        encoder.set_buffer(2, Some(&weight.scales), weight.scales_offset);
        encoder.set_buffer(3, Some(&weight.biases), weight.biases_offset);
        encoder.set_buffer(4, Some(indices_buffer), 0);
        encoder.set_buffer(5, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 6, &gather_dims(weight, topk)?, "gather_dims")?;
        set_u32_bytes(
            &encoder,
            7,
            &gather_quant(weight, lhs_rows)?,
            "gather_quant",
        )?;
        encoder.set_buffer(8, Some(&order.order), 0);
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path(kernel_name, topk, weight.out_dim, weight.in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            gather_grid(order.tiles, weight.out_dim)?,
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(true)
    }
}

fn gather_dims(weight: &StackedAffineBuffers, topk: usize) -> Result<[u32; 4]> {
    Ok([
        checked_u32(topk, "gather topk")?,
        checked_u32(weight.out_dim, "gather out_dim")?,
        checked_u32(weight.in_dim, "gather in_dim")?,
        checked_u32(weight.packed_cols, "gather packed_cols")?,
    ])
}

fn gather_quant(weight: &StackedAffineBuffers, lhs_rows: usize) -> Result<[u32; 4]> {
    Ok([
        checked_u32(weight.group_size, "gather group_size")?,
        checked_u32(weight.bits, "gather bits")?,
        checked_u32(weight.groups, "gather groups")?,
        checked_u32(lhs_rows, "gather lhs_rows")?,
    ])
}

/// One threadgroup per (tile, 8 output rows), as the plain u4 gather.
fn gather_grid(tiles: usize, out_dim: usize) -> Result<MTLSize> {
    Ok(MTLSize::new(
        checked_nsuint(tiles, "gather tiles")?,
        checked_nsuint(out_dim.div_ceil(8), "gather out groups")?,
        1,
    ))
}
