//! Allocation of the GPU scratch for the shared and routed MoE paths.

use super::*;

impl MetalExecutor {
    /// Allocates (or fetches, memoized) the scratch of the routed-only MoE.
    ///
    /// # Errors
    ///
    /// Returns an error if a size overflows or if the Metal allocation fails.
    pub(super) fn allocate_moe_routed_scratch(
        &self,
        top_k: usize,
        expert_count: usize,
        inter_dim: usize,
        out_dim: usize,
    ) -> Result<MoeRoutedScratch> {
        Ok(MoeRoutedScratch {
            router: self.private_f32_buffer(expert_count, "moe_routed_router_logits")?,
            indices: self.private_u32_buffer(top_k, "moe_routed_indices")?,
            scores: self.private_f32_buffer(top_k, "moe_routed_scores")?,
            gate: self.private_f32_buffer(
                checked_len(top_k, inter_dim, "moe routed gate")?,
                "moe_routed_gate",
            )?,
            up: self.private_f32_buffer(
                checked_len(top_k, inter_dim, "moe routed up")?,
                "moe_routed_up",
            )?,
            hidden: self.private_f32_buffer(
                checked_len(top_k, inter_dim, "moe routed hidden")?,
                "moe_routed_hidden",
            )?,
            down: self.private_f32_buffer(
                checked_len(top_k, out_dim, "moe routed down")?,
                "moe_routed_down",
            )?,
        })
    }

    /// Allocates the scratch of the batched routed-only MoE.
    ///
    /// # Errors
    ///
    /// Returns an error if a size overflows or if the Metal allocation fails.
    pub(super) fn allocate_moe_routed_rows_scratch(
        &self,
        rows: usize,
        top_k: usize,
        expert_count: usize,
        inter_dim: usize,
        out_dim: usize,
    ) -> Result<MoeRoutedRowsScratch> {
        let total_topk = checked_len(rows, top_k, "moe routed rows topk total")?;
        Ok(MoeRoutedRowsScratch {
            router: self.private_f32_buffer(
                checked_len(rows, expert_count, "moe routed rows router")?,
                "moe_routed_rows_router_logits",
            )?,
            indices: self.private_u32_buffer(total_topk, "moe_routed_rows_indices")?,
            scores: self.private_f32_buffer(total_topk, "moe_routed_rows_scores")?,
            gate: self.private_f32_buffer(
                checked_len(total_topk, inter_dim, "moe routed rows gate")?,
                "moe_routed_rows_gate",
            )?,
            up: self.private_f32_buffer(
                checked_len(total_topk, inter_dim, "moe routed rows up")?,
                "moe_routed_rows_up",
            )?,
            hidden: self.private_f32_buffer(
                checked_len(total_topk, inter_dim, "moe routed rows hidden")?,
                "moe_routed_rows_hidden",
            )?,
            down: self.private_f32_buffer(
                checked_len(total_topk, out_dim, "moe routed rows down")?,
                "moe_routed_rows_down",
            )?,
        })
    }

    /// Allocates (or fetches, memoized) the scratch of the single-token shared MoE.
    ///
    /// # Errors
    ///
    /// Returns an error if a size overflows or if the Metal allocation fails.
    pub(in super::super) fn allocate_moe_shared_scratch(
        &self,
        top_k: usize,
        expert_count: usize,
        inter_dim: usize,
        out_dim: usize,
        shared_inter_dim: usize,
    ) -> Result<MoeSharedScratch> {
        Ok(MoeSharedScratch {
            router: self.private_f32_buffer(expert_count, "moe_shared_router_logits")?,
            indices: self.private_u32_buffer(top_k, "moe_shared_indices")?,
            scores: self.private_f32_buffer(top_k, "moe_shared_scores")?,
            gate: self.private_f32_buffer(
                checked_len(top_k, inter_dim, "moe shared gate")?,
                "moe_shared_gate",
            )?,
            up: self.private_f32_buffer(
                checked_len(top_k, inter_dim, "moe shared up")?,
                "moe_shared_up",
            )?,
            hidden: self.private_f32_buffer(
                checked_len(top_k, inter_dim, "moe shared hidden")?,
                "moe_shared_hidden",
            )?,
            down: self.private_f32_buffer(
                checked_len(top_k, out_dim, "moe shared down")?,
                "moe_shared_down",
            )?,
            shared_gate: self.private_f32_buffer(1, "moe_shared_gate_scalar")?,
            shared_proj_gate: self.private_f32_buffer(shared_inter_dim, "moe_shared_proj_gate")?,
            shared_up: self.private_f32_buffer(shared_inter_dim, "moe_shared_proj_up")?,
            shared_hidden: self.private_f32_buffer(shared_inter_dim, "moe_shared_proj_hidden")?,
            shared_down: self.private_f32_buffer(out_dim, "moe_shared_proj_down")?,
        })
    }

    /// Allocates or leases the batched shared MoE scratch used by both paths.
    ///
    /// One slot per `[row, rank]` keeps the routed products disjoint until
    /// combine. Shared expert products have just one vector per row.
    ///
    /// # Errors
    ///
    /// Returns an error on size overflow, a conflicting lease or Metal allocation failure.
    pub(in super::super) fn allocate_moe_shared_rows_scratch(
        &self,
        rows: usize,
        top_k: usize,
        shape: &MoeSharedBufferShape,
        pool: Option<&mut ScratchPool>,
    ) -> Result<MoeSharedRowsScratch> {
        let slots = checked_len(rows, top_k, "moe shared rows topk total")?;
        let shared = [rows, shape.shared_inter_dim];
        let mut scratch = RowScratch {
            executor: self,
            pool,
        };
        Ok(MoeSharedRowsScratch {
            router: scratch.f32([rows, shape.expert_count], "moe_shared_rows_router_logits")?,
            indices: scratch.u32([rows, top_k], "moe_shared_rows_indices")?,
            scores: scratch.f32([rows, top_k], "moe_shared_rows_scores")?,
            down: scratch.f32([slots, shape.out_dim], "moe_shared_rows_down")?,
            shared_gate: scratch.f32([rows, 1], "moe_shared_rows_gate_scalar")?,
            shared_proj_gate: scratch.f32(shared, "moe_shared_rows_proj_gate")?,
            shared_up: scratch.f32(shared, "moe_shared_rows_proj_up")?,
            shared_hidden: scratch.f32(shared, "moe_shared_rows_proj_hidden")?,
            shared_down: scratch.f32([rows, shape.out_dim], "moe_shared_rows_proj_down")?,
        })
    }

    /// Only the gather binds these buffers. Leasing them for cooperative
    /// kernels would pin three unused `[rows * top_k, inter_dim]` arrays.
    pub(super) fn allocate_moe_gather_rows_scratch(
        &self,
        slots: usize,
        inter_dim: usize,
        pool: Option<&mut ScratchPool>,
    ) -> Result<MoeGatherRowsScratch> {
        let mut scratch = RowScratch {
            executor: self,
            pool,
        };
        let shape = [slots, inter_dim];
        Ok(MoeGatherRowsScratch {
            gate: scratch.f32(shape, "moe_shared_rows_gate")?,
            up: scratch.f32(shape, "moe_shared_rows_up")?,
            hidden: scratch.f32(shape, "moe_shared_rows_hidden")?,
        })
    }
}
