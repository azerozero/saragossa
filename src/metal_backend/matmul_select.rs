//! Selection of the Metal matmul encoding paths.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AffineMatmulKernel {
    Qmm2,
    QmvT,
    Skinny,
    Qmm8,
    QmmNaFusedTiledU4,
    QmmNaFusedTiledU4Align64,
    QmmNaFusedTiledUb,
    FastQmvU4,
    FastQmvU4Align64,
    FastQmvU2,
    FastQmvU3,
    FastQmvU5,
    FastQmvU6,
    QmmBatchedU6,
    FastQmvOneU8,
    QmmNaFusedTiledU8,
    QmmNaU8Gs128,
    QmmNaDequant,
    QmmNaExact,
    FastQmvU8,
    FastQmvU8Align64,
    Fallback,
}

impl AffineMatmulKernel {
    /// Metal offsets are in bytes. Only the tiled u4 NA loader
    /// (`load_b_tile_quant_u4_gs64_split`, x3 and align64 included) casts packed
    /// to uint4: 16 bytes. The others read uint/ushort and the affines as scalar
    /// bfloat: contracts of the uint* (4) and bfloat* (2) arguments.
    /// "align64" describes K % 64, not a 64-byte aligned address.
    pub(super) fn supports_offsets(self, packed: u64, scales: u64, biases: u64) -> bool {
        let packed_alignment = match self {
            Self::QmmNaFusedTiledU4 | Self::QmmNaFusedTiledU4Align64 => 16,
            _ => 4,
        };
        packed.is_multiple_of(packed_alignment)
            && scales.is_multiple_of(2)
            && biases.is_multiple_of(2)
    }

    pub(super) fn with_offsets(self, packed: u64, scales: u64, biases: u64) -> Self {
        if self.supports_offsets(packed, scales, biases) {
            self
        } else {
            Self::Fallback
        }
    }
}

#[cfg(test)]
thread_local! {
    // Exercises every encoder even if the hardware or the flags favor another
    // path. The production alignment check still applies.
    pub(super) static OFFSET_TEST_KERNEL: Cell<Option<AffineMatmulKernel>> = const { Cell::new(None) };
}

// Called after the qmv u6 predicate: its constraints and kill-switches stay
// shared by both kernels, and decode keeps its single-row path. The scalar qmm
// keeps its old summation order; strict mode replicates the new aligned qmv to
// keep the bits of single-row decode.
pub(super) fn select_u6_matmul_kernel(batch: usize, batched: bool) -> AffineMatmulKernel {
    if batch > 1
        && batched
        && !super::verify_strict_active()
        && !super::eligibility::row_exact_scope()
    {
        AffineMatmulKernel::QmmBatchedU6
    } else {
        AffineMatmulKernel::FastQmvU6
    }
}

#[test]
fn qmm_u6_selection_preserves_decode_and_fallback() {
    for batch in [1, 2, 7, 8, 9, 16, 17, 33] {
        assert!(matches!(
            select_u6_matmul_kernel(batch, false),
            AffineMatmulKernel::FastQmvU6
        ));
        let selected = select_u6_matmul_kernel(batch, true);
        if batch == 1 {
            assert!(matches!(selected, AffineMatmulKernel::FastQmvU6));
        } else {
            assert!(matches!(selected, AffineMatmulKernel::QmmBatchedU6));
        }
    }
}

impl MetalExecutor {
    /// Lowers the NA u4 GEMM floor for flint's small projections, served by
    /// bf16x3 (`gemm_nax_coop_qb_tiled_u4_x3`). Called when the executor is
    /// installed on a flint or Qwen MoE decoder (then in bf16x4): dense Qwen and
    /// Gemma keep the 2048 floor and stay bit-identical. Without the x3
    /// pipeline, the floor stays in place (qmv fallback).
    pub(crate) fn enable_flint_small_nax_gemm(&mut self) {
        if self.na_gemm_coop_qb_tiled_u4_x3.is_some() {
            self.qmm_na_u4_min_dim = QMM_NA_U4_FLINT_MIN_DIM;
        }
    }

    /// Picks bf16x4 (lo*lo included) for the projections under the floor;
    /// without the x4 pipeline, bf16x3 stays.
    pub(crate) fn set_small_nax_gemm_x4(&mut self, x4: bool) {
        self.qmm_na_u4_x4 = x4 && self.na_gemm_coop_qb_tiled_u4_x4.is_some();
    }

    /// Opens this single weight to the NA u4 GEMM under the floor, served by
    /// bf16x3: called for the k/v of the full layers of the target model (dense
    /// Qwen with k/v 5120->1024). The permission follows the weight identity
    /// (`weight_id`, stable when its storage moves to shared memory) and not its
    /// shape: a DFlash drafter or an MTP head of the same shape keeps the qmv.
    /// Only the owned selector consults it, the target prefill path; the
    /// resident selector (buffers without weight identity) keeps the floor.
    /// Refused outside u4 gs64, above the floor or without the x3
    /// pipeline (qmv fallback).
    pub(crate) fn allow_qmm_na_u4_x3_weight(&mut self, weight: &AffineQuantizedTensor) {
        let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
            return;
        };
        let in_dim = match weight.shape() {
            [_, in_dim] => *in_dim,
            _ => return,
        };
        if self.na_gemm_coop_qb_tiled_u4_x3.is_some()
            && weight.bits() == 4
            && weight.group_size() == FAST_QMV_GROUP_SIZE
            && in_dim.min(out_dim) < QMM_NA_U4_DEFAULT_MIN_DIM
            && !self.qmm_na_u4_x3_weights.contains(&weight.weight_id())
        {
            self.qmm_na_u4_x3_weights.push(weight.weight_id());
        }
    }

    /// NA u4 GEMM floor for `weight`: zero for a weight opened by
    /// [`Self::allow_qmm_na_u4_x3_weight`], otherwise the executor floor.
    /// The test override wins over both.
    #[inline]
    fn qmm_na_u4_min_dim_for(&self, weight: &AffineQuantizedTensor) -> usize {
        #[cfg(test)]
        if let Some(min_dim) = super::flags::qmm_na_u4_min_dim_test_override() {
            return min_dim;
        }
        if self.qmm_na_u4_x3_weights.contains(&weight.weight_id()) {
            0
        } else {
            self.qmm_na_u4_min_dim
        }
    }

    /// Effective NA u4 GEMM floor (test override included).
    #[inline]
    pub(super) fn qmm_na_u4_min_dim(&self) -> usize {
        #[cfg(test)]
        if let Some(min_dim) = super::flags::qmm_na_u4_min_dim_test_override() {
            return min_dim;
        }
        self.qmm_na_u4_min_dim
    }

    #[inline]
    pub(super) fn select_resident_affine_matmul_kernel(
        &self,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        group_size: usize,
        bits: usize,
        prefer_fast_affine: bool,
    ) -> AffineMatmulKernel {
        #[cfg(test)]
        if let Some(kernel) = OFFSET_TEST_KERNEL.with(Cell::get) {
            return kernel;
        }
        // Strict greedy verification: only the exact row paths (qmm2,
        // qmm u6, qmv-T, replicated qmv); the NA GEMMs (bf16 MMA) are excluded.
        let strict = super::verify_strict_active();
        if !strict
            && self.na_gemm_coop_qb_tiled.is_some()
            && super::na_exact::can_use_na_exact_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::QmmNaExact
        } else if can_use_fast_affine_qmm2_buffers(batch, in_dim, out_dim, group_size, bits)
            || can_use_fast_affine_qmm2_u3_buffers(batch, in_dim, out_dim, group_size, bits)
            || can_use_fast_affine_qmm2_u8_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::Qmm2
        } else if can_use_qmvt_buffers(batch, in_dim, out_dim, group_size, bits, prefer_fast_affine)
        {
            AffineMatmulKernel::QmvT
        } else if self.qmm_skinny_available(bits)
            && can_use_qmm_skinny_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::Skinny
        } else if can_use_fast_affine_qmm8_buffers(batch, in_dim, out_dim, group_size, bits) {
            AffineMatmulKernel::Qmm8
        } else if !strict
            && self.qmm_na_fused_tiled_u4_available(group_size)
            && can_use_qmm_na_fused_tiled_u4_buffers(
                batch,
                in_dim,
                out_dim,
                group_size,
                bits,
                self.qmm_na_u4_min_dim(),
            )
        {
            AffineMatmulKernel::QmmNaFusedTiledU4
        } else if !strict
            && self.qmm_na_fused_tiled_u4_align64_available(group_size)
            && can_use_qmm_na_fused_tiled_u4_align64_buffers(
                batch, in_dim, out_dim, group_size, bits,
            )
        {
            AffineMatmulKernel::QmmNaFusedTiledU4Align64
        } else if can_use_fast_affine_qmv_buffers(
            batch,
            in_dim,
            out_dim,
            group_size,
            bits,
            prefer_fast_affine,
        ) {
            AffineMatmulKernel::FastQmvU4
        } else if can_use_fast_affine_qmv_u2_buffers(batch, in_dim, out_dim, group_size, bits) {
            AffineMatmulKernel::FastQmvU2
        } else if !strict
            && self.qmm_na_fused_tiled_ub_pipeline(bits).is_some()
            && can_use_qmm_na_fused_tiled_ub_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::QmmNaFusedTiledUb
        } else if can_use_fast_affine_qmv_u3_buffers(batch, in_dim, out_dim, group_size, bits) {
            AffineMatmulKernel::FastQmvU3
        } else if can_use_fast_affine_qmv_u5_buffers(batch, in_dim, out_dim, group_size, bits) {
            AffineMatmulKernel::FastQmvU5
        } else if can_use_fast_affine_qmv_u6_buffers(batch, in_dim, out_dim, group_size, bits) {
            select_u6_matmul_kernel(batch, qmm_u6_enabled())
        } else if can_use_fast_affine_qmv_one_u8_buffers(batch, in_dim, out_dim, group_size, bits) {
            AffineMatmulKernel::FastQmvOneU8
        } else if !strict
            && self.qmm_na_fused_tiled_available(group_size)
            && can_use_qmm_na_fused_tiled_u8_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::QmmNaFusedTiledU8
        } else if !strict
            && self.na_gemm_coop_qb_gs128.is_some()
            && can_use_qmm_na_u8_gs128_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::QmmNaU8Gs128
        } else if can_use_fast_affine_qmv_u8_buffers(batch, in_dim, out_dim, group_size, bits) {
            AffineMatmulKernel::FastQmvU8
        } else if can_use_fast_affine_qmv_u8_align64_buffers(
            batch, in_dim, out_dim, group_size, bits,
        ) {
            AffineMatmulKernel::FastQmvU8Align64
        } else if can_use_fast_affine_qmv_u4_align64_buffers(
            batch, in_dim, out_dim, group_size, bits,
        ) {
            AffineMatmulKernel::FastQmvU4Align64
        } else {
            AffineMatmulKernel::Fallback
        }
    }

    #[inline]
    pub(super) fn select_owned_affine_matmul_kernel(
        &self,
        batch: usize,
        in_dim: usize,
        weight: &AffineQuantizedTensor,
        prefer_fast_affine: bool,
    ) -> AffineMatmulKernel {
        #[cfg(test)]
        if let Some(kernel) = OFFSET_TEST_KERNEL.with(Cell::get) {
            return kernel;
        }
        // Strict greedy verification: only the exact row paths (qmm2,
        // qmm u6, qmv-T, replicated qmv); the NA GEMMs (bf16 MMA) are excluded.
        let strict = super::verify_strict_active();
        if !strict
            && self.na_gemm_coop_qb_tiled.is_some()
            && super::na_exact::can_use_na_exact(batch, in_dim, weight)
        {
            AffineMatmulKernel::QmmNaExact
        } else if can_use_fast_affine_qmm2(batch, in_dim, weight)
            || can_use_fast_affine_qmm2_u3(batch, in_dim, weight)
            || can_use_fast_affine_qmm2_u8(batch, in_dim, weight)
        {
            AffineMatmulKernel::Qmm2
        } else if can_use_qmvt(batch, in_dim, weight, prefer_fast_affine) {
            AffineMatmulKernel::QmvT
        } else if self.qmm_skinny_available(weight.bits())
            && can_use_qmm_skinny(batch, in_dim, weight)
        {
            AffineMatmulKernel::Skinny
        } else if can_use_fast_affine_qmm8(batch, in_dim, weight) {
            AffineMatmulKernel::Qmm8
        } else if !strict
            && self.qmm_na_fused_tiled_u4_available(weight.group_size())
            && can_use_qmm_na_fused_tiled_u4(
                batch,
                in_dim,
                weight,
                self.qmm_na_u4_min_dim_for(weight),
            )
        {
            AffineMatmulKernel::QmmNaFusedTiledU4
        } else if !strict
            && self.qmm_na_fused_tiled_u4_align64_available(weight.group_size())
            && can_use_qmm_na_fused_tiled_u4_align64(batch, in_dim, weight)
        {
            AffineMatmulKernel::QmmNaFusedTiledU4Align64
        } else if can_use_fast_affine_qmv_preferred(batch, in_dim, weight, prefer_fast_affine) {
            AffineMatmulKernel::FastQmvU4
        } else if can_use_fast_affine_qmv_u2(batch, in_dim, weight) {
            AffineMatmulKernel::FastQmvU2
        } else if !strict
            && self.qmm_na_fused_tiled_ub_pipeline(weight.bits()).is_some()
            && can_use_qmm_na_fused_tiled_ub(batch, in_dim, weight)
        {
            AffineMatmulKernel::QmmNaFusedTiledUb
        } else if can_use_fast_affine_qmv_u3(batch, in_dim, weight) {
            // NOTE: under the tiled GEMM floor, u3 keeps the f32 qmv (row-wise
            // from 3), like the resident selector: no bf16 here.
            AffineMatmulKernel::FastQmvU3
        } else if !strict
            && self.na_gemm_bf16.is_some()
            && can_use_qmm_na_dequant(batch, in_dim, weight)
            && matches!(weight.bits(), 5 | 6)
        {
            AffineMatmulKernel::QmmNaDequant
        } else if can_use_fast_affine_qmv_u5(batch, in_dim, weight) {
            AffineMatmulKernel::FastQmvU5
        } else if can_use_fast_affine_qmv_u6(batch, in_dim, weight) {
            select_u6_matmul_kernel(batch, qmm_u6_enabled())
        } else if can_use_fast_affine_qmv_one_u8(batch, in_dim, weight) {
            AffineMatmulKernel::FastQmvOneU8
        } else if !strict
            && self.qmm_na_fused_tiled_available(weight.group_size())
            && can_use_qmm_na_fused_tiled_u8(batch, in_dim, weight)
        {
            AffineMatmulKernel::QmmNaFusedTiledU8
        } else if !strict
            && self.na_gemm_coop_qb_gs128.is_some()
            && can_use_qmm_na_u8_gs128(batch, in_dim, weight)
        {
            AffineMatmulKernel::QmmNaU8Gs128
        } else if !strict
            && self.na_gemm_bf16.is_some()
            && can_use_qmm_na_dequant(batch, in_dim, weight)
        {
            AffineMatmulKernel::QmmNaDequant
        } else if can_use_fast_affine_qmv_u8(batch, in_dim, weight) {
            AffineMatmulKernel::FastQmvU8
        } else if can_use_fast_affine_qmv_u8_align64(batch, in_dim, weight) {
            AffineMatmulKernel::FastQmvU8Align64
        } else if can_use_fast_affine_qmv_u4_align64(batch, in_dim, weight) {
            AffineMatmulKernel::FastQmvU4Align64
        } else {
            AffineMatmulKernel::Fallback
        }
    }
}
