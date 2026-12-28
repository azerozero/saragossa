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
    u6_kernel(LinearPolicy::affine(), batch, batched)
}

fn u6_kernel(policy: LinearPolicy, batch: usize, batched: bool) -> AffineMatmulKernel {
    if batch > 1 && batched && policy == LinearPolicy::Fast {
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

    /// Effective NA u4 GEMM floor (test override included).
    #[inline]
    pub(super) fn qmm_na_u4_min_dim(&self) -> usize {
        affine_min_dim(self.qmm_na_u4_min_dim, &self.qmm_na_u4_x3_weights, None)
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
        self.select_affine_kernel(
            LinearLayout::rhs_t(batch, in_dim, out_dim),
            AffinePrecision { bits, group_size },
            LinearPolicy::affine(),
            prefer_fast_affine,
            None,
        )
    }

    #[inline]
    pub(super) fn select_owned_affine_matmul_kernel(
        &self,
        batch: usize,
        in_dim: usize,
        weight: &AffineQuantizedTensor,
        prefer_fast_affine: bool,
    ) -> AffineMatmulKernel {
        let [out_dim, weight_in] = weight.shape() else {
            return AffineMatmulKernel::Fallback;
        };
        if *weight_in != in_dim {
            return AffineMatmulKernel::Fallback;
        }
        self.select_affine_kernel(
            LinearLayout::rhs_t(batch, in_dim, *out_dim),
            AffinePrecision {
                bits: weight.bits(),
                group_size: weight.group_size(),
            },
            LinearPolicy::affine(),
            prefer_fast_affine,
            Some(weight),
        )
    }

    /// The two callers differ only in weight identity (the u4 floor) and
    /// access to the owned dequantization path. Keep pipeline probes lazy.
    #[inline]
    pub(super) fn select_affine_kernel(
        &self,
        layout: LinearLayout,
        precision: AffinePrecision,
        policy: LinearPolicy,
        prefer_fast_affine: bool,
        owned: Option<&AffineQuantizedTensor>,
    ) -> AffineMatmulKernel {
        #[cfg(test)]
        if let Some(kernel) = OFFSET_TEST_KERNEL.with(Cell::get) {
            return kernel;
        }
        let AffinePrecision { group_size, bits } = precision;
        layout.select_affine_with_pipelines(
            precision,
            policy,
            prefer_fast_affine,
            owned,
            || affine_min_dim(self.qmm_na_u4_min_dim, &self.qmm_na_u4_x3_weights, owned),
            |kernel| {
                use AffineMatmulKernel::*;
                match kernel {
                    QmmNaExact => self.na_gemm_coop_qb_tiled.is_some(),
                    Skinny => self.qmm_skinny_available(bits),
                    QmmNaFusedTiledU4 => self.qmm_na_fused_tiled_u4_available(group_size),
                    QmmNaFusedTiledU4Align64 => {
                        self.qmm_na_fused_tiled_u4_align64_available(group_size)
                    }
                    QmmNaFusedTiledUb => self.qmm_na_fused_tiled_ub_pipeline(bits).is_some(),
                    QmmNaFusedTiledU8 => self.qmm_na_fused_tiled_available(group_size),
                    QmmNaU8Gs128 => self.na_gemm_coop_qb_gs128.is_some(),
                    QmmNaDequant => self.na_gemm_bf16.is_some(),
                    _ => false,
                }
            },
        )
    }
}

/// Only a registered owned weight can go below the executor floor.
/// A test override takes precedence over both.
#[inline]
pub(super) fn affine_min_dim(
    floor: usize,
    registered: &[u64],
    owned: Option<&AffineQuantizedTensor>,
) -> usize {
    #[cfg(test)]
    if let Some(min_dim) = super::flags::qmm_na_u4_min_dim_test_override() {
        return min_dim;
    }
    if owned.is_some_and(|w| registered.contains(&w.weight_id())) {
        0
    } else {
        floor
    }
}

impl LinearLayout {
    /// Only pipeline presence needs a device. Keep the same lazy flag,
    /// shape and weight checks for the CPU replay and the executor.
    #[inline]
    pub(super) fn select_affine_with_pipelines(
        self,
        precision: AffinePrecision,
        policy: LinearPolicy,
        prefer_fast_affine: bool,
        owned: Option<&AffineQuantizedTensor>,
        min_dim: impl FnOnce() -> usize,
        has_pipeline: impl Fn(AffineMatmulKernel) -> bool,
    ) -> AffineMatmulKernel {
        let Self {
            rows,
            in_dim,
            out_dim,
        } = self;
        let AffinePrecision { group_size, bits } = precision;
        self.select_affine::<false>(precision, policy, prefer_fast_affine, min_dim, |kernel| {
            use AffineMatmulKernel::*;
            match kernel {
                QmmNaExact => {
                    has_pipeline(kernel)
                        && match owned {
                            Some(w) => super::na_exact::can_use_na_exact(rows, in_dim, w),
                            None => super::na_exact::can_use_na_exact_buffers(
                                rows, in_dim, out_dim, group_size, bits,
                            ),
                        }
                }
                // The diagnostic qmm8 switch checks row-exact independently
                // of strict verification. Its pipeline is mandatory.
                Qmm8 => qmm8_enabled() && (policy == LinearPolicy::Fast || !row_exact_scope()),
                QmmNaDequant => {
                    has_pipeline(kernel)
                        && owned.is_some_and(|w| can_use_qmm_na_dequant(rows, in_dim, w))
                }
                _ => has_pipeline(kernel),
            }
        })
    }

    /// Device-independent precedence. Standalone projections have no
    /// optional pipelines and do not support the additional QMV variants.
    #[inline]
    pub(super) fn select_affine<const STANDALONE: bool>(
        self,
        precision: AffinePrecision,
        policy: LinearPolicy,
        prefer_fast_affine: bool,
        min_dim: impl FnOnce() -> usize,
        available: impl Fn(AffineMatmulKernel) -> bool,
    ) -> AffineMatmulKernel {
        let LinearLayout {
            rows: batch,
            in_dim,
            out_dim,
        } = self;
        let AffinePrecision { group_size, bits } = precision;
        let fast = policy == LinearPolicy::Fast;
        if policy != LinearPolicy::Verify && available(AffineMatmulKernel::QmmNaExact) {
            AffineMatmulKernel::QmmNaExact
        } else if can_use_fast_affine_qmm2_buffers(batch, in_dim, out_dim, group_size, bits)
            || can_use_fast_affine_qmm2_u3_buffers(batch, in_dim, out_dim, group_size, bits)
            || can_use_fast_affine_qmm2_u8_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::Qmm2
        } else if !STANDALONE
            && can_use_qmvt_buffers(
                policy,
                batch,
                in_dim,
                out_dim,
                group_size,
                bits,
                prefer_fast_affine,
            )
        {
            AffineMatmulKernel::QmvT
        } else if available(AffineMatmulKernel::Skinny)
            && can_use_qmm_skinny_buffers(policy, batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::Skinny
        } else if policy != LinearPolicy::Exact
            && available(AffineMatmulKernel::Qmm8)
            && can_use_fast_affine_qmm8_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::Qmm8
        } else if fast
            && available(AffineMatmulKernel::QmmNaFusedTiledU4)
            && tiled_u4_shape(batch, in_dim, out_dim, group_size, bits, min_dim())
        {
            AffineMatmulKernel::QmmNaFusedTiledU4
        } else if fast
            && available(AffineMatmulKernel::QmmNaFusedTiledU4Align64)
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
        } else if fast
            && available(AffineMatmulKernel::QmmNaFusedTiledUb)
            && can_use_qmm_na_fused_tiled_ub_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::QmmNaFusedTiledUb
        } else if can_use_fast_affine_qmv_u3_buffers(batch, in_dim, out_dim, group_size, bits) {
            AffineMatmulKernel::FastQmvU3
        } else if fast && matches!(bits, 5 | 6) && available(AffineMatmulKernel::QmmNaDequant) {
            AffineMatmulKernel::QmmNaDequant
        } else if can_use_fast_affine_qmv_u5_buffers(batch, in_dim, out_dim, group_size, bits) {
            AffineMatmulKernel::FastQmvU5
        } else if can_use_fast_affine_qmv_u6_buffers(batch, in_dim, out_dim, group_size, bits) {
            u6_kernel(policy, batch, qmm_u6_enabled())
        } else if !STANDALONE
            && can_use_fast_affine_qmv_one_u8_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::FastQmvOneU8
        } else if fast
            && available(AffineMatmulKernel::QmmNaFusedTiledU8)
            && can_use_qmm_na_fused_tiled_u8_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::QmmNaFusedTiledU8
        } else if fast
            && available(AffineMatmulKernel::QmmNaU8Gs128)
            && can_use_qmm_na_u8_gs128_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::QmmNaU8Gs128
        } else if fast && bits == 8 && available(AffineMatmulKernel::QmmNaDequant) {
            AffineMatmulKernel::QmmNaDequant
        } else if can_use_fast_affine_qmv_u8_buffers(batch, in_dim, out_dim, group_size, bits) {
            AffineMatmulKernel::FastQmvU8
        } else if !STANDALONE
            && can_use_fast_affine_qmv_u8_align64_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::FastQmvU8Align64
        } else if !STANDALONE
            && can_use_fast_affine_qmv_u4_align64_buffers(batch, in_dim, out_dim, group_size, bits)
        {
            AffineMatmulKernel::FastQmvU4Align64
        } else {
            AffineMatmulKernel::Fallback
        }
    }
}

/// Default routing golden with synthetic pipeline availability. No device,
/// allocation or weight data is needed to exercise the production selector.
#[test]
fn linear_policy_routing_matrix() {
    use AffineMatmulKernel::*;
    use LinearPolicy::{Exact, Fast, Verify};
    let dense = QMM_NA_U4_DEFAULT_MIN_DIM;
    let moe = QMM_NA_U4_FLINT_MIN_DIM;
    let prefill = |row, gemm| [row, gemm, row];
    let u4 = prefill(FastQmvU4, QmmNaFusedTiledU4);
    let u5 = prefill(FastQmvU5, QmmNaFusedTiledUb);
    let u6 = prefill(FastQmvU6, QmmNaFusedTiledUb);
    let u8 = prefill(FastQmvU8, QmmNaFusedTiledU8);
    // Layout, precision, model floor and expected [Exact, Fast, Verify].
    // Exact here uses the row kernels (exact-weight NA off).
    for (rows, k, n, bits, gs, floor, expected) in [
        (1, 2048, 4096, 4, 64, dense, [FastQmvU4; 3]),
        (2, 2048, 4096, 3, 64, dense, [Qmm2; 3]),
        (2, 2048, 4096, 8, 128, dense, [Qmm2; 3]),
        (5, 2048, 4096, 4, 64, dense, [QmvT; 3]),
        (8, 2048, 4096, 4, 64, dense, [FastQmvU4, Skinny, QmvT]),
        (8, 2048, 4096, 2, 64, dense, [FastQmvU2, Skinny, FastQmvU2]),
        (31, 2048, 12288, 8, 64, dense, [FastQmvU8; 3]),
        (32, 2048, 12288, 8, 64, dense, u8),
        (256, 2048, 512, 8, 128, dense, u8),
        (256, 320, 10240, 8, 64, dense, [FastQmvU8Align64; 3]),
        (256, 2048, 1, 8, 64, dense, [FastQmvOneU8; 3]),
        (256, 2048, 512, 4, 64, dense, [FastQmvU4; 3]),
        (256, 2048, 512, 4, 64, moe, u4),
        (256, 5120, 1024, 4, 64, 0, u4), // registered target K/V
        (256, 5120, 1024, 4, 64, dense, [FastQmvU4; 3]), // drafter
        (256, 2048, 4096, 5, 64, dense, u5),
        (256, 2048, 4096, 6, 64, dense, u6),
        (256, 2048, 11908, 8, 64, dense, [Fallback; 3]),
    ] {
        let layout = LinearLayout::rhs_t(rows, k, n);
        let precision = AffinePrecision {
            bits,
            group_size: gs,
        };
        let actual = [Exact, Fast, Verify].map(|policy| {
            layout.select_affine::<false>(
                precision,
                policy,
                false,
                || floor,
                |kernel| !matches!(kernel, QmmNaExact | Qmm8 | QmmNaDequant),
            )
        });
        assert_eq!(actual, expected, "{layout:?} {precision:?} floor={floor}");
    }
}

#[test]
fn linear_policy_flash_next_scope_and_strict_precedence() {
    use AffineMatmulKernel::*;
    use LinearPolicy::{Exact, Fast, Verify};
    let layout = LinearLayout::rhs_t(1024, 2048, 12288);
    let precision = AffinePrecision {
        bits: 8,
        group_size: 64,
    };
    let select = |policy| {
        layout.select_affine::<false>(
            precision,
            policy,
            false,
            || QMM_NA_U4_DEFAULT_MIN_DIM,
            |kernel| match kernel {
                QmmNaExact => super::na_exact::can_use_na_exact_buffers(
                    layout.rows,
                    layout.in_dim,
                    layout.out_dim,
                    precision.group_size,
                    precision.bits,
                ),
                QmmNaFusedTiledU8 => true,
                _ => false,
            },
        )
    };
    assert_eq!(LinearPolicy::affine(), Fast);
    assert_eq!(
        LinearPolicy::projection(fast_prefill_matmuls_active()),
        Exact
    );
    with_row_exact_matmuls(|| {
        assert_eq!(LinearPolicy::affine(), Exact);
        with_na_exact_variant(Some('b'), || {
            assert_eq!(select(LinearPolicy::affine()), QmmNaExact);
            let _greedy = install_verify_greedy_scope(true);
            with_verify_strict_override(true, || {
                assert_eq!(LinearPolicy::projection(true), Verify);
                assert_eq!(select(LinearPolicy::affine()), FastQmvU8);
            });
        });
        with_na_exact_variant(None, || {
            assert_eq!(select(Exact), FastQmvU8);
            // An explicit policy is independent of the enclosing row scope.
            assert_eq!(select(Fast), QmmNaFusedTiledU8);
            with_fast_matmuls(true, || {
                assert_eq!(
                    LinearPolicy::projection(fast_prefill_matmuls_active()),
                    Fast
                );
                assert_eq!(select(LinearPolicy::affine()), QmmNaFusedTiledU8);
            });
        });
    });
}
