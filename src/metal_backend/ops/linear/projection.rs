//! Historical Qwen and Gemma entries. Selection uses the full matrix width.
//! A suffix changes the bound views and dispatch width, never the QMV policy.

use crate::metal_backend::matmul_select::AffineMatmulKernel as Kernel;
use crate::metal_backend::*;

#[derive(Clone, Copy)]
pub(in crate::metal_backend) enum Entry<'a> {
    Standalone,
    Owned(&'a AffineQuantizedTensor),
    Resident { suffix: Option<usize> },
}

impl Entry<'_> {
    fn selection_rows(self, rows: usize) -> usize {
        match self {
            Self::Resident { suffix: Some(_) } => 1,
            _ => rows,
        }
    }

    pub(in crate::metal_backend) fn select(
        self,
        ex: &MetalExecutor,
        layout: LinearLayout,
        precision: AffinePrecision,
        prefer_fast: bool,
        offsets: [u64; 3],
    ) -> Kernel {
        #[cfg(test)]
        ops::shadow::visit_rows(
            match (ex.gemma_ops.linear, self) {
                (true, Self::Standalone) => "gemma_standalone",
                (true, Self::Owned(_)) => "gemma_owned",
                (true, Self::Resident { .. }) => "gemma_resident",
                (false, Self::Standalone) => "qwen_standalone",
                (false, Self::Owned(_)) => "qwen_owned",
                (false, Self::Resident { suffix: Some(_) }) => "qwen_suffix",
                (false, Self::Resident { .. }) => "qwen_resident",
            },
            layout.rows,
        );
        self.select_with(
            layout,
            precision,
            prefer_fast,
            offsets,
            |layout, precision, policy, prefer, owned| {
                ex.select_affine_kernel(layout, precision, policy, prefer, owned)
            },
        )
    }

    // Only the executor's capability probe needs a device. Keep entry
    // selection, suffix geometry and alignment in the CPU witness.
    fn select_with(
        self,
        layout: LinearLayout,
        precision: AffinePrecision,
        prefer_fast: bool,
        [packed, scales, biases]: [u64; 3],
        select: impl FnOnce(
            LinearLayout,
            AffinePrecision,
            LinearPolicy,
            bool,
            Option<&AffineQuantizedTensor>,
        ) -> Kernel,
    ) -> Kernel {
        let selection = LinearLayout {
            rows: self.selection_rows(layout.rows),
            ..layout
        };
        let kernel = match self {
            Self::Standalone => standalone(selection, precision),
            Self::Owned(_) | Self::Resident { .. } => {
                let owned = match self {
                    Self::Owned(w) => Some(w),
                    _ => None,
                };
                select(
                    selection,
                    precision,
                    LinearPolicy::affine(),
                    prefer_fast,
                    owned,
                )
            }
        };
        kernel.with_offsets(packed, scales, biases)
    }
}

// NOTE: This entry has no NAX, QMV-T, skinny, align64 or one-output
// specialization. In particular a pair precedes every single-row kernel.
fn standalone(layout: LinearLayout, precision: AffinePrecision) -> Kernel {
    layout.select_affine::<true>(
        precision,
        LinearPolicy::affine(),
        false,
        || usize::MAX,
        |_| false,
    )
}

// Keep the historical diagnostic prefix at each call site. The labels
// must be static strings even on the error path.
macro_rules! vector_dims {
    ($prefix:literal, $n:expr, $k:expr, $cols:expr, $groups:expr) => {
        [
            checked_u32($n, concat!($prefix, " out_dim"))?,
            checked_u32($k, concat!($prefix, " in_dim"))?,
            checked_u32($cols, concat!($prefix, " packed_cols"))?,
            checked_u32($groups, concat!($prefix, " groups"))?,
        ]
    };
}
pub(in crate::metal_backend) use vector_dims;

pub(in crate::metal_backend) fn qmm2(
    ex: &MetalExecutor,
    bits: usize,
    gs: usize,
) -> (&ComputePipelineState, &'static str) {
    match (bits, gs) {
        (4, _) => (
            &ex.affine_qmm2_fast_aligned_u4_gs64_f32,
            "affine_qmm2_fast_aligned_u4_gs64_f32",
        ),
        (3, _) => (
            &ex.affine_qmm2_fast_aligned_u3_gs64_f32,
            "affine_qmm2_fast_aligned_u3_gs64_f32",
        ),
        (_, 64) => (
            &ex.affine_qmm2_fast_aligned_u8_gs64_f32,
            "affine_qmm2_fast_aligned_u8_gs64_f32",
        ),
        _ => (
            &ex.affine_qmm2_fast_aligned_u8_gs128_f32,
            "affine_qmm2_fast_aligned_u8_gs128_f32",
        ),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::metal_backend) enum Dense {
    Scalar,
    Fast,
    Tiled,
}

pub(in crate::metal_backend) fn dense_plan(
    _ex: &MetalExecutor,
    layout: LinearLayout,
    standalone_tiled: Option<bool>,
) -> Dense {
    #[cfg(test)]
    ops::shadow::visit_rows(
        if _ex.gemma_ops.linear {
            "gemma_dense"
        } else {
            "qwen_dense"
        },
        layout.rows,
    );
    dense(layout, standalone_tiled)
}

fn dense(layout: LinearLayout, standalone_tiled: Option<bool>) -> Dense {
    match standalone_tiled {
        Some(true) if layout.rows > 1 => Dense::Tiled,
        Some(_) => Dense::Scalar,
        None if can_use_dense_qmv_fast(layout.rows, layout.in_dim, layout.out_dim) => Dense::Fast,
        None => Dense::Scalar,
    }
}

pub(in crate::metal_backend) fn encode_standalone_dense(
    ex: &MetalExecutor,
    enc: &ComputeCommandEncoderRef,
    [x, w, y]: [&BufferRef; 3],
    layout: LinearLayout,
    tiled: bool,
) -> Result<()> {
    let LinearLayout {
        rows,
        in_dim: k,
        out_dim: n,
    } = layout;
    if dense_plan(ex, layout, Some(tiled)) == Dense::Tiled {
        ex.encode_dense_gemm(enc, x, w, y, rows, n, k)
    } else {
        ex.encode_dense_qmv(enc, x, w, y, 0, rows, n, k)
    }
}

/// Adjacent gate and up projections share only an unchanged activation.
/// A decline occurs before the first conversion or product.
pub(in crate::metal_backend) fn try_pair(
    ex: &MetalExecutor,
    enc: &ComputeCommandEncoderRef,
    input: &BufferRef,
    layout: LinearLayout,
    pair: [(&MetalLinearWeightBuffers, &BufferRef); 2],
) -> Result<bool> {
    let LinearLayout {
        rows,
        in_dim: k,
        out_dim: n,
    } = layout;
    let compatible = |w: &MetalLinearWeightBuffers| match w {
        MetalLinearWeightBuffers::DenseBf16 { .. } => {
            bf16_x1(ex.na_gemm_bf16_nt_bn128.as_ref(), layout).is_some()
        }
        MetalLinearWeightBuffers::MicroScaled(_) => micro_gemm(rows, k),
        _ => false,
    };
    if !pair
        .iter()
        .all(|(w, _)| compatible(w) && ex.linear_weight_out_dim(w) == n)
    {
        return Ok(false);
    }
    for (w, out) in pair {
        ex.validate_linear_fallback_buffers(input, rows, k, w, out)?;
    }
    let mut prepared = LinearNaxInput::new(input, rows, k);
    let lhs = prepared.bf16_input(ex, enc)?;
    for (w, out) in pair {
        match w {
            MetalLinearWeightBuffers::DenseBf16 { rhs, .. } => {
                let pso = ex
                    .na_gemm_bf16_nt_bn128
                    .as_ref()
                    .ok_or_else(|| InferError::Metal("missing bf16 x1 pipeline".into()))?;
                ex.dispatch_dense_bf16_gemm_x1(enc, pso, lhs, rhs, out, rows, n, k)?;
            }
            MetalLinearWeightBuffers::MicroScaled(w) => {
                ex.encode_micro_gemm_bf16(enc, lhs, out, rows, k, w)?;
            }
            _ => return Err(InferError::Dimension("unexpected gate/up storage".into())),
        }
    }
    #[cfg(test)]
    ops::shadow::visit_rows("qwen_pair", rows);
    Ok(true)
}

pub(in crate::metal_backend) fn micro_gemm(rows: usize, k: usize) -> bool {
    #[cfg(test)]
    ops::shadow::visit_rows("qwen_micro", rows);
    rows >= 16 && k.is_multiple_of(64)
}

// NOTE: Never turn an ordinary x2 GEMM into a rounded x1 product. Only
// share the rounded input across adjacent products already using x1.
pub(in crate::metal_backend) fn bf16_x1<T>(
    pipeline: Option<&T>,
    layout: LinearLayout,
) -> Option<&T> {
    #[cfg(test)]
    ops::shadow::visit_rows("qwen_bf16", layout.rows);
    pipeline.filter(|_| matmul::uses_dense_bf16_gemm_x1(layout.rows, layout.in_dim, layout.out_dim))
}

#[test]
fn qwen_entry_priorities_without_device() -> Result<()> {
    for rows in [
        1, 2, 8, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049,
    ] {
        let layout = LinearLayout::rhs_t(rows, 512, 64);
        assert_eq!(dense(layout, Some(false)), Dense::Scalar);
        assert_eq!(Entry::Resident { suffix: None }.selection_rows(rows), rows);
        for suffix in [0, 32] {
            assert_eq!(
                Entry::Resident {
                    suffix: Some(suffix)
                }
                .selection_rows(rows),
                1
            );
        }
        for bits in [2, 3, 4, 5, 6, 8] {
            let kernel = standalone(
                layout,
                AffinePrecision {
                    bits,
                    group_size: 64,
                },
            );
            assert!(matches!(
                kernel,
                Kernel::Qmm2
                    | Kernel::FastQmvU2
                    | Kernel::FastQmvU3
                    | Kernel::FastQmvU4
                    | Kernel::FastQmvU5
                    | Kernel::FastQmvU6
                    | Kernel::QmmBatchedU6
                    | Kernel::FastQmvU8
                    | Kernel::Fallback
            ));
            if kernel == Kernel::Qmm2 {
                assert_eq!(rows, 2);
            }
        }
    }
    // Owned and resident entries can take QMV-T, skinny, a single-output
    // kernel or an align64 variant on these same shapes.
    for (m, k, n, bits, group_size, expected) in [
        (2, 2048, 4096, 3, 64, Kernel::Qmm2),
        (2, 2048, 4096, 8, 128, Kernel::Qmm2),
        (5, 2048, 4096, 4, 64, Kernel::FastQmvU4),
        (8, 2048, 4096, 4, 64, Kernel::FastQmvU4),
        (256, 2048, 512, 8, 128, Kernel::FastQmvU8),
        (256, 320, 10240, 8, 64, Kernel::Fallback),
        (256, 2048, 1, 8, 64, Kernel::Fallback),
    ] {
        let layout = LinearLayout::rhs_t(m, k, n);
        let precision = AffinePrecision { bits, group_size };
        assert_eq!(
            standalone(layout, precision),
            expected,
            "{layout:?} {precision:?}"
        );
    }
    let dims = |n, k| -> Result<_> { Ok(vector_dims!("fast u8", n, k, 64, 8)) };
    assert!(
        matches!(dims(usize::MAX, usize::MAX), Err(InferError::Metal(message))
        if message == format!("fast u8 out_dim hors plage uint32: {}", usize::MAX))
    );
    assert_eq!(dims(64, 512)?, [64, 512, 64, 8]);
    Ok(())
}

#[cfg(test)]
mod golden;
