//! A preconverted GEMM and a decode QMV have different layouts, even at M=1.
//! The caller owns the conversion and applies bias at its original offset.
use crate::metal_backend::eligibility::LinearLayout;
use crate::metal_backend::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::metal_backend) enum DenseKernel {
    Gemm,
    GemmNa,
    Qmv,
    QmvBf16,
}

use DenseKernel::*;

impl DenseKernel {
    pub(in crate::metal_backend) fn gemm(na: bool) -> Self {
        if na {
            GemmNa
        } else {
            Gemm
        }
    }

    pub(in crate::metal_backend) fn qmv(enabled: bool, row_bf16: bool) -> Self {
        if enabled && row_bf16 {
            QmvBf16
        } else {
            Qmv
        }
    }

    fn validate(self, layout: LinearLayout, offset: u64, lengths: [u64; 3]) -> Result<()> {
        let LinearLayout {
            rows: m,
            in_dim: k,
            out_dim: n,
        } = layout;
        let [lhs, rhs, out] = lengths;
        let cells = checked_len(m, n, "dense output")?;
        let bytes = |count, bf16| {
            if bf16 {
                byte_len::<u16>(count)
            } else {
                byte_len::<f32>(count)
            }
        };
        let gemm = matches!(self, Gemm | GemmNa);
        if m == 0
            || n == 0
            || k == 0
            || (gemm && offset != 0)
            || (!gemm && m != 1)
            || !offset.is_multiple_of(4)
            || lhs < bytes(checked_len(m, k, "dense input")?, self == GemmNa)?
            || rhs
                < bytes(
                    checked_len(n, k, "dense weight")?,
                    matches!(self, GemmNa | QmvBf16),
                )?
            || out.saturating_sub(offset) < byte_len::<f32>(cells)?
        {
            return Err(InferError::Dimension(
                "invalid dense projection span".into(),
            ));
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "checked input, weight and output views plus layout"
    )]
    pub(in crate::metal_backend) fn encode(
        self,
        ex: &MetalExecutor,
        enc: &ComputeCommandEncoderRef,
        layout: LinearLayout,
        lhs: &BufferRef,
        rhs: &BufferRef,
        out: &BufferRef,
        offset: u64,
    ) -> Result<()> {
        self.validate(layout, offset, [lhs.length(), rhs.length(), out.length()])?;
        #[cfg(test)]
        ops::shadow::visit_rows("shared_whisper", layout.rows);
        let LinearLayout {
            rows: m,
            in_dim: k,
            out_dim: n,
        } = layout;
        match self {
            Gemm => ex.encode_dense_gemm(enc, lhs, rhs, out, m, n, k),
            GemmNa => ex.encode_na_gemm(enc, lhs, rhs, out, m, n, k),
            Qmv => ex.encode_dense_qmv(enc, lhs, rhs, out, offset, m, n, k),
            QmvBf16 => ex.encode_dense_qmv_rhs_bf16_at(enc, lhs, rhs, out, offset, m, n, k),
        }
    }
}

#[test]
fn whisper_dense_golden_without_device() -> Result<()> {
    // Historical table: a missing row-major bf16 weight falls back to f32.
    // The encoder never falls back from an already prepared NA activation.
    for (enabled, present, expected) in [
        (false, false, Qmv),
        (false, true, Qmv),
        (true, false, Qmv),
        (true, true, QmvBf16),
    ] {
        assert_eq!(DenseKernel::qmv(enabled, present), expected);
    }
    for m in [
        1, 2, 8, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049,
    ] {
        let shape = LinearLayout::rhs_t(m, 64, 128);
        for (na, expected, size) in [(false, Gemm, 4), (true, GemmNa, 2)] {
            assert_eq!(DenseKernel::gemm(na), expected);
            let lens = [m as u64 * 64 * size, 128 * 64 * size, m as u64 * 128 * 4];
            expected.validate(shape, 0, lens)?;
            for i in 0..3 {
                let mut short = lens;
                short[i] -= 1;
                assert!(expected.validate(shape, 0, short).is_err());
            }
            assert!(expected.validate(shape, 4, [u64::MAX; 3]).is_err());
        }
    }
    for kernel in [Qmv, QmvBf16] {
        let shape = LinearLayout::rhs_t(1, 64, 128);
        kernel.validate(shape, 512, [256, 32768, 1024])?;
        for offset in [2, 516, u64::MAX - 3] {
            assert!(kernel.validate(shape, offset, [256, 32768, 1024]).is_err());
        }
        assert!(kernel
            .validate(LinearLayout::rhs_t(2, 64, 128), 0, [u64::MAX; 3])
            .is_err());
    }
    assert!(Gemm
        .validate(LinearLayout::rhs_t(usize::MAX, 64, 128), 0, [u64::MAX; 3])
        .is_err());
    Ok(())
}
