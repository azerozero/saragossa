//! The gain is prepared at load time. Preserve the reduction of each
//! solo prologue and the fused residual's second output.
use crate::metal_backend::*;

#[derive(Clone, Copy)]
pub(in crate::metal_backend) enum Rms<'a> {
    Rows {
        offsets: [u64; 2],
        stride: usize,
    },
    Simd {
        u3: bool,
    },
    Add {
        right: &'a BufferRef,
        sum: &'a BufferRef,
    },
}

fn span(rows: usize, dim: usize, stride: usize, offset: u64) -> Result<u64> {
    rows.checked_sub(1)
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| n.checked_add(dim))
        .filter(|_| dim > 0 && stride >= dim && offset.is_multiple_of(4))
        .and_then(|n| u32::try_from(n).ok())
        .and_then(|n| offset.checked_add(4 * u64::from(n)))
        .ok_or_else(|| InferError::Dimension("invalid RMS view".into()))
}

impl Rms<'_> {
    pub(in crate::metal_backend) fn encode(
        self,
        ex: &MetalExecutor,
        enc: impl DispatchEncoder,
        [x, gain, out]: [&BufferRef; 3],
        [rows, dim]: [usize; 2],
        eps: f32,
    ) -> Result<()> {
        let ([src, dst], stride) = match self {
            Self::Rows { offsets, stride } => (offsets, stride),
            _ => ([0, 0], dim),
        };
        let len = span(rows, dim, dim, 0)?;
        if x.length() < span(rows, dim, dim, src)?
            || gain.length() < span(1, dim, dim, 0)?
            || out.length() < span(rows, dim, stride, dst)?
            || matches!(self, Self::Add{right,sum} if right.length()<len || sum.length()<len)
        {
            let message = if ex.gemma_ops.norm {
                "short Gemma RMS view"
            } else {
                "short Qwen RMS view"
            };
            return Err(InferError::Dimension(message.into()));
        }
        let stride = checked_u32(stride, "RMS stride")?;
        let (pso, name, threads) = match self {
            Self::Rows { .. } => (&ex.rms_norm_rows_f32, "rms_norm_rows_f32", 256),
            Self::Simd { u3: false } => (&ex.rms_norm_simd_rows_f32, "rms_norm_simd_rows_f32", 32),
            Self::Simd { u3: true } => (
                &ex.rms_norm_simd_u3_rows_f32,
                "rms_norm_simd_u3_rows_f32",
                32,
            ),
            Self::Add { .. } => (&ex.add_rms_norm_rows_f32, "add_rms_norm_rows_f32", 256),
        };
        enc.bind_pipeline(pso)?;
        enc.set_buffer(0, Some(x), src);
        let at = if let Self::Add { right, sum } = self {
            enc.set_buffer(1, Some(right), 0);
            enc.set_buffer(2, Some(gain), 0);
            enc.set_buffer(3, Some(sum), 0);
            enc.set_buffer(4, Some(out), 0);
            5
        } else {
            enc.set_buffer(1, Some(gain), 0);
            enc.set_buffer(2, Some(out), dst);
            3
        };
        set_u32_bytes(&enc, at, &[checked_u32(dim, "RMS dim")?], "RMS dim")?;
        set_f32_bytes(&enc, at + 1, &[eps], "RMS epsilon")?;
        if matches!(self, Self::Rows { .. }) {
            set_u32_bytes(&enc, 5, &[stride], "RMS stride")?;
        }
        enc.observe(|| trace_dispatch_path(name, rows, dim, 0));
        enc.profile_dispatch();
        enc.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "RMS rows")?, 1, 1),
            MTLSize::new(threads, 1, 1),
        );
        if matches!(self, Self::Add { .. }) {
            post_dispatch_barrier(&enc);
        } else {
            post_dispatch_barrier_buffer(&enc, out);
        }
        #[cfg(test)]
        ops::shadow::visit_rows(
            if ex.gemma_ops.norm {
                "gemma_norm"
            } else {
                "qwen_norm"
            },
            rows,
        );
        Ok(())
    }
}

#[test]
fn qwen_rms_checks_the_last_valid_element() -> Result<()> {
    assert_eq!(span(2, 128, 256, 16)?, 1552);
    for args in [
        (0, 1, 1, 0),
        (1, 0, 1, 0),
        (2, 9, 8, 0),
        (2, 1, 1, 2),
        (2, 1, usize::MAX, 0),
        (1, 8, 8, u64::MAX - 3),
    ] {
        assert!(span(args.0, args.1, args.2, args.3).is_err());
    }
    Ok(())
}
