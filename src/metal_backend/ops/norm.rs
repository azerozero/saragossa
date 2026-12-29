//! Norms of projected rows. The caller supplies the original pipeline and
//! owns the unrounded history, including the final copy after a ring write.

mod heads;
pub(in crate::metal_backend) use heads::Heads;
pub(in crate::metal_backend) mod rms;

use crate::metal_backend::attention::require_rows;
use crate::metal_backend::byte_helpers::{set_f32_bytes, set_u32_bytes};
use crate::metal_backend::dimensions::checked_len;
use crate::metal_backend::{check_kv_ring, dispatch_row_groups, RowRmsNorm};
use crate::{InferError, Result};
use metal::{BufferRef, ComputeCommandEncoderRef, ComputePipelineState};

pub(crate) enum ProjectionNorm {
    /// Multiply by the prepared per-head gain and ln(min(position+1, W))
    /// before the bf16 rounding point.
    Query {
        heads: usize,
        position: usize,
        window: usize,
    },
    /// Keep adjacent B and C banks in f32 until the recurrent rotation.
    Factors { rank: usize, offset: usize },
}

fn row_scales(position: usize, rows: usize, window: usize) -> Result<Vec<f32>> {
    let end = position
        .checked_add(rows)
        .filter(|&end| u32::try_from(end).is_ok());
    let Some(end) = end.filter(|_| window > 0 && (1..=1024).contains(&rows)) else {
        return Err(InferError::Shape("invalid query scale range".into()));
    };
    Ok((position..end)
        .map(|p| ((p + 1).min(window) as f32).ln())
        .collect())
}

impl ProjectionNorm {
    pub(crate) fn encode(
        self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        shape: [usize; 3],
        buffers: [&BufferRef; 4],
        eps: f32,
    ) -> Result<()> {
        #[cfg(test)]
        super::shadow::visit("norm");
        let scales;
        let norm = match self {
            Self::Query {
                heads,
                position,
                window,
            } => {
                scales = row_scales(position, shape[0], window)?;
                RowRmsNorm::ScaledBf16 {
                    heads,
                    row_scale: &scales,
                }
            }
            Self::Factors { rank, offset } => RowRmsNorm::Paired { rank, offset },
        };
        norm.encode(encoder, pipeline, shape, buffers, eps)
    }
}

/// Shifted low-rank K/V. Never feed the rounded ring back as the raw row.
pub(crate) struct ShiftedKv {
    pub(crate) dims: [u32; 4],
    pub(crate) factors: [u32; 4],
    pub(crate) shift: [u32; 2],
}

impl ShiftedKv {
    fn check_stride(&self, stride: usize) -> Result<usize> {
        let [heads, rank, dim, _] = self.dims.map(|v| v as usize);
        let a = checked_len(heads, rank, "KV left factors")?;
        let b = checked_len(rank, dim, "KV right factors")?;
        let fits = |(offset, len): (u32, usize)| len <= stride.saturating_sub(offset as usize);
        if rank == 0
            || !self.factors.into_iter().zip([a, b, a, b]).all(fits)
            || !self.shift.into_iter().zip([heads; 2]).all(fits)
        {
            return Err(InferError::Shape("KV factors outside projection".into()));
        }
        checked_len(2, checked_len(heads, dim, "KV row")?, "raw KV")
    }

    pub(crate) fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        [proj, gain, prev, keys, values, last]: [&BufferRef; 6],
        rows: [usize; 4],
        eps: f32,
    ) -> Result<()> {
        let (heads, dim) = (self.dims[0] as usize, self.dims[2] as usize);
        let layout = check_kv_ring([heads, dim], rows, [gain, keys, values])?;
        let raw = self.check_stride(rows[3])?;
        require_rows::<f32>(proj, rows[0], rows[3], "KV projection")?;
        require_rows::<f32>(prev, 1, raw, "KV previous row")?;
        require_rows::<f32>(last, 1, raw, "KV last row")?;
        #[cfg(test)]
        super::shadow::visit("kv_ring");
        for (i, buffer) in [proj, gain, prev, keys, values].into_iter().enumerate() {
            encoder.set_buffer(i as u64, Some(buffer), 0);
        }
        set_u32_bytes(encoder, 5, &self.dims, "KV dimensions")?;
        set_u32_bytes(encoder, 6, &self.factors, "KV factors")?;
        set_u32_bytes(encoder, 7, &self.shift, "KV shift")?;
        set_f32_bytes(encoder, 8, &[eps], "KV epsilon")?;
        set_u32_bytes(encoder, 9, &layout, "KV ring")?;
        encoder.set_buffer(10, Some(last), 0);
        dispatch_row_groups(encoder, (heads, 2 * rows[0]), dim);
        Ok(())
    }
}

#[test]
fn norm_positions_and_factor_offsets_are_bounded() -> Result<()> {
    assert_eq!(row_scales(0, 3, 2)?, [0.0, 2.0_f32.ln(), 2.0_f32.ln()]);
    assert_eq!(row_scales(7, 2, 8)?, [8.0_f32.ln(); 2]);
    for (pos, rows) in [(0, 0), (0, 1025), (u32::MAX as usize, 1), (usize::MAX, 2)] {
        assert!(row_scales(pos, rows, 8).is_err());
    }
    let mut kv = ShiftedKv {
        dims: [1, 1, 2, 1],
        factors: [0, 1, 3, 4],
        shift: [6, 7],
    };
    assert_eq!(kv.check_stride(8)?, 4);
    assert!(kv.check_stride(7).is_err());
    kv.factors[3] = 7;
    assert!(kv.check_stride(8).is_err());
    Ok(())
}
