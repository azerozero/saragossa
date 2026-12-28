//! Gemma heads stay in f32. Only Q/K have a prepared direct gain and
//! rotation. V may alias its input, including a copy of the unrotated K.
use crate::metal_backend::*;

#[derive(Clone, Copy)]
pub(in crate::metal_backend) struct Heads {
    dims: [u32; 3],
    width: usize,
}

impl Heads {
    pub(in crate::metal_backend) fn new(rows: usize, heads: usize, dim: usize) -> Result<Self> {
        let width = checked_len(heads, dim, "RMS head width")?;
        let elements = checked_len(rows, width, "RMS head view")?;
        if elements == 0 || u32::try_from(elements).is_err() {
            return Err(InferError::Dimension("invalid RMS head view".into()));
        }
        Ok(Self {
            dims: [rows as u32, heads as u32, dim as u32],
            width,
        })
    }

    fn check(&self, x: &BufferRef, out: &BufferRef) -> Result<()> {
        let rows = self.dims[0] as usize;
        attention::require_rows::<f32>(x, rows, self.width, "RMS head input")?;
        attention::require_rows::<f32>(out, rows, self.width, "RMS head output")
    }

    pub(in crate::metal_backend) fn rotary_dims(
        self,
        [x, gain, out]: [&BufferRef; 3],
        pairs_width: usize,
    ) -> Result<[u32; 4]> {
        self.check(x, out)?;
        let [rows, heads, dim] = self.dims;
        attention::require_rows::<f32>(gain, 1, dim as usize, "direct RMS gain")?;
        #[cfg(test)]
        ops::shadow::visit_rows("gemma_rotary", rows as usize);
        Ok([rows, heads, dim, checked_u32(pairs_width, "rope dims")?])
    }

    pub(in crate::metal_backend) fn value(
        self,
        ex: &MetalExecutor,
        enc: &ComputeCommandEncoderRef,
        x: &BufferRef,
        out: &BufferRef,
        eps: f32,
    ) -> Result<()> {
        self.check(x, out)?;
        let [rows, heads, _] = self.dims;
        enc.set_compute_pipeline_state(&ex.rms_norm_heads_no_scale_f32);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(out), 0);
        set_u32_bytes(enc, 2, &self.dims, "value_norm_dims")?;
        set_f32_bytes(enc, 3, &[eps], "value_norm_eps")?;
        dispatch_row_groups(enc, (heads as usize, rows as usize), 256);
        #[cfg(test)]
        ops::shadow::visit_rows("gemma_value", rows as usize);
        Ok(())
    }
}

#[test]
fn gemma_head_views_bound_the_shader_indices() -> Result<()> {
    for (heads, dim) in [(16, 256), (8, 256), (16, 512), (2, 512)] {
        let plan = Heads::new(4100, heads, dim)?;
        assert_eq!(plan.dims, [4100, heads as u32, dim as u32]);
        assert_eq!(plan.width, heads * dim);
    }
    for (rows, heads, dim) in [
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0),
        (1 << 24, 2, 256),
        (1, usize::MAX, 2),
    ] {
        assert!(Heads::new(rows, heads, dim).is_err());
    }
    Ok(())
}
