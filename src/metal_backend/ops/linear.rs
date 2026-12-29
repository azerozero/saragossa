//! Row projections with an explicit f32 reduction order and decode-order bf16.

use crate::metal_backend::observer::DispatchEncoder;
#[cfg(any(feature = "stt", feature = "diar"))]
pub(in crate::metal_backend) mod dense;
#[cfg(feature = "tts")]
pub(crate) mod predictor;
mod prefill;
pub(in crate::metal_backend) mod projection;

use crate::metal_backend::eligibility::LinearLayout;
use crate::metal_backend::{LinearNaxInput, MetalExecutor, MetalLinearWeightBuffers};
use crate::runtime_flags::TiledPrecision;
use crate::{InferError, Result};
use metal::BufferRef;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ProjectionRows {
    active: usize,
    capacity: usize,
    precision: Option<TiledPrecision>,
    continuous_f32: bool,
}

impl ProjectionRows {
    pub(crate) fn new(
        active: usize,
        capacity: usize,
        precision: Option<TiledPrecision>,
        continuous_f32: bool,
    ) -> Result<Self> {
        if active == 0 || active > capacity {
            return Err(InferError::Shape(format!(
                "linear: {active} rows for a capacity of {capacity}"
            )));
        }
        Ok(Self {
            active,
            capacity,
            precision: precision.filter(|_| active > 1),
            continuous_f32,
        })
    }

    /// The caller places the dependency barrier. A failed encode propagates
    /// immediately. Only an untouched, declined input may use the fallback.
    pub(crate) fn encode(
        self,
        executor: &MetalExecutor,
        encoder: impl DispatchEncoder,
        x: &BufferRef,
        k: usize,
        weight: &MetalLinearWeightBuffers,
        y: &BufferRef,
    ) -> Result<()> {
        #[cfg(test)]
        super::shadow::visit("linear");
        let layout = LinearLayout::rhs_t(self.active, k, executor.linear_weight_out_dim(weight));
        if self.precision.is_some() {
            // NOTE: A scratch role can hold a different activation at the next
            // projection. Never retain a conversion across these boundaries.
            let mut input = LinearNaxInput::with_row_capacity(x, layout.rows, k, self.capacity);
            if executor.encode_linear_by_quant_shape_with_precision(
                encoder,
                &mut input,
                weight,
                y,
                self.precision,
            )? {
                return Ok(());
            }
        }
        // NOTE: A singleton skips NAX but still needs a safe QMV input span.
        executor.validate_linear_fallback_buffers(x, layout.rows, k, weight, y)?;
        match weight {
            // Keep a single running sum per lane even for aligned rows.
            MetalLinearWeightBuffers::Dense { rhs, in_dim, .. }
                if self.continuous_f32 && *in_dim == k =>
            {
                executor.encode_resident_dense_fallback(
                    encoder,
                    x,
                    rhs,
                    y,
                    layout.rows,
                    layout.in_dim,
                    layout.out_dim,
                )?;
            }
            MetalLinearWeightBuffers::DenseBf16 { rhs, in_dim, .. } if *in_dim == k => {
                executor.encode_dense_qmv_rhs_bf16(
                    encoder,
                    x,
                    rhs,
                    y,
                    layout.rows,
                    layout.out_dim,
                    layout.in_dim,
                )?;
            }
            _ => {
                executor.encode_matmul_weight_buffers(
                    encoder,
                    x,
                    layout.rows,
                    k,
                    weight,
                    y,
                    true,
                )?;
            }
        }
        Ok(())
    }
}

#[test]
fn projection_rows_keep_capacity_and_singleton_policy() -> Result<()> {
    for active in [0, 34, usize::MAX] {
        assert!(ProjectionRows::new(active, 33, None, false).is_err());
    }
    for active in [1, 2, 8, 31, 32, 33] {
        for precision in [
            None,
            Some(TiledPrecision::Fast),
            Some(TiledPrecision::Precise),
        ] {
            for continuous_f32 in [false, true] {
                let plan = ProjectionRows::new(active, 33, precision, continuous_f32)?;
                assert_eq!((plan.active, plan.capacity), (active, 33));
                assert_eq!(plan.precision, if active == 1 { None } else { precision });
                assert_eq!(plan.continuous_f32, continuous_f32);
            }
        }
    }
    Ok(())
}
