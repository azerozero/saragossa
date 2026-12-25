//! Row projections whose bf16 fallback must use the decode reduction order.

use crate::metal_backend::eligibility::{LinearLayout, LinearPolicy};
use crate::metal_backend::{LinearNaxInput, MetalExecutor, MetalLinearWeightBuffers};
use crate::runtime_flags::TiledPrecision;
use crate::{InferError, Result};
use metal::{BufferRef, ComputeCommandEncoderRef};

#[derive(Clone, Copy, Debug)]
pub(crate) struct ProjectionRows {
    active: usize,
    capacity: usize,
    policy: LinearPolicy,
}

impl ProjectionRows {
    pub(crate) fn new(
        active: usize,
        capacity: usize,
        precision: Option<TiledPrecision>,
    ) -> Result<Self> {
        if active == 0 || active > capacity {
            return Err(InferError::Shape(format!(
                "linear: {active} rows for a capacity of {capacity}"
            )));
        }
        Ok(Self {
            active,
            capacity,
            policy: LinearPolicy::tiled(precision.filter(|_| active > 1)),
        })
    }

    /// The caller places the dependency barrier. A failed encode propagates
    /// immediately. Only an untouched, declined input may use the fallback.
    pub(crate) fn encode(
        self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        x: &BufferRef,
        k: usize,
        weight: &MetalLinearWeightBuffers,
        y: &BufferRef,
    ) -> Result<()> {
        #[cfg(test)]
        super::shadow::visit("linear");
        let layout = LinearLayout::rhs_t(self.active, k, executor.linear_weight_out_dim(weight));
        executor.validate_linear_fallback_buffers(x, layout.rows, k, weight, y)?;
        if matches!(self.policy, LinearPolicy::Fast | LinearPolicy::Precise) {
            // NOTE: A scratch role can hold a different activation at the next
            // projection. Never retain a conversion across these boundaries.
            let mut input = LinearNaxInput::with_row_capacity(x, layout.rows, k, self.capacity);
            if executor.encode_linear_with_policy(encoder, &mut input, weight, y, self.policy)? {
                return Ok(());
            }
        }
        match weight {
            MetalLinearWeightBuffers::DenseBf16 { rhs, .. } => {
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
        assert!(ProjectionRows::new(active, 33, None).is_err());
    }
    for active in [1, 2, 8, 31, 32, 33] {
        for precision in [
            None,
            Some(TiledPrecision::Fast),
            Some(TiledPrecision::Precise),
        ] {
            let plan = ProjectionRows::new(active, 33, precision)?;
            assert_eq!((plan.active, plan.capacity), (active, 33));
            let expected = match (active, precision) {
                (1, _) | (_, None) => LinearPolicy::Exact,
                (_, Some(TiledPrecision::Fast)) => LinearPolicy::Fast,
                (_, Some(TiledPrecision::Precise)) => LinearPolicy::Precise,
            };
            assert_eq!(plan.policy, expected);
        }
    }
    Ok(())
}
