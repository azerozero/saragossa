//! Qwen's affine SwiGLU route. The model supplies the phase and the
//! residual. A one-row prefill may still use the cooperative encoder.
use super::ExpertShape;
use crate::metal_backend::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::metal_backend) enum Phase {
    Owned,
    Prefill { cooperative: bool },
    Decode { overlap: bool },
    Verify { level: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::metal_backend) enum Route {
    Gather,
    Overlap,
    Cooperative,
    Verify(u8),
}

pub(in crate::metal_backend) struct Plan {
    pub(in crate::metal_backend) route: Route,
    pub(in crate::metal_backend) slots: usize,
}

impl Plan {
    pub(in crate::metal_backend) fn new(
        phase: Phase,
        rows: usize,
        dimensions: [usize; 4],
        residual: bool,
    ) -> Result<Self> {
        let shape = ExpertShape::new(rows, dimensions)?;
        // NOTE: Neither a residual nor a 2-row shape grants Flash-Next's
        // QMM2 shared fusion. The caller retains the original slot order.
        let route = match phase {
            Phase::Owned | Phase::Decode { .. } if rows != 1 => {
                return Err(InferError::Shape("single-row MoE expected".into()))
            }
            Phase::Decode { overlap: true } => Route::Overlap,
            Phase::Prefill { cooperative: true } => Route::Cooperative,
            Phase::Verify { .. } if !residual => {
                return Err(InferError::Shape("missing verification residual".into()))
            }
            Phase::Verify { level } if rows > 1 && level != 0 => Route::Verify(level),
            _ => Route::Gather,
        };
        for (count, width) in [
            (rows, shape.latent),
            (shape.slots, shape.inter),
            (shape.slots, shape.latent),
        ] {
            checked_u32(
                checked_len(count, width, "Qwen expert elements")?,
                "Qwen expert elements",
            )?;
        }
        #[cfg(test)]
        ops::shadow::visit_rows("qwen_moe", rows);
        Ok(Self {
            route,
            slots: shape.slots,
        })
    }

    pub(in crate::metal_backend) fn resolved(
        phase: Phase,
        rows: usize,
        weights: &MetalMoeSharedWeights,
        top_k: usize,
        residual: bool,
    ) -> Result<Self> {
        let gate = &weights.stacked.gate;
        Self::new(
            phase,
            rows,
            [gate.experts, top_k, gate.in_dim, gate.out_dim],
            residual,
        )
    }
}

impl MetalExecutor {
    pub(in crate::metal_backend) fn qwen_cooperative(
        &self,
        rows: usize,
        weights: &MetalMoeSharedWeights,
        top_k: usize,
        residual: bool,
    ) -> Result<bool> {
        let cooperative = moe_coop_enabled() && weights.coop_compatible();
        if !self.qwen_ops.moe {
            return Ok(cooperative);
        }
        let plan = Plan::resolved(
            Phase::Prefill { cooperative },
            rows,
            weights,
            top_k,
            residual,
        )?;
        Ok(plan.route == Route::Cooperative)
    }
}

#[test]
fn qwen_moe_keeps_phase_and_residual() -> Result<()> {
    let dims = [256, 8, 2048, 512];
    for rows in [
        1, 2, 8, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049,
    ] {
        for cooperative in [true, false] {
            let plan = Plan::new(Phase::Prefill { cooperative }, rows, dims, true)?;
            assert_eq!(plan.slots, rows * 8);
            assert_eq!(plan.route == Route::Cooperative, cooperative);
        }
        for level in 0..=2 {
            let phase = Phase::Verify { level };
            let plan = Plan::new(phase, rows, dims, true)?;
            assert_eq!(
                plan.route,
                if rows == 1 || level == 0 {
                    Route::Gather
                } else {
                    Route::Verify(level)
                }
            );
            assert!(Plan::new(phase, rows, dims, false).is_err());
        }
    }
    assert!(Plan::new(Phase::Owned, 2, dims, false).is_err());
    assert!(Plan::new(Phase::Owned, 1, [4, 8, 2048, 512], false).is_err());
    assert!(Plan::new(
        Phase::Prefill { cooperative: false },
        usize::MAX,
        dims,
        true
    )
    .is_err());
    Ok(())
}
