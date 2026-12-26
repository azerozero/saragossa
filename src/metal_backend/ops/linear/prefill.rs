//! Resident projection policies. HC owns split-K partials, QSA and PLE share
//! one unchanged input, and DeltaNet can retain its conversion for B+A.

use super::*;
use crate::metal_backend::eligibility::LinearPolicy;
use crate::runtime_flags::DnU8Gemm;

impl ProjectionRows {
    pub(crate) fn prefill(active: usize, capacity: usize, fast: bool) -> Result<Self> {
        let precision =
            (LinearPolicy::projection(fast) == LinearPolicy::Fast).then_some(TiledPrecision::Fast);
        Self::new(active, capacity, precision, false)
    }

    /// One product with no shared conversion. In particular, split beta/gate
    /// stays on the resident selector even during FAST prefill.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit resident buffers and affine policy"
    )]
    pub(crate) fn encode_resident(
        self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
        k: usize,
        prefer_fast_affine: bool,
    ) -> Result<()> {
        executor.validate_linear_fallback_buffers(input, self.active, k, weight, output)?;
        #[cfg(test)]
        super::super::shadow::visit_rows("resident", self.active);
        executor.encode_matmul_weight_buffers(
            encoder,
            input,
            self.active,
            k,
            weight,
            output,
            prefer_fast_affine,
        )?;
        Ok(())
    }

    /// Check every view before encoding even the first conversion. The
    /// resident selector has its own affine priority and offset fallback.
    pub(crate) fn encode_group<'a>(
        self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        k: usize,
        projections: impl Iterator<Item = (&'a MetalLinearWeightBuffers, &'a BufferRef)> + Clone,
    ) -> Result<()> {
        for (weight, output) in projections.clone() {
            executor.validate_linear_fallback_buffers(input, self.active, k, weight, output)?;
        }
        #[cfg(test)]
        super::super::shadow::visit_rows("resident_group", self.active);
        if self.precision.is_some() {
            executor.encode_shared_input_projections(encoder, input, self.active, k, projections)
        } else {
            for (weight, output) in projections {
                executor.encode_matmul_weight_buffers(
                    encoder,
                    input,
                    self.active,
                    k,
                    weight,
                    output,
                    true,
                )?;
            }
            Ok(())
        }
    }

    /// A refusal leaves the encoder and the prepared input untouched. HC
    /// needs its own split-K or injection kernel after such a refusal.
    pub(crate) fn try_prepared(
        self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        prepared: &mut LinearNaxInput<'_>,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
    ) -> Result<bool> {
        let (input, [rows, k]) = prepared.source();
        if rows != self.active {
            return Err(InferError::Shape("projection row count mismatch".into()));
        }
        executor.validate_linear_fallback_buffers(input, rows, k, weight, output)?;
        #[cfg(test)]
        super::super::shadow::visit_rows("prepared", self.active);
        executor.encode_linear_by_quant_shape_with_precision(
            encoder,
            prepared,
            weight,
            output,
            self.precision,
        )
    }

    /// Keep the optional u8 schedule local to eligible DeltaNet products.
    /// The ordinary fallback does not prefer the fast affine decode kernel.
    pub(in crate::metal_backend) fn encode_delta(
        self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        prepared: &mut LinearNaxInput<'_>,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
        mode: Option<DnU8Gemm>,
    ) -> Result<()> {
        if prepared.source().1[0] != self.active {
            return Err(InferError::Shape("projection row count mismatch".into()));
        }
        #[cfg(test)]
        super::super::shadow::visit_rows("delta_projection", self.active);
        if self.precision.is_some() && mode.is_some() {
            return executor.encode_dn_projection(encoder, prepared, weight, output, mode);
        }
        if !self.try_prepared(executor, encoder, prepared, weight, output)? {
            let (input, [rows, k]) = prepared.source();
            executor
                .encode_matmul_weight_buffers(encoder, input, rows, k, weight, output, false)?;
        }
        Ok(())
    }
}

#[test]
fn prefill_policy_respects_strict_verification() -> Result<()> {
    use crate::metal_backend::{install_verify_greedy_scope, with_verify_strict_override};
    assert!(ProjectionRows::prefill(1, 8, true)?.precision.is_none());
    assert!(ProjectionRows::prefill(9, 8, true).is_err());
    let _scope = install_verify_greedy_scope(true);
    for strict in [false, true] {
        with_verify_strict_override(strict, || -> Result<()> {
            for fast in [false, true] {
                let plan = ProjectionRows::prefill(32, 2048, fast)?;
                assert_eq!(plan.precision.is_some(), fast && !strict);
            }
            Ok(())
        })?;
    }
    Ok(())
}
