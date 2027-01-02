//! Opt-in resident linear dispatch by quantization and shape.
//!
//! The caller owns the numerical policy: declining a GEMM encodes nothing,
//! so a specialized exact fallback can keep its kernels and reduction order.

use super::matmul_encode::TILED_U8_LHS;
use super::matmul_select::AffineMatmulKernel;
use super::matmul_u8::{U8TiledPlan, U8TiledWeight};
use super::*;
use crate::runtime_flags::TiledPrecision;

const DENSE_RHS: &str = "linear_nax_rhs_bf16";

#[cfg(test)]
thread_local! {
    static LINEAR_NAX_PRECISE: Cell<usize> = const { Cell::new(0) };
    static LINEAR_NAX_DISPATCHES: Cell<usize> = const { Cell::new(0) };
    static LINEAR_NAX_LHS_CONVERSIONS: Cell<usize> = const { Cell::new(0) };
}

/// Kernels only see the active rows. A resident arena can reserve scratch for
/// its full capacity so every shorter prefill uses the same cache entries.
#[derive(Clone, Copy)]
pub(super) struct LinearNaxRows {
    pub(super) active: usize,
    capacity: usize,
}

impl LinearNaxRows {
    fn new(active: usize, capacity: usize) -> Self {
        Self {
            active,
            capacity: capacity.max(active),
        }
    }

    fn lhs_len(self, in_dim: usize) -> Result<usize> {
        checked_len(self.capacity, in_dim, "linear NAX lhs scratch")
    }

    pub(super) fn partials_len(self, out_dim: usize, split_k: usize) -> Result<usize> {
        let count = checked_len(self.capacity, out_dim, "u8 output scratch")?;
        checked_len(count, split_k, "u8 partials")
    }
}

impl From<usize> for LinearNaxRows {
    fn from(rows: usize) -> Self {
        Self::new(rows, rows)
    }
}

/// One unchanged f32 input, prepared lazily for consecutive linear projections.
/// Keep this local to an encoding site: the scratch allocation is shared with
/// later matmuls and must not be reused after another input has overwritten it.
pub(crate) struct LinearNaxInput<'a> {
    input: &'a BufferRef,
    rows: LinearNaxRows,
    in_dim: usize,
    bf16: Option<Buffer>,
    hc_normed: bool,
}

impl<'a> LinearNaxInput<'a> {
    pub(super) fn source(&self) -> (&'a BufferRef, [usize; 2]) {
        (self.input, [self.rows.active, self.in_dim])
    }

    pub(crate) fn new(input: &'a BufferRef, rows: usize, in_dim: usize) -> Self {
        Self::with_row_capacity(input, rows, in_dim, rows)
    }

    pub(crate) fn with_row_capacity(
        input: &'a BufferRef,
        rows: usize,
        in_dim: usize,
        capacity: usize,
    ) -> Self {
        Self {
            input,
            rows: LinearNaxRows::new(rows, capacity),
            in_dim,
            bf16: None,
            hc_normed: false,
        }
    }

    /// Only HC down consumes u8 weights from this input. The dense injection
    /// shares its bf16 mirror, falling back to lazy conversion if undersized.
    pub(crate) fn for_hc(
        input: &'a BufferRef,
        rows: usize,
        in_dim: usize,
        mirror: Option<&Buffer>,
    ) -> Self {
        let mut prepared = Self::with_mirror(input, rows, in_dim, mirror);
        prepared.hc_normed = true;
        prepared
    }

    /// The producer has already rounded these exact rows. Keep this view
    /// local to the consumer group, independent of the HC down tile policy.
    pub(crate) fn with_mirror(
        input: &'a BufferRef,
        rows: usize,
        in_dim: usize,
        mirror: Option<&Buffer>,
    ) -> Self {
        let mut prepared = Self::new(input, rows, in_dim);
        if let Some(mirror) = mirror {
            if rows
                .checked_mul(in_dim)
                .and_then(|n| n.checked_mul(2))
                .is_some_and(|bytes| bytes as u64 <= mirror.length())
            {
                prepared.bf16 = Some(mirror.clone());
            }
        }
        prepared
    }

    /// The router, routed gate/up and shared expert all read the same token rows.
    pub(super) fn bf16_input(
        &mut self,
        executor: &MetalExecutor,
        encoder: impl DispatchEncoder,
    ) -> Result<&Buffer> {
        let lhs = match &mut self.bf16 {
            Some(lhs) => lhs,
            slot @ None => {
                let lhs =
                    executor.private_bf16_buffer(self.rows.lhs_len(self.in_dim)?, TILED_U8_LHS)?;
                let len = checked_len(self.rows.active, self.in_dim, "linear NAX lhs")?;
                executor.encode_f32_to_bf16(encoder, self.input, &lhs, len)?;
                #[cfg(test)]
                LINEAR_NAX_LHS_CONVERSIONS.with(|count| count.set(count.get() + 1));
                slot.insert(lhs)
            }
        };
        Ok(lhs)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LinearNaxKind {
    U8Gs64,
    U8Tiled(U8TiledPlan),
    Bf16,
    F32,
}

/// Only FAST products consume a resident mirror. A missing or short
/// mirror must retain both the scratch budget and the original conversion.
fn fast_rhs_mirror(weight: &MetalLinearWeightBuffers) -> Option<&Buffer> {
    let MetalLinearWeightBuffers::Dense {
        rhs_bf16: Some(rhs),
        in_dim,
        out_dim,
        ..
    } = weight
    else {
        return None;
    };
    (crate::runtime_flags::qwen4_prefill_no_cast()
        && in_dim.checked_mul(*out_dim)?.checked_mul(2)? as u64 <= rhs.length())
    .then_some(rhs)
}

fn linear_nax_shape(policy: LinearPolicy, layout: LinearLayout, kind: LinearNaxKind) -> bool {
    let LinearLayout {
        rows,
        in_dim: input,
        out_dim: output,
    } = layout;
    // NOTE: K=320 is legal: the u8 loader consumes complete 64-column groups,
    // not 512-column qmv blocks. M tails are masked; keep N tiles whole for u8.
    (policy == LinearPolicy::Fast
        || (policy == LinearPolicy::Precise && kind == LinearNaxKind::Bf16))
        && rows >= 32
        && input > 0
        && input.is_multiple_of(64)
        && output > 0
        && (kind != LinearNaxKind::U8Gs64 || output.is_multiple_of(64))
        && [rows, input, output]
            .into_iter()
            .all(|n| n <= i32::MAX as usize)
        && [(rows, input), (rows, output), (input, output)]
            .into_iter()
            .all(|(a, b)| a.checked_mul(b).is_some_and(|n| n <= u32::MAX as usize))
}

impl MetalExecutor {
    /// DeltaNet's row input/output projections also serve exact verification.
    /// Only the explicit prefill scope opens the shared quant/shape dispatcher;
    /// a declined projection uses precisely the previous resident selector.
    #[expect(
        clippy::too_many_arguments,
        reason = "resident projection buffers and dimensions"
    )]
    pub(super) fn encode_prefill_projection_buffers(
        &self,
        encoder: impl DispatchEncoder,
        input: &BufferRef,
        rows: usize,
        in_dim: usize,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
        prefer_fast_affine: bool,
    ) -> Result<usize> {
        let approximate = super::eligibility::fast_prefill_matmuls_active();
        self.encode_linear_by_quant_shape_or_fallback(
            encoder,
            input,
            rows,
            in_dim,
            weight,
            output,
            approximate,
            prefer_fast_affine,
        )
    }

    /// Opts one projection into NAX while preserving the caller's resident
    /// selector when its quantization, shape or strict policy declines it.
    #[expect(
        clippy::too_many_arguments,
        reason = "resident projection buffers, dimensions and numerical policy"
    )]
    pub(crate) fn encode_linear_by_quant_shape_or_fallback(
        &self,
        encoder: impl DispatchEncoder,
        input: &BufferRef,
        rows: usize,
        in_dim: usize,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
        approximate: bool,
        prefer_fast_affine: bool,
    ) -> Result<usize> {
        if self.encode_linear_by_quant_shape(
            encoder,
            input,
            rows,
            in_dim,
            weight,
            output,
            approximate,
        )? {
            Ok(self.linear_weight_out_dim(weight))
        } else {
            if approximate {
                self.validate_linear_fallback_buffers(input, rows, in_dim, weight, output)?;
            }
            self.encode_matmul_weight_buffers(
                encoder,
                input,
                rows,
                in_dim,
                weight,
                output,
                prefer_fast_affine,
            )
        }
    }

    #[cfg(test)]
    pub(crate) fn linear_by_quant_shape_dispatches(&self) -> usize {
        LINEAR_NAX_DISPATCHES.with(Cell::get)
    }

    #[cfg(test)]
    pub(crate) fn linear_precise_dispatches(&self) -> usize {
        LINEAR_NAX_PRECISE.with(Cell::get)
    }

    #[cfg(test)]
    pub(crate) fn linear_by_quant_shape_lhs_conversions(&self) -> usize {
        LINEAR_NAX_LHS_CONVERSIONS.with(Cell::get)
    }

    /// Metal 4 devices must compile the NAX test pipelines. A compilation
    /// failure on a capable device is a test failure, not a skipped oracle.
    #[cfg(test)]
    pub(crate) fn linear_nax_test_pipelines_available(&self) -> bool {
        let available = self.na_gemm_bf16_nt.is_some() && self.na_gemm_coop_qb_tiled.is_some();
        assert!(
            available || !self.device.supports_family(metal::MTLGPUFamily::Metal4),
            "NAX dense/u8 pipeline unavailable on a Metal 4 device"
        );
        available
    }

    fn linear_precise_pipeline(&self, out_dim: usize) -> Option<&ComputePipelineState> {
        if out_dim.is_multiple_of(64) {
            self.na_gemm_bf16_nt_tiled_x2.as_ref()
        } else {
            self.na_gemm_bf16_nt_tiled_x2_maskn.as_ref()
        }
    }

    fn linear_by_quant_shape_kind(
        &self,
        weight: &MetalLinearWeightBuffers,
        rows: usize,
        policy: LinearPolicy,
    ) -> Option<LinearNaxKind> {
        // NOTE: Exit before inspecting weights or allocating scratch when the
        // caller keeps the exact policy (decode and verification never opt in).
        let kind = match policy {
            LinearPolicy::Exact | LinearPolicy::Verify => return None,
            LinearPolicy::Precise => {
                if !matches!(weight, MetalLinearWeightBuffers::DenseBf16 { .. }) {
                    return None;
                }
                LinearNaxKind::Bf16
            }
            LinearPolicy::Fast => {
                if let Some(plan) = self.fast_u8_linear_plan(weight, rows) {
                    return Some(LinearNaxKind::U8Tiled(plan));
                }
                self.fast_linear_kind(weight)?
            }
        };
        let layout = LinearLayout::rhs_t(
            rows,
            self.linear_weight_in_dim(weight),
            self.linear_weight_out_dim(weight),
        );
        (linear_nax_shape(policy, layout, kind) && self.linear_weight_span_fits(weight))
            .then_some(kind)
    }

    fn fast_linear_kind(&self, weight: &MetalLinearWeightBuffers) -> Option<LinearNaxKind> {
        Some(match weight {
            MetalLinearWeightBuffers::AffineQuantized {
                bits: 8,
                group_size: 64,
                in_dim,
                packed_cols,
                groups,
                packed_offset,
                scales_offset,
                biases_offset,
                ..
            } if self.na_gemm_coop_qb_tiled.is_some()
                && qmm_na_fused_tiled_enabled()
                && *packed_cols == *in_dim / 4
                && *groups == *in_dim / 64
                && AffineMatmulKernel::QmmNaFusedTiledU8.supports_offsets(
                    *packed_offset,
                    *scales_offset,
                    *biases_offset,
                ) =>
            {
                LinearNaxKind::U8Gs64
            }
            MetalLinearWeightBuffers::DenseBf16 { .. } if self.na_gemm_bf16_nt.is_some() => {
                LinearNaxKind::Bf16
            }
            MetalLinearWeightBuffers::Dense { .. } if self.na_gemm_bf16_nt.is_some() => {
                LinearNaxKind::F32
            }
            _ => return None,
        })
    }

    pub(super) fn linear_weight_span_fits(&self, weight: &MetalLinearWeightBuffers) -> bool {
        let input = self.linear_weight_in_dim(weight);
        let output = self.linear_weight_out_dim(weight);
        let fits = |buffer: &BufferRef, offset: u64, elements: usize, bytes: usize| {
            elements
                .checked_mul(bytes)
                .and_then(|len| offset.checked_add(len as u64))
                .is_some_and(|end| end <= buffer.length())
        };
        // Validate views before requesting scratch or encoding a conversion.
        match weight {
            MetalLinearWeightBuffers::AffineQuantized {
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                packed_cols,
                groups,
                ..
            } => {
                fits(
                    packed,
                    *packed_offset,
                    output.saturating_mul(*packed_cols),
                    4,
                ) && fits(scales, *scales_offset, output.saturating_mul(*groups), 2)
                    && fits(biases, *biases_offset, output.saturating_mul(*groups), 2)
            }
            MetalLinearWeightBuffers::DenseBf16 { rhs, .. } => {
                fits(rhs, 0, output.saturating_mul(input), 2)
            }
            MetalLinearWeightBuffers::Dense { rhs, .. } => {
                fits(rhs, 0, output.saturating_mul(input), 4)
            }
            // Micro-scaled weights have their own validation in the fallback.
            MetalLinearWeightBuffers::MicroScaled(_) => true,
        }
    }

    /// Declining NAX does not make an undersized source safe for an exact
    /// kernel. FAST callers validate the original buffers before falling back.
    pub(crate) fn validate_linear_fallback_buffers(
        &self,
        input: &BufferRef,
        rows: usize,
        in_dim: usize,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
    ) -> Result<()> {
        let out_dim = self.linear_weight_out_dim(weight);
        if in_dim != self.linear_weight_in_dim(weight)
            || input.length()
                < byte_len::<f32>(checked_len(rows, in_dim, "linear fallback input")?)?
            || output.length()
                < byte_len::<f32>(checked_len(rows, out_dim, "linear fallback output")?)?
            || !self.linear_weight_span_fits(weight)
        {
            return Err(InferError::Dimension(
                "linear fallback buffer span mismatch".into(),
            ));
        }
        Ok(())
    }

    /// Scratch requests use the very same eligibility as the encoder, including
    /// missing pipelines and buffer-view alignment. Labels are shared across
    /// layers and chunks. Persistent HC injection copies belong to the weights.
    pub(crate) fn linear_by_quant_shape_scratch_keys(
        &self,
        weight: &MetalLinearWeightBuffers,
        rows: usize,
        approximate: bool,
        keys: &mut std::collections::HashSet<ScratchBufferKey>,
    ) {
        let policy = LinearPolicy::projection(approximate);
        let Some(kind) = self.linear_by_quant_shape_kind(weight, rows, policy) else {
            return;
        };
        let input = self.linear_weight_in_dim(weight);
        keys.insert(ScratchBufferKey::current(
            TILED_U8_LHS,
            rows * input,
            MetalBufferElement::Bf16,
        ));
        if let LinearNaxKind::U8Tiled(plan) = kind {
            if let Some(key) =
                self.u8_tiled_scratch_key(plan, rows, self.linear_weight_out_dim(weight))
            {
                keys.insert(key);
            }
        }
        if kind == LinearNaxKind::F32 && fast_rhs_mirror(weight).is_none() {
            keys.insert(ScratchBufferKey::current(
                DENSE_RHS,
                input * self.linear_weight_out_dim(weight),
                MetalBufferElement::Bf16,
            ));
        }
    }

    /// `out[rows,N] = input[rows,K] * weight[N,K]^T`, with f32 activations
    /// and output. Opt-in bf16 MMA for u8 gs64/128, bf16 or dense f32 weights.
    /// Returns false without encoding anything when ineligible, preserving the
    /// caller's exact fallback. The policy must be confined to target prefill.
    #[expect(
        clippy::too_many_arguments,
        reason = "linear policy, shape and Metal buffers"
    )]
    pub(crate) fn encode_linear_by_quant_shape(
        &self,
        encoder: impl DispatchEncoder,
        input: &BufferRef,
        rows: usize,
        in_dim: usize,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
        approximate: bool,
    ) -> Result<bool> {
        self.encode_linear_by_quant_shape_with_precision(
            encoder,
            &mut LinearNaxInput::new(input, rows, in_dim),
            weight,
            output,
            approximate.then_some(TiledPrecision::Fast),
        )
    }

    /// Reuses a site's bf16 input across eligible projections, otherwise
    /// delegates to the existing resident selector with its current policy.
    pub(crate) fn encode_linear_prepared_or_fallback(
        &self,
        encoder: impl DispatchEncoder,
        input: &mut LinearNaxInput<'_>,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
        approximate: bool,
    ) -> Result<usize> {
        if self.encode_linear_by_quant_shape_with_precision(
            encoder,
            input,
            weight,
            output,
            approximate.then_some(TiledPrecision::Fast),
        )? {
            return Ok(self.linear_weight_out_dim(weight));
        }
        if approximate {
            self.validate_linear_fallback_buffers(
                input.input,
                input.rows.active,
                input.in_dim,
                weight,
                output,
            )?;
        }
        self.encode_matmul_weight_buffers(
            encoder,
            input.input,
            input.rows.active,
            input.in_dim,
            weight,
            output,
            false,
        )
    }

    /// A declined projection leaves the prepared input untouched.
    /// Callers select precision explicitly, independent of Olala flags.
    pub(crate) fn encode_linear_by_quant_shape_with_precision(
        &self,
        encoder: impl DispatchEncoder,
        input: &mut LinearNaxInput<'_>,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
        precision: Option<TiledPrecision>,
    ) -> Result<bool> {
        let (rows, in_dim) = (input.rows.active, input.in_dim);
        let policy = LinearPolicy::tiled(precision);
        let Some(kind) = self.linear_by_quant_shape_kind(weight, rows, policy) else {
            return Ok(false);
        };
        let out_dim = self.linear_weight_out_dim(weight);
        if in_dim != self.linear_weight_in_dim(weight) {
            return Err(InferError::Dimension(
                "linear NAX input/output shape mismatch".into(),
            ));
        }
        let lhs_len = checked_len(rows, in_dim, "linear NAX lhs")?;
        if input.input.length() < byte_len::<f32>(lhs_len)?
            || output.length() < byte_len::<f32>(checked_len(rows, out_dim, "linear NAX output")?)?
        {
            return Ok(false);
        }
        // Consume the original f32 buffer, even if a one-plane mirror exists.
        // The x2 kernels split in registers and reuse each loaded weight.
        if policy == LinearPolicy::Precise {
            let MetalLinearWeightBuffers::DenseBf16 { rhs, .. } = weight else {
                return Err(InferError::Config(
                    "split linear requires bf16 weights".into(),
                ));
            };
            let Some(pipeline) = self.linear_precise_pipeline(out_dim) else {
                return Ok(false);
            };
            encoder.observe(|| {
                profile_dispatch_shape(DispatchProfileShape::matmul(
                    "linear_nax_bf16_nt_precise",
                    rows,
                    in_dim,
                    out_dim,
                    0,
                    16,
                ))
            });
            self.encode_dense_bf16_gemm(
                encoder,
                pipeline,
                input.input,
                rhs,
                output,
                rows,
                out_dim,
                in_dim,
            )?;
            #[cfg(test)]
            {
                LINEAR_NAX_DISPATCHES.with(|count| count.set(count.get() + 1));
                LINEAR_NAX_PRECISE.with(|count| count.set(count.get() + 1));
            }
            return Ok(true);
        }
        let layout = input.rows;
        let hc_normed = input.hc_normed;
        let lhs = input.bf16_input(self, encoder)?;
        match (kind, weight) {
            (LinearNaxKind::U8Tiled(plan), _) => {
                let plan = if hc_normed {
                    self.hc_down_plan(plan)
                } else {
                    plan
                };
                let view = U8TiledWeight::from_weight(weight).ok_or_else(|| {
                    InferError::Config("linear FAST u8 selection mismatch".into())
                })?;
                self.dispatch_u8_tiled(encoder, lhs, &view, output, layout, plan)?;
            }
            (
                LinearNaxKind::U8Gs64,
                MetalLinearWeightBuffers::AffineQuantized {
                    packed,
                    packed_offset,
                    scales,
                    scales_offset,
                    biases,
                    biases_offset,
                    ..
                },
            ) => {
                let pipeline = self.na_gemm_coop_qb_tiled.as_ref().ok_or_else(|| {
                    InferError::Config("linear NAX u8 pipeline unavailable".into())
                })?;
                self.dispatch_affine_qmm_na_tiled_gs64(
                    encoder,
                    pipeline,
                    lhs,
                    packed,
                    *packed_offset,
                    scales,
                    *scales_offset,
                    biases,
                    *biases_offset,
                    output,
                    rows,
                    in_dim,
                    out_dim,
                    "gemm_nax_coop_qb_tiled",
                    "qmm_na_fused_tiled_u8_gs64",
                    8,
                )?;
            }
            (LinearNaxKind::Bf16 | LinearNaxKind::F32, _) => {
                let rhs = match weight {
                    MetalLinearWeightBuffers::DenseBf16 { rhs, .. }
                    | MetalLinearWeightBuffers::Dense { rhs, .. } => rhs,
                    _ => {
                        return Err(InferError::Config(
                            "linear NAX dense selection mismatch".into(),
                        ))
                    }
                };
                let converted;
                let rhs = if let Some(mirror) = fast_rhs_mirror(weight) {
                    mirror
                } else if kind == LinearNaxKind::F32 {
                    let len = checked_len(out_dim, in_dim, "linear NAX rhs")?;
                    converted = self.private_bf16_buffer(len, DENSE_RHS)?;
                    self.encode_f32_to_bf16(encoder, rhs, &converted, len)?;
                    &converted
                } else {
                    rhs
                };
                let pipeline = self.na_gemm_bf16_nt.as_ref().ok_or_else(|| {
                    InferError::Config("linear NAX bf16 pipeline unavailable".into())
                })?;
                let mnk = [
                    checked_u32(rows, "linear NAX rows")?,
                    checked_u32(out_dim, "linear NAX N")?,
                    checked_u32(in_dim, "linear NAX K")?,
                    0,
                ];
                encoder.bind_pipeline(pipeline)?;
                encoder.set_buffer(0, Some(lhs), 0);
                encoder.set_buffer(1, Some(rhs), 0);
                encoder.set_buffer(2, Some(output), 0);
                set_u32_bytes(&encoder, 3, &mnk, "linear NAX dimensions")?;
                encoder.observe(|| {
                    profile_dispatch_shape(DispatchProfileShape::matmul(
                        "linear_nax_bf16_nt",
                        rows,
                        in_dim,
                        out_dim,
                        0,
                        16,
                    ))
                });
                encoder.choice(crate::chrome_trace::paths::Choice::Nax);
                encoder.observe(|| trace_dispatch_path("gemm_nax_bf16_nt", rows, out_dim, in_dim));
                encoder.profile_dispatch();
                encoder.dispatch_thread_groups(
                    MTLSize::new(rows.div_ceil(64) as u64, out_dim.div_ceil(32) as u64, 1),
                    MTLSize::new(128, 1, 1),
                );
                post_dispatch_barrier_buffer(&encoder, output);
            }
            _ => {
                return Err(InferError::Config(
                    "linear NAX quantization mismatch".into(),
                ))
            }
        }
        #[cfg(test)]
        LINEAR_NAX_DISPATCHES.with(|count| count.set(count.get() + 1));
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_projection_bridge_only_dispatches_inside_fast_prefill() -> Result<()> {
        let Some(executor) = crate::test_support::metal_executor()? else {
            return Ok(());
        };
        if !executor.linear_nax_test_pipelines_available() {
            return Ok(());
        }
        let (rows, k, n) = (33, 320, 64);
        let weight = MetalLinearWeightBuffers::DenseBf16 {
            rhs: executor.buffer_from_f32_as_bf16(&vec![0.01; k * n], "linear_scope_rhs")?,
            out_dim: n,
            in_dim: k,
        };
        let input = executor.buffer_from_slice(&vec![0.5_f32; rows * k], "linear_scope_input")?;
        for (fast, strict, expected) in [
            (false, false, 0),
            (true, false, 1),
            (true, true, 0),
            (false, false, 0),
        ] {
            let output =
                executor.buffer_from_slice(&vec![0.0_f32; rows * n], "linear_scope_output")?;
            let cb = executor.queue.new_command_buffer();
            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
            let before = executor.linear_by_quant_shape_dispatches();
            with_verify_strict_override(strict, || {
                let _greedy = install_verify_greedy_scope(true);
                assert_eq!(verify_strict_active(), strict);
                with_row_exact_matmuls(|| {
                    with_fast_matmuls(fast, || {
                        executor.encode_prefill_projection_buffers(
                            guard.encoder(),
                            &input,
                            rows,
                            k,
                            &weight,
                            &output,
                            false,
                        )
                    })
                })
            })?;
            assert_eq!(
                executor.linear_by_quant_shape_dispatches() - before,
                expected
            );
            guard.end();
            commit_and_wait(cb)?;
            assert!(read_f32_buffer(&output, rows * n)?
                .iter()
                .all(|v| v.is_finite()));
        }
        Ok(())
    }

    #[test]
    fn linear_by_quant_shape_declines_misaligned_and_short_spans() -> Result<()> {
        let Some(executor) = crate::test_support::metal_executor()? else {
            return Ok(());
        };
        if !executor.linear_nax_test_pipelines_available() {
            return Ok(());
        }
        let (rows, k, n) = (33, 320, 64);
        let input = executor.buffer_from_slice(&vec![0.5_f32; rows * k], "span_input")?;
        let output = executor.buffer_from_slice(&vec![7.0_f32; rows * n], "span_output")?;
        // Padding keeps misaligned views in bounds, so alignment and span
        // rejection are independent checks. Aligned larger offsets overrun it.
        let packed = executor.buffer_from_slice(&vec![0_u32; n * k / 4 + 1], "span_packed")?;
        let scales =
            executor.buffer_from_f32_as_bf16(&vec![0.01; n * k / 64 + 1], "span_scales")?;
        let biases = executor.buffer_from_f32_as_bf16(&vec![0.0; n * k / 64 + 1], "span_biases")?;
        let valid = MetalLinearWeightBuffers::AffineQuantized {
            packed: packed.clone(),
            packed_offset: 0,
            scales: scales.clone(),
            scales_offset: 0,
            biases: biases.clone(),
            biases_offset: 0,
            out_dim: n,
            in_dim: k,
            packed_cols: k / 4,
            group_size: 64,
            bits: 8,
            groups: k / 64,
        };
        assert!(
            matches!(
                executor.linear_by_quant_shape_kind(&valid, rows, LinearPolicy::Fast),
                Some(LinearNaxKind::U8Gs64 | LinearNaxKind::U8Tiled(_))
            ),
            "the valid control must be eligible"
        );
        let cb = executor.queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        let before = executor.linear_by_quant_shape_dispatches();
        let conversions = executor.linear_by_quant_shape_lhs_conversions();
        let scratch = executor.scratch_buffer_stats()?;
        let mut prepared = LinearNaxInput::new(&input, rows, k);
        for (label, packed_offset, scales_offset, biases_offset) in [
            ("misaligned packed", 1, 0, 0),
            ("misaligned scales", 0, 1, 0),
            ("misaligned biases", 0, 0, 1),
            ("short packed span", 8, 0, 0),
            ("short scales span", 0, 4, 0),
            ("short biases span", 0, 0, 4),
            ("overflowing packed span", u64::MAX - 3, 0, 0),
        ] {
            let mut weight = valid.clone();
            if let MetalLinearWeightBuffers::AffineQuantized {
                packed_offset: p,
                scales_offset: s,
                biases_offset: b,
                ..
            } = &mut weight
            {
                *p = packed_offset;
                *s = scales_offset;
                *b = biases_offset;
            }
            let mut keys = std::collections::HashSet::new();
            executor.linear_by_quant_shape_scratch_keys(&weight, rows, true, &mut keys);
            assert!(keys.is_empty(), "{label}: requested unused scratch");
            assert!(
                !executor.encode_linear_by_quant_shape_with_precision(
                    guard.encoder(),
                    &mut prepared,
                    &weight,
                    &output,
                    Some(TiledPrecision::Fast),
                )?,
                "{label}: must return to the caller's fallback"
            );
        }
        let dense = MetalLinearWeightBuffers::DenseBf16 {
            rhs: executor.buffer_from_f32_as_bf16(&vec![0.01; n * k], "span_dense")?,
            out_dim: n,
            in_dim: k,
        };
        for weight in [
            MetalLinearWeightBuffers::DenseBf16 {
                rhs: executor.buffer_from_f32_as_bf16(&vec![0.01; n * k - 1], "short_bf16")?,
                out_dim: n,
                in_dim: k,
            },
            MetalLinearWeightBuffers::Dense {
                rhs: executor.buffer_from_slice(&vec![0.01_f32; n * k - 1], "short_f32")?,
                rhs_bf16: None,
                out_dim: n,
                in_dim: k,
            },
        ] {
            let mut keys = std::collections::HashSet::new();
            executor.linear_by_quant_shape_scratch_keys(&weight, rows, true, &mut keys);
            assert!(keys.is_empty());
            assert!(!executor.encode_linear_by_quant_shape_with_precision(
                guard.encoder(),
                &mut prepared,
                &weight,
                &output,
                Some(TiledPrecision::Fast),
            )?);
        }
        let short_input =
            executor.buffer_from_slice(&vec![0.5_f32; rows * k - 1], "short_input")?;
        let short_output =
            executor.buffer_from_slice(&vec![7.0_f32; rows * n - 1], "short_output")?;
        for (input, output) in [(&short_input, &output), (&input, &short_output)] {
            assert!(!executor.encode_linear_by_quant_shape(
                guard.encoder(),
                input,
                rows,
                k,
                &dense,
                output,
                true,
            )?);
            assert!(matches!(
                with_fast_matmuls(true, || executor.encode_prefill_projection_buffers(
                    guard.encoder(),
                    input,
                    rows,
                    k,
                    &dense,
                    output,
                    false,
                )),
                Err(InferError::Dimension(_))
            ));
        }
        assert!(prepared.bf16.is_none());
        assert_eq!(executor.linear_by_quant_shape_dispatches(), before);
        assert_eq!(
            executor.linear_by_quant_shape_lhs_conversions(),
            conversions
        );
        assert_eq!(executor.scratch_buffer_stats()?, scratch);
        // Invalid spans are never submitted to a GPU kernel, including a
        // fallback: this oracle checks the dispatcher's decline contract.
        guard.end();
        assert!(read_f32_buffer(&output, rows * n)?
            .iter()
            .all(|&x| x == 7.0));
        Ok(())
    }

    #[test]
    fn short_rows_use_the_projection_fallback() -> Result<()> {
        let Some(executor) = crate::test_support::metal_executor()? else {
            return Ok(());
        };
        if !executor.linear_nax_test_pipelines_available() {
            return Ok(());
        }
        let (rows, k, n) = (17, 320, 4);
        let input = executor.buffer_from_slice(&vec![0.5_f32; rows * k], "short_rows_input")?;
        let output = executor.buffer_from_slice(&vec![f32::NAN; rows * n], "short_rows_output")?;
        let weight = MetalLinearWeightBuffers::DenseBf16 {
            rhs: executor.buffer_from_f32_as_bf16(&vec![0.125; k * n], "short_rows_weight")?,
            out_dim: n,
            in_dim: k,
        };
        let cb = executor.queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        let before = executor.linear_by_quant_shape_dispatches();
        let conversions = executor.linear_by_quant_shape_lhs_conversions();
        with_fast_matmuls(true, || {
            executor.encode_prefill_projection_buffers(
                guard.encoder(),
                &input,
                rows,
                k,
                &weight,
                &output,
                false,
            )
        })?;
        guard.end();
        commit_and_wait(cb)?;
        assert_eq!(executor.linear_by_quant_shape_dispatches(), before);
        assert_eq!(
            executor.linear_by_quant_shape_lhs_conversions(),
            conversions
        );
        assert!(read_f32_buffer(&output, rows * n)?
            .iter()
            .all(|&x| x == 20.0));
        Ok(())
    }

    #[test]
    fn linear_precision_is_explicit_and_bf16_only() {
        let split = Some(TiledPrecision::Precise);
        assert_eq!(LinearPolicy::tiled(None), LinearPolicy::Exact);
        assert_eq!(
            LinearPolicy::tiled(Some(TiledPrecision::Fast)),
            LinearPolicy::Fast
        );
        assert_eq!(LinearPolicy::tiled(split), LinearPolicy::Precise);
        assert_eq!(LinearPolicy::projection(true), LinearPolicy::Fast);
        with_verify_strict_override(true, || {
            let _greedy = install_verify_greedy_scope(true);
            assert_eq!(LinearPolicy::tiled(split), LinearPolicy::Verify);
        });
        for rows in [1, 31, 32, 65, 256] {
            let layout = LinearLayout::rhs_t(rows, 1536, 11908);
            for kind in [
                LinearNaxKind::Bf16,
                LinearNaxKind::F32,
                LinearNaxKind::U8Gs64,
            ] {
                assert_eq!(
                    linear_nax_shape(LinearPolicy::Precise, layout, kind),
                    rows >= 32 && kind == LinearNaxKind::Bf16
                );
            }
        }
    }

    #[test]
    fn linear_by_quant_shape_flag_off_and_strict_decline() {
        for kind in [
            LinearNaxKind::U8Gs64,
            LinearNaxKind::Bf16,
            LinearNaxKind::F32,
        ] {
            for rows in [1, 2, 31, 32, 63, 1023, 1024, 1025] {
                for (input, output) in [(10240, 320), (320, 10240), (10240, 4)] {
                    let layout = LinearLayout::rhs_t(rows, input, output);
                    assert!(!linear_nax_shape(LinearPolicy::Exact, layout, kind));
                    assert!(!linear_nax_shape(LinearPolicy::Verify, layout, kind));
                }
            }
        }
    }

    #[test]
    fn linear_by_quant_shape_accepts_rank320_and_row_tails() {
        let accepts = |rows, in_dim, out_dim, kind| {
            linear_nax_shape(
                LinearPolicy::Fast,
                LinearLayout::rhs_t(rows, in_dim, out_dim),
                kind,
            )
        };
        for rows in [32, 63, 65, 1023, 1024, 1025] {
            for (input, output) in [(10240, 320), (320, 10240), (2048, 12288), (4096, 2048)] {
                assert!(accepts(rows, input, output, LinearNaxKind::U8Gs64));
            }
            assert!(accepts(rows, 10240, 4, LinearNaxKind::F32));
            for output in [7344, 11908] {
                assert!(accepts(rows, 2048, output, LinearNaxKind::Bf16));
                assert!(!accepts(rows, 2048, output, LinearNaxKind::U8Gs64));
            }
        }
        for (rows, input, output) in [
            (1, 320, 10240),
            (31, 320, 10240),
            (1024, 321, 10240),
            (1024, 320, 65),
            (1024, 0, 64),
            (1024, 64, 0),
        ] {
            assert!(!accepts(rows, input, output, LinearNaxKind::U8Gs64));
        }
        assert!(!accepts(usize::MAX, 64, 64, LinearNaxKind::Bf16));
    }

    #[test]
    fn olala_prefill_scratch_is_bounded_across_lengths() -> Result<()> {
        use super::super::matmul_u8::U8_PARTIALS;

        for capacity in [256, 1024] {
            // A single executor serves attention, Mamba and MoE. All three
            // share the hidden-width input. Only the narrow u8 latent
            // projection splits K. Start cold with a short tail.
            let mut cache = std::collections::HashSet::new();
            for rows in (32..=capacity).chain((32..capacity).rev()) {
                let batch = LinearNaxRows::new(rows, capacity);
                assert_eq!(batch.active, rows);
                for width in [1536, 4608, 1536, 3072, 1536, 384] {
                    cache.insert(ScratchBufferKey::current(
                        TILED_U8_LHS,
                        batch.lhs_len(width)?,
                        MetalBufferElement::Bf16,
                    ));
                }
                cache.insert(ScratchBufferKey::current(
                    U8_PARTIALS,
                    batch.partials_len(384, 2)?,
                    MetalBufferElement::F32,
                ));
                assert_eq!(cache.len(), 5);
            }
            let bytes: u64 = cache.into_iter().map(ScratchBufferKey::bytes).sum();
            let row_bytes = 2 * (1536 + 4608 + 3072 + 384) + 384 * 2 * 4;
            assert_eq!(bytes, (capacity * row_bytes) as u64);
        }
        Ok(())
    }

    #[test]
    fn linear_by_quant_shape_olala_prefill() {
        for (k, n) in [
            (1536, 7344),
            (3072, 1536), // Mamba
            (1536, 11908),
            (4608, 1536), // attention
            (1536, 384),
            (384, 1536),  // latent down/up
            (1536, 1536), // both shared expert projections
        ] {
            for rows in [1, 2, 31, 32, 33, 63, 65, 256, 1024] {
                let layout = LinearLayout::rhs_t(rows, k, n);
                for policy in [
                    LinearPolicy::Exact,
                    LinearPolicy::Verify,
                    LinearPolicy::Fast,
                    LinearPolicy::Precise,
                ] {
                    let fast = policy == LinearPolicy::Fast && rows >= 32;
                    let dense =
                        matches!(policy, LinearPolicy::Fast | LinearPolicy::Precise) && rows >= 32;
                    assert_eq!(linear_nax_shape(policy, layout, LinearNaxKind::Bf16), dense);
                    assert_eq!(
                        linear_nax_shape(policy, layout, LinearNaxKind::U8Gs64),
                        fast && !matches!(n, 7344 | 11908)
                    );
                }
            }
        }
    }
}
