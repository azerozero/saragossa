//! Reject malformed storage before either encoder can bind it. A different
//! valid quantization or shape is still a normal fallback.

use super::*;
use crate::metal_backend::dimensions::checked_len;

fn span(buffer: &BufferRef, offset: u64, rows: usize, cols: usize, bytes: u64) -> Result<()> {
    let count = checked_len(rows, cols, "MoE weight span")? as u64;
    if count == 0
        || !offset.is_multiple_of(bytes)
        || count
            .checked_mul(bytes)
            .and_then(|n| offset.checked_add(n))
            .is_none_or(|end| end > buffer.length())
    {
        return Err(InferError::Dimension(
            "invalid MoE weight range or alignment".into(),
        ));
    }
    Ok(())
}

fn affine(
    rows: usize,
    [k, bits, gs, packed_cols, groups]: [usize; 5],
    [(packed, po), (scales, so), (biases, bo)]: [(&BufferRef, u64); 3],
) -> Result<()> {
    if !matches!(bits, 2..=6 | 8)
        || gs == 0
        || !k.is_multiple_of(gs)
        || groups != k / gs
        || checked_len(k, bits, "MoE packed bits")?
            != checked_len(packed_cols, 32, "MoE packed row")?
    {
        return Err(InferError::Dimension("invalid affine MoE metadata".into()));
    }
    span(packed, po, rows, packed_cols, 4)?;
    span(scales, so, rows, groups, 2)?;
    span(biases, bo, rows, groups, 2)
}

pub(super) fn validate(
    ex: &MetalExecutor,
    w: &MetalMoeSharedWeights,
    hidden: usize,
    top_k: usize,
) -> Result<()> {
    let shape = ex.check_moe_shared_buffer_shapes(hidden, w, top_k)?;
    // NOTE: Validate every expert index and input width even on a decline.
    // The fallback binds the same views and the residual has width hidden.
    if w.stacked.up.experts != shape.expert_count
        || w.stacked.down.experts != shape.expert_count
        || shape.out_dim != hidden
        || [
            &w.router,
            &w.shared_gate,
            &w.shared_gate_proj,
            &w.shared_up_proj,
        ]
        .iter()
        .any(|v| ex.linear_weight_in_dim(v) != hidden)
    {
        return Err(InferError::Dimension(
            "inconsistent MoE decode shape".into(),
        ));
    }
    for v in [&w.stacked.gate, &w.stacked.up, &w.stacked.down] {
        affine(
            checked_len(v.experts, v.out_dim, "MoE expert rows")?,
            [v.in_dim, v.bits, v.group_size, v.packed_cols, v.groups],
            [
                (&v.packed, v.packed_offset),
                (&v.scales, v.scales_offset),
                (&v.biases, v.biases_offset),
            ],
        )?;
    }
    for weight in [
        &w.router,
        &w.shared_gate,
        &w.shared_gate_proj,
        &w.shared_up_proj,
        &w.shared_down_proj,
    ] {
        match weight {
            MetalLinearWeightBuffers::Dense {
                rhs,
                rhs_bf16,
                in_dim,
                out_dim,
            } => {
                span(rhs, 0, *out_dim, *in_dim, 4)?;
                if let Some(bf16) = rhs_bf16 {
                    span(bf16, 0, *out_dim, *in_dim, 2)?;
                }
            }
            MetalLinearWeightBuffers::DenseBf16 {
                rhs,
                in_dim,
                out_dim,
            } => span(rhs, 0, *out_dim, *in_dim, 2)?,
            MetalLinearWeightBuffers::AffineQuantized {
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                out_dim,
                in_dim,
                bits,
                group_size,
                packed_cols,
                groups,
            } => affine(
                *out_dim,
                [*in_dim, *bits, *group_size, *packed_cols, *groups],
                [
                    (packed, *packed_offset),
                    (scales, *scales_offset),
                    (biases, *biases_offset),
                ],
            )?,
            // NOTE: Microscaled weights have a separate encoder and storage contract.
            MetalLinearWeightBuffers::MicroScaled(_) => {}
        }
    }
    Ok(())
}
