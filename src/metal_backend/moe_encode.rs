//! Elementary Metal kernels of the MoE.

use super::*;

const TOPK_SOFTMAX_TG_WIDTH: u64 = 32;
/// Maximum experts of the wide top-k (one thread per logit).
const TOPK_WIDE_MAX_COUNT: usize = 1024;

/// Forced top-k kernel, compiled only for the tests (absent from the
/// production Metal library).
#[cfg(test)]
pub(super) const TOPK_FORCED_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

static inline bool topk_better(float value, uint index, float best_value, uint best_index) {
    return (value > best_value) || ((value == best_value) && (index < best_index));
}

// FORCED top-k of the oracles. The given `topk` experts are sorted like `topk_softmax_f32` (logit descending, index
// ascending) then weighted by the same restricted softmax.
kernel void topk_softmax_forced_f32(
    device const float* logits [[buffer(0)]],
    device const uint* forced [[buffer(1)]],
    device uint* indices [[buffer(2)]],
    device float* scores [[buffer(3)]],
    constant uint& topk [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0u || topk > 16u) {
        return;
    }
    float values[16];
    uint chosen[16];
    for (uint slot = 0u; slot < topk; ++slot) {
        const uint index = forced[slot];
        const float value = logits[index];
        uint pos = slot;
        while (pos > 0u && topk_better(value, index, values[pos - 1u], chosen[pos - 1u])) {
            values[pos] = values[pos - 1u];
            chosen[pos] = chosen[pos - 1u];
            --pos;
        }
        values[pos] = value;
        chosen[pos] = index;
    }
    const float max_value = values[0];
    float denom = 0.0f;
    for (uint slot = 0u; slot < topk; ++slot) {
        denom += exp(values[slot] - max_value);
    }
    denom = max(denom, 1.0e-20f);
    for (uint slot = 0u; slot < topk; ++slot) {
        indices[slot] = chosen[slot];
        scores[slot] = exp(values[slot] - max_value) / denom;
    }
}
"#;

#[cfg(test)]
thread_local! {
    /// Experts forced on the NEXT `encode_topk_softmax` of this thread (oracles:
    /// CPU routing at near-ties). Consumed only once.
    static FORCED_TOPK: std::cell::RefCell<Option<Vec<u32>>> = const { std::cell::RefCell::new(None) };
}

/// Forces the experts of the next top-k softmax encoded on this thread.
#[cfg(test)]
pub(crate) fn force_next_topk(experts: Vec<u32>) {
    FORCED_TOPK.with(|slot| *slot.borrow_mut() = Some(experts));
}

#[cfg(test)]
thread_local! {
    /// Index buffer of the last top-k encoded on this thread (oracles: read-back
    /// of the GPU routing per layer).
    static LAST_TOPK_INDICES: std::cell::RefCell<Option<metal::Buffer>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn record_topk(indices: &BufferRef) {
    LAST_TOPK_INDICES.with(|slot| *slot.borrow_mut() = Some(indices.to_owned()));
}

/// Takes the index buffer of the last top-k encoded on this thread.
#[cfg(test)]
pub(crate) fn take_last_topk_indices() -> Option<metal::Buffer> {
    LAST_TOPK_INDICES.with(|slot| slot.borrow_mut().take())
}

/// True if a forcing is still waiting to be consumed.
#[cfg(test)]
pub(crate) fn forced_topk_pending() -> bool {
    FORCED_TOPK.with(|slot| slot.borrow().is_some())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding wrappers: buffers, dimensions and offsets stay explicit"
)]
impl MetalExecutor {
    pub(super) fn encode_gather_gate_up_swiglu(
        &self,
        encoder: impl DispatchEncoder,
        _owned_buffers: &mut Vec<metal::Buffer>,
        lhs_buffer: &BufferRef,
        lhs_rows: usize,
        gate: &StackedAffineBuffers,
        up: &StackedAffineBuffers,
        indices_buffer: &BufferRef,
        topk: usize,
        output_buffer: &BufferRef,
    ) -> Result<bool> {
        self.encode_gather_gate_up_activation(
            encoder,
            _owned_buffers,
            lhs_buffer,
            lhs_rows,
            gate,
            up,
            indices_buffer,
            topk,
            output_buffer,
            false,
        )
    }

    pub(super) fn encode_gather_gate_up_geglu(
        &self,
        encoder: &ComputeCommandEncoderRef,
        _owned_buffers: &mut Vec<metal::Buffer>,
        lhs_buffer: &BufferRef,
        lhs_rows: usize,
        gate: &StackedAffineBuffers,
        up: &StackedAffineBuffers,
        indices_buffer: &BufferRef,
        topk: usize,
        output_buffer: &BufferRef,
    ) -> Result<bool> {
        self.encode_gather_gate_up_activation(
            encoder,
            _owned_buffers,
            lhs_buffer,
            lhs_rows,
            gate,
            up,
            indices_buffer,
            topk,
            output_buffer,
            true,
        )
    }

    fn encode_gather_gate_up_activation(
        &self,
        encoder: impl DispatchEncoder,
        _owned_buffers: &mut Vec<metal::Buffer>,
        lhs_buffer: &BufferRef,
        lhs_rows: usize,
        gate: &StackedAffineBuffers,
        up: &StackedAffineBuffers,
        indices_buffer: &BufferRef,
        topk: usize,
        output_buffer: &BufferRef,
        geglu: bool,
    ) -> Result<bool> {
        if !valid_gather_lhs_rows(lhs_rows, topk) {
            return Err(InferError::Dimension(format!(
                "gather gate/up lhs_rows={lhs_rows}, topk={topk}"
            )));
        }
        if !self.can_use_fast_gather_pair_qmv(lhs_rows, gate, up)
            || (geglu && gate.bits != FAST_QMV_BITS)
        {
            return Ok(false);
        }
        let dims = [
            checked_u32(topk, "gate/up topk")?,
            checked_u32(gate.out_dim, "gate/up out_dim")?,
            checked_u32(gate.in_dim, "gate/up in_dim")?,
            checked_u32(gate.packed_cols, "gate/up packed_cols")?,
        ];
        let quant = [
            checked_u32(gate.group_size, "gate/up group_size")?,
            checked_u32(gate.bits, "gate/up bits")?,
            checked_u32(gate.groups, "gate/up groups")?,
            checked_u32(lhs_rows, "gate/up lhs_rows")?,
        ];
        let pipeline = if gate.bits == FAST_QMV_U3_BITS {
            (
                &self.affine_gather_gate_up_swiglu_fast_u3_gs64_f32,
                8,
                "affine_gather_gate_up_swiglu_fast_u3_gs64_f32",
            )
        } else if gate.bits == FAST_QMV_BITS {
            (
                &self.affine_gather_gate_up_swiglu_fast_u4_gs64_f32,
                8,
                if geglu {
                    "affine_gather_gate_up_geglu_fast_u4_gs64_f32"
                } else {
                    "affine_gather_gate_up_swiglu_fast_u4_gs64_f32"
                },
            )
        } else if gate.group_size == FAST_QMV_GROUP_SIZE {
            (
                &self.affine_gather_gate_up_swiglu_fast_u8_gs64_f32,
                8,
                "affine_gather_gate_up_swiglu_fast_u8_gs64_f32",
            )
        } else {
            (
                &self.affine_gather_gate_up_swiglu_fast_u8_gs128_f32,
                8,
                "affine_gather_gate_up_swiglu_fast_u8_gs128_f32",
            )
        };
        let (pipeline, rows_per_threadgroup, kernel_name) = pipeline;
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(&gate.packed), gate.packed_offset);
        encoder.set_buffer(2, Some(&gate.scales), gate.scales_offset);
        encoder.set_buffer(3, Some(&gate.biases), gate.biases_offset);
        encoder.set_buffer(4, Some(&up.packed), up.packed_offset);
        encoder.set_buffer(5, Some(&up.scales), up.scales_offset);
        encoder.set_buffer(6, Some(&up.biases), up.biases_offset);
        encoder.set_buffer(7, Some(indices_buffer), 0);
        encoder.set_buffer(8, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 9, &dims, "gate_up_dims")?;
        set_u32_bytes(&encoder, 10, &quant, "gate_up_quant")?;
        if gate.bits == FAST_QMV_BITS {
            set_u32_bytes(&encoder, 11, &[u32::from(geglu)], "gate_up_activation")?;
        }
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path(kernel_name, topk, gate.out_dim, gate.in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(topk, "gate/up topk")?,
                checked_nsuint(
                    gate.out_dim.div_ceil(rows_per_threadgroup),
                    "gate/up out groups",
                )?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(true)
    }

    /// Fuses the two QMVs (gate_proj, up_proj) + the swiglu of the **shared-expert**
    /// (single-row, batch=1) into ONE dispatch through
    /// `affine_gate_up_swiglu_fast_*`. Replaces 2 serial QMVs + 1 swiglu with a single
    /// micro-kernel (slice 3: the shared-expert is the latency-bound item of the
    /// MoE). Writes `silu(gate·x)·(up·x)` into `output_buffer [out_dim]`.
    ///
    /// Returns `Ok(false)` (the caller keeps the 3-dispatch path, result
    /// unchanged) if `gate`/`up` are not both fast `AffineQuantized`
    /// (u4/gs64 or u8/gs64|gs128) with `in_dim % 512 == 0` and identical
    /// dimensions.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows or if the encoding fails.
    pub(crate) fn encode_gate_up_swiglu_fast(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        gate: &Linear,
        up: &Linear,
        output_buffer: &BufferRef,
        in_dim: usize,
    ) -> Result<bool> {
        let (LinearWeight::AffineQuantized(gate_w), LinearWeight::AffineQuantized(up_w)) =
            (gate.weight(), up.weight())
        else {
            return Ok(false);
        };
        let ([gate_out, gate_in], [up_out, up_in]) = (gate_w.shape(), up_w.shape()) else {
            return Ok(false);
        };
        let ([_, gate_packed_cols], [_, up_packed_cols]) =
            (gate_w.packed_shape(), up_w.packed_shape())
        else {
            return Ok(false);
        };
        let gate_bits = gate_w.bits();
        let gate_group_size = gate_w.group_size();
        let eligible_quant = gate_bits == up_w.bits()
            && gate_group_size == up_w.group_size()
            && ((gate_bits == FAST_QMV_BITS && gate_group_size == FAST_QMV_GROUP_SIZE)
                || (gate_bits == 8
                    && matches!(gate_group_size, FAST_QMV_GROUP_SIZE | 128)
                    && *gate_out % 8 == 0));
        let eligible = eligible_quant
            && in_dim.is_multiple_of(512)
            && *gate_in == in_dim
            && *up_in == in_dim
            && gate_out == up_out
            && gate_packed_cols == up_packed_cols;
        if !eligible {
            return Ok(false);
        }
        let out_dim = *gate_out;
        let groups = in_dim
            .checked_div(gate_group_size)
            .ok_or_else(|| InferError::Metal("shared gate/up group_size is zero".to_string()))?;
        let dims = [
            checked_u32(out_dim, "shared gate/up out_dim")?,
            checked_u32(in_dim, "shared gate/up in_dim")?,
            checked_u32(*gate_packed_cols, "shared gate/up packed_cols")?,
            checked_u32(groups, "shared gate/up groups")?,
        ];
        let gate_packed = self.cached_affine_packed(gate_w, "shared_gate_packed")?;
        let gate_packed_offset = affine_packed_offset(gate_w)?;
        let gate_scales = self.cached_affine_scales(gate_w, "shared_gate_scales")?;
        let gate_scales_offset = affine_scales_offset(gate_w)?;
        let gate_biases = self.cached_affine_biases(gate_w, "shared_gate_biases")?;
        let gate_biases_offset = affine_biases_offset(gate_w)?;
        let up_packed = self.cached_affine_packed(up_w, "shared_up_packed")?;
        let up_packed_offset = affine_packed_offset(up_w)?;
        let up_scales = self.cached_affine_scales(up_w, "shared_up_scales")?;
        let up_scales_offset = affine_scales_offset(up_w)?;
        let up_biases = self.cached_affine_biases(up_w, "shared_up_biases")?;
        let up_biases_offset = affine_biases_offset(up_w)?;
        let (pipeline, kernel_name) = if gate_bits == FAST_QMV_BITS {
            (
                &self.affine_gate_up_swiglu_fast_u4_gs64_f32,
                "affine_gate_up_swiglu_fast_u4_gs64_f32",
            )
        } else if gate_group_size == FAST_QMV_GROUP_SIZE {
            (
                &self.affine_gate_up_swiglu_fast_u8_gs64_f32,
                "affine_gate_up_swiglu_fast_u8_gs64_f32",
            )
        } else {
            (
                &self.affine_gate_up_swiglu_fast_u8_gs128_f32,
                "affine_gate_up_swiglu_fast_u8_gs128_f32",
            )
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(&gate_packed), gate_packed_offset);
        encoder.set_buffer(2, Some(&gate_scales), gate_scales_offset);
        encoder.set_buffer(3, Some(&gate_biases), gate_biases_offset);
        encoder.set_buffer(4, Some(&up_packed), up_packed_offset);
        encoder.set_buffer(5, Some(&up_scales), up_scales_offset);
        encoder.set_buffer(6, Some(&up_biases), up_biases_offset);
        encoder.set_buffer(7, Some(output_buffer), 0);
        set_u32_bytes(encoder, 8, &dims, "shared_gate_up_dims")?;
        crate::chrome_trace::paths::Choice::Qmv.record();
        trace_dispatch_path(kernel_name, 1, out_dim, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                1,
                checked_nsuint(out_dim.div_ceil(8), "shared gate/up out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(true)
    }

    pub(crate) fn encode_gate_up_swiglu_fast_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        gate: &MetalLinearWeightBuffers,
        up: &MetalLinearWeightBuffers,
        output_buffer: &BufferRef,
        in_dim: usize,
    ) -> Result<bool> {
        self.encode_gate_up_swiglu_fast_buffers_rows(
            encoder,
            lhs_buffer,
            gate,
            up,
            output_buffer,
            1,
            in_dim,
        )
    }

    /// Row-wise variant of the fused gate+up+SwiGLU of the shared expert: the
    /// `affine_gate_up_swiglu_fast_*` kernels already index the row by
    /// `tile.x` (input `[rows, in_dim]`, output `[rows, out_dim]`), only the
    /// grid changes. One threadgroup per row re-reads the weights: the benefit
    /// against qmm2/skinny depends on `rows` (measured by the caller).
    pub(crate) fn encode_gate_up_swiglu_fast_buffers_rows(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        gate: &MetalLinearWeightBuffers,
        up: &MetalLinearWeightBuffers,
        output_buffer: &BufferRef,
        rows: usize,
        in_dim: usize,
    ) -> Result<bool> {
        if rows == 0 {
            return Err(InferError::Dimension(
                "row-wise shared gate/up: empty batch".to_string(),
            ));
        }
        let (
            MetalLinearWeightBuffers::AffineQuantized {
                packed: gate_packed,
                packed_offset: gate_packed_offset,
                scales: gate_scales,
                scales_offset: gate_scales_offset,
                biases: gate_biases,
                biases_offset: gate_biases_offset,
                out_dim: gate_out,
                in_dim: gate_in,
                packed_cols: gate_packed_cols,
                group_size: gate_group_size,
                bits: gate_bits,
                groups,
            },
            MetalLinearWeightBuffers::AffineQuantized {
                packed: up_packed,
                packed_offset: up_packed_offset,
                scales: up_scales,
                scales_offset: up_scales_offset,
                biases: up_biases,
                biases_offset: up_biases_offset,
                out_dim: up_out,
                in_dim: up_in,
                packed_cols: up_packed_cols,
                group_size: up_group_size,
                bits: up_bits,
                ..
            },
        ) = (gate, up)
        else {
            return Ok(false);
        };
        let eligible_quant = *gate_bits == *up_bits
            && *gate_group_size == *up_group_size
            && ((*gate_bits == FAST_QMV_BITS && *gate_group_size == FAST_QMV_GROUP_SIZE)
                || (*gate_bits == 8
                    && matches!(*gate_group_size, FAST_QMV_GROUP_SIZE | 128)
                    && *gate_out % 8 == 0));
        let eligible = eligible_quant
            && in_dim.is_multiple_of(512)
            && *gate_in == in_dim
            && *up_in == in_dim
            && gate_out == up_out
            && gate_packed_cols == up_packed_cols;
        if !eligible {
            return Ok(false);
        }
        let dims = [
            checked_u32(*gate_out, "shared gate/up out_dim")?,
            checked_u32(in_dim, "shared gate/up in_dim")?,
            checked_u32(*gate_packed_cols, "shared gate/up packed_cols")?,
            checked_u32(*groups, "shared gate/up groups")?,
        ];
        let (pipeline, kernel_name) = if *gate_bits == FAST_QMV_BITS {
            (
                &self.affine_gate_up_swiglu_fast_u4_gs64_f32,
                "affine_gate_up_swiglu_fast_u4_gs64_f32",
            )
        } else if *gate_group_size == FAST_QMV_GROUP_SIZE {
            (
                &self.affine_gate_up_swiglu_fast_u8_gs64_f32,
                "affine_gate_up_swiglu_fast_u8_gs64_f32",
            )
        } else {
            (
                &self.affine_gate_up_swiglu_fast_u8_gs128_f32,
                "affine_gate_up_swiglu_fast_u8_gs128_f32",
            )
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(gate_packed), *gate_packed_offset);
        encoder.set_buffer(2, Some(gate_scales), *gate_scales_offset);
        encoder.set_buffer(3, Some(gate_biases), *gate_biases_offset);
        encoder.set_buffer(4, Some(up_packed), *up_packed_offset);
        encoder.set_buffer(5, Some(up_scales), *up_scales_offset);
        encoder.set_buffer(6, Some(up_biases), *up_biases_offset);
        encoder.set_buffer(7, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 8, &dims, "shared_gate_up_dims")?;
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path(kernel_name, rows, *gate_out, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(rows, "shared gate/up rows")?,
                checked_nsuint(gate_out.div_ceil(8), "shared gate/up out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(true)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "QMV fusion of shared gate_proj + scalar gate"
    )]
    pub(crate) fn encode_qmv_plus_shared_gate_fast_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        weight: &MetalLinearWeightBuffers,
        shared_gate: &MetalLinearWeightBuffers,
        output_buffer: &BufferRef,
        shared_gate_buffer: &BufferRef,
        in_dim: usize,
    ) -> Result<bool> {
        let (
            MetalLinearWeightBuffers::AffineQuantized {
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                out_dim,
                in_dim: weight_in,
                packed_cols,
                group_size,
                bits,
                groups,
            },
            MetalLinearWeightBuffers::AffineQuantized {
                packed: shared_gate_packed,
                packed_offset: shared_gate_packed_offset,
                scales: shared_gate_scales,
                scales_offset: shared_gate_scales_offset,
                biases: shared_gate_biases,
                biases_offset: shared_gate_biases_offset,
                out_dim: shared_gate_out,
                in_dim: shared_gate_in,
                packed_cols: shared_gate_packed_cols,
                group_size: shared_gate_group_size,
                bits: shared_gate_bits,
                groups: shared_gate_groups,
            },
        ) = (weight, shared_gate)
        else {
            return Ok(false);
        };
        let eligible = *bits == 8
            && *shared_gate_bits == 8
            && *group_size == FAST_QMV_GROUP_SIZE
            && *shared_gate_group_size == FAST_QMV_GROUP_SIZE
            && in_dim.is_multiple_of(512)
            && *weight_in == in_dim
            && *shared_gate_in == in_dim
            && *shared_gate_out == 1
            && *out_dim % 8 == 0
            && packed_cols == shared_gate_packed_cols
            && groups == shared_gate_groups;
        if !eligible {
            return Ok(false);
        }
        let dims = [
            checked_u32(*out_dim, "shared gate qmv out_dim")?,
            checked_u32(in_dim, "shared gate qmv in_dim")?,
            checked_u32(*packed_cols, "shared gate qmv packed_cols")?,
            checked_u32(*groups, "shared gate qmv groups")?,
        ];
        encoder.set_compute_pipeline_state(&self.affine_qmv_plus_one_fast_aligned_u8_gs64_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed), *packed_offset);
        encoder.set_buffer(2, Some(scales), *scales_offset);
        encoder.set_buffer(3, Some(biases), *biases_offset);
        encoder.set_buffer(4, Some(shared_gate_packed), *shared_gate_packed_offset);
        encoder.set_buffer(5, Some(shared_gate_scales), *shared_gate_scales_offset);
        encoder.set_buffer(6, Some(shared_gate_biases), *shared_gate_biases_offset);
        encoder.set_buffer(7, Some(output_buffer), 0);
        encoder.set_buffer(8, Some(shared_gate_buffer), 0);
        set_u32_bytes(&encoder, 9, &dims, "shared_gate_qmv_dims")?;
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| {
            trace_dispatch_path(
                "affine_qmv_plus_one_fast_aligned_u8_gs64_f32",
                1,
                out_dim.saturating_add(1),
                in_dim,
            )
        });
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                1,
                checked_nsuint(
                    out_dim.div_ceil(8).saturating_add(1),
                    "shared gate qmv groups",
                )?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(true)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared-expert fusion: two projections + scalar gate"
    )]
    pub(crate) fn encode_gate_up_swiglu_shared_gate_fast_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        gate: &MetalLinearWeightBuffers,
        up: &MetalLinearWeightBuffers,
        shared_gate: &MetalLinearWeightBuffers,
        output_buffer: &BufferRef,
        shared_gate_buffer: &BufferRef,
        in_dim: usize,
    ) -> Result<bool> {
        let (
            MetalLinearWeightBuffers::AffineQuantized {
                packed: gate_packed,
                packed_offset: gate_packed_offset,
                scales: gate_scales,
                scales_offset: gate_scales_offset,
                biases: gate_biases,
                biases_offset: gate_biases_offset,
                out_dim: gate_out,
                in_dim: gate_in,
                packed_cols: gate_packed_cols,
                group_size: gate_group_size,
                bits: gate_bits,
                groups,
            },
            MetalLinearWeightBuffers::AffineQuantized {
                packed: up_packed,
                packed_offset: up_packed_offset,
                scales: up_scales,
                scales_offset: up_scales_offset,
                biases: up_biases,
                biases_offset: up_biases_offset,
                out_dim: up_out,
                in_dim: up_in,
                packed_cols: up_packed_cols,
                group_size: up_group_size,
                bits: up_bits,
                ..
            },
            MetalLinearWeightBuffers::AffineQuantized {
                packed: shared_gate_packed,
                packed_offset: shared_gate_packed_offset,
                scales: shared_gate_scales,
                scales_offset: shared_gate_scales_offset,
                biases: shared_gate_biases,
                biases_offset: shared_gate_biases_offset,
                out_dim: shared_gate_out,
                in_dim: shared_gate_in,
                packed_cols: shared_gate_packed_cols,
                group_size: shared_gate_group_size,
                bits: shared_gate_bits,
                groups: shared_gate_groups,
            },
        ) = (gate, up, shared_gate)
        else {
            return Ok(false);
        };
        let eligible = *gate_bits == 8
            && *up_bits == 8
            && *shared_gate_bits == 8
            && matches!(*gate_group_size, FAST_QMV_GROUP_SIZE | 128)
            && *up_group_size == *gate_group_size
            && *shared_gate_group_size == *gate_group_size
            && in_dim.is_multiple_of(512)
            && *gate_in == in_dim
            && *up_in == in_dim
            && *shared_gate_in == in_dim
            && gate_out == up_out
            && *shared_gate_out == 1
            && *gate_out % 8 == 0
            && gate_packed_cols == up_packed_cols
            && gate_packed_cols == shared_gate_packed_cols
            && groups == shared_gate_groups;
        if !eligible {
            return Ok(false);
        }
        let dims = [
            checked_u32(*gate_out, "shared gate/up+scalar out_dim")?,
            checked_u32(in_dim, "shared gate/up+scalar in_dim")?,
            checked_u32(*gate_packed_cols, "shared gate/up+scalar packed_cols")?,
            checked_u32(*groups, "shared gate/up+scalar groups")?,
        ];
        let (pipeline, kernel_name) = match (*gate_group_size, *shared_gate_group_size) {
            (FAST_QMV_GROUP_SIZE, FAST_QMV_GROUP_SIZE) => (
                &self.affine_gate_up_swiglu_gate_fast_u8_gs64_f32,
                "affine_gate_up_swiglu_gate_fast_u8_gs64_f32",
            ),
            (128, 128) => (
                &self.affine_gate_up_swiglu_gate_fast_u8_gs128_f32,
                "affine_gate_up_swiglu_gate_fast_u8_gs128_f32",
            ),
            _ => return Ok(false),
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(gate_packed), *gate_packed_offset);
        encoder.set_buffer(2, Some(gate_scales), *gate_scales_offset);
        encoder.set_buffer(3, Some(gate_biases), *gate_biases_offset);
        encoder.set_buffer(4, Some(up_packed), *up_packed_offset);
        encoder.set_buffer(5, Some(up_scales), *up_scales_offset);
        encoder.set_buffer(6, Some(up_biases), *up_biases_offset);
        encoder.set_buffer(7, Some(shared_gate_packed), *shared_gate_packed_offset);
        encoder.set_buffer(8, Some(shared_gate_scales), *shared_gate_scales_offset);
        encoder.set_buffer(9, Some(shared_gate_biases), *shared_gate_biases_offset);
        encoder.set_buffer(10, Some(output_buffer), 0);
        encoder.set_buffer(11, Some(shared_gate_buffer), 0);
        set_u32_bytes(&encoder, 12, &dims, "shared_gate_up_scalar_dims")?;
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path(kernel_name, 1, gate_out.saturating_add(1), in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                1,
                checked_nsuint(
                    gate_out.div_ceil(8).saturating_add(1),
                    "shared gate/up+scalar out groups",
                )?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(true)
    }

    /// Per-op wrapper (commit + readback) of the fused gate+up+swiglu shared-expert, for
    /// the isolated differential validation (==CPU). Returns `silu(gate·x)·(up·x)`.
    ///
    /// # Errors
    ///
    /// Returns an error if the input is not batch=1, if gate/up are not
    /// fast-eligible, or if the encoding/read fails.
    #[cfg(test)]
    pub(crate) fn gate_up_swiglu_fast(
        &self,
        input: &Tensor,
        gate: &Linear,
        up: &Linear,
    ) -> Result<Tensor> {
        let (batch, in_dim) = input.as_matrix()?;
        if batch != 1 {
            return Err(InferError::Dimension(format!(
                "gate_up_swiglu_fast expects batch=1, got {batch}"
            )));
        }
        let out_dim = linear_out_dim(gate.weight())?;
        let input_buffer = self.upload_f32_buffer(input.data(), "shared_gate_up_input")?;
        let output_buffer = self.new_f32_buffer(out_dim, "shared_gate_up_output")?;
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        if !self.encode_gate_up_swiglu_fast(
            encoder,
            &input_buffer,
            gate,
            up,
            &output_buffer,
            in_dim,
        )? {
            encoder.end_encoding();
            return Err(InferError::Config(
                "gate_up_swiglu_fast: gate/up not fast-eligible".to_string(),
            ));
        }
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        let output = read_f32_buffer(&output_buffer, out_dim)?;
        Tensor::from_vec(vec![1, out_dim], output)
    }

    pub(super) fn encode_weighted_sum_topk(
        &self,
        encoder: impl DispatchEncoder,
        _owned_buffers: &mut Vec<metal::Buffer>,
        src_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        output_buffer: &BufferRef,
        topk: usize,
        out_dim: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(topk, "weighted topk")?,
            checked_u32(out_dim, "weighted out_dim")?,
        ];
        encoder.set_compute_pipeline_state(&self.weighted_sum_topk_f32);
        encoder.set_buffer(0, Some(src_buffer), 0);
        encoder.set_buffer(1, Some(scores_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 3, &dims, "weighted_dims")?;
        encoder.observe(|| trace_dispatch_path("weighted_sum_topk_f32", 1, out_dim, topk));
        self.dispatch_1d(encoder, &self.weighted_sum_topk_f32, out_dim)
    }

    /// No-residual single-row combine with the old weighted-sum store rounding.
    pub(super) fn encode_qwen4_dec_combine(
        &self,
        encoder: impl DispatchEncoder,
        src: &BufferRef,
        scores: &BufferRef,
        shared: &BufferRef,
        gate: &BufferRef,
        output: &BufferRef,
        topk: usize,
        out_dim: usize,
    ) -> Result<bool> {
        if !crate::runtime_flags::qwen4_dec_combine_fused() || (topk, out_dim) != (8, 2048) {
            return Ok(false);
        }
        encoder.set_compute_pipeline_state(&self.qwen4_dec_combine_f32);
        encoder.set_buffer(0, Some(src), 0);
        encoder.set_buffer(1, Some(scores), 0);
        encoder.set_buffer(2, Some(shared), 0);
        encoder.set_buffer(3, Some(gate), 0);
        encoder.set_buffer(4, Some(output), 0);
        set_u32_bytes(&encoder, 5, &[8, 2048], "decode combine dims")?;
        encoder.observe(|| trace_dispatch_path("qwen4_dec_combine_f32", 1, out_dim, topk));
        self.dispatch_1d(encoder, &self.qwen4_dec_combine_f32, out_dim)?;
        Ok(true)
    }

    /// Applies the scale of the selected expert to each top-k score.
    ///
    /// # Errors
    ///
    /// Returns an error if the number of scores exceeds the Metal dimensions.
    pub(super) fn encode_scale_topk_scores(
        &self,
        encoder: &ComputeCommandEncoderRef,
        indices_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        scale_buffer: &BufferRef,
        count: usize,
    ) -> Result<()> {
        encoder.set_compute_pipeline_state(&self.scale_topk_scores_f32);
        encoder.set_buffer(0, Some(indices_buffer), 0);
        encoder.set_buffer(1, Some(scores_buffer), 0);
        encoder.set_buffer(2, Some(scale_buffer), 0);
        set_u32_bytes(
            encoder,
            3,
            &[checked_u32(count, "scale topk count")?],
            "scale_topk_count",
        )?;
        trace_dispatch_path("scale_topk_scores_f32", count, 1, 0);
        self.dispatch_1d(encoder, &self.scale_topk_scores_f32, count)
    }

    pub(super) fn encode_weighted_sum_grouped_topk(
        &self,
        encoder: impl DispatchEncoder,
        _owned_buffers: &mut Vec<metal::Buffer>,
        src_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        output_buffer: &BufferRef,
        rows: usize,
        topk_per_row: usize,
        out_dim: usize,
    ) -> Result<()> {
        let len = checked_len(rows, out_dim, "weighted grouped output")?;
        let dims = [
            checked_u32(rows, "weighted grouped rows")?,
            checked_u32(topk_per_row, "weighted grouped topk")?,
            checked_u32(out_dim, "weighted grouped out_dim")?,
            0,
        ];
        encoder.set_compute_pipeline_state(&self.weighted_sum_grouped_topk_f32);
        encoder.set_buffer(0, Some(src_buffer), 0);
        encoder.set_buffer(1, Some(scores_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 3, &dims, "weighted_grouped_dims")?;
        encoder.observe(|| {
            trace_dispatch_path("weighted_sum_grouped_topk_f32", rows, out_dim, topk_per_row)
        });
        self.dispatch_1d(encoder, &self.weighted_sum_grouped_topk_f32, len)
    }

    pub(super) fn encode_weighted_sum_add_grouped_topk(
        &self,
        encoder: impl DispatchEncoder,
        _owned_buffers: &mut Vec<metal::Buffer>,
        src_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        residual_buffer: &BufferRef,
        output_buffer: &BufferRef,
        rows: usize,
        topk_per_row: usize,
        out_dim: usize,
    ) -> Result<()> {
        self.encode_weighted_sum_add_grouped_topk_shared(
            encoder,
            src_buffer,
            scores_buffer,
            residual_buffer,
            None,
            output_buffer,
            rows,
            topk_per_row,
            out_dim,
        )
    }

    /// Row-grouped combine: residual + weighted sum of the `topk_per_row`
    /// slots of the row, plus, if `shared = Some((shared_down, shared_gate))`,
    /// the shared expert `shared_down[row] * sigmoid(shared_gate[row])` in the
    /// same dispatch (expression of the single-row combine).
    pub(super) fn encode_weighted_sum_add_grouped_topk_shared(
        &self,
        encoder: impl DispatchEncoder,
        src_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        residual_buffer: &BufferRef,
        shared: Option<(&BufferRef, &BufferRef)>,
        output_buffer: &BufferRef,
        rows: usize,
        topk_per_row: usize,
        out_dim: usize,
    ) -> Result<()> {
        let len = checked_len(rows, out_dim, "weighted grouped add output")?;
        let dims = [
            checked_u32(rows, "weighted grouped add rows")?,
            checked_u32(topk_per_row, "weighted grouped add topk")?,
            checked_u32(out_dim, "weighted grouped add out_dim")?,
            u32::from(shared.is_some()),
        ];
        // NOTE: without a shared expert, the kernel does not read buffers 5 and 6; the
        // residual is bound there so that all arguments stay bound.
        let (shared_buffer, shared_gate_buffer) =
            shared.unwrap_or((residual_buffer, residual_buffer));
        encoder.set_compute_pipeline_state(&self.weighted_sum_add_grouped_topk_f32);
        encoder.set_buffer(0, Some(src_buffer), 0);
        encoder.set_buffer(1, Some(scores_buffer), 0);
        encoder.set_buffer(2, Some(residual_buffer), 0);
        encoder.set_buffer(3, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 4, &dims, "weighted_grouped_add_dims")?;
        encoder.set_buffer(5, Some(shared_buffer), 0);
        encoder.set_buffer(6, Some(shared_gate_buffer), 0);
        encoder.observe(|| {
            trace_dispatch_path(
                if shared.is_some() {
                    "weighted_sum_add_grouped_topk_f32+shared"
                } else {
                    "weighted_sum_add_grouped_topk_f32"
                },
                rows,
                out_dim,
                topk_per_row,
            )
        });
        self.dispatch_1d(encoder, &self.weighted_sum_add_grouped_topk_f32, len)
    }

    pub(crate) fn encode_weighted_sum_add_topk(
        &self,
        encoder: &ComputeCommandEncoderRef,
        _owned_buffers: &mut Vec<metal::Buffer>,
        src_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        residual_buffer: &BufferRef,
        output_buffer: &BufferRef,
        topk: usize,
        out_dim: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(topk, "weighted add topk")?,
            checked_u32(out_dim, "weighted add out_dim")?,
        ];
        encoder.set_compute_pipeline_state(&self.weighted_sum_add_topk_f32);
        encoder.set_buffer(0, Some(src_buffer), 0);
        encoder.set_buffer(1, Some(scores_buffer), 0);
        encoder.set_buffer(2, Some(residual_buffer), 0);
        encoder.set_buffer(3, Some(output_buffer), 0);
        set_u32_bytes(encoder, 4, &dims, "weighted_add_dims")?;
        trace_dispatch_path("weighted_sum_add_topk_f32", 1, out_dim, topk);
        self.dispatch_1d(encoder, &self.weighted_sum_add_topk_f32, out_dim)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "epilogue MoE shared: topk + residual + shared gate"
    )]
    pub(crate) fn encode_weighted_sum_add_shared_topk(
        &self,
        encoder: impl DispatchEncoder,
        src_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        residual_buffer: &BufferRef,
        shared_buffer: &BufferRef,
        shared_gate_buffer: &BufferRef,
        output_buffer: &BufferRef,
        topk: usize,
        out_dim: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(topk, "weighted shared topk")?,
            checked_u32(out_dim, "weighted shared out_dim")?,
        ];
        encoder.set_compute_pipeline_state(&self.weighted_sum_add_shared_topk_f32);
        encoder.set_buffer(0, Some(src_buffer), 0);
        encoder.set_buffer(1, Some(scores_buffer), 0);
        encoder.set_buffer(2, Some(residual_buffer), 0);
        encoder.set_buffer(3, Some(shared_buffer), 0);
        encoder.set_buffer(4, Some(shared_gate_buffer), 0);
        encoder.set_buffer(5, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 6, &dims, "weighted_shared_dims")?;
        encoder
            .observe(|| trace_dispatch_path("weighted_sum_add_shared_topk_f32", 1, out_dim, topk));
        self.dispatch_1d(encoder, &self.weighted_sum_add_shared_topk_f32, out_dim)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "MoE fusion of down_proj + top-k sum + shared expert"
    )]
    pub(crate) fn encode_gather_down_weighted_shared_u8_gs64(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        weight: &StackedAffineBuffers,
        indices_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        residual_buffer: &BufferRef,
        shared_buffer: &BufferRef,
        shared_gate_buffer: &BufferRef,
        output_buffer: &BufferRef,
        topk: usize,
    ) -> Result<bool> {
        if !self.kernel_profile.fused_moe_down_weighted_u8 {
            return Ok(false);
        }
        let eligible = weight.bits == 8
            && weight.group_size == FAST_QMV_GROUP_SIZE
            && weight.in_dim.is_multiple_of(512)
            && weight.out_dim.is_multiple_of(8)
            && topk > 0;
        if !eligible {
            return Ok(false);
        }
        let dims = [
            checked_u32(topk, "down weighted topk")?,
            checked_u32(weight.out_dim, "down weighted out_dim")?,
            checked_u32(weight.in_dim, "down weighted in_dim")?,
            checked_u32(weight.packed_cols, "down weighted packed_cols")?,
        ];
        let groups = checked_u32(weight.groups, "down weighted groups")?;
        encoder
            .set_compute_pipeline_state(&self.affine_gather_down_weighted_shared_fast_u8_gs64_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(&weight.packed), weight.packed_offset);
        encoder.set_buffer(2, Some(&weight.scales), weight.scales_offset);
        encoder.set_buffer(3, Some(&weight.biases), weight.biases_offset);
        encoder.set_buffer(4, Some(indices_buffer), 0);
        encoder.set_buffer(5, Some(scores_buffer), 0);
        encoder.set_buffer(6, Some(residual_buffer), 0);
        encoder.set_buffer(7, Some(shared_buffer), 0);
        encoder.set_buffer(8, Some(shared_gate_buffer), 0);
        encoder.set_buffer(9, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 10, &dims, "down_weighted_dims")?;
        set_u32_bytes(&encoder, 11, &[groups], "down_weighted_groups")?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::gather(
                "gather_down_weighted_shared_u8_gs64",
                topk,
                topk,
                weight.in_dim,
                weight.out_dim,
                weight.group_size,
                weight.bits,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| {
            trace_dispatch_path(
                "affine_gather_down_weighted_shared_fast_u8_gs64_f32",
                topk,
                weight.out_dim,
                weight.in_dim,
            )
        });
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(weight.out_dim.div_ceil(8), "down weighted out groups")?,
                1,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(true)
    }

    pub(super) fn encode_add_sigmoid_scaled(
        &self,
        encoder: impl DispatchEncoder,
        src_buffer: &BufferRef,
        gate_buffer: &BufferRef,
        dst_buffer: &BufferRef,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "sigmoid scaled add len")?;
        encoder.set_compute_pipeline_state(&self.add_sigmoid_scaled_f32);
        encoder.set_buffer(0, Some(src_buffer), 0);
        encoder.set_buffer(1, Some(gate_buffer), 0);
        encoder.set_buffer(2, Some(dst_buffer), 0);
        set_u32_bytes(&encoder, 3, &[len_u32], "sigmoid_scaled_add_len")?;
        encoder.observe(|| trace_dispatch_path("add_sigmoid_scaled_f32", 1, len, 0));
        self.dispatch_1d(encoder, &self.add_sigmoid_scaled_f32, len)
    }

    pub(super) fn encode_add_sigmoid_scaled_rows(
        &self,
        encoder: impl DispatchEncoder,
        src_buffer: &BufferRef,
        gate_buffer: &BufferRef,
        dst_buffer: &BufferRef,
        rows: usize,
        row_dim: usize,
    ) -> Result<()> {
        if rows == 0 || row_dim == 0 {
            return Err(InferError::Dimension(format!(
                "sigmoid scaled rows invalid rows={rows}, row_dim={row_dim}"
            )));
        }
        let len = checked_len(rows, row_dim, "sigmoid scaled rows len")?;
        let dims = [
            checked_u32(rows, "sigmoid scaled rows")?,
            checked_u32(row_dim, "sigmoid scaled row dim")?,
        ];
        encoder.set_compute_pipeline_state(&self.add_sigmoid_scaled_rows_f32);
        encoder.set_buffer(0, Some(src_buffer), 0);
        encoder.set_buffer(1, Some(gate_buffer), 0);
        encoder.set_buffer(2, Some(dst_buffer), 0);
        set_u32_bytes(&encoder, 3, &dims, "sigmoid_scaled_rows_dims")?;
        encoder.observe(|| trace_dispatch_path("add_sigmoid_scaled_rows_f32", rows, row_dim, 0));
        self.dispatch_1d(encoder, &self.add_sigmoid_scaled_rows_f32, len)
    }

    /// `qwen4_resident_decode` is supplied by the Qwen4 single-row session;
    /// matching router dimensions alone must not opt other callers in.
    pub(super) fn encode_topk_softmax(
        &self,
        encoder: impl DispatchEncoder,
        _owned_buffers: &mut Vec<metal::Buffer>,
        logits_buffer: &BufferRef,
        indices_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        count: usize,
        topk: usize,
        qwen4_resident_decode: bool,
    ) -> Result<()> {
        ensure_valid_top_k(topk, count)?;
        #[cfg(test)]
        record_topk(indices_buffer);
        #[cfg(test)]
        if let Some(forced) = FORCED_TOPK.with(|slot| slot.borrow_mut().take()) {
            if forced.len() != topk || forced.iter().any(|&e| e as usize >= count) {
                return Err(InferError::Dimension(format!(
                    "forced top-k {forced:?} incompatible (k={topk}, experts={count})"
                )));
            }
            let forced_buffer = self.buffer_from_slice(&forced, "topk_forced")?;
            encoder.set_compute_pipeline_state(&self.topk_softmax_forced_f32);
            encoder.set_buffer(0, Some(logits_buffer), 0);
            encoder.set_buffer(1, Some(&forced_buffer), 0);
            encoder.set_buffer(2, Some(indices_buffer), 0);
            encoder.set_buffer(3, Some(scores_buffer), 0);
            set_u32_bytes(&encoder, 4, &[checked_u32(topk, "topk")?], "topk_forced")?;
            encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));
            _owned_buffers.push(forced_buffer);
            post_dispatch_barrier(&encoder);
            return Ok(());
        }
        let dims = [
            checked_u32(count, "topk count")?,
            checked_u32(topk, "topk")?,
        ];
        let parallel = topk_parallel_enabled();
        let fast_topk8 = topk8_fast_enabled() && count == 256 && topk == 8;
        let decode_parallel = qwen4_resident_decode
            && fast_topk8
            && crate::runtime_flags::qwen4_dec_topk_par()
            && self.qwen4_dec_topk8_par_f32.thread_execution_width() == 32
            && self
                .qwen4_dec_topk8_par_f32
                .max_total_threads_per_threadgroup()
                >= 256;
        // Beyond 256 experts, one thread per logit: the 32-thread parallel kernel
        // sweeps the logits serially (47 µs at 512 / top-10).
        let wide = topk_wide_enabled()
            && count > 256
            && count <= TOPK_WIDE_MAX_COUNT
            && topk <= 16
            && self
                .topk_softmax_wide_f32
                .max_total_threads_per_threadgroup()
                >= TOPK_WIDE_MAX_COUNT as u64;
        if wide {
            encoder.set_compute_pipeline_state(&self.topk_softmax_wide_f32);
            encoder.set_buffer(0, Some(logits_buffer), 0);
            encoder.set_buffer(1, Some(indices_buffer), 0);
            encoder.set_buffer(2, Some(scores_buffer), 0);
            set_u32_bytes(&encoder, 3, &dims, "topk_dims")?;
            encoder.choice(crate::chrome_trace::paths::Choice::Parallel);
            encoder.observe(|| trace_dispatch_path("topk_softmax_wide_f32", 1, topk, count));
            encoder.profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(1, 1, 1),
                MTLSize::new(TOPK_WIDE_MAX_COUNT as u64, 1, 1),
            );
            post_dispatch_barrier(&encoder);
            return Ok(());
        }
        use crate::chrome_trace::paths::Choice;
        let (pipeline, kernel_name, path) = if decode_parallel {
            (
                &self.qwen4_dec_topk8_par_f32,
                "qwen4_dec_topk8_par_f32",
                Choice::Parallel,
            )
        } else if fast_topk8 {
            (
                &self.topk8_softmax_256_f32,
                "topk8_softmax_256_f32",
                Choice::Single,
            )
        } else if parallel {
            (&self.topk_softmax_f32, "topk_softmax_f32", Choice::Parallel)
        } else {
            (
                &self.topk_softmax_serial_f32,
                "topk_softmax_serial_f32",
                Choice::Single,
            )
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(logits_buffer), 0);
        encoder.set_buffer(1, Some(indices_buffer), 0);
        encoder.set_buffer(2, Some(scores_buffer), 0);
        set_u32_bytes(&encoder, 3, &dims, "topk_dims")?;
        encoder.choice(path);
        encoder.observe(|| trace_dispatch_path(kernel_name, 1, topk, count));
        encoder.profile_dispatch();
        if fast_topk8 || parallel {
            encoder.dispatch_thread_groups(
                MTLSize::new(1, 1, 1),
                MTLSize::new(
                    if decode_parallel {
                        256
                    } else {
                        TOPK_SOFTMAX_TG_WIDTH
                    },
                    1,
                    1,
                ),
            );
        } else {
            let width = pipeline.thread_execution_width().max(1);
            encoder.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(width, 1, 1));
        }
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Encodes the top-k of the flint sigmoid router (twin kernel of
    /// `topk_softmax_f32`): selection on `sigmoid(logit)`, weights renormalized
    /// by the sum of the retained scores. The softmax is untouched.
    ///
    /// # Errors
    ///
    /// Returns an error if `topk` is invalid or if a dimension overflows.
    pub(crate) fn encode_topk_sigmoid(
        &self,
        encoder: &ComputeCommandEncoderRef,
        logits_buffer: &BufferRef,
        indices_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        count: usize,
        topk: usize,
    ) -> Result<()> {
        ensure_valid_top_k(topk, count)?;
        let dims = [
            checked_u32(count, "topk sigmoid count")?,
            checked_u32(topk, "topk sigmoid")?,
        ];
        encoder.set_compute_pipeline_state(&self.topk_sigmoid_f32);
        encoder.set_buffer(0, Some(logits_buffer), 0);
        encoder.set_buffer(1, Some(indices_buffer), 0);
        encoder.set_buffer(2, Some(scores_buffer), 0);
        set_u32_bytes(encoder, 3, &dims, "topk_sigmoid_dims")?;
        trace_dispatch_path("topk_sigmoid_f32", 1, topk, count);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(1, 1, 1),
            MTLSize::new(TOPK_SOFTMAX_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Isolated microbench of the decode top-k kernel (router 256 -> top-8).
    ///
    /// Encodes several dispatches in a single command buffer: the measured time
    /// is the GPU wait of the batch, not the per-dispatch CPU encode.
    pub(crate) fn profile_topk_softmax_kernel(
        &self,
        count: usize,
        topk: usize,
        iters: usize,
    ) -> Result<String> {
        if iters == 0 {
            return Err(InferError::Dimension(
                "topk bench iters is zero".to_string(),
            ));
        }
        let logits: Vec<f32> = (0..count)
            .map(|idx| {
                let x = (idx as f32 * 0.017_453_292).sin();
                x * 3.0 + (idx % 7) as f32 * 0.01
            })
            .collect();
        let logits_buffer = self.buffer_from_f32(&logits, "topk_bench_logits")?;
        let indices_buffer = self.private_u32_buffer(topk, "topk_bench_indices")?;
        let scores_buffer = self.private_f32_buffer(topk, "topk_bench_scores")?;
        let mut owned = Vec::new();

        let warmup = self.queue.new_command_buffer();
        let warmup_encoder = warmup.new_compute_command_encoder();
        self.encode_topk_softmax(
            warmup_encoder,
            &mut owned,
            &logits_buffer,
            &indices_buffer,
            &scores_buffer,
            count,
            topk,
            false,
        )?;
        warmup_encoder.end_encoding();
        crate::thermal_guard::commit(warmup)?;
        warmup.wait_until_completed();
        ensure_completed(warmup.status())?;

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encode_started = std::time::Instant::now();
        for _ in 0..iters {
            self.encode_topk_softmax(
                encoder,
                &mut owned,
                &logits_buffer,
                &indices_buffer,
                &scores_buffer,
                count,
                topk,
                false,
            )?;
        }
        let encode_us = encode_started.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64;
        encoder.end_encoding();
        let wait_started = std::time::Instant::now();
        crate::thermal_guard::commit(command_buffer)?;
        command_buffer.wait_until_completed();
        let wait_us = wait_started.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64;
        ensure_completed(command_buffer.status())?;
        Ok(format!(
            "topk microbench count={count} topk={topk} iters={iters}: encode_us/dispatch={encode_us:.3} wait_us/dispatch={wait_us:.3}"
        ))
    }

    pub(super) fn encode_topk_softmax_rows(
        &self,
        encoder: impl DispatchEncoder,
        logits_buffer: &BufferRef,
        indices_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        rows: usize,
        count: usize,
        topk: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Err(InferError::Dimension(format!(
                "topk rows invalid rows={rows}, count={count}, topk={topk}"
            )));
        }
        ensure_valid_top_k(topk, count)?;
        let dims = [
            checked_u32(rows, "topk rows")?,
            checked_u32(count, "topk rows count")?,
            checked_u32(topk, "topk rows topk")?,
        ];
        encoder.set_compute_pipeline_state(&self.topk_softmax_rows_f32);
        encoder.set_buffer(0, Some(logits_buffer), 0);
        encoder.set_buffer(1, Some(indices_buffer), 0);
        encoder.set_buffer(2, Some(scores_buffer), 0);
        set_u32_bytes(&encoder, 3, &dims, "topk_rows_dims")?;
        encoder.choice(crate::chrome_trace::paths::Choice::Rows);
        encoder.observe(|| trace_dispatch_path("topk_softmax_rows_f32", rows, topk, count));
        self.dispatch_1d(encoder, &self.topk_softmax_rows_f32, rows)
    }

    /// Row-wise top-k softmax of the MoE verification: one row per
    /// threadgroup with the parallel kernel of the single-row path (`topk8_softmax_256`) when
    /// 256 experts / top-8 and `SARAGOSSA_RUST_TOPK8_FAST` is active, otherwise the
    /// generic one-thread-per-row kernel. The prefill keeps
    /// [`Self::encode_topk_softmax_rows`].
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows, or, through the fallback
    /// [`Self::encode_topk_softmax_rows`], if `rows` is zero or `topk` invalid.
    pub(super) fn encode_topk_softmax_verify_rows(
        &self,
        encoder: impl DispatchEncoder,
        logits_buffer: &BufferRef,
        indices_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        rows: usize,
        count: usize,
        topk: usize,
    ) -> Result<()> {
        if !(topk8_fast_enabled() && count == 256 && topk == 8 && rows > 0) {
            return self.encode_topk_softmax_rows(
                encoder,
                logits_buffer,
                indices_buffer,
                scores_buffer,
                rows,
                count,
                topk,
            );
        }
        let dims = [
            checked_u32(count, "topk8 rows count")?,
            checked_u32(topk, "topk8 rows topk")?,
        ];
        encoder.set_compute_pipeline_state(&self.topk8_softmax_256_rows_f32);
        encoder.set_buffer(0, Some(logits_buffer), 0);
        encoder.set_buffer(1, Some(indices_buffer), 0);
        encoder.set_buffer(2, Some(scores_buffer), 0);
        set_u32_bytes(&encoder, 3, &dims, "topk8_rows_dims")?;
        encoder.choice(crate::chrome_trace::paths::Choice::Rows);
        encoder.observe(|| trace_dispatch_path("topk8_softmax_256_rows_f32", rows, topk, count));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "topk8 rows")?, 1, 1),
            MTLSize::new(TOPK_SOFTMAX_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Top-k of the flint sigmoid router over `rows` rows (prefill), twin of
    /// [`Self::encode_topk_softmax_rows`].
    ///
    /// # Errors
    ///
    /// Returns an error if `rows` is zero, if `topk` is invalid or if a
    /// dimension overflows.
    pub(super) fn encode_topk_sigmoid_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        logits_buffer: &BufferRef,
        indices_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        rows: usize,
        count: usize,
        topk: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Err(InferError::Dimension(
                "sigmoid topk without rows".to_string(),
            ));
        }
        ensure_valid_top_k(topk, count)?;
        let dims = [
            checked_u32(rows, "topk sigmoid rows")?,
            checked_u32(count, "topk sigmoid rows count")?,
            checked_u32(topk, "topk sigmoid rows topk")?,
        ];
        encoder.set_compute_pipeline_state(&self.topk_sigmoid_rows_f32);
        encoder.set_buffer(0, Some(logits_buffer), 0);
        encoder.set_buffer(1, Some(indices_buffer), 0);
        encoder.set_buffer(2, Some(scores_buffer), 0);
        set_u32_bytes(encoder, 3, &dims, "topk_sigmoid_rows_dims")?;
        trace_dispatch_path("topk_sigmoid_rows_f32", rows, topk, count);
        self.dispatch_1d(encoder, &self.topk_sigmoid_rows_f32, rows)
    }
}
