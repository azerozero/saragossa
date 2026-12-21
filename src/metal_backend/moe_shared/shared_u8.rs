//! Shared gate/up and SwiGLU for the scalar-load u8 QMV path.

use super::*;
use crate::metal_backend::{matmul_select::AffineMatmulKernel, matmul_u8::U8TiledWeight};

const NAMES: [&str; 2] = ["shared_u8_swiglu_gs64", "shared_u8_swiglu_gs128"];

pub(in crate::metal_backend) fn pipelines(device: &Device) -> Result<[ComputePipelineState; 2]> {
    // Keep the default library and its compilation cache untouched. Use the
    // same fast-math options as the separate projections and swiglu_f32.
    let lib = compile_library(device, include_str!("shared_u8.metal"), true, "shared u8")?;
    Ok([
        pipeline(&lib, device, NAMES[0])?,
        pipeline(&lib, device, NAMES[1])?,
    ])
}

fn bind(encoder: &ComputeCommandEncoderRef, slot: u64, weight: &U8TiledWeight<'_>) {
    encoder.set_buffer(slot, Some(weight.packed), weight.offsets[0]);
    encoder.set_buffer(slot + 1, Some(weight.scales), weight.offsets[1]);
    encoder.set_buffer(slot + 2, Some(weight.biases), weight.offsets[2]);
}

impl MetalExecutor {
    /// Decline without encoding anything if either reference projection would
    /// take another reduction (including QMM2, tiled prefill and dot4).
    #[expect(
        clippy::too_many_arguments,
        reason = "resident projections and their outputs"
    )]
    pub(in crate::metal_backend) fn encode_shared_u8(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        gate: &MetalLinearWeightBuffers,
        up: &MetalLinearWeightBuffers,
        scalar: &MetalLinearWeightBuffers,
        hidden: &BufferRef,
        scalar_out: &BufferRef,
        rows: usize,
        in_dim: usize,
    ) -> Result<bool> {
        let Some(pipelines) = &self.shared_u8 else {
            return Ok(false);
        };
        if !moe_shared_u8_enabled()
            || !fused_shared_gate_up_enabled()
            || !self.kernel_profile.separate_shared_u8_qmv()
        {
            return Ok(false);
        }
        let (Some(gate), Some(up)) = (
            U8TiledWeight::from_weight(gate),
            U8TiledWeight::from_weight(up),
        ) else {
            return Ok(false);
        };
        let n = gate.n;
        let index = usize::from(gate.gs == 128);
        let pipeline = &pipelines[index];
        if gate.k != in_dim
            || (up.k, up.n, up.gs) != (in_dim, n, gate.gs)
            || !in_dim.is_multiple_of(512)
            || !n.is_multiple_of(8)
            || !gate.valid_view(rows)
            || !up.valid_view(rows)
            || self.select_resident_affine_matmul_kernel(rows, in_dim, n, gate.gs, 8, false)
                != AffineMatmulKernel::FastQmvU8
            || pipeline.thread_execution_width() != 32
            || pipeline.max_total_threads_per_threadgroup() < 64
            || self.linear_weight_out_dim(scalar) != 1
            || self.linear_weight_in_dim(scalar) != in_dim
        {
            return Ok(false);
        }
        // valid_view has already bounded both row products to u32.
        if input.length() < byte_len::<f32>(rows * in_dim)?
            || hidden.length() < byte_len::<f32>(rows * n)?
            || scalar_out.length() < byte_len::<f32>(rows)?
        {
            return Err(InferError::Dimension(
                "short shared u8 activation buffer".into(),
            ));
        }
        // A gs128 scalar uses the generic lane-strided dot. Flash-Next
        // expands its own scalar to f32. Preserve both original dispatches.
        let single = U8TiledWeight::from_weight(scalar);
        if single.as_ref().is_some_and(|s| !s.valid_view(rows)) {
            return Ok(false);
        }
        let single = single.filter(|s| {
            s.gs == 64
                && self.select_resident_affine_matmul_kernel(rows, in_dim, 1, s.gs, 8, false)
                    == AffineMatmulKernel::FastQmvOneU8
        });
        if single.is_none() {
            self.encode_matmul_weight_buffers(
                encoder, input, rows, in_dim, scalar, scalar_out, false,
            )?;
        }
        let dims = [
            checked_u32(n, "shared u8 outputs")?,
            checked_u32(in_dim, "shared u8 width")?,
        ];
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(input), 0);
        bind(encoder, 1, &gate);
        bind(encoder, 4, &up);
        // Bind valid buffers even when the scalar tile is absent.
        bind(encoder, 7, single.as_ref().unwrap_or(&gate));
        encoder.set_buffer(10, Some(hidden), 0);
        encoder.set_buffer(11, Some(scalar_out), 0);
        set_u32_bytes(encoder, 12, &dims, "shared_u8_dims")?;
        profile_dispatch_shape(DispatchProfileShape::matmul(
            NAMES[index],
            rows,
            in_dim,
            n,
            gate.gs,
            8,
        ));
        trace_dispatch_path(NAMES[index], rows, n, in_dim);
        profile_dispatch();
        let tiles = n / 4 + usize::from(single.is_some());
        encoder.dispatch_thread_groups(
            MTLSize::new(rows as u64, tiles as u64, 1),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(true)
    }
}
