//! Shared gate/up and SwiGLU for the scalar-load u8 QMV path.

use super::*;
use crate::metal_backend::{matmul_select::AffineMatmulKernel, matmul_u8::U8TiledWeight};

const NAMES: [&str; 4] = [
    "shared_u8_swiglu_gs64",
    "shared_u8_swiglu_gs128",
    "shared_u8_swiglu_gs64_wide",
    "shared_u8_swiglu_gs128_wide",
];

pub(in crate::metal_backend) type Pipelines = [ComputePipelineState; NAMES.len()];

pub(in crate::metal_backend) fn pipelines(device: &Device) -> Result<Pipelines> {
    // Keep the default library and its compilation cache untouched. Use the
    // same fast-math options as the separate projections and swiglu_f32.
    let lib = compile_library(device, include_str!("shared_u8.metal"), true, "shared u8")?;
    Ok([
        pipeline(&lib, device, NAMES[0])?,
        pipeline(&lib, device, NAMES[1])?,
        pipeline(&lib, device, NAMES[2])?,
        pipeline(&lib, device, NAMES[3])?,
    ])
}

fn bind(encoder: &ComputeCommandEncoderRef, slot: u64, weight: &U8TiledWeight<'_>) {
    encoder.set_buffer(slot, Some(weight.packed), weight.offsets[0]);
    encoder.set_buffer(slot + 1, Some(weight.scales), weight.offsets[1]);
    encoder.set_buffer(slot + 2, Some(weight.biases), weight.offsets[2]);
}

impl MetalExecutor {
    /// QMM2 shares the weights across two independent accumulators. Each
    /// preserves aligned QMV's scalar loads, 512-value blocks and SIMD sum.
    /// Keep QMM2 elsewhere, including short prefill chunks on this executor.
    #[expect(
        clippy::too_many_arguments,
        reason = "resident projections and their outputs"
    )]
    pub(in crate::metal_backend) fn encode_shared_u8(
        &self,
        encoder: impl DispatchEncoder,
        input: &BufferRef,
        gate: &MetalLinearWeightBuffers,
        up: &MetalLinearWeightBuffers,
        scalar: &MetalLinearWeightBuffers,
        hidden: &BufferRef,
        scalar_out: &BufferRef,
        rows: usize,
        in_dim: usize,
        flash_next_verify: bool,
    ) -> Result<bool> {
        let Some(pipelines) = &self.shared_u8 else {
            return Ok(false);
        };
        // The executor resolved its default at creation. An explicit veto
        // still wins when replaying the same resident state in tests.
        if moe_shared_u8_override() == Some(false) || !fused_shared_gate_up_enabled() {
            return Ok(false);
        }
        let (Some(gate), Some(up)) = (
            U8TiledWeight::from_weight(gate),
            U8TiledWeight::from_weight(up),
        ) else {
            return Ok(false);
        };
        let n = gate.n;
        if gate.k != in_dim
            || (up.k, up.n, up.gs) != (in_dim, n, gate.gs)
            || !in_dim.is_multiple_of(512)
            || !n.is_multiple_of(8)
            || !gate.valid_view(rows)
            || !up.valid_view(rows)
            || self.linear_weight_out_dim(scalar) != 1
            || self.linear_weight_in_dim(scalar) != in_dim
        {
            return Ok(false);
        }
        match self.select_resident_affine_matmul_kernel(rows, in_dim, n, gate.gs, 8, false) {
            AffineMatmulKernel::FastQmvU8 => {}
            AffineMatmulKernel::Qmm2 if flash_next_verify && rows == 2 => {}
            _ => return Ok(false),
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
        // Flash-Next expands the scalar to f32. Its single-output reference
        // uses dense_matmul_rhs_t_f32 with one SIMD group, even at K=2048.
        let dense: Option<&BufferRef> = match (n, in_dim, scalar) {
            (512, 2048, MetalLinearWeightBuffers::Dense { rhs, .. })
                if rows == 1 || flash_next_verify =>
            {
                if rhs.length() < byte_len::<f32>(in_dim)? {
                    return Err(InferError::Dimension("short shared dense gate".into()));
                }
                if self.qmv_thread_group_size(&self.dense_matmul_rhs_t_f32) != 32 {
                    return Ok(false);
                }
                Some(rhs)
            }
            _ => None,
        };
        let index = 2 * usize::from(dense.is_some()) + usize::from(gate.gs == 128);
        let pipeline = &pipelines[index];
        if pipeline.thread_execution_width() != 32
            || pipeline.max_total_threads_per_threadgroup() < 64
        {
            return Ok(false);
        }

        // A gs128 scalar keeps its generic lane-strided dot.
        let single = U8TiledWeight::from_weight(scalar);
        if single.as_ref().is_some_and(|s| !s.valid_view(rows)) {
            return Ok(false);
        }
        let single = single.filter(|s| {
            s.gs == 64
                && self.select_resident_affine_matmul_kernel(rows, in_dim, 1, s.gs, 8, false)
                    == AffineMatmulKernel::FastQmvOneU8
        });
        if dense.is_none() && single.is_none() {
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
        bind(&encoder, 1, &gate);
        bind(&encoder, 4, &up);
        // Bind valid buffers even when the scalar tile is absent.
        bind(&encoder, 7, single.as_ref().unwrap_or(&gate));
        encoder.set_buffer(10, Some(hidden), 0);
        encoder.set_buffer(11, Some(scalar_out), 0);
        set_u32_bytes(&encoder, 12, &dims, "shared_u8_dims")?;
        encoder.set_buffer(13, Some(dense.unwrap_or(input)), 0);
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                NAMES[index],
                rows,
                in_dim,
                n,
                gate.gs,
                8,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path(NAMES[index], rows, n, in_dim));
        encoder.profile_dispatch();
        // Two SIMD groups per tile, one each for gate and up. The wide
        // grid reserves tile zero for the scalar and one tile per output.
        let tiles = if dense.is_some() {
            n + 1
        } else {
            n / 4 + usize::from(single.is_some())
        };
        encoder.dispatch_thread_groups(
            MTLSize::new(rows as u64, tiles as u64, 1),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(true)
    }
}
