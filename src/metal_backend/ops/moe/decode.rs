//! Three-dispatch affine SwiGLU MoE for a single token or a pair of
//! verification rows. The model decides which calls are decode work.

use crate::metal_backend::byte_helpers::{byte_len, set_u32_bytes};
use crate::metal_backend::eligibility::{can_use_dense_qmv_fast, can_use_fast_gather_qmv};
use crate::metal_backend::flags::{
    fused_shared_gate_up_enabled, moe_shared_u8_override, topk8_fast_enabled,
};
use crate::metal_backend::matmul_select::AffineMatmulKernel;
use crate::metal_backend::matmul_u8::U8TiledWeight;
#[cfg(feature = "devtools")]
use crate::metal_backend::{at_encoder_stage, EncoderStageHook};
use crate::metal_backend::{
    compile_library, dispatch_row_groups, pipeline, trace_dispatch_path, MetalExecutor,
    MetalLinearWeightBuffers, MetalMoeSharedWeights, StackedAffineBuffers,
};
use crate::{runtime_flags, InferError, Result};
use metal::{BufferRef, ComputeCommandEncoderRef, ComputePipelineState, Device};

const H: usize = 2048;
const I: usize = 512;
const EXPERTS: usize = 256;
const K: usize = 8;
const SELECT: &str = "moe_select_swiglu";
const DOWN: &str = "moe_down_combine";

#[derive(Debug)]
pub(in crate::metal_backend) struct Pipelines {
    select: ComputePipelineState,
    down: ComputePipelineState,
}

impl Pipelines {
    pub(in crate::metal_backend) fn new(device: &Device) -> Result<Self> {
        // NOTE: Keep the default library and its cache key unchanged. Reuse
        // the scalar u8 implementation and the executor's fast-math policy.
        let source = concat!(
            include_str!("../../moe_shared/shared_u8.metal"),
            "\n",
            include_str!("decode.metal")
        );
        let lib = compile_library(device, source, true, "affine MoE decode")?;
        Ok(Self {
            select: pipeline(&lib, device, SELECT)?,
            down: pipeline(&lib, device, DOWN)?,
        })
    }

    fn supported(&self) -> bool {
        [(&self.select, 256), (&self.down, 288)]
            .into_iter()
            .all(|(p, threads)| {
                p.thread_execution_width() == 32 && p.max_total_threads_per_threadgroup() >= threads
            })
    }
}

pub(crate) struct Decode<'a> {
    pub(crate) input: &'a BufferRef,
    pub(crate) output: &'a BufferRef,
    pub(crate) weights: &'a MetalMoeSharedWeights,
    pub(crate) hidden: usize,
    pub(crate) top_k: usize,
    /// The two-row verifier starts its accumulator at this residual.
    pub(crate) residual: Option<&'a BufferRef>,
}

struct Shared<'a> {
    gate: U8TiledWeight<'a>,
    up: U8TiledWeight<'a>,
    down: U8TiledWeight<'a>,
    scalar: &'a BufferRef,
}

fn routed_view(w: &StackedAffineBuffers, n: usize, k: usize) -> bool {
    if (
        w.bits,
        w.group_size,
        w.experts,
        w.out_dim,
        w.in_dim,
        w.packed_cols,
        w.groups,
    ) != (4, 64, EXPERTS, n, k, k / 8, k / 64)
    {
        return false;
    }
    let elements = (EXPERTS * n * k) as u64;
    [
        (&w.packed, w.packed_offset, elements / 2, 4),
        (&w.scales, w.scales_offset, elements / 32, 2),
        (&w.biases, w.biases_offset, elements / 32, 2),
    ]
    .into_iter()
    .all(|(buffer, offset, bytes, alignment)| {
        offset.is_multiple_of(alignment)
            && offset
                .checked_add(bytes)
                .is_some_and(|end| end <= buffer.length())
    })
}

fn bind_routed(enc: &ComputeCommandEncoderRef, at: u64, w: &StackedAffineBuffers) {
    enc.set_buffer(at, Some(&w.packed), w.packed_offset);
    enc.set_buffer(at + 1, Some(&w.scales), w.scales_offset);
    enc.set_buffer(at + 2, Some(&w.biases), w.biases_offset);
}

fn bind_shared(enc: &ComputeCommandEncoderRef, at: u64, w: &U8TiledWeight<'_>) {
    enc.set_buffer(at, Some(w.packed), w.offsets[0]);
    enc.set_buffer(at + 1, Some(w.scales), w.offsets[1]);
    enc.set_buffer(at + 2, Some(w.biases), w.offsets[2]);
}

impl<'a> Decode<'a> {
    fn eligible(&self, ex: &MetalExecutor, rows: usize) -> Option<Shared<'a>> {
        let w = self.weights;
        let s = &w.stacked;
        if self.hidden != H
            || self.top_k != K
            || ex.shared_u8.is_none()
            || moe_shared_u8_override() == Some(false)
            || !fused_shared_gate_up_enabled()
            || !topk8_fast_enabled()
            || !can_use_dense_qmv_fast(rows, H, EXPERTS)
            || ex.qmv_thread_group_size(&ex.dense_matmul_rhs_t_f32) != 32
            || !ex.can_use_fast_gather_pair_qmv(rows, &s.gate, &s.up)
            || !can_use_fast_gather_qmv(rows * K, &s.down)
            || !routed_view(&s.gate, I, H)
            || !routed_view(&s.up, I, H)
            || !routed_view(&s.down, H, I)
        {
            return None;
        }
        let dense = |weight: &'a MetalLinearWeightBuffers, n| match weight {
            MetalLinearWeightBuffers::Dense {
                rhs,
                in_dim: H,
                out_dim,
                ..
            } if *out_dim == n && rhs.length() >= (n * H * 4) as u64 => Some(rhs.as_ref()),
            _ => None,
        };
        dense(&w.router, EXPERTS)?;
        let shared = Shared {
            gate: U8TiledWeight::from_weight(&w.shared_gate_proj)?,
            up: U8TiledWeight::from_weight(&w.shared_up_proj)?,
            down: U8TiledWeight::from_weight(&w.shared_down_proj)?,
            scalar: dense(&w.shared_gate, 1)?,
        };
        for (view, n, k) in [
            (&shared.gate, I, H),
            (&shared.up, I, H),
            (&shared.down, H, I),
        ] {
            if (view.n, view.k, view.gs) != (n, k, 128) || !view.valid_view(rows) {
                return None;
            }
            match ex.select_resident_affine_matmul_kernel(rows, k, n, 128, 8, false) {
                AffineMatmulKernel::FastQmvU8 => {}
                AffineMatmulKernel::Qmm2 if rows == 2 => {}
                _ => return None,
            }
        }
        Some(shared)
    }

    /// A decline always leaves the encoder untouched. After the router has
    /// dispatched, errors propagate to the owner of the command buffer.
    #[allow(clippy::needless_lifetimes)]
    pub(crate) fn try_encode<'encoder>(
        self,
        ex: &MetalExecutor,
        enc: &'encoder ComputeCommandEncoderRef,
        #[cfg(feature = "devtools")] mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<bool> {
        let Some(p) = &ex.moe_decode else {
            return Ok(false);
        };
        let rows = if self.residual.is_some() { 2 } else { 1 };
        #[cfg(test)]
        if crate::metal_backend::forced_topk_pending() {
            return Ok(false);
        }
        if !p.supported()
            || (rows == 1
                && (!runtime_flags::qwen4_dec_topk_par()
                    || !runtime_flags::qwen4_dec_combine_fused()
                    || !runtime_flags::qwen4_dec_router_wide()))
        {
            return Ok(false);
        }
        let Some(shared) = self.eligible(ex, rows) else {
            return Ok(false);
        };
        let bytes = byte_len::<f32>(rows * H)?;
        if self.input.length() < bytes
            || self.output.length() < bytes
            || self.residual.is_some_and(|r| r.length() < bytes)
        {
            return Err(InferError::Dimension(
                "short affine MoE decode buffer".into(),
            ));
        }
        let logits = ex.private_f32_buffer(rows * EXPERTS, "moe_shared_router_logits")?;
        let ids = ex.private_u32_buffer(rows * K, "moe_shared_indices")?;
        let scores = ex.private_f32_buffer(rows * K, "moe_shared_scores")?;
        let hidden = ex.private_f32_buffer(rows * K * I, "moe_shared_hidden")?;
        let shared_hidden = ex.private_f32_buffer(rows * I, "moe_shared_proj_hidden")?;
        let scalar = ex.private_f32_buffer(rows, "moe_shared_gate_scalar")?;
        let w = self.weights;
        if rows == 1 {
            if !ex.encode_qwen4_dec_router(enc, self.input, &w.router, &logits, H)? {
                return Ok(false);
            }
            #[cfg(test)]
            crate::metal_backend::moe_encode::record_topk(&ids);
        } else {
            ex.encode_matmul_weight_buffers(enc, self.input, rows, H, &w.router, &logits, false)?;
        }

        #[cfg(feature = "devtools")]
        let enc = at_encoder_stage(enc, &mut stages, "selection and gate/up")?;
        enc.set_compute_pipeline_state(&p.select);
        enc.set_buffer(0, Some(self.input), 0);
        enc.set_buffer(1, Some(&logits), 0);
        bind_routed(enc, 2, &w.stacked.gate);
        bind_routed(enc, 5, &w.stacked.up);
        bind_shared(enc, 8, &shared.gate);
        bind_shared(enc, 11, &shared.up);
        enc.set_buffer(14, Some(shared.scalar), 0);
        enc.set_buffer(15, Some(&ids), 0);
        enc.set_buffer(16, Some(&scores), 0);
        enc.set_buffer(17, Some(&hidden), 0);
        enc.set_buffer(18, Some(&shared_hidden), 0);
        enc.set_buffer(19, Some(&scalar), 0);
        set_u32_bytes(enc, 20, &[I as u32, H as u32], "MoE selection")?;
        trace_dispatch_path(SELECT, rows, I, H);
        dispatch_row_groups(enc, (rows, I / 4 * 2 + 1), 256);

        #[cfg(feature = "devtools")]
        let enc = at_encoder_stage(enc, &mut stages, "down and ordered combine")?;
        enc.set_compute_pipeline_state(&p.down);
        enc.set_buffer(0, Some(&hidden), 0);
        enc.set_buffer(1, Some(&shared_hidden), 0);
        bind_routed(enc, 2, &w.stacked.down);
        bind_shared(enc, 5, &shared.down);
        enc.set_buffer(8, Some(&ids), 0);
        enc.set_buffer(9, Some(&scores), 0);
        enc.set_buffer(10, Some(&scalar), 0);
        enc.set_buffer(11, Some(self.residual.unwrap_or(self.input)), 0);
        enc.set_buffer(12, Some(self.output), 0);
        set_u32_bytes(
            enc,
            13,
            &[K as u32, u32::from(rows == 2), I as u32, H as u32],
            "MoE combine",
        )?;
        trace_dispatch_path(DOWN, rows, H, I);
        dispatch_row_groups(enc, (rows, H / 4), 288);

        #[cfg(test)]
        {
            let routes = [
                ("logits", logits.as_ref(), rows * EXPERTS),
                ("ids", ids.as_ref(), rows * K),
                ("scores", scores.as_ref(), rows * K),
                ("shared_gate", scalar.as_ref(), rows),
            ];
            crate::metal_backend::ops::shadow::save(ex, enc, &routes)?;
            crate::metal_backend::ops::shadow::save(
                ex,
                enc,
                &[
                    ("hidden", &hidden, rows * K * I),
                    ("shared_hidden", &shared_hidden, rows * I),
                ],
            )?;
            #[cfg(feature = "devtools")]
            if rows == 2 {
                crate::metal_backend::row_trace::save(ex, enc, &routes)?;
            }
        }
        Ok(true)
    }
}
