//! Three-dispatch affine SwiGLU MoE for a single token or a pair of
//! verification rows. The model decides which calls are decode work.

mod storage;

use crate::metal_backend::byte_helpers::{byte_len, set_u32_bytes};
use crate::metal_backend::eligibility::{can_use_dense_qmv_fast, can_use_fast_gather_qmv};
use crate::metal_backend::flags::{
    fused_shared_gate_up_enabled, moe_shared_u8_override, topk8_fast_enabled,
};
use crate::metal_backend::matmul_select::AffineMatmulKernel;
use crate::metal_backend::matmul_u8::U8TiledWeight;
use crate::metal_backend::scratch::{RowBuffer, RowScratch};
#[cfg(feature = "devtools")]
use crate::metal_backend::{at_encoder_stage, EncoderStageHook};
use crate::metal_backend::{
    compile_library, dispatch_row_groups, pipeline, profile_dispatch_shape, trace_dispatch_path,
    DispatchProfileShape, MetalExecutor, MetalLinearWeightBuffers, MetalMoeSharedWeights,
    ScratchPool, StackedAffineBuffers,
};
use crate::{runtime_flags, InferError, Result};
use metal::{Buffer, BufferRef, ComputeCommandEncoderRef, ComputePipelineState, Device};

const H: usize = 2048;
const I: usize = 512;
const EXPERTS: usize = 256;
const K: usize = 8;
const SELECT: &str = "moe_select_swiglu";
const DOWN: [&str; 2] = ["moe_down_combine", "moe_down_combine_verify"];

#[derive(Debug)]
pub(in crate::metal_backend) struct Pipelines {
    select: ComputePipelineState,
    down: [ComputePipelineState; 2],
}

impl Pipelines {
    pub(in crate::metal_backend) fn new(
        device: &Device,
        dense: &ComputePipelineState,
    ) -> Result<Self> {
        // NOTE: Keep the default library and its cache key unchanged. Reuse
        // the scalar u8 implementation and the executor's fast-math policy.
        let source = concat!(
            include_str!("../../moe_shared/shared_u8.metal"),
            "\n",
            include_str!("decode.metal")
        );
        let lib = compile_library(device, source, true, "affine MoE decode")?;
        let kernels = Self {
            select: pipeline(&lib, device, SELECT)?,
            down: [
                pipeline(&lib, device, DOWN[0])?,
                pipeline(&lib, device, DOWN[1])?,
            ],
        };
        for (p, threads) in [
            (dense, 32),
            (&kernels.select, 256),
            (&kernels.down[0], 288),
            (&kernels.down[1], 288),
        ] {
            if p.thread_execution_width() != 32 || p.max_total_threads_per_threadgroup() < threads {
                return Err(InferError::Metal(
                    "unsupported MoE decode threadgroup".into(),
                ));
            }
        }
        Ok(kernels)
    }
}

/// The first specialization uses eight routing SIMD groups and one shared
/// group. Other geometries must keep the original gather and combine.
#[derive(Clone, Copy)]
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
    (w.bits, w.group_size, w.experts, w.out_dim, w.in_dim) == (4, 64, EXPERTS, n, k)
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

pub(in crate::metal_backend) struct Scratch {
    pub(in crate::metal_backend) logits: RowBuffer,
    pub(in crate::metal_backend) ids: RowBuffer,
    pub(in crate::metal_backend) scores: RowBuffer,
    pub(in crate::metal_backend) hidden: RowBuffer,
    pub(in crate::metal_backend) shared_hidden: RowBuffer,
    pub(in crate::metal_backend) scalar: RowBuffer,
}

impl Scratch {
    pub(in crate::metal_backend) fn new(
        ex: &MetalExecutor,
        rows: usize,
        pool: Option<&mut ScratchPool>,
    ) -> Result<Self> {
        let mut scratch = RowScratch { executor: ex, pool };
        let role = |single, pair| if rows == 1 { single } else { pair };
        Ok(Self {
            logits: scratch.f32(
                [rows, EXPERTS],
                role("moe_shared_router_logits", "moe_shared_rows_router_logits"),
            )?,
            ids: scratch.u32(
                [rows, K],
                role("moe_shared_indices", "moe_shared_rows_indices"),
            )?,
            scores: scratch.f32(
                [rows, K],
                role("moe_shared_scores", "moe_shared_rows_scores"),
            )?,
            hidden: scratch.f32(
                [rows * K, I],
                role("moe_shared_hidden", "moe_shared_rows_hidden"),
            )?,
            shared_hidden: scratch.f32(
                [rows, I],
                role("moe_shared_proj_hidden", "moe_shared_rows_proj_hidden"),
            )?,
            scalar: scratch.f32(
                [rows, 1],
                role("moe_shared_gate_scalar", "moe_shared_rows_gate_scalar"),
            )?,
        })
    }
}

fn decline(rows: usize, reason: &str) -> bool {
    // Implicit builds already warn once. Ineligible shapes are routine.
    if runtime_flags::qwen4_moe_decode_override() != Some(true) {
        return false;
    }
    static SINGLE: std::sync::Once = std::sync::Once::new();
    static PAIR: std::sync::Once = std::sync::Once::new();
    let warned = if rows == 1 { &SINGLE } else { &PAIR };
    warned.call_once(|| {
        stderrln!("saragossa: Qwen4 MoE decode declined for {rows} row(s), {reason}");
    });
    false
}

/// Check immutable checkpoint layouts once, before choosing the session's
/// default route. The executor is built before the weights are loaded.
pub(crate) fn available<'a>(
    ex: &MetalExecutor,
    hidden: usize,
    top_k: usize,
    mut layers: impl Iterator<Item = &'a MetalMoeSharedWeights>,
) -> bool {
    ex.moe_decode.is_some()
        && hidden == H
        && top_k == K
        && layers.all(|w| Shared::from_weights(w).is_some())
}

impl<'a> Shared<'a> {
    fn from_weights(w: &'a MetalMoeSharedWeights) -> Option<Self> {
        let s = &w.stacked;
        if !routed_view(&s.gate, I, H) || !routed_view(&s.up, I, H) || !routed_view(&s.down, H, I) {
            return None;
        }
        let dense = |weight: &'a MetalLinearWeightBuffers, n| match weight {
            MetalLinearWeightBuffers::Dense {
                rhs,
                in_dim: H,
                out_dim,
                ..
            } if *out_dim == n => Some(rhs.as_ref()),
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
            if (view.n, view.k, view.gs) != (n, k, 128) {
                return None;
            }
        }
        Some(shared)
    }
}

impl<'a> Decode<'a> {
    fn eligible(&self, ex: &MetalExecutor, rows: usize) -> Option<Shared<'a>> {
        let s = &self.weights.stacked;
        if self.hidden != H
            || self.top_k != K
            || ex.shared_u8.is_none()
            || moe_shared_u8_override() == Some(false)
            || !fused_shared_gate_up_enabled()
            || !topk8_fast_enabled()
            || !can_use_dense_qmv_fast(rows, H, EXPERTS)
            || !ex.can_use_fast_gather_pair_qmv(rows, &s.gate, &s.up)
            || !can_use_fast_gather_qmv(rows * K, &s.down)
        {
            return None;
        }
        let shared = Shared::from_weights(self.weights)?;
        for view in [&shared.gate, &shared.up, &shared.down] {
            match ex.select_resident_affine_matmul_kernel(rows, view.k, view.n, 128, 8, false) {
                AffineMatmulKernel::FastQmvU8 => {}
                AffineMatmulKernel::Qmm2 if rows == 2 => {}
                _ => return None,
            }
        }
        Some(shared)
    }

    /// One selector for the model and synthetic gates. Only a clean decline
    /// may enter the legacy encoder. Drafts retain their original router policy.
    // NOTE: The hook ties the encoder lifetime to the profiler only with devtools.
    // An expect attribute would be unfulfilled in that configuration.
    #[allow(clippy::needless_lifetimes)]
    pub(crate) fn encode<'encoder>(
        self,
        ex: &MetalExecutor,
        enc: &'encoder ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        resident: bool,
        mut pool: Option<&mut ScratchPool>,
        #[cfg(feature = "devtools")] mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<()> {
        if runtime_flags::qwen4_moe_decode(ex.moe_decode.is_some())
            && self.try_encode(
                ex,
                enc,
                pool.as_deref_mut(),
                #[cfg(feature = "devtools")]
                stages.as_deref_mut(),
            )?
        {
            return Ok(());
        }
        if let Some(residual) = self.residual {
            ex.encode_moe_shared_buffers_verify_rows(
                enc,
                owned,
                self.input,
                residual,
                self.output,
                2,
                self.hidden,
                self.weights,
                self.top_k,
                true,
                pool,
                #[cfg(feature = "devtools")]
                stages,
            )
        } else {
            ex.encode_moe_shared_buffers_staged(
                enc,
                owned,
                self.input,
                None,
                self.output,
                self.hidden,
                self.weights,
                self.top_k,
                resident,
                #[cfg(feature = "devtools")]
                stages,
            )
        }
    }

    /// A decline leaves the encoder untouched. After the router has dispatched,
    /// errors propagate to the owner of the command buffer.
    // NOTE: The named lifetime is only required by the optional devtools hook.
    #[allow(clippy::needless_lifetimes)]
    fn try_encode<'encoder>(
        self,
        ex: &MetalExecutor,
        enc: &'encoder ComputeCommandEncoderRef,
        pool: Option<&mut ScratchPool>,
        #[cfg(feature = "devtools")] mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<bool> {
        let rows = if self.residual.is_some() { 2 } else { 1 };
        storage::validate(ex, self.weights, self.hidden, self.top_k)?;
        let bytes = byte_len::<f32>(crate::metal_backend::dimensions::checked_len(
            rows,
            self.hidden,
            "MoE activation",
        )?)?;
        if self.input.length() < bytes
            || self.output.length() < bytes
            || self.residual.is_some_and(|r| r.length() < bytes)
        {
            return Err(InferError::Dimension(
                "short affine MoE decode buffer".into(),
            ));
        }
        let Some(p) = &ex.moe_decode else {
            return Ok(decline(rows, "optional library or shared u8 unavailable"));
        };
        #[cfg(test)]
        if crate::metal_backend::forced_topk_pending() {
            return Ok(false);
        }
        if rows == 1
            && (!runtime_flags::qwen4_dec_topk_par()
                || !runtime_flags::qwen4_dec_combine_fused()
                || !runtime_flags::qwen4_dec_router_wide())
        {
            return Ok(decline(rows, "single-row kernel disabled"));
        }
        if rows == 2
            && (runtime_flags::moe_verify_tail_level() != 2
                || runtime_flags::moe_verify_shared_fused_max_rows() < rows)
        {
            return Ok(decline(rows, "verification tail or shared fusion disabled"));
        }
        let Some(shared) = self.eligible(ex, rows) else {
            return Ok(decline(
                rows,
                "incompatible layout, kernel profile or fusion switches",
            ));
        };
        let scratch = Scratch::new(ex, rows, pool)?;
        let logits = &scratch.logits;
        let w = self.weights;
        if rows == 1 {
            if !ex.encode_qwen4_dec_router(enc, self.input, &w.router, logits, H)? {
                return Ok(decline(rows, "router unavailable"));
            }
            #[cfg(test)]
            crate::metal_backend::moe_encode::record_topk(&scratch.ids);
        } else {
            ex.encode_matmul_weight_buffers(enc, self.input, rows, H, &w.router, logits, false)?;
        }

        #[cfg(feature = "devtools")]
        let enc = at_encoder_stage(enc, &mut stages, "selection and gate/up")?;
        self.select(enc, p, &shared, &scratch, rows)?;
        #[cfg(feature = "devtools")]
        let enc = at_encoder_stage(enc, &mut stages, "down and ordered combine")?;
        self.down(enc, p, &shared, &scratch, rows)?;
        #[cfg(all(test, feature = "devtools"))]
        if rows == 2 {
            crate::metal_backend::row_trace::save(
                ex,
                enc,
                &[
                    ("logits", logits.as_ref(), rows * EXPERTS),
                    ("ids", scratch.ids.as_ref(), rows * K),
                    ("scores", scratch.scores.as_ref(), rows * K),
                    ("shared_gate", scratch.scalar.as_ref(), rows),
                ],
            )?;
        }
        Ok(true)
    }

    fn select(
        &self,
        enc: &ComputeCommandEncoderRef,
        p: &Pipelines,
        shared: &Shared<'_>,
        scratch: &Scratch,
        rows: usize,
    ) -> Result<()> {
        enc.set_compute_pipeline_state(&p.select);
        enc.set_buffer(0, Some(self.input), 0);
        enc.set_buffer(1, Some(&scratch.logits), 0);
        bind_routed(enc, 2, &self.weights.stacked.gate);
        bind_routed(enc, 5, &self.weights.stacked.up);
        bind_shared(enc, 8, &shared.gate);
        bind_shared(enc, 11, &shared.up);
        enc.set_buffer(14, Some(shared.scalar), 0);
        enc.set_buffer(15, Some(&scratch.ids), 0);
        enc.set_buffer(16, Some(&scratch.scores), 0);
        enc.set_buffer(17, Some(&scratch.hidden), 0);
        enc.set_buffer(18, Some(&scratch.shared_hidden), 0);
        enc.set_buffer(19, Some(&scratch.scalar), 0);
        set_u32_bytes(enc, 20, &[I as u32, H as u32], "MoE selection")?;
        profile_dispatch_shape(DispatchProfileShape::gather(SELECT, rows, K, H, I, 64, 4));
        trace_dispatch_path(SELECT, rows, I, H);
        dispatch_row_groups(enc, (rows, I / 4 * 2 + 1), 256);

        Ok(())
    }

    fn down(
        &self,
        enc: &ComputeCommandEncoderRef,
        p: &Pipelines,
        shared: &Shared<'_>,
        scratch: &Scratch,
        rows: usize,
    ) -> Result<()> {
        enc.set_compute_pipeline_state(&p.down[rows - 1]);
        enc.set_buffer(0, Some(&scratch.hidden), 0);
        enc.set_buffer(1, Some(&scratch.shared_hidden), 0);
        bind_routed(enc, 2, &self.weights.stacked.down);
        bind_shared(enc, 5, &shared.down);
        enc.set_buffer(8, Some(&scratch.ids), 0);
        enc.set_buffer(9, Some(&scratch.scores), 0);
        enc.set_buffer(10, Some(&scratch.scalar), 0);
        enc.set_buffer(11, Some(self.residual.unwrap_or(self.input)), 0);
        enc.set_buffer(12, Some(self.output), 0);
        set_u32_bytes(
            enc,
            13,
            &[K as u32, u32::from(rows == 2), I as u32, H as u32],
            "MoE combine",
        )?;
        let kind = DOWN[rows - 1];
        profile_dispatch_shape(DispatchProfileShape::gather(kind, rows, K, I, H, 64, 4));
        trace_dispatch_path(kind, rows, H, I);
        dispatch_row_groups(enc, (rows, H / 4), 288);

        Ok(())
    }

    /// Inject logits or down inputs directly, bypassing upstream arithmetic.
    #[cfg(test)]
    pub(in crate::metal_backend) fn fixture(
        &self,
        ex: &MetalExecutor,
        enc: &ComputeCommandEncoderRef,
        scratch: &Scratch,
        select: bool,
    ) -> Result<()> {
        let rows = if self.residual.is_some() { 2 } else { 1 };
        let p = ex
            .moe_decode
            .as_ref()
            .ok_or_else(|| InferError::Metal("missing MoE pipelines".into()))?;
        let shared = self
            .eligible(ex, rows)
            .ok_or_else(|| InferError::Shape("ineligible MoE fixture".into()))?;
        if select {
            self.select(enc, p, &shared, scratch, rows)
        } else {
            self.down(enc, p, &shared, scratch, rows)
        }
    }
}
