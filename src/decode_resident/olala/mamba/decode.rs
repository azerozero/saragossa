//! Single-token Mamba-3 MIMO. Each head owns its angle and cached factors.
//! Keep the standalone pipelines for prefill and for other head shapes.

use super::{
    bind, dispatch, factor_slot, pipelines, set_value, Buffer, ComputeCommandEncoderRef,
    ComputePipelineState, InferError, Layout, MLayer, MetalExecutor, OlalaFast, OlalaStateMode,
    Result, StatefulScan, SOURCE,
};

const THREADS: usize = 256;

impl Layout {
    pub(super) fn fused_decode(self, fast: OlalaFast) -> bool {
        // The legacy reductions bundle requests a different MIMO dot order.
        fast.mamba_decode
            && !fast.reductions
            && (self.p, self.n, self.rank, self.angles) == (64, 128, 4, 32)
    }
}

pub(super) struct Kernel {
    pipeline: ComputePipelineState,
    layout: Layout,
}

impl Kernel {
    pub(super) fn new(
        executor: &MetalExecutor,
        layout: Layout,
        fast: OlalaFast,
    ) -> Result<Option<Self>> {
        if !layout.fused_decode(fast) {
            return Ok(None);
        }
        // Share softplus with the staged path without changing its library.
        let source = [SOURCE, include_str!("decode.metal")].concat();
        let [pipeline] = pipelines(executor, &source, ["olala_m_decode"])?;
        let width = pipeline.thread_execution_width();
        let limit = pipeline.max_total_threads_per_threadgroup();
        if width != 32 || limit < THREADS as u64 {
            return Err(InferError::Metal(format!(
                "Olala Mamba decode requires SIMD width 32 and {THREADS} threads, got {width} and {limit}"
            )));
        }
        Ok(Some(Self { pipeline, layout }))
    }

    pub(super) fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        state: &MLayer,
        proj: &Buffer,
        scan: &StatefulScan<'_>,
        eps: f32,
        mode: OlalaStateMode,
    ) {
        debug_assert_eq!(scan.steps, 1);
        let prev = factor_slot(state.pos);
        let last = factor_slot(state.pos + 1);
        encoder.set_compute_pipeline_state(&self.pipeline);
        bind(
            encoder,
            &[
                proj,
                &state.b_norm,
                &state.c_norm,
                &state.b_bias,
                &state.c_bias,
                &state.dt_bias,
                &state.mimo_x,
                &state.mimo_z,
                &state.mimo_out,
                &state.d,
                &state.angle,
                &state.k[prev],
                &state.x[prev],
                &state.k[last],
                &state.x[last],
            ],
        );
        scan.bind_in_place(encoder, [15, 15], 16);
        set_value(
            encoder,
            17,
            &[
                self.layout.dyn_off as u32,
                u32::from(state.pos > 0),
                u32::from(mode == OlalaStateMode::Upstream),
                0,
            ],
        );
        set_value(encoder, 18, &eps);
        dispatch(encoder, (self.layout.heads, 1), THREADS);
    }
}
