//! Four single-token dispatches. The activation buffers hold slice partials
//! until the ordered reduction. No command buffer split or CPU readback.

use super::super::decode_limits::{check_pipeline, THREADS};
use super::{
    bind, compile_library, dispatch, pipeline, set_value, Buffer, ComputeCommandEncoderRef,
    ComputePipelineState, Dims, Layer, MetalExecutor, MetalLinearWeightBuffers, OlalaMoeMetal,
    Pass, Result, Scratch, SOURCE,
};

const ROUTED_SLICE: usize = 32;
const SHARED_SLICE: usize = 16;

pub(super) struct Kernels {
    project: ComputePipelineState,
    experts: ComputePipelineState,
    reduce: ComputePipelineState,
    finish: ComputePipelineState,
}

impl Kernels {
    pub(super) fn new(executor: &MetalExecutor) -> Result<Self> {
        // Keep the original Metal library byte-for-byte unchanged, even on
        // machines without device-scope fences in the runtime compiler.
        let source = [SOURCE, "\n", include_str!("decode.metal")].concat();
        let device = executor.device();
        let library = compile_library(device, &source, false, "Olala fused MoE decode")?;
        let checked = |name| -> Result<_> {
            let kernel = pipeline(&library, device, name)?;
            check_pipeline(
                name,
                kernel.thread_execution_width(),
                kernel.max_total_threads_per_threadgroup(),
            )?;
            Ok(kernel)
        };
        Ok(Self {
            project: checked("olala_decode_project")?,
            experts: checked("olala_decode_experts")?,
            reduce: checked("olala_decode_reduce")?,
            finish: checked("olala_decode_finish")?,
        })
    }
}

impl Dims {
    fn slice_counts(self) -> [usize; 2] {
        [
            self.top_k * (self.inter / ROUTED_SLICE),
            self.shared_inter / SHARED_SLICE,
        ]
    }

    /// Fused decode needs room for slice partials in both activation buffers.
    /// - `routed_rows * top_k * inter >= top_k * (inter / ROUTED_SLICE) * latent`
    /// - `shared_rows * shared_inter >= (shared_inter / SHARED_SLICE) * hidden`
    pub(super) fn activation_rows(self, rows: usize, fused: bool) -> [usize; 2] {
        if !fused || self.fused_grid(Pass::Decode).is_none() {
            return [rows; 2];
        }
        [
            rows.max(self.latent.div_ceil(ROUTED_SLICE)),
            rows.max(self.hidden.div_ceil(SHARED_SLICE)),
        ]
    }

    /// One SIMD group selects from eight scores per lane. Weight rows
    /// start at a four-element boundary. Slices have no masked columns.
    fn fused_grid(self, pass: Pass) -> Option<[usize; 4]> {
        if pass != Pass::Decode
            || !(1..=2048).contains(&self.hidden)
            || !(1..=512).contains(&self.latent)
            || !self.hidden.is_multiple_of(4)
            || !self.latent.is_multiple_of(4)
            || !(1..=256).contains(&self.experts)
            || !(1..=self.experts.min(8)).contains(&self.top_k)
            || self.inter == 0
            || self.shared_inter == 0
            || !self.inter.is_multiple_of(ROUTED_SLICE)
            || !self.shared_inter.is_multiple_of(SHARED_SLICE)
            || self.inter > u32::MAX as usize / self.top_k
            || self.shared_inter > u32::MAX as usize
        {
            return None;
        }
        Some([
            (self.latent + self.experts).div_ceil(8),
            self.slice_counts().iter().sum(),
            self.latent.div_ceil(32) + self.hidden.div_ceil(32),
            self.hidden.div_ceil(8),
        ])
    }
}

pub(super) struct Plan<'a> {
    kernels: &'a Kernels,
    layer: &'a Layer,
    matrices: [&'a Buffer; 4],
    bf16: [u32; 4],
    groups: [usize; 4],
}

impl OlalaMoeMetal {
    pub(super) fn fused_plan<'a>(&'a self, pass: Pass, w: &'a Layer) -> Option<Plan<'a>> {
        let kernels = self.kernels.fused.as_ref()?;
        let groups = self.dims.fused_grid(pass)?;
        if w.experts.affine.is_some() {
            return None;
        }
        fn dense(matrix: &MetalLinearWeightBuffers) -> Option<(&Buffer, u32)> {
            match matrix {
                MetalLinearWeightBuffers::DenseBf16 { rhs, .. } => Some((rhs, 1)),
                MetalLinearWeightBuffers::Dense { rhs, .. } => Some((rhs, 0)),
                _ => None,
            }
        }
        let (down, d) = dense(&w.down)?;
        let (up, u) = dense(&w.up)?;
        let (fc1, i) = dense(&w.fc_1)?;
        let (fc2, o) = dense(&w.fc_2)?;
        Some(Plan {
            kernels,
            layer: w,
            matrices: [down, up, fc1, fc2],
            bf16: [d, u, i, o],
            groups,
        })
    }

    #[cfg(test)]
    pub(in super::super) fn fused_steps(
        &self,
        pass: Pass,
        layer: usize,
    ) -> Option<&'static [&'static str]> {
        self.fused_plan(pass, self.layers.get(layer)?)?;
        Some(&[
            "MoE.0 geodesic + down + logits",
            "MoE.1 top-k + routed + shared",
            "MoE.2 reduce slices",
            "MoE.3 up + geodesic",
        ])
    }

    pub(super) fn encode_fused(
        &self,
        encoder: &ComputeCommandEncoderRef,
        layer: usize,
        plan: Plan<'_>,
        [x, y, out]: [&Buffer; 3],
        s: &Scratch,
    ) -> Result<()> {
        let (d, w) = (self.dims, plan.layer);
        let [down, up, fc1, fc2] = plan.matrices;
        let [down_bf16, up_bf16, fc1_bf16, fc2_bf16] = plan.bf16;
        let shape = [
            d.hidden as u32,
            d.latent as u32,
            d.experts as u32,
            d.top_k as u32,
        ];
        let geo = |(scale, bias)| [scale, bias, (layer + 1) as f32, std::f32::consts::FRAC_PI_4];

        // The grouping offsets are idle in decode. Reset the first word
        // for the final rotation's last-group counter on every layer.
        if self.step(0) {
            encoder.set_compute_pipeline_state(&plan.kernels.project);
            bind(
                encoder,
                &[x, y, down, &w.gate, &s.mid, &s.latent, &s.trace, &s.offsets],
            );
            set_value(encoder, 8, &shape);
            set_value(encoder, 9, &geo(w.geo[0]));
            set_value(encoder, 10, &down_bf16);
            dispatch(encoder, (plan.groups[0], 1), THREADS);
        }
        if self.step(1) {
            encoder.set_compute_pipeline_state(&plan.kernels.experts);
            bind(
                encoder,
                &[
                    &s.mid,
                    &s.latent,
                    &s.trace,
                    &w.expert_bias,
                    &w.experts.w_in,
                    &w.experts.w_out,
                    fc1,
                    fc2,
                    &s.h,
                    &s.shared_h,
                    &s.ids,
                    &s.weights,
                ],
            );
            set_value(encoder, 12, &shape);
            set_value(encoder, 13, &[d.inter as u32, d.shared_inter as u32]);
            set_value(
                encoder,
                14,
                &[u32::from(w.experts.bf16), fc1_bf16, fc2_bf16, 0],
            );
            set_value(encoder, 15, &self.scale);
            dispatch(encoder, (plan.groups[1], 1), THREADS);
            #[cfg(test)]
            if let Some(capture) = &self.route_capture {
                self.record_routes(s, encoder, layer, 1, capture)?;
            }
        }
        if self.step(2) {
            encoder.set_compute_pipeline_state(&plan.kernels.reduce);
            bind(encoder, &[&s.h, &s.shared_h, &s.routed_latent, &s.shared]);
            set_value(encoder, 4, &shape);
            set_value(encoder, 5, &d.slice_counts().map(|n| n as u32));
            dispatch(encoder, (plan.groups[2], 1), THREADS);
        }
        if self.step(3) {
            encoder.set_compute_pipeline_state(&plan.kernels.finish);
            bind(
                encoder,
                &[
                    &s.mid,
                    &s.routed_latent,
                    up,
                    &s.shared,
                    &s.routed,
                    &s.offsets,
                    out,
                ],
            );
            set_value(encoder, 7, &shape);
            set_value(encoder, 8, &geo(w.geo[1]));
            set_value(encoder, 9, &up_bf16);
            dispatch(encoder, (plan.groups[3], 1), THREADS);
            #[cfg(test)]
            if self.only.get().is_none() {
                self.fused_tails.set(self.fused_tails.get() + 1);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
