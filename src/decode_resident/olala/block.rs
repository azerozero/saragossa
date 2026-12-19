//! Complete Olala blocks on Metal. Resident and timed passes share the
//! same layer walk and residuals. Only submission boundaries differ.

use std::sync::Arc;

use metal::{Buffer, CommandQueueRef, ComputeCommandEncoderRef, MTLResourceOptions};

use super::mamba::OlalaMambaMetal;
use super::moe::{self, OlalaMoeMetal};
use super::{OlalaAttnMetal, OlalaFast};
#[cfg(test)]
use crate::metal_backend::{
    command_buffer_gpu_ns, read_f32_buffer, write_f32_buffer, EncoderStageHook,
};
use crate::metal_backend::{
    commit_and_wait, EncoderEndGuard, MetalExecutor, ScratchLease, ScratchLifetime, ScratchPool,
};
use crate::olala_ref::OlalaReference;
#[cfg(test)]
use crate::Tensor;
use crate::{InferError, Result};

#[cfg(test)]
pub(super) type Timings = std::collections::BTreeMap<&'static str, u64>;

/// An ordinary chunk keeps one encoder through the head. The profiler
/// submits a command buffer per stage and waits before reading the clock.
pub(super) enum Execution<'a> {
    Resident(&'a ComputeCommandEncoderRef),
    #[cfg(test)]
    Profile(&'a CommandQueueRef, &'a mut Timings),
}

impl Execution<'_> {
    pub(super) fn submit(
        queue: &CommandQueueRef,
        #[cfg(test)] timings: Option<&mut Timings>,
        encode: impl FnOnce(&mut Execution<'_>) -> Result<()>,
    ) -> Result<()> {
        #[cfg(test)]
        if let Some(acc) = timings {
            return encode(&mut Execution::Profile(queue, acc));
        }
        let cb = queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        encode(&mut Execution::Resident(guard.encoder()))?;
        guard.end();
        commit_and_wait(cb)
    }

    pub(super) fn stage(
        &mut self,
        _label: &'static str,
        encode: impl FnOnce(&ComputeCommandEncoderRef) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Resident(e) => encode(e),
            #[cfg(test)]
            Self::Profile(queue, acc) => {
                let cb = queue.new_command_buffer();
                let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
                encode(guard.encoder())?;
                guard.end();
                commit_and_wait(cb)?;
                *acc.entry(_label).or_default() += command_buffer_gpu_ns(cb);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
pub(crate) struct BlockOutput {
    pub(crate) hidden: Tensor,
    pub(crate) routes: Vec<Vec<usize>>,
    pub(crate) margins: Vec<f32>,
}

pub(crate) struct OlalaBlocksMetal {
    pub(super) v: OlalaAttnMetal,
    pub(super) m: OlalaMambaMetal,
    pub(super) moe: OlalaMoeMetal,
    pub(super) pool: ScratchPool,
    hidden: usize,
    layers: usize,
    #[cfg(test)]
    pub(super) trace_routes: Option<Vec<(Vec<usize>, f32)>>,
    #[cfg(test)]
    last_trace: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
}

impl OlalaBlocksMetal {
    pub(crate) fn new(reference: &OlalaReference, rows: usize, fast: OlalaFast) -> Result<Self> {
        // Each row contributes a log position to a single 4 KiB set_bytes.
        if rows == 0 || rows > super::MAX_ROWS {
            return Err(InferError::Config(format!(
                "olala Metal: chunk of {rows} tokens outside [1, {}]",
                super::MAX_ROWS
            )));
        }
        let c = &reference.checkpoint().config;
        let executor = Arc::new(MetalExecutor::new()?);
        let v = OlalaAttnMetal::with_executor(executor.clone(), reference, rows, fast)?;
        let m = OlalaMambaMetal::with_executor(executor.clone(), reference, rows, fast)?;
        let moe = OlalaMoeMetal::new(executor, reference, rows, fast)?;
        let mut pool = ScratchPool::default();
        // The two kinds of mixer never overlap. Reserve their common roles
        // before submission so neither can grow a slot mid-command-buffer.
        let [proj, q] = m.scratch_widths();
        for (label, width) in [
            ("mixer.proj", proj.max(v.layout.stride)),
            ("mixer.q", q.max(v.layout.heads * v.layout.d)),
        ] {
            pool.lease::<f32>(
                v.executor.device(),
                ScratchLifetime::Layer,
                label,
                MTLResourceOptions::StorageModePrivate,
                [rows, width],
            )?;
        }
        Ok(Self {
            v,
            m,
            moe,
            pool,
            hidden: c.hidden,
            layers: c.layer_kinds.len(),
            #[cfg(test)]
            trace_routes: None,
            #[cfg(test)]
            last_trace: None,
        })
    }

    fn activation(
        &mut self,
        lifetime: ScratchLifetime,
        label: &'static str,
    ) -> Result<ScratchLease> {
        self.pool.lease::<f32>(
            self.v.executor.device(),
            lifetime,
            label,
            MTLResourceOptions::StorageModeShared,
            [self.v.rows, self.hidden],
        )
    }

    /// The embedding is the first residual. Layer 1 can overwrite it once
    /// layer 0 has finished its mixer and both geodesics.
    pub(super) fn residuals(&mut self) -> Result<[ScratchLease; 2]> {
        Ok([
            self.activation(ScratchLifetime::Chunk, "residual.even")?,
            self.activation(ScratchLifetime::Chunk, "residual.odd")?,
        ])
    }

    pub(super) fn encode_layers<'a>(
        &mut self,
        pass: &mut Execution<'_>,
        io: &'a [ScratchLease; 2],
        rows: usize,
    ) -> Result<&'a Buffer> {
        for layer in 0..self.layers {
            let src = &io[layer % 2];
            let dst = &io[(layer + 1) % 2];
            let y = self.activation(ScratchLifetime::Layer, "mixer.y")?;
            self.mixer(pass, layer, [src, &y], rows)?;
            let scratch = self.moe.scratch(&mut self.pool)?;
            self.tail(pass, layer, [src, &y, dst], rows, &scratch)?;
        }
        Ok(&io[self.layers % 2])
    }

    fn mixer(
        &mut self,
        pass: &mut Execution<'_>,
        layer: usize,
        io: [&Buffer; 2],
        rows: usize,
    ) -> Result<()> {
        let label = if self.v.is_attention(layer) { "V" } else { "M" };
        #[cfg(test)]
        if let Execution::Profile(queue, acc) = pass {
            if self.trace_routes.is_none() {
                let first = if label == "V" {
                    "V.0 in_proj"
                } else {
                    "M.0 in_proj"
                };
                // Sum the substeps. Replaying a whole mixer advances state twice.
                return crate::metal_backend::time_encoder_stages(
                    queue,
                    first,
                    |step, ns| {
                        *acc.entry(step).or_default() += ns;
                        *acc.entry(label).or_default() += ns;
                    },
                    |e, stages| self.encode_mixer(e, layer, io, rows, Some(stages)),
                );
            }
        }
        pass.stage(label, |e| {
            self.encode_mixer(
                e,
                layer,
                io,
                rows,
                #[cfg(test)]
                None,
            )
        })
    }

    #[cfg_attr(not(test), allow(clippy::needless_lifetimes))]
    fn encode_mixer<'a>(
        &mut self,
        e: &'a ComputeCommandEncoderRef,
        layer: usize,
        io: [&Buffer; 2],
        rows: usize,
        #[cfg(test)] stages: Option<&mut EncoderStageHook<'a, '_>>,
    ) -> Result<()> {
        if self.v.is_attention(layer) {
            let scratch = self.v.scratch(&mut self.pool)?;
            self.v.encode(
                e,
                layer,
                io,
                &scratch,
                rows,
                #[cfg(test)]
                stages,
            )
        } else {
            let scratch = self.m.scratch(&mut self.pool)?;
            self.m.encode(
                e,
                layer,
                io,
                &scratch,
                rows,
                #[cfg(test)]
                stages,
            )
        }
    }

    fn tail(
        &mut self,
        pass: &mut Execution<'_>,
        layer: usize,
        io: [&Buffer; 3],
        rows: usize,
        scratch: &moe::Scratch,
    ) -> Result<()> {
        let encode = |e: &ComputeCommandEncoderRef| self.moe.encode(e, layer, io, scratch, rows);
        #[cfg(test)]
        if matches!(pass, Execution::Profile(..)) && self.trace_routes.is_none() {
            // Measure the stateless substeps separately from the whole tail.
            const STEPS: [&str; 8] = [
                "MoE.0 geodesic",
                "MoE.1 router",
                "MoE.2 down",
                "MoE.3 experts in",
                "MoE.4 experts out",
                "MoE.5 up",
                "MoE.6 shared",
                "MoE.7 geodesic",
            ];
            for (k, name) in STEPS.into_iter().enumerate() {
                self.moe.only.set(Some(k as u32));
                let result = pass.stage(name, encode);
                self.moe.only.set(None);
                result?;
            }
        }
        pass.stage("MoE", encode)?;
        #[cfg(test)]
        if matches!(pass, Execution::Profile(..)) {
            if let Some(routes) = &mut self.trace_routes {
                routes.push(self.moe.route(scratch)?);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl OlalaBlocksMetal {
    fn rows<'a>(&self, x: &'a Tensor) -> Result<std::slice::ChunksExact<'a, f32>> {
        let (_, width) = x.as_matrix()?;
        if width != self.hidden {
            return Err(InferError::Shape(format!("olala Metal: width {width}")));
        }
        Ok(x.data().chunks_exact(width))
    }

    pub(crate) fn block(&mut self, layer: usize, x: &Tensor) -> Result<BlockOutput> {
        self.run_rows(layer, x, None)
    }

    pub(crate) fn finish(&mut self, layer: usize, x: &Tensor, y: &Tensor) -> Result<BlockOutput> {
        if x.shape() != y.shape() {
            return Err(InferError::Shape("olala Metal: shapes diverge".into()));
        }
        self.run_rows(layer, x, Some(y))
    }

    /// The tail-only oracle supplies the mixer output for each token.
    fn run_rows(
        &mut self,
        layer: usize,
        x: &Tensor,
        supplied: Option<&Tensor>,
    ) -> Result<BlockOutput> {
        let rows = self.rows(x)?;
        let count = rows.len();
        let mut hidden = Vec::with_capacity(count * self.hidden);
        let mut routes = Vec::with_capacity(count);
        let mut margins = Vec::with_capacity(count);
        let queue = self.v.queue.clone();
        let [input, out] = self.residuals()?;
        let y = self.activation(ScratchLifetime::Layer, "mixer.y")?;
        let scratch = self.moe.scratch(&mut self.pool)?;
        for (t, row) in rows.enumerate() {
            write_f32_buffer(&input, row)?;
            if let Some(supplied) = supplied {
                write_f32_buffer(&y, &supplied.data()[t * self.hidden..(t + 1) * self.hidden])?;
            }
            Execution::submit(&queue, None, |pass| {
                if supplied.is_none() {
                    self.mixer(pass, layer, [&input, &y], 1)?;
                }
                self.tail(pass, layer, [&input, &y, &out], 1, &scratch)
            })?;
            let (route, margin) = self.moe.route(&scratch)?;
            hidden.extend(read_f32_buffer(&out, self.hidden)?);
            routes.push(route);
            margins.push(margin);
        }
        self.last_trace = Some(self.moe.router_trace(&scratch)?);
        Ok(BlockOutput {
            hidden: Tensor::from_vec(vec![count, self.hidden], hidden)?,
            routes,
            margins,
        })
    }

    pub(crate) fn router_trace(&mut self) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        self.last_trace
            .take()
            .ok_or_else(|| InferError::Metal("no block trace".into()))
    }

    pub(crate) fn forward(&mut self, x: &Tensor) -> Result<Tensor> {
        let rows = self.rows(x)?;
        let count = rows.len();
        let queue = self.v.queue.clone();
        let io = self.residuals()?;
        let mut hidden = Vec::with_capacity(count * self.hidden);
        for row in rows {
            write_f32_buffer(&io[0], row)?;
            Execution::submit(&queue, None, |pass| {
                self.encode_layers(pass, &io, 1).map(drop)
            })?;
            hidden.extend(read_f32_buffer(&io[self.layers % 2], self.hidden)?);
        }
        Tensor::from_vec(vec![count, self.hidden], hidden)
    }
}
