//! Complete Olala blocks on Metal. Resident and timed passes share the
//! same layer walk and residuals. Only submission boundaries differ.

use std::sync::Arc;

use metal::{Buffer, CommandQueueRef, ComputeCommandEncoderRef, MTLResourceOptions};

use super::mamba::OlalaMambaMetal;
use super::moe::{self, OlalaMoeMetal};
use super::{OlalaAttnMetal, OlalaFast, Pass};
use crate::metal_backend::{
    commit_and_wait, EncoderEndGuard, MetalExecutor, ScratchLease, ScratchPool,
};
#[cfg(test)]
use crate::metal_backend::{
    read_f32_buffer, time_encoder_stages, write_f32_buffer, EncoderStageHook,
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
    pub(super) fn submit<T>(
        queue: &CommandQueueRef,
        #[cfg(test)] timings: Option<&mut Timings>,
        encode: impl FnOnce(&mut Execution<'_>) -> Result<T>,
    ) -> Result<T> {
        #[cfg(test)]
        if let Some(acc) = timings {
            return encode(&mut Execution::Profile(queue, acc));
        }
        let cb = queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        let output = encode(&mut Execution::Resident(guard.encoder()))?;
        guard.end();
        commit_and_wait(cb)?;
        Ok(output)
    }

    pub(super) fn stage(
        &mut self,
        _label: &'static str,
        encode: impl FnOnce(&ComputeCommandEncoderRef) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Resident(e) => encode(e),
            #[cfg(test)]
            Self::Profile(queue, acc) => time_encoder_stages(
                queue,
                _label,
                |label, ns| *acc.entry(label).or_default() += ns,
                |e, _| encode(e),
            ),
        }
    }
}

/// Residual `[T, hidden]`, chosen experts and router margin per token.
#[cfg(test)]
pub(crate) struct BlockOutput {
    pub(crate) hidden: Tensor,
    pub(crate) routes: Vec<Vec<usize>>,
    pub(crate) margins: Vec<f32>,
}

/// V and M mixers, geodesics and MoE tails for one resident Olala session.
pub(crate) struct OlalaBlocksMetal {
    pub(super) v: OlalaAttnMetal,
    pub(super) m: OlalaMambaMetal,
    pub(super) moe: OlalaMoeMetal,
    pub(super) pool: ScratchPool,
    hidden: usize,
    /// Experts and router margin of row zero in each profiled layer.
    #[cfg(test)]
    pub(super) trace_routes: Option<Vec<(Vec<usize>, f32)>>,
    #[cfg(test)]
    last_trace: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    #[cfg(test)]
    pub(super) tail_leases: usize,
}

impl OlalaBlocksMetal {
    /// Loads all layers and reserves block scratch for up to `rows` tokens
    /// per pass. The KV ring holds `window + rows` positions and `fast`
    /// selects the kernels ([`OlalaFast::EXACT`] for the oracle).
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, a checkpoint read failure,
    /// or a Metal compilation or allocation failure.
    pub(crate) fn new(reference: &OlalaReference, rows: usize, fast: OlalaFast) -> Result<Self> {
        // Each row contributes a log position to a single 4 KiB set_bytes.
        if rows == 0 || rows > super::MAX_ROWS {
            return Err(InferError::Config(format!(
                "olala Metal: chunk of {rows} tokens outside [1, {}]",
                super::MAX_ROWS
            )));
        }
        let c = &reference.checkpoint().config;
        // V, M and MoE can share one executor and its label-keyed NAX
        // scratch cache because their dispatches run serially in one encoder.
        // Profiling waits for each stage before submitting the next.
        let executor = Arc::new(MetalExecutor::new()?);
        let v = OlalaAttnMetal::with_executor(executor.clone(), reference, rows, fast)?;
        let m = OlalaMambaMetal::with_executor(executor.clone(), reference, rows, fast)?;
        let moe = OlalaMoeMetal::new(executor, reference, rows, fast)?;
        let mut pool = ScratchPool::default();
        // Neither mixer carries contents across a re-lease. Reserving the
        // larger width first keeps one allocation per shared role.
        let [proj, q] = m.scratch_widths();
        for (label, width) in [
            ("mixer.proj", proj.max(v.layout.stride)),
            ("mixer.q", q.max(v.layout.heads * v.layout.d)),
        ] {
            pool.lease::<f32>(
                v.executor.device(),
                label,
                MTLResourceOptions::StorageModePrivate,
                [rows, width],
            )?;
        }
        let mut blocks = Self {
            v,
            m,
            moe,
            pool,
            hidden: c.hidden,
            #[cfg(test)]
            trace_routes: None,
            #[cfg(test)]
            last_trace: None,
            #[cfg(test)]
            tail_leases: 0,
        };
        // Pay for block scratch at load and report allocation failures
        // before the first request. Release each mixer before leasing the next.
        drop(blocks.residuals()?);
        drop(blocks.mixer_output()?);
        drop(blocks.v.scratch(&mut blocks.pool)?);
        drop(blocks.m.scratch(&mut blocks.pool)?);
        drop(blocks.moe.scratch(&mut blocks.pool)?);
        Ok(blocks)
    }

    fn activation(&mut self, label: &'static str) -> Result<ScratchLease> {
        self.pool.lease::<f32>(
            self.v.executor.device(),
            label,
            MTLResourceOptions::StorageModeShared,
            [self.v.rows, self.hidden],
        )
    }

    /// The embedding is the first residual. Layer 1 can overwrite it once
    /// layer 0 has finished its mixer and both geodesics.
    pub(super) fn residuals(&mut self) -> Result<[ScratchLease; 2]> {
        Ok([
            self.activation("residual.even")?,
            self.activation("residual.odd")?,
        ])
    }

    pub(super) fn mixer_output(&mut self) -> Result<ScratchLease> {
        self.activation("mixer.y")
    }

    /// Encodes all layers from the `[rows, hidden]` embedding in `io[0]`.
    /// Returns the final residual of the same shape in the alternating pair.
    ///
    /// # Errors
    ///
    /// Returns an error if `rows` exceeds capacity, a scratch lease conflicts,
    /// or a layer fails to encode.
    pub(super) fn encode_layers<'a>(
        &mut self,
        pass: &mut Execution<'_>,
        io: &'a [ScratchLease; 2],
        chunk: Pass,
    ) -> Result<&'a Buffer> {
        let [mut src, mut dst] = [&io[0], &io[1]];
        for layer in 0..self.v.layers.len() {
            #[cfg(test)]
            crate::metal_backend::ops::shadow::layer(layer);
            let y = self.mixer_output()?;
            self.mixer(pass, layer, [src, &y], chunk)?;
            let scratch = self.moe.scratch(&mut self.pool)?;
            #[cfg(test)]
            {
                self.tail_leases = self.pool.live_leases();
            }
            self.tail(pass, layer, [src, &y, dst], chunk, &scratch)?;
            std::mem::swap(&mut src, &mut dst);
        }
        Ok(src)
    }

    fn mixer<'a>(
        &mut self,
        pass: &mut Execution<'a>,
        layer: usize,
        io: [&Buffer; 2],
        chunk: Pass,
    ) -> Result<()> {
        let attention = self.v.is_attention(layer);
        let mut encode =
            |e: &'a ComputeCommandEncoderRef,
             #[cfg(test)] stages: Option<&mut EncoderStageHook<'a, '_>>| {
                if attention {
                    let s = self.v.scratch(&mut self.pool)?;
                    self.v.encode(
                        e,
                        layer,
                        io,
                        &s,
                        chunk.rows(),
                        #[cfg(test)]
                        stages,
                    )
                } else {
                    let s = self.m.scratch(&mut self.pool)?;
                    self.m.encode(
                        e,
                        layer,
                        io,
                        &s,
                        chunk,
                        #[cfg(test)]
                        stages,
                    )
                }
            };
        match pass {
            Execution::Resident(e) => encode(
                e,
                #[cfg(test)]
                None,
            ),
            #[cfg(test)]
            Execution::Profile(queue, acc) => {
                let (label, first) = if attention {
                    ("V", "V.0 in_proj")
                } else {
                    ("M", "M.0 in_proj")
                };
                let split = self.trace_routes.is_none();
                // Sum the substeps. Replaying a whole mixer advances state twice.
                time_encoder_stages(
                    queue,
                    if split { first } else { label },
                    |step, ns| {
                        if split {
                            *acc.entry(step).or_default() += ns;
                        }
                        *acc.entry(label).or_default() += ns;
                    },
                    |e, stages| encode(e, split.then_some(stages)),
                )
            }
        }
    }

    fn tail(
        &mut self,
        pass: &mut Execution<'_>,
        layer: usize,
        io: [&Buffer; 3],
        chunk: Pass,
        scratch: &moe::Scratch,
    ) -> Result<()> {
        let encode = |e: &ComputeCommandEncoderRef| self.moe.encode(e, layer, io, scratch, chunk);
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
            let labels = self.moe.fused_steps(chunk, layer).unwrap_or(&STEPS);
            for (k, &name) in labels.iter().enumerate() {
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
        let y = self.mixer_output()?;
        let scratch = self.moe.scratch(&mut self.pool)?;
        for (t, row) in rows.enumerate() {
            write_f32_buffer(&input, row)?;
            if let Some(supplied) = supplied {
                write_f32_buffer(&y, &supplied.data()[t * self.hidden..(t + 1) * self.hidden])?;
            }
            Execution::submit(&queue, None, |pass| {
                if supplied.is_none() {
                    self.mixer(pass, layer, [&input, &y], Pass::Decode)?;
                }
                self.tail(pass, layer, [&input, &y, &out], Pass::Decode, &scratch)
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
            let out = Execution::submit(&queue, None, |pass| {
                self.encode_layers(pass, &io, Pass::Decode)
            })?;
            hidden.extend(read_f32_buffer(out, self.hidden)?);
        }
        Tensor::from_vec(vec![count, self.hidden], hidden)
    }
}
