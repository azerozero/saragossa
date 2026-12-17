//! Complete Olala blocks on Metal: mixer (V or M), geodesics and MoE
//! in a single command buffer, with no CPU readback between mixer and MoE.
//!
//! [`OlalaBlocksMetal::encode_layers`] chains all the layers of a token in
//! one command buffer; [`super::OlalaSession`] adds embeddings and lm_head on top.

use metal::{Buffer, CommandQueue};

use super::mamba::OlalaMambaMetal;
use super::moe::OlalaMoeMetal;
use super::{f32_buffer, OlalaAttnMetal, OlalaFast};
use crate::metal_backend::{commit_and_wait, read_f32_buffer, EncoderEndGuard};
use crate::olala_ref::OlalaReference;
use crate::{InferError, Result, Tensor};

/// Output of a block per token: residual `[T, hidden]`, chosen experts and
/// router margin per token.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "layer-by-layer path of the tests")
)]
pub(crate) struct BlockOutput {
    pub(crate) hidden: Tensor,
    pub(crate) routes: Vec<Vec<usize>>,
    pub(crate) margins: Vec<f32>,
}

/// V, M and block-end layers of Olala on Metal.
pub(crate) struct OlalaBlocksMetal {
    pub(super) v: OlalaAttnMetal,
    pub(super) m: OlalaMambaMetal,
    pub(super) moe: OlalaMoeMetal,
    pub(super) queue: CommandQueue,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-by-layer path of the tests")
    )]
    hidden: usize,
    layers: usize,
    /// Residuals alternated between layers, then the mixer output.
    io: [Buffer; 2],
    y: Buffer,
    /// Measurement: chosen experts (row 0) and router margin of each
    /// layer, appended by [`Self::profile_layers`] if present.
    #[cfg(test)]
    pub(super) trace_routes: Option<Vec<(Vec<usize>, f32)>>,
}

impl OlalaBlocksMetal {
    /// Loads all the layers of `reference` for passes of at most
    /// `rows` tokens (KV ring of `W + rows` rows); `fast` chooses the
    /// fast-kernel levers ([`OlalaFast::EXACT`]: oracle).
    ///
    /// # Errors
    ///
    /// Returns an error on a config, read or Metal compilation failure.
    pub(crate) fn new(reference: &OlalaReference, rows: usize, fast: OlalaFast) -> Result<Self> {
        // Single guard: `ln(min(pos + 1, W))` of each row goes out as
        // `set_bytes` (4 KiB, `MAX_ROWS` rows); the layers rely on it.
        if rows == 0 || rows > super::MAX_ROWS {
            return Err(InferError::Config(format!(
                "olala Metal: chunk of {rows} tokens outside [1, {}]",
                super::MAX_ROWS
            )));
        }
        let c = &reference.checkpoint().config;
        let v = OlalaAttnMetal::new(reference, rows, fast)?;
        let m = OlalaMambaMetal::new(reference, rows, fast)?;
        let moe = OlalaMoeMetal::new(reference, rows, fast)?;
        let queue = v.executor.device().new_command_queue();
        let zeros = vec![0.0; rows * c.hidden];
        let io = [0, 1].map(|_| f32_buffer(&v.executor, &zeros));
        let y = f32_buffer(&v.executor, &zeros);
        Ok(Self {
            v,
            m,
            moe,
            queue,
            hidden: c.hidden,
            layers: c.layer_kinds.len(),
            io,
            y,
            #[cfg(test)]
            trace_routes: None,
        })
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-by-layer path of the tests")
    )]
    fn rows<'a>(&self, x: &'a Tensor) -> Result<std::slice::ChunksExact<'a, f32>> {
        let (_, width) = x.as_matrix()?;
        if width != self.hidden {
            return Err(InferError::Shape(format!("olala Metal: width {width}")));
        }
        Ok(x.data().chunks_exact(width))
    }

    /// Runs `encode` in a command buffer, then reads `out` and the route.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-by-layer path of the tests")
    )]
    fn run(
        &mut self,
        out: &Buffer,
        encode: impl FnOnce(&mut Self, &metal::ComputeCommandEncoderRef) -> Result<()>,
    ) -> Result<(Vec<f32>, Vec<usize>, f32)> {
        let command_buffer = self.queue.new_command_buffer().to_owned();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        encode(self, encoder)?;
        guard.end();
        commit_and_wait(&command_buffer)?;
        let (route, margin) = self.moe.route()?;
        Ok((read_f32_buffer(out, self.hidden)?, route, margin))
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-by-layer path of the tests")
    )]
    fn collect(
        rows: usize,
        width: usize,
        parts: Vec<(Vec<f32>, Vec<usize>, f32)>,
    ) -> Result<BlockOutput> {
        let mut hidden = Vec::with_capacity(rows * width);
        let mut routes = Vec::with_capacity(rows);
        let mut margins = Vec::with_capacity(rows);
        for (h, r, m) in parts {
            hidden.extend(h);
            routes.push(r);
            margins.push(m);
        }
        Ok(BlockOutput {
            hidden: Tensor::from_vec(vec![rows, width], hidden)?,
            routes,
            margins,
        })
    }

    /// Complete block `layer` on `x` `[T, hidden]`, one command buffer per token
    /// (prefill played token by token).
    ///
    /// # Errors
    ///
    /// Returns an error on shape, missing layer or Metal failure.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-by-layer path of the tests")
    )]
    pub(crate) fn block(&mut self, layer: usize, x: &Tensor) -> Result<BlockOutput> {
        let rows: Vec<Vec<f32>> = self.rows(x)?.map(<[f32]>::to_vec).collect();
        let out = self.io[1].clone();
        let mut parts = Vec::with_capacity(rows.len());
        for row in &rows {
            let x_buf = f32_buffer(&self.v.executor, row);
            parts.push(self.run(&out, |s, encoder| {
                let y = s.y.clone();
                s.encode_mixer(encoder, layer, &x_buf, &y, 1)?;
                s.moe.encode(encoder, layer, &x_buf, &y, &out, 1)
            })?);
        }
        Self::collect(rows.len(), self.hidden, parts)
    }

    /// Block end alone (geodesics and MoE) on `x` and the mixer output `y`,
    /// `[T, hidden]` each; the mixer state is untouched.
    ///
    /// # Errors
    ///
    /// Returns an error on shape, missing layer or Metal failure.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-by-layer path of the tests")
    )]
    pub(crate) fn finish(&mut self, layer: usize, x: &Tensor, y: &Tensor) -> Result<BlockOutput> {
        if x.shape() != y.shape() {
            return Err(InferError::Shape("olala Metal: shapes diverge".into()));
        }
        let pairs: Vec<(Vec<f32>, Vec<f32>)> = self
            .rows(x)?
            .zip(self.rows(y)?)
            .map(|(a, b)| (a.to_vec(), b.to_vec()))
            .collect();
        let out = self.io[1].clone();
        let mut parts = Vec::with_capacity(pairs.len());
        for (xr, yr) in &pairs {
            let x_buf = f32_buffer(&self.v.executor, xr);
            let y_buf = f32_buffer(&self.v.executor, yr);
            parts.push(self.run(&out, |s, encoder| {
                s.moe.encode(encoder, layer, &x_buf, &y_buf, &out, 1)
            })?);
        }
        Self::collect(pairs.len(), self.hidden, parts)
    }

    /// Input, logits and router σ of the last token run.
    #[cfg(test)]
    pub(crate) fn router_trace(&self) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        self.moe.router_trace()
    }

    /// All layers on the embeddings `x` `[T, hidden]`, one command
    /// buffer per token → final residual `[T, hidden]`.
    ///
    /// # Errors
    ///
    /// Returns an error on shape or Metal failure.
    #[cfg(test)]
    pub(crate) fn forward(&mut self, x: &Tensor) -> Result<Tensor> {
        let rows: Vec<Vec<f32>> = self.rows(x)?.map(<[f32]>::to_vec).collect();
        let out = self.io[self.layers % 2].clone();
        let mut hidden = Vec::with_capacity(rows.len() * self.hidden);
        for row in &rows {
            let input = f32_buffer(&self.v.executor, row);
            let (h, _, _) = self.run(&out, |s, encoder| {
                s.encode_layers(encoder, &input, 1).map(drop)
            })?;
            hidden.extend(h);
        }
        Tensor::from_vec(vec![rows.len(), self.hidden], hidden)
    }

    /// Encodes all layers of `rows` tokens on `input` `[rows, hidden]`
    /// and returns the final residual buffer `[rows, hidden]`.
    ///
    /// # Errors
    ///
    /// Returns an error on encoding failure or if `rows` exceeds the capacity.
    pub(super) fn encode_layers(
        &mut self,
        encoder: &metal::ComputeCommandEncoderRef,
        input: &Buffer,
        rows: usize,
    ) -> Result<Buffer> {
        let y = self.y.clone();
        for layer in 0..self.layers {
            let src = if layer == 0 {
                input.clone()
            } else {
                self.io[layer % 2].clone()
            };
            let dst = self.io[(layer + 1) % 2].clone();
            self.encode_mixer(encoder, layer, &src, &y, rows)?;
            self.moe.encode(encoder, layer, &src, &y, &dst, rows)?;
        }
        Ok(self.io[self.layers % 2].clone())
    }

    /// GPU durations (ns) by stage. Dotted steps stay outside the grand total.
    /// M and V sum their steps because replay would advance the state twice.
    /// The stateless MoE tail keeps its independent whole-block measurement.
    #[cfg(test)]
    pub(super) fn profile_layers(
        &mut self,
        input: &Buffer,
        rows: usize,
        acc: &mut std::collections::BTreeMap<&'static str, u64>,
        steps: bool,
    ) -> Result<Buffer> {
        let y = self.y.clone();
        for layer in 0..self.layers {
            let src = if layer == 0 {
                input.clone()
            } else {
                self.io[layer % 2].clone()
            };
            let dst = self.io[(layer + 1) % 2].clone();
            let attention = self.v.is_attention(layer);
            let (label, first) = if attention {
                ("V", "V.0 in_proj")
            } else {
                ("M", "M.0 in_proj")
            };
            if steps {
                crate::metal_backend::time_encoder_stages(
                    &self.queue,
                    first,
                    |step, ns| {
                        *acc.entry(step).or_default() += ns;
                        *acc.entry(label).or_default() += ns;
                    },
                    |e, stages| {
                        if attention {
                            self.v.encode(e, layer, &src, &y, rows, Some(stages))
                        } else {
                            self.m.encode(e, layer, &src, &y, rows, Some(stages))
                        }
                    },
                )?;
            } else {
                *acc.entry(label).or_default() +=
                    self.timed(|s, e| s.encode_mixer(e, layer, &src, &y, rows))?;
            }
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
            if steps {
                for (k, name) in STEPS.iter().enumerate() {
                    self.moe.only.set(Some(k as u32));
                    *acc.entry(name).or_default() +=
                        self.timed(|s, e| s.moe.encode(e, layer, &src, &y, &dst, rows))?;
                }
                self.moe.only.set(None);
            }
            *acc.entry("MoE").or_default() +=
                self.timed(|s, e| s.moe.encode(e, layer, &src, &y, &dst, rows))?;
            if self.trace_routes.is_some() {
                let route = self.moe.route()?;
                self.trace_routes.get_or_insert_with(Vec::new).push(route);
            }
        }
        Ok(self.io[self.layers % 2].clone())
    }

    /// GPU duration (ns) of a command buffer encoded by `encode`.
    #[cfg(test)]
    pub(super) fn timed(
        &mut self,
        encode: impl FnOnce(&mut Self, &metal::ComputeCommandEncoderRef) -> Result<()>,
    ) -> Result<u64> {
        let command_buffer = self.queue.new_command_buffer().to_owned();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        encode(self, encoder)?;
        guard.end();
        commit_and_wait(&command_buffer)?;
        Ok(crate::metal_backend::command_buffer_gpu_ns(&command_buffer))
    }

    fn encode_mixer(
        &mut self,
        encoder: &metal::ComputeCommandEncoderRef,
        layer: usize,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
    ) -> Result<()> {
        if self.v.is_attention(layer) {
            self.v.encode(
                encoder,
                layer,
                x,
                y,
                rows,
                #[cfg(test)]
                None,
            )
        } else {
            self.m.encode(
                encoder,
                layer,
                x,
                y,
                rows,
                #[cfg(test)]
                None,
            )
        }
    }
}
