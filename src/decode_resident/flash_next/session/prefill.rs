//! Row prefill of the Flash-Next trunk: `rows` prompt tokens per command
//! buffer. The MoE, the DeltaNet and the QSA projections run as row batches
//! (weights read once per chunk); hyper-connection phases are encoded for all
//! rows between the same barriers; PLE and the causal QSA core stay per row,
//! through the decode kernels.
//! No head is computed: the last prompt token goes through [`FlashNextSession::step`].

use metal::{Buffer, BufferRef, MTLResourceOptions};

use super::super::attention::{
    encode_qsa_core, encode_qsa_output, encode_qsa_projections, QsaSparse,
};
use super::super::encoders::{Brick, Encoders};
use super::super::hc::{encode_hc_combine_rows, encode_hc_mix_rows, HcScratch, UpRows};
use super::super::ple::{encode_ple, stage_rows};
use super::super::weights::MixerWeights;
use super::{zeros, FlashNextSession, LayerState};
use crate::metal_backend::{commit_and_wait, post_dispatch_barrier, write_f32_buffer};
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::{InferError, Result};

/// Default chunk size; `SARAGOSSA_QWEN4_PREFILL_ROWS` overrides it (`<= 1`:
/// token by token).
// NOTE: Up to 16 rows the row MoE and DeltaNet keep the decode kernels' bits:
// the state after a 421- and a 4096-token prefill is bit-identical to the
// replay at 2, 4, 8 and 16 rows. At 32 and 64 rows other matmul kernels are
// selected, the state differs and no time is gained (Qwen4-35B-A3B, M5 Max).
const DEFAULT_PREFILL_ROWS: usize = 16;

/// Opt-in chunked prefill: `SARAGOSSA_QWEN4_PREFILL_CHUNK` rows per command
/// buffer through the large-chunk kernels (grouped NAX MoE, one hyper-connection
/// down pass per chunk). Not bit-identical to the replay: validated by KL on
/// the corpus, the 16-row path stays the default and the oracle.
fn prefill_chunk_size() -> Option<usize> {
    crate::runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_CHUNK")
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| n > 1)
}

/// Rows per prefill chunk.
fn prefill_rows() -> usize {
    crate::runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_ROWS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_PREFILL_ROWS)
}

/// Row buffers of a prefill, allocated once per [`FlashNextSession::prefill`].
struct RowBuffers {
    /// Ping-pong hc residuals of each row.
    h: Vec<[Buffer; 2]>,
    /// Hyper-connection scratch of each row (the phases of all rows are
    /// encoded between the same barriers; the injection is read by the
    /// combine after the batched branch).
    hc: Vec<HcScratch>,
    /// Low-rank and up-projection rows shared by the hyper-connections
    /// (`[rows, lowrank]`, `[rows, width]`), for one up pass per chunk.
    hc_low: Buffer,
    hc_up: Buffer,
    /// Large-chunk kernels (opt-in, see [`prefill_chunk_size`]).
    chunked: bool,
    /// Contiguous normed hyper-connection rows `[rows, width]` (chunked only).
    hc_normed: Option<Buffer>,
    /// PLE bytes of each row.
    ple_bytes: Vec<Buffer>,
    /// Branch inputs and outputs `[rows, hidden]`.
    x: Buffer,
    branch: Buffer,
    /// Zero residual `[rows, hidden]` for the row MoE (its output is the
    /// branch alone, as in the decode step).
    zero: Buffer,
    /// QSA projections of all rows (`q|gate`, k, v, indexer qk), then the
    /// gated attention of each row before the batched `o_proj`.
    qsa: [Buffer; 5],
}

impl FlashNextSession {
    fn row_buffers(&self, rows: usize, chunked: bool) -> RowBuffers {
        let c = &self.ckpt.config;
        let width = self.hc_dims.width();
        let ple_len = self.ple_state.bytes.length();
        RowBuffers {
            h: (0..rows)
                .map(|_| [zeros(&self.executor, width), zeros(&self.executor, width)])
                .collect(),
            hc: (0..rows)
                .map(|_| HcScratch {
                    normed: zeros(&self.executor, width),
                    low: zeros(&self.executor, c.hc_lowrank),
                    up: zeros(&self.executor, width),
                    inject: zeros(&self.executor, c.hc_count * super::super::hc::INJECT_CHUNKS),
                    down_partial: zeros(
                        &self.executor,
                        c.hc_lowrank * super::super::hc::DOWN_CHUNKS,
                    ),
                })
                .collect(),
            chunked,
            hc_normed: chunked.then(|| zeros(&self.executor, rows * width)),
            hc_low: zeros(&self.executor, rows * c.hc_lowrank),
            hc_up: zeros(&self.executor, rows * width),
            ple_bytes: (0..rows)
                .map(|_| {
                    self.executor
                        .device()
                        .new_buffer(ple_len, MTLResourceOptions::StorageModeShared)
                })
                .collect(),
            x: zeros(&self.executor, rows * c.hidden),
            branch: zeros(&self.executor, rows * c.hidden),
            zero: zeros(&self.executor, rows * c.hidden),
            qsa: self
                .qsa_row_scratch()
                .map(|b| zeros(&self.executor, rows * b.length() as usize / 4)),
        }
    }

    /// Per-row QSA buffers, in the order of [`RowBuffers::qsa`]: `q|gate`,
    /// k, v, indexer qk and the gated attention.
    fn qsa_row_scratch(&self) -> [Buffer; 5] {
        [
            self.qsa_scratch.q_gate.clone(),
            self.qsa_scratch.k_raw.clone(),
            self.qsa_scratch.v.clone(),
            self.indexer_scratch.qk.clone(),
            self.qsa_scratch.gated.clone(),
        ]
    }

    /// Feeds `tokens` as context, like [`Self::replay`] on each of them, in
    /// chunks of [`prefill_rows`] tokens per command buffer.
    ///
    /// # Errors
    ///
    /// Returns an error on a pending verification, a poisoned session, an id
    /// outside the vocabulary, a capacity overflow, an n-gram read, or Metal
    /// encoding and execution (a GPU failure poisons the session).
    pub(crate) fn prefill(&mut self, tokens: &[usize]) -> Result<()> {
        match prefill_chunk_size() {
            Some(rows) => self.prefill_chunked(tokens, rows),
            None => self.prefill_with_rows(tokens, prefill_rows()),
        }
    }

    /// Opt-in large-chunk prefill (see [`prefill_chunk_size`]).
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::prefill`].
    pub(crate) fn prefill_chunked(&mut self, tokens: &[usize], rows: usize) -> Result<()> {
        self.prefill_inner(tokens, rows, true)
    }

    /// [`Self::prefill`] with an explicit chunk size (`<= 1`: token by token).
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::prefill`].
    pub(crate) fn prefill_with_rows(&mut self, tokens: &[usize], rows: usize) -> Result<()> {
        self.prefill_inner(tokens, rows, false)
    }

    fn prefill_inner(&mut self, tokens: &[usize], rows: usize, chunked: bool) -> Result<()> {
        if rows <= 1 {
            for &token in tokens {
                self.replay(token)?;
            }
            return Ok(());
        }
        let buffers = self.row_buffers(rows.min(tokens.len().max(1)), chunked);
        for chunk in tokens.chunks(rows) {
            if chunk.len() == 1 {
                self.replay(chunk[0])?;
            } else {
                self.prefill_chunk(&buffers, chunk)?;
            }
        }
        Ok(())
    }

    fn prefill_chunk(&mut self, buffers: &RowBuffers, tokens: &[usize]) -> Result<()> {
        self.refuse_poisoned()?;
        self.refuse_pending()?;
        let c = &self.ckpt.config;
        let rows = tokens.len();
        if tokens.iter().any(|&t| t >= c.vocab) {
            return Err(InferError::Shape(format!(
                "prefill: token outside the vocabulary in {tokens:?}"
            )));
        }
        if self.position + rows > self.capacity {
            return Err(InferError::Config(format!(
                "Flash-Next prefill: {rows} rows beyond the capacity {}",
                self.capacity
            )));
        }
        // Host inputs of every row, ready before encoding.
        let width = self.hc_dims.width();
        let p = &self.ckpt.ngram_params;
        let mut context = self.ple_state.context.clone();
        for (r, &token) in tokens.iter().enumerate() {
            let row = self.ckpt.affine_rows(
                &Qwen4ExpCheckpoint::trunk("embed_tokens"),
                None,
                token..token + 1,
            )?;
            let mut streams = Vec::with_capacity(width);
            for _ in 0..c.hc_count {
                streams.extend_from_slice(row.data());
            }
            write_f32_buffer(&buffers.h[r][0], &streams)?;
            let ids = context.step(
                token as u64,
                c.heads_per_ngram,
                &p.multipliers,
                &p.vocab_sizes,
                &p.offsets,
            );
            stage_rows(&self.ckpt, &ids, &buffers.ple_bytes[r])?;
        }
        let base = (self.position, self.ple_state.step);
        let kv_lens: Vec<Option<usize>> = self
            .states
            .iter()
            .map(|state| match state {
                LayerState::Full(full) => Some(full.0.len()),
                LayerState::Linear(_) => None,
            })
            .collect();
        let queue = self.queue.clone();
        let command_buffer = queue.new_command_buffer();
        // Profiling (devtools): one profiled "step" per chunk.
        #[cfg(feature = "devtools")]
        let mut profiler = self.profiler.take();
        #[cfg(feature = "devtools")]
        let mut encoders = match profiler.as_mut() {
            Some(profiler) => {
                profiler.begin_step();
                Encoders::profiled(command_buffer, profiler)
            }
            None => Encoders::single(command_buffer),
        };
        #[cfg(not(feature = "devtools"))]
        let mut encoders = Encoders::single(command_buffer);
        let encoded = self.encode_rows(&mut encoders, buffers, rows, base.0);
        if let Err(error) = encoded {
            drop(encoders);
            #[cfg(feature = "devtools")]
            {
                if let Some(profiler) = profiler.as_mut() {
                    profiler.abort_step();
                }
                self.profiler = profiler;
            }
            self.position = base.0;
            self.ple_state.step = base.1;
            for (state, len) in self.states.iter_mut().zip(kv_lens) {
                if let (LayerState::Full(kv), Some(len)) = (state, len) {
                    if kv.0.truncate(len).is_err() {
                        self.poisoned = true;
                    }
                }
            }
            return Err(error);
        }
        encoders.end();
        #[cfg(feature = "devtools")]
        if let Some(profiler) = profiler.as_ref() {
            profiler.encode_resolve(command_buffer);
        }
        if let Err(error) = commit_and_wait(command_buffer) {
            self.poisoned = true;
            return Err(error);
        }
        #[cfg(feature = "devtools")]
        {
            if let Some(profiler) = profiler.as_mut() {
                profiler.end_step()?;
            }
            self.profiler = profiler;
        }
        self.ple_state.context = context;
        self.position = base.0 + rows;
        Ok(())
    }

    /// Encodes the trunk layers of `rows` rows starting at `base`.
    fn encode_rows(
        &mut self,
        encoders: &mut Encoders<'_>,
        buffers: &RowBuffers,
        rows: usize,
        base: usize,
    ) -> Result<()> {
        let c = &self.ckpt.config;
        let (hidden, top_k, ple_layer) = (c.hidden, c.top_k, c.ple_layer);
        let row_scratch = self.qsa_row_scratch();
        let mut owned = Vec::new();
        let mut cur = 0_usize;
        for index in 0..self.weights.layers.len() {
            if index == ple_layer {
                let encoder = encoders.at(Brick::Ple)?;
                for r in 0..rows {
                    encode_ple(
                        &self.kernels,
                        &self.executor,
                        encoder,
                        &self.weights.ple,
                        &mut self.ple_state,
                        &buffers.ple_bytes[r],
                        &self.ple_scratch,
                        self.hc_dims,
                        &buffers.h[r][cur],
                        &buffers.h[r][1 - cur],
                    )?;
                }
                cur = 1 - cur;
            }
            let layer = &self.weights.layers[index];
            // Attention hyper-connection, row by row, into `x[r]`.
            let encoder = encoders.at(Brick::Hc)?;
            let h: Vec<&BufferRef> = buffers
                .h
                .iter()
                .take(rows)
                .map(|h| h[cur].as_ref())
                .collect();
            encode_hc_mix_rows(
                &self.kernels,
                &self.executor,
                encoder,
                &layer.attn_hc,
                &buffers.hc[..rows],
                self.hc_dims,
                &h,
                &buffers.x,
                Some(UpRows {
                    low: &buffers.hc_low,
                    up: &buffers.hc_up,
                    normed: buffers.hc_normed.as_deref(),
                }),
            )?;
            match (&layer.mixer, &mut self.states[index]) {
                (MixerWeights::Linear(w), LayerState::Linear(state)) => {
                    let encoder = encoders.at(Brick::DeltaNet)?;
                    self.executor
                        .encode_linear_attn_resident_dense_buffers_rows(
                            encoder,
                            &buffers.x,
                            None,
                            &buffers.branch,
                            rows,
                            w,
                            state,
                            None,
                            self.linear_spec,
                            self.linear_dims,
                        )?;
                    post_dispatch_barrier(encoder);
                }
                (MixerWeights::Full(w), LayerState::Full(full)) => {
                    let encoder = encoders.at(Brick::Qsa)?;
                    let (kv, indexer_state) = &mut **full;
                    let indexer = w.indexer.as_ref().ok_or_else(|| {
                        InferError::Config(format!("layer {index}: QSA indexer missing"))
                    })?;
                    // Projections and o_proj read their weights once for
                    // all rows; the causal core stays per row, at its own
                    // position, on the decode scratch (one copy in and out).
                    let [q_gate, k, v, qk, gated] = &buffers.qsa;
                    encode_qsa_projections(
                        &self.executor,
                        encoder,
                        w,
                        self.qsa_dims,
                        &buffers.x,
                        rows,
                        [q_gate, k, v],
                        Some((&indexer.qk_proj, qk)),
                    )?;
                    for r in 0..rows {
                        for (rows_buffer, one) in [q_gate, k, v, qk].into_iter().zip(&row_scratch) {
                            let len = one.length() as usize / 4;
                            self.executor.encode_copy_with_offsets(
                                encoder,
                                rows_buffer,
                                (r * len * 4) as u64,
                                one,
                                0,
                                len,
                            )?;
                        }
                        post_dispatch_barrier(encoder);
                        encode_qsa_core(
                            &self.arena,
                            &self.kernels,
                            &self.executor,
                            encoder,
                            kv,
                            w,
                            &self.qsa_scratch,
                            self.qsa_dims,
                            Some(QsaSparse {
                                weights: indexer,
                                state: indexer_state,
                                scratch: &self.indexer_scratch,
                                gathered: &mut self.gathered,
                                dims: self.indexer_dims,
                                #[cfg(test)]
                                forced: None,
                            }),
                            base + r,
                        )?;
                        post_dispatch_barrier(encoder);
                        let len = row_scratch[4].length() as usize / 4;
                        self.executor.encode_copy_with_offsets(
                            encoder,
                            &row_scratch[4],
                            0,
                            gated,
                            (r * len * 4) as u64,
                            len,
                        )?;
                        post_dispatch_barrier(encoder);
                    }
                    encode_qsa_output(
                        &self.executor,
                        encoder,
                        w,
                        self.qsa_dims,
                        gated,
                        rows,
                        &buffers.branch,
                    )?;
                }
                _ => {
                    return Err(InferError::Config(format!(
                        "layer {index}: weights and state of different kinds"
                    )))
                }
            }
            self.combine_rows(encoders, buffers, rows, cur)?;
            cur = 1 - cur;
            // MLP hyper-connection, row by row, then the batched MoE.
            let layer = &self.weights.layers[index];
            let encoder = encoders.at(Brick::Hc)?;
            let h: Vec<&BufferRef> = buffers
                .h
                .iter()
                .take(rows)
                .map(|h| h[cur].as_ref())
                .collect();
            encode_hc_mix_rows(
                &self.kernels,
                &self.executor,
                encoder,
                &layer.mlp_hc,
                &buffers.hc[..rows],
                self.hc_dims,
                &h,
                &buffers.x,
                Some(UpRows {
                    low: &buffers.hc_low,
                    up: &buffers.hc_up,
                    normed: buffers.hc_normed.as_deref(),
                }),
            )?;
            let encoder = encoders.at(Brick::Moe)?;
            if buffers.chunked && layer.moe.coop_compatible() {
                // Grouped NAX GEMM over the experts of the whole chunk.
                self.executor.encode_moe_shared_rows_coop(
                    encoder,
                    &mut owned,
                    &buffers.x,
                    None,
                    &buffers.branch,
                    rows,
                    hidden,
                    &layer.moe,
                    top_k,
                )?;
            } else {
                self.executor.encode_moe_shared_buffers_verify_rows(
                    encoder,
                    &mut owned,
                    &buffers.x,
                    &buffers.zero,
                    &buffers.branch,
                    rows,
                    hidden,
                    &layer.moe,
                    top_k,
                )?;
            }
            post_dispatch_barrier(encoder);
            self.combine_rows(encoders, buffers, rows, cur)?;
            cur = 1 - cur;
        }
        Ok(())
    }

    /// `h[r][1 - cur] = combine(h[r][cur], branch[r])` for every row.
    fn combine_rows(
        &self,
        encoders: &mut Encoders<'_>,
        buffers: &RowBuffers,
        rows: usize,
        cur: usize,
    ) -> Result<()> {
        let encoder = encoders.at(Brick::Hc)?;
        let pairs: Vec<(&BufferRef, &BufferRef)> = buffers
            .h
            .iter()
            .take(rows)
            .map(|h| (h[cur].as_ref(), h[1 - cur].as_ref()))
            .collect();
        encode_hc_combine_rows(
            &self.kernels,
            encoder,
            &buffers.hc[..rows],
            self.hc_dims,
            &pairs,
            &buffers.branch,
        );
        Ok(())
    }
}
