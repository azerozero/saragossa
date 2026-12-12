//! Row prefill of the Flash-Next trunk: `rows` prompt tokens per command
//! buffer. The MoE, the DeltaNet and the QSA projections run as row batches
//! (weights read once per chunk); each hyper-connection phase is one dispatch
//! over contiguous rows (row twins of the decode kernels), and so is each step
//! of the causal QSA core ([`super::super::qsa_rows`]); PLE stays per row.
//! No head is computed: the last prompt token goes through [`FlashNextSession::step`].

use metal::{Buffer, MTLResourceOptions};

use super::super::attention::{
    encode_qsa_core, encode_qsa_output, encode_qsa_projections, QsaSparse,
};
use super::super::encoders::{Brick, Encoders};
use super::super::hc::{
    encode_hc_combine_rows_contig, encode_hc_mix_rows_contig, HcRowsScratch, DOWN_CHUNKS,
    INJECT_CHUNKS,
};
use super::super::ple::{encode_ple_at, stage_rows};
use super::super::qsa_rows::{qsa_rows_enabled, QsaRowsLayer, QsaRowsScratch};
use super::super::weights::MixerWeights;
use super::{zeros, FlashNextSession, LayerState};
use crate::metal_backend::{commit_and_wait_with, post_dispatch_barrier, write_f32_buffer};
use crate::qwen4_exp::ngram::NgramContext;
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::{InferError, Result};

/// Default chunk size; `SARAGOSSA_QWEN4_PREFILL_ROWS` overrides it (`<= 1`:
/// token by token).
// NOTE: The row encode runs in a row-exact matmul scope (no bf16 NA GEMM, no
// skinny or qmm8). From 32 rows that scope uses the exact-weight NA GEMM `b` by
// default (#451), which passes the K2 criterion but is no longer bit-identical
// to the replay (docs/perf/flashnext-row-prefill-na-exact.md). With
// `SARAGOSSA_RUST_NA_EXACT=off` the row path keeps the decode kernels' bits at
// any chunk size: the full state after a 4096-token prefill is bit-identical
// to the replay at 16, 32 and 256 rows (Qwen4-35B-A3B, M5 Max). The default
// stays 16 until a paired bench decides (256 measured ~10% faster at 4096
// tokens, informal).
const DEFAULT_PREFILL_ROWS: usize = 16;

/// Rows per prefill chunk, frozen at first use (docs/design/configuration.md).
fn prefill_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_ROWS")
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_PREFILL_ROWS)
    })
}

/// Row buffers of a prefill, allocated once per [`FlashNextSession::prefill`].
struct RowBuffers {
    /// Ping-pong hc residuals `[rows, width]`.
    h: [Buffer; 2],
    /// Hyper-connection scratch of all rows (the injection is read by the
    /// combine after the batched branch).
    hc: HcRowsScratch,
    /// Host inputs, double-buffered so the next chunk is staged while the
    /// GPU runs the current one: embedding streams `[rows, width]` (copied
    /// into `h[0]` by the GPU) and the PLE bytes of each row.
    input: [Buffer; 2],
    ple_bytes: [Vec<Buffer>; 2],
    /// Branch inputs and outputs `[rows, hidden]`.
    x: Buffer,
    branch: Buffer,
    /// Zero residual `[rows, hidden]` for the row MoE (its output is the
    /// branch alone, as in the decode step).
    zero: Buffer,
    /// QSA projections of all rows (`q|gate`, k, v, indexer qk), then the
    /// gated attention of each row before the batched `o_proj`.
    qsa: [Buffer; 5],
    /// Intermediates of the batched QSA core.
    qsa_rows: QsaRowsScratch,
}

impl FlashNextSession {
    fn row_buffers(&self, rows: usize) -> RowBuffers {
        let c = &self.ckpt.config;
        let width = self.hc_dims.width();
        let ple_len = self.ple_state.bytes.length();
        RowBuffers {
            h: [
                zeros(&self.executor, rows * width),
                zeros(&self.executor, rows * width),
            ],
            hc: HcRowsScratch {
                normed: zeros(&self.executor, rows * width),
                low: zeros(&self.executor, rows * c.hc_lowrank),
                up: zeros(&self.executor, rows * width),
                inject: zeros(&self.executor, rows * c.hc_count * INJECT_CHUNKS),
                down_partial: zeros(&self.executor, rows * c.hc_lowrank * DOWN_CHUNKS),
            },
            input: [
                zeros(&self.executor, rows * width),
                zeros(&self.executor, rows * width),
            ],
            ple_bytes: [(); 2].map(|()| {
                (0..rows)
                    .map(|_| {
                        self.executor
                            .device()
                            .new_buffer(ple_len, MTLResourceOptions::StorageModeShared)
                    })
                    .collect()
            }),
            x: zeros(&self.executor, rows * c.hidden),
            branch: zeros(&self.executor, rows * c.hidden),
            zero: zeros(&self.executor, rows * c.hidden),
            qsa: self
                .qsa_row_scratch()
                .map(|b| zeros(&self.executor, rows * b.length() as usize / 4)),
            qsa_rows: QsaRowsScratch::new(
                |n| zeros(&self.executor, n),
                rows,
                self.qsa_dims,
                self.indexer_dims,
                self.capacity,
            ),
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
        self.prefill_with_rows(tokens, prefill_rows())
    }

    /// [`Self::prefill`] with an explicit chunk size (`<= 1`: token by token).
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::prefill`].
    pub(crate) fn prefill_with_rows(&mut self, tokens: &[usize], rows: usize) -> Result<()> {
        if rows <= 1 {
            for &token in tokens {
                self.replay(token)?;
            }
            return Ok(());
        }
        let buffers = self.row_buffers(rows.min(tokens.len().max(1)));
        let chunks: Vec<&[usize]> = tokens.chunks(rows).collect();
        // Host inputs of chunk i + 1 are staged while the GPU runs chunk i
        // (slot i % 2); a single-token chunk (only the last) is a replay.
        let mut context = self.ple_state.context.clone();
        if chunks.first().is_some_and(|chunk| chunk.len() > 1) {
            self.stage_chunk(&buffers, 0, chunks[0], &mut context)?;
        }
        for (i, chunk) in chunks.iter().enumerate() {
            if chunk.len() == 1 {
                self.replay(chunk[0])?;
                continue;
            }
            let next = chunks
                .get(i + 1)
                .filter(|next| next.len() > 1)
                .map(|next| (*next, (i + 1) % 2));
            self.prefill_chunk(&buffers, i % 2, chunk, &mut context, next)?;
        }
        Ok(())
    }

    /// Host inputs of `tokens` into slot `slot`: embedding streams and PLE
    /// bytes; `context` advances over the tokens.
    fn stage_chunk(
        &self,
        buffers: &RowBuffers,
        slot: usize,
        tokens: &[usize],
        context: &mut NgramContext,
    ) -> Result<()> {
        let c = &self.ckpt.config;
        if tokens.iter().any(|&t| t >= c.vocab) {
            return Err(InferError::Shape(format!(
                "prefill: token outside the vocabulary in {tokens:?}"
            )));
        }
        let p = &self.ckpt.ngram_params;
        let mut streams = Vec::with_capacity(tokens.len() * self.hc_dims.width());
        for (r, &token) in tokens.iter().enumerate() {
            let row = self.ckpt.affine_rows(
                &Qwen4ExpCheckpoint::trunk("embed_tokens"),
                None,
                token..token + 1,
            )?;
            for _ in 0..c.hc_count {
                streams.extend_from_slice(row.data());
            }
            let ids = context.step(
                token as u64,
                c.heads_per_ngram,
                &p.multipliers,
                &p.vocab_sizes,
                &p.offsets,
            );
            stage_rows(&self.ckpt, &ids, &buffers.ple_bytes[slot][r])?;
        }
        write_f32_buffer(&buffers.input[slot], &streams)
    }

    /// Runs the chunk staged in `slot` (`tokens`, `context` already advanced
    /// over them) and stages `next` into its slot while the GPU runs; a
    /// staging error is returned after this chunk completes.
    fn prefill_chunk(
        &mut self,
        buffers: &RowBuffers,
        slot: usize,
        tokens: &[usize],
        context: &mut NgramContext,
        next: Option<(&[usize], usize)>,
    ) -> Result<()> {
        self.refuse_poisoned()?;
        self.refuse_pending()?;
        let rows = tokens.len();
        if self.position + rows > self.capacity {
            return Err(InferError::Config(format!(
                "Flash-Next prefill: {rows} rows beyond the capacity {}",
                self.capacity
            )));
        }
        let after_chunk = context.clone();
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
        let encoded = crate::metal_backend::with_row_exact_matmuls(|| {
            // The staged streams become the residual rows on the GPU, so the
            // host may restage `input[slot]` once this buffer completes.
            let encoder = encoders.at(Brick::Hc)?;
            self.executor.encode_copy_with_offsets(
                encoder,
                &buffers.input[slot],
                0,
                &buffers.h[0],
                0,
                rows * self.hc_dims.width(),
            )?;
            post_dispatch_barrier(encoder);
            self.encode_rows(&mut encoders, buffers, rows, base.0, slot)
        });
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
        let mut staged = Ok(());
        let committed = {
            let mut stage_next = || {
                if let Some((next, next_slot)) = next {
                    staged = self.stage_chunk(buffers, next_slot, next, context);
                }
                true
            };
            commit_and_wait_with(command_buffer, &mut stage_next)
        };
        if let Err(error) = committed {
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
        self.ple_state.context = after_chunk;
        self.position = base.0 + rows;
        staged
    }

    /// Encodes the trunk layers of `rows` rows starting at `base`.
    fn encode_rows(
        &mut self,
        encoders: &mut Encoders<'_>,
        buffers: &RowBuffers,
        rows: usize,
        base: usize,
        slot: usize,
    ) -> Result<()> {
        let c = &self.ckpt.config;
        let (hidden, top_k, ple_layer) = (c.hidden, c.top_k, c.ple_layer);
        let row_scratch = self.qsa_row_scratch();
        let mut owned = Vec::new();
        let mut cur = 0_usize;
        for index in 0..self.weights.layers.len() {
            if index == ple_layer {
                let encoder = encoders.at(Brick::Ple)?;
                let row_bytes = (self.hc_dims.width() * std::mem::size_of::<f32>()) as u64;
                for r in 0..rows {
                    encode_ple_at(
                        &self.kernels,
                        &self.executor,
                        encoder,
                        &self.weights.ple,
                        &mut self.ple_state,
                        &buffers.ple_bytes[slot][r],
                        &self.ple_scratch,
                        self.hc_dims,
                        &buffers.h[cur],
                        &buffers.h[1 - cur],
                        r as u64 * row_bytes,
                    )?;
                }
                cur = 1 - cur;
            }
            let layer = &self.weights.layers[index];
            // Attention hyper-connection of all rows, into `x`.
            let encoder = encoders.at(Brick::Hc)?;
            encode_hc_mix_rows_contig(
                &self.kernels,
                &self.executor,
                encoder,
                &layer.attn_hc,
                &buffers.hc,
                self.hc_dims,
                rows,
                &buffers.h[cur],
                &buffers.x,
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
                    let mut layer = QsaRowsLayer {
                        arena: &self.arena,
                        kernels: &self.kernels,
                        executor: &self.executor,
                        kv,
                        weights: w,
                        indexer,
                        state: indexer_state,
                        dims: self.qsa_dims,
                        idx: self.indexer_dims,
                    };
                    let batched = qsa_rows_enabled() && layer.supported(base, rows);
                    if batched {
                        layer.encode(
                            encoder,
                            &buffers.qsa_rows,
                            [q_gate, k, v, qk],
                            gated,
                            base,
                            rows,
                        )?;
                    }
                    let kv = layer.kv;
                    for r in (0..rows).filter(|_| !batched) {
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
            // MLP hyper-connection of all rows, then the batched MoE.
            let layer = &self.weights.layers[index];
            let encoder = encoders.at(Brick::Hc)?;
            encode_hc_mix_rows_contig(
                &self.kernels,
                &self.executor,
                encoder,
                &layer.mlp_hc,
                &buffers.hc,
                self.hc_dims,
                rows,
                &buffers.h[cur],
                &buffers.x,
            )?;
            let encoder = encoders.at(Brick::Moe)?;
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
            post_dispatch_barrier(encoder);
            self.combine_rows(encoders, buffers, rows, cur)?;
            cur = 1 - cur;
        }
        Ok(())
    }

    /// `h[1 - cur] = combine(h[cur], branch)` for every row.
    fn combine_rows(
        &self,
        encoders: &mut Encoders<'_>,
        buffers: &RowBuffers,
        rows: usize,
        cur: usize,
    ) -> Result<()> {
        let encoder = encoders.at(Brick::Hc)?;
        encode_hc_combine_rows_contig(
            &self.kernels,
            encoder,
            &buffers.hc,
            self.hc_dims,
            rows,
            &buffers.h[cur],
            &buffers.branch,
            &buffers.h[1 - cur],
        );
        Ok(())
    }
}
