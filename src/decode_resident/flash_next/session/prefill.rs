//! Row prefill of the Flash-Next trunk: `rows` prompt tokens per command
//! buffer. The MoE, the DeltaNet and the QSA projections run as row batches
//! (weights read once per chunk); each hyper-connection phase is one dispatch
//! over contiguous rows (row twins of the decode kernels), and so is each step
//! of the causal QSA core ([`super::super::qsa_rows`]). FAST also batches PLE
//! and fuses each eligible HC combine with the following norm.
//! Verification shares the trunk, capturing each row for rollback and adding
//! the final mixer and head. Prefill leaves the last token to `step`.

use metal::{Buffer, BufferRef, MTLResourceOptions};

use super::super::attention::{
    dense_max_visible, encode_qsa_core, encode_qsa_output, encode_qsa_projections, IndexerDims,
    QsaDecodeDims, QsaSparse,
};
use super::super::encoders::{Brick, Encoders};
use super::super::hc::{
    encode_hc_combine_norm_rows, encode_hc_combine_rows_contig, encode_hc_mix_rows_contig,
    encode_hc_mix_rows_contig_fast, hc_bf16_mirror_bytes, hc_combine_norm_supported, HcRowsScratch,
    HcWeights, DOWN_CHUNKS, INJECT_CHUNKS,
};
use super::super::hc_boundary;
use super::super::ple::{
    encode_ple_at, encode_ple_rows, stage_rows, stage_rows_batch, PleRowsScratch,
};
use super::super::prefill_profile::{Phase, PrefillProfile, PrefillTimings};
use super::super::qsa_rows::{
    qsa_rows_enabled, warn_unbatched_onepass, KvMirror, MirrorPlan, QsaRowsLayer, QsaRowsScratch,
};
use super::super::weights::MixerWeights;
use super::{zeros, FlashNextSession, LayerState, VerifyBuffers, VERIFY_ROWS};
#[cfg(test)]
use crate::chrome_trace::warm::Phase as HostPhase;
use crate::metal_backend::observer::{Observer, StageEncoder};
use crate::metal_backend::ops::linear::ProjectionRows;
#[cfg(all(test, feature = "devtools"))]
use crate::metal_backend::row_trace;
use crate::metal_backend::{
    post_dispatch_barrier, with_fast_matmuls, HcUpMix, LinearAttnRowPrefill, MetalExecutor,
    MetalLinearAttnResidentPairWeights, MetalLinearWeightBuffers,
};
use crate::qwen4_exp::ngram::NgramContext;
use crate::qwen_loader::qwen4_exp::Qwen4ExpConfig;
use crate::{InferError, Result};

/// Selects a named stage only in devtools builds; production keeps the
/// original brick access with no hook or label at runtime.
macro_rules! row_stage {
    ($encoders:expr, $brick:ident, $label:literal) => {{
        #[cfg(feature = "devtools")]
        let encoder = $encoders.at_stage(Brick::$brick, $label)?;
        #[cfg(not(feature = "devtools"))]
        let encoder = $encoders.at(Brick::$brick)?;
        encoder
    }};
}

/// Scratch readiness is local to one trunk call. Only prefill can prepare a
/// bf16 norm, and only verification can carry down partials across a capture.
#[derive(Default)]
struct RowHc<'a> {
    fast: bool,
    projection: Option<ProjectionRows>,
    norm_ready: bool,
    boundary: Option<&'a hc_boundary::Kernels>,
    pending: Option<hc_boundary::Site<'a>>,
}

/// Chunk size outside FAST. `SARAGOSSA_QWEN4_PREFILL_ROWS` overrides it (`<= 1`:
/// token by token).
// NOTE: With FAST and cooperative MoE off, the row encode runs in a
// row-exact matmul scope, where the exact NA
// GEMM (b) is the default from 32 rows. With dense Steel off
// (`SARAGOSSA_QWEN4_QSA_DENSE_STEEL=0`), turning the NA off
// (`SARAGOSSA_RUST_NA_EXACT=off`) or using fewer than 32 rows per chunk makes
// the full state bit-identical to the replay (checked at 16 to 2048 rows).
// With dense Steel off and b, the logits of the K2 prompts are byte-equal at
// 256, 512, 1024 and 2048 rows, and K2 passes
// (docs/perf/flashnext-row-prefill-na-exact.md).
// 1024 was selected by screening 512/1024/2048 against 256, then confirmed
// against 256 in a paired bench: 1.05x at 4096 and 1.06x at 32768 tokens,
// +0.7 GB peak footprint (M5 Max). Rows 16 (the previous default) restore the
// replay bits with dense Steel off. Under memory pressure the chunk halves
// down to 16 rows (`guarded_prefill_rows`).
const DEFAULT_PREFILL_ROWS: usize = 1024;

/// Default chunk size of the FAST prefill (on by default). Re-measured on 16 Dec 2026
/// (main 61b558bd, Qwen4-35B-A3B, M5 Max, paired ABBA against 1024 rows):
/// 1.021x at 4096 tokens (6 blocks) and 1.045x at 32768 (2 blocks), FAST
/// teacher-forced logits byte-equal to 1024 rows on the three G prompts,
/// peak footprint +1.1 GB at 4096 and +1.3 GB at 32768.
const DEFAULT_FAST_PREFILL_ROWS: usize = crate::qwen4_generation::PREFIX_CHUNK_ROWS;

/// A completed chunk's pre-mixer residuals, base index and row count. Called
/// outside the row matmul scope; must finish before the GPU buffer is reused.
type ResidualVisitor<'a, P> =
    dyn FnMut(&mut FlashNextSession, usize, usize, ChunkOutput<'_>, &mut P) -> Result<()> + 'a;

struct ChunkOutput<'a> {
    residuals: &'a BufferRef,
    taps: Option<&'a Buffer>,
    /// Completed trunk scratch and the idle ping-pong buffer. Neither
    /// staging slot is available: the next chunk may already be staged.
    spare: Option<(&'a RowBuffers, &'a BufferRef)>,
}

#[cfg(test)]
type SeedVisitor<'a> = dyn FnMut(&FlashNextSession, &BufferRef, &[usize]) -> Result<()> + 'a;

/// Cooperative MoE follows FAST unless `SARAGOSSA_QWEN4_PREFILL_COOP` overrides
/// it. Eligible FAST chunks use compact BM32, with grouped MoE as the fallback.
/// Without cooperative kernels the row gather stays in use.
pub(in crate::decode_resident::flash_next) fn prefill_coop_enabled(fast: bool) -> bool {
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ON.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_COOP")
            .and_then(|v| crate::runtime_flags::env_flag_value(&v))
    })
    .unwrap_or(fast)
}

/// Rows per prefill chunk, frozen at first use (docs/design/configuration.md).
pub(in crate::decode_resident::flash_next) fn prefill_rows() -> usize {
    static ROWS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let rows = *ROWS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_ROWS").and_then(|v| v.parse().ok())
    });
    rows.unwrap_or_else(|| {
        if crate::runtime_flags::qwen4_prefill_fast() {
            DEFAULT_FAST_PREFILL_ROWS
        } else {
            DEFAULT_PREFILL_ROWS
        }
    })
}

/// Row trunk storage. Prefill and verification own separate allocations.
pub(super) struct RowBuffers {
    rows: usize,
    /// Packed DFlash attention HC inputs; shared with VerifyBuffers for verification.
    pub(super) dflash_taps: Option<Buffer>,
    /// Ping-pong hc residuals `[rows, width]`.
    h: [Buffer; 2],
    /// Hyper-connection scratch of all rows (the injection is read by the
    /// combine after the batched branch).
    hc: HcRowsScratch,
    /// Host inputs, double-buffered so the next chunk is staged while the
    /// GPU runs the current one: embedding streams `[rows, width]` or repeated
    /// token indices for the resident gather, plus the PLE bytes of each row.
    input: [Buffer; 2],
    ple_bytes: [Vec<Buffer>; 2],
    /// Allocated only for FAST prefill; verification keeps the reference scan.
    ple: Option<PleRowsScratch>,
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
    /// Full trunk layers only. Released before caching the row buffers.
    qsa_mirrors: Vec<KvMirror>,
}

/// Upper bound per row for lazy scratch, including the session's MoE and
/// DeltaNet leases and the executor's exact NA pieces. Budget a cold pool
/// even on growth because the previous allocation survives until replacement.
// NOTE: measured bound, not derived: the peak footprint grew by 0.9 MB per
// row from 256 to 1024 rows (Qwen4-35B-A3B, 4096 and 32768 tokens), row
// buffers included. Derive it from the executor if another model needs more.
pub(super) const EXECUTOR_ROW_BYTES: u64 = 1 << 20;

/// Row storage shared by prefill's workspace budget and verify's resident
/// budget; PLE input bytes may include more than one embedding table.
pub(super) fn row_buffers_bytes(
    c: &Qwen4ExpConfig,
    capacity: usize,
    rows: usize,
    ple_bytes: u64,
) -> u64 {
    let q_dim = c.heads * c.head_dim;
    let kv_dim = c.kv_heads * c.head_dim;
    let qsa = 3 * q_dim + 2 * kv_dim + (c.indexer_heads + 1) * c.indexer_head_dim;
    let floats = 6 * c.hc_width()
        + c.hc_lowrank * (1 + DOWN_CHUNKS)
        + c.hc_count * INJECT_CHUNKS
        + 3 * c.hidden
        + qsa;
    let dims = QsaDecodeDims {
        hidden: c.hidden,
        heads: c.heads,
        kv_heads: c.kv_heads,
        head_dim: c.head_dim,
        rotary_dim: c.rotary_dim,
        eps: c.rms_eps,
        dense_max: dense_max_visible(c.indexer_budget, c.indexer_compress),
        #[cfg(test)]
        query_offset: 0,
        #[cfg(test)]
        index_query_offset: 0,
    };
    let idx = IndexerDims {
        heads: c.indexer_heads,
        head_dim: c.indexer_head_dim,
        compress: c.indexer_compress,
        keep: c.indexer_budget / c.indexer_compress,
    };
    rows as u64 * ((floats * 4) as u64 + 2 * ple_bytes)
        + QsaRowsScratch::bytes(rows, dims, idx, capacity)
}

impl RowBuffers {
    fn fits(&self, rows: usize) -> bool {
        self.rows >= rows
            && self.ple.is_some() == fast_prefill_projections(rows, false)
            // A retained short up buffer cannot serve a later unfused scope.
            && (self.hc.up.length() == self.hc.normed.length()
                || rows < HcUpMix::MIN_ROWS
                || HcUpMix::enabled())
    }

    pub(super) fn allocated_bytes(&self) -> u64 {
        self.h
            .iter()
            .chain(&self.input)
            .chain(self.ple_bytes.iter().flatten())
            .chain(&self.qsa)
            .chain([
                &self.hc.normed,
                &self.hc.low,
                &self.hc.up,
                &self.hc.inject,
                &self.hc.down_partial,
                &self.x,
                &self.branch,
                &self.zero,
            ])
            .map(|b| b.length())
            .sum::<u64>()
            + self
                .dflash_taps
                .as_ref()
                .map_or(0, |buffer| buffer.length())
            + self.qsa_rows.allocated_bytes()
            + self.ple.as_ref().map_or(0, PleRowsScratch::allocated_bytes)
            + self
                .hc
                .normed_bf16
                .as_ref()
                .map_or(0, |buffer| buffer.length())
    }
}

impl FlashNextSession {
    fn qsa_mirror_plan(&mut self, rows: usize, tokens: usize) -> Result<MirrorPlan> {
        // NOTE: With prefix reuse the input describes the whole prompt.
        // Otherwise a prefill can append to a live decode or restored prefix.
        let base = if self.prefix.is_some() {
            0
        } else {
            self.position
        };
        let Some(end) =
            MirrorPlan::eligible_end(self.qsa_dims, self.indexer_dims, rows, base, tokens)
        else {
            return Ok(MirrorPlan::default());
        };
        let device = self.executor.device();
        if !self
            .kernels
            .prepare_fast_prefill(device)?
            .prepare_qsa_bf16_kv(device)?
        {
            return Ok(MirrorPlan::default());
        }
        let layers = self
            .weights
            .layers
            .iter()
            .filter(|layer| matches!(layer.mixer, MixerWeights::Full(_)))
            .count();
        Ok(MirrorPlan {
            tokens: end.min(self.capacity),
            layers,
        })
    }

    /// Short tails use the old projection. MTP seed also borrows the full
    /// up allocation for its hidden projection, independently of trunk HC.
    fn hc_up_rows(&self, rows: usize, fast: bool) -> usize {
        let dims = self.hc_dims;
        if fast
            && rows >= HcUpMix::MIN_ROWS
            && self.weights.mtp.is_none()
            && HcUpMix::requested(dims.hc, dims.hidden, dims.lowrank)
            && self
                .weights
                .layers
                .iter()
                .all(|l| l.attn_hc.up_mix.is_some() && l.mlp_hc.up_mix.is_some())
        {
            HcUpMix::MIN_ROWS - 1
        } else {
            rows
        }
    }

    /// FAST stages PLE directly into its contiguous pair of input buffers.
    fn prefill_buffer_bytes(&self, rows: usize) -> u64 {
        let fast = fast_prefill_projections(rows, false);
        let ple_bytes = self.ple_state.bytes.length();
        let base = row_buffers_bytes(
            &self.ckpt.config,
            self.capacity,
            rows,
            if fast { 0 } else { ple_bytes },
        ) + self.dflash_taps.as_ref().map_or(0, |taps| {
            (rows * taps.layers.len() * self.ckpt.config.hidden * 4) as u64
        });
        if !fast {
            return base;
        }
        let omitted = (rows - self.hc_up_rows(rows, fast)) * self.hc_dims.width() * 4;
        base - omitted as u64
            + hc_bf16_mirror_bytes(self.hc_dims, rows)
            + PleRowsScratch::bytes(rows, self.hc_dims, self.weights.ple.ple_dim, ple_bytes)
    }

    /// The process footprint already includes a retained workspace. Keep
    /// the conservative executor budget even when its own pool is warm.
    fn row_prefill_bytes(&self, rows: usize, tokens: usize) -> Result<u64> {
        let mut base = rows as u64 * EXECUTOR_ROW_BYTES;
        if !self.prefill_buffers.as_ref().is_some_and(|b| b.fits(rows)) {
            base = base.saturating_add(self.prefill_buffer_bytes(rows));
        }
        if !fast_prefill_projections(rows, false) {
            return Ok(base);
        }
        // The extra FAST matmul and grouping buffers still use exact cache
        // keys. Budget both lengths here. A one-row tail goes through replay.
        let mut scratch = std::collections::HashSet::new();
        with_fast_matmuls(true, || {
            for batch in [rows, tokens % rows].into_iter().filter(|&n| n >= 2) {
                for weight in [&self.weights.ple.key_proj, &self.weights.ple.value_proj] {
                    if let Some(key) = self.executor.affine_lhs_scratch_key(weight, batch, true) {
                        scratch.insert(key);
                    }
                }
                for layer in &self.weights.layers {
                    let mut projection =
                        |weight: &MetalLinearWeightBuffers, prefer_fast, linear| {
                            if let Some(key) =
                                self.executor
                                    .affine_lhs_scratch_key(weight, batch, prefer_fast)
                            {
                                scratch.insert(key);
                            }
                            if linear {
                                self.executor.linear_by_quant_shape_scratch_keys(
                                    weight,
                                    batch,
                                    true,
                                    &mut scratch,
                                );
                            }
                        };
                    match &layer.mixer {
                        MixerWeights::Linear(w) => {
                            match &w.qkv_z {
                                MetalLinearAttnResidentPairWeights::Concat(weight) => {
                                    projection(weight, false, true)
                                }
                                MetalLinearAttnResidentPairWeights::Split { first, second } => {
                                    projection(first, false, true);
                                    projection(second, false, true);
                                }
                            }
                            if let Some(full) = &w.full {
                                projection(&full.in_proj, false, true);
                            }
                            if let MetalLinearAttnResidentPairWeights::Concat(ba) = &w.beta_gate {
                                if ba.dn_ba_nax(self.linear_spec, batch, self.dflash_taps.is_some())
                                    && (w.full.is_none()
                                        || !crate::runtime_flags::metal_flags::linear_full_concat_enabled())
                                {
                                    projection(ba, false, true);
                                }
                            }
                            projection(&w.out_proj, false, true);
                        }
                        MixerWeights::Full(w) => {
                            for weight in [&w.q_proj, &w.k_proj, &w.v_proj, &w.o_proj] {
                                projection(weight, true, false);
                            }
                            if let Some(indexer) = &w.indexer {
                                projection(&indexer.qk_proj, true, false);
                            }
                        }
                    }
                    for hc in [&layer.attn_hc, &layer.mlp_hc] {
                        for weight in [&hc.down, &hc.up] {
                            self.executor.linear_by_quant_shape_scratch_keys(
                                weight,
                                batch,
                                true,
                                &mut scratch,
                            );
                        }
                        if self.hc_dims.lowrank >= self.hc_dims.hc {
                            if let Some(inject) = hc.inject_linear(self.hc_dims) {
                                self.executor.linear_by_quant_shape_scratch_keys(
                                    &inject,
                                    batch,
                                    true,
                                    &mut scratch,
                                );
                            }
                        }
                    }
                    self.executor.shared_rows_coop_scratch_keys(
                        &layer.moe,
                        batch,
                        self.ckpt.config.top_k,
                        true,
                        None,
                        &mut scratch,
                    );
                }
            }
        });
        Ok(base.saturating_add(self.executor.missing_scratch_bytes(&scratch)?))
    }

    /// First chunk size and optional QSA mirror admitted by the process guard.
    /// Halve down to 16 only if the rows and consumer staging alone fail. The
    /// row buffers already budget both GPU residuals, retained through MTP
    /// seeding; only embeddings and buffer handles need additional storage.
    ///
    /// # Errors
    ///
    /// Returns [`InferError::MemoryGuard`] if 16 rows (or a shorter initial chunk) do not fit,
    /// or a Metal error if FAST scratch or pipeline preparation fails.
    fn guarded_prefill_rows(
        &mut self,
        mut rows: usize,
        tokens: usize,
        extra_bytes: impl Fn(usize) -> u64,
    ) -> Result<(usize, MirrorPlan)> {
        #[cfg(test)]
        let mut host = HostPhase::new("guard", "workspace fit");
        let guard = crate::memory_guard::process_memory_guard();
        if rows > 1 {
            self.prefill_buffers.take_if(|b| !b.fits(rows));
        }
        loop {
            // NOTE: Halving the chunk can turn a replay tail into a batched
            // sparse row or vice versa. Keep the plan for the accepted shape.
            #[cfg(test)]
            host.next("mirror plan and pipelines");
            let mirrors = self.qsa_mirror_plan(rows, tokens)?;
            // NOTE: Each eviction repeats the scratch estimate for the same
            // row count. Cache it per size if guard retries show up in profiles.
            #[cfg(test)]
            host.next("scratch budget");
            let bytes = self
                .row_prefill_bytes(rows, tokens)?
                .saturating_add(extra_bytes(rows));
            // Release optional checkpoints before changing the cold shape.
            #[cfg(test)]
            host.next("memory admission");
            match mirrors.admit(guard, bytes) {
                Ok(plan) => return Ok((rows, plan)),
                Err(error) => {
                    rows = crate::qwen4_generation::prefill_retry_rows(
                        rows,
                        self.evict_prefix().is_some(),
                    )
                    .ok_or(InferError::MemoryGuard(error))?;
                }
            }
        }
    }

    /// Row buffers for a prefill of `rows`-row chunks: under FAST, also the
    /// prepared FAST pipelines and the PLE row scratch the chunk loop reads.
    fn prefill_row_buffers(&mut self, rows: usize) -> Result<Box<RowBuffers>> {
        if let Some(buffers) = self.prefill_buffers.take().filter(|b| b.fits(rows)) {
            return Ok(buffers);
        }
        #[cfg(test)]
        let mut host = HostPhase::new("allocation", "row buffers");
        let fast = fast_prefill_projections(rows, false);
        let mut buffers = Box::new(self.allocate_row_buffers(rows, fast));
        if fast {
            #[cfg(test)]
            host.next("prepare FAST pipelines");
            self.kernels.prepare_fast_prefill(self.executor.device())?;
            #[cfg(test)]
            host.next("HC and PLE scratch");
            let mirror_bytes = hc_bf16_mirror_bytes(self.hc_dims, rows);
            if mirror_bytes > 0 {
                buffers.hc.normed_bf16 = Some(
                    self.executor
                        .device()
                        .new_buffer(mirror_bytes, MTLResourceOptions::StorageModePrivate),
                );
            }
            buffers.ple = Some(PleRowsScratch::new(
                &self.executor,
                rows,
                self.hc_dims,
                self.weights.ple.ple_dim,
                self.ple_state.bytes.length(),
            ));
        }
        Ok(buffers)
    }

    pub(super) fn row_buffers(&self, rows: usize) -> RowBuffers {
        self.allocate_row_buffers(rows, false)
    }

    fn allocate_row_buffers(&self, rows: usize, fast: bool) -> RowBuffers {
        let c = &self.ckpt.config;
        let width = self.hc_dims.width();
        let ple_len = self.ple_state.bytes.length();
        let scalar_rows = if fast { 0 } else { rows };
        RowBuffers {
            rows,
            dflash_taps: self
                .dflash_taps
                .as_ref()
                .map(|taps| zeros(&self.executor, rows * taps.layers.len() * c.hidden)),
            h: [
                zeros(&self.executor, rows * width),
                zeros(&self.executor, rows * width),
            ],
            hc: HcRowsScratch {
                normed: zeros(&self.executor, rows * width),
                normed_bf16: None,
                low: zeros(&self.executor, rows * c.hc_lowrank),
                up: zeros(&self.executor, self.hc_up_rows(rows, fast) * width),
                inject: zeros(&self.executor, rows * c.hc_count * INJECT_CHUNKS),
                down_partial: zeros(&self.executor, rows * c.hc_lowrank * DOWN_CHUNKS),
            },
            input: [
                zeros(&self.executor, rows * width),
                zeros(&self.executor, rows * width),
            ],
            ple_bytes: [(); 2].map(|()| {
                (0..scalar_rows)
                    .map(|_| {
                        self.executor
                            .device()
                            .new_buffer(ple_len, MTLResourceOptions::StorageModeShared)
                    })
                    .collect()
            }),
            ple: None,
            qsa_mirrors: Vec::new(),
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
        if crate::runtime_flags::qwen4_prefill_profile() {
            PrefillTimings::run("ar", tokens.len(), |profile| {
                self.prefill_with_residuals(tokens, rows, None, None, profile)
            })
        } else {
            self.prefill_with_residuals(tokens, rows, None, None, &mut ())
        }
    }

    /// Prefills all but the last prompt token and seeds the MTP history with
    /// `(h[j - 1], prompt[j])`. The last token is left to the existing verify
    /// step, which produces the pending token and the cycle's trunk residual.
    /// The guarded row buffers retain the chunk's pre-mixer residuals on the
    /// GPU until one state-only MTP submission has consumed all its pairs.
    ///
    /// # Errors
    ///
    /// Returns prefill or MTP errors, an empty prompt or unexpected live state.
    /// A configured history resolves its own reset or restore after admission.
    /// A partial seed invalidates the session; a new generation must reset it.
    pub(crate) fn prefill_mtp(&mut self, prompt: &[usize]) -> Result<()> {
        self.prefill_mtp_with_rows(
            prompt,
            prefill_rows(),
            #[cfg(test)]
            None,
        )
    }

    fn prefill_mtp_with_rows(
        &mut self,
        prompt: &[usize],
        rows: usize,
        #[cfg(test)] observe_seed: Option<&mut SeedVisitor<'_>>,
    ) -> Result<()> {
        if crate::runtime_flags::qwen4_prefill_profile() {
            PrefillTimings::run("mtp", prompt.len().saturating_sub(1), |profile| {
                self.prefill_mtp_profiled(
                    prompt,
                    rows,
                    profile,
                    #[cfg(test)]
                    observe_seed,
                )
            })
        } else {
            self.prefill_mtp_profiled(
                prompt,
                rows,
                &mut (),
                #[cfg(test)]
                observe_seed,
            )
        }
    }

    fn prefill_mtp_profiled<P: PrefillProfile>(
        &mut self,
        prompt: &[usize],
        rows: usize,
        profile: &mut P,
        #[cfg(test)] mut observe_seed: Option<&mut SeedVisitor<'_>>,
    ) -> Result<()> {
        self.refuse_poisoned()?;
        self.refuse_pending()?;
        let (_, prefix) = prompt
            .split_last()
            .ok_or_else(|| InferError::Config("empty MTP prompt".to_string()))?;
        if self.mtp_rows().is_none()
            || (self.prefix.is_none() && (self.position != 0 || self.mtp_rows() != Some(0)))
        {
            return Err(InferError::Config(
                "MTP prefill requires an empty trunk and MTP history".to_string(),
            ));
        }
        if prompt.len() > self.capacity || prompt.iter().any(|&t| t >= self.ckpt.config.vocab) {
            return Err(InferError::Config("invalid MTP prompt".to_string()));
        }
        if prefix.is_empty() {
            if self.prefix.is_some() {
                self.reset()?;
            }
            return Ok(());
        }
        let result = self.prefill_with_residuals(
            prefix,
            rows,
            Some(prompt),
            Some(&mut |session, base, count, output, profile: &mut P| {
                let tokens = &prompt[base + 1..base + count + 1];
                #[cfg(test)]
                let before = crate::metal_backend::ops::shadow::plan_count();
                profile.span(Phase::Seed, |profile| {
                    session.mtp_seed_chunk(output.residuals, tokens, output.spare, profile)
                })?;
                #[cfg(test)]
                assert_eq!(
                    before,
                    crate::metal_backend::ops::shadow::plan_count(),
                    "plan entered MTP history"
                );
                #[cfg(test)]
                if let Some(observe) = observe_seed.as_deref_mut() {
                    observe(session, output.residuals, tokens)?;
                }
                Ok(())
            }),
            profile,
        );
        if result.is_err() {
            // The trunk may have committed a whole chunk while only a prefix
            // of its MTP pairs committed. Do not expose that as resumable state.
            self.poisoned = true;
        }
        result
    }

    /// Consumes each committed capture chunk before the prefill buffers are reused.
    /// The visitor can project directly on the GPU; only the CPU oracle reads taps.
    pub(in crate::decode_resident::flash_next) fn prefill_dflash_with(
        &mut self,
        tokens: &[usize],
        sequential: bool,
        visit: &mut dyn FnMut(&mut Self, usize, &Buffer) -> Result<()>,
    ) -> Result<()> {
        self.refuse_poisoned()?;
        self.refuse_pending()?;
        self.dflash_tap_width()?;
        if tokens.len() > self.capacity.saturating_sub(self.position)
            || tokens.iter().any(|&token| token >= self.ckpt.config.vocab)
        {
            return Err(InferError::Config(
                "invalid DFlash prefill tokens or capacity".into(),
            ));
        }
        let rows = if sequential { 1 } else { prefill_rows() };
        let result = self.prefill_with_residuals(
            tokens,
            rows,
            None,
            Some(&mut |session, _, rows, output, _| {
                let taps = output
                    .taps
                    .ok_or_else(|| InferError::Metal("DFlash prompt taps missing".into()))?;
                visit(session, rows, taps)
            }),
            &mut (),
        );
        // The target may have advanced farther than its capture consumer.
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    fn prefill_with_residuals<P: PrefillProfile>(
        &mut self,
        tokens: &[usize],
        rows: usize,
        mtp_prompt: Option<&[usize]>,
        mut visit: Option<&mut ResidualVisitor<'_, P>>,
        profile: &mut P,
    ) -> Result<()> {
        #[cfg(test)]
        let mut host = HostPhase::new("prefill host", "setup");
        let _observation = self.trace.observe();
        let seed = visit.is_some();
        let embedding_bytes = (self.ckpt.config.hidden * std::mem::size_of::<f32>()) as u64;
        let extra_bytes = |rows: usize| {
            if seed {
                // Both seed paths keep one embedding slot per row. The
                // per-row handles cover the batched u32 host and GPU IDs.
                // FC, HC and QSA reuse the completed trunk's row scratch.
                rows as u64 * (embedding_bytes + std::mem::size_of::<Buffer>() as u64)
                    + embedding_bytes
            } else {
                0
            }
        };
        if rows <= 1 {
            profile.rows(1);
            if seed {
                self.prefill_buffers = None;
                crate::memory_guard::process_memory_guard()
                    .check_allocation(extra_bytes(1))
                    .map_err(InferError::MemoryGuard)?;
            }
            for (j, &token) in tokens.iter().enumerate() {
                self.replay_profiled(token, profile)?;
                if let Some(visit) = visit.as_deref_mut() {
                    self.visit_replayed_residual(j, visit, profile)?;
                }
            }
            return Ok(());
        }
        // A smaller chunk under memory pressure changes the bits only where the
        // exact NA applies (chunks of 32 rows or more), within K2.
        #[cfg(test)]
        host.next("guard");
        let (rows, mirrors) =
            self.guarded_prefill_rows(rows.min(tokens.len().max(1)), tokens.len(), extra_bytes)?;
        profile.rows(rows);
        #[cfg(test)]
        {
            self.guarded_chunk_rows = rows;
        }
        // Guard the full cold shape first. A smaller guarded chunk can select
        // different kernels, even when it divides a checkpoint exactly.
        #[cfg(test)]
        host.next("prefix check");
        let reused = self.rewind_prefix(tokens, rows, mtp_prompt)?;
        if reused == tokens.len() {
            return Ok(());
        }
        if tokens.len() - reused == 1 {
            self.replay_profiled(tokens[reused], profile)?;
            if let Some(visit) = visit.as_deref_mut() {
                self.visit_replayed_residual(reused, visit, profile)?;
            }
            return Ok(());
        }
        // NOTE: A failed mirror allocation must leave reusable row buffers in place.
        #[cfg(test)]
        host.next("allocate QSA mirrors");
        let mirrors = mirrors.allocate(self.executor.device())?;
        #[cfg(test)]
        host.next("acquire workspace");
        let mut buffers = self.prefill_row_buffers(rows)?;
        #[cfg(test)]
        host.next("chunks and context");
        buffers.qsa_mirrors = mirrors;
        let mut chunks = tokens[reused..].chunks(rows).enumerate().peekable();
        // Host inputs of chunk i + 1 are staged while the GPU runs chunk i
        // (slot i % 2); a single-token chunk (only the last) is a replay.
        let mut context = self.ple_state.context.clone();
        if let Some((_, first)) = chunks.peek() {
            #[cfg(test)]
            host.next("stage first");
            let trace = self.trace.prefill("prefill chunk");
            let staging = trace.start();
            self.stage_chunk::<crate::metal_backend::observer::Active>(
                &buffers,
                0,
                first,
                &mut context,
                None,
            )?;
            trace.finish("staging", staging);
        }
        #[cfg(test)]
        host.next("chunk loop");
        while let Some((i, chunk)) = chunks.next() {
            if chunk.len() == 1 {
                self.replay_profiled(chunk[0], profile)?;
                if let Some(visit) = visit.as_deref_mut() {
                    self.visit_replayed_residual(reused + i * rows, visit, profile)?;
                }
                continue;
            }
            let next = chunks
                .peek()
                .filter(|(_, next)| next.len() > 1)
                .map(|(_, next)| (*next, (i + 1) % 2));
            let cur = self.prefill_chunk(&buffers, i % 2, chunk, &mut context, next, profile)?;
            if let Some(visit) = visit.as_deref_mut() {
                profile.span(Phase::Residual, |profile| {
                    visit(
                        self,
                        reused + i * rows,
                        chunk.len(),
                        ChunkOutput {
                            residuals: &buffers.h[cur],
                            taps: buffers.dflash_taps.as_ref(),
                            spare: Some((&buffers, &buffers.h[1 - cur])),
                        },
                        profile,
                    )
                })?;
            }
            if self.prefix.is_some() && rows == DEFAULT_FAST_PREFILL_ROWS && chunk.len() == rows {
                if let Err(error) = self.save_prefix(
                    &tokens[..self.position],
                    mtp_prompt.map(|_| &*buffers.h[cur]),
                ) {
                    // A failed save drops the detached history. The live rows
                    // are still valid, so finish the prompt without checkpoints.
                    static WARNED: std::sync::Once = std::sync::Once::new();
                    WARNED.call_once(|| {
                        stderrln!("warning: Qwen4 prefix checkpoint failed, continuing without cache: {error}");
                    });
                }
            }
        }
        // All submissions and visitors are synchronous. Discard the workspace
        // on any error above, including staging or a failed completion.
        #[cfg(test)]
        host.next("release mirrors and retain workspace");
        buffers.qsa_mirrors.clear();
        self.prefill_buffers = Some(buffers);
        Ok(())
    }

    fn visit_replayed_residual<P: PrefillProfile>(
        &mut self,
        j: usize,
        visit: &mut ResidualVisitor<'_, P>,
        profile: &mut P,
    ) -> Result<()> {
        profile.span(Phase::Residual, |profile| {
            // Each layer swaps twice (attention, MoE); PLE alone swaps once.
            // replay leaves this pre-mixer residual intact, as does mtp_seed_chunk.
            let cur = usize::from(self.ckpt.config.ple_layer < self.weights.layers.len());
            let h = self.h[cur].clone();
            let taps = self.dflash_taps.as_ref().map(|taps| taps.buffer.clone());
            visit(
                self,
                j,
                1,
                ChunkOutput {
                    residuals: &h,
                    taps: taps.as_ref(),
                    spare: None,
                },
                profile,
            )
        })
    }

    /// Host inputs of `tokens` into slot `slot`: embedding streams and PLE
    /// bytes; `context` advances over the tokens.
    pub(super) fn stage_chunk<O: Observer>(
        &self,
        buffers: &RowBuffers,
        slot: usize,
        tokens: &[usize],
        context: &mut NgramContext,
        mut contexts: Option<&mut Vec<NgramContext>>,
    ) -> Result<()> {
        #[cfg(test)]
        let mut host = HostPhase::new("staging", "validate ids");
        let c = &self.ckpt.config;
        if tokens.iter().any(|&t| t >= c.vocab) {
            return Err(InferError::Shape(format!(
                "prefill: token outside the vocabulary in {tokens:?}"
            )));
        }
        let p = &self.ckpt.ngram_params;
        #[cfg(test)]
        host.next("embedding reads and upload");
        self.stage_embeddings::<O>(tokens, &buffers.input[slot])?;
        #[cfg(test)]
        host.next("n-gram ids");
        let mut ple_ids = Vec::new();
        for (r, &token) in tokens.iter().enumerate() {
            let ids = context.step(
                token as u64,
                c.heads_per_ngram,
                &p.multipliers,
                &p.vocab_sizes,
                &p.offsets,
            );
            if buffers.ple.is_some() {
                ple_ids.push(ids);
            } else {
                stage_rows::<O>(&self.ckpt, &ids, &buffers.ple_bytes[slot][r])?;
            }
            if let Some(contexts) = contexts.as_mut() {
                contexts.push(context.clone());
            }
        }
        #[cfg(test)]
        host.next("PLE gather and upload");
        if let Some(ple) = &buffers.ple {
            stage_rows_batch::<O>(&self.ckpt, &ple_ids, &ple.input[slot])?;
        }
        Ok(())
    }

    /// Runs the chunk staged in `slot` (`tokens`, `context` already advanced
    /// over them) and stages `next` into its slot while the GPU runs; a
    /// staging error is returned after this chunk completes. Returns the
    /// pre-mixer residual's ping-pong index, valid until the next chunk.
    fn prefill_chunk(
        &mut self,
        buffers: &RowBuffers,
        slot: usize,
        tokens: &[usize],
        context: &mut NgramContext,
        next: Option<(&[usize], usize)>,
        profile: &mut impl PrefillProfile,
    ) -> Result<usize> {
        #[cfg(test)]
        let mut host = HostPhase::new("chunk", "checks and rollback metadata");
        self.refuse_poisoned()?;
        self.refuse_pending()?;
        let rows = tokens.len();
        if self.position + rows > self.capacity {
            return Err(InferError::Config(format!(
                "Flash-Next prefill: {rows} rows beyond the capacity {}",
                self.capacity
            )));
        }
        let trace = self.trace.prefill("prefill chunk");
        let encoding = trace.start();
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
        #[cfg(test)]
        host.next("new command and encoder");
        let queue = self.queue.clone();
        let command_buffer = queue.new_command_buffer();
        // Profiling (devtools): one profiled "step" per chunk.
        #[cfg(feature = "devtools")]
        let mut profiler = self.profiler.take();
        #[cfg(feature = "devtools")]
        let mut encoders: Encoders<'_> = match profiler.as_mut() {
            Some(profiler) => {
                profiler.begin_step();
                Encoders::profiled(command_buffer, profiler)
            }
            None => Encoders::single(command_buffer),
        };
        #[cfg(not(feature = "devtools"))]
        let mut encoders: Encoders<'_> = Encoders::single(command_buffer);
        #[cfg(test)]
        host.next("encode input");
        let encoded = crate::metal_backend::with_row_exact_matmuls(|| {
            // The staged streams become the residual rows on the GPU, so the
            // host may restage `input[slot]` once this buffer completes.
            let encoder = row_stage!(encoders, Hc, "input copy");
            self.encode_embeddings(encoder, &buffers.input[slot], &buffers.h[0], rows)?;
            post_dispatch_barrier(&encoder);
            #[cfg(test)]
            host.next("encode trunk");
            self.encode_rows(&mut encoders, buffers, rows, base.0, slot, None)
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
        #[cfg(test)]
        host.next("end encoding");
        encoders.end();
        #[cfg(feature = "devtools")]
        {
            self.profiler = profiler;
        }
        trace.finish("encode", encoding);
        #[cfg(test)]
        host.next("submit through completion");
        let mut staged = Ok(());
        let committed = {
            let mut stage_next = || {
                if let Some((next, next_slot)) = next {
                    #[cfg(test)]
                    let _next = HostPhase::new("overlap", "stage next");
                    let staging = trace.start();
                    staged = self.stage_chunk::<crate::metal_backend::observer::Active>(
                        buffers, next_slot, next, context, None,
                    );
                    trace.finish("staging", staging);
                }
                true
            };
            profile.submit(trace, command_buffer, Some(&mut stage_next))
        };
        #[cfg(test)]
        host.next("publish state");
        self.finish_submission::<crate::metal_backend::observer::Active>(
            command_buffer,
            committed,
            base.0 + rows,
        )?;
        self.ple_state.context = after_chunk;
        staged?;
        encoded
    }

    /// Encodes the shared row trunk, then every row's final mixer and argmax.
    /// Full captures keep the existing acceptance path independent of the
    /// DeltaNet journal layout and work for every prefix, including one row.
    pub(super) fn encode_verify_rows<O: Observer>(
        &mut self,
        encoders: &mut Encoders<'_, O>,
        verify: &VerifyBuffers,
        rows: usize,
        base: usize,
    ) -> Result<()> {
        debug_assert!((1..=VERIFY_ROWS).contains(&rows));
        #[cfg(test)]
        crate::metal_backend::ops::shadow::verify(true, rows);
        let buffers = &verify.batched;
        #[cfg(test)]
        let width = self.hc_dims.width();
        let encoder = row_stage!(encoders, Hc, "input staging");
        self.encode_embeddings(encoder, &buffers.input[0], &buffers.h[0], rows)?;
        #[cfg(test)]
        if self.verify_mutation == Some(super::VerifyMutation::AliasFirstRow) {
            for r in 1..rows {
                self.executor.encode_copy_with_offsets(
                    encoder,
                    &buffers.input[0],
                    0,
                    &buffers.h[0],
                    (r * width * 4) as u64,
                    width,
                )?;
            }
        }
        post_dispatch_barrier(&encoder);
        self.encode_rows(encoders, buffers, rows, base, 0, Some(verify))?;
        let encoder = row_stage!(encoders, LmHead, "projection (may fuse partial argmax)");
        // The row-exact scope selects the u6 qmv rows path. Reduction uses
        // the solo argmax kernels, including their lowest-index tie-break.
        {
            #[cfg(feature = "devtools")]
            let mut stages = encoders.head_hook();
            self.executor.encode_lm_head_argmax_rows_buffers_staged(
                encoder,
                &buffers.x,
                &self.weights.lm_head,
                &verify.indices,
                0,
                0,
                rows,
                self.ckpt.config.hidden,
                #[cfg(feature = "devtools")]
                stages.as_mut().map(|hook| hook as &mut _),
            )?;
        }
        #[cfg(feature = "devtools")]
        let encoder = encoders.at(Brick::Sampling)?;
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Capture every pre-mixer residual even when the last combine already
    /// computed the mixer's down partials.
    fn encode_verify_mixer<O: Observer>(
        &self,
        encoders: &mut Encoders<'_, O>,
        verify: &VerifyBuffers,
        rows: usize,
        cur: usize,
        pending: Option<hc_boundary::Site<'_>>,
    ) -> Result<()> {
        let buffers = &verify.batched;
        let width = self.hc_dims.width();
        #[cfg(test)]
        if let Some(r) = self.fail_verify_row.filter(|&r| r < rows) {
            return Err(InferError::Metal(format!(
                "verification: injected encoding failure at row {r}"
            )));
        }
        #[cfg(test)]
        let source = if self.verify_mutation == Some(super::VerifyMutation::WrongResidual) {
            1 - cur
        } else {
            cur
        };
        #[cfg(not(test))]
        let source = cur;
        let encoder = row_stage!(encoders, Mixer, "residual captures");
        for (r, residual) in verify.residual.iter().enumerate().take(rows) {
            self.executor.encode_copy_with_offsets(
                encoder,
                &buffers.h[source],
                (r * width * 4) as u64,
                residual,
                0,
                width,
            )?;
        }
        if let Some(site) = pending {
            debug_assert!(std::ptr::eq(site.weights, &self.weights.mixer));
            let encoder = row_stage!(encoders, Mixer, "silu/up/mix/inject");
            site.mix(encoder, &buffers.hc, &buffers.x)?;
        } else {
            let encoder = row_stage!(encoders, Mixer, "norm");
            #[cfg(feature = "devtools")]
            let mut stages = encoders.stage_hook(Brick::Mixer);
            encode_hc_mix_rows_contig(
                &self.kernels,
                &self.executor,
                encoder,
                &self.weights.mixer,
                &buffers.hc,
                self.hc_dims,
                rows,
                &buffers.h[cur],
                &buffers.x,
                false,
                None,
                #[cfg(feature = "devtools")]
                stages.as_mut().map(|hook| hook as &mut _),
            )?;
        }
        Ok(())
    }

    /// Encodes the trunk layers of `rows` rows starting at `base`, returning
    /// the residual's ping-pong slot before the final mixer.
    fn encode_rows<O: Observer>(
        &mut self,
        encoders: &mut Encoders<'_, O>,
        buffers: &RowBuffers,
        rows: usize,
        base: usize,
        slot: usize,
        verify: Option<&VerifyBuffers>,
    ) -> Result<usize> {
        #[cfg(test)]
        let mut brick = HostPhase::new("encode", "projection policy and scratch");
        let c = &self.ckpt.config;
        let (hidden, top_k, ple_layer) = (c.hidden, c.top_k, c.ple_layer);
        // Each layer finishes reading its scratch before the next writes it.
        // The session keeps the storage through commit_and_wait_with, so only
        // a completed chunk can give way to a different row count.
        let prefill = is_row_prefill(rows, verify.is_some());
        // NOTE: Only bulk prefill may unwrap the observer with encoder.raw()
        // for FAST or cooperative kernels. Verification uses typed encoders.
        let fast = fast_prefill_projections(rows, verify.is_some());
        // NOTE: Neither verification nor MTP history writes may inherit the
        // trunk's prefill policy, even when they borrow the same scratch.
        let ops = if prefill {
            crate::runtime_flags::qwen4_ops()
        } else {
            crate::runtime_flags::Qwen4Ops::default()
        };
        let projection = if ops.linear {
            Some(ProjectionRows::prefill(rows, buffers.rows, fast)?)
        } else {
            None
        };
        let row_scratch = self.qsa_row_scratch();
        let mut owned = Vec::new();
        let mut cur = 0_usize;
        let mut hc = RowHc {
            fast,
            projection,
            boundary: self.kernels.hc_boundary.as_ref().filter(|_| {
                verify.is_some() && rows > 1 && crate::runtime_flags::qwen4_hc_boundary()
            }),
            ..RowHc::default()
        };
        let (mut linear_index, mut full_index) = (0, 0);
        for index in 0..self.weights.layers.len() {
            encoders.layer(index);
            #[cfg(test)]
            if prefill {
                crate::metal_backend::ops::shadow::layer(index);
            }
            if index == ple_layer {
                #[cfg(test)]
                brick.next("PLE");
                let encoder = row_stage!(encoders, Ple, "lookup/project/gate (merged)");
                if fast {
                    let scratch = buffers.ple.as_ref().ok_or_else(|| {
                        InferError::Config("FAST prefill: PLE row scratch missing".into())
                    })?;
                    with_fast_matmuls(true, || {
                        encode_ple_rows(
                            &self.kernels,
                            &self.executor,
                            encoder.raw(),
                            &self.weights.ple,
                            &mut self.ple_state,
                            &scratch.input[slot],
                            scratch,
                            self.hc_dims,
                            rows,
                            &buffers.h[cur],
                            &buffers.h[1 - cur],
                            None,
                            projection,
                        )
                    })?;
                } else {
                    let row_bytes = (self.hc_dims.width() * std::mem::size_of::<f32>()) as u64;
                    for r in 0..rows {
                        #[cfg(test)]
                        let input = if verify.is_some()
                            && self.verify_mutation == Some(super::VerifyMutation::AliasFirstRow)
                        {
                            0
                        } else {
                            r
                        };
                        #[cfg(not(test))]
                        let input = r;
                        encode_ple_at(
                            &self.kernels,
                            &self.executor,
                            encoder,
                            &self.weights.ple,
                            &mut self.ple_state,
                            &buffers.ple_bytes[slot][input],
                            &self.ple_scratch,
                            self.hc_dims,
                            &buffers.h[cur],
                            &buffers.h[1 - cur],
                            r as u64 * row_bytes,
                        )?;
                        if let Some(verify) = verify.filter(|_| r + 1 < rows) {
                            self.executor.encode_copy_with_offsets(
                                encoder,
                                &self.ple_state.ring,
                                0,
                                &verify.ring[r],
                                0,
                                (self.ple_state.ring.length() / 4) as usize,
                            )?;
                            post_dispatch_barrier(&encoder);
                        }
                    }
                }
                debug_assert!(hc.pending.is_none());
                hc.norm_ready = false;
                cur = 1 - cur;
            }
            let layer = &self.weights.layers[index];
            // Attention hyper-connection of all rows, into `x`.
            #[cfg(test)]
            brick.next("attention HC");
            let attention_bf16 =
                self.mix_hc_rows(encoders, buffers, &layer.attn_hc, rows, cur, &mut hc)?;
            #[cfg(all(test, feature = "devtools"))]
            if row_trace::begin_layer(index) {
                row_trace::save(
                    &self.executor,
                    &*encoders.at(Brick::Hc)?,
                    &[
                        ("input", &buffers.h[cur], rows * c.hc_width()),
                        ("attention_hc", &buffers.x, rows * hidden),
                    ],
                )?;
            }
            if let (Some(taps), Some(output)) = (&self.dflash_taps, &buffers.dflash_taps) {
                if let Some(tap) = taps.layers.iter().position(|&layer| layer == index) {
                    let encoder = encoders.at(Brick::Hc)?;
                    let width = taps.layers.len() * hidden;
                    for row in 0..rows {
                        self.executor.encode_copy_with_offsets(
                            encoder,
                            &buffers.x,
                            (row * hidden * 4) as u64,
                            output,
                            ((row * width + tap * hidden) * 4) as u64,
                            hidden,
                        )?;
                    }
                    post_dispatch_barrier(&encoder);
                }
            }
            match (&layer.mixer, &mut self.states[index]) {
                (MixerWeights::Linear(w), LayerState::Linear(state)) => {
                    #[cfg(test)]
                    brick.next("DeltaNet");
                    let encoder = row_stage!(encoders, DeltaNet, "in_proj");
                    // Clones retain buffer handles, not state data. The row
                    // encoder captures SSM after each scan row and reconstructs
                    // its conv window from the initial window and projected qkv.
                    let captures: Option<Vec<_>> = verify.filter(|_| rows > 1).map(|v| {
                        v.linear[..rows - 1]
                            .iter()
                            .map(|row| row[linear_index].clone())
                            .collect()
                    });
                    {
                        #[cfg(feature = "devtools")]
                        let mut stages = encoders.stage_hook(Brick::DeltaNet);
                        // The FAST scope also gates the optional DeltaNet scan and prework.
                        // Verification and replay keep their exact kernels.
                        with_fast_matmuls(fast, || {
                            self.executor
                                .encode_linear_attn_resident_dense_buffers_rows(
                                    encoder,
                                    &buffers.x,
                                    None,
                                    &buffers.branch,
                                    rows,
                                    w,
                                    state,
                                    captures.as_deref(),
                                    self.linear_spec,
                                    self.linear_dims,
                                    prefill.then_some(LinearAttnRowPrefill {
                                        pool: &mut self.prefill_scratch,
                                        input_bf16: attention_bf16,
                                        capture_taps: buffers.dflash_taps.is_some(),
                                        projection,
                                        shared_scan: ops.scan,
                                    }),
                                    #[cfg(feature = "devtools")]
                                    stages.as_mut().map(|hook| hook as &mut _),
                                )
                        })?;
                    }
                    // A sub-step hook may have ended the original encoder.
                    #[cfg(feature = "devtools")]
                    let encoder = encoders.at(Brick::DeltaNet)?;
                    post_dispatch_barrier(&encoder);
                    linear_index += 1;
                }
                (MixerWeights::Full(w), LayerState::Full(full)) => {
                    #[cfg(test)]
                    brick.next("QSA projections");
                    let encoder = row_stage!(encoders, Qsa, "projections");
                    let (kv, indexer_state) = &mut **full;
                    let indexer = w.indexer.as_ref().ok_or_else(|| {
                        InferError::Config(format!("layer {index}: QSA indexer missing"))
                    })?;
                    // Keep the projections batched even when the causal core
                    // needs to visit queries individually on decode scratch.
                    let [q_gate, k, v, qk, gated] = &buffers.qsa;
                    with_fast_matmuls(fast, || {
                        encode_qsa_projections(
                            &self.executor,
                            encoder,
                            w,
                            self.qsa_dims,
                            &buffers.x,
                            rows,
                            [q_gate, k, v],
                            Some((&indexer.qk_proj, qk)),
                            fast,
                            attention_bf16,
                            projection,
                        )
                    })?;
                    #[cfg(test)]
                    if prefill {
                        let [q, key, value, idx, _] = &row_scratch;
                        crate::metal_backend::ops::shadow::save(
                            &self.executor,
                            &encoder,
                            &[
                                ("QSA Q+gate", q_gate, rows * (q.length() as usize / 4)),
                                ("QSA K", k, rows * (key.length() as usize / 4)),
                                ("QSA V", v, rows * (value.length() as usize / 4)),
                                ("QSA index", qk, rows * (idx.length() as usize / 4)),
                            ],
                        )?;
                    }
                    if let Some(verify) = verify {
                        let d = self.indexer_dims.head_dim;
                        let stride = (self.indexer_dims.heads + 1) * d;
                        for r in 0..rows - 1 {
                            let before = if r == 0 {
                                &indexer_state.raw
                            } else {
                                &verify.raw[r - 1][full_index]
                            };
                            let capture = &verify.raw[r][full_index];
                            // Copy before the core overwrites the ring. Each
                            // capture applies one raw (not normed) qk key to the
                            // preceding ring, even across compression boundaries.
                            self.executor.encode_copy_with_offsets(
                                encoder,
                                before,
                                0,
                                capture,
                                0,
                                (indexer_state.raw.length() / 4) as usize,
                            )?;
                            post_dispatch_barrier(&encoder);
                            self.executor.encode_copy_with_offsets(
                                encoder,
                                qk,
                                ((r * stride + self.indexer_dims.heads * d) * 4) as u64,
                                capture,
                                (((base + r) % self.indexer_dims.compress) * d * 4) as u64,
                                d,
                            )?;
                            post_dispatch_barrier(&encoder);
                        }
                    }
                    #[cfg(test)]
                    brick.next("QSA core and KV");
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
                        is_verify: verify.is_some(),
                    };
                    let rows_enabled = qsa_rows_enabled();
                    let batched = rows_enabled && layer.supported(base, rows);
                    if batched {
                        debug_assert!(
                            buffers.qsa_mirrors.is_empty()
                                || full_index < buffers.qsa_mirrors.len()
                        );
                        #[cfg(feature = "devtools")]
                        let encoder = encoders.at_stage(Brick::Qsa, "split/norm/rope")?;
                        #[cfg(feature = "devtools")]
                        let mut stages = encoders.stage_hook(Brick::Qsa);
                        layer.encode(
                            encoder,
                            &buffers.qsa_rows,
                            [q_gate, k, v, qk],
                            gated,
                            (base, rows),
                            buffers.qsa_mirrors.get(full_index),
                            #[cfg(feature = "devtools")]
                            stages.as_mut().map(|hook| hook as &mut _),
                        )?;
                    } else if prefill && crate::runtime_flags::qwen4_qsa_onepass_requested() {
                        warn_unbatched_onepass(rows_enabled);
                    }
                    let kv = layer.kv;
                    for r in (0..rows).filter(|_| !batched) {
                        // Keep the per-token fallback together to avoid a
                        // sample count proportional to tokens times layers.
                        #[cfg(feature = "devtools")]
                        let encoder = encoders.at_stage(Brick::Qsa, "row core/copies (merged)")?;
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
                        post_dispatch_barrier(&encoder);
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
                                allow_indexed: verify.is_some(),
                                #[cfg(test)]
                                skip_index_topk: false,
                                #[cfg(test)]
                                forced: None,
                            }),
                            base + r,
                        )?;
                        post_dispatch_barrier(&encoder);
                        let len = row_scratch[4].length() as usize / 4;
                        self.executor.encode_copy_with_offsets(
                            encoder,
                            &row_scratch[4],
                            0,
                            gated,
                            (r * len * 4) as u64,
                            len,
                        )?;
                        post_dispatch_barrier(&encoder);
                    }
                    #[cfg(feature = "devtools")]
                    let encoder = encoders.at_stage(Brick::Qsa, "out_proj")?;
                    #[cfg(test)]
                    brick.next("QSA output");
                    with_fast_matmuls(fast, || {
                        encode_qsa_output(
                            &self.executor,
                            encoder,
                            w,
                            self.qsa_dims,
                            gated,
                            rows,
                            &buffers.branch,
                            projection,
                        )
                    })?;
                    full_index += 1;
                }
                _ => {
                    return Err(InferError::Config(format!(
                        "layer {index}: weights and state of different kinds"
                    )))
                }
            }
            #[cfg(test)]
            if prefill && crate::metal_backend::ops::shadow::active() {
                crate::metal_backend::ops::shadow::save(
                    &self.executor,
                    &*encoders.at(match layer.mixer {
                        MixerWeights::Linear(_) => Brick::DeltaNet,
                        MixerWeights::Full(_) => Brick::Qsa,
                    })?,
                    &[("attention output", &buffers.branch, rows * hidden)],
                )?;
            }
            #[cfg(test)]
            brick.next("attention combine and MLP HC");
            self.combine_rows(
                encoders,
                buffers,
                rows,
                cur,
                &mut hc,
                Some(&self.weights.layers[index].mlp_hc),
            )?;
            cur = 1 - cur;
            // MLP hyper-connection of all rows, then the batched MoE.
            let layer = &self.weights.layers[index];
            let moe_bf16 =
                self.mix_hc_rows(encoders, buffers, &layer.mlp_hc, rows, cur, &mut hc)?;
            #[cfg(test)]
            brick.next("MoE");
            let cooperative =
                prefill_coop_enabled(fast) && self.executor.shared_rows_coop_ready(&layer.moe);
            if prefill && !cooperative {
                MetalExecutor::note_moe_seg_declined(rows, "cooperative prefill unavailable");
            }
            let folded_pair = self.fold_moe && verify.is_some() && rows == 2;
            #[cfg(feature = "devtools")]
            let encoder = {
                // Match the backend's first stage so merged paths do not
                // sample an empty router stage.
                let stage = if !O::ENABLED {
                    ""
                } else if folded_pair {
                    "router"
                } else if verify.is_none() && cooperative {
                    "router/top-k"
                } else if rows <= 1 || crate::runtime_flags::moe_verify_tail_level() == 0 {
                    "generic MoE (merged)"
                } else {
                    "router/top-k"
                };
                encoders.at_stage(Brick::Moe, stage)?
            };
            #[cfg(not(feature = "devtools"))]
            let encoder = encoders.at(Brick::Moe)?;
            #[cfg(all(test, feature = "devtools"))]
            row_trace::save(
                &self.executor,
                &encoder,
                &[
                    ("attention", &buffers.branch, rows * hidden),
                    ("attention_residual", &buffers.h[cur], rows * c.hc_width()),
                    ("moe_hc", &buffers.x, rows * hidden),
                ],
            )?;
            if verify.is_none() && cooperative {
                // Cooperative routing can change the prefill bits.
                let mut stages = encoders.moe_hook();
                self.executor.encode_moe_shared_rows_coop(
                    encoder.raw(),
                    &mut owned,
                    &buffers.x,
                    None,
                    &buffers.branch,
                    rows,
                    hidden,
                    &layer.moe,
                    top_k,
                    fast && crate::runtime_flags::moe_verify_tail_level() != 0,
                    fast,
                    moe_bf16,
                    prefill.then_some(&mut self.prefill_scratch),
                    stages.as_mut().map(|hook| hook as &mut _),
                )?;
            } else {
                let mut stages = encoders.moe_hook();
                let flash_verify = verify.is_some();
                #[cfg(test)]
                let flash_verify = flash_verify
                    && self.verify_mutation != Some(super::VerifyMutation::LegacySharedGrid);
                if folded_pair && flash_verify {
                    crate::metal_backend::ops::moe::decode::Decode {
                        input: &buffers.x,
                        residual: Some(&buffers.zero),
                        output: &buffers.branch,
                        weights: &layer.moe,
                        hidden,
                        top_k,
                    }
                    .encode(
                        &self.executor,
                        encoder,
                        &mut owned,
                        true,
                        Some(&mut self.prefill_scratch),
                        stages.as_mut().map(|hook| hook as &mut _),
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
                        flash_verify,
                        prefill.then_some(&mut self.prefill_scratch),
                        stages.as_mut().map(|hook| hook as &mut _),
                    )?;
                }
            }
            let encoder = encoders.at(Brick::Moe)?;
            post_dispatch_barrier(&encoder);
            // PLE transforms the residual before the next attention HC.
            #[cfg(test)]
            brick.next("MLP combine");
            let next = match self.weights.layers.get(index + 1) {
                Some(_) if index + 1 == ple_layer => None,
                Some(next) => Some(&next.attn_hc),
                None => verify.map(|_| &self.weights.mixer),
            };
            self.combine_rows(encoders, buffers, rows, cur, &mut hc, next)?;
            cur = 1 - cur;
            #[cfg(all(test, feature = "devtools"))]
            if row_trace::active() {
                row_trace::save(
                    &self.executor,
                    &*encoders.at(Brick::Hc)?,
                    &[
                        ("combine", &buffers.branch, rows * hidden),
                        ("residual", &buffers.h[cur], rows * c.hc_width()),
                    ],
                )?;
            }
        }
        #[cfg(test)]
        brick.next("release encoding temporaries");
        encoders.clear_layer();
        if let Some(verify) = verify {
            self.encode_verify_mixer(encoders, verify, rows, cur, hc.pending)?;
        }
        Ok(cur)
    }

    /// The initial mix and the one after PLE must start from the residual.
    fn mix_hc_rows<'rows, O: Observer>(
        &self,
        encoders: &mut Encoders<'_, O>,
        buffers: &'rows RowBuffers,
        weights: &HcWeights,
        rows: usize,
        cur: usize,
        hc: &mut RowHc<'_>,
    ) -> Result<Option<&'rows Buffer>> {
        if let Some(boundary) = hc.boundary {
            let site = if let Some(site) = hc.pending.take() {
                debug_assert!(std::ptr::eq(site.weights, weights));
                Some(site)
            } else if let Some(site) =
                hc_boundary::Site::new(boundary, &self.executor, self.hc_dims, weights, rows)
            {
                let encoder = row_stage!(encoders, Hc, "norm/down");
                site.down(encoder, &buffers.hc, &buffers.h[cur], None)?;
                Some(site)
            } else {
                None
            };
            if let Some(site) = site {
                let encoder = row_stage!(encoders, Hc, "silu/up/mix/inject");
                site.mix(encoder, &buffers.hc, &buffers.x)?;
                return Ok(None);
            }
        }
        let encoder = if hc.norm_ready {
            row_stage!(encoders, Hc, "down/inject")
        } else {
            row_stage!(encoders, Hc, "norm")
        };
        #[cfg(feature = "devtools")]
        let mut stages = encoders.stage_hook(Brick::Hc);
        if hc.fast {
            encode_hc_mix_rows_contig_fast(
                &self.kernels,
                &self.executor,
                encoder.raw(),
                weights,
                &buffers.hc,
                self.hc_dims,
                rows,
                &buffers.h[cur],
                &buffers.x,
                hc.norm_ready,
                hc.projection,
                #[cfg(feature = "devtools")]
                stages.as_mut().map(|hook| hook as &mut _),
            )
        } else {
            encode_hc_mix_rows_contig(
                &self.kernels,
                &self.executor,
                encoder,
                weights,
                &buffers.hc,
                self.hc_dims,
                rows,
                &buffers.h[cur],
                &buffers.x,
                false,
                hc.projection,
                #[cfg(feature = "devtools")]
                stages.as_mut().map(|hook| hook as &mut _),
            )
            .map(|_| None)
        }
    }

    /// Prepare the next site only when nothing changes the residual first.
    fn combine_rows<'a, O: Observer>(
        &self,
        encoders: &mut Encoders<'_, O>,
        buffers: &RowBuffers,
        rows: usize,
        cur: usize,
        hc: &mut RowHc<'a>,
        next: Option<&'a HcWeights>,
    ) -> Result<()> {
        // Keep the profile label stable: combine includes the fused norm,
        // while the following mix omits its standalone norm sample.
        let encoder = row_stage!(encoders, Hc, "combine");
        debug_assert!(hc.pending.is_none());
        hc.norm_ready = false;
        if let Some(site) = hc.boundary.zip(next).and_then(|(kernels, weights)| {
            hc_boundary::Site::new(kernels, &self.executor, self.hc_dims, weights, rows)
        }) {
            site.down(
                encoder,
                &buffers.hc,
                &buffers.h[cur],
                Some((&buffers.branch, &buffers.h[1 - cur])),
            )?;
            hc.pending = Some(site);
        } else if hc.fast && hc_combine_norm_supported(self.hc_dims) {
            encode_hc_combine_norm_rows(
                &self.kernels,
                encoder,
                &buffers.hc,
                self.hc_dims,
                rows,
                &buffers.h[cur],
                &buffers.branch,
                &buffers.h[1 - cur],
                next.map(|weights| &*weights.norm),
            )?;
            hc.norm_ready = next.is_some();
        } else {
            encode_hc_combine_rows_contig(
                &self.kernels,
                encoder,
                &buffers.hc,
                self.hc_dims,
                rows,
                &buffers.h[cur],
                &buffers.branch,
                &buffers.h[1 - cur],
            )?;
        }
        Ok(())
    }
}

// The same encoder serves verification. Neither its rollback rows nor
// single-token replay participate in the prefill scratch lifetime.
pub(in crate::decode_resident::flash_next) fn is_row_prefill(rows: usize, verifying: bool) -> bool {
    !verifying && rows >= 2
}

// NOTE: The same row encoder serves speculative verification. The flag alone
// must never open approximate projections for that caller or a decode row.
fn fast_prefill_projections(rows: usize, verifying: bool) -> bool {
    is_row_prefill(rows, verifying) && crate::runtime_flags::qwen4_prefill_fast()
}

mod mtp;

#[cfg(test)]
mod mtp_tests;

#[cfg(test)]
mod tests;
