//! Generation, prefill and MTP head of the causal decoder.

#[cfg(gpu_metal)]
use crate::runtime_flags::mtp_sampled_enabled;
use crate::sampling::{
    lossless_speculative_sample, lossless_speculative_sample_dense, sample_from_dense_distribution,
    sample_from_token_distribution, softmax, token_distribution_top_k_top_p, TokenDistribution,
};
#[cfg(feature = "devtools")]
use crate::DFlashDraft;

#[cfg(gpu_metal)]
use super::attention_ops::AttentionLayout;
use super::attention_ops::{full_attention_append_kv_rows, full_attention_context_cached};
use super::lookup::NgramLookup;
use super::mtp::{concat_row_pair, concat_rows};
use super::mtp_adaptive::AdaptiveDepthController;
use super::state_snapshot::SnapshotMode;
use super::*;

mod mtp;

fn emit_mtp_committed(
    tokens: &[usize],
    emitted: &mut usize,
    on_token: &mut impl FnMut(usize) -> bool,
) -> bool {
    while *emitted < tokens.len() {
        let token = tokens[*emitted];
        *emitted += 1;
        if !on_token(token) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod emission_tests {
    use super::{emit_mtp_committed, first_stop_end};

    #[test]
    fn first_stop_end_sees_sequences_started_before_from() {
        let generated = [1, 2, 3, 4, 2, 3];
        let stops = [vec![2, 3]];
        // Sequence started before `from` (2 at position 1, 3 at position 2).
        assert_eq!(first_stop_end(&generated, 2, &stops), Some(2));
        // End before `from`: already swept, the next one is returned.
        assert_eq!(first_stop_end(&generated, 3, &stops), Some(5));
        assert_eq!(first_stop_end(&generated, 6, &stops), None);
        // First end among several sequences, empty sequences ignored.
        let several = [Vec::new(), vec![4, 2, 3], vec![3, 4]];
        assert_eq!(first_stop_end(&generated, 0, &several), Some(3));
        assert_eq!(first_stop_end(&generated, 0, &[]), None);
    }

    #[test]
    fn committed_prefix_stops_once_and_is_not_duplicated() {
        let tokens = [10, 20, 30];
        for cancel_at in 1..=tokens.len() {
            let mut emitted = 0;
            let mut seen = Vec::new();
            assert!(!emit_mtp_committed(&tokens, &mut emitted, &mut |token| {
                seen.push(token);
                seen.len() < cancel_at
            }));
            assert_eq!(seen, tokens[..cancel_at]);
            assert_eq!(emitted, cancel_at);
        }
        let mut emitted = 0;
        let mut seen = Vec::new();
        for _ in 0..2 {
            assert!(emit_mtp_committed(&tokens, &mut emitted, &mut |token| {
                seen.push(token);
                true
            }));
        }
        assert_eq!(seen, tokens);
    }
}

#[cfg(gpu_metal)]
#[derive(Clone, Copy, Debug)]
struct MtpProfilePoint {
    started: Instant,
    command_buffers: u64,
    wait_ns: u64,
    read_ns: u64,
    dispatches: u64,
}

#[cfg(gpu_metal)]
#[derive(Clone, Copy, Debug, Default)]
struct MtpProfileBucket {
    calls: u64,
    command_buffers: u64,
    wait_ns: u64,
    read_ns: u64,
    dispatches: u64,
    wall_ns: u128,
}

#[cfg(gpu_metal)]
#[derive(Clone, Debug, Default)]
struct MtpStepProfile {
    fused_one: MtpProfileBucket,
    fused_two: MtpProfileBucket,
    draft_setup: MtpProfileBucket,
    draft: MtpProfileBucket,
    verify: MtpProfileBucket,
    history: MtpProfileBucket,
    bonus_next: MtpProfileBucket,
}

#[cfg(gpu_metal)]
impl MtpStepProfile {
    fn report(&self, generated: usize, verifications: usize) {
        let denom = generated.max(1) as f64;
        stderrln!(
            "mtp_step_profile generated={generated} verifications={verifications} \
             note=per_generated_token"
        );
        self.report_bucket("fused_one", self.fused_one, denom);
        self.report_bucket("fused_two", self.fused_two, denom);
        self.report_bucket("draft_setup", self.draft_setup, denom);
        self.report_bucket("draft", self.draft, denom);
        self.report_bucket("verify", self.verify, denom);
        self.report_bucket("history", self.history, denom);
        self.report_bucket("bonus_next", self.bonus_next, denom);
    }

    fn report_bucket(&self, label: &str, bucket: MtpProfileBucket, denom: f64) {
        if bucket.calls == 0 {
            return;
        }
        stderrln!(
            "mtp_step_profile label={label} calls={} wall_ms={:.3} wait_ms={:.3} \
             read_ms={:.3} cmd_buffers={} dispatches={} cb_per_tok={:.3} \
             dispatch_per_tok={:.3}",
            bucket.calls,
            bucket.wall_ns as f64 / 1_000_000.0,
            bucket.wait_ns as f64 / 1_000_000.0,
            bucket.read_ns as f64 / 1_000_000.0,
            bucket.command_buffers,
            bucket.dispatches,
            bucket.command_buffers as f64 / denom,
            bucket.dispatches as f64 / denom,
        );
    }
}

#[cfg(gpu_metal)]
fn mtp_step_profile_enabled() -> bool {
    #[cfg(feature = "devtools")]
    {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| {
            crate::decoder::flags::env_flag("SARAGOSSA_RUST_MTP_STEP_PROFILE", false)
        })
    }
    #[cfg(not(feature = "devtools"))]
    {
        false
    }
}

#[cfg(gpu_metal)]
fn mtp_profile_start(enabled: bool) -> Option<MtpProfilePoint> {
    enabled.then(|| {
        let (command_buffers, wait_ns, read_ns, dispatches) =
            crate::metal_backend::decode_profile_snapshot();
        MtpProfilePoint {
            started: Instant::now(),
            command_buffers,
            wait_ns,
            read_ns,
            dispatches,
        }
    })
}

#[cfg(gpu_metal)]
fn mtp_profile_record(bucket: &mut MtpProfileBucket, start: Option<MtpProfilePoint>) {
    let Some(start) = start else {
        return;
    };
    let (command_buffers, wait_ns, read_ns, dispatches) =
        crate::metal_backend::decode_profile_snapshot();
    bucket.calls += 1;
    bucket.command_buffers += command_buffers.saturating_sub(start.command_buffers);
    bucket.wait_ns += wait_ns.saturating_sub(start.wait_ns);
    bucket.read_ns += read_ns.saturating_sub(start.read_ns);
    bucket.dispatches += dispatches.saturating_sub(start.dispatches);
    bucket.wall_ns += start.started.elapsed().as_nanos();
}

struct MtpVerifyResult {
    accepted_all: bool,
    verify_token: usize,
    accepted_history: Vec<(Tensor, usize)>,
    /// Token and state following the last draft when its row was verified
    /// (all accepted): saves a decode step for the bonus token.
    bonus: Option<(usize, Tensor)>,
}

/// Keep the primary token and the drafts preceding this target. A bonus
/// row can require rollback even on rejection of the last draft.
fn mtp_rollback_len(position: usize, verified_rows: usize) -> Option<usize> {
    let kept = position + 1;
    (kept < verified_rows).then_some(kept)
}

#[cfg(test)]
mod rollback_tests {
    use super::*;
    use crate::decoder::tests::{hybrid_config, hybrid_weights};

    #[test]
    fn mtp_rollback_depends_on_verified_rows_including_bonus() {
        assert_eq!(mtp_rollback_len(0, 1), None);
        assert_eq!(mtp_rollback_len(0, 3), Some(1));
        assert_eq!(mtp_rollback_len(2, 3), None);
        assert_eq!(mtp_rollback_len(2, 4), Some(3));
    }

    #[test]
    fn mtp_rollback_exits_match_cold_continuation() -> Result<()> {
        let model = CausalDecoder::from_tensors(hybrid_weights(2, 2), hybrid_config(2))?;
        let options = GenerationOptions::default();
        let ar = model.generate_greedy_full_with_options(&[0, 1], 3, &options)?;
        let wrong = |token| (token + 1) % 3;
        // First rejection, last rejection, exhausted budget and accepted stop.
        for (drafts, budget, stops, kept, emitted, rejected) in [
            ([wrong(ar[0]), ar[1], ar[2]], 3, vec![], 1, 0, 1),
            ([ar[0], ar[1], wrong(ar[2])], 3, vec![], 3, 2, 1),
            ([ar[0], ar[1], ar[2]], 2, vec![], 2, 2, 0),
            ([ar[0], ar[1], ar[2]], 3, vec![ar[0]], 1, 0, 0),
        ] {
            let mut cache = model.empty_cache();
            let mut state = model.next_final_state_cached(&mut cache, 0)?;
            let mut pending = 1;
            let mut generated = Vec::new();
            let mut stats = SpeculativeStats {
                proposed_by_position: vec![0; 3],
                accepted_by_position: vec![0; 3],
                ..Default::default()
            };
            let result = model.verify_mtp_drafts_batched(MtpVerify {
                cache: &mut cache,
                final_state: &mut state,
                pending: &mut pending,
                generated: &mut generated,
                drafts: drafts.to_vec(),
                draft_distributions: vec![],
                primary: 1,
                max_new_tokens: budget,
                options: &GenerationOptions {
                    stop_token_ids: stops,
                    ..Default::default()
                },
                sampler: &mut DeterministicSampler::new(0),
                stats: &mut stats,
            })?;
            assert!(!result.accepted_all);
            assert_eq!(generated, ar[..emitted]);
            assert_eq!(result.accepted_history.len(), emitted);
            assert_eq!(stats.rejected, rejected);
            assert_eq!(stats.accepted, kept - rejected);
            assert_eq!(pending, if emitted == kept { 1 } else { ar[kept - 1] });
            assert_eq!(stats.rollbacks, usize::from(kept < 3));
            assert_eq!(cache.position, 1 + kept);
            let mut cold = model.empty_cache();
            for token in [0, 1].into_iter().chain(ar[..kept - 1].iter().copied()) {
                model.next_final_state_cached(&mut cold, token)?;
            }
            assert_eq!(
                model.next_logits_cached(&mut cache, 2)?.data(),
                model.next_logits_cached(&mut cold, 2)?.data()
            );
        }
        Ok(())
    }
}

/// `(states, argmax per row, resident captures, logits per row)`.
type BatchedFinalStates = (
    Tensor,
    Option<Vec<usize>>,
    Option<ResidentVerifyCaptures>,
    Option<Tensor>,
);

/// Distribution of an MTP draft at T>0: (token, probability) pairs filtered
/// top-k/top-p, or full dense softmax when `top_k = 0` and `top_p = 1`
/// (resident path: avoids 248k pairs per row on Qwen3.5).
enum MtpDraftDistribution {
    Sparse(TokenDistribution),
    Dense(Vec<f32>),
}

/// True when the distribution is neither truncated nor filtered: dense path.
fn full_distribution(options: &GenerationOptions) -> bool {
    options.top_k == 0 && options.top_p >= 1.0
}

struct MtpVerify<'a> {
    cache: &'a mut CausalDecoderCache,
    final_state: &'a mut Tensor,
    pending: &'a mut usize,
    generated: &'a mut Vec<usize>,
    drafts: Vec<usize>,
    draft_distributions: Vec<Option<MtpDraftDistribution>>,
    primary: usize,
    max_new_tokens: usize,
    options: &'a GenerationOptions,
    sampler: &'a mut DeterministicSampler,
    stats: &'a mut SpeculativeStats,
}

#[cfg(feature = "devtools")]
struct DFlashVerify<'a> {
    draft: &'a DFlashDraft,
    cache: &'a mut CausalDecoderCache,
    projected_context: &'a mut Tensor,
    final_state: &'a mut Tensor,
    pending: &'a mut usize,
    generated: &'a mut Vec<usize>,
    drafts: Vec<usize>,
    primary: usize,
    max_new_tokens: usize,
    options: &'a GenerationOptions,
    sampler: &'a mut DeterministicSampler,
    stats: &'a mut SpeculativeStats,
}

#[cfg(all(gpu_metal, feature = "devtools"))]
struct ResidentLinearXrayProbe {
    layer_index: usize,
    normed_max_abs: f32,
    normed_mean_abs: f32,
    attn_max_abs: f32,
    attn_mean_abs: f32,
    attn_cpu_normed_max_abs: f32,
    attn_cpu_normed_mean_abs: f32,
    init_state_conv_max_abs: f32,
    init_state_conv_mean_abs: f32,
    init_state_ssm_max_abs: f32,
    init_state_ssm_mean_abs: f32,
    state_conv_max_abs: f32,
    state_conv_mean_abs: f32,
    state_ssm_max_abs: f32,
    state_ssm_mean_abs: f32,
    state_cpu_normed_conv_max_abs: f32,
    state_cpu_normed_conv_mean_abs: f32,
    state_cpu_normed_ssm_max_abs: f32,
    state_cpu_normed_ssm_mean_abs: f32,
}

pub(super) fn longest_prefix_entry_index(
    entries: &[PrefixCacheEntry],
    prompt: &[usize],
) -> Option<usize> {
    longest_prefix_entry_index_where(entries, prompt, |_| true)
}

/// Like [`longest_prefix_entry_index`], limited to entries satisfying `usable`.
fn longest_prefix_entry_index_where(
    entries: &[PrefixCacheEntry],
    prompt: &[usize],
    usable: impl Fn(&PrefixCacheEntry) -> bool,
) -> Option<usize> {
    longest_prefix_index(entries, prompt, |entry| &entry.tokens, usable)
}

/// Exact token comparison shared by the decoder and resident session caches.
/// Entries are most-recent first, including ties at the longest usable length.
/// `usable` can inspect the candidate's history and captures.
pub(crate) fn longest_prefix_index<T>(
    entries: &[T],
    prompt: &[usize],
    tokens: impl Fn(&T) -> &[usize],
    usable: impl Fn(&T) -> bool,
) -> Option<usize> {
    let mut best = None;
    let mut best_len = 0usize;
    for (index, entry) in entries.iter().enumerate() {
        let candidate = tokens(entry);
        let len = candidate.len();
        if len > best_len && len <= prompt.len() && usable(entry) && prompt.starts_with(candidate) {
            best = Some(index);
            best_len = len;
        }
    }
    best
}

/// Below the chunked prefill threshold, recomputing more than half the
/// prompt in resident rows or an eighth per-op costs more than a cold start.
#[cfg(any(gpu_metal, test))]
pub(super) fn prefix_extension_worthwhile(prompt: usize, suffix: usize, row_arena: bool) -> bool {
    let divisor = if row_arena { 2 } else { 8 };
    suffix <= prompt / divisor
}

/// A shared request tries the private continuation first, then the authorized
/// boundary. Only a usable hit can discount rows from the allocation check.
#[derive(Clone, Copy)]
enum RamProbe {
    Ordinary,
    Beyond { boundary: usize },
    Boundary { total: usize },
}

type RamHit = (
    (CausalDecoderCache, Tensor),
    usize,
    Option<LayerKvCache>,
    Option<PrefixCaptures>,
);

impl RamProbe {
    fn admit(self, decoder: &CausalDecoder, target: usize, reused: usize) -> Result<()> {
        let total = match self {
            Self::Ordinary => return Ok(()),
            Self::Beyond { .. } => target,
            Self::Boundary { total } => total,
        };
        decoder.ensure_prefill_kv_fits(total, reused)
    }

    fn miss(self, decoder: &CausalDecoder) -> Result<()> {
        if let Self::Boundary { total } = self {
            decoder.ensure_prefill_kv_fits(total, 0)?;
        }
        Ok(())
    }
}

struct SpeculativeCacheSnapshot {
    cpu: CausalDecoderCache,
    #[cfg(gpu_metal)]
    linear_metal: Vec<Option<crate::metal_backend::LinearAttentionMetalState>>,
    #[cfg(gpu_metal)]
    full_lens: Vec<Option<usize>>,
}

#[cfg(gpu_metal)]
struct DecodeProfiler {
    snapshot: Option<(u64, u64, u64, u64)>,
    site_snapshot:
        Option<std::collections::HashMap<crate::metal_backend::DispatchProfileSite, u64>>,
    shape_snapshot:
        Option<std::collections::HashMap<crate::metal_backend::DispatchProfileShape, u64>>,
}

#[cfg(gpu_metal)]
impl DecodeProfiler {
    fn start() -> Self {
        // Decode profile (SARAGOSSA_RUST_DECODE_PROFILE): bounds the Metal total around
        // the steady-state decode loop for an encode/wait/read split per
        // token (phase 1a of the resident decode).
        Self {
            snapshot: decode_profile_enabled().then(crate::metal_backend::decode_profile_snapshot),
            site_snapshot: decode_profile_enabled()
                .then(crate::metal_backend::decode_profile_dispatch_sites_snapshot),
            shape_snapshot: decode_profile_enabled()
                .then(crate::metal_backend::decode_profile_dispatch_shapes_snapshot),
        }
    }

    fn report_decode_loop(&self, decode: Duration, decode_tokens: usize) {
        let Some((cb0, wait0, read0, dispatch0)) = self.snapshot else {
            return;
        };
        let (cb1, wait1, read1, dispatch1) = crate::metal_backend::decode_profile_snapshot();
        let n = decode_tokens.max(1) as f64;
        let total_us = decode.as_micros() as f64 / n;
        let wait_us = wait1.saturating_sub(wait0) as f64 / 1000.0 / n;
        let read_us = read1.saturating_sub(read0) as f64 / 1000.0 / n;
        let encode_us = (total_us - wait_us - read_us).max(0.0);
        let cb = cb1.saturating_sub(cb0) as f64 / n;
        let dispatches = dispatch1.saturating_sub(dispatch0) as f64 / n;
        stderrln!(
            "decode profile total_us={total_us:.0} encode_us={encode_us:.0} wait_us={wait_us:.0} read_us={read_us:.0} cmd_buffers/tok={cb:.1} dispatches/tok={dispatches:.1}",
        );
        if let Some(site0) = &self.site_snapshot {
            let site1 = crate::metal_backend::decode_profile_dispatch_sites_snapshot();
            let mut deltas = site1
                .into_iter()
                .filter_map(|(site, count1)| {
                    let count0 = site0.get(&site).copied().unwrap_or(0);
                    let delta = count1.saturating_sub(count0);
                    (delta > 0).then_some((site, delta))
                })
                .collect::<Vec<_>>();
            deltas.sort_by(|(_, left), (_, right)| right.cmp(left));
            for (site, count) in deltas.into_iter().take(16) {
                let per_token = count as f64 / n;
                stderrln!(
                    "decode dispatch_site per_tok={per_token:.1} count={count} at {}:{}:{}",
                    compact_source_path(site.file),
                    site.line,
                    site.column
                );
            }
        }
        if let Some(shape0) = &self.shape_snapshot {
            let shape1 = crate::metal_backend::decode_profile_dispatch_shapes_snapshot();
            let mut deltas = shape1
                .into_iter()
                .filter_map(|(shape, count1)| {
                    let count0 = shape0.get(&shape).copied().unwrap_or(0);
                    let delta = count1.saturating_sub(count0);
                    (delta > 0).then_some((shape, delta))
                })
                .collect::<Vec<_>>();
            deltas.sort_by(|(_, left), (_, right)| right.cmp(left));
            for (shape, count) in deltas.into_iter().take(20) {
                let per_token = count as f64 / n;
                stderrln!(
                    "decode dispatch_shape per_tok={per_token:.1} count={count} kind={} batch={} lhs_rows={} topk={} in_dim={} out_dim={} group_size={} bits={}",
                    shape.kind,
                    shape.batch,
                    shape.lhs_rows,
                    shape.topk,
                    shape.in_dim,
                    shape.out_dim,
                    shape.group_size,
                    shape.bits
                );
            }
        }
    }

    fn report_gpu_sections(decoder: &CausalDecoder, cache: &CausalDecoderCache) {
        // Per-section GPU ranking (tranche 3, `SARAGOSSA_RUST_GPU_COUNTERS`).
        let Some(arena) = cache.resident.as_ref() else {
            return;
        };
        if let Some(report) = arena.state.gpu_timer().and_then(GpuSectionTimer::report) {
            stderrln!("{report}");
            if let Some(micro) = decoder.profile_moe_and_overhead(arena.state.queue()) {
                stderrln!("{micro}");
            }
        }
    }

    fn report_topk_microbench(decoder: &CausalDecoder) {
        if !topk_bench_enabled() {
            return;
        }
        let Some(metal) = decoder.forward_runtime().metal_executor() else {
            return;
        };
        match metal.profile_topk_softmax_kernel(256, 8, 4096) {
            Ok(report) => stderrln!("{report}"),
            Err(error) => stderrln!("topk microbench error: {error}"),
        }
    }
}

#[cfg(gpu_metal)]
fn compact_source_path(path: &'static str) -> &'static str {
    path.strip_prefix(concat!(env!("CARGO_MANIFEST_DIR"), "/"))
        .unwrap_or(path)
}

impl CausalDecoder {
    pub(super) fn next_final_state_cached(
        &self,
        cache: &mut CausalDecoderCache,
        token_id: usize,
    ) -> Result<Tensor> {
        if cache.layers.len() != self.layers.len() {
            return Err(InferError::Dimension(format!(
                "cache layers={} incompatible with decoder layers={}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        let position = cache.current_pos()?;
        let runtime = self.forward_runtime();
        let mut hidden = self.embed_scaled(&[token_id])?;
        #[cfg(feature = "devtools")]
        crate::devtools::layer_dump::record("embeddings", &hidden)?;
        for (layer_index, layer) in self.layers.iter().enumerate() {
            #[cfg(feature = "devtools")]
            let _capture = crate::devtools::layer_dump::enter_layer(layer_index);
            #[cfg(feature = "devtools")]
            crate::devtools::layer_dump::record("input", &hidden)?;
            hidden = layer.forward_cached(
                &self.config,
                &hidden,
                &mut cache.layers[layer_index],
                position,
                runtime,
            )?;
            #[cfg(feature = "devtools")]
            crate::devtools::layer_dump::record("output", &hidden)?;
        }
        cache.position += 1;
        rms_norm(&hidden, &self.final_norm, self.config.rms_eps)
    }

    fn next_final_states_batched(
        &self,
        cache: &mut CausalDecoderCache,
        token_ids: &[usize],
    ) -> Result<Tensor> {
        if token_ids.is_empty() {
            return Err(InferError::Dimension(
                "MTP verify batch is empty".to_string(),
            ));
        }
        if cache.layers.len() != self.layers.len() {
            return Err(InferError::Dimension(format!(
                "cache layers={} incompatible with decoder layers={}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        #[cfg(gpu_metal)]
        if let Some(output) = self.next_final_states_resident_verify(
            cache,
            token_ids,
            ResidentVerifyHead::Skip,
            false,
            None,
            None,
        )? {
            return Ok(output.states);
        }
        let position_offset = cache.current_pos()?;
        let runtime = self.forward_runtime();
        let mut hidden = self.embed_scaled(token_ids)?;
        for (layer_index, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward_prefill(
                &self.config,
                &hidden,
                &mut cache.layers[layer_index],
                position_offset,
                runtime,
            )?;
        }
        cache.position += token_ids.len();
        rms_norm(&hidden, &self.final_norm, self.config.rms_eps)
    }

    /// Final states of a token batch with, on the resident arena, the argmax
    /// (`emit_argmax`) or the full logits (`emit_logits`) of each row.
    fn next_final_states_batched_with_tokens(
        &self,
        cache: &mut CausalDecoderCache,
        token_ids: &[usize],
        emit_argmax: bool,
        emit_logits: bool,
        capture_linear: bool,
    ) -> Result<BatchedFinalStates> {
        #[cfg(gpu_metal)]
        {
            let head = if emit_logits {
                ResidentVerifyHead::Logits
            } else if emit_argmax {
                ResidentVerifyHead::Argmax
            } else {
                ResidentVerifyHead::Skip
            };
            if let Some(output) = self.next_final_states_resident_verify(
                cache,
                token_ids,
                head,
                capture_linear,
                None,
                None,
            )? {
                return Ok((output.states, output.tokens, output.captures, output.logits));
            }
        }
        #[cfg(not(gpu_metal))]
        let _ = (emit_argmax, emit_logits, capture_linear);
        self.next_final_states_batched(cache, token_ids)
            .map(|states| (states, None, None, None))
    }

    pub fn logits_from_final_state(&self, final_state: &Tensor) -> Result<Tensor> {
        self.logits_from_linear_state(final_state, &self.lm_head)
    }

    fn logits_from_mtp_draft_state(&self, final_state: &Tensor) -> Result<Tensor> {
        self.logits_from_linear_state(final_state, self.mtp_draft_lm_head())
    }

    fn logits_from_linear_state(&self, final_state: &Tensor, head: &Linear) -> Result<Tensor> {
        let logits = head.forward_with_runtime(final_state, self.forward_runtime())?;
        self.finalize_logits(&logits)
    }

    pub(crate) fn finalize_logits(&self, logits: &Tensor) -> Result<Tensor> {
        let mut row = logits.last_row()?.to_vec();
        if let Some(softcap) = self.config.final_logit_softcapping {
            if softcap > 0.0 {
                for value in &mut row {
                    *value = (*value / softcap).tanh() * softcap;
                }
            }
        }
        Tensor::row(row)
    }

    /// Greedy talker argmax (cb0) on GPU: `codec_head·final_state` then quantized
    /// argmax + suppression of the range `[suppress_start, vocab)` except `eos`,
    /// directly on-device (1 `u32` read back, no full-vocab readback or CPU
    /// argmax). Byte-identical to `logits_from_final_state` + `greedy_talker_token`.
    ///
    /// Returns `Ok(None)` if the Metal executor is absent (the caller falls back to the
    /// CPU path).
    ///
    /// # Errors
    ///
    /// Returns an error if the Metal argmax fails.
    pub fn talker_greedy_token(
        &self,
        final_state: &Tensor,
        suppress_start: usize,
        eos: usize,
    ) -> Result<Option<usize>> {
        #[cfg(gpu_metal)]
        if let Some(metal) = self.forward_runtime().metal_executor() {
            return metal
                .talker_greedy_token_biasless(final_state, &self.lm_head, suppress_start, eos)
                .map(Some);
        }
        let _ = (final_state, suppress_start, eos);
        Ok(None)
    }

    pub(crate) fn sample_token_from_state(
        &self,
        final_state: &Tensor,
        options: &GenerationOptions,
        sampler: &mut DeterministicSampler,
    ) -> Result<usize> {
        self.sample_token_from_linear_state(final_state, &self.lm_head, options, sampler)
    }

    fn sample_mtp_token_from_state(
        &self,
        final_state: &Tensor,
        options: &GenerationOptions,
        sampler: &mut DeterministicSampler,
    ) -> Result<usize> {
        self.sample_token_from_linear_state(final_state, self.mtp_draft_lm_head(), options, sampler)
    }

    fn sample_token_from_linear_state(
        &self,
        final_state: &Tensor,
        head: &Linear,
        options: &GenerationOptions,
        sampler: &mut DeterministicSampler,
    ) -> Result<usize> {
        #[cfg(gpu_metal)]
        if options.token_constraint.is_none()
            && options.temperature <= f32::EPSILON
            && gpu_argmax_enabled()
        {
            if let Some(metal) = self.forward_runtime().metal_executor() {
                if head.bias().is_none() {
                    return metal.argmax_linear_biasless(final_state, head);
                }
            }
        }
        #[cfg(gpu_metal)]
        if options.token_constraint.is_none()
            && options.temperature > f32::EPSILON
            && options.top_k == 0
            && options.top_p >= 1.0
            && gpu_sampler_enabled()
        {
            if let Some(metal) = self.forward_runtime().metal_executor() {
                if head.bias().is_none() {
                    let state = sampler.state();
                    let token = metal.sample_linear_biasless_gumbel(
                        final_state,
                        head,
                        options.temperature,
                        state,
                        self.config.final_logit_softcapping,
                    )?;
                    sampler.advance();
                    return Ok(token);
                }
            }
        }
        #[cfg(gpu_metal)]
        if options.token_constraint.is_none()
            && options.temperature > f32::EPSILON
            && options.top_k > 0
            && options.top_k <= crate::metal_backend::MAX_SAMPLER_TOP_K
            && gpu_sampler_enabled()
        {
            if let Some(metal) = self.forward_runtime().metal_executor() {
                if head.bias().is_none() {
                    let state = sampler.state();
                    let token = metal.sample_linear_biasless_topk_topp(
                        final_state,
                        head,
                        options.temperature,
                        options.top_p,
                        options.top_k,
                        state,
                        self.config.final_logit_softcapping,
                    )?;
                    sampler.advance();
                    return Ok(token);
                }
            }
        }
        let logits = self.logits_from_linear_state(final_state, head)?;
        if let Some(constraint) = &options.token_constraint {
            let mut masked = logits.as_row()?.to_vec();
            constraint.mask_logits(&mut masked)?;
            let token = sample_token_top_k_top_p(
                &masked,
                options.temperature,
                options.top_p,
                options.top_k,
                sampler,
            )?;
            constraint.accept_token(token)?;
            return Ok(token);
        }
        sample_token_top_k_top_p(
            logits.as_row()?,
            options.temperature,
            options.top_p,
            options.top_k,
            sampler,
        )
    }

    fn token_distribution_from_mtp_state(
        &self,
        final_state: &Tensor,
        options: &GenerationOptions,
    ) -> Result<TokenDistribution> {
        let logits = self.logits_from_mtp_draft_state(final_state)?;
        token_distribution_top_k_top_p(
            logits.as_row()?,
            options.temperature,
            options.top_p,
            options.top_k,
        )
    }

    fn sample_mtp_token_and_distribution_from_state(
        &self,
        final_state: &Tensor,
        options: &GenerationOptions,
        sampler: &mut DeterministicSampler,
    ) -> Result<(usize, TokenDistribution)> {
        let distribution = self.token_distribution_from_mtp_state(final_state, options)?;
        let token = sample_from_token_distribution(&distribution, sampler)?;
        Ok((token, distribution))
    }

    /// Generates greedy tokens with the default options.
    ///
    /// # Errors
    ///
    /// Returns an error if the prompt or the forward fails.
    pub fn generate_greedy(&self, prompt: &[usize], max_new_tokens: usize) -> Result<Vec<usize>> {
        self.generate_greedy_with_options(prompt, max_new_tokens, &GenerationOptions::default())
    }

    /// Generates greedy tokens with explicit options.
    ///
    /// # Errors
    ///
    /// Returns an error if the prompt, the options or the forward fail.
    pub fn generate_greedy_with_options(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
    ) -> Result<Vec<usize>> {
        Ok(self
            .generate_greedy_timed_with_options(prompt, max_new_tokens, options)?
            .tokens)
    }

    /// Generates greedy with an incremental K/V cache.
    ///
    /// # Errors
    ///
    /// Returns an error if the prompt, the options or the forward fail.
    pub fn generate_greedy_cached_with_options(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
    ) -> Result<Vec<usize>> {
        Ok(self
            .generate_greedy_timed_with_options(prompt, max_new_tokens, options)?
            .tokens)
    }

    /// Generates greedy with an incremental K/V cache and prefill/decode timings.
    ///
    /// # Errors
    ///
    /// Returns an error if the prompt, the options or the forward fail.
    pub fn generate_greedy_timed_with_options(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
    ) -> Result<GenerationOutput> {
        #[cfg(gpu_metal)]
        let _gpu_alloc_trace = self.trace_gpu_alloc_scope("generation");
        #[cfg(gpu_metal)]
        let _scratch_buffer_scope = self.scratch_buffer_scope();
        if prompt.is_empty() {
            return Err(InferError::Dimension("empty prompt token".to_string()));
        }
        if max_new_tokens == 0 {
            return Ok(GenerationOutput {
                tokens: Vec::new(),
                timings: GenerationTimings::default(),
            });
        }
        let prefill_started = Instant::now();
        let (cache, final_state) =
            with_prefill_kv_reserve(max_new_tokens, || self.prefill_cache_state(prompt))?;
        // FULL resident decode (1c) if the flag is ON AND the model is supported
        // (upfront validation, all-or-nothing). Otherwise, full-attn resident decode (1b)
        // if its flag is ON: allocates/seeds the GPU KV of the full-attn layers.
        let prefill = prefill_started.elapsed();
        self.generate_greedy_timed_from_prompt_state_inner(
            CausalDecoderPromptState::new(cache, final_state),
            prefill,
            max_new_tokens,
            options,
            None,
            true,
            |_| true,
            Some(prompt),
        )
    }

    /// Generates greedy/sampled from a prompt, emitting each token through
    /// `on_token` (returns `false` to stop, e.g. barge-in).
    ///
    /// Does the prefill then decodes through the RESIDENT path (like
    /// `generate_greedy_timed_with_options`), unlike the pull streaming
    /// per-op on the host side. Byte-identical to the non-streamed resident decode.
    ///
    /// # Errors
    ///
    /// Returns an error if the prompt is empty or if prefill/forward fails.
    pub fn generate_greedy_streaming_with_options(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        on_token: impl FnMut(usize) -> bool,
    ) -> Result<GenerationOutput> {
        if prompt.is_empty() {
            return Err(InferError::Dimension("empty prompt token".to_string()));
        }
        if max_new_tokens == 0 {
            return Ok(GenerationOutput {
                tokens: Vec::new(),
                timings: GenerationTimings::default(),
            });
        }
        let prefill_started = Instant::now();
        let (cache, final_state) =
            with_prefill_kv_reserve(max_new_tokens, || self.prefill_cache_state(prompt))?;
        let prefill = prefill_started.elapsed();
        self.generate_greedy_timed_from_prompt_state_inner(
            CausalDecoderPromptState::new(cache, final_state),
            prefill,
            max_new_tokens,
            options,
            None,
            false,
            on_token,
            Some(prompt),
        )
    }

    /// Generates from a pre-filled prompt state.
    ///
    /// # Errors
    ///
    /// Returns an error if the state, the options or the forward fail.
    pub fn generate_greedy_timed_from_prompt_state_with_options(
        &self,
        state: CausalDecoderPromptState,
        prefill: Duration,
        max_new_tokens: usize,
        options: &GenerationOptions,
    ) -> Result<GenerationOutput> {
        self.generate_greedy_timed_from_prompt_state_inner(
            state,
            prefill,
            max_new_tokens,
            options,
            None,
            true,
            |_| true,
            None,
        )
    }

    /// Keeps the non-streaming pipeline and timestamps the first sampled token.
    ///
    /// # Errors
    ///
    /// Returns an error if generation from the supplied state fails.
    pub fn generate_from_prompt_state_observed(
        &self,
        state: CausalDecoderPromptState,
        prefill: Duration,
        max_new_tokens: usize,
        options: &GenerationOptions,
    ) -> Result<(GenerationOutput, Option<Instant>)> {
        let mut first = None;
        let output = self.generate_greedy_timed_from_prompt_state_inner(
            state,
            prefill,
            max_new_tokens,
            options,
            Some(&mut first),
            true,
            |_| true,
            None,
        )?;
        Ok((output, first))
    }

    /// Generates from a pre-filled state, calling `on_token` per token.
    ///
    /// Stops the loop if `on_token` returns `false`.
    ///
    /// # Errors
    ///
    /// Returns an error if the state, the options or the forward fail.
    pub fn generate_greedy_timed_from_prompt_state_with_options_and_callback(
        &self,
        state: CausalDecoderPromptState,
        prefill: Duration,
        max_new_tokens: usize,
        options: &GenerationOptions,
        on_token: impl FnMut(usize) -> bool,
    ) -> Result<GenerationOutput> {
        self.generate_greedy_timed_from_prompt_state_inner(
            state,
            prefill,
            max_new_tokens,
            options,
            None,
            false,
            on_token,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "common entry of the greedy paths: state, options, callback and lookup prompt"
    )]
    fn generate_greedy_timed_from_prompt_state_inner(
        &self,
        state: CausalDecoderPromptState,
        prefill: Duration,
        max_new_tokens: usize,
        options: &GenerationOptions,
        first: Option<&mut Option<Instant>>,
        allow_pipelined: bool,
        on_token: impl FnMut(usize) -> bool,
        prompt: Option<&[usize]>,
    ) -> Result<GenerationOutput> {
        if max_new_tokens == 0 {
            return Ok(GenerationOutput {
                tokens: Vec::new(),
                timings: GenerationTimings {
                    prefill,
                    decode: Duration::ZERO,
                    decode_tokens: 0,
                },
            });
        }
        if state.position() == 0 {
            return Err(InferError::Dimension("empty prompt state".to_string()));
        }
        let (cache, final_state) = state.into_parts();
        self.generate_greedy_timed_from_prefilled_state(
            cache,
            final_state,
            prefill,
            max_new_tokens,
            options,
            first,
            allow_pipelined,
            on_token,
            prompt,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "hot decode loop: state, options and callback stay explicit with no per-token wrapper"
    )]
    fn generate_greedy_timed_from_prefilled_state(
        &self,
        mut cache: CausalDecoderCache,
        mut final_state: Tensor,
        prefill: Duration,
        max_new_tokens: usize,
        options: &GenerationOptions,
        first: Option<&mut Option<Instant>>,
        allow_pipelined: bool,
        mut on_token: impl FnMut(usize) -> bool,
        prompt: Option<&[usize]>,
    ) -> Result<GenerationOutput> {
        if max_new_tokens == 0 {
            return Ok(GenerationOutput {
                tokens: Vec::new(),
                timings: GenerationTimings {
                    prefill,
                    decode: Duration::ZERO,
                    decode_tokens: 0,
                },
            });
        }
        // FULL resident decode (1c): greedy only (on-device argmax) and
        // supported model. The arena must be ready all-or-nothing: if a per-layer
        // state is missing, fall back to per-op (and resident 1b if enabled).
        let guided_sampling = options.token_constraint.is_some();
        #[cfg(gpu_metal)]
        let resident_sampling = super::resident::resident_sampling_supported(options);
        #[cfg(gpu_metal)]
        let mut use_resident_full = decode_resident_full_enabled()
            && !guided_sampling
            && (options.temperature <= f32::EPSILON || resident_sampling)
            && self.supports_resident_full_decode();
        #[cfg(gpu_metal)]
        let kv_bf16 = Self::resident_kv_bf16(options.temperature > f32::EPSILON, cache.position);
        #[cfg(gpu_metal)]
        if use_resident_full {
            use_resident_full =
                self.setup_resident_full_decode(&mut cache, max_new_tokens, 0, kv_bf16)?;
        }
        #[cfg(gpu_metal)]
        if decode_resident_enabled() && !use_resident_full && !guided_sampling {
            self.setup_resident_decode(&mut cache, max_new_tokens, kv_bf16)?;
        }
        #[cfg(not(gpu_metal))]
        let _ = guided_sampling;
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut sampler = DeterministicSampler::new(options.seed);
        let mut decode = Duration::ZERO;
        let mut decode_tokens = 0_usize;
        let mut token = self.sample_token_from_state(&final_state, options, &mut sampler)?;
        if let Some(first) = first {
            *first = Some(Instant::now());
        }
        // N-gram lookup without MTP head (`SARAGOSSA_RUST_LOOKUP_GREEDY`, opt-in):
        // it needs the prompt, absent from pre-filled states.
        #[cfg(gpu_metal)]
        if let Some(prompt) = prompt.filter(|_| {
            use_resident_full
                && oracle_dump_logits_topk().is_none()
                && self.lookup_greedy_eligible(&cache, options)
        }) {
            let started = Instant::now();
            let pipelined = allow_pipelined
                && decode_pipeline_enabled()
                && decode_min_interval().is_none()
                && crate::runtime_flags::effective_gpu_share() == 100;
            let tokens = self.decode_tokens_resident_lookup(
                &mut cache,
                prompt,
                token,
                max_new_tokens,
                options,
                pipelined,
                &mut on_token,
            )?;
            return Ok(GenerationOutput {
                timings: GenerationTimings {
                    prefill,
                    decode: started.elapsed(),
                    decode_tokens: tokens.len().saturating_sub(1),
                },
                tokens,
            });
        }
        #[cfg(not(gpu_metal))]
        let _ = prompt;
        #[cfg(gpu_metal)]
        let decode_profiler = DecodeProfiler::start();
        #[cfg(gpu_metal)]
        if allow_pipelined
            && use_resident_full
            && decode_pipeline_enabled()
            && decode_min_interval().is_none()
            && crate::runtime_flags::effective_gpu_share() == 100
            && options.stop_sequences.is_empty()
            && oracle_dump_logits_topk().is_none()
            && (options.temperature <= f32::EPSILON
                || super::resident::resident_sampling_on_device(options))
        {
            if let Some(output) = self.decode_tokens_resident_pipelined(
                &mut cache,
                token,
                max_new_tokens,
                options,
                &mut sampler,
            )? {
                decode += output.decode;
                decode_tokens += output.decode_tokens;
                generated = output.tokens;
                decode_profiler.report_decode_loop(decode, decode_tokens);
                DecodeProfiler::report_gpu_sections(self, &cache);
                DecodeProfiler::report_topk_microbench(self);
                return Ok(GenerationOutput {
                    tokens: generated,
                    timings: GenerationTimings {
                        prefill,
                        decode,
                        decode_tokens,
                    },
                });
            }
        }
        let mut throttle_last: Option<Instant> = None;
        for step in 0..max_new_tokens {
            if options.stop_token_ids.contains(&token) {
                break;
            }
            generated.push(token);
            if !on_token(token) {
                break;
            }
            if generated_matches_stop_sequence(&generated, &options.stop_sequences) {
                break;
            }
            if let Some(interval) = decode_min_interval() {
                if let Some(last) = throttle_last {
                    let elapsed = last.elapsed();
                    if elapsed < interval {
                        std::thread::sleep(interval - elapsed);
                    }
                }
                throttle_last = Some(Instant::now());
            }
            if step + 1 < max_new_tokens {
                let decode_started = Instant::now();
                #[cfg(gpu_metal)]
                if use_resident_full {
                    // 1c: full forward + argmax/sampler in ONE command buffer.
                    token = if options.temperature > f32::EPSILON {
                        self.decode_token_resident_sampled(
                            &mut cache,
                            token,
                            options,
                            &mut sampler,
                        )?
                    } else {
                        self.decode_token_resident(&mut cache, token)?
                    };
                    decode += decode_started.elapsed();
                    decode_tokens += 1;
                    continue;
                }
                final_state = self.next_decode_state(&mut cache, token)?;
                token = self.sample_token_from_state(&final_state, options, &mut sampler)?;
                decode += decode_started.elapsed();
                decode_tokens += 1;
            }
        }
        #[cfg(gpu_metal)]
        decode_profiler.report_decode_loop(decode, decode_tokens);
        #[cfg(gpu_metal)]
        DecodeProfiler::report_gpu_sections(self, &cache);
        #[cfg(gpu_metal)]
        DecodeProfiler::report_topk_microbench(self);
        Ok(GenerationOutput {
            tokens: generated,
            timings: GenerationTimings {
                prefill,
                decode,
                decode_tokens,
            },
        })
    }

    fn snapshot_speculative_cache(
        &self,
        cache: &CausalDecoderCache,
    ) -> Result<SpeculativeCacheSnapshot> {
        #[cfg(gpu_metal)]
        {
            let Some(metal) = self.forward_runtime().metal_executor() else {
                return Ok(SpeculativeCacheSnapshot {
                    cpu: cache.clone(),
                    linear_metal: Vec::new(),
                    full_lens: Vec::new(),
                });
            };
            let linear_states = cache
                .layers
                .iter()
                .map(|layer| layer.linear.metal_state())
                .collect::<Vec<_>>();
            let linear_metal = metal.snapshot_linear_attn_states(&linear_states)?;
            let mut full_lens = Vec::with_capacity(cache.layers.len());
            for layer in &cache.layers {
                full_lens.push(layer.full.as_ref().map(FullAttentionMetalState::len));
            }
            Ok(SpeculativeCacheSnapshot {
                cpu: cache.clone(),
                linear_metal,
                full_lens,
            })
        }
        #[cfg(not(gpu_metal))]
        {
            let _ = self;
            Ok(SpeculativeCacheSnapshot { cpu: cache.clone() })
        }
    }

    fn restore_speculative_cache(
        &self,
        cache: &mut CausalDecoderCache,
        snapshot: SpeculativeCacheSnapshot,
    ) -> Result<()> {
        if cache.layers.len() != snapshot.cpu.layers.len() {
            return Err(InferError::Dimension(format!(
                "speculative cache restore: layers={} snapshot={}",
                cache.layers.len(),
                snapshot.cpu.layers.len()
            )));
        }
        cache.position = snapshot.cpu.position;
        cache.rope_delta = snapshot.cpu.rope_delta;
        cache.vision_positions = snapshot.cpu.vision_positions.clone();
        for (layer, snap_layer) in cache.layers.iter_mut().zip(snapshot.cpu.layers.iter()) {
            layer.keys = snap_layer.keys.clone();
            layer.values = snap_layer.values.clone();
            layer.kv_dim = snap_layer.kv_dim;
            layer.linear.restore_cpu_state_from(&snap_layer.linear);
        }
        #[cfg(gpu_metal)]
        {
            let Some(metal) = self.forward_runtime().metal_executor() else {
                return Ok(());
            };
            let linear_metal = snapshot.linear_metal;
            let full_lens = snapshot.full_lens;
            if linear_metal.len() != cache.layers.len() || full_lens.len() != cache.layers.len() {
                return Err(InferError::Dimension(
                    "incomplete resident snapshot".to_string(),
                ));
            }
            let can_restore_batched =
                cache
                    .layers
                    .iter()
                    .zip(linear_metal.iter())
                    .all(|(layer, snapshot)| {
                        matches!(
                            (layer.linear.metal_state(), snapshot.as_ref()),
                            (Some(_), Some(_)) | (None, None)
                        )
                    });
            if can_restore_batched {
                let pairs = cache
                    .layers
                    .iter()
                    .zip(linear_metal.iter())
                    .filter_map(|(layer, snapshot)| {
                        Some((layer.linear.metal_state()?, snapshot.as_ref()?))
                    })
                    .collect::<Vec<_>>();
                metal.restore_linear_attn_states(&pairs)?;
            } else {
                for (layer, linear_snapshot) in cache.layers.iter_mut().zip(linear_metal) {
                    layer
                        .linear
                        .restore_metal_state_snapshot(metal, linear_snapshot)?;
                }
            }
            for (layer, full_len) in cache.layers.iter_mut().zip(full_lens) {
                if let (Some(full), Some(len)) = (layer.full.as_mut(), full_len) {
                    full.truncate(len)?;
                }
            }
        }
        Ok(())
    }

    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn restore_mtp_resident_progress(
        &self,
        cache: &mut CausalDecoderCache,
        captures: &ResidentVerifyCaptures,
        accepted_len: usize,
    ) -> Result<()> {
        if accepted_len == 0 {
            return Err(InferError::Dimension(
                "resident MTP rollback without accepted position".to_string(),
            ));
        }
        let row = accepted_len - 1;
        // NOTE: the captures pass whole: in journal mode, the state of row
        // `row` is replayed from capture 0, not read from capture `row`.
        cache.position = captures
            .base_position
            .checked_add(accepted_len)
            .ok_or_else(|| InferError::Dimension("MTP rollback position overflows".to_string()))?;
        for layer in &mut cache.layers {
            if let Some(full) = layer.full.as_mut() {
                full.truncate(cache.position)?;
            }
        }
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(());
        };
        let layers = cache
            .layers
            .iter()
            .zip(captures.linear.iter())
            .filter_map(|(layer, captures)| {
                Some((layer.linear.metal_state()?, captures.as_deref()?))
            })
            .collect::<Vec<_>>();
        metal.restore_linear_attn_captures(&layers, row)
    }

    fn restore_mtp_snapshot_replay(
        &self,
        cache: &mut CausalDecoderCache,
        snapshot: &mut Option<SpeculativeCacheSnapshot>,
        verify_tokens: &[usize],
        replay_len: usize,
        final_state: &mut Tensor,
    ) -> Result<()> {
        let snapshot = snapshot
            .take()
            .ok_or_else(|| InferError::Config("MTP fallback snapshot missing".to_string()))?;
        self.restore_speculative_cache(cache, snapshot)?;
        for token in verify_tokens.iter().take(replay_len) {
            *final_state = self.next_decode_state(cache, *token)?;
        }
        Ok(())
    }

    /// Measures a greedy MTP decode with batched trunk verify.
    ///
    /// # Errors
    ///
    /// Returns an error if the MTP head is absent or if a forward fails.
    pub fn generate_greedy_mtp_batched_with_options(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        max_draft_tokens: usize,
    ) -> Result<SpeculativeOutput> {
        self.generate_greedy_mtp_inner(
            prompt,
            max_new_tokens,
            options,
            max_draft_tokens,
            true,
            |_| true,
        )
    }

    /// Like `generate_greedy_mtp_batched_with_options` but emits each committed
    /// token through `on_token` (which returns `false` to stop, e.g. voice
    /// barge-in). The produced sequence is byte-identical to the batched variant: the
    /// exact trunk verifier guarantees it, the callback only observes/stops.
    ///
    /// # Errors
    ///
    /// Returns an error if no MTP sidecar is loaded, if `max_draft_tokens`
    /// is 0, if the prompt is empty, or if a prefill/verify step fails.
    pub fn generate_greedy_mtp_streaming_with_options(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        max_draft_tokens: usize,
        on_token: impl FnMut(usize) -> bool,
    ) -> Result<SpeculativeOutput> {
        self.generate_greedy_mtp_inner(
            prompt,
            max_new_tokens,
            options,
            max_draft_tokens,
            true,
            on_token,
        )
    }

    /// Like `generate_greedy_mtp_streaming_with_options`, but in greedy
    /// (zero temperature) the loaded DFlash drafter is only taken if
    /// `allow_dflash`: the caller routes by prompt class
    /// (`crate::spec_route::allows_dflash`), otherwise the MTP head serves the request.
    /// Both verifiers are exact: the greedy sequence is the same.
    /// Sampled generation ignores `allow_dflash`.
    ///
    /// # Errors
    ///
    /// Same errors as `generate_greedy_mtp_streaming_with_options`.
    pub fn generate_greedy_mtp_routed(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        max_draft_tokens: usize,
        allow_dflash: bool,
        on_token: impl FnMut(usize) -> bool,
    ) -> Result<SpeculativeOutput> {
        self.generate_greedy_mtp_inner(
            prompt,
            max_new_tokens,
            options,
            max_draft_tokens,
            allow_dflash,
            on_token,
        )
    }

    fn generate_greedy_mtp_inner(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        max_draft_tokens: usize,
        allow_dflash: bool,
        on_token: impl FnMut(usize) -> bool,
    ) -> Result<SpeculativeOutput> {
        // NOTE: without this scope, the MTP prefill scratch (label x length key)
        // was never pruned: each distinct prompt length left
        // ~10 GB at 16k in `serve` (ctxbench of 22 Oct, 125 GB at 32k).
        #[cfg(gpu_metal)]
        let _scratch_buffer_scope = self.scratch_buffer_scope();
        // Opt-in DFlash drafter (`with_dflash_draft_from_env`): unconstrained greedy
        // goes through the resident loop, stop sequences included;
        // sampled too (except `SARAGOSSA_RUST_DFLASH_SAMPLED=0`) when the
        // GPU sampler can draw with its parameters, otherwise it keeps the MTP head like
        // the constraints. Phase 7 pairwise: code +31 to +88 %, long prose
        // +7 to +22 %, short prose −13 to −27 % (docs/perf/mtp-pairwise.md).
        // Routing by prompt class only applies to greedy (the only one measured):
        // sampled keeps DFlash whatever `allow_dflash` says.
        #[cfg(all(gpu_metal, feature = "devtools"))]
        if let Some(draft) = self
            .dflash
            .as_ref()
            .filter(|_| allow_dflash || options.temperature > f32::EPSILON)
        {
            if super::resident::dflash::dflash_sampling_refusal(options).is_none()
                && options.token_constraint.is_none()
            {
                return self.generate_greedy_dflash_then_mtp(
                    prompt,
                    max_new_tokens,
                    options,
                    draft,
                    max_draft_tokens,
                    on_token,
                );
            }
        }
        #[cfg(not(all(gpu_metal, feature = "devtools")))]
        let _ = allow_dflash;
        self.generate_greedy_mtp_core(prompt, max_new_tokens, options, max_draft_tokens, on_token)
    }

    /// Resident DFlash loop, then the MTP head if the acceptance switch
    /// (`SARAGOSSA_RUST_DFLASH_SWITCH_MIN`, opt-in) handed control back: same
    /// sequence as the acceptance harness, re-prefill included.
    #[cfg(all(gpu_metal, feature = "devtools"))]
    fn generate_greedy_dflash_then_mtp(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        draft: &DFlashDraft,
        mtp_draft_tokens: usize,
        mut on_token: impl FnMut(usize) -> bool,
    ) -> Result<SpeculativeOutput> {
        let mut spec = self.generate_greedy_dflash_resident_streaming_with_options(
            prompt,
            max_new_tokens,
            options,
            draft,
            draft.info.block_size,
            &mut on_token,
        )?;
        let Some(switched_at) = spec.stats.dflash_switched_at else {
            return Ok(spec);
        };
        let remaining = max_new_tokens.saturating_sub(spec.tokens.len());
        if remaining == 0 {
            return Ok(spec);
        }
        let fallback_started = Instant::now();
        let mut fallback_prompt = prompt.to_vec();
        fallback_prompt.extend_from_slice(&spec.tokens);
        let fallback = self.generate_greedy_mtp_core(
            &fallback_prompt,
            remaining,
            options,
            mtp_draft_tokens,
            on_token,
        )?;
        spec.loop_duration += fallback_started.elapsed();
        spec.tokens.extend(fallback.tokens);
        spec.stats.proposed += fallback.stats.proposed;
        spec.stats.accepted += fallback.stats.accepted;
        spec.stats.rejected += fallback.stats.rejected;
        spec.stats.verifications += fallback.stats.verifications;
        spec.stats.dflash_switched_at = Some(switched_at);
        Ok(spec)
    }

    /// The fallback owns the three prefill results: no local bf16 state
    /// or incompatible input may survive the f32 rebuild.
    #[cfg(gpu_metal)]
    pub(super) fn prepare_mtp_decode(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        draft_headroom: usize,
        options: &GenerationOptions,
        (mut cache, mut final_state, mut mtp_history_cache): (
            CausalDecoderCache,
            Tensor,
            Option<LayerKvCache>,
        ),
    ) -> Result<(CausalDecoderCache, Tensor, Option<LayerKvCache>)> {
        let trace_setup = mtp_setup_trace_enabled();
        let mut use_resident_full = false;
        // At T>0 (opt-in sampled), the arena serves the resident draft with
        // logits readback and the row verification; the KV goes to
        // bf16 like for sampled AR (`resident_kv_bf16`).
        let kv_bf16 = Self::resident_kv_bf16(options.temperature > f32::EPSILON, cache.position);
        if decode_resident_full_enabled()
            && (options.temperature <= f32::EPSILON || mtp_sampled_enabled())
            && self.supports_resident_full_decode()
        {
            let t_setup = trace_setup.then(Instant::now);
            use_resident_full = self.setup_resident_full_decode_with_mtp_history(
                &mut cache,
                max_new_tokens,
                draft_headroom,
                kv_bf16,
                mtp_history_cache.as_ref(),
            )?;
            if let Some(t) = t_setup {
                stderrln!(
                    "mtp_setup setup_resident_full_us={} applied={use_resident_full}",
                    t.elapsed().as_micros()
                );
            }
        }
        if !use_resident_full
            && mtp_history_cache
                .as_ref()
                .is_some_and(|history| history.keys.has_bf16() || history.values.has_bf16())
        {
            // The setup declined after the seed (budget, linear state).
            // The lost f32 bits cannot be rebuilt by widening:
            // replay the prefill with the f32 contract, without re-emitting the token.
            drop(cache);
            drop(mtp_history_cache.take());
            drop(final_state);
            self.discard_bf16_mtp_prefixes()?;
            let (rebuilt, rebuilt_state, history, _) =
                with_prefill_kv_reserve(max_new_tokens.saturating_add(draft_headroom), || {
                    super::mtp_history::with_storage(None, || {
                        self.prefill_cache_state_with_mtp_history(prompt, &mut |_| Ok(true))
                    })
                })?;
            cache = rebuilt;
            final_state = rebuilt_state;
            mtp_history_cache = Some(history);
        }
        if decode_resident_enabled() && !use_resident_full {
            self.setup_resident_decode(&mut cache, max_new_tokens, kv_bf16)?;
        }
        Ok((cache, final_state, mtp_history_cache))
    }

    /// The bf16 entries may share the allocations of the refused prefill,
    /// including between extended prefixes. Remove them before allocating the fallback.
    #[cfg(any(test, gpu_metal))]
    pub(super) fn discard_bf16_mtp_prefixes(&self) -> Result<()> {
        self.prefix_cache
            .lock()
            .map_err(|_| InferError::Config("prefix cache poisoned".to_string()))?
            .entries
            .retain(|entry| {
                !entry
                    .mtp_history
                    .as_ref()
                    .is_some_and(|history| history.keys.has_bf16() || history.values.has_bf16())
            });
        Ok(())
    }

    /// Generates greedy with a DFlash draft and batched trunk verification.
    ///
    /// This path is the functional oracle: the target hidden captures and the
    /// draft mini-decoder stay generic. The Metal DFlash kernels can
    /// replace the proposal without touching acceptance/rollback.
    ///
    /// # Errors
    ///
    /// Returns an error if DFlash is incompatible, if the mode is not greedy,
    /// or if a capture/projection/verification fails.
    #[cfg(feature = "devtools")]
    pub fn generate_greedy_dflash_batched_with_options(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        draft: &DFlashDraft,
        max_draft_tokens: usize,
    ) -> Result<SpeculativeOutput> {
        if options.temperature > f32::EPSILON {
            return Err(InferError::Config(
                "DFlash decode only supports greedy temperature=0".to_string(),
            ));
        }
        if max_draft_tokens == 0 {
            return Err(InferError::Config(
                "DFlash decode without draft token".to_string(),
            ));
        }
        if prompt.is_empty() {
            return Err(InferError::Dimension("empty prompt token".to_string()));
        }
        self.validate_dflash_draft(draft)?;
        self.ensure_speculative_cache_snapshot_supported()?;
        if max_new_tokens == 0 {
            return Ok(SpeculativeOutput {
                tokens: Vec::new(),
                stats: SpeculativeStats::default(),
                loop_duration: Duration::default(),
            });
        }

        let draft_limit = max_draft_tokens.min(draft.info.block_size);
        let (mut cache, mut final_state, target_hidden) =
            self.prefill_cache_state_with_layer_capture(prompt, draft)?;
        // Reserves the speculative headroom: a cycle proposes up to `draft_limit` tokens beyond the
        // last kept token before truncating the rejects; without this margin the resident KV
        // overflows at the end of generation (capacity = prompt + max_new_tokens exactly).
        self.setup_resident_decode_from_prefill(&mut cache, max_new_tokens + draft_limit + 1)?;
        let mut projected_context =
            draft.project_target_hidden(&target_hidden, self.forward_runtime())?;
        let mut sampler = DeterministicSampler::new(options.seed);
        let mut pending = self.sample_token_from_state(&final_state, options, &mut sampler)?;
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut stats = SpeculativeStats::default();
        stats.proposed_by_position.resize(draft_limit, 0);
        stats.accepted_by_position.resize(draft_limit, 0);
        let loop_started = Instant::now();

        while generated.len() < max_new_tokens {
            let primary = pending;
            if options.stop_token_ids.contains(&primary) {
                break;
            }
            generated.push(primary);
            if generated.len() >= max_new_tokens || options.stop_token_ids.contains(&primary) {
                break;
            }

            let drafts = self.dflash_draft_greedy_tokens(
                draft,
                &projected_context,
                primary,
                draft_limit,
                options,
                &mut sampler,
            )?;
            let verified = self.verify_dflash_drafts_batched(DFlashVerify {
                draft,
                cache: &mut cache,
                projected_context: &mut projected_context,
                final_state: &mut final_state,
                pending: &mut pending,
                generated: &mut generated,
                drafts,
                primary,
                max_new_tokens,
                options,
                sampler: &mut sampler,
                stats: &mut stats,
            })?;

            if generated.len() >= max_new_tokens
                || generated
                    .last()
                    .is_some_and(|token| options.stop_token_ids.contains(token))
            {
                break;
            }
            if verified.accepted_all {
                let (state, target_hidden) = self.next_final_state_with_layer_capture(
                    &mut cache,
                    verified.verify_token,
                    &draft.info.target_layer_ids,
                )?;
                final_state = state;
                pending = self.sample_token_from_state(&final_state, options, &mut sampler)?;
                self.append_dflash_projected_context(
                    draft,
                    &mut projected_context,
                    &target_hidden,
                )?;
                stats.verifications += 1;
            }
        }

        Ok(SpeculativeOutput {
            tokens: generated,
            stats,
            loop_duration: loop_started.elapsed(),
        })
    }

    /// Generates an AR reference through the same target-capture path as DFlash.
    ///
    /// # Errors
    ///
    /// Returns an error if DFlash is incompatible, if the prompt is empty or if
    /// a forward with capture fails.
    #[cfg(feature = "devtools")]
    pub fn generate_greedy_dflash_reference_with_options(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        draft: &DFlashDraft,
    ) -> Result<Vec<usize>> {
        if options.temperature > f32::EPSILON {
            return Err(InferError::Config(
                "DFlash reference only supports greedy temperature=0".to_string(),
            ));
        }
        if prompt.is_empty() {
            return Err(InferError::Dimension("empty prompt token".to_string()));
        }
        self.validate_dflash_draft(draft)?;
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }

        let (mut cache, final_state, _) =
            self.prefill_cache_state_with_layer_capture(prompt, draft)?;
        self.setup_resident_decode_from_prefill(&mut cache, max_new_tokens)?;
        let mut sampler = DeterministicSampler::new(options.seed);
        let mut token = self.sample_token_from_state(&final_state, options, &mut sampler)?;
        let mut generated = Vec::with_capacity(max_new_tokens);
        for step in 0..max_new_tokens {
            if options.stop_token_ids.contains(&token) {
                break;
            }
            generated.push(token);
            if generated_matches_stop_sequence(&generated, &options.stop_sequences) {
                break;
            }
            if step + 1 < max_new_tokens {
                let (state, _) = self.next_final_state_with_layer_capture(
                    &mut cache,
                    token,
                    &draft.info.target_layer_ids,
                )?;
                token = self.sample_token_from_state(&state, options, &mut sampler)?;
            }
        }
        Ok(generated)
    }

    /// Compares a per-op step and a full resident step with per-layer captures.
    ///
    /// # Errors
    ///
    /// Returns an error if the mode is not greedy, if the full resident path is
    /// not available or if a layer capture fails.
    #[cfg(all(gpu_metal, feature = "devtools"))]
    pub fn resident_linear_xray(
        &self,
        prompt: &[usize],
        options: &GenerationOptions,
    ) -> Result<ResidentLinearXrayReport> {
        if options.temperature > f32::EPSILON {
            return Err(InferError::Config(
                "resident-linear xray only supports greedy temperature=0".to_string(),
            ));
        }
        if prompt.is_empty() {
            return Err(InferError::Dimension("empty prompt token".to_string()));
        }
        let layer_ids = (0..self.layers.len()).collect::<Vec<_>>();
        validate_capture_layer_ids(&layer_ids, self.layers.len())?;
        let (base_cache, final_state) = self.prefill_cache_state_uncached(prompt)?;
        let mut sampler = DeterministicSampler::new(options.seed);
        let input_token = self.sample_token_from_state(&final_state, options, &mut sampler)?;

        #[cfg(gpu_metal)]
        let reference_metal = self.snapshot_prefix_cache_linear_metal(&base_cache)?;
        #[cfg(gpu_metal)]
        let resident_metal = self.snapshot_prefix_cache_linear_metal(&base_cache)?;
        #[cfg(gpu_metal)]
        let probe_metal = self.snapshot_prefix_cache_linear_metal(&base_cache)?;

        let probe =
            self.resident_linear_first_layer_probe(&base_cache, probe_metal, input_token)?;

        let mut reference_cache = base_cache.clone();
        #[cfg(gpu_metal)]
        self.restore_prefix_cache_linear_metal(&mut reference_cache, reference_metal)?;
        let (reference_states, reference_hidden) = self
            .next_final_states_batched_with_layer_capture(
                &mut reference_cache,
                &[input_token],
                &layer_ids,
            )?;

        let mut resident_cache = base_cache.clone();
        #[cfg(gpu_metal)]
        self.restore_prefix_cache_linear_metal(&mut resident_cache, resident_metal)?;
        if !self.setup_resident_full_decode(&mut resident_cache, 2, 0, false)? {
            return Err(InferError::Config(
                "resident-linear xray: full resident setup unavailable".to_string(),
            ));
        }
        let resident_output = self
            .next_final_states_resident_verify(
                &mut resident_cache,
                &[input_token],
                ResidentVerifyHead::Skip,
                false,
                Some(&layer_ids),
                None,
            )?
            .ok_or_else(|| {
                InferError::Config("resident-linear xray: resident verify missing".to_string())
            })?;
        let resident_hidden = resident_output.target_hidden.ok_or_else(|| {
            InferError::Config("resident-linear xray: resident capture missing".to_string())
        })?;

        let reference_state = Tensor::row(reference_states.row_slice(0)?.to_vec())?;
        let resident_state = Tensor::row(resident_output.states.row_slice(0)?.to_vec())?;
        let reference_token =
            self.sample_token_from_state(&reference_state, options, &mut sampler)?;
        let resident_token =
            self.sample_token_from_state(&resident_state, options, &mut sampler)?;
        let (final_max_abs, final_mean_abs) =
            diff_stats_same_len(reference_state.data(), resident_state.data())?;

        let hidden = self.final_norm.len();
        let mut layer_diffs = Vec::with_capacity(self.layers.len());
        let plans = self.plan.layers.iter().take(self.layers.len());
        for (layer_index, layer_plan) in plans.enumerate() {
            let start = layer_index.checked_mul(hidden).ok_or_else(|| {
                InferError::Dimension("resident-linear xray offset overflows".to_string())
            })?;
            let end = start.checked_add(hidden).ok_or_else(|| {
                InferError::Dimension("resident-linear xray end overflows".to_string())
            })?;
            let reference_slice = reference_hidden.data().get(start..end).ok_or_else(|| {
                InferError::Dimension(format!(
                    "xray reference layer {layer_index} outside capture {:?}",
                    reference_hidden.shape()
                ))
            })?;
            let resident_slice = resident_hidden.data().get(start..end).ok_or_else(|| {
                InferError::Dimension(format!(
                    "xray resident layer {layer_index} outside capture {:?}",
                    resident_hidden.shape()
                ))
            })?;
            let (max_abs, mean_abs) = diff_stats_same_len(reference_slice, resident_slice)?;
            let attention_kind = if layer_plan.is_full() {
                "full"
            } else {
                "linear"
            };
            layer_diffs.push(ResidentLinearXrayLayerDiff {
                layer_index,
                attention_kind: attention_kind.to_string(),
                max_abs,
                mean_abs,
            });
        }

        Ok(ResidentLinearXrayReport {
            input_token,
            reference_token,
            resident_token,
            final_max_abs,
            final_mean_abs,
            probe_layer_index: probe.as_ref().map(|probe| probe.layer_index),
            probe_normed_max_abs: probe.as_ref().map(|probe| probe.normed_max_abs),
            probe_normed_mean_abs: probe.as_ref().map(|probe| probe.normed_mean_abs),
            probe_attn_max_abs: probe.as_ref().map(|probe| probe.attn_max_abs),
            probe_attn_mean_abs: probe.as_ref().map(|probe| probe.attn_mean_abs),
            probe_attn_cpu_normed_max_abs: probe
                .as_ref()
                .map(|probe| probe.attn_cpu_normed_max_abs),
            probe_attn_cpu_normed_mean_abs: probe
                .as_ref()
                .map(|probe| probe.attn_cpu_normed_mean_abs),
            probe_init_state_conv_max_abs: probe
                .as_ref()
                .map(|probe| probe.init_state_conv_max_abs),
            probe_init_state_conv_mean_abs: probe
                .as_ref()
                .map(|probe| probe.init_state_conv_mean_abs),
            probe_init_state_ssm_max_abs: probe.as_ref().map(|probe| probe.init_state_ssm_max_abs),
            probe_init_state_ssm_mean_abs: probe
                .as_ref()
                .map(|probe| probe.init_state_ssm_mean_abs),
            probe_state_conv_max_abs: probe.as_ref().map(|probe| probe.state_conv_max_abs),
            probe_state_conv_mean_abs: probe.as_ref().map(|probe| probe.state_conv_mean_abs),
            probe_state_ssm_max_abs: probe.as_ref().map(|probe| probe.state_ssm_max_abs),
            probe_state_ssm_mean_abs: probe.as_ref().map(|probe| probe.state_ssm_mean_abs),
            probe_state_cpu_normed_conv_max_abs: probe
                .as_ref()
                .map(|probe| probe.state_cpu_normed_conv_max_abs),
            probe_state_cpu_normed_conv_mean_abs: probe
                .as_ref()
                .map(|probe| probe.state_cpu_normed_conv_mean_abs),
            probe_state_cpu_normed_ssm_max_abs: probe
                .as_ref()
                .map(|probe| probe.state_cpu_normed_ssm_max_abs),
            probe_state_cpu_normed_ssm_mean_abs: probe
                .as_ref()
                .map(|probe| probe.state_cpu_normed_ssm_mean_abs),
            layer_diffs,
        })
    }

    #[cfg(all(gpu_metal, feature = "devtools"))]
    fn resident_linear_first_layer_probe(
        &self,
        base_cache: &CausalDecoderCache,
        linear_metal: Vec<Option<crate::metal_backend::LinearAttentionMetalState>>,
        input_token: usize,
    ) -> Result<Option<ResidentLinearXrayProbe>> {
        let Some(layer_index) =
            (0..self.layers.len()).find(|index| !self.plan.layers[*index].is_full())
        else {
            return Ok(None);
        };
        if layer_index != 0 {
            return Ok(None);
        }
        let layer = &self.layers[layer_index];
        let AttentionBlock::Linear(attention) = &layer.attention else {
            return Ok(None);
        };
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(None);
        };

        let input = self.embed_scaled(&[input_token])?;
        let reference_normed = rms_norm(&input, &layer.input_norm, self.config.rms_eps)?;
        let reference_metal = self.copy_prefix_cache_linear_metal(&linear_metal)?;

        let mut reference_cache = base_cache.clone();
        self.restore_prefix_cache_linear_metal(&mut reference_cache, reference_metal)?;
        let reference_state_before = {
            let state = reference_cache.layers[layer_index]
                .linear
                .metal_state()
                .ok_or_else(|| {
                    InferError::Metal(
                        "xray linear: reference state missing before step".to_string(),
                    )
                })?;
            metal.snapshot_linear_attn_state(state)?
        };
        let reference_attn = attention.forward_cached_with_runtime(
            self.config.linear_attention_config()?,
            &reference_normed,
            &mut reference_cache.layers[layer_index].linear,
            self.forward_runtime(),
        )?;
        let reference_state_after = {
            let state = reference_cache.layers[layer_index]
                .linear
                .metal_state()
                .ok_or_else(|| {
                    InferError::Metal("xray linear: reference state missing after step".to_string())
                })?;
            metal.snapshot_linear_attn_state(state)?
        };

        let mut probe_cache = base_cache.clone();
        self.restore_prefix_cache_linear_metal(&mut probe_cache, linear_metal)?;
        if !self.setup_resident_full_decode(&mut probe_cache, 2, 0, false)? {
            return Ok(None);
        }

        let la_config = self.config.linear_attention_config()?;
        let la_spec = crate::metal_backend::LinearAttentionStepSpec {
            num_key_heads: la_config.num_key_heads,
            num_value_heads: la_config.num_value_heads,
            key_head_dim: la_config.key_head_dim,
            value_head_dim: la_config.value_head_dim,
            conv_kernel_dim: la_config.conv_kernel_dim,
            rms_eps: la_config.rms_eps,
            l2_qk_sigmoid_gate: false,
        };
        let key_dim = la_config.key_dim()?;
        let value_dim = la_config.value_dim()?;
        let conv_dim = key_dim
            .checked_mul(2)
            .and_then(|twice| twice.checked_add(value_dim))
            .ok_or_else(|| InferError::Shape("xray linear conv_dim overflows".to_string()))?;
        let res_dims = crate::metal_backend::LinearAttnResidentDims {
            in_dim: self.final_norm.len(),
            conv_dim,
            value_dim,
            key_dim,
        };
        let state = probe_cache.layers[layer_index]
            .linear
            .metal_state()
            .ok_or_else(|| {
                InferError::Metal("xray linear: Metal linear-attn state missing".to_string())
            })?
            .clone();
        let gpu_normed_state = metal.snapshot_linear_attn_state(&state)?;
        let cpu_normed_state = metal.snapshot_linear_attn_state(&state)?;
        let init_state_diff =
            metal.diff_linear_attn_states(&reference_state_before, &gpu_normed_state)?;

        let CausalDecoderCache { resident, .. } = &mut probe_cache;
        let arena = resident
            .as_mut()
            .ok_or_else(|| InferError::Metal("xray linear: resident arena missing".to_string()))?;
        let hidden = self.final_norm.len();
        arena.state.upload(&arena.hidden_a, input.as_row()?)?;
        let input_norm =
            metal.cached_buffer_from_f32(layer.input_norm.data(), "xray_linear_input_norm")?;
        let normed = arena
            .state
            .scratch()
            .lease(hidden, crate::decode_resident::GpuElement::F32)?;
        let attn_out = arena
            .state
            .scratch()
            .lease(hidden, crate::decode_resident::GpuElement::F32)?;
        let attn_cpu_normed_out = arena
            .state
            .scratch()
            .lease(hidden, crate::decode_resident::GpuElement::F32)?;

        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = super::new_resident_compute_encoder(command_buffer);
        metal.encode_rms_norm_rows(
            encoder,
            arena.hidden_a.buffer(),
            &input_norm,
            normed.tensor().buffer(),
            1,
            hidden,
            self.config.rms_eps,
        )?;
        encoder.end_encoding();
        crate::metal_backend::commit_and_wait(command_buffer)?;
        let resident_normed =
            crate::metal_backend::read_f32_buffer(normed.tensor().buffer(), hidden)?;

        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = super::new_resident_compute_encoder(command_buffer);
        let mut owned = Vec::new();
        metal.encode_linear_attn_resident(
            encoder,
            &mut owned,
            normed.tensor().buffer(),
            attn_out.tensor().buffer(),
            attention.resident_weights(),
            &gpu_normed_state,
            la_spec,
            res_dims,
        )?;
        encoder.end_encoding();
        crate::metal_backend::commit_and_wait(command_buffer)?;
        let resident_attn =
            crate::metal_backend::read_f32_buffer(attn_out.tensor().buffer(), hidden)?;
        let resident_state_after = metal.snapshot_linear_attn_state(&gpu_normed_state)?;

        arena
            .state
            .upload(normed.tensor(), reference_normed.as_row()?)?;
        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = super::new_resident_compute_encoder(command_buffer);
        let mut owned = Vec::new();
        metal.encode_linear_attn_resident(
            encoder,
            &mut owned,
            normed.tensor().buffer(),
            attn_cpu_normed_out.tensor().buffer(),
            attention.resident_weights(),
            &cpu_normed_state,
            la_spec,
            res_dims,
        )?;
        encoder.end_encoding();
        crate::metal_backend::commit_and_wait(command_buffer)?;
        let resident_attn_cpu_normed =
            crate::metal_backend::read_f32_buffer(attn_cpu_normed_out.tensor().buffer(), hidden)?;
        let resident_cpu_normed_state_after =
            metal.snapshot_linear_attn_state(&cpu_normed_state)?;

        let (normed_max_abs, normed_mean_abs) =
            diff_stats_same_len(reference_normed.data(), &resident_normed)?;
        let (attn_max_abs, attn_mean_abs) =
            diff_stats_same_len(reference_attn.data(), &resident_attn)?;
        let (attn_cpu_normed_max_abs, attn_cpu_normed_mean_abs) =
            diff_stats_same_len(reference_attn.data(), &resident_attn_cpu_normed)?;
        let state_diff =
            metal.diff_linear_attn_states(&reference_state_after, &resident_state_after)?;
        let state_cpu_normed_diff = metal
            .diff_linear_attn_states(&reference_state_after, &resident_cpu_normed_state_after)?;
        Ok(Some(ResidentLinearXrayProbe {
            layer_index,
            normed_max_abs,
            normed_mean_abs,
            attn_max_abs,
            attn_mean_abs,
            attn_cpu_normed_max_abs,
            attn_cpu_normed_mean_abs,
            init_state_conv_max_abs: init_state_diff.conv_max_abs,
            init_state_conv_mean_abs: init_state_diff.conv_mean_abs,
            init_state_ssm_max_abs: init_state_diff.ssm_max_abs,
            init_state_ssm_mean_abs: init_state_diff.ssm_mean_abs,
            state_conv_max_abs: state_diff.conv_max_abs,
            state_conv_mean_abs: state_diff.conv_mean_abs,
            state_ssm_max_abs: state_diff.ssm_max_abs,
            state_ssm_mean_abs: state_diff.ssm_mean_abs,
            state_cpu_normed_conv_max_abs: state_cpu_normed_diff.conv_max_abs,
            state_cpu_normed_conv_mean_abs: state_cpu_normed_diff.conv_mean_abs,
            state_cpu_normed_ssm_max_abs: state_cpu_normed_diff.ssm_max_abs,
            state_cpu_normed_ssm_mean_abs: state_cpu_normed_diff.ssm_mean_abs,
        }))
    }

    fn verify_mtp_drafts_batched(&self, verify: MtpVerify<'_>) -> Result<MtpVerifyResult> {
        let MtpVerify {
            cache,
            final_state,
            pending,
            generated,
            drafts,
            draft_distributions,
            primary,
            max_new_tokens,
            options,
            sampler,
            stats,
        } = verify;
        if drafts.is_empty() {
            return Ok(MtpVerifyResult {
                accepted_all: true,
                verify_token: primary,
                accepted_history: Vec::new(),
                bonus: None,
            });
        }

        // At T>0 the arena only exists in opt-in sampled mode: rollback through
        // resident captures then replaces the CPU snapshot and its replay. The
        // sequential path of the resident verify (arenas without batched verification)
        // captures nothing: the snapshot stays necessary as soon as a rollback is
        // possible (more than one token to verify).
        #[cfg(gpu_metal)]
        let batched_rollback = gpu_argmax_enabled()
            && self.supports_resident_full_decode()
            && cache
                .resident
                .as_ref()
                .is_some_and(|arena| self.resident_layer_batch_supported(arena));
        #[cfg(gpu_metal)]
        let capture_rollback = batched_rollback
            || (drafts.len() <= 1
                && gpu_argmax_enabled()
                && cache.resident.is_some()
                && self.supports_resident_full_decode());
        #[cfg(not(gpu_metal))]
        let (batched_rollback, capture_rollback) = (false, false);
        let mut snapshot = if capture_rollback {
            None
        } else {
            Some(self.snapshot_speculative_cache(cache)?)
        };
        // With resident rollback, the row of the last draft is verified too:
        // if everything is accepted, the bonus token is drawn from this row instead of a
        // full decode step (32-34 ms on the 27B). In greedy, it is the argmax
        // of the row, computed by the same row verifier as the other
        // targets. NOTE: the extra row can push the batch to the skinny path
        // (5 rows and more), exact except for near-ties (greedy-identity.md).
        let bonus_row = batched_rollback;
        let verified_drafts = if bonus_row {
            drafts.len()
        } else {
            drafts.len().saturating_sub(1)
        };
        let mut verify_tokens = Vec::with_capacity(verified_drafts + 1);
        verify_tokens.push(primary);
        verify_tokens.extend(drafts.iter().take(verified_drafts).copied());
        // Greedy policy of the request for this speculative verification and its
        // replays (rollback after a rejection), whatever the head type (`Skip` under
        // `SARAGOSSA_RUST_GPU_ARGMAX=0`); the prefill and the prefix extension,
        // outside this function, keep the AR selection.
        #[cfg(gpu_metal)]
        let _request_greedy =
            crate::metal_backend::install_request_greedy_scope(options.temperature <= f32::EPSILON);
        let (target_states, target_tokens, resident_captures, target_logits) =
            if options.temperature <= f32::EPSILON && gpu_argmax_enabled() {
                self.next_final_states_batched_with_tokens(
                    cache,
                    &verify_tokens,
                    true,
                    false,
                    capture_rollback,
                )?
            } else if capture_rollback {
                self.next_final_states_batched_with_tokens(
                    cache,
                    &verify_tokens,
                    false,
                    true,
                    capture_rollback,
                )?
            } else {
                (
                    self.next_final_states_batched(cache, &verify_tokens)?,
                    None,
                    None,
                    None,
                )
            };
        // Finalized logits of a target row: read back from the resident verify, otherwise
        // CPU lm_head on the state.
        let target_logits_row = |position: usize, state: &Tensor| -> Result<Tensor> {
            match target_logits.as_ref() {
                Some(logits) => {
                    self.finalize_logits(&Tensor::row(logits.row_slice(position)?.to_vec())?)
                }
                None => self.logits_from_final_state(state),
            }
        };
        let target_distribution_at =
            |position: usize, state: &Tensor| -> Result<TokenDistribution> {
                let row = target_logits_row(position, state)?;
                token_distribution_top_k_top_p(
                    row.as_row()?,
                    options.temperature,
                    options.top_p,
                    options.top_k,
                )
            };
        let dense = full_distribution(options);
        let target_tokens = if target_tokens.is_some() {
            target_tokens
        } else if options.temperature <= f32::EPSILON && gpu_argmax_enabled() {
            #[cfg(gpu_metal)]
            {
                if let (Some(metal), Some(arena)) = (
                    self.forward_runtime().metal_executor(),
                    cache.resident.as_ref(),
                ) {
                    metal.argmax_linear_biasless_rows_buffers(&target_states, &arena.lm_head)?
                } else {
                    None
                }
            }
            #[cfg(not(gpu_metal))]
            {
                None
            }
        } else {
            None
        };
        let mut verify_token = primary;
        let mut accepted_all = true;
        let mut accepted_history = Vec::new();

        for (position, draft) in drafts.into_iter().enumerate() {
            let target_state = Tensor::row(target_states.row_slice(position)?.to_vec())?;
            let (target, accepted_now) = if options.temperature > f32::EPSILON {
                let draft_distribution = draft_distributions
                    .get(position)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        InferError::Config(
                            "MTP sampling temp>0 without draft distribution".to_string(),
                        )
                    })?;
                let sample = match draft_distribution {
                    MtpDraftDistribution::Dense(draft_probs) => {
                        let row = target_logits_row(position, &target_state)?;
                        let target_probs = softmax(row.as_row()?, options.temperature);
                        lossless_speculative_sample_dense(
                            &target_probs,
                            draft_probs,
                            draft,
                            sampler,
                        )?
                    }
                    MtpDraftDistribution::Sparse(draft_distribution) => {
                        let target_distribution = target_distribution_at(position, &target_state)?;
                        lossless_speculative_sample(
                            &target_distribution,
                            draft_distribution,
                            draft,
                            sampler,
                        )?
                    }
                };
                (sample.token, sample.accepted)
            } else {
                let target = match target_tokens
                    .as_ref()
                    .and_then(|tokens| tokens.get(position))
                {
                    Some(token) => *token,
                    None => self.sample_token_from_state(&target_state, options, sampler)?,
                };
                (target, draft == target)
            };
            self.trace_mtp_verify_decision(position, draft, target, accepted_now, generated.len())?;
            stats.verifications += 1;
            stats.proposed += 1;
            stats.proposed_by_position[position] += 1;
            if accepted_now {
                stats.accepted += 1;
                stats.accepted_by_position[position] += 1;
            } else {
                stats.rejected += 1;
            }
            *final_state = target_state;
            if !accepted_now || options.stop_token_ids.contains(&target) {
                *pending = target;
            } else {
                accepted_history.push((final_state.clone(), draft));
                generated.push(draft);
                verify_token = draft;
                if generated.len() < max_new_tokens {
                    continue;
                }
            }

            accepted_all = false;
            if let Some(replay_len) = mtp_rollback_len(position, verify_tokens.len()) {
                stats.rollbacks += 1;
                match resident_captures.as_ref() {
                    #[cfg(gpu_metal)]
                    Some(captures) => {
                        self.restore_mtp_resident_progress(cache, captures, replay_len)?;
                    }
                    _ => self.restore_mtp_snapshot_replay(
                        cache,
                        &mut snapshot,
                        &verify_tokens,
                        replay_len,
                        final_state,
                    )?,
                }
            }
            break;
        }

        let bonus = if accepted_all && bonus_row {
            let position = verify_tokens.len().saturating_sub(1);
            let state = Tensor::row(target_states.row_slice(position)?.to_vec())?;
            let greedy_target = target_tokens
                .as_ref()
                .and_then(|tokens| tokens.get(position))
                .copied();
            let token = if options.temperature <= f32::EPSILON {
                match greedy_target {
                    Some(token) => token,
                    None => self.sample_token_from_state(&state, options, sampler)?,
                }
            } else if dense {
                let row = target_logits_row(position, &state)?;
                sample_from_dense_distribution(
                    &softmax(row.as_row()?, options.temperature),
                    sampler,
                )?
            } else {
                let distribution = target_distribution_at(position, &state)?;
                sample_from_token_distribution(&distribution, sampler)?
            };
            Some((token, state))
        } else {
            None
        };
        Ok(MtpVerifyResult {
            accepted_all,
            verify_token,
            accepted_history,
            bonus,
        })
    }

    #[cfg(feature = "devtools")]
    fn verify_dflash_drafts_batched(&self, verify: DFlashVerify<'_>) -> Result<MtpVerifyResult> {
        let DFlashVerify {
            draft,
            cache,
            projected_context,
            final_state,
            pending,
            generated,
            drafts,
            primary,
            max_new_tokens,
            options,
            sampler,
            stats,
        } = verify;
        if drafts.is_empty() {
            return Ok(MtpVerifyResult {
                accepted_all: true,
                verify_token: primary,
                accepted_history: Vec::new(),
                bonus: None,
            });
        }

        let snapshot = self.snapshot_speculative_cache(cache)?;
        let mut verify_tokens = Vec::with_capacity(drafts.len());
        verify_tokens.push(primary);
        verify_tokens.extend(drafts.iter().take(drafts.len().saturating_sub(1)).copied());
        // Greedy policy of the request for this speculative verification and its
        // replays (rollback after a rejection), whatever the head type (`Skip` under
        // `SARAGOSSA_RUST_GPU_ARGMAX=0`); the prefill and the prefix extension,
        // outside this function, keep the AR selection.
        #[cfg(gpu_metal)]
        let _request_greedy =
            crate::metal_backend::install_request_greedy_scope(options.temperature <= f32::EPSILON);
        let (target_states, target_hidden) = self.next_final_states_batched_with_layer_capture(
            cache,
            &verify_tokens,
            &draft.info.target_layer_ids,
        )?;
        let mut accepted_all = true;
        let mut verify_token = primary;
        let mut committed_len = 0usize;

        for (position, draft_token) in drafts.into_iter().enumerate() {
            let target_state = Tensor::row(target_states.row_slice(position)?.to_vec())?;
            let target = self.sample_token_from_state(&target_state, options, sampler)?;
            stats.verifications += 1;
            stats.proposed += 1;
            if let Some(slot) = stats.proposed_by_position.get_mut(position) {
                *slot += 1;
            }
            committed_len = position + 1;
            if draft_token == target {
                stats.accepted += 1;
                if let Some(slot) = stats.accepted_by_position.get_mut(position) {
                    *slot += 1;
                }
                *final_state = target_state;
                if options.stop_token_ids.contains(&draft_token) {
                    // Accepted stop token: excluded from the output like in AR and MTP;
                    // the next turn stops on this `pending`.
                    *pending = draft_token;
                    accepted_all = false;
                    break;
                }
                generated.push(draft_token);
                verify_token = draft_token;
                if generated.len() >= max_new_tokens {
                    accepted_all = false;
                    break;
                }
            } else {
                stats.rejected += 1;
                *pending = target;
                *final_state = target_state;
                accepted_all = false;
                break;
            }
        }

        if !accepted_all && committed_len < verify_tokens.len() {
            self.restore_speculative_cache(cache, snapshot)?;
            let replay_tokens = &verify_tokens[..committed_len];
            let (replay_states, replay_hidden) = self
                .next_final_states_batched_with_layer_capture(
                    cache,
                    replay_tokens,
                    &draft.info.target_layer_ids,
                )?;
            *final_state = Tensor::row(
                replay_states
                    .row_slice(committed_len.saturating_sub(1))?
                    .to_vec(),
            )?;
            self.append_dflash_projected_context(draft, projected_context, &replay_hidden)?;
        } else {
            let committed_hidden = take_tensor_rows(&target_hidden, committed_len)?;
            self.append_dflash_projected_context(draft, projected_context, &committed_hidden)?;
        }

        Ok(MtpVerifyResult {
            accepted_all,
            verify_token,
            accepted_history: Vec::new(),
            bonus: None,
        })
    }

    #[cfg(feature = "devtools")]
    fn dflash_draft_greedy_tokens(
        &self,
        draft: &DFlashDraft,
        projected_context: &Tensor,
        primary: usize,
        max_draft_tokens: usize,
        options: &GenerationOptions,
        sampler: &mut DeterministicSampler,
    ) -> Result<Vec<usize>> {
        let block_len = max_draft_tokens
            .checked_add(1)
            .ok_or_else(|| InferError::Shape("DFlash block_len overflows".to_string()))?;
        let mut noise_tokens = Vec::with_capacity(block_len);
        noise_tokens.push(primary);
        noise_tokens.resize(block_len, draft.info.mask_token_id);
        let noise_embedding = self.embed_scaled(&noise_tokens)?;
        let draft_states = draft.forward_projected_context(
            &noise_embedding,
            projected_context,
            self.forward_runtime(),
        )?;
        let (rows, hidden) = draft_states.as_matrix()?;
        if rows != block_len || hidden != self.final_norm.len() {
            return Err(InferError::Dimension(format!(
                "DFlash states {:?}, expected [{block_len},{}]",
                draft_states.shape(),
                self.final_norm.len()
            )));
        }
        let mut tokens = Vec::with_capacity(max_draft_tokens);
        // DFlash-MLX reads `draft_hidden[:, 1:, :]`: the first rank carries
        // `staged_first`, the proposals start on the mask ranks.
        if let Some(selector) = draft.selector.as_ref() {
            // DFlash 2: top-k of the logits per position, then walk from the anchor.
            let mut candidates = Vec::with_capacity(rows - 1);
            for row in 1..rows {
                let state = Tensor::row(draft_states.row_slice(row)?.to_vec())?;
                let logits = self.logits_from_linear_state(&state, &self.lm_head)?;
                candidates.push(selector.top_candidates(logits.as_row()?));
            }
            let block = Tensor::from_vec(
                vec![rows - 1, hidden],
                draft_states.data()[hidden..].to_vec(),
            )?;
            return selector.select(&block, &candidates, primary, self.forward_runtime());
        }
        for row in 1..rows {
            let state = Tensor::row(draft_states.row_slice(row)?.to_vec())?;
            tokens.push(self.sample_token_from_state(&state, options, sampler)?);
        }
        Ok(tokens)
    }

    #[cfg(feature = "devtools")]
    fn append_dflash_projected_context(
        &self,
        draft: &DFlashDraft,
        projected_context: &mut Tensor,
        target_hidden: &Tensor,
    ) -> Result<()> {
        let projected = draft.project_target_hidden(target_hidden, self.forward_runtime())?;
        *projected_context = append_tensor_rows(projected_context, &projected)?;
        Ok(())
    }

    #[cfg(feature = "devtools")]
    pub(in crate::decoder) fn validate_dflash_draft(&self, draft: &DFlashDraft) -> Result<()> {
        let hidden = self.final_norm.len();
        if draft.info.hidden_size != hidden {
            return Err(InferError::Dimension(format!(
                "DFlash hidden={} incompatible with trunk hidden={hidden}",
                draft.info.hidden_size
            )));
        }
        validate_capture_layer_ids(&draft.info.target_layer_ids, self.layers.len())
    }

    #[cfg(feature = "devtools")]
    pub(in crate::decoder) fn prefill_cache_state_with_layer_capture(
        &self,
        prompt: &[usize],
        draft: &DFlashDraft,
    ) -> Result<(CausalDecoderCache, Tensor, Tensor)> {
        let layer_ids = &draft.info.target_layer_ids;
        let snapshot =
            self.snapshot_request_dflash(prompt, SnapshotMode::DflashReference, Some(draft))?;
        if let Some(state) = self.snapshot_load(&snapshot) {
            if let Some(captures) = state.captures {
                if captures.layer_ids == *layer_ids && captures.from == 0 {
                    return Ok((
                        state.cache,
                        state.final_state,
                        Arc::unwrap_or_clone(captures.hidden),
                    ));
                }
            }
        }
        let (cache, final_states, captures) =
            self.prefill_cache_state_with_layer_capture_all(prompt, layer_ids, usize::MAX, false)?;
        let final_state = Tensor::row(final_states.last_row()?.to_vec())?;
        self.snapshot_save(&snapshot, &cache, &final_state, None, Some(&captures));
        Ok((cache, final_state, Arc::unwrap_or_clone(captures.hidden)))
    }

    /// Like [`Self::prefill_cache_state_with_layer_capture`], but also returns the
    /// normed final states of all positions (`[seq, hidden]`) when
    /// `all_rows` is true, needed to seed the committed MTP history next
    /// to the DFlash captures; otherwise the resident prefill only returns the
    /// last one (the CPU fallback always returns all the rows).
    /// The captures return `(from, hidden)`: `keep_rows` bounds their resident
    /// tail. The CPU fallback of the full prefill ignores this bound and still returns
    /// all the rows with `from = 0`; the caller truncates afterwards.
    #[cfg(feature = "devtools")]
    pub(super) fn prefill_cache_state_with_layer_capture_all(
        &self,
        prompt: &[usize],
        layer_ids: &[usize],
        keep_rows: usize,
        all_rows: bool,
    ) -> Result<(CausalDecoderCache, Tensor, PrefixCaptures)> {
        if prompt.is_empty() {
            return Err(InferError::Dimension("empty prompt token".to_string()));
        }
        validate_capture_layer_ids(layer_ids, self.layers.len())?;
        // Fast path: the fused resident prefill copies the outputs of the target
        // layers during encoding (3 s against ~21 s per-op on 732 tokens). Same
        // prefill as the CLI's AR and MTP, hence the same greedy trajectory.
        #[cfg(gpu_metal)]
        if let Some((cache, final_hidden, captures)) = self
            .prefill_resident_cache_hidden_and_captures(
                prompt,
                layer_ids,
                keep_rows,
                // Without an MTP history to seed, only the state of the last position
                // is used: reading back the `seq` rows cost 3 x 5.4 GB at 256k.
                !all_rows,
                crate::runtime_flags::prefill_resident_chunk_tokens(),
            )?
        {
            let target_hidden = captures.ok_or_else(|| {
                InferError::Config("resident prefill without layer captures".to_string())
            })?;
            let final_hidden = final_hidden.into_tensor(self.final_norm.data().len())?;
            let final_states = rms_norm(&final_hidden, &self.final_norm, self.config.rms_eps)?;
            return Ok((cache, final_states, target_hidden));
        }
        #[cfg(not(gpu_metal))]
        let _ = (keep_rows, all_rows);
        // Cold per-op fallback: its K/V is allocated here, outside the resident prefill.
        self.ensure_cold_prefill_kv_fits(prompt.len())?;
        let runtime = self.forward_runtime();
        let mut cache = self.empty_cache();
        let mut hidden = self.embed_scaled(prompt)?;
        let (seq, hidden_dim) = hidden.as_matrix()?;
        let mut captures = vec![None; layer_ids.len()];
        for (layer_index, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward_prefill(
                &self.config,
                &hidden,
                &mut cache.layers[layer_index],
                0,
                runtime,
            )?;
            capture_layer_output(layer_ids, layer_index, &hidden, &mut captures);
        }
        cache.position = prompt.len();
        let final_states = rms_norm(&hidden, &self.final_norm, self.config.rms_eps)?;
        let target_hidden = concat_layer_captures(captures, seq, hidden_dim)?;
        Ok((
            cache,
            final_states,
            PrefixCaptures {
                layer_ids: layer_ids.to_vec(),
                from: 0,
                hidden: target_hidden.into(),
            },
        ))
    }

    #[cfg(feature = "devtools")]
    fn next_final_state_with_layer_capture(
        &self,
        cache: &mut CausalDecoderCache,
        token_id: usize,
        layer_ids: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let (states, target_hidden) =
            self.next_final_states_batched_with_layer_capture(cache, &[token_id], layer_ids)?;
        Ok((Tensor::row(states.row_slice(0)?.to_vec())?, target_hidden))
    }

    #[cfg(feature = "devtools")]
    fn next_final_states_batched_with_layer_capture(
        &self,
        cache: &mut CausalDecoderCache,
        token_ids: &[usize],
        layer_ids: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        if token_ids.is_empty() {
            return Err(InferError::Dimension(
                "hidden capture batch is empty".to_string(),
            ));
        }
        validate_capture_layer_ids(layer_ids, self.layers.len())?;
        if cache.layers.len() != self.layers.len() {
            return Err(InferError::Dimension(format!(
                "cache layers={} incompatible with decoder layers={}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        #[cfg(gpu_metal)]
        if let Some(output) = self.next_final_states_resident_verify(
            cache,
            token_ids,
            ResidentVerifyHead::Skip,
            false,
            Some(layer_ids),
            None,
        )? {
            if let Some(target_hidden) = output.target_hidden {
                return Ok((output.states, target_hidden));
            }
        }
        let position_offset = cache.current_pos()?;
        let runtime = self.forward_runtime();
        let mut hidden = self.embed_scaled(token_ids)?;
        let (seq, hidden_dim) = hidden.as_matrix()?;
        let mut captures = vec![None; layer_ids.len()];
        for (layer_index, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward_prefill(
                &self.config,
                &hidden,
                &mut cache.layers[layer_index],
                position_offset,
                runtime,
            )?;
            capture_layer_output(layer_ids, layer_index, &hidden, &mut captures);
        }
        cache.position += token_ids.len();
        let final_states = rms_norm(&hidden, &self.final_norm, self.config.rms_eps)?;
        let target_hidden = concat_layer_captures(captures, seq, hidden_dim)?;
        Ok((final_states, target_hidden))
    }

    fn mtp_forward_greedy_with_hidden(
        &self,
        hidden: &Tensor,
        next_id: usize,
        position: usize,
        mtp_cache: &mut LayerKvCache,
        options: &GenerationOptions,
        sampler: &mut DeterministicSampler,
    ) -> Result<(usize, Tensor)> {
        let post = self.mtp_forward_post_hidden(hidden, next_id, position, mtp_cache)?;
        self.trace_mtp_boundary(hidden, &post, next_id, position)?;
        let token = self.sample_mtp_token_from_state(&post, options, sampler)?;
        Ok((token, post))
    }

    #[cfg(feature = "devtools")]
    fn trace_mtp_boundary(
        &self,
        input_hidden: &Tensor,
        draft_hidden: &Tensor,
        input_token: usize,
        position: usize,
    ) -> Result<()> {
        let Some(path) = crate::runtime_flags::env_var_os("SARAGOSSA_RUST_MTP_TRACE") else {
            return Ok(());
        };
        let limit = crate::runtime_flags::env_var("SARAGOSSA_RUST_MTP_TRACE_LIMIT")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(4);
        if position >= limit {
            return Ok(());
        }
        let input_row = input_hidden.as_row()?;
        let draft_row = draft_hidden.as_row()?;
        let target_logits = self.logits_from_linear_state(draft_hidden, &self.lm_head)?;
        let draft_logits = self.logits_from_mtp_draft_state(draft_hidden)?;
        let target_top = top_logits(target_logits.as_row()?, 8);
        let draft_top = top_logits(draft_logits.as_row()?, 8);
        let line = format!(
            "{{\"position\":{position},\"input_token\":{input_token},\
             \"has_draft_lm_head\":{},\"input_hidden_l2\":{},\
             \"draft_hidden_l2\":{},\"input_hidden_first8\":{},\
             \"draft_hidden_first8\":{},\"target_lm_head_top8\":{},\
             \"draft_lm_head_top8\":{}}}\n",
            self.mtp_draft_lm_head.is_some(),
            l2_norm(input_row),
            l2_norm(draft_row),
            json_f32_prefix(input_row, 8),
            json_f32_prefix(draft_row, 8),
            json_top_logits(&target_top),
            json_top_logits(&draft_top)
        );
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(std::path::PathBuf::from(path))
            .map_err(|source| InferError::Config(format!("MTP trace open: {source}")))?;
        file.write_all(line.as_bytes())
            .map_err(|source| InferError::Config(format!("MTP trace write: {source}")))
    }

    #[cfg(not(feature = "devtools"))]
    fn trace_mtp_boundary(
        &self,
        _input_hidden: &Tensor,
        _draft_hidden: &Tensor,
        _input_token: usize,
        _position: usize,
    ) -> Result<()> {
        Ok(())
    }

    #[cfg(feature = "devtools")]
    fn trace_mtp_verify_decision(
        &self,
        position: usize,
        draft: usize,
        target: usize,
        accepted: bool,
        generated_len_before: usize,
    ) -> Result<()> {
        let Some(path) = crate::runtime_flags::env_var_os("SARAGOSSA_RUST_MTP_VERIFY_TRACE") else {
            return Ok(());
        };
        let line = format!(
            "{{\"position\":{position},\"draft\":{draft},\"target\":{target},\
             \"accepted\":{accepted},\"generated_len_before\":{generated_len_before}}}\n"
        );
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(std::path::PathBuf::from(path))
            .map_err(|source| InferError::Config(format!("MTP verify trace open: {source}")))?;
        file.write_all(line.as_bytes())
            .map_err(|source| InferError::Config(format!("MTP verify trace write: {source}")))
    }

    #[cfg(not(feature = "devtools"))]
    fn trace_mtp_verify_decision(
        &self,
        _position: usize,
        _draft: usize,
        _target: usize,
        _accepted: bool,
        _generated_len_before: usize,
    ) -> Result<()> {
        Ok(())
    }

    fn mtp_forward_post_hidden(
        &self,
        hidden: &Tensor,
        next_id: usize,
        position: usize,
        mtp_cache: &mut LayerKvCache,
    ) -> Result<Tensor> {
        let head = self
            .mtp
            .as_ref()
            .ok_or_else(|| InferError::Config("MTP forward without loaded head".to_string()))?;
        self.mtp_head_forward(
            head,
            hidden,
            next_id,
            position,
            mtp_cache,
            self.forward_runtime(),
        )
    }

    /// Forward of an MTP head under a given runtime: the oracles force the
    /// CPU and compare heads loaded differently from `self.mtp`.
    pub(super) fn mtp_head_forward(
        &self,
        head: &MtpHead,
        hidden: &Tensor,
        next_id: usize,
        position: usize,
        mtp_cache: &mut LayerKvCache,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        self.mtp_head_forward_parts(head, hidden, next_id, position, mtp_cache, runtime)
            .map(|(post, _)| post)
    }

    /// [`Self::mtp_head_forward`] with the MLP input, from which the oracles take
    /// the MoE router gap.
    pub(super) fn mtp_head_forward_parts(
        &self,
        head: &MtpHead,
        hidden: &Tensor,
        next_id: usize,
        position: usize,
        mtp_cache: &mut LayerKvCache,
        runtime: ForwardRuntime<'_>,
    ) -> Result<(Tensor, Tensor)> {
        let embedding = self.embed_scaled(&[next_id])?;
        let embedding = rms_norm(&embedding, &head.pre_fc_norm_embedding, self.config.rms_eps)?;
        let hidden = rms_norm(hidden, &head.pre_fc_norm_hidden, self.config.rms_eps)?;
        let x = concat_row_pair(&embedding, &hidden)?;
        let x = head.fc.forward_with_runtime(&x, runtime)?;

        let residual = x.clone();
        let normed = rms_norm(&x, &head.layer.input_norm, self.config.rms_eps)?;
        let context = full_attention_context_cached(
            &self.config,
            &normed,
            mtp_cache,
            position,
            &head.layer.attention,
            runtime,
        )?;
        let attn = head
            .layer
            .attention
            .o_proj
            .forward_with_runtime(&context, runtime)?;
        let h = residual.add(&attn)?;

        let residual = h.clone();
        let mlp_input = rms_norm(&h, &head.layer.post_attention_norm, self.config.rms_eps)?;
        let mlp = head.layer.mlp.forward_with_runtime(&mlp_input, runtime)?;
        let h = residual.add(&mlp)?;
        Ok((rms_norm(&h, &head.norm, self.config.rms_eps)?, mlp_input))
    }

    fn ensure_speculative_cache_snapshot_supported(&self) -> Result<()> {
        let _ = self;
        Ok(())
    }

    /// Pre-fills the K/V cache and returns the logits of the last prompt token.
    ///
    /// # Errors
    ///
    /// Returns an error if the prompt is empty or if a forward pass fails.
    pub fn prefill_cache(&self, prompt: &[usize]) -> Result<(CausalDecoderCache, Tensor)> {
        let (cache, final_state) = self.prefill_cache_state(prompt)?;
        let logits = self.logits_from_final_state(&final_state)?;
        Ok((cache, logits))
    }

    /// Captures the Gemma 4 MoE prefill into a new directory (feature `devtools`).
    ///
    /// Uses the attached runtime: CPU f32, or Metal per-op with
    /// `SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4=0`, without prefix cache or
    /// disk snapshot. No weight or token is downloaded.
    ///
    /// # Errors
    ///
    /// Rejects a non-Gemma 4 MoE model, a fused resident prefill, an
    /// incomplete capture or an already existing directory.
    #[cfg(feature = "devtools")]
    pub fn dump_gemma4_layers(&self, prompt: &[usize], directory: &Path) -> Result<Tensor> {
        if prompt.is_empty() || !self.config.is_gemma4 || !self.config.parallel_moe {
            return Err(InferError::Config(
                "dump reserved for a non-empty Gemma 4 MoE prompt".into(),
            ));
        }
        #[cfg(gpu_metal)]
        if self.forward_runtime().metal_executor().is_some()
            && crate::runtime_flags::prefill_resident_gemma4_enabled()
        {
            return Err(InferError::Config("dump: disable SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4 (fused path not instrumented)".into()));
        }
        let backend = "cpu-f32";
        #[cfg(gpu_metal)]
        let backend = if self.forward_runtime().metal_executor().is_some() {
            "metal-per-op"
        } else {
            backend
        };
        #[cfg(gpu_metal)]
        let _scratch_buffer_scope = self.scratch_buffer_scope();
        let capture = crate::devtools::layer_dump::Capture::start(
            directory,
            prompt,
            self.layers.len(),
            backend,
        )?;
        let (_, final_state) = self.prefill_cache_state_uncached_inner(prompt)?;
        crate::devtools::layer_dump::record("final_norm", &final_state)?;
        let logits = self.logits_from_final_state(&final_state)?;
        crate::devtools::layer_dump::record("logits", &logits)?;
        capture.finish()?;
        Ok(logits)
    }

    /// Prefills the cache without consulting or feeding the prefix cache.
    ///
    /// # Errors
    ///
    /// Returns an error if the prompt is empty or if a forward pass fails.
    pub fn prefill_cache_uncached(&self, prompt: &[usize]) -> Result<(CausalDecoderCache, Tensor)> {
        let (cache, final_state) = self.prefill_cache_state_uncached(prompt)?;
        let logits = self.logits_from_final_state(&final_state)?;
        Ok((cache, logits))
    }

    /// Pre-fills a prompt without consulting the decoder's internal cache.
    ///
    /// # Errors
    ///
    /// Returns an error if the prompt is empty or if the forward fails.
    pub fn prefill_prompt_state_uncached(
        &self,
        prompt: &[usize],
    ) -> Result<CausalDecoderPromptState> {
        let (cache, final_state) = self.prefill_cache_state_uncached(prompt)?;
        Ok(CausalDecoderPromptState::new(cache, final_state))
    }

    /// Computes a fresh state without reading or publishing any snapshots.
    /// Use after an explicit prefix miss, then publish the desired boundary
    /// with [`Self::persist_prompt`] before extending into private tokens.
    ///
    /// # Errors
    /// Returns an error if the prompt is empty or the forward pass fails.
    pub fn prefill_prompt_state_cold(&self, prompt: &[usize]) -> Result<CausalDecoderPromptState> {
        #[cfg(gpu_metal)]
        let _gpu_alloc_trace = self.trace_gpu_alloc_scope("prefill");
        #[cfg(gpu_metal)]
        let _scratch_buffer_scope = self.scratch_buffer_scope();
        let (cache, final_state) = self.prefill_cache_state_uncached_inner(prompt)?;
        Ok(CausalDecoderPromptState::new(cache, final_state))
    }

    /// Extends a prompt state with a tokenized suffix.
    ///
    /// # Errors
    ///
    /// Returns an error if the state or the suffix forward fails.
    pub fn extend_prompt_state(
        &self,
        state: &mut CausalDecoderPromptState,
        suffix: &[usize],
    ) -> Result<()> {
        if suffix.is_empty() {
            return Ok(());
        }
        self.ensure_prompt_within_prefill_cap(state.cache.position + suffix.len())?;
        #[cfg(gpu_metal)]
        let _scratch_buffer_scope = self.scratch_buffer_scope();
        let (final_states, _) =
            self.forward_suffix_batched(&mut state.cache, suffix, None, usize::MAX, false)?;
        state.final_state = Tensor::row(final_states.last_row()?.to_vec())?;
        Ok(())
    }

    /// Layers of the resident prefill to extend a prefix up to `seq`
    /// tokens, if the model and the backend allow it.
    #[cfg(gpu_metal)]
    #[allow(clippy::type_complexity)]
    fn resident_extend_layers(
        &self,
        seq: usize,
    ) -> Option<(
        &crate::MetalExecutor,
        crate::metal_backend::PrefillAttentionSpec,
        Vec<crate::metal_backend::PrefillMoeLayer<'_>>,
    )> {
        if !prefill_resident_enabled() || self.config.is_gemma4 {
            return None;
        }
        // `resident_metal` like the cold prefill: flint has no per-op Metal
        // runtime, but its resident prefill extends a prefix.
        let metal = self.resident_metal()?;
        let spec = self.resident_prefill_spec(seq, self.final_norm.data().len())?;
        let layers = self
            .layers
            .iter()
            .map(|layer| layer.prefill_moe_layer(&self.config, spec))
            .collect::<Option<Vec<_>>>()?;
        metal
            .prefill_resident_extend_supported(&layers)
            .then_some((metal, spec, layers))
    }

    /// True if extending a prefix up to `seq` tokens goes through the resident
    /// prefill, whose per-token cost is that of a cold prefill: any
    /// cache hit is then worthwhile.
    pub fn prefix_extend_as_cheap_as_cold(&self, seq: usize) -> bool {
        #[cfg(gpu_metal)]
        {
            self.resident_extend_layers(seq).is_some()
        }
        #[cfg(not(gpu_metal))]
        {
            let _ = seq;
            false
        }
    }

    /// Extends `cache` with `suffix` through the chunked resident prefill: the prefix's
    /// CPU KV is copied to the GPU, the GPU linear state advances in
    /// place. Returns the unnormed final hidden of each position of the suffix (of
    /// the last one only with `last_row_only`) and the captures of
    /// `capture_layer_ids` (`[kept, n * hidden]`, at most `keep_rows` rows)
    /// with their absolute start position. `None`:
    /// preconditions not met, cache intact (fall back to the row extension).
    ///
    /// # Errors
    ///
    /// Returns an error if the resident forward fails; the linear state may have
    /// advanced, so there is no fallback.
    #[cfg(gpu_metal)]
    fn extend_cache_metal_resident(
        &self,
        cache: &mut CausalDecoderCache,
        suffix: &[usize],
        capture_layer_ids: &[usize],
        keep_rows: usize,
        last_row_only: bool,
    ) -> Result<Option<(Tensor, Option<PrefixCaptures>)>> {
        if cache.vision_positions.is_some() {
            return Ok(None);
        }
        let start = cache.position;
        // The threshold arbitrates between the resident prefill and the row extension,
        // which flint lacks: its fallback is the CPU forward (~0.6 s per token).
        let resident_only = self.config.metal_unsupported_reason().is_some();
        let min_tokens = if resident_only {
            1
        } else {
            crate::runtime_flags::prefix_extend_resident_min_tokens()
        };
        if start == 0 || suffix.len() < min_tokens {
            return Ok(None);
        }
        self.ensure_prompt_within_prefill_cap(start + suffix.len())?;
        // The fallbacks below warn once for flint, whose
        // extension then falls back to the CPU forward.
        // A KV already mounted on the GPU (resident decode) would become stale.
        if cache.resident.is_some() || cache.layers.iter().any(|layer| layer.full.is_some()) {
            return self.resident_prefill_ineligible("K/V already mounted on the GPU");
        }
        let Some((metal, spec, layers)) = self.resident_extend_layers(start + suffix.len()) else {
            return self.resident_prefill_ineligible("resident extension outside the contract");
        };
        let mut prefix_layers = Vec::with_capacity(layers.len());
        for (layer_cache, layer) in cache.layers.iter().zip(&layers) {
            prefix_layers.push(match layer.attention {
                crate::metal_backend::PrefillAttentionLayer::Full { .. } => {
                    if layer_cache.len() != start {
                        return self.resident_prefill_ineligible("prefix K/V incomplete");
                    }
                    crate::metal_backend::PrefillResidentPrefixLayer::Full {
                        key: layer_cache.keys.segments(),
                        value: layer_cache.values.segments(),
                        base: layer_cache.base_rows(),
                        in_place: layer_cache
                            .keys
                            .sole_shared_buffer()
                            .zip(layer_cache.values.sole_shared_buffer())
                            .map(|(key, value)| [key, value]),
                    }
                }
                crate::metal_backend::PrefillAttentionLayer::Linear { .. } => {
                    let Some(linear) = layer_cache.linear.metal_state() else {
                        return Ok(None);
                    };
                    crate::metal_backend::PrefillResidentPrefixLayer::Linear { state: linear }
                }
            });
        }
        let hidden = self.prefill_hidden(suffix)?;
        let prefix = crate::metal_backend::PrefillResidentPrefix {
            rows: start,
            layers: prefix_layers,
            copy_guard: self
                .memory_guard
                .as_ref()
                .filter(|_| PrefixDiskSession::sharing()),
        };
        let (final_hidden, layer_states, captures) = metal.qwen_moe_prefill_resident_from(
            self.prefill_input(suffix, hidden.as_ref()),
            &layers,
            spec,
            self.config.max_position_embeddings,
            capture_layer_ids,
            keep_rows,
            crate::runtime_flags::prefill_resident_chunk_tokens(),
            Some(&prefix),
            last_row_only,
        )?;

        let captures = captures
            .map(|captures| PrefixCaptures::new(capture_layer_ids, captures.from, captures.hidden));
        drop(prefix);
        for ((layer_cache, layer), layer_state) in
            cache.layers.iter_mut().zip(&layers).zip(layer_states)
        {
            // The linear state advanced in place in the cache buffer.
            if let crate::metal_backend::PrefillResidentLayerCache::Full {
                key,
                value,
                kv_dim,
                placement,
                base,
            } = layer_state
            {
                let layer_spec = layer.attention_spec;
                let layout = AttentionLayout {
                    num_attention_heads: layer_spec.q_heads,
                    num_key_value_heads: layer_spec.kv_heads,
                    head_dim: layer_spec.head_dim,
                    rope_dims: layer_spec.rope_dims,
                    attn_scalar: layer_spec.attn_scalar,
                    sliding_window: layer_spec.window,
                };
                if placement.replaces_segments() {
                    // Whole view of the entire K/V (prefix copied into a
                    // new buffer, or extended in place in its own): it
                    // replaces the segments, the snapshots keep theirs.
                    layer_cache.replace_prefill(
                        key,
                        value,
                        kv_dim,
                        (start + suffix.len(), base),
                        &layout,
                    )?;
                } else {
                    layer_cache.append_prefill(key, value, kv_dim, base, &layout)?;
                }
            }
        }
        cache.position = start + suffix.len();
        Ok(Some((
            final_hidden.into_tensor(self.final_norm.data().len())?,
            captures,
        )))
    }

    /// Captures the Metal states attached to a prompt state.
    ///
    /// # Errors
    ///
    /// Returns an error if the GPU copy of the snapshot fails.
    pub fn snapshot_prompt_state_metal(
        &self,
        state: &CausalDecoderPromptState,
    ) -> Result<CausalDecoderPromptMetalSnapshot> {
        #[cfg(gpu_metal)]
        {
            Ok(CausalDecoderPromptMetalSnapshot {
                linear: self.snapshot_prefix_cache_linear_metal(&state.cache)?,
            })
        }
        #[cfg(not(gpu_metal))]
        {
            let _ = (self, state);
            Ok(CausalDecoderPromptMetalSnapshot::default())
        }
    }

    /// Copies a Metal snapshot to restore it without aliasing the cache entry.
    ///
    /// # Errors
    ///
    /// Returns an error if the GPU copy of the snapshot fails.
    pub fn copy_prompt_state_metal_snapshot(
        &self,
        snapshot: &CausalDecoderPromptMetalSnapshot,
    ) -> Result<CausalDecoderPromptMetalSnapshot> {
        #[cfg(gpu_metal)]
        {
            Ok(CausalDecoderPromptMetalSnapshot {
                linear: self.copy_prefix_cache_linear_metal(&snapshot.linear)?,
            })
        }
        #[cfg(not(gpu_metal))]
        {
            let _ = (self, snapshot);
            Ok(CausalDecoderPromptMetalSnapshot::default())
        }
    }

    /// Restores the Metal states into a cloned prompt state.
    ///
    /// # Errors
    ///
    /// Returns an error if the layer count differs or if the blit fails.
    pub fn restore_prompt_state_metal(
        &self,
        state: &mut CausalDecoderPromptState,
        snapshot: CausalDecoderPromptMetalSnapshot,
    ) -> Result<()> {
        #[cfg(gpu_metal)]
        {
            self.restore_prefix_cache_linear_metal(&mut state.cache, snapshot.linear)
        }
        #[cfg(not(gpu_metal))]
        {
            let _ = (self, state, snapshot);
            Ok(())
        }
    }

    pub(super) fn prefill_cache_state(
        &self,
        prompt: &[usize],
    ) -> Result<(CausalDecoderCache, Tensor)> {
        self.prefill_cache_state_reused(prompt)
            .map(|(cache, final_state, _)| (cache, final_state))
    }

    /// Like [`Self::prefill_cache_state`], with the number of prompt tokens
    /// taken from the prefix cache.
    pub(super) fn prefill_cache_state_reused(
        &self,
        prompt: &[usize],
    ) -> Result<(CausalDecoderCache, Tensor, usize)> {
        self.prefill_cache_state_snapshot_mode(prompt, SnapshotMode::Ar)
    }

    /// Returns the authorized split after checking the model's length ceiling.
    /// Check the allocation budget separately, once RAM reuse is known.
    ///
    /// # Errors
    /// Rejects requests above the model ceiling.
    pub fn shared_prefill_split(&self, prompt: &[usize]) -> Result<Option<usize>> {
        let split = PrefixDiskSession::split(prompt);
        if split.is_some() {
            self.ensure_prompt_within_prefill_cap(prompt.len())?;
        }
        Ok(split)
    }

    /// Checks the new K/V rows before extending a RAM hit or loading a split
    /// prompt. The process footprint already includes the resident rows. Each
    /// resident Metal extension checks the live K/V cost, including extensions
    /// of serve's session blocks. `KvRows::sole_shared_buffer` requires one view
    /// from offset zero. `prefix_kv_in_place` verifies the buffers and claims
    /// their spare capacity before `extension_kv_bytes` counts the new rows.
    ///
    /// # Errors
    /// Rejects an allocation above the remaining memory budget.
    pub fn ensure_prefill_kv_fits(&self, total: usize, resident: usize) -> Result<()> {
        if total > resident {
            self.ensure_cold_prefill_kv_fits(total - resident)?;
        }
        Ok(())
    }

    fn prefill_cache_state_snapshot_mode(
        &self,
        prompt: &[usize],
        mode: SnapshotMode,
    ) -> Result<(CausalDecoderCache, Tensor, usize)> {
        // NOTE: the ceiling comes before any GPU computation, including the prefill of
        // the aligned anchor and the extension of a prefix cache entry.
        self.ensure_prompt_within_prefill_cap(prompt.len())?;
        if let Some(boundary) = self.shared_prefill_split(prompt)? {
            if prefix_cache_enabled() {
                if let Some(((cache, last), reused)) =
                    self.prefix_cache_get(prompt, RamProbe::Beyond { boundary })?
                {
                    return Ok((cache, last, reused));
                }
            }
            let (cache, final_state, reused) = self.prefill_snapshot_target(
                &prompt[..boundary],
                mode,
                RamProbe::Boundary {
                    total: prompt.len(),
                },
            )?;
            let mut state = CausalDecoderPromptState::new(cache, final_state);
            self.extend_prompt_state(&mut state, &prompt[boundary..])?;
            let pair = (state.cache, state.final_state);
            if prefix_cache_enabled() {
                self.prefix_cache_put_with(prompt, &pair, None, None, false)?;
            }
            return Ok((pair.0, pair.1, reused));
        }
        self.prefill_snapshot_target(prompt, mode, RamProbe::Ordinary)
    }

    fn prefill_snapshot_target(
        &self,
        prompt: &[usize],
        mode: SnapshotMode,
        probe: RamProbe,
    ) -> Result<(CausalDecoderCache, Tensor, usize)> {
        let snapshot = self.snapshot_request(prompt, mode)?;
        let ram_first = super::persistent_prefix_enabled() && prefix_cache_enabled();
        if ram_first {
            if let Some(((cache, final_state), reused)) = self.prefix_cache_get(prompt, probe)? {
                self.snapshot_save(&snapshot, &cache, &final_state, None, None);
                return Ok((cache, final_state, reused));
            }
        }
        probe.miss(self)?;
        if let Some(state) = self.snapshot_load(&snapshot) {
            let pair = (state.cache, state.final_state);
            if super::persistent_prefix_enabled() && prefix_cache_enabled() {
                self.prefix_cache_put(prompt, &pair, None, None)?;
            }
            return Ok((pair.0, pair.1, prompt.len()));
        }
        #[cfg(gpu_metal)]
        let _gpu_alloc_trace = self.trace_gpu_alloc_scope("prefill");
        #[cfg(gpu_metal)]
        let _scratch_buffer_scope = self.scratch_buffer_scope();
        if prompt.is_empty() {
            return Err(InferError::Dimension("empty prompt token".to_string()));
        }
        // Only ordinary file snapshots take precedence over RAM. A persistent
        // miss has already admitted the full target and populated no entry.
        if !ram_first && prefix_cache_enabled() {
            if let Some(((cache, final_state), reused)) = self.prefix_cache_get(prompt, probe)? {
                self.snapshot_save(&snapshot, &cache, &final_state, None, None);
                return Ok((cache, final_state, reused));
            }
        }
        let anchor = prefix_cache_enabled()
            .then(|| self.prefix_anchor(prompt.len(), 0))
            .flatten();
        let mut state =
            self.prefill_cache_state_uncached_inner(&prompt[..anchor.unwrap_or(prompt.len())])?;
        if let Some(anchor) = anchor {
            self.prefix_cache_put(&prompt[..anchor], &state, None, None)?;
            let (final_states, _) = self.forward_suffix_batched(
                &mut state.0,
                &prompt[anchor..],
                None,
                usize::MAX,
                false,
            )?;
            state.1 = Tensor::row(final_states.last_row()?.to_vec())?;
            // Full prompt for exact hits, without evicting the anchor.
            self.prefix_cache_put_with(prompt, &state, None, None, false)?;
        } else if prefix_cache_enabled() {
            self.prefix_cache_put(prompt, &state, None, None)?;
        }
        self.snapshot_save(&snapshot, &state.0, &state.1, None, None);
        Ok((state.0, state.1, 0))
    }

    fn prefill_cache_state_uncached(
        &self,
        prompt: &[usize],
    ) -> Result<(CausalDecoderCache, Tensor)> {
        #[cfg(gpu_metal)]
        let _gpu_alloc_trace = self.trace_gpu_alloc_scope("prefill");
        #[cfg(gpu_metal)]
        let _scratch_buffer_scope = self.scratch_buffer_scope();
        let snapshot = self.snapshot_request(prompt, SnapshotMode::Ar)?;
        if let Some(state) = self.snapshot_load(&snapshot) {
            return Ok((state.cache, state.final_state));
        }
        let state = self.prefill_cache_state_uncached_inner(prompt)?;
        self.snapshot_save(&snapshot, &state.0, &state.1, None, None);
        Ok(state)
    }

    fn prefill_cache_state_uncached_inner(
        &self,
        prompt: &[usize],
    ) -> Result<(CausalDecoderCache, Tensor)> {
        self.ensure_cold_prefill_kv_fits(prompt.len())?;
        if self.can_prefill_batched() && prefill_batched_enabled() {
            self.prefill_cache_state_batched(prompt)
        } else {
            self.prefill_cache_state_tokenwise(prompt)
        }
    }

    /// Prefill with committed MTP history; the fourth value counts the
    /// prompt tokens taken from the prefix cache.
    /// `on_final_state` receives the normed state of the last position as soon as it
    /// is known, before the MTP history seed; if it returns `false`, the
    /// seed is abandoned (empty history, nothing enters the prefix cache).
    pub(super) fn prefill_cache_state_with_mtp_history(
        &self,
        prompt: &[usize],
        on_final_state: &mut dyn FnMut(&Tensor) -> Result<bool>,
    ) -> Result<(CausalDecoderCache, Tensor, LayerKvCache, usize)> {
        if let Some(boundary) = self.shared_prefill_split(prompt)? {
            if prefix_cache_enabled() {
                if let Some(hit) = self.prefix_cache_get_with_mtp_history(
                    prompt,
                    on_final_state,
                    RamProbe::Beyond { boundary },
                )? {
                    return Ok(hit);
                }
            }
            // Only the final row of the complete request may emit a token.
            // A shared seed must also be readable by a shorter f32 request.
            // Restore the caller's storage contract for the private suffix.
            let (cache, last, history, reused) = super::mtp_history::with_storage(None, || {
                self.prefill_cache_state_with_mtp_history_split(
                    &prompt[..boundary],
                    &mut |_| Ok(true),
                    false,
                    RamProbe::Boundary {
                        total: prompt.len(),
                    },
                )
            })?;
            let (cache, last, history, _) = self.extend_mtp_entry(
                (cache, last),
                history,
                None,
                prompt,
                boundary,
                on_final_state,
            )?;
            return Ok((cache, last, history, reused));
        }
        self.prefill_cache_state_with_mtp_history_split(
            prompt,
            on_final_state,
            true,
            RamProbe::Ordinary,
        )
    }

    /// Body of [`Self::prefill_cache_state_with_mtp_history`]; `split`
    /// computes a cold prompt in two steps, anchor then tail.
    fn prefill_cache_state_with_mtp_history_split(
        &self,
        prompt: &[usize],
        on_final_state: &mut dyn FnMut(&Tensor) -> Result<bool>,
        split: bool,
        probe: RamProbe,
    ) -> Result<(CausalDecoderCache, Tensor, LayerKvCache, usize)> {
        if prompt.is_empty() {
            return Err(InferError::Dimension("empty prompt token".to_string()));
        }
        let snapshot = self.snapshot_request(prompt, SnapshotMode::MtpCommitted)?;
        if super::persistent_prefix_enabled() && prefix_cache_enabled() {
            if let Some(hit) =
                self.prefix_cache_get_with_mtp_history(prompt, on_final_state, probe)?
            {
                if hit.2.len() == prompt.len().saturating_sub(1) {
                    self.snapshot_save(&snapshot, &hit.0, &hit.1, Some(&hit.2), None);
                }
                return Ok(hit);
            }
        }
        probe.miss(self)?;
        if let Some(state) = self.snapshot_load(&snapshot) {
            if let Some(history) = state.history.filter(super::mtp_history::compatible) {
                let keep = on_final_state(&state.final_state)?;
                let pair = (state.cache, state.final_state);
                if keep && super::persistent_prefix_enabled() && prefix_cache_enabled() {
                    self.prefix_cache_put(prompt, &pair, Some(&history), None)?;
                }
                return Ok((
                    pair.0,
                    pair.1,
                    if keep {
                        history
                    } else {
                        LayerKvCache::default()
                    },
                    prompt.len(),
                ));
            }
            stderrln!("state_snapshot refused: MTP history absent; normal prefill");
        }
        // Shared snapshots authorize exactly the boundary just probed. Only
        // ordinary requests can load a shorter entry and retry in RAM.
        if matches!(probe, RamProbe::Ordinary) && prefix_cache_enabled() {
            // After a restart or a RAM eviction, an agent's next turn
            // extends the prompt: its exact key is never on SSD. The
            // longest aligned boundary goes through the RAM cache, which
            // extends it like a memory hit.
            // NOTE: a shorter RAM hit, consulted beforehand, is still preferred.
            let (align, tail) = self.prefix_align_policy(prompt.len()).unwrap_or((1, 0));
            let shorter = &prompt[..prompt.len().saturating_sub(tail.max(1))];
            if let Some(state) =
                self.load_persistent_boundary(shorter, align, 0, SnapshotMode::MtpCommitted)?
            {
                if let Some(history) = state.history.filter(super::mtp_history::compatible) {
                    let boundary = &prompt[..state.cache.position];
                    let pair = (state.cache, state.final_state);
                    self.prefix_cache_put(boundary, &pair, Some(&history), None)?;
                }
            }
            if let Some(hit) =
                self.prefix_cache_get_with_mtp_history(prompt, on_final_state, probe)?
            {
                if hit.2.len() == prompt.len().saturating_sub(1) {
                    self.snapshot_save(&snapshot, &hit.0, &hit.1, Some(&hit.2), None);
                }
                return Ok(hit);
            }
        }
        // The anchor goes through the same prefill (and enters the cache), the tail through
        // the extension of the entry thus created.
        if let Some(anchor) = (split && prefix_cache_enabled())
            .then(|| self.prefix_anchor(prompt.len(), 0))
            .flatten()
        {
            let (cache, final_state, history, reused) = self
                .prefill_cache_state_with_mtp_history_split(
                    &prompt[..anchor],
                    &mut |_| Ok(true),
                    false,
                    RamProbe::Ordinary,
                )?;
            let (cache, final_state, history, _) = self.extend_mtp_entry(
                (cache, final_state),
                history,
                None,
                prompt,
                anchor,
                on_final_state,
            )?;
            if history.len() == prompt.len().saturating_sub(1) {
                self.snapshot_save(&snapshot, &cache, &final_state, Some(&history), None);
            }
            return Ok((cache, final_state, history, reused));
        }
        #[cfg(gpu_metal)]
        if let Some((cache, final_state, _, history)) =
            self.prefill_resident_with_mtp_history(prompt, &[], usize::MAX)?
        {
            if !on_final_state(&final_state)? {
                return Ok((cache, final_state, LayerKvCache::default(), 0));
            }
            let state = (cache, final_state);
            if prefix_cache_enabled() {
                self.prefix_cache_put(prompt, &state, Some(&history), None)?;
            }
            self.snapshot_save(&snapshot, &state.0, &state.1, Some(&history), None);
            return Ok((state.0, state.1, history, 0));
        }
        #[cfg(gpu_metal)]
        let trace_setup = mtp_setup_trace_enabled();
        #[cfg(not(gpu_metal))]
        let trace_setup = false;
        let t_main = trace_setup.then(Instant::now);
        // Fast path: the main MTP prefill went through the per-op loop
        // `forward_prefill` (about 2x the AR), whereas the AR takes the fused
        // resident prefill. The main MTP prefill is routed through that SAME fast path and
        // the normed states of ALL positions (needed to seed the committed
        // MTP history) are derived from the resident final hidden. Per-op fallback
        // if the resident path declines (preconditions) or through the circuit breaker.
        let (cache, final_states) = {
            #[cfg(gpu_metal)]
            let resident = if mtp_prefill_resident_enabled() {
                self.prefill_resident_cache_and_hidden(prompt)?
            } else {
                None
            };
            #[cfg(not(gpu_metal))]
            let resident: Option<(CausalDecoderCache, Tensor)> = None;
            match resident {
                // Hidden read in place: the final norm of the whole prompt goes
                // to the GPU seed, only the last row is normed here.
                #[cfg(gpu_metal)]
                Some((cache, crate::metal_backend::PrefillKvRows::Shared(raw)))
                    if crate::runtime_flags::mtp_seed_gpu_enabled() =>
                {
                    (cache, PromptStates::Raw(raw))
                }
                Some((cache, final_hidden)) => {
                    #[cfg(gpu_metal)]
                    let final_hidden = final_hidden.into_tensor(self.final_norm.data().len())?;
                    let final_states =
                        rms_norm(&final_hidden, &self.final_norm, self.config.rms_eps)?;
                    (cache, PromptStates::Normed(final_states))
                }
                None => {
                    // Cold per-op fallback: K/V allocated here, outside the resident prefill.
                    self.ensure_cold_prefill_kv_fits(prompt.len())?;
                    let runtime = self.forward_runtime();
                    let mut cache = self.empty_cache();
                    let mut hidden = self.embed_scaled(prompt)?;
                    for (layer_index, layer) in self.layers.iter().enumerate() {
                        hidden = layer.forward_prefill(
                            &self.config,
                            &hidden,
                            &mut cache.layers[layer_index],
                            0,
                            runtime,
                        )?;
                    }
                    cache.position = prompt.len();
                    let final_states = rms_norm(&hidden, &self.final_norm, self.config.rms_eps)?;
                    (cache, PromptStates::Normed(final_states))
                }
            }
        };
        let hidden = self.final_norm.data().len();
        let final_state = match &final_states {
            PromptStates::Normed(states) => Tensor::row(states.last_row()?.to_vec())?,
            #[cfg(gpu_metal)]
            PromptStates::Raw(raw) => {
                let last = raw.as_slice().len().checked_sub(hidden).ok_or_else(|| {
                    InferError::Dimension("MTP prefill without final row".to_string())
                })?;
                let row = Tensor::row(raw.as_slice()[last..].to_vec())?;
                rms_norm(&row, &self.final_norm, self.config.rms_eps)?
            }
        };
        if let Some(t) = t_main {
            stderrln!("mtp_setup prefill_main_us={}", t.elapsed().as_micros());
        }
        if !on_final_state(&final_state)? {
            return Ok((cache, final_state, LayerKvCache::default(), 0));
        }
        let t_history = trace_setup.then(Instant::now);
        let mut mtp_history = LayerKvCache::default();
        let seeded = prompt.len().saturating_sub(1);
        let normed = match final_states {
            PromptStates::Normed(states) => Some(states),
            #[cfg(gpu_metal)]
            PromptStates::Raw(raw) => {
                if self.seed_mtp_history_raw(&raw, &prompt[1..], &mut mtp_history)? {
                    None
                } else {
                    let hidden_rows = Tensor::from_vec(
                        vec![raw.len() / hidden.max(1), hidden],
                        raw.as_slice().to_vec(),
                    )?;
                    Some(rms_norm(
                        &hidden_rows,
                        &self.final_norm,
                        self.config.rms_eps,
                    )?)
                }
            }
        };
        if let Some(normed) = normed {
            self.seed_mtp_history_batched(
                &normed.data()[..seeded * hidden],
                &prompt[1..],
                &mut mtp_history,
            )?;
        }
        if let Some(t) = t_history {
            stderrln!(
                "mtp_setup prefill_mtp_history_us={} steps={seeded}",
                t.elapsed().as_micros()
            );
        }
        let state = (cache, final_state);
        if prefix_cache_enabled() {
            self.prefix_cache_put(prompt, &state, Some(&mtp_history), None)?;
        }
        self.snapshot_save(&snapshot, &state.0, &state.1, Some(&mtp_history), None);
        Ok((state.0, state.1, mtp_history, 0))
    }

    /// Seeds the committed MTP history in one batched forward of the head: row
    /// `i` of `states` (normed final state of a position) is paired with token `i`
    /// that follows it. Same computation as [`Self::mtp_forward_post_hidden`] repeated, without
    /// the final MLP, of which only the attention K/V cache matters here.
    fn seed_mtp_history_batched(
        &self,
        states: &[f32],
        tokens: &[usize],
        history: &mut LayerKvCache,
    ) -> Result<()> {
        let hidden = self.final_norm.data().len();
        for (states, tokens) in states
            .chunks(SEED_CHUNK.saturating_mul(hidden).max(1))
            .zip(tokens.chunks(SEED_CHUNK))
        {
            self.seed_mtp_history_chunk(states, tokens, history)?;
        }
        Ok(())
    }

    /// Seeds the history from the unnormed final hidden `raw` (view of the buffer
    /// of the prefill), final norm included, on the GPU. `false`: GPU seed
    /// unavailable for this head, history intact.
    #[cfg(gpu_metal)]
    pub(super) fn seed_mtp_history_raw(
        &self,
        raw: &crate::metal_backend::SharedF32Rows,
        tokens: &[usize],
        history: &mut LayerKvCache,
    ) -> Result<bool> {
        let (Some(head), Some(metal)) =
            (self.mtp.as_ref(), self.forward_runtime().metal_executor())
        else {
            return Ok(false);
        };
        for (index, chunk) in tokens.chunks(SEED_CHUNK).enumerate() {
            let states = crate::metal_backend::MtpSeedStates::Raw {
                rows: raw,
                first_row: index * SEED_CHUNK,
                final_norm: &self.final_norm,
            };
            if !self.seed_mtp_history_chunk_metal(metal, head, states, chunk, history)? {
                // Eligibility only depends on the head: only the first block
                // can refuse, before any write.
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn seed_mtp_history_chunk(
        &self,
        states: &[f32],
        tokens: &[usize],
        history: &mut LayerKvCache,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let head = self
            .mtp
            .as_ref()
            .ok_or_else(|| InferError::Config("MTP forward without loaded head".to_string()))?;
        let hidden = self.final_norm.data().len();
        if states.len() != tokens.len() * hidden {
            return Err(InferError::Dimension(format!(
                "MTP seed: {} states for {} tokens",
                states.len() / hidden.max(1),
                tokens.len()
            )));
        }
        let runtime = self.forward_runtime();
        #[cfg(gpu_metal)]
        if crate::runtime_flags::mtp_seed_gpu_enabled() {
            if let Some(metal) = runtime.metal_executor() {
                let states = crate::metal_backend::MtpSeedStates::Normed(states);
                if self.seed_mtp_history_chunk_metal(metal, head, states, tokens, history)? {
                    return Ok(());
                }
            }
        }
        self.seed_mtp_history_chunk_cpu(head, states, tokens, history)
    }

    /// Reference path of the seed through separate operations (fallback and oracle of
    /// [`Self::seed_mtp_history_chunk_metal`]); the FC and K/V go through
    /// the Metal projections when they exist: the drift measured by the
    /// oracle test is on the norms, RoPE and the tiled GEMM.
    pub(super) fn seed_mtp_history_chunk_cpu(
        &self,
        head: &MtpHead,
        states: &[f32],
        tokens: &[usize],
        history: &mut LayerKvCache,
    ) -> Result<()> {
        let runtime = self.forward_runtime();
        let hidden = self.final_norm.data().len();
        let eps = self.config.rms_eps;
        let states = Tensor::from_vec(vec![tokens.len(), hidden], states.to_vec())?;
        let embedding = rms_norm(
            &self.embed_scaled(tokens)?,
            &head.pre_fc_norm_embedding,
            eps,
        )?;
        let hidden = rms_norm(&states, &head.pre_fc_norm_hidden, eps)?;
        let x = self.seed_mtp_fc(&head.fc, &concat_rows(&embedding, &hidden)?, runtime)?;
        let normed = rms_norm(&x, &head.layer.input_norm, eps)?;
        let position = history.len();
        full_attention_append_kv_rows(
            &self.config,
            &normed,
            history,
            position,
            &head.layer.attention,
            runtime,
        )
    }

    /// Metal variant of [`Self::seed_mtp_history_chunk`]: one command buffer per
    /// block instead of CPU norms and three GPU round trips. Returns `false`,
    /// writing nothing, when the head is outside the kernel contract (RoPE not
    /// rotate-half, position scale, window, K=V, bias); the CPU then seeds.
    #[cfg(gpu_metal)]
    pub(super) fn seed_mtp_history_chunk_metal(
        &self,
        metal: &crate::MetalExecutor,
        head: &MtpHead,
        states: crate::metal_backend::MtpSeedStates<'_>,
        tokens: &[usize],
        history: &mut LayerKvCache,
    ) -> Result<bool> {
        let Some((weights, spec)) = self.mtp_seed_parameters(head, tokens.len())? else {
            return Ok(false);
        };
        let attention = &head.layer.attention;
        let (empty_q, _) = super::attention_ops::split_attention_gate(
            &self.config,
            &super::attention_ops::empty_q(attention)?,
        )?;
        if super::mtp_history::bf16_capacity().is_some() {
            let kv_dim = spec.kv_heads * spec.head_dim;
            let empty = Tensor::from_vec(vec![0, kv_dim], Vec::new())?;
            let layout = super::attention_ops::attention_layout(
                &self.config,
                attention,
                &empty_q,
                &empty,
                &empty,
            )?;
            let (k, v) = metal.mtp_seed_bf16_rows(tokens, states, weights, spec, history.len())?;
            history.append_prefill(k, v, kv_dim, 0, &layout)?;
        } else {
            let (k, v) = metal.mtp_seed_kv_rows(tokens, states, weights, spec, history.len())?;
            let layout =
                super::attention_ops::attention_layout(&self.config, attention, &empty_q, &k, &v)?;
            history.append_batch_owned(k, v, &layout)?;
        }
        Ok(true)
    }

    #[cfg(gpu_metal)]
    fn mtp_seed_parameters<'a>(
        &'a self,
        head: &'a MtpHead,
        seq: usize,
    ) -> Result<
        Option<(
            crate::metal_backend::MtpSeedWeights<'a>,
            crate::metal_backend::PrefillAttentionSpec,
        )>,
    > {
        let attention = &head.layer.attention;
        let (Some(v_proj), Some(k_norm), Some(rope)) = (
            attention.v_proj.as_ref(),
            attention.k_norm.as_ref(),
            super::attention_ops::rope_params(&self.config, attention),
        ) else {
            return Ok(None);
        };
        if self.config.rope_style != RopeStyle::Halves
            || rope.position_scale != 1.0
            || attention.sliding_window.is_some_and(|window| window > 0)
            || [&head.fc, &attention.k_proj, v_proj]
                .iter()
                .any(|linear| linear.bias().is_some())
        {
            return Ok(None);
        }
        let hidden = self.final_norm.data().len();
        let kv_heads = attention
            .num_key_value_heads
            .unwrap_or(self.config.num_key_value_heads);
        let head_dim = attention
            .head_dim
            .or(self.config.head_dim)
            .ok_or_else(|| InferError::Dimension("head_dim missing (MTP seed)".to_string()))?;
        let rope_dims = attention
            .rope_dims
            .or(self.config.rope_dims)
            .unwrap_or(head_dim);
        let spec = crate::metal_backend::PrefillAttentionSpec {
            seq,
            hidden_dim: hidden,
            q_heads: self.config.num_attention_heads,
            kv_heads,
            head_dim,
            rope_dims,
            rope_frequency_dim: rope.frequency_dim,
            rope_theta: rope.theta,
            attn_scalar: head_dim as f32,
            window: None,
            k_eq_v: false,
            value_norm: attention.value_norm,
            eps: self.config.rms_eps,
        };
        Ok(Some((
            crate::metal_backend::MtpSeedWeights {
                embed_tokens: &self.embed_tokens,
                embed_scale: self.config.embed_scale.unwrap_or(1.0),
                embed_recast_bf16: self.config.is_qwen && qwen_embed_bf16_enabled(),
                pre_fc_norm_embedding: &head.pre_fc_norm_embedding,
                pre_fc_norm_hidden: &head.pre_fc_norm_hidden,
                fc: &head.fc,
                input_norm: &head.layer.input_norm,
                k_proj: &attention.k_proj,
                v_proj,
                k_norm,
            },
            spec,
        )))
    }

    /// The seed consumes each hidden before the scratch is reused. The
    /// prefix snapshots share the frozen K/V, like the trunk's.
    /// With non-empty `layer_ids` (DFlash prefill), also returns the captures of
    /// these layers bounded to `keep_rows`, without reading back or norming the states of
    /// all positions.
    #[cfg(gpu_metal)]
    #[expect(
        clippy::type_complexity,
        reason = "cache, final state, optional captures and MTP history"
    )]
    fn prefill_resident_with_mtp_history(
        &self,
        prompt: &[usize],
        layer_ids: &[usize],
        keep_rows: usize,
    ) -> Result<
        Option<(
            CausalDecoderCache,
            Tensor,
            Option<PrefixCaptures>,
            LayerKvCache,
        )>,
    > {
        if prompt.len() < 2
            || !prefill_resident_enabled()
            || !mtp_prefill_resident_enabled()
            || !crate::runtime_flags::mtp_seed_gpu_enabled()
            || !crate::runtime_flags::prefill_kv_shared_enabled()
        {
            return Ok(None);
        }
        // Without a target layer (MTP alone), no capture is requested.
        if !layer_ids.is_empty() {
            validate_capture_layer_ids(layer_ids, self.layers.len())?;
        }
        let (Some(head), Some(metal)) =
            (self.mtp.as_ref(), self.forward_runtime().metal_executor())
        else {
            return Ok(None);
        };
        let Some((weights, spec)) = self.mtp_seed_parameters(head, prompt.len() - 1)? else {
            return Ok(None);
        };
        let mut seed = crate::metal_backend::MtpPrefillSeed::new(
            metal,
            weights,
            spec,
            &self.final_norm,
            &prompt[1..],
            SEED_CHUNK,
            super::mtp_history::bf16_capacity(),
        )?;
        let Some((cache, hidden, captures)) = self.prefill_resident_cache_hidden_captures_and_mtp(
            prompt,
            layer_ids,
            keep_rows.max(1),
            true,
            crate::runtime_flags::prefill_resident_chunk_tokens(),
            Some(&mut seed),
            None,
        )?
        else {
            return Ok(None);
        };
        let captures = match captures {
            Some(captures) if !layer_ids.is_empty() => Some(PrefixCaptures::tail(
                layer_ids,
                captures.from,
                captures.hidden,
                keep_rows,
            )?),
            None if !layer_ids.is_empty() => return Ok(None),
            _ => None,
        };
        let history = self.mtp_history_from_seed(head, seed, &spec)?;
        let state = rms_norm(
            &hidden.into_tensor(spec.hidden_dim)?,
            &self.final_norm,
            self.config.rms_eps,
        )?;
        Ok(Some((cache, state, captures, history)))
    }

    /// KV of the committed MTP history from the rows of the GPU seed.
    #[cfg(gpu_metal)]
    fn mtp_history_from_seed(
        &self,
        head: &MtpHead,
        seed: crate::metal_backend::MtpPrefillSeed<'_>,
        spec: &crate::metal_backend::PrefillAttentionSpec,
    ) -> Result<LayerKvCache> {
        let (k, v) = seed.into_rows()?;
        let attention = &head.layer.attention;
        let (q, _) = super::attention_ops::split_attention_gate(
            &self.config,
            &super::attention_ops::empty_q(attention)?,
        )?;
        let kv_dim = spec.kv_heads * spec.head_dim;
        let empty_kv = Tensor::from_vec(vec![0, kv_dim], Vec::new())?;
        let layout = super::attention_ops::attention_layout(
            &self.config,
            attention,
            &q,
            &empty_kv,
            &empty_kv,
        )?;
        let mut history = LayerKvCache::default();
        history.append_prefill(k, v, kv_dim, 0, &layout)?;
        Ok(history)
    }

    /// FC of the head on a seed block. On Metal, the batched projection
    /// goes through the tiled GEMM instead of the row-by-row qmv of `forward`, which
    /// dequantized the weight again for each row of the block.
    fn seed_mtp_fc(
        &self,
        fc: &crate::linear::Linear,
        input: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        #[cfg(gpu_metal)]
        if let Some(metal) = runtime.metal_executor().filter(|_| fc.bias().is_none()) {
            let [x] = metal.project_biasless(input, [fc])?;
            return Ok(x);
        }
        fc.forward_with_runtime(input, runtime)
    }

    /// `(alignment, minimal suffix)` of the prefix cache resumes for a
    /// prompt of `len` tokens, when its extension goes through the resident
    /// prefill (see [`crate::runtime_flags::prefix_align`]). `None`:
    /// resume at any length, as before the alignment.
    fn prefix_align_policy(&self, len: usize) -> Option<(usize, usize)> {
        #[cfg(gpu_metal)]
        {
            let (align, tail) = self.prefix_resume_align()?;
            self.prefix_extend_as_cheap_as_cold(len)
                .then_some((align, tail))
        }
        #[cfg(not(gpu_metal))]
        {
            let _ = len;
            None
        }
    }

    /// Anchor of a prompt of `len` tokens resumed from `from`: the largest
    /// aligned length followed by at least the minimal suffix, itself at
    /// least a minimal suffix away from `from`. The prompt is computed in two steps,
    /// anchor then tail. The anchor enters the cache for extensions, the full prompt
    /// for exact hits: the next request
    /// that extends it redoes the same computations as its cold prefill.
    fn prefix_anchor(&self, len: usize, from: usize) -> Option<usize> {
        let (align, tail) = self.prefix_align_policy(len)?;
        let anchor = len.checked_sub(tail)? / align * align;
        (anchor >= from + tail).then_some(anchor)
    }

    /// Prefix cache hit extended up to `prompt`, with the number of
    /// tokens taken from the entry.
    #[allow(clippy::type_complexity)]
    fn prefix_cache_get(
        &self,
        prompt: &[usize],
        probe: RamProbe,
    ) -> Result<Option<((CausalDecoderCache, Tensor), usize)>> {
        let Some((mut output, cached_len, _, captures)) =
            self.lookup_ram(prompt, probe, false, None, usize::MAX)?
        else {
            return Ok(None);
        };
        if cached_len < prompt.len() {
            let policy = self.prefix_align_policy(prompt.len());
            let anchor = self.prefix_anchor(prompt.len(), cached_len);
            let keep = self.dflash_capture_window(captures.as_ref());
            let mut captures = captures;
            let mut covered = cached_len;
            for end in anchor.into_iter().chain([prompt.len()]) {
                let (final_states, suffix_captures) = self.forward_suffix_batched(
                    &mut output.0,
                    &prompt[covered..end],
                    keep.as_ref().map(|(layers, _)| layers.as_slice()),
                    keep.as_ref().map_or(usize::MAX, |(_, rows)| *rows),
                    false,
                )?;
                output.1 = Tensor::row(final_states.last_row()?.to_vec())?;
                captures = carry_captures(captures, suffix_captures, keep.clone(), covered, end);
                covered = end;
                // The aligned lengths (anchor included) serve
                // extensions; the full prompt, computed like a cold one, serves
                // exact hits, without evicting its anchor.
                let aligned = policy.is_none_or(|(align, _)| end % align == 0);
                if aligned || end == prompt.len() {
                    self.prefix_cache_put_with(
                        &prompt[..end],
                        &output,
                        None,
                        captures.as_ref(),
                        aligned,
                    )?;
                }
            }
        }
        Ok(Some((output, cached_len)))
    }

    /// Layers and window of the DFlash captures to extend when another path
    /// (MTP, AR) extends an entry that carries them. Without them, the extended entry
    /// replaces that of the DFlash turn and the next DFlash turn restarts from a
    /// full prefill (alternation of routing by prompt class).
    #[cfg(all(gpu_metal, feature = "devtools"))]
    fn dflash_capture_window(
        &self,
        captures: Option<&PrefixCaptures>,
    ) -> Option<(Vec<usize>, usize)> {
        let draft = self.dflash.as_ref()?;
        let captures =
            captures.filter(|captures| captures.layer_ids == draft.info.target_layer_ids)?;
        let window = super::resident::dflash::drafter_window(
            &draft.info.layer_types,
            draft.info.sliding_window,
        );
        Some((
            captures.layer_ids.clone(),
            window.unwrap_or(usize::MAX).max(1),
        ))
    }

    #[cfg(not(all(gpu_metal, feature = "devtools")))]
    fn dflash_capture_window(
        &self,
        _captures: Option<&PrefixCaptures>,
    ) -> Option<(Vec<usize>, usize)> {
        None
    }

    /// DFlash variant of [`Self::prefix_cache_get`]: requires an entry carrying
    /// the captures of `layer_ids` and extends state and captures over the suffix
    /// through the bounded resident prefill by default, with the per-op forward as fallback.
    /// Returns `(cache, final state, captures, from)` with the captures bounded to the
    /// last `keep_rows` positions, shared for an exact hit without truncation.
    #[cfg(all(feature = "devtools", test))]
    #[expect(
        clippy::type_complexity,
        reason = "cache state, final state, shared captures and absolute position"
    )]
    pub(super) fn prefix_cache_get_with_captures(
        &self,
        prompt: &[usize],
        layer_ids: &[usize],
        keep_rows: usize,
    ) -> Result<Option<(CausalDecoderCache, Tensor, Arc<Tensor>, usize)>> {
        Ok(self
            .capture_hit(prompt, layer_ids, keep_rows, RamProbe::Ordinary, false)?
            .map(|((cache, last), captures, _)| (cache, last, captures.hidden, captures.from)))
    }

    #[cfg(feature = "devtools")]
    #[expect(
        clippy::type_complexity,
        reason = "state, captures and optional switch history"
    )]
    fn capture_hit(
        &self,
        prompt: &[usize],
        layer_ids: &[usize],
        keep_rows: usize,
        probe: RamProbe,
        needs_history: bool,
    ) -> Result<
        Option<(
            (CausalDecoderCache, Tensor),
            PrefixCaptures,
            Option<LayerKvCache>,
        )>,
    > {
        let Some((mut output, cached_len, history, Some(captures))) =
            self.lookup_ram(prompt, probe, needs_history, Some(layer_ids), keep_rows)?
        else {
            return Ok(None);
        };
        if crate::runtime_flags::env_flag("SARAGOSSA_RUST_DFLASH_PROFILE", false) {
            stderrln!(
                "dflash_prefill hit cached_len={cached_len} prompt={} captures_from={}",
                prompt.len(),
                captures.from
            );
        }
        if cached_len == prompt.len() {
            return Ok(Some((output, captures, history)));
        }
        self.extend_capture_entry(
            &mut output,
            captures,
            history,
            prompt,
            cached_len,
            layer_ids,
            keep_rows,
        )
        .map(|(captures, history)| Some((output, captures, history)))
    }

    /// Extends a state covering `prompt[..cached_len]`, its DFlash captures and
    /// its possible MTP history up to `prompt`, going through the anchor
    /// (only inserted in the cache when it exists). Returns the captures and
    /// the final history.
    #[cfg(feature = "devtools")]
    #[expect(
        clippy::too_many_arguments,
        reason = "state, captures, history and drafter window"
    )]
    fn extend_capture_entry(
        &self,
        output: &mut (CausalDecoderCache, Tensor),
        mut captures: PrefixCaptures,
        mut history: Option<LayerKvCache>,
        prompt: &[usize],
        cached_len: usize,
        layer_ids: &[usize],
        keep_rows: usize,
    ) -> Result<(PrefixCaptures, Option<LayerKvCache>)> {
        let policy = self.prefix_align_policy(prompt.len());
        let anchor = self.prefix_anchor(prompt.len(), cached_len);
        let mut covered = cached_len;
        for end in anchor.into_iter().chain([prompt.len()]) {
            let suffix = &prompt[covered..end];
            let (final_states, suffix_hidden) = self.forward_suffix_batched(
                &mut output.0,
                suffix,
                Some(layer_ids),
                keep_rows.max(1),
                true,
            )?;
            let suffix_captures = suffix_hidden.ok_or_else(|| {
                InferError::Config("DFlash extension without layer captures".to_string())
            })?;
            // Entry seeded by a DFlash prefill with switch: the MTP history
            // follows the suffix, so that the MTP fallback after the switch finds the entry again.
            history = history
                .map(|mut history| {
                    self.extend_mtp_history_suffix(&output.1, &final_states, suffix, &mut history)?;
                    Ok::<_, InferError>(history)
                })
                .transpose()?;
            output.1 = Tensor::row(final_states.last_row()?.to_vec())?;
            captures = stitch_captures(captures, suffix_captures, covered, end, keep_rows)?;
            covered = end;
            // Anchors and aligned lengths for extensions, full prompt
            // for exact hits (without evicting its anchor).
            let aligned = policy.is_none_or(|(align, _)| end % align == 0);
            if aligned || end == prompt.len() {
                self.prefix_cache_put_with(
                    &prompt[..end],
                    output,
                    history.as_ref(),
                    Some(&captures),
                    aligned,
                )?;
            }
        }
        Ok((captures, history))
    }

    /// Like [`Self::prefill_cache_state_with_layer_capture`], through the prefix
    /// cache (exact hit, resident or per-op extension of the suffix, otherwise full prefill
    /// then insertion). The returned captures cover `from..prompt.len()`, at
    /// most `keep_rows` positions; `from` is the fourth value.
    #[cfg(feature = "devtools")]
    pub(in crate::decoder) fn prefill_cache_state_with_layer_capture_cached(
        &self,
        prompt: &[usize],
        layer_ids: &[usize],
        keep_rows: usize,
        drafter: Option<&DFlashDraft>,
    ) -> Result<(CausalDecoderCache, Tensor, Arc<Tensor>, usize)> {
        let shared = self.shared_prefill_split(prompt)?;
        // A switch back to MTP must be able to resume the same RAM entry.
        let needs_history = self.dflash_switch_needs_history();
        if let Some(boundary) = shared.filter(|_| prefix_cache_enabled()) {
            if let Some(((cache, last), captures, _)) = self.capture_hit(
                prompt,
                layer_ids,
                keep_rows,
                RamProbe::Beyond { boundary },
                needs_history,
            )? {
                return Ok((cache, last, captures.hidden, captures.from));
            }
        }
        let probe = shared.map_or(RamProbe::Ordinary, |_| RamProbe::Boundary {
            total: prompt.len(),
        });
        let target = &prompt[..shared.unwrap_or(prompt.len())];
        let snapshot = if crate::runtime_flags::state_snapshot_dir().is_some()
            || super::persistent_prefix_enabled()
        {
            self.snapshot_request_dflash(
                target,
                SnapshotMode::Dflash(format!("{layer_ids:?}:{keep_rows}")),
                drafter,
            )?
        } else {
            None
        };
        // RAM hits, disk hits and cold prefills all reach the same boundary.
        // Publish before extending, while the state still excludes private rows.
        let finish = |mut pair: (CausalDecoderCache, Tensor),
                      mut captures: PrefixCaptures,
                      history: Option<LayerKvCache>,
                      publish: bool|
         -> Result<_> {
            if publish && (!needs_history || history.is_some()) {
                self.snapshot_save(
                    &snapshot,
                    &pair.0,
                    &pair.1,
                    history.as_ref(),
                    Some(&captures),
                );
            }
            if let Some(boundary) = shared {
                (captures, _) = self.extend_capture_entry(
                    &mut pair, captures, history, prompt, boundary, layer_ids, keep_rows,
                )?;
            }
            Ok((pair.0, pair.1, captures.hidden, captures.from))
        };
        let profile = crate::runtime_flags::env_flag("SARAGOSSA_RUST_DFLASH_PROFILE", false);
        let started = Instant::now();
        if prefix_cache_enabled() && (super::persistent_prefix_enabled() || snapshot.is_none()) {
            if let Some((pair, captures, history)) = self.capture_hit(
                target,
                layer_ids,
                keep_rows,
                probe,
                shared.is_some() && needs_history,
            )? {
                if profile {
                    stderrln!(
                        "dflash_prefill source=prefix_cache prompt={} from={} ms={}",
                        target.len(),
                        captures.from,
                        started.elapsed().as_millis()
                    );
                }
                return finish(pair, captures, history, true);
            }
        }
        probe.miss(self)?;
        if let Some(state) = self.snapshot_load(&snapshot) {
            if let Some(captures) = state.captures {
                if captures.layer_ids == layer_ids && (!needs_history || state.history.is_some()) {
                    let pair = (state.cache, state.final_state);
                    if prefix_cache_enabled() {
                        self.prefix_cache_put(
                            target,
                            &pair,
                            state.history.as_ref(),
                            Some(&captures),
                        )?;
                    }
                    return finish(pair, captures, state.history, false);
                }
            }
            stderrln!("state_snapshot refused: DFlash captures or history absent; normal prefill");
        }
        let anchor = (shared.is_none() && prefix_cache_enabled())
            .then(|| self.prefix_anchor(target.len(), 0))
            .flatten();
        let head = &target[..anchor.unwrap_or(target.len())];
        // Seed on GPU during the prefill (like committed MTP): the CPU seed
        // from the normed states of all positions cost +5.7 % of
        // prefill at 32k (16 November).
        #[cfg(gpu_metal)]
        let fused = if needs_history {
            self.prefill_resident_with_mtp_history(head, layer_ids, keep_rows)?
        } else {
            None
        };
        #[cfg(not(gpu_metal))]
        let fused: Option<(
            CausalDecoderCache,
            Tensor,
            Option<PrefixCaptures>,
            LayerKvCache,
        )> = None;
        let (mut state, mut captures, mut mtp_history) = match fused {
            Some((cache, final_state, Some(captures), history)) => {
                ((cache, final_state), captures, Some(history))
            }
            _ => {
                let (cache, final_states, PrefixCaptures { from, hidden, .. }) = self
                    .prefill_cache_state_with_layer_capture_all(
                        head,
                        layer_ids,
                        keep_rows.max(1),
                        needs_history,
                    )?;
                let captures = PrefixCaptures::tail(layer_ids, from, hidden, keep_rows)?;
                let mtp_history = if needs_history {
                    Some(self.dflash_switch_mtp_history(head, &final_states)?)
                } else {
                    None
                };
                (
                    (cache, Tensor::row(final_states.last_row()?.to_vec())?),
                    captures,
                    mtp_history,
                )
            }
        };
        if prefix_cache_enabled() {
            self.prefix_cache_put(head, &state, mtp_history.as_ref(), Some(&captures))?;
        }
        if let Some(anchor) = anchor {
            (captures, mtp_history) = self.extend_capture_entry(
                &mut state,
                captures,
                mtp_history,
                target,
                anchor,
                layer_ids,
                keep_rows,
            )?;
        }
        if profile {
            stderrln!(
                "dflash_prefill source=full prompt={} from={} ms={}",
                target.len(),
                captures.from,
                started.elapsed().as_millis()
            );
        }
        finish(state, captures, mtp_history, true)
    }

    /// Committed variant of [`Self::prefix_cache_get`]: requires an entry with
    /// MTP history and extends this history over the suffix with the final states
    /// of the extension forward (the state of the last covered position is
    /// the final state of the entry).
    fn prefix_cache_get_with_mtp_history(
        &self,
        prompt: &[usize],
        on_final_state: &mut dyn FnMut(&Tensor) -> Result<bool>,
        probe: RamProbe,
    ) -> Result<Option<(CausalDecoderCache, Tensor, LayerKvCache, usize)>> {
        let Some((output, cached_len, Some(history), captures)) =
            self.lookup_ram(prompt, probe, true, None, usize::MAX)?
        else {
            return Ok(None);
        };
        self.extend_mtp_entry(
            output,
            history,
            captures,
            prompt,
            cached_len,
            on_final_state,
        )
        .map(Some)
    }

    /// Extends a state covering `prompt[..cached_len]` and its MTP history
    /// up to `prompt`, going through the anchor (only inserted in the cache when
    /// it exists).
    fn extend_mtp_entry(
        &self,
        mut output: (CausalDecoderCache, Tensor),
        mut history: LayerKvCache,
        mut captures: Option<PrefixCaptures>,
        prompt: &[usize],
        cached_len: usize,
        on_final_state: &mut dyn FnMut(&Tensor) -> Result<bool>,
    ) -> Result<(CausalDecoderCache, Tensor, LayerKvCache, usize)> {
        if cached_len < prompt.len() {
            let policy = self.prefix_align_policy(prompt.len());
            let anchor = self.prefix_anchor(prompt.len(), cached_len);
            let keep = self.dflash_capture_window(captures.as_ref());
            let mut covered = cached_len;
            for end in anchor.into_iter().chain([prompt.len()]) {
                let suffix = &prompt[covered..end];
                let (final_states, suffix_captures) = self.forward_suffix_batched(
                    &mut output.0,
                    suffix,
                    keep.as_ref().map(|(layers, _)| layers.as_slice()),
                    keep.as_ref().map_or(usize::MAX, |(_, rows)| *rows),
                    true,
                )?;
                let final_state = Tensor::row(final_states.last_row()?.to_vec())?;
                if end == prompt.len() && !on_final_state(&final_state)? {
                    return Ok((output.0, final_state, LayerKvCache::default(), cached_len));
                }
                self.extend_mtp_history_suffix(&output.1, &final_states, suffix, &mut history)?;
                output.1 = final_state;
                captures = carry_captures(captures, suffix_captures, keep.clone(), covered, end);
                covered = end;
                // Anchors and aligned lengths for extensions, full prompt
                // for exact hits (without evicting its anchor).
                let aligned = policy.is_none_or(|(align, _)| end % align == 0);
                if aligned || end == prompt.len() {
                    self.prefix_cache_put_with(
                        &prompt[..end],
                        &output,
                        Some(&history),
                        captures.as_ref(),
                        aligned,
                    )?;
                }
            }
        } else if !on_final_state(&output.1)? {
            history = LayerKvCache::default();
        }
        Ok((output.0, output.1, history, cached_len))
    }

    /// Extends the committed MTP history of an entry over `suffix`: the state of
    /// the last covered position (`previous_final_state`) is paired with the
    /// first token of the suffix, then the states of the extension forward with the
    /// following ones (the last position has no next token yet).
    fn extend_mtp_history_suffix(
        &self,
        previous_final_state: &Tensor,
        final_states: &Tensor,
        suffix: &[usize],
        history: &mut LayerKvCache,
    ) -> Result<()> {
        let hidden = self.final_norm.data().len();
        let mut states = previous_final_state.data().to_vec();
        states.extend_from_slice(&final_states.data()[..suffix.len().saturating_sub(1) * hidden]);
        self.seed_mtp_history_batched(&states, suffix, history)
    }

    /// True if the DFlash prefill must seed the committed MTP history: switch
    /// armed, or routing by prompt class, whose next MTP turn extends
    /// the DFlash entry instead of restarting from a full prefill. Without this
    /// history, MTP would take the entry back with a fresh history, 26 % slower
    /// in decode (P1, P2, 16 November).
    #[cfg(feature = "devtools")]
    fn dflash_switch_needs_history(&self) -> bool {
        self.mtp.is_some()
            && (dflash_switch_min() > 0.0 || crate::runtime_flags::spec_route_enabled())
            && mtp_history_policy() == MtpHistoryPolicy::Committed
    }

    /// Committed MTP history seeded by the DFlash prefill when the switch
    /// (`SARAGOSSA_RUST_DFLASH_SWITCH_MIN`) is active: the MTP fallback after the
    /// switch then finds the prefix cache entry instead of re-prefilling
    /// prompt + generated. Called only when
    /// [`Self::dflash_switch_needs_history`] is true.
    ///
    /// NOTE: also seeded for a request with stop sequences, for which the
    /// resident loop nevertheless cuts the switch; the prefill does not see the
    /// options and the entry stays useful for later requests with the same prefix.
    #[cfg(feature = "devtools")]
    pub(super) fn dflash_switch_mtp_history(
        &self,
        prompt: &[usize],
        final_states: &Tensor,
    ) -> Result<LayerKvCache> {
        let hidden = self.final_norm.data().len();
        let seeded = prompt.len().saturating_sub(1);
        if final_states.data().len() < seeded * hidden {
            return Err(InferError::Dimension(format!(
                "switch MTP history: {} final-state values, {} expected",
                final_states.data().len(),
                seeded * hidden
            )));
        }
        let mut history = LayerKvCache::default();
        self.seed_mtp_history_batched(
            &final_states.data()[..seeded * hidden],
            &prompt[1..],
            &mut history,
        )?;
        Ok(history)
    }

    #[cfg(test)]
    pub(super) fn prefix_cache_hit(
        &self,
        prompt: &[usize],
        with_mtp_history: bool,
        capture_keep_rows: usize,
    ) -> Result<Option<RamHit>> {
        self.lookup_ram(
            prompt,
            RamProbe::Ordinary,
            with_mtp_history,
            None,
            capture_keep_rows,
        )
    }

    /// Longest prefix cache entry covering a prefix of `prompt`, Metal
    /// linear-attn state restored. Returns the state, the covered length and
    /// the MTP history if it was recorded; `with_mtp_history` makes an entry
    /// without history invisible. The captures are bounded to `capture_keep_rows`
    /// before copying, even if the entry was recorded without a bound.
    fn lookup_ram(
        &self,
        prompt: &[usize],
        probe: RamProbe,
        with_mtp_history: bool,
        capture_layers: Option<&[usize]>,
        capture_keep_rows: usize,
    ) -> Result<Option<RamHit>> {
        #[cfg(gpu_metal)]
        let cheap_extend = self.prefix_extend_as_cheap_as_cold(prompt.len());
        // An extension only restarts from an aligned entry, followed by at least
        // `tail` tokens: otherwise it differs from the cold prefill.
        let align_policy = self.prefix_align_policy(prompt.len());
        let mut cache = self
            .prefix_cache
            .lock()
            .map_err(|_| InferError::Config("prefix cache poisoned".to_string()))?;
        let compatible = |entry: &PrefixCacheEntry| {
            (!with_mtp_history
                || entry
                    .mtp_history
                    .as_ref()
                    .is_some_and(super::mtp_history::compatible))
                && capture_layers.is_none_or(|layers| {
                    entry.captures.as_ref().is_some_and(|captures| {
                        captures.layer_ids == layers
                            && captures.from <= prompt.len().saturating_sub(capture_keep_rows)
                    })
                })
        };
        let Some(index) = longest_prefix_entry_index_where(&cache.entries, prompt, |entry| {
            let len = entry.tokens.len();
            !matches!(probe, RamProbe::Beyond { boundary } if len <= boundary)
                && align_policy.is_none_or(|(align, tail)| {
                    len == prompt.len() || (len % align == 0 && prompt.len() - len >= tail)
                })
                && (matches!(probe, RamProbe::Ordinary) || compatible(entry))
        }) else {
            return Ok(None);
        };
        // Ordinary requests retain the historical longest-entry policy.
        if !compatible(&cache.entries[index]) {
            return Ok(None);
        }
        // NOTE: the suffix costs 31 ms per token per-op and 5 to 9 ms in
        // resident rows (night of 20 to 21 October, 27B 4-bit) against 4 to 5 ms
        // for the full resident prefill: beyond an eighth (per-op) or
        // half (rows) of the prompt to recompute, restarting from zero is faster.
        // When the extension goes through the resident prefill (per-token cost of a
        // cold prefill, same conditions as `extend_cache_metal_resident`:
        // a cloned entry has neither arena nor mounted KV, its linear state is
        // restored), every hit is worthwhile: a conversation turn that doubles
        // the prompt still resumes its prefix.
        #[cfg(gpu_metal)]
        {
            let suffix = prompt.len() - cache.entries[index].tokens.len();
            let resident_extend =
                cheap_extend && suffix >= crate::runtime_flags::prefix_extend_resident_min_tokens();
            if prefill_resident_enabled()
                && self.forward_runtime().metal_executor().is_some()
                && !resident_extend
                && !prefix_extension_worthwhile(
                    prompt.len(),
                    suffix,
                    self.prefix_extend_resident_available(),
                )
            {
                return Ok(None);
            }
        }
        let captures = cache.entries[index]
            .captures
            .as_ref()
            .map(|captures| captures.clone_tail(capture_keep_rows))
            .transpose()?;
        let entry = cache.entries.remove(index);
        let cached_len = entry.tokens.len();
        let mut output = (entry.cache.clone(), entry.final_state.clone());
        let history = entry.mtp_history.clone();
        #[cfg(gpu_metal)]
        let linear_metal_entry = entry.linear_metal.clone();
        cache.entries.insert(0, entry);
        drop(cache);
        probe.admit(self, prompt.len(), cached_len)?;

        #[cfg(gpu_metal)]
        {
            let linear_metal = self.copy_prefix_cache_linear_metal(&linear_metal_entry)?;
            self.restore_prefix_cache_linear_metal(&mut output.0, linear_metal)?;
        }
        Ok(Some((output, cached_len, history, captures)))
    }

    /// Batched forward of a suffix on a CPU cache (prefix cache hit,
    /// serve prompt state). On Metal, a temporary resident arena is
    /// seeded from the CPU KV so that `next_final_states_batched*` takes the
    /// row verification path (fused decode kernels) instead of the
    /// per-op forward (31 ms per token); the added K/V rows are read back to
    /// the CPU cache and the arena is released: the returned cache stays seedable by the
    /// decode that follows. Returns the normed final states of all positions of the
    /// suffix (`[suffix, hidden]`) and, if `layer_ids` is given, the captures of the
    /// target layers with their absolute start position. The resident path
    /// bounds them to the last `keep_rows` rows; the fallback returns them whole.
    /// Beyond
    /// `prefix_extend_resident_min_tokens`, the chunked resident prefill
    /// replaces the rows. Without `all_states`, only the state of the last
    /// position is returned (`[1, hidden]`), whatever the path.
    fn forward_suffix_batched(
        &self,
        cache: &mut CausalDecoderCache,
        suffix: &[usize],
        layer_ids: Option<&[usize]>,
        keep_rows: usize,
        all_states: bool,
    ) -> Result<(Tensor, Option<PrefixCaptures>)> {
        if suffix.is_empty() {
            return Err(InferError::Dimension("empty prefix extension".to_string()));
        }
        let capture_from = cache.position;
        #[cfg(not(gpu_metal))]
        let _ = keep_rows;
        #[cfg(gpu_metal)]
        {
            let started = Instant::now();
            if let Some((final_hidden, captures)) = self.extend_cache_metal_resident(
                cache,
                suffix,
                layer_ids.unwrap_or_default(),
                keep_rows,
                !all_states,
            )? {
                let states = rms_norm(&final_hidden, &self.final_norm, self.config.rms_eps)?;
                #[cfg(test)]
                record_prefix_extend(suffix.len(), true);
                if trace_prefill_enabled() {
                    stderrln!(
                        "prefix_extend rows={} path=prefill_resident ms={}",
                        suffix.len(),
                        started.elapsed().as_millis()
                    );
                }
                return Ok((states, captures));
            }
        }
        #[cfg(gpu_metal)]
        let trace = trace_prefill_enabled();
        #[cfg(not(gpu_metal))]
        let trace = false;
        let started = Instant::now();
        #[cfg(gpu_metal)]
        let base_len = cache.position;
        #[cfg(gpu_metal)]
        let resident = self.prefix_extend_resident_available()
            && self.setup_resident_decode_from_prefill(cache, suffix.len())?;
        #[cfg(not(gpu_metal))]
        let resident = false;
        #[cfg(test)]
        record_prefix_extend(suffix.len(), resident);
        let setup_elapsed = started.elapsed();
        // Without an arena the per-op forward processes the whole suffix at once, as before.
        let chunk = if resident {
            prefix_extend_rows()
        } else {
            suffix.len()
        };
        let hidden = self.final_norm.data().len();
        let mut states = Vec::with_capacity(suffix.len() * hidden);
        #[allow(unused_mut)] // Mutated only by the DFlash capture (devtools).
        let mut captures =
            layer_ids.map(|ids| Vec::with_capacity(suffix.len() * ids.len() * hidden));
        for part in suffix.chunks(chunk) {
            match layer_ids {
                #[cfg(feature = "devtools")]
                Some(ids) => {
                    let (part_states, part_hidden) =
                        self.next_final_states_batched_with_layer_capture(cache, part, ids)?;
                    states.extend_from_slice(part_states.data());
                    if let Some(captures) = captures.as_mut() {
                        captures.extend_from_slice(part_hidden.data());
                    }
                }
                #[cfg(not(feature = "devtools"))]
                Some(_) => {
                    return Err(InferError::Config(
                        "layer captures outside devtools".to_string(),
                    ));
                }
                None => {
                    let part_states = self.next_final_states_batched(cache, part)?;
                    states.extend_from_slice(part_states.data());
                }
            }
        }
        let forward_elapsed = started.elapsed() - setup_elapsed;
        #[cfg(gpu_metal)]
        if resident {
            self.release_suffix_arena(cache, base_len)?;
        }
        if trace {
            stderrln!(
                "prefix_extend rows={} resident={resident} setup_ms={} forward_ms={} readback_ms={}",
                suffix.len(),
                setup_elapsed.as_millis(),
                forward_elapsed.as_millis(),
                (started.elapsed() - setup_elapsed - forward_elapsed).as_millis()
            );
        }
        let states = if all_states {
            Tensor::from_vec(vec![suffix.len(), hidden], states)?
        } else {
            Tensor::row(states[states.len() - hidden..].to_vec())?
        };
        let captures = captures
            .zip(layer_ids)
            .map(|(data, ids)| Tensor::from_vec(vec![suffix.len(), ids.len() * hidden], data))
            .transpose()?;
        Ok((
            states,
            captures.map(|hidden| {
                PrefixCaptures::new(layer_ids.unwrap_or_default(), capture_from, hidden)
            }),
        ))
    }

    /// True if the extension of a prefix can go through the resident row
    /// path: flag set, full resident decode supported (flags, Metal,
    /// layers) and output attention gate, required by the batched
    /// verification of the dense full-attn layers. The setup's memory guard remains,
    /// evaluated at arena allocation.
    #[cfg(gpu_metal)]
    pub(super) fn prefix_extend_resident_available(&self) -> bool {
        prefix_extend_resident_enabled()
            && self.config.attn_output_gate
            && self.supports_resident_full_decode()
    }

    /// Releases the temporary arena of an extension: the K/V rows added since
    /// `base_len` are read back to the CPU cache, the GPU state is returned. The cache
    /// becomes an ordinary CPU cache again, at `position` rows per full-attn layer.
    #[cfg(gpu_metal)]
    fn release_suffix_arena(&self, cache: &mut CausalDecoderCache, base_len: usize) -> Result<()> {
        for (index, layer_cache) in cache.layers.iter_mut().enumerate() {
            let Some(full) = layer_cache.full.take() else {
                continue;
            };
            let kv_dim = full.kv_dim();
            if layer_cache.keys.len() != base_len * kv_dim {
                return Err(InferError::Dimension(format!(
                    "resident extension layer {index}: CPU KV {} rows, expected {base_len}",
                    layer_cache.keys.len() / kv_dim.max(1)
                )));
            }
            let rows = full.len().saturating_sub(base_len);
            if rows > 0 {
                let (keys, values) = full.read_rows(base_len, rows)?;
                layer_cache.keys.push_owned(keys);
                layer_cache.values.push_owned(values);
            }
            if layer_cache.keys.len() != cache.position * kv_dim {
                return Err(InferError::Dimension(format!(
                    "resident extension layer {index}: {} rows read back, position {}",
                    layer_cache.keys.len() / kv_dim.max(1),
                    cache.position
                )));
            }
        }
        cache.resident = None;
        Ok(())
    }

    #[cfg(gpu_metal)]
    fn snapshot_prefix_cache_linear_metal(
        &self,
        cache: &CausalDecoderCache,
    ) -> Result<Vec<Option<crate::metal_backend::LinearAttentionMetalState>>> {
        let states = cache
            .layers
            .iter()
            .map(|layer| layer.linear.metal_state())
            .collect::<Vec<_>>();
        if states.iter().all(Option::is_none) {
            return Ok(Vec::new());
        }
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Err(InferError::Config(
                "prefix-cache Metal without Metal executor".to_string(),
            ));
        };
        metal.snapshot_linear_attn_states(&states)
    }

    #[cfg(gpu_metal)]
    fn copy_prefix_cache_linear_metal(
        &self,
        states: &[Option<crate::metal_backend::LinearAttentionMetalState>],
    ) -> Result<Vec<Option<crate::metal_backend::LinearAttentionMetalState>>> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Err(InferError::Config(
                "prefix-cache Metal without Metal executor".to_string(),
            ));
        };
        let state_refs = states.iter().map(Option::as_ref).collect::<Vec<_>>();
        metal.snapshot_linear_attn_states(&state_refs)
    }

    #[cfg(gpu_metal)]
    pub(super) fn restore_prefix_cache_linear_metal(
        &self,
        cache: &mut CausalDecoderCache,
        snapshots: Vec<Option<crate::metal_backend::LinearAttentionMetalState>>,
    ) -> Result<()> {
        if snapshots.is_empty() {
            return Ok(());
        }
        if snapshots.len() != cache.layers.len() {
            return Err(InferError::Dimension(format!(
                "prefix-cache Metal: snapshots={} couches={}",
                snapshots.len(),
                cache.layers.len()
            )));
        }
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Err(InferError::Config(
                "prefix-cache Metal without Metal executor".to_string(),
            ));
        };
        for (layer, snapshot) in cache.layers.iter_mut().zip(snapshots) {
            layer.linear.restore_metal_state_snapshot(metal, snapshot)?;
        }
        Ok(())
    }

    pub(super) fn prefix_cache_put(
        &self,
        prompt: &[usize],
        state: &(CausalDecoderCache, Tensor),
        mtp_history: Option<&LayerKvCache>,
        captures: Option<&PrefixCaptures>,
    ) -> Result<()> {
        self.prefix_cache_put_with(prompt, state, mtp_history, captures, true)
    }

    /// Like [`Self::prefix_cache_put`]; without `supersede`, the entries whose
    /// prompt is a prefix stay in the cache even if the state copied their
    /// K/V: the entry of a full prompt (exact hits) is added to its anchor
    /// (extensions) instead of replacing it.
    fn prefix_cache_put_with(
        &self,
        prompt: &[usize],
        state: &(CausalDecoderCache, Tensor),
        mtp_history: Option<&LayerKvCache>,
        captures: Option<&PrefixCaptures>,
        supersede: bool,
    ) -> Result<()> {
        // A shared disk hit can extend even with the decoder RAM cache off.
        // The disk authorization check belongs only to snapshot_request.
        if PrefixDiskSession::sharing() && !prefix_cache_enabled() {
            return Ok(());
        }
        let capacity = prefix_cache_capacity()?;
        if capacity == 0 {
            return Ok(());
        }
        let max_bytes = crate::runtime_flags::prefix_cache_max_bytes()?;
        #[cfg(gpu_metal)]
        let linear_metal = self.snapshot_prefix_cache_linear_metal(&state.0)?;
        let mut cache = self
            .prefix_cache
            .lock()
            .map_err(|_| InferError::Config("prefix cache poisoned".to_string()))?;
        // An identical entry already seeded keeps its history (and its DFlash
        // captures) if the new state comes from another path.
        let mut mtp_history = mtp_history.cloned();
        let mut captures = captures.cloned();
        if let Some(index) = cache
            .entries
            .iter()
            .position(|entry| entry.tokens == prompt)
        {
            let previous = cache.entries.remove(index);
            mtp_history = mtp_history.or(previous.mtp_history);
            captures = captures.or(previous.captures);
        }
        if supersede {
            cache.remove_superseded(prompt, &state.0);
        }
        cache.entries.insert(
            0,
            PrefixCacheEntry {
                tokens: prompt.to_vec(),
                cache: state.0.clone(),
                final_state: state.1.clone(),
                mtp_history,
                captures,
                #[cfg(gpu_metal)]
                linear_metal,
            },
        );
        cache.entries.truncate(capacity);
        cache.enforce_byte_cap(max_bytes);
        Ok(())
    }

    pub(crate) fn prefill_cache_state_tokenwise(
        &self,
        prompt: &[usize],
    ) -> Result<(CausalDecoderCache, Tensor)> {
        let mut cache = self.empty_cache();
        let mut last_state = None;
        for token_id in prompt {
            last_state = Some(self.next_final_state_cached(&mut cache, *token_id)?);
        }
        let state =
            last_state.ok_or_else(|| InferError::Dimension("empty prompt token".to_string()))?;
        Ok((cache, state))
    }

    fn prefill_cache_state_batched(
        &self,
        prompt: &[usize],
    ) -> Result<(CausalDecoderCache, Tensor)> {
        #[cfg(gpu_metal)]
        if let Some(state) = self.prefill_cache_state_metal_resident(prompt)? {
            return Ok(state);
        }
        // NOTE: the hidden `[seq, hidden]` returned for the tests is moved, not
        // copied: it is dropped here as it was dropped at the end of the function.
        self.prefill_cache_state_batched_per_op(prompt)
            .map(|(cache, _, final_state)| (cache, final_state))
    }

    /// Per-op batched prefill, without the resident path; also returns the unnormed
    /// hidden `[seq, hidden]` of the last chunk (test oracle).
    pub(in crate::decoder) fn prefill_cache_state_batched_per_op(
        &self,
        prompt: &[usize],
    ) -> Result<(CausalDecoderCache, Tensor, Tensor)> {
        let chunk_size = prefill_chunk_size();
        if chunk_size > 0 && chunk_size < prompt.len() {
            return self.prefill_cache_state_batched_chunked(prompt, chunk_size);
        }
        let runtime = self.forward_runtime();
        let mut cache = self.empty_cache();
        let mut hidden = self.embed_scaled(prompt)?;
        #[cfg(feature = "devtools")]
        crate::devtools::layer_dump::record("embeddings", &hidden)?;
        for (layer_index, layer) in self.layers.iter().enumerate() {
            #[cfg(all(test, gpu_metal, feature = "devtools"))]
            if self.config.is_gemma4 {
                crate::metal_backend::ops::shadow::layer(layer_index);
            }
            #[cfg(feature = "devtools")]
            let _capture = crate::devtools::layer_dump::enter_layer(layer_index);
            #[cfg(feature = "devtools")]
            crate::devtools::layer_dump::record("input", &hidden)?;
            hidden = layer.forward_prefill(
                &self.config,
                &hidden,
                &mut cache.layers[layer_index],
                0,
                runtime,
            )?;
            #[cfg(feature = "devtools")]
            crate::devtools::layer_dump::record("output", &hidden)?;
        }
        cache.position = prompt.len();
        let final_hidden = Tensor::row(hidden.last_row()?.to_vec())?;
        let final_state = rms_norm(&final_hidden, &self.final_norm, self.config.rms_eps)?;
        Ok((cache, hidden, final_state))
    }

    /// Finalized logits of each prompt position (teacher forcing):
    /// row `i` predicts token `i + 1`. Per-op batched prefill in a single
    /// chunk, without prefix cache or resident path.
    ///
    /// # Errors
    ///
    /// Rejects, before any computation, an empty prompt, an architecture without batched
    /// prefill or a prefill split into chunks (`SARAGOSSA_RUST_PREFILL_CHUNK`).
    #[cfg(feature = "devtools")]
    pub fn teacher_forced_logits(&self, prompt: &[usize]) -> Result<Tensor> {
        if prompt.is_empty() || !self.can_prefill_batched() {
            return Err(InferError::Config(
                "teacher forcing: empty prompt or batched prefill unavailable".into(),
            ));
        }
        let chunk_size = prefill_chunk_size();
        if chunk_size > 0 && chunk_size < prompt.len() {
            return Err(InferError::Config(
                "teacher forcing: chunked prefill, disable SARAGOSSA_RUST_PREFILL_CHUNK".into(),
            ));
        }
        let (_, hidden, _) = self.prefill_cache_state_batched_per_op(prompt)?;
        let states = rms_norm(&hidden, &self.final_norm, self.config.rms_eps)?;
        let logits = self
            .lm_head
            .forward_with_runtime(&states, self.forward_runtime())?;
        let shape = logits.shape().to_vec();
        if shape.first() != Some(&prompt.len()) {
            return Err(InferError::Dimension(
                "teacher forcing: one logits row per position expected".into(),
            ));
        }
        // Same softcapping as `finalize_logits`, in place on the [T, V] matrix.
        let mut data = logits.into_data();
        if let Some(softcap) = self.config.final_logit_softcapping.filter(|c| *c > 0.0) {
            for value in &mut data {
                *value = (*value / softcap).tanh() * softcap;
            }
        }
        Tensor::from_vec(shape, data)
    }

    fn prefill_cache_state_batched_chunked(
        &self,
        prompt: &[usize],
        chunk_size: usize,
    ) -> Result<(CausalDecoderCache, Tensor, Tensor)> {
        if chunk_size == 0 {
            return Err(InferError::Dimension(
                "prefill chunk size is zero".to_string(),
            ));
        }
        let runtime = self.forward_runtime();
        let mut cache = self.empty_cache();
        let mut last_hidden = None;
        for chunk in prompt.chunks(chunk_size) {
            let position_offset = cache.current_pos()?;
            let mut hidden = self.embed_scaled(chunk)?;
            #[cfg(feature = "devtools")]
            crate::devtools::layer_dump::record("embeddings", &hidden)?;
            for (layer_index, layer) in self.layers.iter().enumerate() {
                #[cfg(feature = "devtools")]
                let _capture = crate::devtools::layer_dump::enter_layer(layer_index);
                #[cfg(feature = "devtools")]
                crate::devtools::layer_dump::record("input", &hidden)?;
                hidden = layer.forward_prefill(
                    &self.config,
                    &hidden,
                    &mut cache.layers[layer_index],
                    position_offset,
                    runtime,
                )?;
                #[cfg(feature = "devtools")]
                crate::devtools::layer_dump::record("output", &hidden)?;
            }
            cache.position += chunk.len();
            last_hidden = Some(hidden);
        }
        let hidden =
            last_hidden.ok_or_else(|| InferError::Dimension("empty prompt token".to_string()))?;
        let final_hidden = Tensor::row(hidden.last_row()?.to_vec())?;
        let final_state = rms_norm(&final_hidden, &self.final_norm, self.config.rms_eps)?;
        Ok((cache, hidden, final_state))
    }

    #[cfg(test)]
    pub(crate) fn prefill_cache_state_batched_for_test(
        &self,
        prompt: &[usize],
    ) -> Result<(CausalDecoderCache, Tensor)> {
        self.prefill_cache_state_batched(prompt)
    }

    #[cfg(test)]
    pub(crate) fn prefill_cache_state_batched_chunked_for_test(
        &self,
        prompt: &[usize],
        chunk_size: usize,
    ) -> Result<(CausalDecoderCache, Tensor)> {
        self.prefill_cache_state_batched_chunked(prompt, chunk_size)
            .map(|(cache, _, final_state)| (cache, final_state))
    }

    /// Test oracle: unnormed hidden `[seq, hidden]` of all the
    /// positions, through the Metal resident prefill in chunks of `chunk_tokens`
    /// rows if `resident = Some(chunk_tokens)` (0: a single chunk; `None`
    /// if it declines), otherwise through the per-op prefill (CPU for flint).
    ///
    /// # Errors
    ///
    /// Returns an error if the prefill fails.
    #[cfg(all(test, gpu_metal))]
    pub(crate) fn prefill_hidden_for_test(
        &self,
        prompt: &[usize],
        resident: Option<usize>,
    ) -> Result<Option<Tensor>> {
        let Some(chunk_tokens) = resident else {
            return Ok(Some(self.prefill_cache_state_batched_per_op(prompt)?.1));
        };
        self.prefill_resident_cache_hidden_and_captures(
            prompt,
            &[],
            usize::MAX,
            false,
            chunk_tokens,
        )?
        .map(|(_, hidden, _)| hidden.into_tensor(self.final_norm.data().len()))
        .transpose()
    }

    /// Test oracle: outputs `[seq, hidden]` of the first `layers` layers
    /// through the per-op forward (CPU for flint), in order.
    ///
    /// # Errors
    ///
    /// Returns an error if the forward fails.
    #[cfg(all(test, gpu_metal))]
    pub(crate) fn per_op_layer_outputs_for_test(
        &self,
        prompt: &[usize],
        layers: usize,
    ) -> Result<Vec<Tensor>> {
        let runtime = self.forward_runtime();
        let mut cache = self.empty_cache();
        let mut hidden = self.embed_scaled(prompt)?;
        let mut outputs = Vec::with_capacity(layers);
        for (layer_index, layer) in self.layers.iter().enumerate().take(layers) {
            hidden = layer.forward_prefill(
                &self.config,
                &hidden,
                &mut cache.layers[layer_index],
                0,
                runtime,
            )?;
            outputs.push(hidden.clone());
        }
        Ok(outputs)
    }

    /// Captures `[seq, n * hidden]` of the residual stream at the output of the layers
    /// `layer_ids` through the resident prefill (chunks of `chunk_tokens`).
    ///
    /// # Errors
    ///
    /// Returns an error if the prefill fails.
    #[cfg(all(test, gpu_metal))]
    pub(crate) fn prefill_captures_for_test(
        &self,
        prompt: &[usize],
        layer_ids: &[usize],
        chunk_tokens: usize,
    ) -> Result<Option<Tensor>> {
        Ok(self
            .prefill_resident_cache_hidden_and_captures(
                prompt,
                layer_ids,
                usize::MAX,
                false,
                chunk_tokens,
            )?
            .and_then(|(_, _, captures)| {
                captures.map(|captures| Arc::unwrap_or_clone(captures.hidden))
            }))
    }

    /// Test oracle: logits of the rows `rows` of an unnormed hidden
    /// `[seq, hidden]` (final norm then lm_head).
    ///
    /// # Errors
    ///
    /// Returns an error if a row is missing or if the projection fails.
    #[cfg(test)]
    pub(crate) fn logits_of_hidden_rows_for_test(
        &self,
        hidden: &Tensor,
        rows: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        rows.iter()
            .map(|&row| {
                let state = rms_norm(
                    &Tensor::row(hidden.row_slice(row)?.to_vec())?,
                    &self.final_norm,
                    self.config.rms_eps,
                )?;
                Ok(self.logits_from_final_state(&state)?.data().to_vec())
            })
            .collect()
    }

    #[cfg(gpu_metal)]
    fn prefill_cache_state_metal_resident(
        &self,
        prompt: &[usize],
    ) -> Result<Option<(CausalDecoderCache, Tensor)>> {
        // AR path: only needs the last normed state (1st decoded token).
        let Some((cache, final_hidden, _)) = self.prefill_resident_cache_hidden_and_captures(
            prompt,
            &[],
            usize::MAX,
            true,
            crate::runtime_flags::prefill_resident_chunk_tokens(),
        )?
        else {
            return Ok(None);
        };
        let final_hidden = final_hidden.into_tensor(self.final_norm.data().len())?;
        let final_state = rms_norm(&final_hidden, &self.final_norm, self.config.rms_eps)?;
        Ok(Some((cache, final_state)))
    }

    /// Runs the fused resident prefill and returns `(cache, final hidden of
    /// ALL positions)`, pre-norm, rank 2 `[seq, hidden]`.
    ///
    /// This is the shared fast path: the AR wrapper only keeps the last
    /// row, while the MTP prefill (committed history) needs all
    /// the rows to seed the MTP head. `None` = preconditions not met
    /// (per-op fallback of the caller).
    ///
    /// NOTE: not byte-identical to the per-op path on the hybrid 27B (24/4/256):
    /// logits shifted by 0.002 to 0.08 from a 32-token prompt, near-tie
    /// observed at the 17th token of T2 (732 tokens, margin 0.016 against 0.006 in
    /// the other direction). Near-tie class, see `docs/perf/mtp-pairwise.md`.
    ///
    /// # Errors
    ///
    /// Returns an error if the embedding, the resident forward or the cache
    /// construction fails.
    #[cfg(gpu_metal)]
    fn prefill_resident_cache_and_hidden(
        &self,
        prompt: &[usize],
    ) -> Result<Option<(CausalDecoderCache, crate::metal_backend::PrefillKvRows)>> {
        Ok(self
            .prefill_resident_cache_hidden_and_captures(
                prompt,
                &[],
                usize::MAX,
                false,
                crate::runtime_flags::prefill_resident_chunk_tokens(),
            )?
            .map(|(cache, hidden, _)| (cache, hidden)))
    }

    /// Attention spec of the resident prefill for `seq` positions, `None` outside
    /// the resident spine contract (RoPE, per-layer overrides).
    #[cfg(gpu_metal)]
    fn resident_prefill_spec(
        &self,
        seq: usize,
        hidden_dim: usize,
    ) -> Option<crate::metal_backend::PrefillAttentionSpec> {
        let rope_theta = self.config.rope_theta?;
        let head_dim = self.config.head_dim?;
        // Gemma 4 also uses rotate-half. Any other pairing stays outside
        // the fused kernel contract and falls back to the per-op path.
        if self.config.rope_style != RopeStyle::Halves {
            return None;
        }
        // The resident spine carries theta, partial RoPE and per-layer window.
        // The RoPE position scale remains the only override not encoded.
        let has_unsupported_layer_override = self.layers.iter().any(|layer| {
            let AttentionBlock::Full(attention) = &layer.attention else {
                return false;
            };
            if self.config.is_gemma4 {
                attention.rope_position_scale.is_some()
            } else {
                // The flint window goes through the sinks kernel, which carries it;
                // the other non-Gemma 4 windows stay outside the contract if
                // they mask keys of this prefill.
                attention.rope_theta.is_some()
                    || attention.rope_position_scale.is_some()
                    || (attention.sliding_window.is_some_and(|window| window < seq)
                        && attention.sinks.is_none())
            }
        });
        if has_unsupported_layer_override {
            return None;
        }
        Some(crate::metal_backend::PrefillAttentionSpec {
            seq,
            hidden_dim,
            q_heads: self.config.num_attention_heads,
            kv_heads: self.config.num_key_value_heads,
            head_dim,
            rope_dims: self.config.rope_dims.unwrap_or(head_dim),
            rope_frequency_dim: self.config.rope_dims.unwrap_or(head_dim),
            rope_theta,
            attn_scalar: head_dim as f32,
            window: None,
            k_eq_v: false,
            value_norm: false,
            eps: self.config.rms_eps,
        })
    }

    /// CPU embedding of the tokens of a resident prefill, `None` when the Metal
    /// gather was verified byte for byte against the CPU at warmup
    /// (`warmup_and_release_cpu_weights`): the prefill then embeds each
    /// chunk on the GPU, with no CPU `[seq, hidden]` nor its copy (see
    /// [`Self::prefill_input`]).
    #[cfg(gpu_metal)]
    fn prefill_hidden(&self, tokens: &[usize]) -> Result<Option<Tensor>> {
        if self.runtime.embed_gather_byte_exact {
            Ok(None)
        } else {
            self.embed_scaled(tokens).map(Some)
        }
    }

    /// Input of the resident prefill: the stream embedded on the CPU if it exists, otherwise
    /// the tokens, embedded by the already verified Metal gather.
    #[cfg(gpu_metal)]
    fn prefill_input<'a>(
        &'a self,
        tokens: &'a [usize],
        hidden: Option<&'a Tensor>,
    ) -> crate::metal_backend::PrefillInput<'a> {
        hidden.map_or(
            crate::metal_backend::PrefillInput::Tokens {
                ids: tokens,
                embedding: &self.embed_tokens,
                scale: self.config.embed_scale.unwrap_or(1.0),
                recast_bf16: self.config.is_qwen && qwen_embed_bf16_enabled(),
            },
            crate::metal_backend::PrefillInput::Hidden,
        )
    }

    /// Same resident prefill, capturing the residual stream at the output of the
    /// layers `capture_layer_ids` (`[kept, n * hidden]`, see the DFlash drafter),
    /// bounded to `keep_rows` and accompanied by their absolute start position.
    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn prefill_resident_cache_hidden_and_captures(
        &self,
        prompt: &[usize],
        capture_layer_ids: &[usize],
        keep_rows: usize,
        last_row_only: bool,
        chunk_tokens: usize,
    ) -> Result<
        Option<(
            CausalDecoderCache,
            crate::metal_backend::PrefillKvRows,
            Option<PrefixCaptures>,
        )>,
    > {
        self.prefill_resident_cache_hidden_captures_and_mtp(
            prompt,
            capture_layer_ids,
            keep_rows,
            last_row_only,
            chunk_tokens,
            None,
            None,
        )
    }

    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal prefill: captures, MTP seed and positions supplied independently"
    )]
    pub(super) fn prefill_resident_cache_hidden_captures_and_mtp(
        &self,
        prompt: &[usize],
        capture_layer_ids: &[usize],
        keep_rows: usize,
        last_row_only: bool,
        chunk_tokens: usize,
        mtp_seed: Option<&mut crate::metal_backend::MtpPrefillSeed<'_>>,
        supplied: Option<(&Tensor, &[[usize; 3]])>,
    ) -> Result<
        Option<(
            CausalDecoderCache,
            crate::metal_backend::PrefillKvRows,
            Option<PrefixCaptures>,
        )>,
    > {
        // `resident_metal` and not `forward_runtime`: flint (sinks, NoPE, sigmoid
        // MoE) has its resident prefill kernels, no per-op Metal.
        // `prefill_moe_layer` rejects each layer outside this contract.
        let Some(metal) = self.resident_metal() else {
            return Ok(None);
        };
        // Model that only the resident paths cover (flint): its CPU fallback
        // is ~500x slower, so it is never silent.
        let resident_only = self.config.metal_unsupported_reason().is_some();
        if !prefill_resident_enabled() {
            return self.resident_prefill_ineligible("SARAGOSSA_RUST_PREFILL_RESIDENT=0");
        }
        if self.config.is_gemma4
            && !crate::runtime_flags::prefill_resident_gemma4_eligible(prompt.len())
        {
            let max_tokens = crate::runtime_flags::prefill_resident_gemma4_max_tokens();
            if prefill_resident_gemma4_enabled() && trace_prefill_enabled() {
                stderrln!(
                    "resident prefill Gemma 4 ineligible: tokens={} > \
                         SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4_MAX_TOKENS={max_tokens}; per-op",
                    prompt.len()
                );
            }
            return Ok(None);
        }
        self.ensure_prompt_within_prefill_cap(prompt.len())?;
        self.ensure_cold_prefill_kv_fits(prompt.len())?;
        let Some(spec) = self.resident_prefill_spec(prompt.len(), self.final_norm.data().len())
        else {
            return self.resident_prefill_ineligible("attention spec outside the contract");
        };
        let hidden = if supplied.is_none() {
            self.prefill_hidden(prompt)?
        } else {
            None
        };
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let Some(prefill_layer) = layer.prefill_moe_layer(&self.config, spec) else {
                return self.resident_prefill_ineligible("layer outside the resident contract");
            };
            layers.push(prefill_layer);
        }
        match metal.qwen_moe_prefill_resident_with_mtp(
            supplied.map_or_else(
                || self.prefill_input(prompt, hidden.as_ref()),
                |(hidden, positions)| {
                    crate::metal_backend::PrefillInput::PositionedHidden(hidden, positions)
                },
            ),
            &layers,
            spec,
            self.config.max_position_embeddings,
            capture_layer_ids,
            keep_rows,
            chunk_tokens,
            None,
            last_row_only,
            mtp_seed,
        ) {
            Ok((final_hidden, layer_states, captures)) => {
                let captures = captures.map(|captures| {
                    PrefixCaptures::new(capture_layer_ids, captures.from, captures.hidden)
                });

                if layer_states.len() != self.layers.len() {
                    return Err(InferError::Dimension(format!(
                        "resident prefill layer states={} expected={}",
                        layer_states.len(),
                        self.layers.len()
                    )));
                }
                let mut cache = self.empty_cache();
                for ((layer_cache, prefill_layer), layer_state) in
                    cache.layers.iter_mut().zip(layers.iter()).zip(layer_states)
                {
                    match layer_state {
                        crate::metal_backend::PrefillResidentLayerCache::Full {
                            key,
                            value,
                            kv_dim,
                            base,
                            ..
                        } => {
                            let layer_spec = prefill_layer.attention_spec;
                            let layout = AttentionLayout {
                                num_attention_heads: layer_spec.q_heads,
                                num_key_value_heads: layer_spec.kv_heads,
                                head_dim: layer_spec.head_dim,
                                rope_dims: layer_spec.rope_dims,
                                attn_scalar: layer_spec.attn_scalar,
                                sliding_window: layer_spec.window,
                            };
                            layer_cache.append_prefill(key, value, kv_dim, base, &layout)?;
                        }
                        crate::metal_backend::PrefillResidentLayerCache::Linear { state } => {
                            layer_cache
                                .linear
                                .restore_metal_state_snapshot(metal, Some(state))?;
                        }
                    }
                }
                cache.position = prompt.len();
                Ok(Some((cache, final_hidden, captures)))
            }
            // A Gemma 4 or flint resident error must not hide a
            // broken kernel behind a much slower CPU prefill.
            Err(error) if resident_only || self.config.is_gemma4 || supplied.is_some() => {
                Err(error)
            }
            Err(error) => {
                crate::thermal_guard::check_fallback(&error)?;
                if trace_prefill_enabled() {
                    stderrln!("resident prefill fallback: {error}");
                }
                Ok(None)
            }
        }
    }

    /// Rejects a flint prompt of `tokens` positions above the resident
    /// prefill ceiling (`SARAGOSSA_RUST_FLINT_PREFILL_MAX_TOKENS`, otherwise derived
    /// from the available memory). To be called
    /// before any work: serve checks it before looking up or building
    /// its prefix blocks. No effect outside flint or without resident prefill.
    ///
    /// # Errors
    ///
    /// Returns a configuration error if the prompt exceeds the ceiling.
    pub fn ensure_prompt_within_prefill_cap(&self, tokens: usize) -> Result<()> {
        #[cfg(gpu_metal)]
        {
            if let Some(max_tokens) = self.flint_prefill_max_tokens() {
                if tokens > max_tokens {
                    return Err(InferError::Config(format!(
                        "flint prompt of {tokens} tokens above the prefill ceiling of \
                         {max_tokens} (SARAGOSSA_RUST_FLINT_PREFILL_MAX_TOKENS)"
                    )));
                }
            }
        }
        #[cfg(not(gpu_metal))]
        let _ = tokens;
        Ok(())
    }

    /// Under memory guard, rejects the cold prefill of `tokens` tokens whose
    /// K/V (bf16 lower bound) exceeds the remaining budget: an explicit
    /// error rather than swap or the process dying in the middle of the prefill.
    /// A shared prefill includes the private suffix. The Metal backend also
    /// checks the storage precision, in-place readback and any prefix copy.
    fn ensure_cold_prefill_kv_fits(&self, tokens: usize) -> Result<()> {
        if let Some(guard) = self.memory_guard.as_ref() {
            guard
                .check_allocation(self.cold_prefill_kv_bytes(tokens))
                .map_err(InferError::MemoryGuard)?;
        }
        Ok(())
    }

    /// K/V (bf16 lower bound) of a cold prefill of `tokens` tokens.
    pub fn cold_prefill_kv_bytes(&self, tokens: usize) -> u64 {
        let layers = self
            .plan
            .layers
            .iter()
            .filter_map(|layer| match &layer.mixer {
                super::layer_plan::MixerPlan::Full(full) => {
                    full.kv_dim.map(|kv_dim| (kv_dim, full.sliding_window))
                }
                super::layer_plan::MixerPlan::Linear => None,
            });
        crate::memory_guard::prompt_kv_bytes(tokens, layers, 2)
    }

    /// Flint prompt ceiling, `None` outside flint or without resident prefill.
    #[cfg(gpu_metal)]
    pub(crate) fn flint_prefill_max_tokens(&self) -> Option<usize> {
        const MIN_TOKENS: usize = 4096;
        // Historical ceiling of the flint memory guard, independent of the K/V reserve.
        const MAX_TOKENS: usize = 262_144;
        const SCRATCH_RESERVE_BYTES: u64 = 2 << 30;
        // f32 K/V of the prefill plus bf16 decode arena.
        const KV_BYTES_PER_VALUE: usize = 4 + 2;
        let metal = self.resident_metal()?;
        if self.config.metal_unsupported_reason().is_none() || !prefill_resident_enabled() {
            return None;
        }
        if let Some(max_tokens) = crate::runtime_flags::flint_prefill_max_tokens_override() {
            return Some(max_tokens);
        }
        Some(*self.runtime.flint_prefill_cap.get_or_init(|| {
            let device = metal.device();
            // At the first prefill, the process footprint is made of the weights.
            // `current_allocated_size` alone does not see all of them (zero-copy
            // Metal buffers on the shard mmap): take the larger of the two.
            let weights = crate::memory_guard::process_footprint_bytes()
                .unwrap_or(0)
                .max(device.current_allocated_size());
            let free = device
                .recommended_max_working_set_size()
                .saturating_sub(weights)
                .saturating_sub(SCRATCH_RESERVE_BYTES);
            // A sliding sinks layer bounded to its window keeps a buffer
            // of `2 × window + chunk` rows, outside the per-token cost, if the
            // prefill is really chunked: without chunks
            // (`SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK=0`, timestamps GPU),
            // its buffer covers the whole prompt and counts per token.
            let chunk = crate::runtime_flags::prefill_resident_chunk_tokens();
            let chunked = metal.prefill_window_kv()
                && chunk > 0
                && !crate::runtime_flags::gpu_timestamps_enabled();
            let (mut bytes_per_token, mut fixed_bytes) = (0_usize, 0_usize);
            for index in (0..self.layers.len())
                .filter(|&index| self.plan.layers[index].resident_full)
            {
                let Ok(kv_dim) = self.plan.layers[index].resident.kv_dim() else {
                    continue;
                };
                let row_bytes = 2 * kv_dim * KV_BYTES_PER_VALUE;
                let window = self.plan.layers[index].resident.sliding_window.filter(|_| {
                    chunked
                        && matches!(
                            self.layers.get(index).map(|layer| &layer.attention),
                            Some(AttentionBlock::Full(attention)) if attention.sinks.is_some()
                        )
                });
                match window {
                    Some(window) => {
                        let rows = window.saturating_mul(2).saturating_add(chunk);
                        fixed_bytes = fixed_bytes.saturating_add(row_bytes.saturating_mul(rows));
                    }
                    None => bytes_per_token = bytes_per_token.saturating_add(row_bytes),
                }
            }
            let free = free.saturating_sub(u64::try_from(fixed_bytes).unwrap_or(u64::MAX));
            let bytes_per_token = bytes_per_token.max(1);
            let cap = usize::try_from(free / bytes_per_token as u64)
                .unwrap_or(MAX_TOKENS)
                .clamp(MIN_TOKENS, MAX_TOKENS);
            if trace_prefill_enabled() {
                stderrln!(
                    "flint_prefill_cap working_set={} weights={weights} bytes_per_token={bytes_per_token} fixed_bytes={fixed_bytes} cap={cap}",
                    device.recommended_max_working_set_size()
                );
            }
            cap
        }))
    }

    /// Ineligible resident prefill: silent per-op fallback (Qwen, Gemma),
    /// except for a model that only the resident paths cover (flint),
    /// whose CPU prefill is ~500x slower: warning once per
    /// process.
    #[cfg(gpu_metal)]
    fn resident_prefill_ineligible<T>(&self, reason: &str) -> Result<Option<T>> {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if self.config.metal_unsupported_reason().is_some()
            && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            stderrln!(
                "saragossa: flint Metal prefill unavailable ({reason}): falling back to the \
                 CPU prefill, about 500 times slower"
            );
        }
        Ok(None)
    }

    /// Runs the resident gate without hiding the path chosen by the oracle.
    #[cfg(all(test, gpu_metal))]
    pub(crate) fn prefill_cache_state_metal_resident_for_test(
        &self,
        prompt: &[usize],
    ) -> Result<Option<(CausalDecoderCache, Tensor)>> {
        self.prefill_cache_state_metal_resident(prompt)
    }

    /// Diagnostic ablation: only the global d512 layers go
    /// per-op. The control keeps all layers resident, one per submission.
    #[cfg(all(test, gpu_metal))]
    pub(crate) fn prefill_gemma4_global_ablation_for_test(
        &self,
        prompt: &[usize],
        global_per_op: bool,
    ) -> Result<(CausalDecoderCache, Tensor)> {
        let metal = self
            .resident_metal()
            .ok_or_else(|| InferError::Config("Gemma 4 ablation: Metal required".into()))?;
        let spec = self
            .resident_prefill_spec(prompt.len(), self.final_norm.data().len())
            .ok_or_else(|| InferError::Config("Gemma 4 ablation: spec refused".into()))?;
        let mut hidden = self.embed_scaled(prompt)?;
        let mut cache = self.empty_cache();
        let mut per_op_layers = 0;
        for (index, layer) in self.layers.iter().enumerate() {
            let prefill_layer = layer
                .prefill_moe_layer(&self.config, spec)
                .ok_or_else(|| InferError::Config("Gemma 4 ablation: layer refused".into()))?;
            let layer_spec = prefill_layer.attention_spec;
            if global_per_op && layer_spec.head_dim == 512 && layer_spec.window.is_none() {
                hidden = layer.forward_prefill(
                    &self.config,
                    &hidden,
                    &mut cache.layers[index],
                    0,
                    self.forward_runtime(),
                )?;
                per_op_layers += 1;
            } else {
                let (output, states) =
                    metal.qwen_moe_prefill_resident(&hidden, &[prefill_layer], layer_spec)?;
                assert_eq!(states.len(), 1);
                for state in states {
                    let crate::metal_backend::PrefillResidentLayerCache::Full {
                        key,
                        value,
                        kv_dim,
                        base,
                        ..
                    } = state
                    else {
                        return Err(InferError::Config(
                            "Gemma 4 ablation: full cache expected".into(),
                        ));
                    };
                    let layout = AttentionLayout {
                        num_attention_heads: layer_spec.q_heads,
                        num_key_value_heads: layer_spec.kv_heads,
                        head_dim: layer_spec.head_dim,
                        rope_dims: layer_spec.rope_dims,
                        attn_scalar: layer_spec.attn_scalar,
                        sliding_window: layer_spec.window,
                    };
                    cache.layers[index].append_prefill(key, value, kv_dim, base, &layout)?;
                }
                hidden = output;
            }
        }
        eprintln!("Gemma4 ablation global_per_op={global_per_op} per_op_layers={per_op_layers}");
        assert_eq!(per_op_layers > 0, global_per_op);
        cache.position = prompt.len();
        let final_hidden = Tensor::row(hidden.last_row()?.to_vec())?;
        let state = rms_norm(&final_hidden, &self.final_norm, self.config.rms_eps)?;
        Ok((cache, state))
    }

    pub(in crate::decoder) fn can_prefill_batched(&self) -> bool {
        let linear_enabled = prefill_linear_batched_enabled();
        self.layers
            .iter()
            .all(|layer| layer.supports_batched_prefill(linear_enabled))
    }

    #[cfg(test)]
    pub(crate) fn generate_greedy_full_with_options(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
    ) -> Result<Vec<usize>> {
        if prompt.is_empty() {
            return Err(InferError::Dimension("empty prompt token".to_string()));
        }
        let mut tokens = prompt.to_vec();
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut sampler = DeterministicSampler::new(options.seed);
        for _ in 0..max_new_tokens {
            let logits = self.next_logits(&tokens)?;
            let token = sample_token_top_k_top_p(
                logits.as_row()?,
                options.temperature,
                options.top_p,
                options.top_k,
                &mut sampler,
            )?;
            if options.stop_token_ids.contains(&token) {
                break;
            }
            tokens.push(token);
            generated.push(token);
            if generated_matches_stop_sequence(&generated, &options.stop_sequences) {
                break;
            }
        }
        Ok(generated)
    }
}

/// End (index included) of the first stop sequence completed at a position
/// `>= from` of `generated`. The window of each test reaches back before `from`:
/// a sequence straddling already swept tokens is found.
fn first_stop_end(
    generated: &[usize],
    from: usize,
    stop_sequences: &[Vec<usize>],
) -> Option<usize> {
    if stop_sequences.is_empty() {
        return None;
    }
    (from..generated.len())
        .find(|&end| generated_matches_stop_sequence(&generated[..=end], stop_sequences))
}

/// Tells whether `generated` ends with a non-empty stop sequence.
pub(in crate::decoder) fn generated_matches_stop_sequence(
    generated: &[usize],
    stop_sequences: &[Vec<usize>],
) -> bool {
    stop_sequences
        .iter()
        .any(|sequence| !sequence.is_empty() && generated.ends_with(sequence))
}

#[cfg(all(gpu_metal, feature = "devtools"))]
fn diff_stats_same_len(left: &[f32], right: &[f32]) -> Result<(f32, f32)> {
    if left.len() != right.len() {
        return Err(InferError::Dimension(format!(
            "diff len left={} right={}",
            left.len(),
            right.len()
        )));
    }
    if left.is_empty() {
        return Ok((0.0, 0.0));
    }
    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f32;
    for (a, b) in left.iter().zip(right) {
        let diff = (a - b).abs();
        max_abs = max_abs.max(diff);
        sum_abs += diff;
    }
    Ok((max_abs, sum_abs / left.len() as f32))
}

#[cfg(any(feature = "devtools", gpu_metal))]
fn validate_capture_layer_ids(layer_ids: &[usize], layer_count: usize) -> Result<()> {
    if layer_ids.is_empty() {
        return Err(InferError::Config(
            "hidden capture without target layer".to_string(),
        ));
    }
    for (offset, layer_id) in layer_ids.iter().copied().enumerate() {
        if layer_id >= layer_count {
            return Err(InferError::Dimension(format!(
                "hidden capture layer {layer_id} outside decoder layers={layer_count}"
            )));
        }
        if layer_ids[..offset].contains(&layer_id) {
            return Err(InferError::Config(format!(
                "hidden capture duplicated layer: {layer_id}"
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "devtools")]
fn capture_layer_output(
    layer_ids: &[usize],
    layer_index: usize,
    hidden: &Tensor,
    captures: &mut [Option<Tensor>],
) {
    for (slot, target) in layer_ids.iter().copied().enumerate() {
        if target == layer_index {
            captures[slot] = Some(hidden.clone());
        }
    }
}

#[cfg(feature = "devtools")]
fn l2_norm(values: &[f32]) -> f32 {
    values.iter().map(|value| value * value).sum::<f32>().sqrt()
}

#[cfg(feature = "devtools")]
fn json_f32_prefix(values: &[f32], limit: usize) -> String {
    let items = values
        .iter()
        .take(limit)
        .map(|value| format!("{value:.8}"))
        .collect::<Vec<_>>();
    format!("[{}]", items.join(","))
}

#[cfg(feature = "devtools")]
fn top_logits(values: &[f32], limit: usize) -> Vec<(usize, f32)> {
    let mut top = Vec::with_capacity(limit.min(values.len()));
    for (index, value) in values.iter().copied().enumerate() {
        if top.len() < limit {
            top.push((index, value));
            sort_top_logits(&mut top);
        } else if let Some((_, last_value)) = top.last().copied() {
            if value > last_value {
                let last = top.len() - 1;
                top[last] = (index, value);
                sort_top_logits(&mut top);
            }
        }
    }
    top
}

#[cfg(feature = "devtools")]
fn sort_top_logits(values: &mut [(usize, f32)]) {
    values.sort_by(|left, right| {
        right
            .1
            .partial_cmp(&left.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.0.cmp(&right.0))
    });
}

#[cfg(feature = "devtools")]
fn json_top_logits(values: &[(usize, f32)]) -> String {
    let items = values
        .iter()
        .map(|(index, value)| format!("{{\"token\":{index},\"logit\":{value:.8}}}"))
        .collect::<Vec<_>>();
    format!("[{}]", items.join(","))
}

#[cfg(feature = "devtools")]
fn concat_layer_captures(
    captures: Vec<Option<Tensor>>,
    expected_rows: usize,
    hidden_dim: usize,
) -> Result<Tensor> {
    let capture_count = captures.len();
    let output_cols = capture_count
        .checked_mul(hidden_dim)
        .ok_or_else(|| InferError::Shape("hidden capture columns overflow".to_string()))?;
    let mut out = vec![0.0_f32; expected_rows * output_cols];
    for (capture_index, capture) in captures.into_iter().enumerate() {
        let capture = capture.ok_or_else(|| {
            InferError::Config(format!("hidden capture missing index={capture_index}"))
        })?;
        let (rows, cols) = capture.as_matrix()?;
        if rows != expected_rows || cols != hidden_dim {
            return Err(InferError::Dimension(format!(
                "hidden capture {:?}, expected [{expected_rows},{hidden_dim}]",
                capture.shape()
            )));
        }
        for row in 0..expected_rows {
            let src_base = row * hidden_dim;
            let dst_base = row * output_cols + capture_index * hidden_dim;
            out[dst_base..dst_base + hidden_dim]
                .copy_from_slice(&capture.data()[src_base..src_base + hidden_dim]);
        }
    }
    Tensor::from_vec(vec![expected_rows, output_cols], out)
}

/// DFlash captures of an entry extended by those of its suffix; `None`
/// if one is missing (entry without captures, no drafter loaded) or if the
/// stitching fails: the MTP or AR request does not depend on them, the entry is then
/// written without captures and the next DFlash turn will redo its prefill.
pub(super) fn carry_captures(
    prefix: Option<PrefixCaptures>,
    suffix: Option<PrefixCaptures>,
    keep: Option<(Vec<usize>, usize)>,
    cached_len: usize,
    prompt_len: usize,
) -> Option<PrefixCaptures> {
    #[cfg(feature = "devtools")]
    if let (Some(prefix), Some(suffix), Some((_, rows))) = (prefix, suffix, keep) {
        return stitch_captures(prefix, suffix, cached_len, prompt_len, rows)
            .map_err(|error| stderrln!("DFlash captures dropped at the extension: {error}"))
            .ok();
    }
    #[cfg(not(feature = "devtools"))]
    let _ = (prefix, suffix, keep, cached_len, prompt_len);
    None
}

/// Stitches contiguous captures, or keeps the suffix if it already covers the tail.
/// The absolute bounds must match the requested cache and prompt.
#[cfg(feature = "devtools")]
pub(super) fn stitch_captures(
    prefix: PrefixCaptures,
    suffix: PrefixCaptures,
    cached_len: usize,
    prompt_len: usize,
    keep_rows: usize,
) -> Result<PrefixCaptures> {
    let (prefix_rows, prefix_cols) = prefix.hidden.as_matrix()?;
    let (suffix_rows, suffix_cols) = suffix.hidden.as_matrix()?;
    if prefix.from.checked_add(prefix_rows) != Some(cached_len) {
        return Err(InferError::Dimension(format!(
            "prefix captures: from={} + rows={prefix_rows}, expected {cached_len}",
            prefix.from
        )));
    }
    if suffix.from < cached_len || suffix.from.checked_add(suffix_rows) != Some(prompt_len) {
        return Err(InferError::Dimension(format!(
            "suffix captures: from={} + rows={suffix_rows}, expected {cached_len}..{prompt_len}",
            suffix.from
        )));
    }
    if prefix.layer_ids != suffix.layer_ids || prefix_cols != suffix_cols {
        return Err(InferError::Dimension(
            "prefix/suffix captures: incompatible layers or columns".to_string(),
        ));
    }
    // A suffix that covers the window is enough: adopt its captures instead
    // of stacking the prefix only to discard it right away. An already truncated suffix must
    // not be stitched: the intermediate positions are missing. The
    // coverage is still checked below.
    let (from, hidden) = if suffix_rows >= keep_rows.max(1) || suffix.from > cached_len {
        (suffix.from, suffix.hidden)
    } else {
        (
            prefix.from,
            stack_rows(&prefix.hidden, &suffix.hidden)?.into(),
        )
    };
    let captures = PrefixCaptures::tail(&prefix.layer_ids, from, hidden, keep_rows)?;
    let (rows, _) = captures.hidden.as_matrix()?;
    if captures.from.checked_add(rows) != Some(prompt_len)
        || captures.from != prompt_len.saturating_sub(keep_rows.max(1))
    {
        return Err(InferError::Dimension(format!(
            "stitched captures: from={} + rows={rows}, expected tail of {prompt_len} over {keep_rows} rows",
            captures.from
        )));
    }
    Ok(captures)
}

/// Stacks `bottom` under `top` (same columns).
#[cfg(feature = "devtools")]
fn stack_rows(top: &Tensor, bottom: &Tensor) -> Result<Tensor> {
    let (rows_top, cols) = top.as_matrix()?;
    let (rows_bottom, cols_bottom) = bottom.as_matrix()?;
    if cols != cols_bottom {
        return Err(InferError::Dimension(format!(
            "stack rows: columns {cols} against {cols_bottom}"
        )));
    }
    let mut data = Vec::with_capacity((rows_top + rows_bottom) * cols);
    data.extend_from_slice(top.data());
    data.extend_from_slice(bottom.data());
    Tensor::from_vec(vec![rows_top + rows_bottom, cols], data)
}

#[cfg(feature = "devtools")]
fn take_tensor_rows(tensor: &Tensor, rows: usize) -> Result<Tensor> {
    let (total_rows, cols) = tensor.as_matrix()?;
    if rows == 0 || rows > total_rows {
        return Err(InferError::Dimension(format!(
            "take rows={rows} invalid for {:?}",
            tensor.shape()
        )));
    }
    let len = rows
        .checked_mul(cols)
        .ok_or_else(|| InferError::Shape("take rows overflows".to_string()))?;
    Tensor::from_vec(vec![rows, cols], tensor.data()[..len].to_vec())
}

#[cfg(feature = "devtools")]
fn append_tensor_rows(left: &Tensor, right: &Tensor) -> Result<Tensor> {
    let (_, left_cols) = left.as_matrix()?;
    let (_, right_cols) = right.as_matrix()?;
    if left_cols != right_cols {
        return Err(InferError::Dimension(format!(
            "append rows incompatible columns left={:?} right={:?}",
            left.shape(),
            right.shape()
        )));
    }
    let rows = left.shape()[0]
        .checked_add(right.shape()[0])
        .ok_or_else(|| InferError::Shape("append rows overflows".to_string()))?;
    let mut data = Vec::with_capacity(left.data().len() + right.data().len());
    data.extend_from_slice(left.data());
    data.extend_from_slice(right.data());
    Tensor::from_vec(vec![rows, left_cols], data)
}

/// MTP seed blocks: bound the activation memory (fc, k/v); without
/// attention, the per-block cost does not depend on the history.
const SEED_CHUNK: usize = 1024;

/// States of all the prompt positions for the MTP seed.
enum PromptStates {
    /// Normed, in CPU memory.
    Normed(Tensor),
    /// Unnormed final hidden read in place in the resident prefill buffer.
    #[cfg(gpu_metal)]
    Raw(crate::metal_backend::SharedF32Rows),
}

#[cfg(test)]
thread_local! {
    /// Prefix extensions of this thread (reuse oracle): `Some`
    /// during recording, `(suffix tokens, resident path)`.
    pub(super) static PREFIX_EXTEND_TRACE: std::cell::RefCell<Option<Vec<(usize, bool)>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn record_prefix_extend(suffix: usize, resident: bool) {
    PREFIX_EXTEND_TRACE.with(|slot| {
        if let Some(trace) = slot.borrow_mut().as_mut() {
            trace.push((suffix, resident));
        }
    });
}
#[cfg(all(test, feature = "devtools", feature = "vision"))]
#[path = "vision/ab_tests.rs"]
mod vision_ab_tests;
