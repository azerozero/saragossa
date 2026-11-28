//! Génération, préfill et tête MTP du décodeur causal.

#[cfg(all(target_os = "macos", feature = "metal"))]
use crate::runtime_flags::mtp_sampled_enabled;
use crate::sampling::{
    lossless_speculative_sample, lossless_speculative_sample_dense, sample_from_dense_distribution,
    sample_from_token_distribution, softmax, token_distribution_top_k_top_p, TokenDistribution,
};
#[cfg(feature = "devtools")]
use crate::DFlashDraft;

#[cfg(all(target_os = "macos", feature = "metal"))]
use super::attention_ops::AttentionLayout;
use super::attention_ops::{full_attention_append_kv_rows, full_attention_context_cached};
use super::lookup::NgramLookup;
use super::mtp::{concat_row_pair, concat_rows};
use super::mtp_adaptive::AdaptiveDepthController;
use super::state_snapshot::SnapshotMode;
use super::*;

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
        // Séquence commencée avant `from` (2 en position 1, 3 en position 2).
        assert_eq!(first_stop_end(&generated, 2, &stops), Some(2));
        // Fin avant `from` : déjà balayée, la suivante est rendue.
        assert_eq!(first_stop_end(&generated, 3, &stops), Some(5));
        assert_eq!(first_stop_end(&generated, 6, &stops), None);
        // Première fin parmi plusieurs séquences, séquences vides ignorées.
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

#[cfg(all(target_os = "macos", feature = "metal"))]
#[derive(Clone, Copy, Debug)]
struct MtpProfilePoint {
    started: Instant,
    command_buffers: u64,
    wait_ns: u64,
    read_ns: u64,
    dispatches: u64,
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[derive(Clone, Copy, Debug, Default)]
struct MtpProfileBucket {
    calls: u64,
    command_buffers: u64,
    wait_ns: u64,
    read_ns: u64,
    dispatches: u64,
    wall_ns: u128,
}

#[cfg(all(target_os = "macos", feature = "metal"))]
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

#[cfg(all(target_os = "macos", feature = "metal"))]
impl MtpStepProfile {
    fn report(&self, generated: usize, verifications: usize) {
        let denom = generated.max(1) as f64;
        eprintln!(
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
        eprintln!(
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

#[cfg(all(target_os = "macos", feature = "metal"))]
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

#[cfg(all(target_os = "macos", feature = "metal"))]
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

#[cfg(all(target_os = "macos", feature = "metal"))]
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
    /// Token et état suivant le dernier draft quand sa ligne a été vérifiée
    /// (tout accepté) : évite un pas de decode pour le token bonus.
    bonus: Option<(usize, Tensor)>,
}

/// `(états, argmax par ligne, captures résidentes, logits par ligne)`.
type BatchedFinalStates = (
    Tensor,
    Option<Vec<usize>>,
    Option<ResidentVerifyCaptures>,
    Option<Tensor>,
);

/// Distribution d'un draft MTP à T>0 : paires (token, probabilité) filtrées
/// top-k/top-p, ou softmax dense complet quand `top_k = 0` et `top_p = 1`
/// (chemin résident : évite 248k paires par ligne sur Qwen3.5).
enum MtpDraftDistribution {
    Sparse(TokenDistribution),
    Dense(Vec<f32>),
}

/// Vrai quand la distribution n'est ni tronquée ni filtrée : chemin dense.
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

#[cfg(all(target_os = "macos", feature = "metal", feature = "devtools"))]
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

/// Comme [`longest_prefix_entry_index`], limité aux entrées dont la longueur
/// satisfait `usable`.
fn longest_prefix_entry_index_where(
    entries: &[PrefixCacheEntry],
    prompt: &[usize],
    usable: impl Fn(usize) -> bool,
) -> Option<usize> {
    let mut best = None;
    let mut best_len = 0usize;
    for (index, entry) in entries.iter().enumerate() {
        let len = entry.tokens.len();
        if len > best_len && len <= prompt.len() && usable(len) && prompt.starts_with(&entry.tokens)
        {
            best = Some(index);
            best_len = len;
        }
    }
    best
}

struct SpeculativeCacheSnapshot {
    cpu: CausalDecoderCache,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    linear_metal: Vec<Option<crate::metal_backend::LinearAttentionMetalState>>,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    full_lens: Vec<Option<usize>>,
}

#[cfg(all(target_os = "macos", feature = "metal"))]
struct DecodeProfiler {
    snapshot: Option<(u64, u64, u64, u64)>,
    site_snapshot:
        Option<std::collections::HashMap<crate::metal_backend::DispatchProfileSite, u64>>,
    shape_snapshot:
        Option<std::collections::HashMap<crate::metal_backend::DispatchProfileShape, u64>>,
}

#[cfg(all(target_os = "macos", feature = "metal"))]
impl DecodeProfiler {
    fn start() -> Self {
        // Profil decode (SARAGOSSA_RUST_DECODE_PROFILE) : borne le cumul Metal autour
        // de la boucle de decode steady-state pour un split encode/wait/read par
        // token (phase 1a du decode résident).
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
        eprintln!(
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
                eprintln!(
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
                eprintln!(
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
        // Classement per-section GPU (tranche 3, `SARAGOSSA_RUST_GPU_COUNTERS`).
        let Some(arena) = cache.resident.as_ref() else {
            return;
        };
        if let Some(report) = arena.state.gpu_timer().and_then(GpuSectionTimer::report) {
            eprintln!("{report}");
            if let Some(micro) = decoder.profile_moe_and_overhead(arena.state.queue()) {
                eprintln!("{micro}");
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
            Ok(report) => eprintln!("{report}"),
            Err(error) => eprintln!("topk microbench erreur: {error}"),
        }
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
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
                "cache couches={} incompatible avec décodeur couches={}",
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
            return Err(InferError::Dimension("verify MTP batch vide".to_string()));
        }
        if cache.layers.len() != self.layers.len() {
            return Err(InferError::Dimension(format!(
                "cache couches={} incompatible avec décodeur couches={}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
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

    /// États finaux d'un lot de tokens avec, sur l'arène résidente, l'argmax
    /// (`emit_argmax`) ou les logits complets (`emit_logits`) de chaque ligne.
    fn next_final_states_batched_with_tokens(
        &self,
        cache: &mut CausalDecoderCache,
        token_ids: &[usize],
        emit_argmax: bool,
        emit_logits: bool,
        capture_linear: bool,
    ) -> Result<BatchedFinalStates> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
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
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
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

    /// Argmax greedy talker (cb0) sur GPU : `codec_head·final_state` puis argmax
    /// quantifié + suppression de la plage `[suppress_start, vocab)` sauf `eos`,
    /// directement on-device (1 `u32` relu, pas de readback full-vocab ni d'argmax
    /// CPU). Byte-identique à `logits_from_final_state` + `greedy_talker_token`.
    ///
    /// Renvoie `Ok(None)` si l'executor Metal est absent (l'appelant retombe sur le
    /// chemin CPU).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si l'argmax Metal échoue.
    pub fn talker_greedy_token(
        &self,
        final_state: &Tensor,
        suppress_start: usize,
        eos: usize,
    ) -> Result<Option<usize>> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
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

    /// Génère des tokens greedy avec les options par défaut.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le prompt ou le forward échoue.
    pub fn generate_greedy(&self, prompt: &[usize], max_new_tokens: usize) -> Result<Vec<usize>> {
        self.generate_greedy_with_options(prompt, max_new_tokens, &GenerationOptions::default())
    }

    /// Génère des tokens greedy avec options explicites.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le prompt, les options ou le forward échouent.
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

    /// Génère en greedy avec cache K/V incrémental.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le prompt, les options ou le forward échouent.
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

    /// Génère en greedy avec cache K/V incrémental et timings prefill/decode.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le prompt, les options ou le forward échouent.
    pub fn generate_greedy_timed_with_options(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
    ) -> Result<GenerationOutput> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let _gpu_alloc_trace = self.trace_gpu_alloc_scope("generation");
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let _scratch_buffer_scope = self.scratch_buffer_scope();
        if prompt.is_empty() {
            return Err(InferError::Dimension("prompt token vide".to_string()));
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
        // Decode résident COMPLET (1c) si le flag est ON ET le modèle est supporté
        // (validation en amont, tout-ou-rien). Sinon, decode résident full-attn (1b)
        // si son flag est ON : alloue/seed le KV GPU des couches full-attn.
        let prefill = prefill_started.elapsed();
        self.generate_greedy_timed_from_prompt_state_inner(
            CausalDecoderPromptState::new(cache, final_state),
            prefill,
            max_new_tokens,
            options,
            true,
            |_| true,
            Some(prompt),
        )
    }

    /// Génère en greedy/sampled depuis un prompt en émettant chaque token via
    /// `on_token` (renvoie `false` pour arrêter, ex. barge-in).
    ///
    /// Fait le prefill puis décode par le chemin RÉSIDENT (comme
    /// `generate_greedy_timed_with_options`), contrairement au streaming pull
    /// per-op côté hôte. Byte-identique au decode résident non-streamé.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le prompt est vide ou si prefill/forward échoue.
    pub fn generate_greedy_streaming_with_options(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        on_token: impl FnMut(usize) -> bool,
    ) -> Result<GenerationOutput> {
        if prompt.is_empty() {
            return Err(InferError::Dimension("prompt token vide".to_string()));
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
            false,
            on_token,
            Some(prompt),
        )
    }

    /// Génère depuis un état de prompt pré-rempli.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si l'état, les options ou le forward échouent.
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
            true,
            |_| true,
            None,
        )
    }

    /// Génère depuis un état pré-rempli en appelant `on_token` par token.
    ///
    /// Arrête la boucle si `on_token` renvoie `false`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si l'état, les options ou le forward échouent.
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
            false,
            on_token,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "entrée commune des chemins greedy: état, options, callback et prompt du lookup"
    )]
    fn generate_greedy_timed_from_prompt_state_inner(
        &self,
        state: CausalDecoderPromptState,
        prefill: Duration,
        max_new_tokens: usize,
        options: &GenerationOptions,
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
            return Err(InferError::Dimension("état de prompt vide".to_string()));
        }
        let (cache, final_state) = state.into_parts();
        self.generate_greedy_timed_from_prefilled_state(
            cache,
            final_state,
            prefill,
            max_new_tokens,
            options,
            allow_pipelined,
            on_token,
            prompt,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "boucle de decode chaude: état, options et callback restent explicites sans emballage par token"
    )]
    fn generate_greedy_timed_from_prefilled_state(
        &self,
        mut cache: CausalDecoderCache,
        mut final_state: Tensor,
        prefill: Duration,
        max_new_tokens: usize,
        options: &GenerationOptions,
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
        // Decode résident COMPLET (1c) : greedy uniquement (argmax on-device) et
        // modèle supporté. L'arène doit être prête tout-ou-rien : si un état par
        // couche manque, on retombe sur le per-op (et le résident 1b si activé).
        let guided_sampling = options.token_constraint.is_some();
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let resident_sampling = super::resident::resident_sampling_supported(options);
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let mut use_resident_full = decode_resident_full_enabled()
            && !guided_sampling
            && (options.temperature <= f32::EPSILON || resident_sampling)
            && self.supports_resident_full_decode();
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let kv_bf16 = Self::resident_kv_bf16(options.temperature > f32::EPSILON, cache.position);
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if use_resident_full {
            use_resident_full =
                self.setup_resident_full_decode(&mut cache, max_new_tokens, 0, kv_bf16)?;
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if decode_resident_enabled() && !use_resident_full && !guided_sampling {
            self.setup_resident_decode(&mut cache, max_new_tokens, kv_bf16)?;
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let _ = guided_sampling;
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut sampler = DeterministicSampler::new(options.seed);
        let mut decode = Duration::ZERO;
        let mut decode_tokens = 0_usize;
        let mut token = self.sample_token_from_state(&final_state, options, &mut sampler)?;
        // Lookup n-grammes sans tête MTP (`SARAGOSSA_RUST_LOOKUP_GREEDY`, opt-in) :
        // il lui faut le prompt, absent des états pré-remplis.
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if let Some(prompt) = prompt.filter(|_| {
            use_resident_full
                && oracle_dump_logits_topk().is_none()
                && self.lookup_greedy_eligible(&cache, options)
        }) {
            let started = Instant::now();
            let pipelined = allow_pipelined
                && decode_pipeline_enabled()
                && decode_min_interval().is_none()
                && crate::runtime_flags::gpu_share() == 100;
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
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let _ = prompt;
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let decode_profiler = DecodeProfiler::start();
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if allow_pipelined
            && use_resident_full
            && decode_pipeline_enabled()
            && decode_min_interval().is_none()
            && crate::runtime_flags::gpu_share() == 100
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
                #[cfg(all(target_os = "macos", feature = "metal"))]
                if use_resident_full {
                    // 1c : forward complet + argmax/sampler en UN command buffer.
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
        decode_profiler.report_decode_loop(decode, decode_tokens);
        #[cfg(all(target_os = "macos", feature = "metal"))]
        DecodeProfiler::report_gpu_sections(self, &cache);
        #[cfg(all(target_os = "macos", feature = "metal"))]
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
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
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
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
                "restore cache spéculatif: couches={} snapshot={}",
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let Some(metal) = self.forward_runtime().metal_executor() else {
                return Ok(());
            };
            let linear_metal = snapshot.linear_metal;
            let full_lens = snapshot.full_lens;
            if linear_metal.len() != cache.layers.len() || full_lens.len() != cache.layers.len() {
                return Err(InferError::Dimension(
                    "snapshot résident incomplet".to_string(),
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

    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub(in crate::decoder) fn restore_mtp_resident_progress(
        &self,
        cache: &mut CausalDecoderCache,
        captures: &ResidentVerifyCaptures,
        accepted_len: usize,
    ) -> Result<()> {
        if accepted_len == 0 {
            return Err(InferError::Dimension(
                "rollback MTP résident sans position acceptée".to_string(),
            ));
        }
        let row = accepted_len - 1;
        // NOTE: les captures passent entières : en mode journal, l'état de la ligne
        // `row` est rejoué depuis la capture 0, pas lu dans la capture `row`.
        cache.position = captures
            .base_position
            .checked_add(accepted_len)
            .ok_or_else(|| InferError::Dimension("position rollback MTP déborde".to_string()))?;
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
            .ok_or_else(|| InferError::Config("snapshot MTP fallback absent".to_string()))?;
        self.restore_speculative_cache(cache, snapshot)?;
        for token in verify_tokens.iter().take(replay_len) {
            *final_state = self.next_decode_state(cache, *token)?;
        }
        Ok(())
    }

    /// Mesure un decode MTP greedy avec verify trunk batché.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la tête MTP est absente ou si un forward échoue.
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

    /// Comme `generate_greedy_mtp_batched_with_options` mais émet chaque token
    /// committé via `on_token` (qui renvoie `false` pour arrêter, ex. barge-in
    /// voix). La séquence produite est byte-identique à la variante batchée : le
    /// vérifieur trunk exact la garantit, le callback ne fait qu'observer/arrêter.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si aucun sidecar MTP n'est chargé, si `max_draft_tokens`
    /// vaut 0, si le prompt est vide, ou si une étape de prefill/verify échoue.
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

    /// Comme `generate_greedy_mtp_streaming_with_options`, mais en greedy
    /// (température nulle) le drafter DFlash chargé n'est pris que si
    /// `allow_dflash` : l'appelant route par classe de prompt
    /// (`crate::spec_route::allows_dflash`), sinon la tête MTP sert la requête.
    /// Les deux vérifieurs sont exacts : la suite greedy est la même.
    /// L'échantillonné ignore `allow_dflash`.
    ///
    /// # Errors
    ///
    /// Mêmes erreurs que `generate_greedy_mtp_streaming_with_options`.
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
        // NOTE: sans ce scope, le scratch du prefill MTP (clé label × longueur)
        // n'était jamais élagué : chaque longueur de prompt distincte laissait
        // ~10 Go en 16k dans `serve` (ctxbench du 22 oct., 125 Go à 32k).
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let _scratch_buffer_scope = self.scratch_buffer_scope();
        // Drafter DFlash opt-in (`with_dflash_draft_from_env`) : le greedy non
        // contraint passe par la boucle résidente, stop sequences comprises ;
        // l'échantillonné aussi (sauf `SARAGOSSA_RUST_DFLASH_SAMPLED=0`) quand le
        // sampler GPU sait tirer ses paramètres, sinon il garde la tête MTP comme
        // les contraintes. Phase 7 pairwise : code +31 à +88 %, prose longue
        // +7 à +22 %, prose courte −13 à −27 % (docs/perf/mtp-pairwise.md).
        // Le routage par classe de prompt ne vaut que pour le greedy (seul mesuré) :
        // l'échantillonné garde DFlash quel que soit `allow_dflash`.
        #[cfg(all(target_os = "macos", feature = "metal", feature = "devtools"))]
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
        #[cfg(not(all(target_os = "macos", feature = "metal", feature = "devtools")))]
        let _ = allow_dflash;
        self.generate_greedy_mtp_core(prompt, max_new_tokens, options, max_draft_tokens, on_token)
    }

    /// Boucle DFlash résidente, puis la tête MTP si la bascule par acceptance
    /// (`SARAGOSSA_RUST_DFLASH_SWITCH_MIN`, opt-in) a rendu la main : même
    /// enchaînement que le harnais d'acceptance, re-prefill compris.
    #[cfg(all(target_os = "macos", feature = "metal", feature = "devtools"))]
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

    /// Le repli possède les trois résultats du prefill : aucun état bf16 local
    /// ni entrée incompatible ne doit survivre à la reconstruction f32.
    #[cfg(all(target_os = "macos", feature = "metal"))]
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
        // À T>0 (échantillonné opt-in), l'arène sert au draft résident avec
        // relecture des logits et à la vérification en lignes ; le KV passe en
        // bf16 comme pour l'AR échantillonné (`resident_kv_bf16`).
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
                eprintln!(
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
            // Le setup a décliné après le semis (budget, état linéaire).
            // Les bits f32 perdus ne se reconstruisent pas par élargissement :
            // rejouer le prefill avec le contrat f32, sans réémettre le token.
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

    /// Les entrées bf16 peuvent partager les allocations du prefill refusé,
    /// y compris entre préfixes étendus. Les retirer avant d'allouer le repli.
    #[cfg(any(test, all(target_os = "macos", feature = "metal")))]
    pub(super) fn discard_bf16_mtp_prefixes(&self) -> Result<()> {
        self.prefix_cache
            .lock()
            .map_err(|_| InferError::Config("cache préfixe empoisonné".to_string()))?
            .entries
            .retain(|entry| {
                !entry
                    .mtp_history
                    .as_ref()
                    .is_some_and(|history| history.keys.has_bf16() || history.values.has_bf16())
            });
        Ok(())
    }

    pub(super) fn generate_greedy_mtp_core(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        max_draft_tokens: usize,
        mut on_token: impl FnMut(usize) -> bool,
    ) -> Result<SpeculativeOutput> {
        if self.mtp.is_none() {
            return Err(InferError::Config(
                "decode MTP demandé sans sidecar MTP chargé".to_string(),
            ));
        }
        if max_draft_tokens == 0 {
            return Err(InferError::Config(
                "mesure MTP B.5 sans draft token".to_string(),
            ));
        }
        self.ensure_speculative_cache_snapshot_supported()?;
        if prompt.is_empty() {
            return Err(InferError::Dimension("prompt token vide".to_string()));
        }
        if max_new_tokens == 0 {
            return Ok(SpeculativeOutput {
                tokens: Vec::new(),
                stats: SpeculativeStats::default(),
                loop_duration: Duration::default(),
            });
        }
        // Historique MTP selon la longueur du prompt (fresh court, committed long),
        // lu par `mtp_fresh_cache_enabled` jusqu'à la fin de cette génération.
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let _mtp_history = crate::runtime_flags::MtpHistoryForPrompt::enter(prompt.len());
        // Un draft plus long que la génération restante est inutile et dépasserait
        // la capacité résidente (`draft_indices`, dimensionnée sur `max_new_tokens`).
        let max_draft_tokens = max_draft_tokens.min(max_new_tokens);
        // Lookup n-grammes : drafts sans tête MTP quand le suffixe courant s'est
        // déjà vu. Défaut selon l'historique choisi ci-dessus (committed : 8,
        // fresh : 0), cf. `mtp_lookup_draft_tokens`.
        // Greedy seulement : une proposition du lookup n'a pas de distribution de
        // draft, et la vérification avec température l'exige.
        let lookup_draft = if options.temperature > f32::EPSILON {
            0
        } else {
            crate::runtime_flags::mtp_lookup_draft_tokens().min(max_new_tokens)
        };
        let mut lookup = (lookup_draft > 0).then(|| NgramLookup::new(prompt));
        let draft_headroom = max_draft_tokens.max(lookup_draft);
        let decode_reserve = max_new_tokens.saturating_add(draft_headroom);

        #[cfg(all(target_os = "macos", feature = "metal"))]
        let trace_setup = mtp_setup_trace_enabled();
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let trace_setup = false;
        let t_prefill = trace_setup.then(Instant::now);
        let use_committed_mtp_history = mtp_history_policy() == MtpHistoryPolicy::Committed;
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let history_capacity = (decode_resident_full_enabled()
            && (options.temperature <= f32::EPSILON || mtp_sampled_enabled())
            && self.supports_resident_full_decode()
            && self
                .mtp
                .as_ref()
                .is_some_and(|head| self.resident_mtp_head_supported(head))
            && crate::decode_resident::kv_element_bytes(Self::resident_kv_bf16(
                options.temperature > f32::EPSILON,
                prompt.len(),
            )) == 2)
            .then(|| prompt.len().checked_add(decode_reserve))
            .flatten();
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let history_capacity = None;
        let mut sampler = DeterministicSampler::new(options.seed);
        // Premier token émis dès le retour du prefill, avant les arènes.
        // Le semis MTP intégré a déjà consommé les morceaux ; le chemin de
        // repli le fait après cette émission. Le bloc GPU gère sa propre émission.
        let mut first_token = None;
        let mut early_emitted = false;
        let mut early_stop = false;
        let (cache, final_state, mtp_history_cache, reused_prefix_tokens) =
            if use_committed_mtp_history {
                let mut on_final_state = |state: &Tensor| -> Result<bool> {
                    let token = self.sample_token_from_state(state, options, &mut sampler)?;
                    first_token = Some(token);
                    if !options.stop_token_ids.contains(&token)
                        && crate::runtime_flags::mtp_early_first_token_enabled()
                        && !crate::runtime_flags::mtp_gpu_block_enabled()
                    {
                        early_emitted = true;
                        // Un callback peut lancer une autre requête (AR/DFlash) :
                        // elle ne doit pas hériter du stockage MTP de celle-ci.
                        early_stop = !super::mtp_history::with_storage(None, || on_token(token));
                    }
                    Ok(!early_stop)
                };
                let (cache, final_state, mtp_history, reused) =
                    with_prefill_kv_reserve(decode_reserve, || {
                        super::mtp_history::with_storage(history_capacity, || {
                            self.prefill_cache_state_with_mtp_history(prompt, &mut on_final_state)
                        })
                    })?;
                (cache, final_state, Some(mtp_history), reused)
            } else {
                let (cache, final_state, reused) = with_prefill_kv_reserve(decode_reserve, || {
                    self.prefill_cache_state_snapshot_mode(prompt, SnapshotMode::MtpFresh)
                })?;
                (cache, final_state, None, reused)
            };
        if let Some(t) = t_prefill {
            eprintln!(
                "mtp_setup prefill_us={} prompt_tokens={} committed_history={}",
                t.elapsed().as_micros(),
                prompt.len(),
                use_committed_mtp_history
            );
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let (cache, final_state, mtp_history_cache) = self.prepare_mtp_decode(
            prompt,
            max_new_tokens,
            draft_headroom,
            options,
            (cache, final_state, mtp_history_cache),
        )?;
        let mut cache = cache;
        let mut mtp_history_cache = mtp_history_cache;
        let mut resident_mtp_history_len = mtp_history_cache.as_ref().map_or(0, LayerKvCache::len);
        if early_stop {
            // L'appelant a refusé la suite dès le premier token, déjà émis.
            return Ok(SpeculativeOutput {
                tokens: first_token.into_iter().collect(),
                stats: SpeculativeStats {
                    reused_prefix_tokens,
                    ..SpeculativeStats::default()
                },
                loop_duration: Duration::default(),
            });
        }
        let mut pending = match first_token {
            Some(token) => token,
            None => self.sample_token_from_state(&final_state, options, &mut sampler)?,
        };
        let mut generated = Vec::with_capacity(max_new_tokens);
        // Streaming : `emitted` = nb de tokens déjà passés à `on_token` ; émis en
        // tête d'itération pour capturer tous les chemins de commit (dont `continue`).
        let mut emitted = 0usize;
        let mut stop_streaming = false;
        let mut stats = SpeculativeStats {
            reused_prefix_tokens,
            ..SpeculativeStats::default()
        };
        stats.proposed_by_position.resize(draft_headroom, 0);
        stats.accepted_by_position.resize(draft_headroom, 0);
        // Profondeur de draft adaptative. Quand OFF, `step_depth` vaut toujours
        // `max_draft_tokens`. Le contrôleur ne décide QUE de la profondeur ; le
        // vérifieur trunk exact garantit l'identité au bit. Défaut : fixe en
        // greedy dense avec historique committed (cycle D2 fusionné, mesuré
        // plus rapide), adaptatif ailleurs (cf. `mtp_adaptive_depth_override`).
        let adaptive_depth = mtp_adaptive_depth_override().unwrap_or(
            options.temperature > f32::EPSILON
                || !use_committed_mtp_history
                || self.config.num_experts.is_some(),
        );
        #[cfg(all(target_os = "macos", feature = "metal"))]
        // Les baux D1 et les lignes D2 restent vivants jusqu'au cycle suivant.
        // Seul un repli CPU consomme et matérialise l'état.
        let retain_hidden = crate::runtime_flags::mtp_resident_hidden_enabled();
        let mut final_state = MtpFinalState::Cpu(final_state);
        let mut depth_ctl = AdaptiveDepthController::new(
            max_draft_tokens,
            mtp_adaptive_alpha(),
            mtp_adaptive_threshold(),
            mtp_adaptive_probe_period(),
        );
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let decode_profiler = DecodeProfiler::start();
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let profile_mtp_steps = mtp_step_profile_enabled();
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let mut mtp_step_profile = MtpStepProfile::default();
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let gpu_block_kernels = if crate::runtime_flags::mtp_gpu_block_enabled()
            && max_draft_tokens == 1
            && !adaptive_depth
            && use_committed_mtp_history
            && mtp_fresh_cache_enabled()
            && options.temperature.abs() <= f32::EPSILON
            && options.token_constraint.is_none()
            // Le bloc GPU enchaîne des tours sans rendre la main à l'hôte entre
            // deux tokens : il reste réservé aux requêtes sans stop sequence.
            && options.stop_sequences.is_empty()
        {
            cache
                .resident
                .as_ref()
                .map(|arena| {
                    crate::metal_backend::mtp_control::MtpD1Kernels::new(arena.state.device())
                })
                .transpose()?
        } else {
            None
        };
        let overlap_stream = crate::runtime_flags::mtp_overlap_stream_enabled();
        let decode_started = Instant::now();

        // Stop sequences : un seul balayage des tokens committés par le tour
        // précédent, quel que soit le chemin (D1, D2, vérifieur général),
        // avant toute émission ; les tokens au-delà de la séquence sont retirés.
        // NOTE: les statistiques comptent le tour entier, y compris les drafts
        // acceptés après la séquence.
        let mut stop_scanned = 0usize;
        while generated.len() < max_new_tokens {
            if let Some(end) = first_stop_end(&generated, stop_scanned, &options.stop_sequences) {
                generated.truncate(end + 1);
                break;
            }
            stop_scanned = generated.len();
            let committed_prefix = generated.len();
            let defer_emit = overlap_stream
                && emitted < committed_prefix
                && committed_prefix + 1 < max_new_tokens
                && !options.stop_token_ids.contains(&pending)
                && options.temperature <= f32::EPSILON
                && use_committed_mtp_history
                && mtp_history_cache.is_some();
            if !defer_emit {
                stop_streaming = !emit_mtp_committed(&generated, &mut emitted, &mut on_token);
            }
            if stop_streaming {
                break;
            }
            let primary = pending;
            if options.stop_token_ids.contains(&primary) {
                break;
            }
            #[cfg(all(target_os = "macos", feature = "metal"))]
            if let Some(kernels) = gpu_block_kernels.as_ref() {
                let MtpFinalState::Cpu(state) = &final_state else {
                    return Err(InferError::Config("bloc2 sans état CPU matérialisé".into()));
                };
                if let Some(output) = self.next_mtp_gpu_block(
                    &mut cache,
                    state,
                    primary,
                    max_new_tokens - generated.len(),
                    &options.stop_token_ids,
                    kernels,
                )? {
                    #[cfg(feature = "devtools")]
                    {
                        crate::runtime_flags::pairwise::mark(
                            crate::runtime_flags::pairwise::Hit::Block,
                        );
                        crate::runtime_flags::pairwise::mark(
                            crate::runtime_flags::pairwise::Hit::Embedding,
                        );
                    }
                    stats.accepted += output.accepted;
                    stats.accepted_by_position[0] += output.accepted;
                    stats.rejected += output.rejected;
                    stats.proposed += output.accepted + output.rejected;
                    stats.proposed_by_position[0] += output.accepted + output.rejected;
                    stats.verifications += output.verifications;
                    generated.extend(output.tokens);
                    pending = output.pending;
                    final_state = MtpFinalState::Cpu(output.final_state);
                    if output.eos {
                        break;
                    }
                    continue;
                }
            }
            generated.push(primary);
            if early_emitted && generated.len() == 1 {
                emitted = 1;
            }
            // Stop sequence terminée par le primaire : pas de draft inutile.
            if generated.len() >= max_new_tokens
                || generated_matches_stop_sequence(&generated, &options.stop_sequences)
            {
                break;
            }

            let cycle_mtp_offset = if mtp_history_cache.is_some() {
                resident_mtp_history_len
            } else {
                0
            };
            // Profondeur de ce pas : `max_draft_tokens` (fixe) ou choisie par le
            // contrôleur adaptatif, bornée par les tokens restants.
            let step_depth = if adaptive_depth {
                depth_ctl.plan(max_new_tokens.saturating_sub(generated.len()))
            } else {
                max_draft_tokens
            };
            let lookup_drafts = lookup.as_mut().and_then(|lookup| {
                lookup.sync(&generated);
                lookup.propose(lookup_draft.min(max_new_tokens.saturating_sub(generated.len())))
            });
            #[cfg(all(target_os = "macos", feature = "metal"))]
            if options.temperature <= f32::EPSILON
                && use_committed_mtp_history
                && step_depth == 1
                && mtp_history_cache.is_some()
                && lookup_drafts.is_none()
            {
                // POURQUOI : le chemin fused D2 diffère l'append KV MTP (mécanisme
                // « pending ») au pas suivant, qui le matérialise à son démarrage.
                // Le chemin fused D1 ne vide PAS ce pending → en adaptatif, une
                // transition D2→D1 laisserait le KV MTP plus court que l'offset
                // committed suivi, et `truncate(offset)` échouerait (offset > len).
                // On matérialise donc le pending avant (no-op sans pending, coût
                // nul hors transition).
                if adaptive_depth {
                    self.flush_mtp_resident_pending_append(&mut cache, cycle_mtp_offset)?;
                }
                let profile_start = mtp_profile_start(profile_mtp_steps);
                let output = {
                    let mut emit = || {
                        stop_streaming = !emit_mtp_committed(
                            &generated[..committed_prefix],
                            &mut emitted,
                            &mut on_token,
                        );
                        !stop_streaming
                    };
                    self.next_mtp_spec_one_resident(
                        &mut cache,
                        &final_state,
                        primary,
                        cycle_mtp_offset,
                        &options.stop_token_ids,
                        retain_hidden,
                        if defer_emit { Some(&mut emit) } else { None },
                    )?
                };
                if stop_streaming {
                    generated.truncate(committed_prefix);
                    break;
                }
                if let Some((draft, target, target_state, bonus)) = output {
                    if adaptive_depth {
                        depth_ctl.observe(1, usize::from(draft == target));
                    }
                    mtp_profile_record(&mut mtp_step_profile.fused_one, profile_start);
                    stats.verifications += 1;
                    stats.proposed += 1;
                    stats.proposed_by_position[0] += 1;
                    // En mode fresh, les drafts utilisent un historique self-only
                    // (prédictions différentes, oracle AR conservé) : on ne le fait pas
                    // croître ni ne le tronque (évite un truncate au-delà de la
                    // longueur réelle, qui exposerait des lignes KV périmées).
                    let fresh = mtp_fresh_cache_enabled();
                    let committed_len = cycle_mtp_offset.checked_add(1).ok_or_else(|| {
                        InferError::Dimension("taille historique MTP déborde".to_string())
                    })?;
                    if options.stop_token_ids.contains(&target) {
                        if draft == target {
                            stats.accepted += 1;
                            stats.accepted_by_position[0] += 1;
                        } else {
                            stats.rejected += 1;
                        }
                        pending = target;
                        final_state = target_state;
                        if !fresh {
                            self.truncate_mtp_resident_history(&mut cache, committed_len)?;
                            resident_mtp_history_len = committed_len;
                        }
                        continue;
                    }
                    if draft == target {
                        stats.accepted += 1;
                        stats.accepted_by_position[0] += 1;
                        generated.push(draft);
                        if !fresh {
                            resident_mtp_history_len =
                                committed_len.checked_add(1).ok_or_else(|| {
                                    InferError::Dimension(
                                        "taille historique MTP déborde".to_string(),
                                    )
                                })?;
                        }
                        if let Some((bonus_token, bonus_state)) = bonus {
                            final_state = bonus_state;
                            if generated.len() < max_new_tokens {
                                pending = bonus_token;
                                stats.verifications += 1;
                            }
                        } else {
                            final_state = target_state;
                            if generated.len() < max_new_tokens {
                                let state = self.next_decode_state(&mut cache, draft)?;
                                pending =
                                    self.sample_token_from_state(&state, options, &mut sampler)?;
                                final_state = MtpFinalState::Cpu(state);
                                stats.verifications += 1;
                            }
                        }
                    } else {
                        stats.rejected += 1;
                        pending = target;
                        final_state = target_state;
                        if !fresh {
                            self.truncate_mtp_resident_history(&mut cache, committed_len)?;
                            resident_mtp_history_len = committed_len;
                        }
                    }
                    continue;
                } else {
                    mtp_profile_record(&mut mtp_step_profile.fused_one, profile_start);
                }
            }
            #[cfg(all(target_os = "macos", feature = "metal"))]
            if options.temperature <= f32::EPSILON
                && use_committed_mtp_history
                && step_depth == 2
                && mtp_history_cache.is_some()
                && max_new_tokens.saturating_sub(generated.len()) >= 2
                && lookup_drafts.is_none()
            {
                let profile_start = mtp_profile_start(profile_mtp_steps);
                let output = {
                    let mut emit = || {
                        stop_streaming = !emit_mtp_committed(
                            &generated[..committed_prefix],
                            &mut emitted,
                            &mut on_token,
                        );
                        !stop_streaming
                    };
                    self.next_mtp_spec_two_resident(
                        &mut cache,
                        &final_state,
                        primary,
                        cycle_mtp_offset,
                        &options.stop_token_ids,
                        retain_hidden,
                        if defer_emit { Some(&mut emit) } else { None },
                    )?
                };
                if stop_streaming {
                    generated.truncate(committed_prefix);
                    break;
                }
                if let Some(output) = output {
                    if adaptive_depth {
                        // `accepted_generated` = nb de tokens de draft acceptés
                        // (0..=2). deep_paid ⇔ le 2ᵉ draft a été accepté.
                        depth_ctl.observe(2, output.accepted_generated);
                    }
                    mtp_profile_record(&mut mtp_step_profile.fused_two, profile_start);
                    for position in 0..output.checked {
                        stats.verifications += 1;
                        stats.proposed += 1;
                        stats.proposed_by_position[position] += 1;
                        if output.accepted_for_stats[position] {
                            stats.accepted += 1;
                            stats.accepted_by_position[position] += 1;
                        } else {
                            stats.rejected += 1;
                            break;
                        }
                        if options.stop_token_ids.contains(&output.targets[position]) {
                            break;
                        }
                    }
                    for token in output.drafts.iter().take(output.accepted_generated) {
                        generated.push(*token);
                    }
                    if output.bonus_verified && generated.len() < max_new_tokens {
                        stats.verifications += 1;
                    }
                    final_state = output.final_state;
                    pending = output.pending;
                    resident_mtp_history_len = cycle_mtp_offset
                        .checked_add(output.committed_rows)
                        .ok_or_else(|| {
                            InferError::Dimension("taille historique MTP déborde".to_string())
                        })?;
                    continue;
                } else {
                    mtp_profile_record(&mut mtp_step_profile.fused_two, profile_start);
                }
            }
            if defer_emit
                && !emit_mtp_committed(&generated[..committed_prefix], &mut emitted, &mut on_token)
            {
                stop_streaming = true;
                generated.truncate(committed_prefix);
                break;
            }
            // Un repli ne peut jamais consommer une ancienne copie CPU de l'état.
            let mut cpu_state = final_state.into_cpu()?;
            let mut local_mtp_cache = LayerKvCache::default();
            let mut draft_hidden = cpu_state.clone();
            let mut draft_token = primary;
            let mut drafts = Vec::with_capacity(max_draft_tokens);
            let mut draft_distributions = Vec::with_capacity(max_draft_tokens);
            #[cfg(all(target_os = "macos", feature = "metal"))]
            let mtp_resident = if options.temperature <= f32::EPSILON || mtp_sampled_enabled() {
                let profile_start = mtp_profile_start(profile_mtp_steps);
                let resident = self.start_mtp_resident_draft(
                    &mut cache,
                    &cpu_state,
                    mtp_history_cache.as_ref().map(|_| resident_mtp_history_len),
                )?;
                mtp_profile_record(&mut mtp_step_profile.draft_setup, profile_start);
                resident
            } else {
                false
            };
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            let mtp_resident = false;
            // Avec une proposition du lookup, la tête MTP ne sert qu'à écrire la
            // ligne KV du token primaire dans l'historique committed : la mise à
            // jour après vérification tronque à `cycle_mtp_offset + 1` et suppose
            // cette ligne présente. En fresh il n'y a rien à écrire.
            let head_depth = match lookup_drafts.as_ref() {
                Some(_) => usize::from(mtp_history_cache.is_some()),
                None => step_depth,
            };
            // Les drafts chaînés sur le GPU imposent l'argmax : à T>0 chaque pas
            // relit ses logits pour échantillonner sur le CPU.
            #[cfg(all(target_os = "macos", feature = "metal"))]
            if mtp_resident && options.temperature <= f32::EPSILON {
                let profile_start = mtp_profile_start(profile_mtp_steps);
                if let Some(resident_drafts) = self.next_mtp_drafts_resident(
                    &mut cache,
                    draft_token,
                    head_depth,
                    cycle_mtp_offset,
                )? {
                    drafts = resident_drafts;
                    draft_token = drafts.last().copied().unwrap_or(draft_token);
                }
                mtp_profile_record(&mut mtp_step_profile.draft, profile_start);
            }
            if drafts.is_empty() {
                for position in 0..head_depth {
                    let absolute_position = cycle_mtp_offset
                        .checked_add(position)
                        .ok_or_else(|| InferError::Dimension("position MTP déborde".to_string()))?;
                    let draft = if mtp_resident {
                        #[cfg(all(target_os = "macos", feature = "metal"))]
                        {
                            if options.temperature > f32::EPSILON {
                                let logits = self.next_mtp_draft_resident_logits(
                                    &mut cache,
                                    draft_token,
                                    absolute_position,
                                )?;
                                let logits = self.finalize_logits(&Tensor::from_vec(
                                    vec![1, logits.len()],
                                    logits,
                                )?)?;
                                if full_distribution(options) {
                                    let probs = softmax(logits.as_row()?, options.temperature);
                                    let draft =
                                        sample_from_dense_distribution(&probs, &mut sampler)?;
                                    draft_distributions
                                        .push(Some(MtpDraftDistribution::Dense(probs)));
                                    draft
                                } else {
                                    let distribution = token_distribution_top_k_top_p(
                                        logits.as_row()?,
                                        options.temperature,
                                        options.top_p,
                                        options.top_k,
                                    )?;
                                    let draft = sample_from_token_distribution(
                                        &distribution,
                                        &mut sampler,
                                    )?;
                                    draft_distributions
                                        .push(Some(MtpDraftDistribution::Sparse(distribution)));
                                    draft
                                }
                            } else {
                                self.next_mtp_draft_resident(
                                    &mut cache,
                                    draft_token,
                                    absolute_position,
                                )?
                            }
                        }
                        #[cfg(not(all(target_os = "macos", feature = "metal")))]
                        unreachable!("invariant: mtp_resident=false hors Metal")
                    } else {
                        let mtp_cache = if let Some(history_cache) = mtp_history_cache.as_mut() {
                            history_cache
                        } else {
                            &mut local_mtp_cache
                        };
                        if options.temperature > f32::EPSILON {
                            let next_hidden = self.mtp_forward_post_hidden(
                                &draft_hidden,
                                draft_token,
                                absolute_position,
                                mtp_cache,
                            )?;
                            let (draft, distribution) = self
                                .sample_mtp_token_and_distribution_from_state(
                                    &next_hidden,
                                    options,
                                    &mut sampler,
                                )?;
                            draft_distributions
                                .push(Some(MtpDraftDistribution::Sparse(distribution)));
                            draft_hidden = next_hidden;
                            draft
                        } else {
                            let (draft, next_hidden) = self.mtp_forward_greedy_with_hidden(
                                &draft_hidden,
                                draft_token,
                                absolute_position,
                                mtp_cache,
                                options,
                                &mut sampler,
                            )?;
                            draft_hidden = next_hidden;
                            draft
                        }
                    };
                    drafts.push(draft);
                    draft_token = draft;
                }
            }
            if let Some(found) = lookup_drafts.as_ref() {
                drafts = found.clone();
                draft_distributions.clear();
            }
            draft_distributions.resize_with(drafts.len(), || None);
            #[cfg(all(target_os = "macos", feature = "metal"))]
            let profile_start = mtp_profile_start(profile_mtp_steps);
            let verified = self.verify_mtp_drafts_batched(MtpVerify {
                cache: &mut cache,
                final_state: &mut cpu_state,
                pending: &mut pending,
                generated: &mut generated,
                drafts,
                draft_distributions,
                primary,
                max_new_tokens,
                options,
                sampler: &mut sampler,
                stats: &mut stats,
            })?;
            #[cfg(all(target_os = "macos", feature = "metal"))]
            mtp_profile_record(&mut mtp_step_profile.verify, profile_start);
            let MtpVerifyResult {
                accepted_all,
                verify_token,
                accepted_history,
                bonus,
            } = verified;

            if let Some(history_cache) = mtp_history_cache.as_mut() {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                let profile_start = mtp_profile_start(profile_mtp_steps);
                let committed_len = cycle_mtp_offset.checked_add(1).ok_or_else(|| {
                    InferError::Dimension("taille historique MTP déborde".to_string())
                })?;
                if mtp_resident {
                    #[cfg(all(target_os = "macos", feature = "metal"))]
                    {
                        self.truncate_mtp_resident_history(&mut cache, committed_len)?;
                        self.append_mtp_resident_history_steps(
                            &mut cache,
                            &accepted_history,
                            committed_len,
                        )?;
                        resident_mtp_history_len = committed_len
                            .checked_add(accepted_history.len())
                            .ok_or_else(|| {
                                InferError::Dimension("taille historique MTP déborde".to_string())
                            })?;
                    }
                    #[cfg(not(all(target_os = "macos", feature = "metal")))]
                    {
                        let _ = history_cache;
                    }
                } else {
                    history_cache.truncate(committed_len)?;
                    for (history_state, history_token) in &accepted_history {
                        let position = history_cache.len();
                        let _ = self.mtp_forward_post_hidden(
                            history_state,
                            *history_token,
                            position,
                            history_cache,
                        )?;
                    }
                    resident_mtp_history_len = history_cache.len();
                }
                #[cfg(all(target_os = "macos", feature = "metal"))]
                mtp_profile_record(&mut mtp_step_profile.history, profile_start);
            }

            if accepted_all {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                let profile_start = mtp_profile_start(profile_mtp_steps);
                if let Some((bonus_token, bonus_state)) = bonus {
                    cpu_state = bonus_state;
                    pending = bonus_token;
                } else {
                    cpu_state = self.next_decode_state(&mut cache, verify_token)?;
                    pending = self.sample_token_from_state(&cpu_state, options, &mut sampler)?;
                }
                stats.verifications += 1;
                #[cfg(all(target_os = "macos", feature = "metal"))]
                mtp_profile_record(&mut mtp_step_profile.bonus_next, profile_start);
            }
            // Retour d'expérience du chemin général (fallback per-op) : nb de
            // drafts acceptés à ce pas. Les chemins fused D1/D2 ont déjà `observe`
            // puis `continue` — ce point n'est atteint que hors fused.
            match (lookup.as_mut(), lookup_drafts.as_ref()) {
                (Some(lookup), Some(found)) => lookup.observe(found.len(), accepted_history.len()),
                _ if adaptive_depth => depth_ctl.observe(step_depth, accepted_history.len()),
                _ => {}
            }
            final_state = MtpFinalState::Cpu(cpu_state);
        }

        let loop_duration = decode_started.elapsed();
        #[cfg(all(target_os = "macos", feature = "metal"))]
        DecodeProfiler::report_gpu_sections(self, &cache);
        // Sorties de boucle sans repasser par le balayage de tête (limite de
        // sortie, primaire) : même troncature avant le flush.
        if let Some(end) = first_stop_end(&generated, stop_scanned, &options.stop_sequences) {
            generated.truncate(end + 1);
        }
        // Flush final : émet les derniers tokens committés non encore streamés.
        // Un arrêt par stop sequence le garde ; seule l'annulation par le
        // callback le saute.
        if !stop_streaming {
            while emitted < generated.len() {
                let committed = generated[emitted];
                emitted += 1;
                if !on_token(committed) {
                    stop_streaming = true;
                    break;
                }
            }
        }
        // Annulation par le callback : la sortie s'arrête au dernier token
        // émis (sortie et usage identiques au flux, comme l'AR et DFlash).
        if stop_streaming {
            generated.truncate(emitted);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        decode_profiler.report_decode_loop(loop_duration, generated.len());
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if profile_mtp_steps {
            mtp_step_profile.report(generated.len(), stats.verifications);
        }
        // Profondeur moyenne effective + état final de l'EMA (diagnostic adaptatif,
        // hors chemin prod quand le flag est OFF).
        if adaptive_depth {
            let summary = depth_ctl.summary();
            eprintln!(
                "mtp_adaptive_depth steps={} deep_steps={} avg_depth={:.4} ema_deep={:.4} cap={} threshold={:.3} alpha={:.3} probe={}",
                summary.steps,
                summary.deep_steps,
                summary.avg_depth,
                summary.ema_deep,
                max_draft_tokens,
                mtp_adaptive_threshold(),
                mtp_adaptive_alpha(),
                mtp_adaptive_probe_period(),
            );
        }
        Ok(SpeculativeOutput {
            tokens: generated,
            stats,
            loop_duration,
        })
    }

    /// Génère en greedy avec un draft DFlash et une vérification trunk batchée.
    ///
    /// Ce chemin est l'oracle fonctionnel: les captures de hidden target et le
    /// mini-décodeur draft restent génériques. Les kernels DFlash Metal pourront
    /// remplacer la proposition sans toucher à l'acceptance/rollback.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si DFlash est incompatible, si le mode n'est pas greedy,
    /// ou si une capture/projection/vérification échoue.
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
                "decode DFlash supporte uniquement greedy temperature=0".to_string(),
            ));
        }
        if max_draft_tokens == 0 {
            return Err(InferError::Config(
                "decode DFlash sans draft token".to_string(),
            ));
        }
        if prompt.is_empty() {
            return Err(InferError::Dimension("prompt token vide".to_string()));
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
        // Réserve l'avance spéculative : un cycle propose jusqu'à `draft_limit` tokens au-delà du
        // dernier token retenu avant de tronquer les rejets ; sans cette marge le KV résident
        // déborde en fin de génération (capacité = prompt + max_new_tokens exactement).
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

    /// Génère une référence AR via le même chemin target-capture que DFlash.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si DFlash est incompatible, si le prompt est vide ou si
    /// un forward avec capture échoue.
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
                "référence DFlash supporte uniquement greedy temperature=0".to_string(),
            ));
        }
        if prompt.is_empty() {
            return Err(InferError::Dimension("prompt token vide".to_string()));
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

    /// Compare un pas per-op et un pas résident full avec captures par couche.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le mode n'est pas greedy, si le résident full n'est
    /// pas disponible ou si une capture de couche échoue.
    #[cfg(all(target_os = "macos", feature = "metal", feature = "devtools"))]
    pub fn resident_linear_xray(
        &self,
        prompt: &[usize],
        options: &GenerationOptions,
    ) -> Result<ResidentLinearXrayReport> {
        if options.temperature > f32::EPSILON {
            return Err(InferError::Config(
                "xray résident-linear supporte uniquement greedy temperature=0".to_string(),
            ));
        }
        if prompt.is_empty() {
            return Err(InferError::Dimension("prompt token vide".to_string()));
        }
        let layer_ids = (0..self.layers.len()).collect::<Vec<_>>();
        validate_capture_layer_ids(&layer_ids, self.layers.len())?;
        let (base_cache, final_state) = self.prefill_cache_state_uncached(prompt)?;
        let mut sampler = DeterministicSampler::new(options.seed);
        let input_token = self.sample_token_from_state(&final_state, options, &mut sampler)?;

        #[cfg(all(target_os = "macos", feature = "metal"))]
        let reference_metal = self.snapshot_prefix_cache_linear_metal(&base_cache)?;
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let resident_metal = self.snapshot_prefix_cache_linear_metal(&base_cache)?;
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let probe_metal = self.snapshot_prefix_cache_linear_metal(&base_cache)?;

        let probe =
            self.resident_linear_first_layer_probe(&base_cache, probe_metal, input_token)?;

        let mut reference_cache = base_cache.clone();
        #[cfg(all(target_os = "macos", feature = "metal"))]
        self.restore_prefix_cache_linear_metal(&mut reference_cache, reference_metal)?;
        let (reference_states, reference_hidden) = self
            .next_final_states_batched_with_layer_capture(
                &mut reference_cache,
                &[input_token],
                &layer_ids,
            )?;

        let mut resident_cache = base_cache.clone();
        #[cfg(all(target_os = "macos", feature = "metal"))]
        self.restore_prefix_cache_linear_metal(&mut resident_cache, resident_metal)?;
        if !self.setup_resident_full_decode(&mut resident_cache, 2, 0, false)? {
            return Err(InferError::Config(
                "xray résident-linear: setup résident full indisponible".to_string(),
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
                InferError::Config("xray résident-linear: verify résident absent".to_string())
            })?;
        let resident_hidden = resident_output.target_hidden.ok_or_else(|| {
            InferError::Config("xray résident-linear: capture résident absente".to_string())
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
                InferError::Dimension("xray résident-linear offset déborde".to_string())
            })?;
            let end = start.checked_add(hidden).ok_or_else(|| {
                InferError::Dimension("xray résident-linear fin déborde".to_string())
            })?;
            let reference_slice = reference_hidden.data().get(start..end).ok_or_else(|| {
                InferError::Dimension(format!(
                    "xray référence couche {layer_index} hors capture {:?}",
                    reference_hidden.shape()
                ))
            })?;
            let resident_slice = resident_hidden.data().get(start..end).ok_or_else(|| {
                InferError::Dimension(format!(
                    "xray résident couche {layer_index} hors capture {:?}",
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

    #[cfg(all(target_os = "macos", feature = "metal", feature = "devtools"))]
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
                    InferError::Metal("xray linear: état référence absent avant step".to_string())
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
                    InferError::Metal("xray linear: état référence absent après step".to_string())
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
            .ok_or_else(|| InferError::Shape("xray linear conv_dim déborde".to_string()))?;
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
                InferError::Metal("xray linear: état Metal linear-attn absent".to_string())
            })?
            .clone();
        let gpu_normed_state = metal.snapshot_linear_attn_state(&state)?;
        let cpu_normed_state = metal.snapshot_linear_attn_state(&state)?;
        let init_state_diff =
            metal.diff_linear_attn_states(&reference_state_before, &gpu_normed_state)?;

        let CausalDecoderCache { resident, .. } = &mut probe_cache;
        let arena = resident
            .as_mut()
            .ok_or_else(|| InferError::Metal("xray linear: arène résidente absente".to_string()))?;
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

        // À T>0 l'arène n'existe qu'en échantillonné opt-in : le rollback par
        // captures résidentes remplace alors le snapshot CPU et son rejeu. Le
        // chemin séquentiel du verify résident (arènes sans vérification batchée)
        // ne capture rien : le snapshot reste nécessaire dès qu'un rollback est
        // possible (plus d'un token à vérifier).
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let batched_rollback = gpu_argmax_enabled()
            && self.supports_resident_full_decode()
            && cache
                .resident
                .as_ref()
                .is_some_and(|arena| self.resident_layer_batch_supported(arena));
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let capture_rollback = batched_rollback
            || (drafts.len() <= 1
                && gpu_argmax_enabled()
                && cache.resident.is_some()
                && self.supports_resident_full_decode());
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let (batched_rollback, capture_rollback) = (false, false);
        let mut snapshot = if capture_rollback {
            None
        } else {
            Some(self.snapshot_speculative_cache(cache)?)
        };
        // À T>0 avec rollback résident, la ligne du dernier draft est vérifiée
        // aussi : si tout est accepté, le token bonus se tire de cette ligne au
        // lieu d'un pas de decode complet (32 ms sur le 27B).
        let bonus_row = options.temperature > f32::EPSILON && batched_rollback;
        let verified_drafts = if bonus_row {
            drafts.len()
        } else {
            drafts.len().saturating_sub(1)
        };
        let mut verify_tokens = Vec::with_capacity(verified_drafts + 1);
        verify_tokens.push(primary);
        verify_tokens.extend(drafts.iter().take(verified_drafts).copied());
        // Politique greedy de la requête pour cette vérification spéculative et ses
        // rejeux (rollback après rejet), quel que soit le type de tête (`Skip` sous
        // `SARAGOSSA_RUST_GPU_ARGMAX=0`) ; le prefill et l'extension de préfixe,
        // hors de cette fonction, gardent la sélection de l'AR.
        #[cfg(all(target_os = "macos", feature = "metal"))]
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
        // Logits finalisés d'une ligne cible : relus du verify résident, sinon
        // lm_head CPU sur l'état.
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
            #[cfg(all(target_os = "macos", feature = "metal"))]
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
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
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
                            "sampling MTP temp>0 sans distribution draft".to_string(),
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
            if options.stop_token_ids.contains(&target) {
                if accepted_now {
                    stats.accepted += 1;
                    stats.accepted_by_position[position] += 1;
                } else {
                    stats.rejected += 1;
                }
                *pending = target;
                *final_state = target_state;
                accepted_all = false;
                if position + 1 < verify_tokens.len() {
                    stats.rollbacks += 1;
                    let replay_len = position + 1;
                    #[cfg(all(target_os = "macos", feature = "metal"))]
                    if let Some(captures) = resident_captures.as_ref() {
                        self.restore_mtp_resident_progress(cache, captures, replay_len)?;
                    } else {
                        self.restore_mtp_snapshot_replay(
                            cache,
                            &mut snapshot,
                            &verify_tokens,
                            replay_len,
                            final_state,
                        )?;
                    }
                    #[cfg(not(all(target_os = "macos", feature = "metal")))]
                    {
                        self.restore_mtp_snapshot_replay(
                            cache,
                            &mut snapshot,
                            &verify_tokens,
                            replay_len,
                            final_state,
                        )?;
                    }
                }
                break;
            }
            if accepted_now {
                stats.accepted += 1;
                stats.accepted_by_position[position] += 1;
                accepted_history.push((target_state.clone(), draft));
                generated.push(draft);
                *final_state = target_state;
                verify_token = draft;
                if generated.len() >= max_new_tokens {
                    accepted_all = false;
                    if position + 1 < verify_tokens.len() {
                        stats.rollbacks += 1;
                        let replay_len = position + 1;
                        #[cfg(all(target_os = "macos", feature = "metal"))]
                        if let Some(captures) = resident_captures.as_ref() {
                            self.restore_mtp_resident_progress(cache, captures, replay_len)?;
                        } else {
                            self.restore_mtp_snapshot_replay(
                                cache,
                                &mut snapshot,
                                &verify_tokens,
                                replay_len,
                                final_state,
                            )?;
                        }
                        #[cfg(not(all(target_os = "macos", feature = "metal")))]
                        {
                            self.restore_mtp_snapshot_replay(
                                cache,
                                &mut snapshot,
                                &verify_tokens,
                                replay_len,
                                final_state,
                            )?;
                        }
                    }
                    break;
                }
            } else {
                stats.rejected += 1;
                *pending = target;
                *final_state = target_state;
                accepted_all = false;
                if position + 1 < verify_tokens.len() {
                    stats.rollbacks += 1;
                    let replay_len = position + 1;
                    #[cfg(all(target_os = "macos", feature = "metal"))]
                    if let Some(captures) = resident_captures.as_ref() {
                        self.restore_mtp_resident_progress(cache, captures, replay_len)?;
                    } else {
                        self.restore_mtp_snapshot_replay(
                            cache,
                            &mut snapshot,
                            &verify_tokens,
                            replay_len,
                            final_state,
                        )?;
                    }
                    #[cfg(not(all(target_os = "macos", feature = "metal")))]
                    {
                        self.restore_mtp_snapshot_replay(
                            cache,
                            &mut snapshot,
                            &verify_tokens,
                            replay_len,
                            final_state,
                        )?;
                    }
                }
                break;
            }
        }

        let bonus = if accepted_all && bonus_row {
            let position = verify_tokens.len().saturating_sub(1);
            let state = Tensor::row(target_states.row_slice(position)?.to_vec())?;
            let token = if dense {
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
        // Politique greedy de la requête pour cette vérification spéculative et ses
        // rejeux (rollback après rejet), quel que soit le type de tête (`Skip` sous
        // `SARAGOSSA_RUST_GPU_ARGMAX=0`) ; le prefill et l'extension de préfixe,
        // hors de cette fonction, gardent la sélection de l'AR.
        #[cfg(all(target_os = "macos", feature = "metal"))]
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
                    // Stop token accepté : exclu de la sortie comme en AR et MTP ;
                    // le tour suivant s'arrête sur ce `pending`.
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
            .ok_or_else(|| InferError::Shape("DFlash block_len déborde".to_string()))?;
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
                "DFlash states {:?}, attendu [{block_len},{}]",
                draft_states.shape(),
                self.final_norm.len()
            )));
        }
        let mut tokens = Vec::with_capacity(max_draft_tokens);
        // DFlash-MLX lit `draft_hidden[:, 1:, :]`: le premier rang porte le
        // `staged_first`, les propositions commencent sur les rangs masque.
        if let Some(selector) = draft.selector.as_ref() {
            // DFlash 2 : top-k des logits par position, puis parcours depuis l'ancre.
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
                "DFlash hidden={} incompatible avec trunk hidden={hidden}",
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

    /// Comme [`Self::prefill_cache_state_with_layer_capture`], mais rend les
    /// états finaux normés de toutes les positions (`[seq, hidden]`) quand
    /// `all_rows` est vrai, nécessaires pour semer l'historique MTP committed à
    /// côté des captures DFlash ; sinon le prefill résident ne rend que la
    /// dernière (le repli CPU rend toujours toutes les lignes).
    /// Les captures rendent `(from, hidden)` : `keep_rows` borne leur queue
    /// résidente. Le repli CPU du prefill complet ignore cette borne et rend
    /// encore toutes les lignes avec `from = 0` ; l'appelant tronque ensuite.
    #[cfg(feature = "devtools")]
    pub(super) fn prefill_cache_state_with_layer_capture_all(
        &self,
        prompt: &[usize],
        layer_ids: &[usize],
        keep_rows: usize,
        all_rows: bool,
    ) -> Result<(CausalDecoderCache, Tensor, PrefixCaptures)> {
        if prompt.is_empty() {
            return Err(InferError::Dimension("prompt token vide".to_string()));
        }
        validate_capture_layer_ids(layer_ids, self.layers.len())?;
        // Chemin rapide : le prefill résident fusionné copie les sorties des couches
        // cibles pendant l'encodage (3 s contre ~21 s per-op sur 732 tokens). Même
        // prefill que l'AR et le MTP du CLI, donc même trajectoire greedy.
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if let Some((cache, final_hidden, captures)) = self
            .prefill_resident_cache_hidden_and_captures(
                prompt,
                layer_ids,
                keep_rows,
                // Sans historique MTP à semer, seul l'état de la dernière position
                // sert : relire les `seq` lignes coûtait 3 × 5,4 Go à 256k.
                !all_rows,
                crate::runtime_flags::prefill_resident_chunk_tokens(),
            )?
        {
            let target_hidden = captures.ok_or_else(|| {
                InferError::Config("prefill résident sans captures de couches".to_string())
            })?;
            let final_hidden = final_hidden.into_tensor(self.final_norm.data().len())?;
            let final_states = rms_norm(&final_hidden, &self.final_norm, self.config.rms_eps)?;
            return Ok((cache, final_states, target_hidden));
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let _ = (keep_rows, all_rows);
        // Repli per-op à froid : son K/V est alloué ici, hors du prefill résident.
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
                "capture hidden batch vide".to_string(),
            ));
        }
        validate_capture_layer_ids(layer_ids, self.layers.len())?;
        if cache.layers.len() != self.layers.len() {
            return Err(InferError::Dimension(format!(
                "cache couches={} incompatible avec décodeur couches={}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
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
            .map_err(|source| InferError::Config(format!("ouverture trace MTP: {source}")))?;
        file.write_all(line.as_bytes())
            .map_err(|source| InferError::Config(format!("écriture trace MTP: {source}")))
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
            .map_err(|source| {
                InferError::Config(format!("ouverture trace verify MTP: {source}"))
            })?;
        file.write_all(line.as_bytes())
            .map_err(|source| InferError::Config(format!("écriture trace verify MTP: {source}")))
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
            .ok_or_else(|| InferError::Config("forward MTP sans tête chargée".to_string()))?;
        self.mtp_head_forward(
            head,
            hidden,
            next_id,
            position,
            mtp_cache,
            self.forward_runtime(),
        )
    }

    /// Forward d'une tête MTP sous un runtime donné : les oracles forcent le
    /// CPU et comparent des têtes chargées autrement que `self.mtp`.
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

    /// [`Self::mtp_head_forward`] avec l'entrée de la MLP, dont les oracles tirent
    /// l'écart du routeur MoE.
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

    /// Pré-remplit le cache K/V et renvoie les logits du dernier token du prompt.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le prompt est vide ou si un passage forward échoue.
    pub fn prefill_cache(&self, prompt: &[usize]) -> Result<(CausalDecoderCache, Tensor)> {
        let (cache, final_state) = self.prefill_cache_state(prompt)?;
        let logits = self.logits_from_final_state(&final_state)?;
        Ok((cache, logits))
    }

    /// Capture le prefill Gemma 4 MoE dans un répertoire neuf (feature `devtools`).
    ///
    /// Utilise le runtime attaché : CPU f32, ou Metal per-op avec
    /// `SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4=0`, sans cache de préfixe ni
    /// snapshot disque. Aucun poids ni token n'est téléchargé.
    ///
    /// # Errors
    ///
    /// Refuse un modèle hors Gemma 4 MoE, un prefill résident fusionné, une
    /// capture incomplète ou un répertoire déjà existant.
    #[cfg(feature = "devtools")]
    pub fn dump_gemma4_layers(&self, prompt: &[usize], directory: &Path) -> Result<Tensor> {
        if prompt.is_empty() || !self.config.is_gemma4 || !self.config.parallel_moe {
            return Err(InferError::Config(
                "dump réservé à un prompt Gemma 4 MoE non vide".into(),
            ));
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if self.forward_runtime().metal_executor().is_some()
            && crate::runtime_flags::prefill_resident_gemma4_enabled()
        {
            return Err(InferError::Config("dump: désactiver SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4 (chemin fusionné non instrumenté)".into()));
        }
        let backend = "cpu-f32";
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let backend = if self.forward_runtime().metal_executor().is_some() {
            "metal-per-op"
        } else {
            backend
        };
        #[cfg(all(target_os = "macos", feature = "metal"))]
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

    /// Préremplit le cache sans consulter ni alimenter le prefix cache.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le prompt est vide ou si un passage forward échoue.
    pub fn prefill_cache_uncached(&self, prompt: &[usize]) -> Result<(CausalDecoderCache, Tensor)> {
        let (cache, final_state) = self.prefill_cache_state_uncached(prompt)?;
        let logits = self.logits_from_final_state(&final_state)?;
        Ok((cache, logits))
    }

    /// Pré-remplit un prompt sans consulter le cache interne du décodeur.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le prompt est vide ou si le forward échoue.
    pub fn prefill_prompt_state_uncached(
        &self,
        prompt: &[usize],
    ) -> Result<CausalDecoderPromptState> {
        let (cache, final_state) = self.prefill_cache_state_uncached(prompt)?;
        Ok(CausalDecoderPromptState::new(cache, final_state))
    }

    /// Prolonge un état de prompt avec un suffixe tokenisé.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si l'état ou le forward du suffixe échoue.
    pub fn extend_prompt_state(
        &self,
        state: &mut CausalDecoderPromptState,
        suffix: &[usize],
    ) -> Result<()> {
        if suffix.is_empty() {
            return Ok(());
        }
        self.ensure_prompt_within_prefill_cap(state.cache.position + suffix.len())?;
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let _scratch_buffer_scope = self.scratch_buffer_scope();
        let (final_states, _) =
            self.forward_suffix_batched(&mut state.cache, suffix, None, usize::MAX, false)?;
        state.final_state = Tensor::row(final_states.last_row()?.to_vec())?;
        Ok(())
    }

    /// Couches du prefill résident pour prolonger un préfixe jusqu'à `seq`
    /// tokens, si le modèle et le backend le permettent.
    #[cfg(all(target_os = "macos", feature = "metal"))]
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
        // `resident_metal` comme le prefill à froid : flint n'a pas de
        // runtime per-op Metal, mais son prefill résident prolonge un préfixe.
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

    /// Vrai si prolonger un préfixe jusqu'à `seq` tokens passe par le prefill
    /// résident, dont le coût par token est celui d'un prefill à froid : tout
    /// hit de cache est alors rentable.
    pub fn prefix_extend_as_cheap_as_cold(&self, seq: usize) -> bool {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            self.resident_extend_layers(seq).is_some()
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        {
            let _ = seq;
            false
        }
    }

    /// Prolonge `cache` de `suffix` par le prefill résident par morceaux : le KV
    /// CPU du préfixe est recopié sur le GPU, l'état linéaire GPU avance en
    /// place. Rend le hidden final non normé de chaque position du suffixe (de
    /// la seule dernière avec `last_row_only`) et les captures de
    /// `capture_layer_ids` (`[kept, n * hidden]`, au plus `keep_rows` lignes)
    /// avec leur position absolue de départ. `None` :
    /// préconditions non réunies, cache intact (repli sur l'extension en lignes).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le forward résident échoue ; l'état linéaire a pu
    /// avancer, il n'y a donc pas de repli.
    #[cfg(all(target_os = "macos", feature = "metal"))]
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
        // Le seuil départage le prefill résident et l'extension en lignes,
        // que flint n'a pas : son repli est le forward CPU (~0,6 s par token).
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
        // Les replis ci-dessous avertissent une fois pour flint, dont
        // l'extension retombe alors sur le forward CPU.
        // Un KV déjà monté sur le GPU (decode résident) deviendrait périmé.
        if cache.resident.is_some() || cache.layers.iter().any(|layer| layer.full.is_some()) {
            return self.resident_prefill_ineligible("K/V déjà monté sur le GPU");
        }
        let Some((metal, spec, layers)) = self.resident_extend_layers(start + suffix.len()) else {
            return self.resident_prefill_ineligible("prolongement résident hors contrat");
        };
        let mut prefix_layers = Vec::with_capacity(layers.len());
        for (layer_cache, layer) in cache.layers.iter().zip(&layers) {
            prefix_layers.push(match layer.attention {
                crate::metal_backend::PrefillAttentionLayer::Full { .. } => {
                    if layer_cache.len() != start {
                        return self.resident_prefill_ineligible("K/V du préfixe incomplet");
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
            // L'état linéaire a avancé en place dans le buffer du cache.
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
                    // Vue entière de tout le K/V (préfixe recopié dans un
                    // buffer neuf, ou prolongé en place dans le sien) : elle
                    // remplace les segments, les snapshots gardent les leurs.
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

    /// Capture les états Metal attachés à un état de prompt.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la copie GPU du snapshot échoue.
    pub fn snapshot_prompt_state_metal(
        &self,
        state: &CausalDecoderPromptState,
    ) -> Result<CausalDecoderPromptMetalSnapshot> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            Ok(CausalDecoderPromptMetalSnapshot {
                linear: self.snapshot_prefix_cache_linear_metal(&state.cache)?,
            })
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        {
            let _ = (self, state);
            Ok(CausalDecoderPromptMetalSnapshot::default())
        }
    }

    /// Copie un snapshot Metal pour le restaurer sans aliaser l'entrée cache.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la copie GPU du snapshot échoue.
    pub fn copy_prompt_state_metal_snapshot(
        &self,
        snapshot: &CausalDecoderPromptMetalSnapshot,
    ) -> Result<CausalDecoderPromptMetalSnapshot> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            Ok(CausalDecoderPromptMetalSnapshot {
                linear: self.copy_prefix_cache_linear_metal(&snapshot.linear)?,
            })
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        {
            let _ = (self, snapshot);
            Ok(CausalDecoderPromptMetalSnapshot::default())
        }
    }

    /// Restaure les états Metal dans un état de prompt cloné.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le nombre de couches diverge ou si le blit échoue.
    pub fn restore_prompt_state_metal(
        &self,
        state: &mut CausalDecoderPromptState,
        snapshot: CausalDecoderPromptMetalSnapshot,
    ) -> Result<()> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            self.restore_prefix_cache_linear_metal(&mut state.cache, snapshot.linear)
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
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

    /// Comme [`Self::prefill_cache_state`], avec le nombre de tokens du prompt
    /// repris du cache de préfixe.
    pub(super) fn prefill_cache_state_reused(
        &self,
        prompt: &[usize],
    ) -> Result<(CausalDecoderCache, Tensor, usize)> {
        self.prefill_cache_state_snapshot_mode(prompt, SnapshotMode::Ar)
    }

    fn prefill_cache_state_snapshot_mode(
        &self,
        prompt: &[usize],
        mode: SnapshotMode,
    ) -> Result<(CausalDecoderCache, Tensor, usize)> {
        // NOTE: le plafond précède tout calcul GPU, y compris le prefill de
        // l'ancre alignée et le prolongement d'une entrée du cache de préfixe.
        self.ensure_prompt_within_prefill_cap(prompt.len())?;
        let snapshot = self.snapshot_request(prompt, mode)?;
        if super::persistent_prefix_enabled() && prefix_cache_enabled() {
            if let Some(((cache, final_state), reused)) = self.prefix_cache_get(prompt)? {
                self.snapshot_save(&snapshot, &cache, &final_state, None, None);
                return Ok((cache, final_state, reused));
            }
        }
        if let Some(state) = self.snapshot_load(&snapshot) {
            let pair = (state.cache, state.final_state);
            if super::persistent_prefix_enabled() && prefix_cache_enabled() {
                self.prefix_cache_put(prompt, &pair, None, None)?;
            }
            return Ok((pair.0, pair.1, prompt.len()));
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let _gpu_alloc_trace = self.trace_gpu_alloc_scope("prefill");
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let _scratch_buffer_scope = self.scratch_buffer_scope();
        if prompt.is_empty() {
            return Err(InferError::Dimension("prompt token vide".to_string()));
        }
        if prefix_cache_enabled() {
            if let Some(((cache, final_state), reused)) = self.prefix_cache_get(prompt)? {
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
            // Prompt complet pour les hits exacts, sans évincer l'ancre.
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let _gpu_alloc_trace = self.trace_gpu_alloc_scope("prefill");
        #[cfg(all(target_os = "macos", feature = "metal"))]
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

    /// Prefill avec historique MTP committed ; la quatrième valeur compte les
    /// tokens du prompt repris du cache de préfixe.
    /// `on_final_state` reçoit l'état normé de la dernière position dès qu'il
    /// est connu, avant le semis de l'historique MTP ; s'il rend `false`, le
    /// semis est abandonné (historique vide, rien n'entre au cache de préfixe).
    pub(super) fn prefill_cache_state_with_mtp_history(
        &self,
        prompt: &[usize],
        on_final_state: &mut dyn FnMut(&Tensor) -> Result<bool>,
    ) -> Result<(CausalDecoderCache, Tensor, LayerKvCache, usize)> {
        self.prefill_cache_state_with_mtp_history_split(prompt, on_final_state, true)
    }

    /// Corps de [`Self::prefill_cache_state_with_mtp_history`] ; `split`
    /// calcule un prompt à froid en deux temps, ancre puis queue.
    fn prefill_cache_state_with_mtp_history_split(
        &self,
        prompt: &[usize],
        on_final_state: &mut dyn FnMut(&Tensor) -> Result<bool>,
        split: bool,
    ) -> Result<(CausalDecoderCache, Tensor, LayerKvCache, usize)> {
        if prompt.is_empty() {
            return Err(InferError::Dimension("prompt token vide".to_string()));
        }
        let snapshot = self.snapshot_request(prompt, SnapshotMode::MtpCommitted)?;
        if super::persistent_prefix_enabled() && prefix_cache_enabled() {
            if let Some(hit) = self.prefix_cache_get_with_mtp_history(prompt, on_final_state)? {
                if hit.2.len() == prompt.len().saturating_sub(1) {
                    self.snapshot_save(&snapshot, &hit.0, &hit.1, Some(&hit.2), None);
                }
                return Ok(hit);
            }
        }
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
            eprintln!("state_snapshot refusé : historique MTP absent; prefill normal");
        }
        if prefix_cache_enabled() {
            // Après redémarrage ou éviction RAM, le tour suivant d'un agent
            // prolonge le prompt : sa clé exacte n'est jamais sur SSD. La
            // frontière alignée la plus longue passe par le cache RAM, qui la
            // prolonge comme un hit mémoire.
            // ponytail: un hit RAM plus court, consulté avant, reste préféré.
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
            if let Some(hit) = self.prefix_cache_get_with_mtp_history(prompt, on_final_state)? {
                if hit.2.len() == prompt.len().saturating_sub(1) {
                    self.snapshot_save(&snapshot, &hit.0, &hit.1, Some(&hit.2), None);
                }
                return Ok(hit);
            }
        }
        // L'ancre passe par le même prefill (et entre au cache), la queue par
        // l'extension de l'entrée ainsi créée.
        if let Some(anchor) = (split && prefix_cache_enabled())
            .then(|| self.prefix_anchor(prompt.len(), 0))
            .flatten()
        {
            let (cache, final_state, history, reused) = self
                .prefill_cache_state_with_mtp_history_split(
                    &prompt[..anchor],
                    &mut |_| Ok(true),
                    false,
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let trace_setup = mtp_setup_trace_enabled();
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let trace_setup = false;
        let t_main = trace_setup.then(Instant::now);
        // Chemin rapide : le prefill principal MTP passait par la boucle per-op
        // `forward_prefill` (≈ 2× l'AR), alors que l'AR emprunte le prefill résident
        // fusionné. On route le prefill principal MTP par ce MÊME chemin rapide et
        // on dérive les états normés de TOUTES les positions (nécessaires au seed de
        // l'historique MTP committed) depuis le hidden final résident. Repli per-op
        // si le chemin résident décline (préconditions) ou par coupe-circuit.
        let (cache, final_states) = {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            let resident = if mtp_prefill_resident_enabled() {
                self.prefill_resident_cache_and_hidden(prompt)?
            } else {
                None
            };
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            let resident: Option<(CausalDecoderCache, Tensor)> = None;
            match resident {
                // Hidden lu en place : la norme finale de tout le prompt passe
                // au semis GPU, seule la dernière ligne est normée ici.
                #[cfg(all(target_os = "macos", feature = "metal"))]
                Some((cache, crate::metal_backend::PrefillKvRows::Shared(raw)))
                    if crate::runtime_flags::mtp_seed_gpu_enabled() =>
                {
                    (cache, PromptStates::Raw(raw))
                }
                Some((cache, final_hidden)) => {
                    #[cfg(all(target_os = "macos", feature = "metal"))]
                    let final_hidden = final_hidden.into_tensor(self.final_norm.data().len())?;
                    let final_states =
                        rms_norm(&final_hidden, &self.final_norm, self.config.rms_eps)?;
                    (cache, PromptStates::Normed(final_states))
                }
                None => {
                    // Repli per-op à froid : K/V alloué ici, hors du prefill résident.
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
            #[cfg(all(target_os = "macos", feature = "metal"))]
            PromptStates::Raw(raw) => {
                let last = raw.as_slice().len().checked_sub(hidden).ok_or_else(|| {
                    InferError::Dimension("prefill MTP sans ligne finale".to_string())
                })?;
                let row = Tensor::row(raw.as_slice()[last..].to_vec())?;
                rms_norm(&row, &self.final_norm, self.config.rms_eps)?
            }
        };
        if let Some(t) = t_main {
            eprintln!("mtp_setup prefill_main_us={}", t.elapsed().as_micros());
        }
        if !on_final_state(&final_state)? {
            return Ok((cache, final_state, LayerKvCache::default(), 0));
        }
        let t_history = trace_setup.then(Instant::now);
        let mut mtp_history = LayerKvCache::default();
        let seeded = prompt.len().saturating_sub(1);
        let normed = match final_states {
            PromptStates::Normed(states) => Some(states),
            #[cfg(all(target_os = "macos", feature = "metal"))]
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
            eprintln!(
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

    /// Sème l'historique MTP committed en un forward batché de la tête : la ligne
    /// `i` de `states` (état final normé d'une position) est appariée au token `i`
    /// qui la suit. Même calcul que [`Self::mtp_forward_post_hidden`] répété, sans
    /// le MLP final dont seul le cache K/V d'attention importe ici.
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

    /// Sème l'historique depuis le hidden final non normé `raw` (vue du buffer
    /// du prefill), norme finale comprise, sur le GPU. `false` : semis GPU
    /// indisponible pour cette tête, historique intact.
    #[cfg(all(target_os = "macos", feature = "metal"))]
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
                // L'éligibilité ne dépend que de la tête : seul le premier bloc
                // peut refuser, avant toute écriture.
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
            .ok_or_else(|| InferError::Config("forward MTP sans tête chargée".to_string()))?;
        let hidden = self.final_norm.data().len();
        if states.len() != tokens.len() * hidden {
            return Err(InferError::Dimension(format!(
                "semis MTP : {} états pour {} tokens",
                states.len() / hidden.max(1),
                tokens.len()
            )));
        }
        let runtime = self.forward_runtime();
        #[cfg(all(target_os = "macos", feature = "metal"))]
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

    /// Chemin de référence du semis par opérations séparées (repli et oracle de
    /// [`Self::seed_mtp_history_chunk_metal`]) ; le FC et K/V passent par
    /// les projections Metal quand elles existent : la dérive mesurée par le
    /// test d'oracle porte sur les normes, RoPE et le GEMM tuilé.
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

    /// Variante Metal de [`Self::seed_mtp_history_chunk`] : un command buffer par
    /// bloc au lieu de normes CPU et de trois allers-retours GPU. Rend `false`,
    /// sans rien écrire, quand la tête sort du contrat des kernels (RoPE non
    /// rotate-half, échelle de position, fenêtre, K=V, biais) ; le CPU sème alors.
    #[cfg(all(target_os = "macos", feature = "metal"))]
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

    #[cfg(all(target_os = "macos", feature = "metal"))]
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
            .ok_or_else(|| InferError::Dimension("head_dim manquant (semis MTP)".to_string()))?;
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

    /// Le semis consomme chaque hidden avant réutilisation du scratch. Les
    /// snapshots de préfixe partagent le K/V figé, comme celui du tronc.
    /// Avec `layer_ids` non vide (prefill DFlash), rend aussi les captures de
    /// ces couches bornées à `keep_rows`, sans relire ni normer les états de
    /// toutes les positions.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[expect(
        clippy::type_complexity,
        reason = "cache, état final, captures facultatives et historique MTP"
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
        // Sans couche cible (MTP seul), aucune capture n'est demandée.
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

    /// KV de l'historique MTP committed à partir des lignes du semis GPU.
    #[cfg(all(target_os = "macos", feature = "metal"))]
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

    /// FC de la tête sur un bloc du semis. Côté Metal, la projection batchée
    /// passe par le GEMM tuilé au lieu du qmv ligne à ligne de `forward`, qui
    /// redéquantifiait le poids pour chaque ligne du bloc.
    fn seed_mtp_fc(
        &self,
        fc: &crate::linear::Linear,
        input: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if let Some(metal) = runtime.metal_executor().filter(|_| fc.bias().is_none()) {
            let [x] = metal.project_biasless(input, [fc])?;
            return Ok(x);
        }
        fc.forward_with_runtime(input, runtime)
    }

    /// `(alignement, suffixe minimal)` des reprises du cache de préfixe pour un
    /// prompt de `len` tokens, quand son extension passe par le prefill
    /// résident (cf. [`crate::runtime_flags::prefix_align`]). `None` :
    /// reprise à toute longueur, comme avant l'alignement.
    fn prefix_align_policy(&self, len: usize) -> Option<(usize, usize)> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let (align, tail) = self.prefix_resume_align()?;
            self.prefix_extend_as_cheap_as_cold(len)
                .then_some((align, tail))
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        {
            let _ = len;
            None
        }
    }

    /// Ancre d'un prompt de `len` tokens repris depuis `from` : la plus grande
    /// longueur alignée suivie d'au moins le suffixe minimal, elle-même à au
    /// moins un suffixe minimal de `from`. Le prompt est calculé en deux temps,
    /// ancre puis queue. L'ancre entre au cache pour les extensions, le prompt
    /// complet pour les hits exacts : la requête suivante
    /// qui la prolonge refait les mêmes calculs que son prefill à froid.
    fn prefix_anchor(&self, len: usize, from: usize) -> Option<usize> {
        let (align, tail) = self.prefix_align_policy(len)?;
        let anchor = len.checked_sub(tail)? / align * align;
        (anchor >= from + tail).then_some(anchor)
    }

    /// Hit du cache de préfixe prolongé jusqu'à `prompt`, avec le nombre de
    /// tokens repris de l'entrée.
    #[allow(clippy::type_complexity)]
    fn prefix_cache_get(
        &self,
        prompt: &[usize],
    ) -> Result<Option<((CausalDecoderCache, Tensor), usize)>> {
        let Some((mut output, cached_len, _, captures)) =
            self.prefix_cache_hit(prompt, false, usize::MAX)?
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
                // Les longueurs alignées (l'ancre comprise) servent aux
                // extensions ; le prompt complet, calculé comme à froid, aux
                // hits exacts, sans évincer son ancre.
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

    /// Couches et fenêtre des captures DFlash à prolonger quand un autre chemin
    /// (MTP, AR) étend une entrée qui en porte. Sans elles, l'entrée prolongée
    /// remplace celle du tour DFlash et le tour DFlash suivant repart d'un
    /// prefill complet (alternance du routage par classe de prompt).
    #[cfg(all(target_os = "macos", feature = "metal", feature = "devtools"))]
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

    #[cfg(not(all(target_os = "macos", feature = "metal", feature = "devtools")))]
    fn dflash_capture_window(
        &self,
        _captures: Option<&PrefixCaptures>,
    ) -> Option<(Vec<usize>, usize)> {
        None
    }

    /// Variante DFlash de [`Self::prefix_cache_get`] : exige une entrée portant
    /// les captures de `layer_ids` et prolonge état et captures sur le suffixe
    /// par le prefill résident borné par défaut, avec le forward per-op en repli.
    /// Rend `(cache, état final, captures, from)` avec les captures bornées aux
    /// `keep_rows` dernières positions, partagées pour un hit exact sans troncature.
    #[cfg(feature = "devtools")]
    #[expect(
        clippy::type_complexity,
        reason = "état du cache, état final, captures partagées et position absolue"
    )]
    pub(super) fn prefix_cache_get_with_captures(
        &self,
        prompt: &[usize],
        layer_ids: &[usize],
        keep_rows: usize,
    ) -> Result<Option<(CausalDecoderCache, Tensor, Arc<Tensor>, usize)>> {
        let Some((mut output, cached_len, history, Some(captures))) =
            self.prefix_cache_hit(prompt, false, keep_rows)?
        else {
            return Ok(None);
        };
        // Même couches et captures couvrant toute la fenêtre demandée
        // (`prompt.len() - keep_rows ..`) ; sinon l'entrée vient d'un drafter à
        // fenêtre plus courte et le prefill complet la remplace.
        if captures.layer_ids != layer_ids || captures.from > prompt.len().saturating_sub(keep_rows)
        {
            return Ok(None);
        }
        if crate::runtime_flags::env_flag("SARAGOSSA_RUST_DFLASH_PROFILE", false) {
            eprintln!(
                "dflash_prefill hit cached_len={cached_len} prompt={} captures_from={}",
                prompt.len(),
                captures.from
            );
        }
        if cached_len == prompt.len() {
            return Ok(Some((output.0, output.1, captures.hidden, captures.from)));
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
        .map(|(captures, _)| Some((output.0, output.1, captures.hidden, captures.from)))
    }

    /// Prolonge un état couvrant `prompt[..cached_len]`, ses captures DFlash et
    /// son éventuel historique MTP jusqu'à `prompt`, en passant par l'ancre
    /// (seule insérée au cache quand elle existe). Rend les captures et
    /// l'historique finaux.
    #[cfg(feature = "devtools")]
    #[expect(
        clippy::too_many_arguments,
        reason = "état, captures, historique et fenêtre du drafter"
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
                InferError::Config("extension DFlash sans captures de couches".to_string())
            })?;
            // Entrée semée par un prefill DFlash avec bascule : l'historique MTP
            // suit le suffixe, pour que le repli MTP après bascule retrouve l'entrée.
            history = history
                .map(|mut history| {
                    self.extend_mtp_history_suffix(&output.1, &final_states, suffix, &mut history)?;
                    Ok::<_, InferError>(history)
                })
                .transpose()?;
            output.1 = Tensor::row(final_states.last_row()?.to_vec())?;
            captures = stitch_captures(captures, suffix_captures, covered, end, keep_rows)?;
            covered = end;
            // Ancres et longueurs alignées pour les extensions, prompt
            // complet pour les hits exacts (sans évincer son ancre).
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

    /// Comme [`Self::prefill_cache_state_with_layer_capture`], via le cache de
    /// préfixe (hit exact, extension résidente ou per-op du suffixe, sinon prefill complet
    /// puis insertion). Les captures rendues couvrent `from..prompt.len()`, au
    /// plus `keep_rows` positions ; `from` est la quatrième valeur.
    #[cfg(feature = "devtools")]
    pub(in crate::decoder) fn prefill_cache_state_with_layer_capture_cached(
        &self,
        prompt: &[usize],
        layer_ids: &[usize],
        keep_rows: usize,
        drafter: Option<&DFlashDraft>,
    ) -> Result<(CausalDecoderCache, Tensor, Arc<Tensor>, usize)> {
        let snapshot = if crate::runtime_flags::state_snapshot_dir().is_some()
            || super::persistent_prefix_enabled()
        {
            self.snapshot_request_dflash(
                prompt,
                SnapshotMode::Dflash(format!("{layer_ids:?}:{keep_rows}")),
                drafter,
            )?
        } else {
            None
        };
        if super::persistent_prefix_enabled() && prefix_cache_enabled() {
            if let Some(hit) = self.prefix_cache_get_with_captures(prompt, layer_ids, keep_rows)? {
                let history = self.prefix_cache.lock().ok().and_then(|cache| {
                    cache
                        .entries
                        .iter()
                        .find(|entry| entry.tokens == prompt)
                        .and_then(|entry| entry.mtp_history.clone())
                });
                if !self.dflash_switch_needs_history() || history.is_some() {
                    let captures = PrefixCaptures::new(layer_ids, hit.3, Arc::clone(&hit.2));
                    self.snapshot_save(
                        &snapshot,
                        &hit.0,
                        &hit.1,
                        history.as_ref(),
                        Some(&captures),
                    );
                }
                return Ok(hit);
            }
        }
        if let Some(state) = self.snapshot_load(&snapshot) {
            if let Some(captures) = state.captures {
                if captures.layer_ids == layer_ids
                    && (!self.dflash_switch_needs_history() || state.history.is_some())
                {
                    let pair = (state.cache, state.final_state);
                    if prefix_cache_enabled() {
                        self.prefix_cache_put(
                            prompt,
                            &pair,
                            state.history.as_ref(),
                            Some(&captures),
                        )?;
                    }
                    return Ok((pair.0, pair.1, captures.hidden, captures.from));
                }
            }
            eprintln!(
                "state_snapshot refusé : captures ou historique DFlash absents; prefill normal"
            );
        }
        let profile = crate::runtime_flags::env_flag("SARAGOSSA_RUST_DFLASH_PROFILE", false);
        let started = Instant::now();
        // NOTE: la lecture du cache de préfixe rend les captures mais pas son
        // historique MTP : un prefill complet garantit une publication DFlash
        // complète. Après un hit disque, réinsérer aussi cet historique permet
        // les extensions de préfixe et la bascule vers MTP hors mode instantané.
        if snapshot.is_none() && prefix_cache_enabled() {
            if let Some(hit) = self.prefix_cache_get_with_captures(prompt, layer_ids, keep_rows)? {
                if profile {
                    eprintln!(
                        "dflash_prefill source=prefix_cache prompt={} from={} ms={}",
                        prompt.len(),
                        hit.3,
                        started.elapsed().as_millis()
                    );
                }
                return Ok(hit);
            }
        }
        // Lu une seule fois : `dflash_switch_min` relit l'environnement à chaque
        // appel, le semis doit voir la même décision que le prefill.
        let needs_history = self.dflash_switch_needs_history();
        let anchor = prefix_cache_enabled()
            .then(|| self.prefix_anchor(prompt.len(), 0))
            .flatten();
        let head = &prompt[..anchor.unwrap_or(prompt.len())];
        // Semis sur GPU pendant le prefill (comme MTP committed) : le semis CPU
        // depuis les états normés de toutes les positions coûtait +5,7 % de
        // prefill à 32k (16 novembre).
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let fused = if needs_history {
            self.prefill_resident_with_mtp_history(head, layer_ids, keep_rows)?
        } else {
            None
        };
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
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
                prompt,
                anchor,
                layer_ids,
                keep_rows,
            )?;
        }
        if profile {
            eprintln!(
                "dflash_prefill source=full prompt={} from={} ms={}",
                prompt.len(),
                captures.from,
                started.elapsed().as_millis()
            );
        }
        self.snapshot_save(
            &snapshot,
            &state.0,
            &state.1,
            mtp_history.as_ref(),
            Some(&captures),
        );
        Ok((state.0, state.1, captures.hidden, captures.from))
    }

    /// Variante committed de [`Self::prefix_cache_get`] : exige une entrée avec
    /// historique MTP et prolonge cet historique sur le suffixe avec les états
    /// finaux du forward d'extension (l'état de la dernière position couverte est
    /// l'état final de l'entrée).
    fn prefix_cache_get_with_mtp_history(
        &self,
        prompt: &[usize],
        on_final_state: &mut dyn FnMut(&Tensor) -> Result<bool>,
    ) -> Result<Option<(CausalDecoderCache, Tensor, LayerKvCache, usize)>> {
        let Some((output, cached_len, Some(history), captures)) =
            self.prefix_cache_hit(prompt, true, usize::MAX)?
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

    /// Prolonge un état couvrant `prompt[..cached_len]` et son historique MTP
    /// jusqu'à `prompt`, en passant par l'ancre (seule insérée au cache quand
    /// elle existe).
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
                // Ancres et longueurs alignées pour les extensions, prompt
                // complet pour les hits exacts (sans évincer son ancre).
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

    /// Prolonge l'historique MTP committed d'une entrée sur `suffix` : l'état de
    /// la dernière position couverte (`previous_final_state`) est apparié au
    /// premier token du suffixe, puis les états du forward d'extension aux
    /// suivants (la dernière position n'a pas encore de token suivant).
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

    /// Vrai si le prefill DFlash doit semer l'historique MTP committed : bascule
    /// armée, ou routage par classe de prompt, dont le tour MTP suivant prolonge
    /// l'entrée DFlash au lieu de repartir d'un prefill complet. Sans cet
    /// historique, MTP reprendrait l'entrée en historique frais, 26 % plus lent
    /// en decode (P1, P2, 16 novembre).
    #[cfg(feature = "devtools")]
    fn dflash_switch_needs_history(&self) -> bool {
        self.mtp.is_some()
            && (dflash_switch_min() > 0.0 || crate::runtime_flags::spec_route_enabled())
            && mtp_history_policy() == MtpHistoryPolicy::Committed
    }

    /// Historique MTP committed semé par le prefill DFlash quand la bascule
    /// (`SARAGOSSA_RUST_DFLASH_SWITCH_MIN`) est active : le repli MTP après
    /// bascule retrouve alors l'entrée du cache de préfixe au lieu de re-préremplir
    /// prompt + généré. Appelé seulement quand
    /// [`Self::dflash_switch_needs_history`] est vrai.
    ///
    /// NOTE: semé aussi pour une requête avec stop sequences, pour laquelle la
    /// boucle résidente coupe pourtant la bascule ; le prefill ne voit pas les
    /// options et l'entrée reste utile aux requêtes suivantes du même préfixe.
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
                "historique MTP de bascule : {} valeurs d'états finaux, {} attendues",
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

    /// Plus longue entrée du prefix cache couvrant un préfixe de `prompt`, état
    /// linear-attn Metal restauré. Renvoie l'état, la longueur couverte et
    /// l'historique MTP s'il a été enregistré ; `with_mtp_history` rend une entrée
    /// sans historique invisible. Les captures sont bornées à `capture_keep_rows`
    /// avant copie, même si l'entrée a été enregistrée sans borne.
    #[allow(clippy::type_complexity)]
    pub(super) fn prefix_cache_hit(
        &self,
        prompt: &[usize],
        with_mtp_history: bool,
        capture_keep_rows: usize,
    ) -> Result<
        Option<(
            (CausalDecoderCache, Tensor),
            usize,
            Option<LayerKvCache>,
            Option<PrefixCaptures>,
        )>,
    > {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let cheap_extend = self.prefix_extend_as_cheap_as_cold(prompt.len());
        // Une extension ne repart que d'une entrée alignée, suivie d'au moins
        // `tail` tokens : sinon elle diffère du prefill à froid.
        let align_policy = self.prefix_align_policy(prompt.len());
        let mut cache = self
            .prefix_cache
            .lock()
            .map_err(|_| InferError::Config("cache préfixe empoisonné".to_string()))?;
        let Some(index) = longest_prefix_entry_index_where(&cache.entries, prompt, |len| {
            align_policy.is_none_or(|(align, tail)| {
                len == prompt.len() || (len % align == 0 && prompt.len() - len >= tail)
            })
        }) else {
            return Ok(None);
        };
        if with_mtp_history
            && !cache.entries[index]
                .mtp_history
                .as_ref()
                .is_some_and(super::mtp_history::compatible)
        {
            return Ok(None);
        }
        // ponytail: le suffixe coûte 31 ms par token en per-op et 5 à 9 ms en
        // lignes résidentes (nuit du 20 au 21 octobre, 27B 4 bits) contre 4 à 5 ms
        // pour le prefill résident complet : au-delà d'un huitième (per-op) ou de
        // la moitié (lignes) du prompt à recalculer, repartir de zéro est plus rapide.
        // Quand l'extension passe par le prefill résident (coût par token d'un
        // prefill à froid, mêmes conditions que `extend_cache_metal_resident` :
        // une entrée clonée n'a ni arène ni KV monté, son état linéaire est
        // restauré), tout hit est rentable : un tour de conversation qui double
        // le prompt reprend quand même son préfixe.
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let suffix = prompt.len() - cache.entries[index].tokens.len();
            let resident_extend =
                cheap_extend && suffix >= crate::runtime_flags::prefix_extend_resident_min_tokens();
            if prefill_resident_enabled()
                && self.forward_runtime().metal_executor().is_some()
                && !resident_extend
            {
                let divisor = if self.prefix_extend_resident_available() {
                    2
                } else {
                    8
                };
                if suffix * divisor > prompt.len() {
                    return Ok(None);
                }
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let linear_metal_entry = entry.linear_metal.clone();
        cache.entries.insert(0, entry);
        drop(cache);

        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let linear_metal = self.copy_prefix_cache_linear_metal(&linear_metal_entry)?;
            self.restore_prefix_cache_linear_metal(&mut output.0, linear_metal)?;
        }
        Ok(Some((output, cached_len, history, captures)))
    }

    /// Forward batché d'un suffixe sur un cache CPU (hit du cache de préfixe,
    /// état de prompt de serve). Sur Metal, une arène résidente temporaire est
    /// seedée depuis le KV CPU pour que `next_final_states_batched*` prenne le
    /// chemin de vérification en lignes (kernels de decode fusionnés) au lieu du
    /// forward per-op (31 ms par token) ; les lignes K/V ajoutées sont relues vers
    /// le cache CPU et l'arène libérée : le cache rendu reste seedable par le
    /// decode qui suit. Rend les états finaux normés de toutes les positions du
    /// suffixe (`[suffix, hidden]`) et, si `layer_ids` est donné, les captures des
    /// couches cibles avec leur position absolue de départ. Le chemin résident
    /// les borne aux `keep_rows` dernières lignes ; le repli les rend entières.
    /// Au-delà de
    /// `prefix_extend_resident_min_tokens`, le prefill résident par morceaux
    /// remplace les lignes. Sans `all_states`, seul l'état de la dernière
    /// position est rendu (`[1, hidden]`), quel que soit le chemin.
    fn forward_suffix_batched(
        &self,
        cache: &mut CausalDecoderCache,
        suffix: &[usize],
        layer_ids: Option<&[usize]>,
        keep_rows: usize,
        all_states: bool,
    ) -> Result<(Tensor, Option<PrefixCaptures>)> {
        if suffix.is_empty() {
            return Err(InferError::Dimension(
                "extension de préfixe vide".to_string(),
            ));
        }
        let capture_from = cache.position;
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let _ = keep_rows;
        #[cfg(all(target_os = "macos", feature = "metal"))]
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
                    eprintln!(
                        "prefix_extend rows={} path=prefill_resident ms={}",
                        suffix.len(),
                        started.elapsed().as_millis()
                    );
                }
                return Ok((states, captures));
            }
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let trace = trace_prefill_enabled();
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let trace = false;
        let started = Instant::now();
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let base_len = cache.position;
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let resident = self.prefix_extend_resident_available()
            && self.setup_resident_decode_from_prefill(cache, suffix.len())?;
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let resident = false;
        #[cfg(test)]
        record_prefix_extend(suffix.len(), resident);
        let setup_elapsed = started.elapsed();
        // Sans arène le forward per-op traite tout le suffixe d'un coup, comme avant.
        let chunk = if resident {
            prefix_extend_rows()
        } else {
            suffix.len()
        };
        let hidden = self.final_norm.data().len();
        let mut states = Vec::with_capacity(suffix.len() * hidden);
        #[allow(unused_mut)] // Muté uniquement par la capture DFlash (devtools).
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
                        "captures de couches hors devtools".to_string(),
                    ));
                }
                None => {
                    let part_states = self.next_final_states_batched(cache, part)?;
                    states.extend_from_slice(part_states.data());
                }
            }
        }
        let forward_elapsed = started.elapsed() - setup_elapsed;
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if resident {
            self.release_suffix_arena(cache, base_len)?;
        }
        if trace {
            eprintln!(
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

    /// Vrai si l'extension d'un préfixe peut passer par le chemin résident en
    /// lignes : flag posé, decode résident complet supporté (flags, Metal,
    /// couches) et porte d'attention en sortie, exigée par la vérification
    /// batchée des couches full-attn denses. Reste la garde mémoire du setup,
    /// évaluée à l'allocation de l'arène.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub(super) fn prefix_extend_resident_available(&self) -> bool {
        prefix_extend_resident_enabled()
            && self.config.attn_output_gate
            && self.supports_resident_full_decode()
    }

    /// Libère l'arène temporaire d'une extension : les lignes K/V ajoutées depuis
    /// `base_len` sont relues vers le cache CPU, l'état GPU est rendu. Le cache
    /// redevient un cache CPU ordinaire, à `position` lignes par couche full-attn.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn release_suffix_arena(&self, cache: &mut CausalDecoderCache, base_len: usize) -> Result<()> {
        for (index, layer_cache) in cache.layers.iter_mut().enumerate() {
            let Some(full) = layer_cache.full.take() else {
                continue;
            };
            let kv_dim = full.kv_dim();
            if layer_cache.keys.len() != base_len * kv_dim {
                return Err(InferError::Dimension(format!(
                    "extension résidente couche {index}: KV CPU {} lignes, attendu {base_len}",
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
                    "extension résidente couche {index}: {} lignes relues, position {}",
                    layer_cache.keys.len() / kv_dim.max(1),
                    cache.position
                )));
            }
        }
        cache.resident = None;
        Ok(())
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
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
                "prefix-cache Metal sans executor Metal".to_string(),
            ));
        };
        metal.snapshot_linear_attn_states(&states)
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn copy_prefix_cache_linear_metal(
        &self,
        states: &[Option<crate::metal_backend::LinearAttentionMetalState>],
    ) -> Result<Vec<Option<crate::metal_backend::LinearAttentionMetalState>>> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Err(InferError::Config(
                "prefix-cache Metal sans executor Metal".to_string(),
            ));
        };
        let state_refs = states.iter().map(Option::as_ref).collect::<Vec<_>>();
        metal.snapshot_linear_attn_states(&state_refs)
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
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
                "prefix-cache Metal sans executor Metal".to_string(),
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

    /// Comme [`Self::prefix_cache_put`] ; sans `supersede`, les entrées dont
    /// le prompt est un préfixe restent au cache même si l'état a recopié leur
    /// K/V : l'entrée d'un prompt complet (hits exacts) s'ajoute à son ancre
    /// (extensions) au lieu de la remplacer.
    fn prefix_cache_put_with(
        &self,
        prompt: &[usize],
        state: &(CausalDecoderCache, Tensor),
        mtp_history: Option<&LayerKvCache>,
        captures: Option<&PrefixCaptures>,
        supersede: bool,
    ) -> Result<()> {
        let capacity = prefix_cache_capacity();
        if capacity == 0 {
            return Ok(());
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let linear_metal = self.snapshot_prefix_cache_linear_metal(&state.0)?;
        let mut cache = self
            .prefix_cache
            .lock()
            .map_err(|_| InferError::Config("cache préfixe empoisonné".to_string()))?;
        // Une entrée identique déjà semée garde son historique (et ses captures
        // DFlash) si le nouvel état vient d'un autre chemin.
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
                #[cfg(all(target_os = "macos", feature = "metal"))]
                linear_metal,
            },
        );
        cache.entries.truncate(capacity);
        cache.enforce_byte_cap(crate::runtime_flags::prefix_cache_max_bytes());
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
            last_state.ok_or_else(|| InferError::Dimension("prompt token vide".to_string()))?;
        Ok((cache, state))
    }

    fn prefill_cache_state_batched(
        &self,
        prompt: &[usize],
    ) -> Result<(CausalDecoderCache, Tensor)> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if let Some(state) = self.prefill_cache_state_metal_resident(prompt)? {
            return Ok(state);
        }
        // NOTE: le hidden `[seq, hidden]` rendu pour les tests est déplacé, pas
        // copié : il tombe ici comme il tombait en fin de fonction.
        self.prefill_cache_state_batched_per_op(prompt)
            .map(|(cache, _, final_state)| (cache, final_state))
    }

    /// Prefill batché per-op, sans le chemin résident ; rend aussi le hidden
    /// non normé `[seq, hidden]` du dernier morceau (oracle des tests).
    fn prefill_cache_state_batched_per_op(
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

    /// Logits finalisés de chaque position du prompt (teacher forcing) :
    /// la ligne `i` prédit le token `i + 1`. Prefill batché per-op en un seul
    /// morceau, sans cache de préfixe ni chemin résident.
    ///
    /// # Errors
    ///
    /// Refuse, avant tout calcul, un prompt vide, une architecture sans prefill
    /// batché ou un prefill découpé en morceaux (`SARAGOSSA_RUST_PREFILL_CHUNK`).
    #[cfg(feature = "devtools")]
    pub fn teacher_forced_logits(&self, prompt: &[usize]) -> Result<Tensor> {
        if prompt.is_empty() || !self.can_prefill_batched() {
            return Err(InferError::Config(
                "teacher forcing: prompt vide ou prefill batché indisponible".into(),
            ));
        }
        let chunk_size = prefill_chunk_size();
        if chunk_size > 0 && chunk_size < prompt.len() {
            return Err(InferError::Config(
                "teacher forcing: prefill en morceaux, désactiver SARAGOSSA_RUST_PREFILL_CHUNK"
                    .into(),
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
                "teacher forcing: une ligne de logits par position attendue".into(),
            ));
        }
        // Même softcapping que `finalize_logits`, en place sur la matrice [T, V].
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
                "taille de chunk prefill nulle".to_string(),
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
            last_hidden.ok_or_else(|| InferError::Dimension("prompt token vide".to_string()))?;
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

    /// Oracle de test : hidden non normé `[seq, hidden]` de toutes les
    /// positions, par le prefill résident Metal en morceaux de `chunk_tokens`
    /// lignes si `resident = Some(chunk_tokens)` (0 : un seul morceau ; `None`
    /// s'il se dérobe), sinon par le prefill per-op (CPU pour flint).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le prefill échoue.
    #[cfg(all(test, target_os = "macos", feature = "metal"))]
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

    /// Oracle de test : sorties `[seq, hidden]` des `layers` premières couches
    /// par le forward per-op (CPU pour flint), dans l'ordre.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le forward échoue.
    #[cfg(all(test, target_os = "macos", feature = "metal"))]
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

    /// Captures `[seq, n * hidden]` du flux résiduel en sortie des couches
    /// `layer_ids` par le prefill résident (morceaux de `chunk_tokens`).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le prefill échoue.
    #[cfg(all(test, target_os = "macos", feature = "metal"))]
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

    /// Oracle de test : logits des lignes `rows` d'un hidden non normé
    /// `[seq, hidden]` (norme finale puis lm_head).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si une ligne manque ou si la projection échoue.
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

    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn prefill_cache_state_metal_resident(
        &self,
        prompt: &[usize],
    ) -> Result<Option<(CausalDecoderCache, Tensor)>> {
        // Chemin AR : n'a besoin que du dernier état normé (1er token décodé).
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

    /// Exécute le prefill résident fusionné et renvoie `(cache, hidden final de
    /// TOUTES les positions)` — pré-norme, rang 2 `[seq, hidden]`.
    ///
    /// C'est le chemin rapide partagé : le wrapper AR n'en garde que la dernière
    /// ligne, tandis que le prefill MTP (historique committed) a besoin de toutes
    /// les lignes pour semer la tête MTP. `None` = préconditions non réunies
    /// (repli per-op de l'appelant).
    ///
    /// NOTE : pas byte-identique au chemin per-op sur le 27B hybride (24/4/256) :
    /// logits décalés de 0,002 à 0,08 dès un prompt de 32 tokens, near-tie
    /// observé au 17e token de T2 (732 tokens, marge 0,016 contre 0,006 dans
    /// l'autre sens). Classe near-tie, cf. `docs/perf/mtp-pairwise.md`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si l'embedding, le forward résident ou la construction
    /// du cache échoue.
    #[cfg(all(target_os = "macos", feature = "metal"))]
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

    /// Spec d'attention du prefill résident pour `seq` positions, `None` hors
    /// contrat du spine résident (RoPE, overrides par couche).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn resident_prefill_spec(
        &self,
        seq: usize,
        hidden_dim: usize,
    ) -> Option<crate::metal_backend::PrefillAttentionSpec> {
        let rope_theta = self.config.rope_theta?;
        let head_dim = self.config.head_dim?;
        // Gemma 4 emploie aussi rotate-half. Tout autre appariement reste hors
        // du contrat du kernel fusionné et retombe sur le chemin per-op.
        if self.config.rope_style != RopeStyle::Halves {
            return None;
        }
        // Le spine résident porte theta, RoPE partiel et fenêtre par couche.
        // L'échelle de position RoPE reste le seul override non encodé.
        let has_unsupported_layer_override = self.layers.iter().any(|layer| {
            let AttentionBlock::Full(attention) = &layer.attention else {
                return false;
            };
            if self.config.is_gemma4 {
                attention.rope_position_scale.is_some()
            } else {
                // La fenêtre flint passe par le kernel à sinks, qui la porte ;
                // les autres fenêtres non-Gemma 4 restent hors contrat si
                // elles masquent des clés de ce prefill.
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

    /// Plongée CPU des jetons d'un prefill résident, `None` quand le gather
    /// Metal a été vérifié octet près le CPU au warmup
    /// (`warmup_and_release_cpu_weights`) : le prefill plonge alors chaque
    /// morceau sur le GPU, sans `[seq, hidden]` CPU ni sa copie (cf.
    /// [`Self::prefill_input`]).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn prefill_hidden(&self, tokens: &[usize]) -> Result<Option<Tensor>> {
        if self.runtime.embed_gather_byte_exact {
            Ok(None)
        } else {
            self.embed_scaled(tokens).map(Some)
        }
    }

    /// Entrée du prefill résident : le flux plongé sur CPU s'il existe, sinon
    /// les jetons, plongés par le gather Metal déjà vérifié.
    #[cfg(all(target_os = "macos", feature = "metal"))]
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

    /// Même prefill résident, avec capture du flux résiduel en sortie des
    /// couches `capture_layer_ids` (`[kept, n * hidden]`, cf. le drafter DFlash),
    /// bornées à `keep_rows` et accompagnées de leur position absolue de départ.
    #[cfg(all(target_os = "macos", feature = "metal"))]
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

    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[expect(
        clippy::too_many_arguments,
        reason = "prefill interne : captures, semis MTP et positions fournies indépendants"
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
        // `resident_metal` et non `forward_runtime` : flint (sinks, NoPE, MoE
        // sigmoïde) a ses kernels de prefill résident, pas de per-op Metal.
        // `prefill_moe_layer` refuse chaque couche hors de ce contrat.
        let Some(metal) = self.resident_metal() else {
            return Ok(None);
        };
        // Modèle que seuls les chemins résidents couvrent (flint) : son repli
        // CPU est ~500× plus lent, il n'est donc jamais silencieux.
        let resident_only = self.config.metal_unsupported_reason().is_some();
        if !prefill_resident_enabled() {
            return self.resident_prefill_ineligible("SARAGOSSA_RUST_PREFILL_RESIDENT=0");
        }
        if self.config.is_gemma4
            && !crate::runtime_flags::prefill_resident_gemma4_eligible(prompt.len())
        {
            let max_tokens = crate::runtime_flags::prefill_resident_gemma4_max_tokens();
            if prefill_resident_gemma4_enabled() && trace_prefill_enabled() {
                eprintln!(
                    "prefill résident Gemma 4 inéligible: tokens={} > \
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
            return self.resident_prefill_ineligible("spec d'attention hors contrat");
        };
        let hidden = if supplied.is_none() {
            self.prefill_hidden(prompt)?
        } else {
            None
        };
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let Some(prefill_layer) = layer.prefill_moe_layer(&self.config, spec) else {
                return self.resident_prefill_ineligible("couche hors contrat résident");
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
                        "prefill résident états couches={} attendu={}",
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
            // Une erreur résidente Gemma 4 ou flint ne doit pas masquer un
            // kernel cassé derrière un prefill CPU beaucoup plus lent.
            Err(error) if resident_only || self.config.is_gemma4 || supplied.is_some() => {
                Err(error)
            }
            Err(error) => {
                if trace_prefill_enabled() {
                    eprintln!("prefill résident fallback: {error}");
                }
                Ok(None)
            }
        }
    }

    /// Refuse un prompt flint de `tokens` positions au-delà du plafond de
    /// prefill résident (`SARAGOSSA_RUST_FLINT_PREFILL_MAX_TOKENS`, sinon dérivé
    /// de la mémoire disponible). À appeler
    /// avant tout travail : serve le vérifie avant de chercher ou de construire
    /// ses blocs de préfixe. Sans effet hors flint ou sans prefill résident.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur de configuration si le prompt dépasse le plafond.
    pub fn ensure_prompt_within_prefill_cap(&self, tokens: usize) -> Result<()> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            if let Some(max_tokens) = self.flint_prefill_max_tokens() {
                if tokens > max_tokens {
                    return Err(InferError::Config(format!(
                        "prompt flint de {tokens} tokens au-delà du plafond de prefill de \
                         {max_tokens} (SARAGOSSA_RUST_FLINT_PREFILL_MAX_TOKENS)"
                    )));
                }
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let _ = tokens;
        Ok(())
    }

    /// Sous garde mémoire, refuse le prefill à froid de `tokens` tokens dont
    /// le K/V (borne basse bf16) dépasse le budget restant : une erreur
    /// explicite plutôt que le swap ou l'arrêt du process en plein prefill.
    /// Appelé seulement là où ces tokens sont réellement alloués (prefill à
    /// froid, après résolution du cache de préfixe) : un hit ou un suffixe
    /// prolongé ne recompte pas le préfixe déjà dans l'empreinte.
    fn ensure_cold_prefill_kv_fits(&self, tokens: usize) -> Result<()> {
        if let Some(guard) = self.memory_guard.as_ref() {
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
            guard
                .check_allocation(crate::memory_guard::prompt_kv_bytes(tokens, layers, 2))
                .map_err(InferError::MemoryGuard)?;
        }
        Ok(())
    }

    /// Plafond de prompt flint, `None` hors flint ou sans prefill résident.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub(crate) fn flint_prefill_max_tokens(&self) -> Option<usize> {
        const MIN_TOKENS: usize = 4096;
        // Plafond historique du garde mémoire flint, indépendant de la réserve K/V.
        const MAX_TOKENS: usize = 262_144;
        const SCRATCH_RESERVE_BYTES: u64 = 2 << 30;
        // K/V f32 du prefill plus arène de decode bf16.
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
            // Au premier prefill, l'empreinte du processus est faite des poids.
            // `current_allocated_size` seul ne les voit pas tous (buffers
            // Metal sans copie sur le mmap des shards) : le plus grand des deux.
            let weights = crate::memory_guard::process_footprint_bytes()
                .unwrap_or(0)
                .max(device.current_allocated_size());
            let free = device
                .recommended_max_working_set_size()
                .saturating_sub(weights)
                .saturating_sub(SCRATCH_RESERVE_BYTES);
            // Une couche glissante à sinks bornée à sa fenêtre garde un buffer
            // de `2 × fenêtre + morceau` lignes, hors du coût par token, si le
            // prefill est vraiment découpé : sans morceaux
            // (`SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK=0`, timestamps GPU),
            // son buffer couvre tout le prompt et compte par token.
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
                eprintln!(
                    "flint_prefill_cap working_set={} weights={weights} bytes_per_token={bytes_per_token} fixed_bytes={fixed_bytes} cap={cap}",
                    device.recommended_max_working_set_size()
                );
            }
            cap
        }))
    }

    /// Prefill résident inéligible : repli per-op silencieux (Qwen, Gemma),
    /// sauf pour un modèle que seuls les chemins résidents couvrent (flint),
    /// dont le prefill CPU est ~500× plus lent : avertissement une fois par
    /// processus.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn resident_prefill_ineligible<T>(&self, reason: &str) -> Result<Option<T>> {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if self.config.metal_unsupported_reason().is_some()
            && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            eprintln!(
                "saragossa: prefill Metal flint indisponible ({reason}) : repli sur le \
                 prefill CPU, environ 500 fois plus lent"
            );
        }
        Ok(None)
    }

    /// Exécute le gate résident sans masquer le chemin choisi par l'oracle.
    #[cfg(all(test, target_os = "macos", feature = "metal"))]
    pub(crate) fn prefill_cache_state_metal_resident_for_test(
        &self,
        prompt: &[usize],
    ) -> Result<Option<(CausalDecoderCache, Tensor)>> {
        self.prefill_cache_state_metal_resident(prompt)
    }

    /// Ablation de diagnostic : seules les couches globales d512 passent en
    /// per-op. Le contrôle garde toutes les couches résidentes, une par soumission.
    #[cfg(all(test, target_os = "macos", feature = "metal"))]
    pub(crate) fn prefill_gemma4_global_ablation_for_test(
        &self,
        prompt: &[usize],
        global_per_op: bool,
    ) -> Result<(CausalDecoderCache, Tensor)> {
        let metal = self
            .resident_metal()
            .ok_or_else(|| InferError::Config("ablation Gemma 4: Metal requis".into()))?;
        let spec = self
            .resident_prefill_spec(prompt.len(), self.final_norm.data().len())
            .ok_or_else(|| InferError::Config("ablation Gemma 4: spec refusée".into()))?;
        let mut hidden = self.embed_scaled(prompt)?;
        let mut cache = self.empty_cache();
        let mut per_op_layers = 0;
        for (index, layer) in self.layers.iter().enumerate() {
            let prefill_layer = layer
                .prefill_moe_layer(&self.config, spec)
                .ok_or_else(|| InferError::Config("ablation Gemma 4: couche refusée".into()))?;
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
                            "ablation Gemma 4: cache full attendu".into(),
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

    fn can_prefill_batched(&self) -> bool {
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
            return Err(InferError::Dimension("prompt token vide".to_string()));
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

/// Fin (index inclus) de la première stop sequence terminée à une position
/// `>= from` de `generated`. La fenêtre de chaque test remonte avant `from` :
/// une séquence à cheval sur des tokens déjà balayés est trouvée.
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

/// Indique si `generated` se termine par une stop sequence non vide.
pub(in crate::decoder) fn generated_matches_stop_sequence(
    generated: &[usize],
    stop_sequences: &[Vec<usize>],
) -> bool {
    stop_sequences
        .iter()
        .any(|sequence| !sequence.is_empty() && generated.ends_with(sequence))
}

#[cfg(all(target_os = "macos", feature = "metal", feature = "devtools"))]
fn diff_stats_same_len(left: &[f32], right: &[f32]) -> Result<(f32, f32)> {
    if left.len() != right.len() {
        return Err(InferError::Dimension(format!(
            "diff len gauche={} droite={}",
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

#[cfg(any(feature = "devtools", all(target_os = "macos", feature = "metal")))]
fn validate_capture_layer_ids(layer_ids: &[usize], layer_count: usize) -> Result<()> {
    if layer_ids.is_empty() {
        return Err(InferError::Config(
            "capture hidden sans couche cible".to_string(),
        ));
    }
    for (offset, layer_id) in layer_ids.iter().copied().enumerate() {
        if layer_id >= layer_count {
            return Err(InferError::Dimension(format!(
                "capture hidden couche {layer_id} hors décodeur layers={layer_count}"
            )));
        }
        if layer_ids[..offset].contains(&layer_id) {
            return Err(InferError::Config(format!(
                "capture hidden couche dupliquée: {layer_id}"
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
        .ok_or_else(|| InferError::Shape("capture hidden colonnes débordent".to_string()))?;
    let mut out = vec![0.0_f32; expected_rows * output_cols];
    for (capture_index, capture) in captures.into_iter().enumerate() {
        let capture = capture.ok_or_else(|| {
            InferError::Config(format!("capture hidden manquante index={capture_index}"))
        })?;
        let (rows, cols) = capture.as_matrix()?;
        if rows != expected_rows || cols != hidden_dim {
            return Err(InferError::Dimension(format!(
                "capture hidden {:?}, attendu [{expected_rows},{hidden_dim}]",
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

/// Captures DFlash d'une entrée prolongées par celles de son suffixe ; `None`
/// si l'une manque (entrée sans captures, aucun drafter chargé) ou si le
/// recollage échoue : la requête MTP ou AR n'en dépend pas, l'entrée est alors
/// écrite sans captures et le tour DFlash suivant refera son prefill.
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
            .map_err(|error| eprintln!("captures DFlash abandonnées à l'extension : {error}"))
            .ok();
    }
    #[cfg(not(feature = "devtools"))]
    let _ = (prefix, suffix, keep, cached_len, prompt_len);
    None
}

/// Recolle des captures contiguës, ou garde le suffixe s'il couvre déjà la queue.
/// Les bornes absolues doivent correspondre au cache et au prompt demandés.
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
            "captures préfixe: from={} + rows={prefix_rows}, attendu {cached_len}",
            prefix.from
        )));
    }
    if suffix.from < cached_len || suffix.from.checked_add(suffix_rows) != Some(prompt_len) {
        return Err(InferError::Dimension(format!(
            "captures suffixe: from={} + rows={suffix_rows}, attendu {cached_len}..{prompt_len}",
            suffix.from
        )));
    }
    if prefix.layer_ids != suffix.layer_ids || prefix_cols != suffix_cols {
        return Err(InferError::Dimension(
            "captures préfixe/suffixe: couches ou colonnes incompatibles".to_string(),
        ));
    }
    // Un suffixe qui couvre la fenêtre suffit : adopter ses captures au lieu
    // d'empiler le préfixe pour le jeter aussitôt. Un suffixe déjà tronqué ne
    // doit pas être recollé : les positions intermédiaires manquent. La
    // couverture reste vérifiée ci-dessous.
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
            "captures recollées: from={} + rows={rows}, queue attendue de {prompt_len} sur {keep_rows} lignes",
            captures.from
        )));
    }
    Ok(captures)
}

/// Empile `bottom` sous `top` (mêmes colonnes).
#[cfg(feature = "devtools")]
fn stack_rows(top: &Tensor, bottom: &Tensor) -> Result<Tensor> {
    let (rows_top, cols) = top.as_matrix()?;
    let (rows_bottom, cols_bottom) = bottom.as_matrix()?;
    if cols != cols_bottom {
        return Err(InferError::Dimension(format!(
            "stack rows: colonnes {cols} contre {cols_bottom}"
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
            "take rows={rows} invalide pour {:?}",
            tensor.shape()
        )));
    }
    let len = rows
        .checked_mul(cols)
        .ok_or_else(|| InferError::Shape("take rows déborde".to_string()))?;
    Tensor::from_vec(vec![rows, cols], tensor.data()[..len].to_vec())
}

#[cfg(feature = "devtools")]
fn append_tensor_rows(left: &Tensor, right: &Tensor) -> Result<Tensor> {
    let (_, left_cols) = left.as_matrix()?;
    let (_, right_cols) = right.as_matrix()?;
    if left_cols != right_cols {
        return Err(InferError::Dimension(format!(
            "append rows colonnes incompatibles left={:?} right={:?}",
            left.shape(),
            right.shape()
        )));
    }
    let rows = left.shape()[0]
        .checked_add(right.shape()[0])
        .ok_or_else(|| InferError::Shape("append rows déborde".to_string()))?;
    let mut data = Vec::with_capacity(left.data().len() + right.data().len());
    data.extend_from_slice(left.data());
    data.extend_from_slice(right.data());
    Tensor::from_vec(vec![rows, left_cols], data)
}

/// Blocs du semis MTP : bornent la mémoire des activations (fc, k/v) ; sans
/// attention, le coût par bloc ne dépend pas de l'historique.
const SEED_CHUNK: usize = 1024;

/// États de toutes les positions du prompt pour le semis MTP.
enum PromptStates {
    /// Normés, en mémoire CPU.
    Normed(Tensor),
    /// Hidden final non normé lu en place dans le buffer du prefill résident.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Raw(crate::metal_backend::SharedF32Rows),
}

#[cfg(test)]
thread_local! {
    /// Extensions de préfixe de ce thread (oracle de réutilisation) : `Some`
    /// pendant l'enregistrement, `(tokens du suffixe, chemin résident)`.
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
