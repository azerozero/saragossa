//! Orchestration MTP : préfill, cycles fusionnés et vérification générale.
//!
//! Les gardes de requête et le streaming final vivent dans la boucle centrale.
//! Les helpers conservent l'ordre des calculs et des tirages du sampler.

use super::*;

mod general;
mod prefill;
#[cfg(gpu_metal)]
mod resident;

struct MtpPrefill {
    cache: CausalDecoderCache,
    final_state: Tensor,
    mtp_history_cache: Option<LayerKvCache>,
    reused_prefix_tokens: usize,
    first_token: Option<usize>,
    early_emitted: bool,
    early_stop: bool,
}

/// État committé transmis d'un cycle au suivant, y compris les baux GPU.
struct MtpDecodeState {
    #[cfg(gpu_metal)]
    profile_mtp_steps: bool,
    #[cfg(gpu_metal)]
    mtp_step_profile: MtpStepProfile,
    depth_ctl: AdaptiveDepthController,
    // Garder les baux de l'état final avant les caches dans l'ordre de Drop.
    final_state: MtpFinalState,
    stats: SpeculativeStats,
    generated: Vec<usize>,
    pending: usize,
    resident_mtp_history_len: usize,
    mtp_history_cache: Option<LayerKvCache>,
    cache: CausalDecoderCache,
    sampler: DeterministicSampler,
}

/// Plan immuable d'un cycle ; aucun tirage ni calcul de tenseur ici.
struct MtpCycle<'a> {
    primary: usize,
    history_offset: usize,
    step_depth: usize,
    lookup_drafts: Option<Vec<usize>>,
    options: &'a GenerationOptions,
    max_new_tokens: usize,
    max_draft_tokens: usize,
    #[cfg(gpu_metal)]
    adaptive_depth: bool,
    #[cfg(gpu_metal)]
    retain_hidden: bool,
    #[cfg(gpu_metal)]
    committed_prefix: usize,
    #[cfg(gpu_metal)]
    defer_emit: bool,
}

#[cfg(gpu_metal)]
enum MtpStepOutcome {
    Unavailable,
    Committed,
    Stopped,
}

impl MtpDecodeState {
    fn finish_stream(
        &mut self,
        mut emitted: usize,
        stop_scanned: usize,
        mut stop_streaming: bool,
        options: &GenerationOptions,
        on_token: &mut impl FnMut(usize) -> bool,
    ) {
        // Sorties de boucle sans repasser par le balayage de tête (limite de
        // sortie, primaire) : même troncature avant le flush.
        if let Some(end) = first_stop_end(&self.generated, stop_scanned, &options.stop_sequences) {
            self.generated.truncate(end + 1);
        }
        // Flush final : émet les derniers tokens committés non encore streamés.
        // Un arrêt par stop sequence le garde ; seule l'annulation par le
        // callback le saute.
        if !stop_streaming {
            while emitted < self.generated.len() {
                let committed = self.generated[emitted];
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
            self.generated.truncate(emitted);
        }
    }
}

impl CausalDecoder {
    pub(in crate::decoder) fn generate_greedy_mtp_core(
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
        #[cfg(gpu_metal)]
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

        let use_committed_mtp_history = mtp_history_policy() == MtpHistoryPolicy::Committed;
        let mut sampler = DeterministicSampler::new(options.seed);
        let MtpPrefill {
            cache,
            final_state,
            mtp_history_cache,
            reused_prefix_tokens,
            first_token,
            early_emitted,
            early_stop,
        } = self.prefill_mtp_generation(
            prompt,
            max_new_tokens,
            draft_headroom,
            options,
            &mut sampler,
            &mut on_token,
        )?;
        let resident_mtp_history_len = mtp_history_cache.as_ref().map_or(0, LayerKvCache::len);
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
        let pending = match first_token {
            Some(token) => token,
            None => self.sample_token_from_state(&final_state, options, &mut sampler)?,
        };
        let generated = Vec::with_capacity(max_new_tokens);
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
        #[cfg(gpu_metal)]
        // Les baux D1 et les lignes D2 restent vivants jusqu'au cycle suivant.
        // Seul un repli CPU consomme et matérialise l'état.
        let retain_hidden = crate::runtime_flags::mtp_resident_hidden_enabled();
        let final_state = MtpFinalState::Cpu(final_state);
        let depth_ctl = AdaptiveDepthController::new(
            max_draft_tokens,
            mtp_adaptive_alpha(),
            mtp_adaptive_threshold(),
            mtp_adaptive_probe_period(),
        );
        #[cfg(gpu_metal)]
        let decode_profiler = DecodeProfiler::start();
        #[cfg(gpu_metal)]
        let profile_mtp_steps = mtp_step_profile_enabled();
        #[cfg(gpu_metal)]
        let mtp_step_profile = MtpStepProfile::default();
        let mut state = MtpDecodeState {
            cache,
            mtp_history_cache,
            resident_mtp_history_len,
            final_state,
            pending,
            generated,
            stats,
            sampler,
            depth_ctl,
            #[cfg(gpu_metal)]
            profile_mtp_steps,
            #[cfg(gpu_metal)]
            mtp_step_profile,
        };
        #[cfg(gpu_metal)]
        let gpu_block_kernels = self.mtp_gpu_block_kernels(
            &state.cache,
            options,
            max_draft_tokens,
            adaptive_depth,
            use_committed_mtp_history,
        )?;
        let overlap_stream = crate::runtime_flags::mtp_overlap_stream_enabled();
        let decode_started = Instant::now();

        // Stop sequences : un seul balayage des tokens committés par le tour
        // précédent, quel que soit le chemin (D1, D2, vérifieur général),
        // avant toute émission ; les tokens au-delà de la séquence sont retirés.
        // NOTE: les statistiques comptent le tour entier, y compris les drafts
        // acceptés après la séquence.
        let mut stop_scanned = 0usize;
        while state.generated.len() < max_new_tokens {
            if let Some(end) =
                first_stop_end(&state.generated, stop_scanned, &options.stop_sequences)
            {
                state.generated.truncate(end + 1);
                break;
            }
            stop_scanned = state.generated.len();
            let committed_prefix = state.generated.len();
            let defer_emit = overlap_stream
                && emitted < committed_prefix
                && committed_prefix + 1 < max_new_tokens
                && !options.stop_token_ids.contains(&state.pending)
                && options.temperature <= f32::EPSILON
                && use_committed_mtp_history
                && state.mtp_history_cache.is_some();
            if !defer_emit {
                stop_streaming = !emit_mtp_committed(&state.generated, &mut emitted, &mut on_token);
            }
            if stop_streaming {
                break;
            }
            let primary = state.pending;
            if options.stop_token_ids.contains(&primary) {
                break;
            }
            #[cfg(gpu_metal)]
            if let Some(kernels) = gpu_block_kernels.as_ref() {
                if let Some(eos) =
                    self.try_mtp_gpu_block(&mut state, options, max_new_tokens, kernels)?
                {
                    if eos {
                        break;
                    }
                    continue;
                }
            }
            state.generated.push(primary);
            if early_emitted && state.generated.len() == 1 {
                emitted = 1;
            }
            // Stop sequence terminée par le primaire : pas de draft inutile.
            if state.generated.len() >= max_new_tokens
                || generated_matches_stop_sequence(&state.generated, &options.stop_sequences)
            {
                break;
            }

            let cycle_mtp_offset = if state.mtp_history_cache.is_some() {
                state.resident_mtp_history_len
            } else {
                0
            };
            // Profondeur de ce pas : `max_draft_tokens` (fixe) ou choisie par le
            // contrôleur adaptatif, bornée par les tokens restants.
            let step_depth = if adaptive_depth {
                state
                    .depth_ctl
                    .plan(max_new_tokens.saturating_sub(state.generated.len()))
            } else {
                max_draft_tokens
            };
            let lookup_drafts = lookup.as_mut().and_then(|lookup| {
                lookup.sync(&state.generated);
                lookup
                    .propose(lookup_draft.min(max_new_tokens.saturating_sub(state.generated.len())))
            });
            let cycle = MtpCycle {
                primary,
                history_offset: cycle_mtp_offset,
                step_depth,
                lookup_drafts,
                options,
                max_new_tokens,
                max_draft_tokens,
                #[cfg(gpu_metal)]
                adaptive_depth,
                #[cfg(gpu_metal)]
                retain_hidden,
                #[cfg(gpu_metal)]
                committed_prefix,
                #[cfg(gpu_metal)]
                defer_emit,
            };
            #[cfg(gpu_metal)]
            if options.temperature <= f32::EPSILON
                && use_committed_mtp_history
                && step_depth == 1
                && state.mtp_history_cache.is_some()
                && cycle.lookup_drafts.is_none()
            {
                match self.try_mtp_fused_one(&mut state, &cycle, &mut emitted, &mut on_token)? {
                    MtpStepOutcome::Committed => continue,
                    MtpStepOutcome::Stopped => {
                        stop_streaming = true;
                        break;
                    }
                    MtpStepOutcome::Unavailable => {}
                }
            }
            #[cfg(gpu_metal)]
            if options.temperature <= f32::EPSILON
                && use_committed_mtp_history
                && step_depth == 2
                && state.mtp_history_cache.is_some()
                && max_new_tokens.saturating_sub(state.generated.len()) >= 2
                && cycle.lookup_drafts.is_none()
            {
                match self.try_mtp_fused_two(&mut state, &cycle, &mut emitted, &mut on_token)? {
                    MtpStepOutcome::Committed => continue,
                    MtpStepOutcome::Stopped => {
                        stop_streaming = true;
                        break;
                    }
                    MtpStepOutcome::Unavailable => {}
                }
            }
            if defer_emit
                && !emit_mtp_committed(
                    &state.generated[..committed_prefix],
                    &mut emitted,
                    &mut on_token,
                )
            {
                stop_streaming = true;
                state.generated.truncate(committed_prefix);
                break;
            }
            let accepted_history_len;
            (state, accepted_history_len) = self.run_mtp_general_step(state, &cycle)?;
            // Retour d'expérience du chemin général (fallback per-op) : nb de
            // drafts acceptés à ce pas. Les chemins fused D1/D2 ont déjà `observe`
            // puis `continue` — ce point n'est atteint que hors fused.
            match (lookup.as_mut(), cycle.lookup_drafts.as_ref()) {
                (Some(lookup), Some(found)) => lookup.observe(found.len(), accepted_history_len),
                _ if adaptive_depth => state.depth_ctl.observe(step_depth, accepted_history_len),
                _ => {}
            }
        }

        let loop_duration = decode_started.elapsed();
        #[cfg(gpu_metal)]
        DecodeProfiler::report_gpu_sections(self, &state.cache);
        state.finish_stream(
            emitted,
            stop_scanned,
            stop_streaming,
            options,
            &mut on_token,
        );
        #[cfg(gpu_metal)]
        decode_profiler.report_decode_loop(loop_duration, state.generated.len());
        #[cfg(gpu_metal)]
        if state.profile_mtp_steps {
            state
                .mtp_step_profile
                .report(state.generated.len(), state.stats.verifications);
        }
        // Profondeur moyenne effective + état final de l'EMA (diagnostic adaptatif,
        // hors chemin prod quand le flag est OFF).
        if adaptive_depth {
            let summary = state.depth_ctl.summary();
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
            tokens: state.generated,
            stats: state.stats,
            loop_duration,
        })
    }
}
