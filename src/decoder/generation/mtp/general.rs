//! Proposition MTP, vérification et restauration de l’historique.

use super::*;

impl CausalDecoder {
    pub(super) fn run_mtp_general_step(
        &self,
        mut state: MtpDecodeState,
        cycle: &MtpCycle<'_>,
    ) -> Result<(MtpDecodeState, usize)> {
        // Un repli ne peut jamais consommer une ancienne copie CPU de l'état.
        let mut cpu_state = state.final_state.into_cpu()?;
        let mut local_mtp_cache = LayerKvCache::default();
        let mut draft_hidden = cpu_state.clone();
        let mut draft_token = cycle.primary;
        let mut drafts = Vec::with_capacity(cycle.max_draft_tokens);
        let mut draft_distributions = Vec::with_capacity(cycle.max_draft_tokens);
        #[cfg(gpu_metal)]
        let mtp_resident = if cycle.options.temperature <= f32::EPSILON || mtp_sampled_enabled() {
            let profile_start = mtp_profile_start(state.profile_mtp_steps);
            let resident = self.start_mtp_resident_draft(
                &mut state.cache,
                &cpu_state,
                state
                    .mtp_history_cache
                    .as_ref()
                    .map(|_| state.resident_mtp_history_len),
            )?;
            mtp_profile_record(&mut state.mtp_step_profile.draft_setup, profile_start);
            resident
        } else {
            false
        };
        #[cfg(not(gpu_metal))]
        let mtp_resident = false;
        // Avec une proposition du lookup, la tête MTP ne sert qu'à écrire la
        // ligne KV du token primaire dans l'historique committed : la mise à
        // jour après vérification tronque à `cycle_mtp_offset + 1` et suppose
        // cette ligne présente. En fresh il n'y a rien à écrire.
        let head_depth = match cycle.lookup_drafts.as_ref() {
            Some(_) => usize::from(state.mtp_history_cache.is_some()),
            None => cycle.step_depth,
        };
        // Les drafts chaînés sur le GPU imposent l'argmax : à T>0 chaque pas
        // relit ses logits pour échantillonner sur le CPU.
        #[cfg(gpu_metal)]
        if mtp_resident && cycle.options.temperature <= f32::EPSILON {
            let profile_start = mtp_profile_start(state.profile_mtp_steps);
            if let Some(resident_drafts) = self.next_mtp_drafts_resident(
                &mut state.cache,
                draft_token,
                head_depth,
                cycle.history_offset,
            )? {
                drafts = resident_drafts;
                draft_token = drafts.last().copied().unwrap_or(draft_token);
            }
            mtp_profile_record(&mut state.mtp_step_profile.draft, profile_start);
        }
        if drafts.is_empty() {
            for position in 0..head_depth {
                let absolute_position = cycle
                    .history_offset
                    .checked_add(position)
                    .ok_or_else(|| InferError::Dimension("position MTP déborde".to_string()))?;
                let draft = if mtp_resident {
                    #[cfg(gpu_metal)]
                    {
                        if cycle.options.temperature > f32::EPSILON {
                            let logits = self.next_mtp_draft_resident_logits(
                                &mut state.cache,
                                draft_token,
                                absolute_position,
                            )?;
                            let logits = self.finalize_logits(&Tensor::from_vec(
                                vec![1, logits.len()],
                                logits,
                            )?)?;
                            if full_distribution(cycle.options) {
                                let probs = softmax(logits.as_row()?, cycle.options.temperature);
                                let draft =
                                    sample_from_dense_distribution(&probs, &mut state.sampler)?;
                                draft_distributions.push(Some(MtpDraftDistribution::Dense(probs)));
                                draft
                            } else {
                                let distribution = token_distribution_top_k_top_p(
                                    logits.as_row()?,
                                    cycle.options.temperature,
                                    cycle.options.top_p,
                                    cycle.options.top_k,
                                )?;
                                let draft = sample_from_token_distribution(
                                    &distribution,
                                    &mut state.sampler,
                                )?;
                                draft_distributions
                                    .push(Some(MtpDraftDistribution::Sparse(distribution)));
                                draft
                            }
                        } else {
                            self.next_mtp_draft_resident(
                                &mut state.cache,
                                draft_token,
                                absolute_position,
                            )?
                        }
                    }
                    #[cfg(not(gpu_metal))]
                    unreachable!("invariant: mtp_resident=false hors Metal")
                } else {
                    let mtp_cache = if let Some(history_cache) = state.mtp_history_cache.as_mut() {
                        history_cache
                    } else {
                        &mut local_mtp_cache
                    };
                    if cycle.options.temperature > f32::EPSILON {
                        let next_hidden = self.mtp_forward_post_hidden(
                            &draft_hidden,
                            draft_token,
                            absolute_position,
                            mtp_cache,
                        )?;
                        let (draft, distribution) = self
                            .sample_mtp_token_and_distribution_from_state(
                                &next_hidden,
                                cycle.options,
                                &mut state.sampler,
                            )?;
                        draft_distributions.push(Some(MtpDraftDistribution::Sparse(distribution)));
                        draft_hidden = next_hidden;
                        draft
                    } else {
                        let (draft, next_hidden) = self.mtp_forward_greedy_with_hidden(
                            &draft_hidden,
                            draft_token,
                            absolute_position,
                            mtp_cache,
                            cycle.options,
                            &mut state.sampler,
                        )?;
                        draft_hidden = next_hidden;
                        draft
                    }
                };
                drafts.push(draft);
                draft_token = draft;
            }
        }
        if let Some(found) = cycle.lookup_drafts.as_ref() {
            drafts = found.clone();
            draft_distributions.clear();
        }
        draft_distributions.resize_with(drafts.len(), || None);
        #[cfg(gpu_metal)]
        let profile_start = mtp_profile_start(state.profile_mtp_steps);
        let verified = self.verify_mtp_drafts_batched(MtpVerify {
            cache: &mut state.cache,
            final_state: &mut cpu_state,
            pending: &mut state.pending,
            generated: &mut state.generated,
            drafts,
            draft_distributions,
            primary: cycle.primary,
            max_new_tokens: cycle.max_new_tokens,
            options: cycle.options,
            sampler: &mut state.sampler,
            stats: &mut state.stats,
        })?;
        #[cfg(gpu_metal)]
        mtp_profile_record(&mut state.mtp_step_profile.verify, profile_start);
        let MtpVerifyResult {
            accepted_all,
            verify_token,
            accepted_history,
            bonus,
        } = verified;

        if let Some(history_cache) = state.mtp_history_cache.as_mut() {
            #[cfg(gpu_metal)]
            let profile_start = mtp_profile_start(state.profile_mtp_steps);
            let committed_len = cycle.history_offset.checked_add(1).ok_or_else(|| {
                InferError::Dimension("taille historique MTP déborde".to_string())
            })?;
            if mtp_resident {
                #[cfg(gpu_metal)]
                {
                    self.truncate_mtp_resident_history(&mut state.cache, committed_len)?;
                    self.append_mtp_resident_history_steps(
                        &mut state.cache,
                        &accepted_history,
                        committed_len,
                    )?;
                    state.resident_mtp_history_len = committed_len
                        .checked_add(accepted_history.len())
                        .ok_or_else(|| {
                            InferError::Dimension("taille historique MTP déborde".to_string())
                        })?;
                }
                #[cfg(not(gpu_metal))]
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
                state.resident_mtp_history_len = history_cache.len();
            }
            #[cfg(gpu_metal)]
            mtp_profile_record(&mut state.mtp_step_profile.history, profile_start);
        }

        if accepted_all {
            #[cfg(gpu_metal)]
            let profile_start = mtp_profile_start(state.profile_mtp_steps);
            if let Some((bonus_token, bonus_state)) = bonus {
                cpu_state = bonus_state;
                state.pending = bonus_token;
            } else {
                cpu_state = self.next_decode_state(&mut state.cache, verify_token)?;
                state.pending =
                    self.sample_token_from_state(&cpu_state, cycle.options, &mut state.sampler)?;
            }
            state.stats.verifications += 1;
            #[cfg(gpu_metal)]
            mtp_profile_record(&mut state.mtp_step_profile.bonus_next, profile_start);
        }

        state.final_state = MtpFinalState::Cpu(cpu_state);
        Ok((state, accepted_history.len()))
    }
}
