//! Cycles MTP fusionnés D1/D2 et bloc GPU.

use super::*;

impl CausalDecoder {
    pub(super) fn try_mtp_fused_one(
        &self,
        state: &mut MtpDecodeState,
        cycle: &MtpCycle<'_>,
        emitted: &mut usize,
        on_token: &mut impl FnMut(usize) -> bool,
    ) -> Result<MtpStepOutcome> {
        let mut stop_streaming = false;
        // POURQUOI : le chemin fused D2 diffère l'append KV MTP (mécanisme
        // « pending ») au pas suivant, qui le matérialise à son démarrage.
        // Le chemin fused D1 ne vide PAS ce pending → en adaptatif, une
        // transition D2→D1 laisserait le KV MTP plus court que l'offset
        // committed suivi, et `truncate(offset)` échouerait (offset > len).
        // On matérialise donc le pending avant (no-op sans pending, coût
        // nul hors transition).
        if cycle.adaptive_depth {
            self.flush_mtp_resident_pending_append(&mut state.cache, cycle.history_offset)?;
        }
        let profile_start = mtp_profile_start(state.profile_mtp_steps);
        let output = {
            let mut emit = || {
                stop_streaming = !emit_mtp_committed(
                    &state.generated[..cycle.committed_prefix],
                    emitted,
                    on_token,
                );
                !stop_streaming
            };
            self.next_mtp_spec_one_resident(
                &mut state.cache,
                &state.final_state,
                cycle.primary,
                cycle.history_offset,
                &cycle.options.stop_token_ids,
                cycle.retain_hidden,
                if cycle.defer_emit {
                    Some(&mut emit)
                } else {
                    None
                },
            )?
        };
        if stop_streaming {
            state.generated.truncate(cycle.committed_prefix);
            return Ok(MtpStepOutcome::Stopped);
        }
        if let Some((draft, target, target_state, bonus)) = output {
            if cycle.adaptive_depth {
                state.depth_ctl.observe(1, usize::from(draft == target));
            }
            mtp_profile_record(&mut state.mtp_step_profile.fused_one, profile_start);
            state.stats.verifications += 1;
            state.stats.proposed += 1;
            state.stats.proposed_by_position[0] += 1;
            // En mode fresh, les drafts utilisent un historique self-only
            // (prédictions différentes, oracle AR conservé) : on ne le fait pas
            // croître ni ne le tronque (évite un truncate au-delà de la
            // longueur réelle, qui exposerait des lignes KV périmées).
            let fresh = mtp_fresh_cache_enabled();
            let committed_len = cycle.history_offset.checked_add(1).ok_or_else(|| {
                InferError::Dimension("taille historique MTP déborde".to_string())
            })?;
            if cycle.options.stop_token_ids.contains(&target) {
                if draft == target {
                    state.stats.accepted += 1;
                    state.stats.accepted_by_position[0] += 1;
                } else {
                    state.stats.rejected += 1;
                }
                state.pending = target;
                state.final_state = target_state;
                if !fresh {
                    self.truncate_mtp_resident_history(&mut state.cache, committed_len)?;
                    state.resident_mtp_history_len = committed_len;
                }
                return Ok(MtpStepOutcome::Committed);
            }
            if draft == target {
                state.stats.accepted += 1;
                state.stats.accepted_by_position[0] += 1;
                state.generated.push(draft);
                if !fresh {
                    state.resident_mtp_history_len =
                        committed_len.checked_add(1).ok_or_else(|| {
                            InferError::Dimension("taille historique MTP déborde".to_string())
                        })?;
                }
                if let Some((bonus_token, bonus_state)) = bonus {
                    state.final_state = bonus_state;
                    if state.generated.len() < cycle.max_new_tokens {
                        state.pending = bonus_token;
                        state.stats.verifications += 1;
                    }
                } else {
                    state.final_state = target_state;
                    if state.generated.len() < cycle.max_new_tokens {
                        let cpu_state = self.next_decode_state(&mut state.cache, draft)?;
                        state.pending = self.sample_token_from_state(
                            &cpu_state,
                            cycle.options,
                            &mut state.sampler,
                        )?;
                        state.final_state = MtpFinalState::Cpu(cpu_state);
                        state.stats.verifications += 1;
                    }
                }
            } else {
                state.stats.rejected += 1;
                state.pending = target;
                state.final_state = target_state;
                if !fresh {
                    self.truncate_mtp_resident_history(&mut state.cache, committed_len)?;
                    state.resident_mtp_history_len = committed_len;
                }
            }
            return Ok(MtpStepOutcome::Committed);
        } else {
            mtp_profile_record(&mut state.mtp_step_profile.fused_one, profile_start);
        }
        Ok(MtpStepOutcome::Unavailable)
    }
    pub(super) fn try_mtp_fused_two(
        &self,
        state: &mut MtpDecodeState,
        cycle: &MtpCycle<'_>,
        emitted: &mut usize,
        on_token: &mut impl FnMut(usize) -> bool,
    ) -> Result<MtpStepOutcome> {
        let mut stop_streaming = false;
        let profile_start = mtp_profile_start(state.profile_mtp_steps);
        let output = {
            let mut emit = || {
                stop_streaming = !emit_mtp_committed(
                    &state.generated[..cycle.committed_prefix],
                    emitted,
                    on_token,
                );
                !stop_streaming
            };
            self.next_mtp_spec_two_resident(
                &mut state.cache,
                &state.final_state,
                cycle.primary,
                cycle.history_offset,
                &cycle.options.stop_token_ids,
                cycle.retain_hidden,
                if cycle.defer_emit {
                    Some(&mut emit)
                } else {
                    None
                },
            )?
        };
        if stop_streaming {
            state.generated.truncate(cycle.committed_prefix);
            return Ok(MtpStepOutcome::Stopped);
        }
        if let Some(output) = output {
            if cycle.adaptive_depth {
                // `accepted_generated` = nb de tokens de draft acceptés
                // (0..=2). deep_paid ⇔ le 2ᵉ draft a été accepté.
                state.depth_ctl.observe(2, output.accepted_generated);
            }
            mtp_profile_record(&mut state.mtp_step_profile.fused_two, profile_start);
            for position in 0..output.checked {
                state.stats.verifications += 1;
                state.stats.proposed += 1;
                state.stats.proposed_by_position[position] += 1;
                if output.accepted_for_stats[position] {
                    state.stats.accepted += 1;
                    state.stats.accepted_by_position[position] += 1;
                } else {
                    state.stats.rejected += 1;
                    break;
                }
                if cycle
                    .options
                    .stop_token_ids
                    .contains(&output.targets[position])
                {
                    break;
                }
            }
            for token in output.drafts.iter().take(output.accepted_generated) {
                state.generated.push(*token);
            }
            if output.bonus_verified && state.generated.len() < cycle.max_new_tokens {
                state.stats.verifications += 1;
            }
            state.final_state = output.final_state;
            state.pending = output.pending;
            state.resident_mtp_history_len = cycle
                .history_offset
                .checked_add(output.committed_rows)
                .ok_or_else(|| {
                    InferError::Dimension("taille historique MTP déborde".to_string())
                })?;
            return Ok(MtpStepOutcome::Committed);
        } else {
            mtp_profile_record(&mut state.mtp_step_profile.fused_two, profile_start);
        }
        Ok(MtpStepOutcome::Unavailable)
    }
    pub(super) fn mtp_gpu_block_kernels(
        &self,
        cache: &CausalDecoderCache,
        options: &GenerationOptions,
        max_draft_tokens: usize,
        adaptive_depth: bool,
        use_committed_mtp_history: bool,
    ) -> Result<Option<crate::metal_backend::mtp_control::MtpD1Kernels>> {
        Ok(
            if crate::runtime_flags::mtp_gpu_block_enabled()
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
            },
        )
    }
    pub(super) fn try_mtp_gpu_block(
        &self,
        state: &mut MtpDecodeState,
        options: &GenerationOptions,
        max_new_tokens: usize,
        kernels: &crate::metal_backend::mtp_control::MtpD1Kernels,
    ) -> Result<Option<bool>> {
        let primary = state.pending;
        let MtpFinalState::Cpu(cpu_state) = &state.final_state else {
            return Err(InferError::Config("bloc2 sans état CPU matérialisé".into()));
        };
        if let Some(output) = self.next_mtp_gpu_block(
            &mut state.cache,
            cpu_state,
            primary,
            max_new_tokens - state.generated.len(),
            &options.stop_token_ids,
            kernels,
        )? {
            #[cfg(feature = "devtools")]
            {
                crate::runtime_flags::pairwise::mark(crate::runtime_flags::pairwise::Hit::Block);
                crate::runtime_flags::pairwise::mark(
                    crate::runtime_flags::pairwise::Hit::Embedding,
                );
            }
            state.stats.accepted += output.accepted;
            state.stats.accepted_by_position[0] += output.accepted;
            state.stats.rejected += output.rejected;
            state.stats.proposed += output.accepted + output.rejected;
            state.stats.proposed_by_position[0] += output.accepted + output.rejected;
            state.stats.verifications += output.verifications;
            state.generated.extend(output.tokens);
            state.pending = output.pending;
            state.final_state = MtpFinalState::Cpu(output.final_state);
            return Ok(Some(output.eos));
        }
        Ok(None)
    }
}
