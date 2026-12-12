//! MTP prefill and early emission of the first token.

use super::*;

impl CausalDecoder {
    pub(super) fn prefill_mtp_generation(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        draft_headroom: usize,
        options: &GenerationOptions,
        sampler: &mut DeterministicSampler,
        on_token: &mut impl FnMut(usize) -> bool,
    ) -> Result<MtpPrefill> {
        let use_committed_mtp_history = mtp_history_policy() == MtpHistoryPolicy::Committed;
        let decode_reserve = max_new_tokens.saturating_add(draft_headroom);
        #[cfg(gpu_metal)]
        let trace_setup = mtp_setup_trace_enabled();
        #[cfg(not(gpu_metal))]
        let trace_setup = false;
        let t_prefill = trace_setup.then(Instant::now);
        #[cfg(gpu_metal)]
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
        #[cfg(not(gpu_metal))]
        let history_capacity = None;
        // First token emitted as soon as prefill returns, before the arenas.
        // The integrated MTP seed has already consumed the chunks; the fallback
        // path does so after this emission. The GPU block handles its own emission.
        let mut first_token = None;
        let mut early_emitted = false;
        let mut early_stop = false;
        let (cache, final_state, mtp_history_cache, reused_prefix_tokens) =
            if use_committed_mtp_history {
                let mut on_final_state = |state: &Tensor| -> Result<bool> {
                    let token = self.sample_token_from_state(state, options, sampler)?;
                    first_token = Some(token);
                    if !options.stop_token_ids.contains(&token)
                        && crate::runtime_flags::mtp_early_first_token_enabled()
                        && !crate::runtime_flags::mtp_gpu_block_enabled()
                    {
                        early_emitted = true;
                        // A callback may start another request (AR/DFlash):
                        // it must not inherit this one's MTP storage.
                        early_stop =
                            !crate::decoder::mtp_history::with_storage(None, || on_token(token));
                    }
                    Ok(!early_stop)
                };
                let (cache, final_state, mtp_history, reused) =
                    with_prefill_kv_reserve(decode_reserve, || {
                        crate::decoder::mtp_history::with_storage(history_capacity, || {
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
        #[cfg(gpu_metal)]
        let (cache, final_state, mtp_history_cache) = self.prepare_mtp_decode(
            prompt,
            max_new_tokens,
            draft_headroom,
            options,
            (cache, final_state, mtp_history_cache),
        )?;
        Ok(MtpPrefill {
            cache,
            final_state,
            mtp_history_cache,
            reused_prefix_tokens,
            first_token,
            early_emitted,
            early_stop,
        })
    }
}
