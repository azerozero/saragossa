//! Greedy "lookup only" loop: proposals from the n-gram lookup, with no MTP
//! head or drafter, verified in rows on the resident arena.

use super::super::lookup::NgramLookup;
use super::super::*;
use crate::decoder::ResidentVerifyHead;

/// Model-independent conditions of the lookup loop: drafts requested,
/// greedy with no constraint or stop sequence, and no throughput cap
/// (`throttled`): the loop does not throttle, it would bypass it.
fn lookup_greedy_options_ok(drafts: usize, options: &GenerationOptions, throttled: bool) -> bool {
    drafts > 0
        && !throttled
        && options.temperature <= f32::EPSILON
        && options.token_constraint.is_none()
        && options.stop_sequences.is_empty()
}

impl CausalDecoder {
    /// True if the greedy lookup loop can run on this cache: options
    /// eligible (see [`lookup_greedy_options_ok`]), resident arena ready and
    /// row verification of all layers (rollback through captures).
    pub(in crate::decoder) fn lookup_greedy_eligible(
        &self,
        cache: &CausalDecoderCache,
        options: &GenerationOptions,
    ) -> bool {
        lookup_greedy_options_ok(
            crate::runtime_flags::lookup_greedy_draft_tokens(),
            options,
            crate::runtime_flags::decode_min_interval().is_some(),
        ) && cache
            .resident
            .as_ref()
            .is_some_and(|arena| self.resident_layer_batch_supported(arena))
    }

    /// Greedy decode from `first` (first token, coming from the prefill): at each
    /// step, the lookup proposes drafts taken from the prompt and the output; if it
    /// proposes any, `[token, drafts…]` is verified in rows and the accepted prefix
    /// plus the correction (or bonus) token are emitted. With no proposal, resident
    /// decode: pipelined if `pipelined` (interrupted as soon as the lookup proposes,
    /// the in-flight steps staying committed), otherwise one step at a time. Output identical
    /// to greedy AR up to near-ties (the verified row and the
    /// single-row step do not accumulate in the same order).
    ///
    /// # Errors
    ///
    /// Returns an error if the verification or the resident decode fails, or if
    /// a rejected verification returns no captures.
    #[expect(
        clippy::too_many_arguments,
        reason = "decode loop: cache, prompt, budget, options, mode and callback"
    )]
    pub(in crate::decoder) fn decode_tokens_resident_lookup(
        &self,
        cache: &mut CausalDecoderCache,
        prompt: &[usize],
        first: usize,
        max_new_tokens: usize,
        options: &GenerationOptions,
        mut pipelined: bool,
        on_token: &mut impl FnMut(usize) -> bool,
    ) -> Result<Vec<usize>> {
        let max_draft = crate::runtime_flags::lookup_greedy_draft_tokens();
        // `k` verified drafts yield `k + 1` tokens: never beyond the budget.
        let draft_cap = |emitted: usize| max_draft.min(max_new_tokens.saturating_sub(emitted + 1));
        let mut lookup = NgramLookup::new(prompt);
        let mut sampler = DeterministicSampler::new(options.seed);
        let mut generated = Vec::with_capacity(max_new_tokens);
        // Produced tokens to emit; the last one is not injected yet.
        let mut pending = vec![first];
        // Drafts accepted at the head of `pending` (after a verification); used
        // only by the test counters.
        #[cfg(test)]
        let mut accepted_drafts = 0;
        loop {
            for (index, &next) in pending.iter().enumerate() {
                if options.stop_token_ids.contains(&next) {
                    #[cfg(test)]
                    if index < accepted_drafts {
                        trace(|trace| trace.stop_in_drafts += 1);
                    }
                    #[cfg(not(test))]
                    let _ = index;
                    return Ok(generated);
                }
                generated.push(next);
                if !on_token(next) || generated.len() >= max_new_tokens {
                    return Ok(generated);
                }
            }
            let token = *pending
                .last()
                .ok_or_else(|| InferError::Config("lookup greedy: no token".into()))?;
            pending.clear();
            #[cfg(test)]
            {
                accepted_drafts = 0;
            }
            lookup.sync(&generated);
            // NOTE: `propose` has side effects (last n-gram index,
            // idle count): one call per position, like the MTP loop.
            if let Some(drafts) = lookup.propose(draft_cap(generated.len())) {
                pending = self.verify_lookup_drafts(cache, &mut lookup, token, &drafts)?;
                #[cfg(test)]
                {
                    accepted_drafts = pending.len() - 1;
                }
                continue;
            }
            if !pipelined {
                pending.push(self.decode_token_resident(cache, token)?);
                continue;
            }
            // The pipeline re-emits `token` at the head, already emitted here.
            let offset = generated.len() - 1;
            let output = self.decode_tokens_resident_pipelined_until(
                cache,
                token,
                max_new_tokens - offset,
                options,
                &mut sampler,
                |tail| {
                    lookup.sync_from(offset, tail);
                    // Same call as the single-row step (idle included); the
                    // proposal is redone on return, after the drain.
                    lookup.propose(draft_cap(offset + tail.len())).is_some()
                },
            )?;
            let Some(output) = output else {
                pipelined = false;
                pending.push(self.decode_token_resident(cache, token)?);
                continue;
            };
            pending = output.tokens.get(1..).unwrap_or_default().to_vec();
            if !output.drained {
                // Budget or stop token: the returned tokens are the last ones
                // (the pipeline already dropped the stop token).
                for next in pending {
                    generated.push(next);
                    if !on_token(next) {
                        break;
                    }
                }
                return Ok(generated);
            }
            #[cfg(test)]
            trace(|trace| trace.drains += 1);
        }
    }

    /// Verifies `[token, drafts…]` in rows, brings the cache back to the accepted prefix
    /// and returns the tokens to emit: accepted drafts then correction or bonus.
    fn verify_lookup_drafts(
        &self,
        cache: &mut CausalDecoderCache,
        lookup: &mut NgramLookup,
        token: usize,
        drafts: &[usize],
    ) -> Result<Vec<usize>> {
        let mut rows = Vec::with_capacity(drafts.len() + 1);
        rows.push(token);
        rows.extend_from_slice(drafts);
        let output = self
            .next_final_states_resident_verify(
                cache,
                &rows,
                ResidentVerifyHead::Argmax,
                true,
                None,
                None,
            )?
            .ok_or_else(|| InferError::Config("lookup greedy: verification missing".into()))?;
        let targets = output.tokens.as_deref().ok_or_else(|| {
            InferError::Config("lookup greedy: verification argmax missing".into())
        })?;
        let accepted = drafts
            .iter()
            .zip(targets)
            .take_while(|(draft, target)| draft == target)
            .count();
        lookup.observe(drafts.len(), accepted);
        #[cfg(test)]
        if accepted > 0 {
            trace(|trace| trace.accepted_verifies += 1);
        }
        if accepted < drafts.len() {
            let captures = output.captures.as_ref().ok_or_else(|| {
                InferError::Config("lookup greedy: rollback captures missing".into())
            })?;
            self.restore_mtp_resident_progress(cache, captures, accepted + 1)?;
        }
        let mut emitted = drafts[..accepted].to_vec();
        emitted.push(*targets.get(accepted).ok_or_else(|| {
            InferError::Dimension("lookup greedy: correction row missing".into())
        })?);
        Ok(emitted)
    }
}

/// Counters of the lookup loop on this thread (real-model tests: prove
/// that proposals, drains and stops inside drafts are exercised).
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::decoder) struct LookupGreedyTrace {
    /// Verifications with at least one accepted draft.
    pub accepted_verifies: usize,
    /// Pipeline drains followed by a loop resume.
    pub drains: usize,
    /// Stops on a stop token among accepted drafts.
    pub stop_in_drafts: usize,
}

#[cfg(test)]
thread_local! {
    static LOOKUP_TRACE: std::cell::Cell<LookupGreedyTrace> =
        const { std::cell::Cell::new(LookupGreedyTrace { accepted_verifies: 0, drains: 0, stop_in_drafts: 0 }) };
}

#[cfg(test)]
fn trace(update: impl FnOnce(&mut LookupGreedyTrace)) {
    LOOKUP_TRACE.with(|cell| {
        let mut trace = cell.get();
        update(&mut trace);
        cell.set(trace);
    });
}

/// Returns and zeroes the lookup loop counters of this thread.
#[cfg(all(test, feature = "devtools"))]
pub(in crate::decoder) fn take_lookup_greedy_trace() -> LookupGreedyTrace {
    LOOKUP_TRACE.with(|cell| cell.replace(LookupGreedyTrace::default()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_options_refuse_throttle_sampling_and_constraints() {
        let greedy = GenerationOptions {
            stop_token_ids: vec![2],
            stop_sequences: Vec::new(),
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            token_constraint: None,
        };
        assert!(lookup_greedy_options_ok(2, &greedy, false));
        assert!(!lookup_greedy_options_ok(0, &greedy, false), "flag at 0");
        assert!(
            !lookup_greedy_options_ok(2, &greedy, true),
            "throughput cap active"
        );
        let sampled = GenerationOptions {
            temperature: 0.7,
            ..greedy.clone()
        };
        assert!(!lookup_greedy_options_ok(2, &sampled, false));
        let stop_sequence = GenerationOptions {
            stop_sequences: vec![vec![1, 2]],
            ..greedy
        };
        assert!(!lookup_greedy_options_ok(2, &stop_sequence, false));
    }
}
