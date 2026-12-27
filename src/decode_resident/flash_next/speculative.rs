//! Flash-Next greedy MTP and suffix decoding with shared row verification.
//!
//! A suffix cycle skips the MTP prediction and raw-key snapshot. In hybrid
//! mode the rebuild then includes the anchor pair `(h_p, y)` as well. A
//! trunk-only session never touches MTP state or reads back residuals.
//!
//! Cycle, pending token `y` at position `p + 1`, trunk residual `h_p`:
//! drafts `D_1 = MTP(h_p, y)` (history row `p`, verified) then
//! `D_i = MTP(h'_{i−1}, D_{i−1})` (speculative rows); trunk verification
//! on `[y, D_1, …, D_d]` in one row pass in one command buffer (same bits as
//! AR); acceptance of the longest prefix `D_i == a_{i−1}`; rollback;
//! MTP history truncated to `p + 1` rows then completed with the verified pairs
//! `(h_{p+1+i}, D_{i+1})`. The new pending token is `a_k`.
//!
//! Stop convention, like AR: a stop token is emitted, then the
//! generation stops; an accepted stop draft cuts the cycle just before
//! itself and becomes the pending token, emitted alone on the next turn. As in AR,
//! the last emitted token is never consumed by the trunk: a cycle emits
//! at most `remaining budget − 1` tokens.
//!
//! Recoverable failure mid-cycle (encoding error): the MTP history
//! goes back to the clean prefix of the `p + 1` verified pairs (raw
//! indexer keys restored), the trunk keeps what it committed. A GPU error or
//! a failed restore or snapshot copy invalidates the session:
//! the original error propagates, restoration is not guaranteed. Any
//! invalidated session must reset before reusing its buffers.

use super::session::{FlashNextSession, MtpInput, VerifyAhead};
use crate::qwen4_generation::{accepted_prefix, suffix::SuffixDraft, GenerationMode};
use crate::{InferError, Result};

/// Output of a generation: emitted tokens and hc residuals (before mixer) of the
/// positions committed after the prompt, in order.
pub(crate) struct Generation {
    pub(crate) tokens: Vec<usize>,
    /// Trunk residuals for AR and MTP oracles. Empty in suffix-only mode.
    pub(crate) residuals: Vec<Vec<f32>>,
    /// Drafts accepted per cycle (empty in AR).
    pub(crate) accepted: Vec<usize>,
    #[cfg(test)]
    pub(crate) cycles: Vec<CycleTiming>,
    /// Prompt processing before its last trunk step, including MTP history.
    pub(crate) prefill: std::time::Duration,
    /// Last prompt token's trunk step, through host read-back.
    pub(crate) first_step: std::time::Duration,
    /// Duration of the generation after the prompt (published throughput).
    pub(crate) decode: std::time::Duration,
}

/// Wall-clock phases of a completed speculative cycle.
#[cfg(test)]
#[cfg_attr(not(feature = "devtools"), allow(dead_code))]
#[derive(Default)]
pub(crate) struct CycleTiming {
    pub(crate) suffix: bool,
    pub(crate) depth: usize,
    pub(crate) accepted: usize,
    pub(crate) draft: std::time::Duration,
    pub(crate) verify: std::time::Duration,
    pub(crate) accept: std::time::Duration,
    pub(crate) truncate: std::time::Duration,
    pub(crate) rebuild: std::time::Duration,
    /// Indexing the accepted drafts. The pending token is part of `draft`.
    pub(crate) extend: std::time::Duration,
    pub(crate) total: std::time::Duration,
}

/// Draft replacement (oracles): `(cycle, tokens already emitted, draft
/// rank, draft) → draft`. The draft of rank `i` predicts the output token of index
/// `emitted + 1 + i`.
pub(crate) type DraftOverride<'a> = &'a dyn Fn(usize, usize, usize, usize) -> usize;

/// Oracles: mutation of the MTP history (strength of the draft oracle).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SpecMutation {
    /// The rows of chained drafts are not removed.
    NoTruncate,
    /// The added pairs carry the residual from before the cycle instead of the
    /// verified residuals.
    StaleHistory,
    /// Truncation does not restore the raw keys of the MTP indexer.
    NoRawRestore,
}

/// Options of a speculative generation.
#[derive(Default)]
pub(crate) struct SpecOptions<'a> {
    /// Zero MTP depth selects suffix-only, positive depth selects hybrid.
    pub(crate) suffix: Option<crate::decoder::SuffixParams>,
    /// Exercise tree admission independently of the process memory limit.
    #[cfg(test)]
    pub(crate) suffix_guard: Option<&'a crate::MemoryGuard>,
    /// Draft replacement (oracles, edge cases).
    pub(crate) overrides: Option<DraftOverride<'a>>,
    #[cfg(test)]
    pub(crate) mutation: Option<SpecMutation>,
    /// Oracles: verification encoding failure injected at the given cycle.
    #[cfg(test)]
    pub(crate) fail_verify_cycle: Option<usize>,
    /// Oracles: failure injected at the rebuild step `(cycle, pair)` of the
    /// MTP history, after acceptance.
    #[cfg(test)]
    pub(crate) fail_rebuild: Option<(usize, usize)>,
    /// Measurement (step 6 D): drafts restricted to a sub-vocabulary (per-token
    /// mask), argmax of the MTP logits taken on the host.
    #[cfg(test)]
    pub(crate) draft_vocab: Option<&'a [bool]>,
}

impl SpecOptions<'_> {
    pub(super) fn for_mode(mode: &GenerationMode) -> Result<Self> {
        Ok(Self {
            suffix: match mode {
                GenerationMode::Suffix | GenerationMode::Hybrid { .. } => {
                    crate::runtime_flags::qwen4_suffix_params(crate::runtime_flags::env_var)?
                }
                _ => None,
            },
            ..Self::default()
        })
    }
}

/// Greedy reference AR: `max_tokens` tokens after `prompt`.
///
/// # Errors
///
/// Returns an error on an empty prompt or a session error.
pub(crate) fn generate_ar(
    session: &mut FlashNextSession,
    prompt: &[usize],
    max_tokens: usize,
    stop: &[usize],
) -> Result<Generation> {
    generate_ar_streaming(session, prompt, max_tokens, stop, &mut |_| true)
}

fn generate_ar_streaming(
    session: &mut FlashNextSession,
    prompt: &[usize],
    max_tokens: usize,
    stop: &[usize],
    on_token: &mut impl FnMut(usize) -> bool,
) -> Result<Generation> {
    let (last, context) = prompt
        .split_last()
        .ok_or_else(|| InferError::Config("empty prompt".to_string()))?;
    session.trace.request(prompt, &GenerationMode::Greedy);
    session.reset()?;
    let prefill_started = std::time::Instant::now();
    for &token in context {
        session.replay(token)?;
    }
    let mut out = Generation {
        tokens: Vec::new(),
        residuals: Vec::new(),
        accepted: Vec::new(),
        #[cfg(test)]
        cycles: Vec::new(),
        prefill: prefill_started.elapsed(),
        first_step: std::time::Duration::ZERO,
        decode: std::time::Duration::ZERO,
    };
    // The step of the last prompt token produces the first token: it counts
    // in the generation, like the first cycle of the speculative path.
    let started = std::time::Instant::now();
    let mut current = *last;
    let mut steps = session.ar_steps(false, true, true);
    while out.tokens.len() < max_tokens {
        let step = steps.step(current, out.tokens.len() + 1 < max_tokens)?;
        if out.tokens.is_empty() {
            out.first_step = started.elapsed();
        }
        let layers = step
            .layers
            .ok_or_else(|| InferError::Metal("AR residuals missing".to_string()))?;
        out.residuals.push(
            layers
                .last()
                .cloned()
                .ok_or_else(|| InferError::Metal("AR residual missing".to_string()))?,
        );
        let next = step.argmax as usize;
        out.tokens.push(next);
        if !on_token(next) || stop.contains(&next) {
            break;
        }
        current = next;
    }
    out.decode = started.elapsed();
    Ok(out)
}

/// Greedy speculative decoding, depth `depth` (drafts per cycle, ≤ 7).
/// Flag-off matches [`generate_ar`] bit for bit; FAST uses the row trunk's
/// prompt numerics before the same speculative cycles.
///
/// # Errors
///
/// Returns an error on an empty prompt, depth out of bounds, missing MTP
/// head or a session error.
pub(crate) fn generate_speculative(
    session: &mut FlashNextSession,
    prompt: &[usize],
    max_tokens: usize,
    depth: usize,
    stop: &[usize],
    options: &SpecOptions<'_>,
) -> Result<Generation> {
    if depth == 0 && options.suffix.is_none() {
        return generate_ar(session, prompt, max_tokens, stop);
    }
    generate_speculative_streaming(session, prompt, max_tokens, depth, stop, options, |_, _| {
        true
    })
}

/// Calls back only on trunk-verified tokens, stopping immediately on `false`.
/// A new generation can only resume a committed prompt checkpoint.
pub(crate) fn generate_speculative_streaming(
    session: &mut FlashNextSession,
    prompt: &[usize],
    max_tokens: usize,
    depth: usize,
    stop: &[usize],
    options: &SpecOptions<'_>,
    mut on_token: impl FnMut(usize, usize) -> bool,
) -> Result<Generation> {
    if prompt.is_empty() {
        return Err(InferError::Config("empty prompt".to_string()));
    }
    if depth >= super::session::VERIFY_ROWS {
        return Err(InferError::Config(format!(
            "depth {depth} beyond {} drafts",
            super::session::VERIFY_ROWS - 1
        )));
    }
    let mtp = depth > 0;
    if (!mtp && options.suffix.is_none()) || max_tokens == 0 {
        return generate_ar_streaming(session, prompt, max_tokens, stop, &mut |id| on_token(id, 0));
    }
    if mtp && session.mtp_rows().is_none() {
        return Err(InferError::Config("MTP head missing".to_string()));
    }
    // Only legacy MTP replays the whole prompt here. Hybrid uses row prefill
    // even without FAST, including when tree admission falls back to MTP.
    let replay_mtp = mtp && options.suffix.is_none() && !crate::runtime_flags::qwen4_prefill_fast();
    let request = match (mtp, options.suffix.is_some()) {
        (true, true) => GenerationMode::Hybrid { depth },
        (false, true) => GenerationMode::Suffix,
        _ => GenerationMode::Speculative { depth },
    };
    session.trace.request(prompt, &request);
    session.begin_prompt(replay_mtp)?;
    let prefill_started = std::time::Instant::now();
    let mut suffix = if let Some(params) = options.suffix {
        if prompt.len() > session.capacity() {
            return Err(InferError::Config("prompt exceeds Qwen4 capacity".into()));
        }
        session.ensure_verifier()?;
        let indexed = SuffixDraft::indexed_prompt(prompt);
        // The last output token is emitted without being consumed.
        let positions = indexed.len() + (max_tokens - 1).min(session.capacity() - prompt.len());
        let guard = crate::memory_guard::process_memory_guard();
        #[cfg(test)]
        let guard = options.suffix_guard.unwrap_or(guard);
        let bytes = crate::decoder::suffix::SuffixTree::estimated_peak_bytes(positions);
        match guard.check_allocation(bytes) {
            Ok(()) => Some(SuffixDraft::new(indexed, params, depth)),
            Err(error) => {
                let fallback = if mtp { "MTP" } else { "AR" };
                stderrln!(
                    "warning: Qwen4 suffix tree refused, falling back to {fallback}: {error}"
                );
                None
            }
        }
    } else {
        None
    };
    // Prompt: one step per token (one-row verification: residual read back),
    // MTP history of the pairs (h_{j−1}, x_j).
    let mut h_prev: Option<Vec<f32>> = None;
    let mut pending = 0;
    let mut out = Generation {
        tokens: Vec::new(),
        residuals: Vec::new(),
        accepted: Vec::new(),
        #[cfg(test)]
        cycles: Vec::new(),
        prefill: std::time::Duration::ZERO,
        first_step: std::time::Duration::ZERO,
        decode: std::time::Duration::ZERO,
    };
    let mut started = std::time::Instant::now();
    // Both suffix paths use AR's prompt partition, including in exact mode.
    // Without suffix, preserve the legacy non-FAST MTP replay.
    let prompt = if !mtp {
        session.prefill(&prompt[..prompt.len() - 1])?;
        &prompt[prompt.len() - 1..]
    } else if !replay_mtp {
        session.prefill_mtp(prompt)?;
        &prompt[prompt.len() - 1..]
    } else {
        prompt
    };
    for (j, &token) in prompt.iter().enumerate() {
        if let Some(h) = &h_prev {
            session.mtp_step(MtpInput::Host(h), token, false, false)?;
        }
        // Timer starts at the trunk step of the last token, like AR.
        if j + 1 == prompt.len() {
            out.prefill = prefill_started.elapsed();
            started = std::time::Instant::now();
        }
        let row = if j + 1 < prompt.len() {
            session.verify_replay(token)?
        } else if mtp {
            session.verify(&[token])?
        } else {
            session.verify_readback(&[token], false)?
        };
        session.accept(0)?;
        if j + 1 == prompt.len() {
            out.first_step = started.elapsed();
        }
        let row = row
            .into_iter()
            .next()
            .ok_or_else(|| InferError::Metal("verification row missing".to_string()))?;
        if mtp && j + 1 == prompt.len() {
            out.residuals.push(row.residual.clone());
        }
        pending = row.argmax as usize;
        h_prev = Some(row.residual);
    }
    let mut h = h_prev.ok_or_else(|| InferError::Config("empty prompt".to_string()))?;
    #[cfg(all(test, gpu_metal, feature = "devtools"))]
    if let Some(profile) = &mut session.draft_profile {
        profile.clear();
    }
    // NOTE: Use the requested mode, even if a deeper or hybrid generation
    // has room for only one proposal. Compact heads keep their existing path.
    let fold_moe = depth == 1 && options.suffix.is_none() && session.draft_head.is_none();
    let mut cycle = 0;
    while out.tokens.len() < max_tokens {
        #[cfg(test)]
        let cycle_started = std::time::Instant::now();
        let y = pending;
        // `pending` comes from the prompt trunk or the preceding accepted
        // verification. Publish it before doing any more speculative work.
        if !on_token(y, session.reused_prefix_tokens) {
            out.tokens.push(y);
            break;
        }
        if stop.contains(&y) || out.tokens.len() + 1 == max_tokens {
            // Last token: emitted without a cycle.
            out.tokens.push(y);
            break;
        }
        let room = session.capacity().saturating_sub(session.position());
        if room == 0 {
            return Err(InferError::Config("capacity reached".to_string()));
        }
        // Depth reduced by the capacity and the budget: the cycle emits
        // `y` and up to `d` drafts, all consumed; the last emitted token of
        // the generation must not be (≥ 2 tokens remaining here).
        let limit = (super::session::VERIFY_ROWS - 1)
            .min(max_tokens - out.tokens.len() - 2)
            .min(room - 1);
        #[cfg(test)]
        let phase_started = std::time::Instant::now();
        let proposal = suffix.as_mut().and_then(|tree| tree.propose(y, limit));
        let (drafts, clean, prepared) = if let Some(drafts) = proposal {
            (drafts, None, None)
        } else if mtp {
            let d = depth.min(limit);
            #[cfg(test)]
            if options.fail_verify_cycle == Some(cycle) {
                session.fail_verify_row = Some(d);
            }
            // The draft submission also records the two-row verifier.
            let chain = session.with_moe_decode(fold_moe, |s| {
                options.mtp_chain(s, &h, y, d, cycle, out.tokens.len())
            });
            #[cfg(test)]
            if options.fail_verify_cycle == Some(cycle) && !matches!(&chain, Ok((_, _, None))) {
                // NOTE: A prepared error must survive until verification.
                // Disarm before any accidental retry can hit the same hook.
                session.fail_verify_row = None;
            }
            let (drafts, clean, prepared) = chain?;
            (drafts, Some(clean), prepared)
        } else {
            // No match: keep the solo AR kernels and skip row captures.
            #[cfg(test)]
            let draft = phase_started.elapsed();
            #[cfg(test)]
            let verify_started = std::time::Instant::now();
            pending = session.step(y, false, false)?.argmax as usize;
            out.tokens.push(y);
            out.accepted.push(0);
            #[cfg(test)]
            out.cycles.push(CycleTiming {
                draft,
                verify: verify_started.elapsed(),
                total: cycle_started.elapsed(),
                ..CycleTiming::default()
            });
            cycle += 1;
            continue;
        };
        #[cfg(test)]
        let draft = phase_started.elapsed();
        let mut rows = vec![y];
        rows.extend_from_slice(&drafts);
        #[cfg(test)]
        if clean.is_none() && options.fail_verify_cycle == Some(cycle) {
            session.fail_verify_row = Some(rows.len() - 1);
        }
        #[cfg(test)]
        let phase_started = std::time::Instant::now();
        // A stale recording falls back to encoding the verifier here.
        let verified =
            session.with_moe_decode(fold_moe, |s| s.verify_after_draft(&rows, mtp, prepared));
        #[cfg(test)]
        let verify = phase_started.elapsed();
        #[cfg(test)]
        {
            session.fail_verify_row = None;
        }
        let verified = match verified {
            Ok(verified) => verified,
            Err(error) => return Err(restore_mtp(session, clean, error)),
        };
        let k = accepted_prefix(
            &drafts,
            verified.iter().map(|row| row.argmax as usize),
            stop,
        );
        #[cfg(test)]
        let phase_started = std::time::Instant::now();
        if let Err(error) = session.accept(k) {
            return Err(restore_mtp(session, clean, error));
        }
        #[cfg(test)]
        let accept = phase_started.elapsed();
        // History: row p (verified) kept, chained rows removed,
        // verified pairs (h_{p+1+i}, D_{i+1}) added.
        #[cfg(test)]
        let truncate = options.mutation != Some(SpecMutation::NoTruncate);
        #[cfg(not(test))]
        let truncate = true;
        #[cfg(test)]
        {
            session.skip_mtp_raw_restore = options.mutation == Some(SpecMutation::NoRawRestore);
        }
        #[cfg(test)]
        let mut truncate_time = std::time::Duration::ZERO;
        if let Some(clean) = clean.filter(|_| truncate) {
            #[cfg(test)]
            let phase_started = std::time::Instant::now();
            let truncated = session.mtp_truncate(clean);
            #[cfg(test)]
            {
                truncate_time = phase_started.elapsed();
                session.skip_mtp_raw_restore = false;
            }
            truncated?;
        }
        #[cfg(test)]
        let phase_started = std::time::Instant::now();
        if mtp {
            // A suffix chain skipped D_1. Append (h_p, y) and all accepted
            // pairs in one history submission, with no speculative raw keys.
            let anchor = clean.is_none().then_some((h.as_slice(), y));
            let pairs: Vec<_> = anchor
                .into_iter()
                .chain((0..k).map(|i| {
                    #[cfg(test)]
                    let source = if options.mutation == Some(SpecMutation::StaleHistory) {
                        &h
                    } else {
                        &verified[i].residual
                    };
                    #[cfg(not(test))]
                    let source = &verified[i].residual;
                    (source.as_slice(), drafts[i])
                }))
                .collect();
            let rebuilt = session.mtp_rebuild(
                &pairs,
                #[cfg(test)]
                options
                    .fail_rebuild
                    .filter(|&(at, _)| at == cycle)
                    .map(|(_, pair)| pair),
            );
            if let Err(error) = rebuilt {
                return Err(restore_mtp(session, clean, error));
            }
        }
        #[cfg(test)]
        let rebuild = phase_started.elapsed();
        #[cfg(test)]
        let mut extend = std::time::Duration::ZERO;
        if let Some(tree) = &mut suffix {
            #[cfg(test)]
            let extend_started = std::time::Instant::now();
            tree.extend(&drafts[..k]);
            #[cfg(test)]
            {
                extend = extend_started.elapsed();
            }
        }
        out.tokens.push(y);
        let mut cancelled = false;
        for &token in &drafts[..k] {
            out.tokens.push(token);
            if !on_token(token, session.reused_prefix_tokens) {
                cancelled = true;
                break;
            }
        }
        if mtp {
            for row in &verified[..=k] {
                out.residuals.push(row.residual.clone());
            }
            h = verified[k].residual.clone();
        }
        out.accepted.push(k);
        pending = verified[k].argmax as usize;
        cycle += 1;
        #[cfg(test)]
        out.cycles.push(CycleTiming {
            suffix: clean.is_none(),
            depth: drafts.len(),
            accepted: k,
            draft,
            verify,
            accept,
            truncate: truncate_time,
            rebuild,
            extend,
            total: cycle_started.elapsed(),
        });
        if cancelled {
            break;
        }
    }
    // The residual of a pending token that is never emitted (end of budget) is removed:
    // `residuals[i]` is that of the position that produces `tokens[i]`.
    out.residuals.truncate(out.tokens.len());
    out.decode = started.elapsed();
    Ok(out)
}

/// A suffix proposal has no speculative MTP writes to roll back.
fn restore_mtp(
    session: &mut FlashNextSession,
    clean: Option<usize>,
    error: InferError,
) -> InferError {
    if let Some(rows) = clean {
        // A poisoned session refuses truncation. Preserve the original error.
        let _ = session.mtp_truncate(rows);
    }
    error
}

impl SpecOptions<'_> {
    fn mtp_chain(
        &self,
        session: &mut FlashNextSession,
        h: &[f32],
        y: usize,
        d: usize,
        cycle: usize,
        emitted: usize,
    ) -> Result<(Vec<usize>, usize, Option<VerifyAhead>)> {
        let base_rows = session
            .mtp_rows()
            .ok_or_else(|| InferError::Config("MTP head missing".to_string()))?;
        // Any error after the first MTP step of the cycle resets the history to
        // its verified rows (`clean`) before propagating. The snapshot of the
        // raw keys is taken right after this first step: the chained drafts
        // then write into the MTP indexer ring.
        let mut clean = base_rows;
        // Drafts: D_1 on the verified pair (h_p, y), then chained. With no
        // possible draft (capacity, budget), the pair (h_p, y) is added alone.
        let mut drafts = Vec::with_capacity(d);
        #[cfg(test)]
        let logits = self.draft_vocab.is_some();
        #[cfg(not(test))]
        let logits = false;
        let mut prepared = None;
        for i in 0..d.max(1) {
            let step = if i == 0 {
                session.mtp_draft(MtpInput::Host(h), y, logits, d == 1)
            } else {
                match session.mtp_hidden_buffer().cloned() {
                    Some(previous) => session.mtp_draft(
                        MtpInput::Resident(&previous),
                        drafts[i - 1],
                        logits,
                        false,
                    ),
                    None => Err(InferError::Config("MTP head missing".to_string())),
                }
            };
            let (step, recording) = match step {
                Ok(step) => step,
                Err(error) => return Err(restore_mtp(session, Some(clean), error)),
            };
            if i == 0 {
                prepared = recording;
                if let Err(error) = session.mtp_snapshot_raw() {
                    return Err(restore_mtp(session, Some(clean), error));
                }
                clean = base_rows + 1;
            }
            if i < d {
                #[cfg(test)]
                let draft = match (self.draft_vocab, &step.logits) {
                    (Some(vocab), Some(logits)) => restricted_argmax(logits, vocab)
                        .map_err(|error| restore_mtp(session, Some(clean), error))?,
                    _ => step.argmax as usize,
                };
                #[cfg(not(test))]
                let draft = step.argmax as usize;
                #[cfg(all(test, gpu_metal, feature = "devtools"))]
                if step.compact_argmax && self.overrides.is_none() {
                    if let Some(head) = &session.draft_head {
                        head.used.set(true);
                    }
                }
                drafts.push(
                    self.overrides
                        .map_or(draft, |f| f(cycle, emitted, i, draft)),
                );
            }
        }
        Ok((drafts, clean, prepared))
    }
}

/// Argmax of the logits restricted to the mask tokens (first index on
/// ties, like the GPU argmax).
#[cfg(test)]
fn restricted_argmax(logits: &[f32], vocab: &[bool]) -> Result<usize> {
    logits
        .iter()
        .zip(vocab)
        .enumerate()
        .filter(|(_, (_, &keep))| keep)
        .fold(
            None,
            |best: Option<(usize, f32)>, (i, (&value, _))| match best {
                Some((_, top)) if top >= value => best,
                _ => Some((i, value)),
            },
        )
        .map(|(i, _)| i)
        .ok_or_else(|| InferError::Config("empty draft sub-vocabulary".to_string()))
}
