//! Run-compatible generation over an engine-owned Flash-Next session.

use std::time::{Duration, Instant};

use super::session::dflash::ResidentDraft;
use super::session::FlashNextSession;
use super::speculative::{generate_speculative_streaming, SpecOptions};
use crate::dflash::DFlashDraft;
use crate::qwen4_generation::{
    validate_speculation, GeneratedTokens, GenerationMode, DEFAULT_MTP_DEPTH, MAX_SESSION_CAPACITY,
};
use crate::qwen_loader::qwen4_exp::{NgramPrefetch, Qwen4ExpCheckpoint};
use crate::sampling::{sample_token_top_k_top_p, DeterministicSampler};
use crate::{GenerationOptions, GenerationOutput, GenerationTimings, InferError, Result};

/// A single mutable sequence, with weights retained across full-history resets.
pub struct FlashNextGenerator {
    session: FlashNextSession,
    dflash: Option<Box<(DFlashDraft, ResidentDraft)>>,
    vocab: usize,
    _prefetch: Option<NgramPrefetch>,
}

impl FlashNextGenerator {
    /// Estimated resident weight bytes, excluding disk-only n-gram tables.
    /// Optional HC up/mix copies are checked per site during upload, once
    /// the executor has validated the pipeline and the source weights.
    #[must_use]
    pub fn resident_weight_bytes(checkpoint: &Qwen4ExpCheckpoint) -> u64 {
        let weights: u64 = super::weights::load_plan(checkpoint)
            .iter()
            .map(|stage| stage.resident)
            .sum();
        // Budget the full requested subset without reading tokenizer files.
        // This safely over-reserves if the tokenizer or EOS check later declines it.
        if checkpoint.config.mtp_layers > 0 {
            weights.saturating_add(super::draft_head::reserve(checkpoint))
        } else {
            weights
        }
    }

    /// Includes retained MTP weights, the trunk-only verifier or the DFlash reserve.
    ///
    /// # Errors
    /// Rejects invalid capacity or incompatible draft metadata before upload.
    pub fn load_bytes(
        checkpoint: &Qwen4ExpCheckpoint,
        capacity: usize,
        mode: &GenerationMode,
    ) -> Result<u64> {
        let weights = Self::resident_weight_bytes(checkpoint);
        if matches!(mode, GenerationMode::Suffix | GenerationMode::DFlash { .. }) {
            if capacity > MAX_SESSION_CAPACITY {
                return Err(InferError::Config("Qwen4 capacity too large".into()));
            }
            super::session::validate_resident_config(&checkpoint.config)?;
            let capacity = capacity.max(1);
            let extra = if let GenerationMode::DFlash { draft_model } = mode {
                let draft = super::dflash::additional_bytes(checkpoint, draft_model, capacity)?;
                // A trunk-only DFlash target attaches its draft head with the
                // resident drafter. An MTP session already owns the same table.
                if checkpoint.config.mtp_layers == 0 {
                    draft.saturating_add(super::draft_head::reserve(checkpoint))
                } else {
                    draft
                }
            } else {
                super::session::trunk_verifier_bytes(checkpoint, capacity)
            };
            return Ok(weights.saturating_add(extra));
        }
        Ok(weights)
    }

    /// Loads a session sized for the prompt plus its generation reserve.
    /// Set `checkpoint.config.mtp_layers` to zero when only AR is needed.
    ///
    /// # Errors
    /// Propagates checkpoint, capacity, memory guard and Metal failures.
    pub fn open(mut checkpoint: Qwen4ExpCheckpoint, capacity: usize) -> Result<Self> {
        let mode = validate_speculation(crate::runtime_flags::env_var, 0.0, DEFAULT_MTP_DEPTH)?;
        if mode == GenerationMode::Suffix {
            checkpoint.config.mtp_layers = 0;
        }
        let guard = crate::memory_guard::process_memory_guard();
        if matches!(mode, GenerationMode::DFlash { .. }) {
            guard
                .check_allocation(Self::load_bytes(&checkpoint, capacity, &mode)?)
                .map_err(InferError::MemoryGuard)?;
        }
        let vocab = checkpoint.config.vocab;
        let prefetch = checkpoint.prefetch_ngrams();
        let mut session = FlashNextSession::open(checkpoint, capacity.max(1), Some(guard))?;
        let dflash = if let GenerationMode::DFlash { draft_model } = mode {
            let draft = session.load_dflash_draft(&draft_model, false)?;
            session.enable_dflash_taps(&draft.info.target_layer_ids)?;
            session.set_dflash_readback(false)?;
            let resident = ResidentDraft::new(&mut session, &draft)?;
            Some(Box::new((draft, resident)))
        } else {
            None
        };
        Ok(Self {
            session,
            dflash,
            vocab,
            _prefetch: prefetch,
        })
    }

    #[cfg(all(test, feature = "devtools"))]
    pub(super) fn session_for_test(&mut self) -> &mut FlashNextSession {
        &mut self.session
    }

    /// Maximum number of prompt and decoded input tokens held by this session.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.session.capacity()
    }

    /// Opt in to same-session checkpoints. Change the scope when switching
    /// clients or adapters. A zero limit or budget disables reuse and purges it.
    pub fn configure_prefix_cache(&mut self, scope: [u8; 32], limit: usize, budget: usize) {
        self.session.configure_prefix_cache(scope, limit, budget);
    }

    /// Grow in place when checkpoints exist and the memory guard admits the
    /// replacement buffers. A false result requires an ordinary cold reopen.
    ///
    /// # Errors
    /// Propagates allocation and Metal copy failures.
    pub fn grow_prefix_capacity(
        &mut self,
        capacity: usize,
        guard: &crate::MemoryGuard,
    ) -> Result<bool> {
        self.session.grow_prefix_capacity(capacity, guard)
    }

    /// Estimated additional bytes held by resident prefix checkpoints.
    #[must_use]
    pub fn prefix_cache_bytes(&self) -> usize {
        self.session.prefix_bytes()
    }

    /// An idle prefill workspace is reclaimable even without checkpoints.
    #[must_use]
    pub fn has_evictable_cache(&self) -> bool {
        self.session.has_evictable_cache()
    }

    /// Release idle prefill storage first, then the least recently used checkpoint.
    pub fn evict_prefix_block(&mut self) -> Option<usize> {
        self.session.evict_prefix()
    }

    /// Actual hit length of the last generation, including a suppressed EOS.
    #[must_use]
    pub fn reused_prefix_tokens(&self) -> usize {
        self.session.reused_prefix_tokens
    }

    /// Clears request history while retaining the weights and allocated buffers.
    ///
    /// # Errors
    /// Propagates Metal failures while resetting the recurrent state.
    pub fn reset(&mut self) -> Result<()> {
        self.session.reset()?;
        if let Some(draft) = &mut self.dflash {
            draft.1.reset()?;
        }
        Ok(())
    }

    /// Generates with the same EOS, stop-sequence and cancellation contract as
    /// `CausalDecoder::generate_greedy_streaming_with_options`. Only verified
    /// tokens reach `on_token`; a false return stops further callbacks.
    /// Depth controls MTP only. Explicit DFlash requires greedy decoding.
    ///
    /// # Errors
    /// Rejects invalid prompts/options, insufficient capacity or a missing MTP
    /// head, and propagates Metal failures. A poisoned session resets on retry.
    pub fn generate(
        &mut self,
        prompt: &[usize],
        max_tokens: usize,
        options: &GenerationOptions,
        depth: usize,
        mut on_token: impl FnMut(usize) -> bool,
    ) -> Result<GenerationOutput> {
        self.generate_with_reuse(prompt, max_tokens, options, depth, |token, _| {
            on_token(token)
        })
    }

    /// Like [`Self::generate`], reporting restored prompt rows with each token.
    ///
    /// # Errors
    /// Propagates validation, prefill, restore and decode failures.
    pub fn generate_with_reuse(
        &mut self,
        prompt: &[usize],
        max_tokens: usize,
        options: &GenerationOptions,
        depth: usize,
        mut on_token: impl FnMut(usize, usize) -> bool,
    ) -> Result<GenerationOutput> {
        let mode = GenerationMode::from_options(options, depth)?;
        let (&last, prefix) = prompt
            .split_last()
            .ok_or_else(|| InferError::Dimension("empty prompt token".into()))?;
        if prompt.iter().any(|&id| id >= self.vocab) {
            return Err(InferError::Config(
                "Qwen4 token outside the vocabulary".into(),
            ));
        }
        if max_tokens == 0 {
            self.reset()?;
            return Ok(GenerationOutput {
                tokens: Vec::new(),
                timings: GenerationTimings::default(),
            });
        }
        let capacity = prefix
            .len()
            .checked_add(max_tokens)
            .ok_or_else(|| InferError::Config("Qwen4 capacity too large".into()))?;
        if capacity > self.capacity() {
            return Err(InferError::Config(
                "Qwen4 generation exceeds session capacity".into(),
            ));
        }
        self.session.trace.request(prompt, &mode);
        let mut output = GeneratedTokens::new(options, max_tokens);
        if let GenerationMode::DFlash { draft_model } = &mode {
            self.reset()?;
            let (draft, resident) = self
                .dflash
                .as_deref_mut()
                .filter(|(draft, _)| draft.info.draft_dir == *draft_model)
                .ok_or_else(|| {
                    InferError::Config("Qwen4 DFlash draft changed; reopen the session".into())
                })?;
            let (run, _) = super::dflash::generate_streaming(
                &mut self.session,
                draft,
                resident,
                prompt,
                max_tokens,
                |token| output.push(token, &mut |id| on_token(id, 0)),
            )?;
            return Ok(GenerationOutput {
                timings: GenerationTimings {
                    prefill: run.prefill + run.first_step,
                    decode: run.decode.saturating_sub(run.first_step),
                    // The run includes the EOS step that output suppresses.
                    decode_tokens: run.tokens.len().saturating_sub(1),
                },
                tokens: output.tokens,
            });
        }
        if matches!(
            mode,
            GenerationMode::Speculative { .. }
                | GenerationMode::Suffix
                | GenerationMode::Hybrid { .. }
        ) {
            let generation = generate_speculative_streaming(
                &mut self.session,
                prompt,
                max_tokens,
                mode.mtp_depth(),
                &options.stop_token_ids,
                &SpecOptions::for_mode(&mode)?,
                |token, reused| output.push(token, &mut |id| on_token(id, reused)),
            )?;
            return Ok(GenerationOutput {
                tokens: output.tokens,
                timings: GenerationTimings {
                    prefill: generation.prefill + generation.first_step,
                    decode: generation.decode.saturating_sub(generation.first_step),
                    decode_tokens: generation.tokens.len().saturating_sub(1),
                },
            });
        }

        self.session.begin_prompt(false)?;
        let started = Instant::now();
        // Match qwen4-greedy's chunking and final prompt step exactly.
        self.session.prefill(prefix)?;
        let mut prefill = started.elapsed();
        let mut decode = Duration::ZERO;
        let mut decode_tokens = 0;
        let mut sampler = DeterministicSampler::new(options.seed);
        let sampled = mode == GenerationMode::Sampled;
        let mut input = last;
        let reused = self.reused_prefix_tokens();
        let mut steps = self.session.ar_steps(sampled, false, !sampled);
        for index in 0..max_tokens {
            let started = Instant::now();
            let step = steps.step(input, index + 1 < max_tokens)?;
            let token = if sampled {
                let logits = step
                    .logits
                    .as_deref()
                    .ok_or_else(|| InferError::Metal("Qwen4 sampling logits missing".into()))?;
                sample_token_top_k_top_p(
                    logits,
                    options.temperature,
                    options.top_p,
                    options.top_k,
                    &mut sampler,
                )?
            } else {
                step.argmax as usize
            };
            if index == 0 {
                prefill += started.elapsed();
            } else {
                decode += started.elapsed();
                decode_tokens += 1;
            }
            if !output.push(token, &mut |id| on_token(id, reused)) {
                break;
            }
            input = token;
        }
        Ok(GenerationOutput {
            tokens: output.tokens,
            timings: GenerationTimings {
                prefill,
                decode,
                decode_tokens,
            },
        })
    }
}
