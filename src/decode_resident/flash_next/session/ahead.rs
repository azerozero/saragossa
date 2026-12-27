//! Speculative command recording for the resident trunk. Only the CPU records
//! ahead. The GPU sees the same sequence of committed positions as serial AR.

use super::{
    CycleProfile, Encoders, FlashNextSession, LayerState, PrefillProfile, StepOutput, TokenIo,
};
use crate::chrome_trace::{flash::Stage, paths::Encoding};
use crate::metal_backend::observer::{Active, Observer};
use crate::metal_backend::ops::encode_ahead::Recording;
use crate::metal_backend::KernelTiming;
use crate::{InferError, Result};
use std::time::{Duration, Instant};

/// A recording cannot escape this generation or survive a session reset.
/// Dropping the cursor after EOS, a callback refusal or a sampling error
/// discards the next command and any deferred encoding error.
pub(in super::super) struct ArSteps<'a> {
    session: &'a mut FlashNextSession,
    logits: bool,
    layers: bool,
    fold: bool,
    enabled: bool,
    first: bool,
    #[cfg(all(test, feature = "devtools"))]
    pub(in super::super) fail_completion: bool,
    next: Option<Result<Recording>>,
}

impl ArSteps<'_> {
    #[cfg(all(test, feature = "devtools"))]
    pub(in super::super) fn fail_successor(&mut self, layer: usize) {
        assert!(matches!(self.next, Some(Ok(_))));
        self.session.fail_encode_after_layer = Some(layer);
    }

    #[cfg(all(test, feature = "devtools"))]
    pub(in super::super) fn has_successor(&self) -> bool {
        self.next.is_some()
    }

    pub(in super::super) fn step(&mut self, token: usize, more: bool) -> Result<StepOutput> {
        if self.session.observing() {
            self.step_observed::<Active>(token, more)
        } else {
            self.step_observed::<()>(token, more)
        }
    }

    fn step_observed<O: Observer>(&mut self, token: usize, more: bool) -> Result<StepOutput> {
        // Scope folding to both recordings, including the serial fallback.
        self.session.with_moe_decode(self.fold, |s| {
            let (logits, layers) = (self.logits, self.layers);
            // NOTE: The first call consumes the last prompt token (TTFT).
            let trace_step = O::ENABLED && !self.first && s.dflash_taps.is_none() && s.decode_trace;
            self.first = false;
            if !self.enabled {
                if trace_step {
                    let pos = s.position;
                    let mut timing = ArWait::default();
                    let step =
                        s.step_with_observer::<O>(token, logits, layers, true, true, &mut timing)?;
                    trace("ar", pos, false, step.encode, timing.0);
                    return Ok(step);
                }
                return s.step_with_observer::<O>(token, logits, layers, true, true, &mut ());
            }
            s.check_step()?;
            let pos = s.position;
            let prepared = self.next.take().transpose()?;
            // NOTE: The last submission has completed. Bind the same shared
            // h[0] and PLE bytes as serial AR, even for an already recorded step.
            let started = Instant::now();
            s.stage_embeddings::<O>(&[token], &s.h[0])?;
            let context = s.stage_token_ple::<O>(token)?;
            let host = started.elapsed();
            let (current, prepared) = match prepared {
                Some(command) => (command, true),
                None => (
                    s.record_ar::<O>(pos, logits, layers, Encoding::Serial)?,
                    false,
                ),
            };
            let encode = current.encode;
            s.advance_recorded(1)?;
            let end = pos + 1;
            let submitted = if more && end < s.capacity {
                current.submit::<O>(Some(&mut || {
                    s.record_ar::<O>(end, logits, layers, Encoding::Ahead)
                }))
            } else {
                current.submit::<O>(None)
            };
            #[cfg(all(test, feature = "devtools"))]
            let submitted = if std::mem::take(&mut self.fail_completion) && submitted.is_ok() {
                Err(InferError::Metal("AR completion failed (injected)".into()))
            } else {
                submitted
            };
            let result = submitted.map(|done| {
                if trace_step {
                    trace("ar", pos, prepared, encode, done.wait);
                }
                self.next = done.next;
            });
            s.finish_submission::<O>(result, end)?;
            #[cfg(all(test, feature = "devtools"))]
            if prepared {
                s.prepared_steps[0] += 1;
            }
            s.ple_state.context = context;
            s.read_step::<O>(true, logits, layers, host, encode)
        })
    }
}

impl FlashNextSession {
    #[cfg(test)]
    pub(in super::super) fn idle_section_timers(&self) -> usize {
        self.spare_sections.as_ref().map_or(0, |pool| pool.idle())
    }

    pub(in super::super) fn ar_steps(
        &mut self,
        logits: bool,
        layers: bool,
        fold: bool,
    ) -> ArSteps<'_> {
        ArSteps {
            enabled: self.can_record_ahead(),
            first: true,
            #[cfg(all(test, feature = "devtools"))]
            fail_completion: false,
            session: self,
            logits,
            layers,
            fold,
            next: None,
        }
    }

    pub(super) fn can_record_ahead(&self) -> bool {
        // NOTE: The brick profiler owns one live set of counter samples.
        #[cfg(feature = "devtools")]
        if self.profiler.is_some() {
            return false;
        }
        // NOTE: Dispatch counters include unsubmitted encoders. Keep the
        // profiler serial so a cancelled recording cannot inflate its totals.
        crate::runtime_flags::qwen4_encode_ahead()
            && self.dflash_taps.is_none()
            && !self.decode_profile
            && self.states[..self.weights.layers.len()].iter().all(
                |state| !matches!(state, LayerState::Full(full) if full.0.len() != self.position),
            )
    }

    fn record_ar<O: Observer>(
        &mut self,
        pos: usize,
        logits: bool,
        layers: bool,
        mode: Encoding,
    ) -> Result<Recording> {
        self.record_trunk::<O>(
            pos,
            O::observe(|| self.trace.decode("AR step")),
            mode,
            |s, encoders| {
                let io = TokenIo {
                    ple_bytes: s.ple_state.bytes.clone(),
                    index: s.index.clone(),
                    residual: None,
                };
                s.encode_token(encoders, logits, layers, true, &io, true)
            },
        )
    }

    /// The encoders advance logical KV lengths and PLE time while recording.
    /// Restore them immediately, including on partial failure. The draft's
    /// separate history (last state) must never be rewound with the trunk.
    fn record_trunk<O: Observer>(
        &mut self,
        pos: usize,
        stage: Stage,
        mode: Encoding,
        encode: impl FnOnce(&mut Self, &mut Encoders<'_, O>) -> Result<()>,
    ) -> Result<Recording> {
        let (position, step) = (self.position, self.ple_state.step);
        let layers = self.weights.layers.len();
        // NOTE: Eligibility checks the full prefix once. Each committed
        // AR step then advances every trunk KV by exactly one row.
        let queue = self.queue.clone();
        // A cancelled or stale command returns its lease without publishing
        // samples. A submitted recording returns it after readback.
        let _observation = O::observe(|| self.trace.observe());
        let sections = if O::ENABLED {
            self.spare_sections
                .as_ref()
                .filter(|_| stage.sections_enabled())
                .map(|pool| {
                    pool.acquire(
                        || match KernelTiming::new_spare(self.executor.device(), layers) {
                            Ok(timer) => Ok(Some(Box::new(timer))),
                            Err(error) if crate::runtime_flags::trace_gpu_dispatch() => Err(error),
                            Err(error) => {
                                stderrln!("warning: GPU sections unavailable: {error}");
                                Ok(None)
                            }
                        },
                    )
                })
                .transpose()?
                .unwrap_or_default()
        } else {
            Default::default()
        };
        self.position = pos;
        let result = Recording::new::<O>(&queue, stage, sections, |command, guard, slot| {
            let dispatch = crate::metal_backend::Passes::new(command);
            let mut encoders = Encoders::recorded(command, guard, slot, &dispatch, mode);
            let result = encode(self, &mut encoders);
            result.and(encoders.end_step(slot))
        });
        self.position = position;
        self.ple_state.step = step;
        for state in &mut self.states[..layers] {
            if let LayerState::Full(full) = state {
                full.0.truncate(pos).inspect_err(|_| self.poisoned = true)?;
            }
        }
        result
    }

    /// Publish only the encoder metadata for the command about to run.
    /// Completion publishes position and context or invalidates the session.
    pub(super) fn advance_recorded(&mut self, rows: usize) -> Result<()> {
        for state in &mut self.states[..self.weights.layers.len()] {
            if let LayerState::Full(full) = state {
                full.0
                    .advance_len(rows)
                    .inspect_err(|_| self.poisoned = true)?;
            }
        }
        self.ple_state.step += rows;
        Ok(())
    }
}

#[derive(Default)]
struct ArWait(Duration);

impl PrefillProfile for ArWait {
    fn submit(
        &mut self,
        trace: Stage,
        command: &metal::CommandBufferRef,
        _stage: Option<&mut dyn FnMut() -> bool>,
    ) -> Result<()> {
        self.0 = trace.blocking_wait(command)?;
        Ok(())
    }
}

/// Installed only for a decode cycle. Prompt replay and DFlash retain
/// their own submission and counter-readback scopes.
pub(super) struct VerifyTrace {
    pub(super) position: usize,
    pub(super) started: Option<Instant>,
    pub(super) recorded: Option<Duration>,
}

impl CycleProfile for VerifyTrace {
    fn begin_verify(&mut self, recorded: Option<Duration>) {
        self.recorded = recorded;
        self.started = recorded.is_none().then(Instant::now);
    }

    fn submit<O: Observer>(
        &mut self,
        label: &'static str,
        command: &metal::CommandBufferRef,
        stage: Stage,
    ) -> Result<()> {
        let encode = self
            .started
            .map(|s| s.elapsed())
            .or(self.recorded)
            .unwrap_or_default();
        let wait = stage.blocking_wait(command)?;
        trace(label, self.position, self.recorded.is_some(), encode, wait);
        Ok(())
    }
}

pub(super) fn trace(
    phase: &str,
    position: usize,
    prepared: bool,
    encode: Duration,
    wait: Duration,
) {
    stderrln!(
        "qwen4_decode phase={phase} pos={position} prepared={prepared} decode_encode_us={} decode_wait_us={}",
        encode.as_micros(), wait.as_micros()
    );
}

/// Only a two-row, batched depth-one verification is predictable at draft
/// submission. The proposal and its PLE inputs are staged after readback.
pub(in super::super) struct VerifyAhead {
    // NOTE: Retaining this session-private buffer prevents address reuse
    // even if the source session is dropped. KV growth changes capacity.
    owner: metal::Buffer,
    capacity: usize,
    epoch: u64,
    position: usize,
    command: Result<Recording>,
}

impl VerifyAhead {
    pub(super) fn matches(&self, s: &FlashNextSession) -> bool {
        std::ptr::eq(&*self.owner, &*s.index)
            && self.capacity == s.capacity
            && self.epoch == s.epoch
            && self.position == s.position
            && s.can_record_ahead()
    }

    pub(super) fn submit<O: Observer>(
        self,
        s: &mut FlashNextSession,
        profile: &mut impl CycleProfile,
        stage: Stage,
    ) -> Result<()> {
        #[cfg(test)]
        let command = self
            .command
            .map_err(|error| InferError::Metal(format!("prepared verification: {error}")))?;
        #[cfg(not(test))]
        let command = self.command?;
        profile.begin_verify(Some(command.encode));
        s.advance_recorded(2)?;
        let result =
            command.submit_with::<O>(|command| profile.submit::<O>("verify", command, stage));
        profile.span("counter_readback", |_| {
            s.finish_submission::<O>(result, self.position + 2)
        })?;
        #[cfg(all(test, feature = "devtools"))]
        {
            s.prepared_steps[1] += 1;
        }
        Ok(())
    }
}

impl FlashNextSession {
    pub(super) fn submit_draft_ahead<O: Observer>(
        &mut self,
        draft: &metal::CommandBufferRef,
        started: Option<Instant>,
        stage: Stage,
    ) -> Result<Option<VerifyAhead>> {
        let position = self.position;
        let encode = started.map(|start| start.elapsed());
        let done = crate::metal_backend::ops::encode_ahead::submit::<O>(
            draft,
            Some(&mut || {
                let buffers = self
                    .verify
                    .take()
                    .ok_or_else(|| InferError::Config("verification buffers missing".into()))?;
                let result = self.record_trunk::<O>(
                    position,
                    O::observe(|| self.trace.decode("MTP verify")),
                    Encoding::Ahead,
                    |s, encoders| s.encode_exact_verify(encoders, &buffers, 2, position),
                );
                self.verify = Some(buffers);
                result
            }),
            stage,
        )?;
        if let Some(encode) = encode {
            trace("draft", position, false, encode, done.wait);
        }
        Ok(done.next.map(|command| VerifyAhead {
            owner: self.index.clone(),
            capacity: self.capacity,
            epoch: self.epoch,
            position,
            command,
        }))
    }
}
