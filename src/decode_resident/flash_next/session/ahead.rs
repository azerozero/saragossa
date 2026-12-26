//! Speculative command recording for the resident trunk. Only the CPU records
//! ahead. The GPU sees the same sequence of committed positions as serial AR.

use super::{Brick, Encoders, FlashNextSession, LayerState, StepOutput, TokenIo};
use crate::metal_backend::{commit_and_wait_measured, ops::encode_ahead::Recording};
use crate::{InferError, Result};
use std::time::{Duration, Instant};

/// A recording cannot escape this generation or survive a session reset.
/// Dropping the cursor after EOS, a callback refusal or a sampling error
/// discards the next command and any deferred encoding error.
pub(in super::super) struct ArSteps<'a> {
    session: &'a mut FlashNextSession,
    logits: bool,
    layers: bool,
    indices: Option<Vec<u32>>,
    next: Option<Result<Recording>>,
}

impl ArSteps<'_> {
    pub(in super::super) fn step(&mut self, token: usize, more: bool) -> Result<StepOutput> {
        let s = &mut *self.session;
        let (logits, layers) = (self.logits, self.layers);
        let Some(indices) = self.indices.as_mut() else {
            return s.step(token, logits, layers);
        };
        s.refuse_poisoned()?;
        s.refuse_pending()?;
        let pos = s.position;
        if pos >= s.capacity || token >= s.ckpt.config.vocab {
            return Err(InferError::Config(
                "invalid Flash-Next decode position or token".into(),
            ));
        }
        let prepared = self.next.is_some();
        let current = match self.next.take() {
            Some(command) => command?,
            None => s.record_ar(pos, logits, layers)?,
        };
        let encode = current.encode;
        let started = Instant::now();
        // NOTE: The gather is the first reader of capture. Layer captures
        // overwrite it only after the gather barrier. Neither input is touched
        // while a previous command can still read it.
        let context = s.stage_token_ple(token)?;
        indices.fill(token as u32);
        crate::metal_backend::write_u32_buffer(&s.capture, indices)?;
        let host = started.elapsed();
        s.advance_recorded(1)?;
        let end = pos + 1;
        let submitted = if more && end < s.capacity {
            current.submit(Some(&mut || s.record_ar(end, logits, layers)))
        } else {
            current.submit(None)
        };
        s.finish_submission(
            submitted.map(|done| {
                trace("ar", pos, prepared, encode, done.wait);
                self.next = done.next;
            }),
            end,
        )?;
        s.ple_state.context = context;
        s.read_step(true, logits, layers, host, encode)
    }
}

impl FlashNextSession {
    pub(in super::super) fn ar_steps(&mut self, logits: bool, layers: bool) -> ArSteps<'_> {
        ArSteps {
            indices: (self.can_record_ahead() && self.weights.embedding.is_some())
                .then(|| vec![0; self.hc_dims.hc]),
            session: self,
            logits,
            layers,
            next: None,
        }
    }

    pub(super) fn can_record_ahead(&self) -> bool {
        // NOTE: The brick profiler owns one live set of counter samples.
        #[cfg(feature = "devtools")]
        if self.profiler.is_some() {
            return false;
        }
        crate::runtime_flags::qwen4_encode_ahead() && self.dflash_taps.is_none()
    }

    fn record_ar(&mut self, pos: usize, logits: bool, layers: bool) -> Result<Recording> {
        self.record_trunk(pos, |s, encoders| {
            let encoder = encoders.at(Brick::Hc)?;
            let embedding =
                s.weights.embedding.as_ref().ok_or_else(|| {
                    InferError::Config("resident decode embedding missing".into())
                })?;
            s.executor.encode_embeddings_from_indices_scaled(
                encoder,
                embedding,
                &s.capture,
                &s.h[0],
                s.hc_dims.hidden,
                s.hc_dims.hc,
                1.0,
                false,
            )?;
            crate::metal_backend::post_dispatch_barrier(encoder);
            let io = TokenIo {
                ple_bytes: s.ple_state.bytes.clone(),
                index: s.index.clone(),
                residual: None,
            };
            s.encode_token(encoders, logits, layers, true, &io, true)
        })
    }

    /// The encoders advance logical KV lengths and PLE time while recording.
    /// Restore them immediately, including on partial failure. The draft's
    /// separate history (last state) must never be rewound with the trunk.
    fn record_trunk(
        &mut self,
        pos: usize,
        encode: impl FnOnce(&mut Self, &mut Encoders<'_>) -> Result<()>,
    ) -> Result<Recording> {
        let (position, step) = (self.position, self.ple_state.step);
        let layers = self.weights.layers.len();
        if self.states[..layers]
            .iter()
            .any(|state| matches!(state, LayerState::Full(full) if full.0.len() != pos))
        {
            return Err(InferError::Metal("inconsistent decode KV prefix".into()));
        }
        self.position = pos;
        let queue = self.queue.clone();
        let result = Recording::new(&queue, |command| {
            let mut encoders = Encoders::single(command);
            encode(self, &mut encoders)?;
            encoders.end();
            Ok(())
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

pub(super) fn submit_traced(
    command: &metal::CommandBufferRef,
    phase: &str,
    position: usize,
    encode: Duration,
) -> Result<()> {
    let wait = commit_and_wait_measured::<true>(command)?;
    trace(phase, position, false, encode, wait);
    Ok(())
}

pub(super) fn trace(
    phase: &str,
    position: usize,
    prepared: bool,
    encode: Duration,
    wait: Duration,
) {
    if crate::runtime_flags::qwen4_decode_trace() {
        stderrln!(
            "qwen4_decode phase={phase} pos={position} prepared={prepared} decode_encode_us={} decode_wait_us={}",
            encode.as_micros(), wait.as_micros()
        );
    }
}
