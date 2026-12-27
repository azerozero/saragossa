//! MTP history rebuilds share one submission without producing predictions.

use super::{
    zeros, Brick, Encoders, FlashNextSession, LayerState, MtpInput, MtpWork, PrefillProfile,
};
use crate::metal_backend::observer::{Active, Observer};
use crate::metal_backend::{post_dispatch_barrier, write_step_buffer, write_step_buffer_at};
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::{InferError, Result};

impl FlashNextSession {
    /// Appends verified pairs to the MTP history in one command buffer and wait.
    ///
    /// A single wait keeps shared scratch and host-written inputs under the
    /// session's synchronous lifetime contract, including early generation
    /// exits, checkpoints and reset. No prediction from these pairs is used.
    ///
    /// # Errors
    ///
    /// Encoding errors restore the original row count without submitting any
    /// work. An execution error invalidates the session before returning.
    pub(crate) fn mtp_rebuild(
        &mut self,
        pairs: &[(&[f32], usize)],
        #[cfg(test)] fail_at: Option<usize>,
    ) -> Result<()> {
        let inputs = pairs
            .iter()
            .map(|&(h, token)| (MtpInput::Host(h), 0, token));
        if self.observing() {
            let _observation = self.trace.observe();
            self.mtp_rebuild_inputs::<Active>(
                inputs,
                false,
                self.trace.decode("MTP commit"),
                &mut (),
                #[cfg(test)]
                fail_at,
            )
        } else {
            self.mtp_rebuild_inputs::<()>(
                inputs,
                false,
                Default::default(),
                &mut (),
                #[cfg(test)]
                fail_at,
            )
        }
    }

    /// Seeds a completed prefill chunk from contiguous GPU residuals. The
    /// caller keeps the chunk alive until this single submission completes.
    /// Only the last residual is observable. Earlier pairs have independent
    /// trunk inputs and need only append the single MTP layer's history.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::mtp_rebuild`], or a residual buffer too short
    /// for the requested rows. Encoding failures submit none of the chunk.
    pub(super) fn mtp_seed_per_row(
        &mut self,
        residuals: &metal::BufferRef,
        tokens: &[usize],
        profile: &mut impl PrefillProfile,
    ) -> Result<()> {
        let stride = (self.hc_dims.width() * std::mem::size_of::<f32>()) as u64;
        self.mtp_rebuild_inputs::<Active>(
            tokens
                .iter()
                .enumerate()
                .map(|(i, &token)| (MtpInput::Resident(residuals), i as u64 * stride, token)),
            crate::runtime_flags::qwen4_mtp_seed_state_only(),
            self.trace.prefill("prefill MTP seed"),
            profile,
            #[cfg(test)]
            None,
        )
    }

    /// Each input carries a byte offset (zero for a host residual). Only
    /// prefill may omit intermediate residuals. Decode rebuilds stay full.
    fn mtp_rebuild_inputs<'a, O: Observer>(
        &mut self,
        pairs: impl ExactSizeIterator<Item = (MtpInput<'a>, u64, usize)>,
        state_only_prefix: bool,
        trace: crate::chrome_trace::flash::Stage,
        profile: &mut impl PrefillProfile,
        #[cfg(test)] fail_at: Option<usize>,
    ) -> Result<()> {
        let rows = self.mtp_history_start()?;
        let count = pairs.len();
        if count == 0 {
            return Ok(());
        }
        let width = self.hc_dims.width();
        // Embedding slots and residuals stay immutable until completion:
        // rewriting embed or h[0] on the host would alias pending rows.
        let embeddings = zeros(&self.executor, count * self.ckpt.config.hidden);
        let mut inputs = Vec::with_capacity(count);
        self.submit_history::<O>(rows, trace, profile, |session, encoders| {
            for (i, (h, offset, token)) in pairs.enumerate() {
                #[cfg(test)]
                if fail_at == Some(i) {
                    return Err(InferError::Metal(
                        "MTP history rebuild failed (injected)".to_string(),
                    ));
                }
                let c = &session.ckpt.config;
                if token >= c.vocab {
                    return Err(InferError::Shape(format!(
                        "MTP: token {token} outside the vocabulary {}",
                        c.vocab
                    )));
                }
                if i >= session.capacity.saturating_sub(rows) {
                    return Err(InferError::Config(format!(
                        "Flash-Next MTP: capacity of {} rows reached",
                        session.capacity
                    )));
                }
                let residual = match h {
                    MtpInput::Host(h) => {
                        if h.len() != width {
                            return Err(InferError::Shape(format!(
                                "MTP: h of {} values (width {width})",
                                h.len()
                            )));
                        }
                        let residual = zeros(&session.executor, width);
                        write_step_buffer::<O, _>(&residual, h)?;
                        residual
                    }
                    MtpInput::Resident(source) => {
                        if offset
                            .checked_add((width * std::mem::size_of::<f32>()) as u64)
                            .is_none_or(|end| end > source.length())
                        {
                            return Err(InferError::Shape(
                                "MTP: residual row outside the GPU buffer".to_string(),
                            ));
                        }
                        // Retain the same allocation; no host copy or upload.
                        source.to_owned()
                    }
                };
                let row = session.ckpt.affine_rows(
                    &Qwen4ExpCheckpoint::trunk("embed_tokens"),
                    None,
                    token..token + 1,
                )?;
                write_step_buffer_at::<O, _>(&embeddings, i * c.hidden, row.data())?;
                let buffers = session.mtp.as_ref().ok_or_else(|| {
                    InferError::Config("Flash-Next: MTP head missing".to_string())
                })?;
                let encoder = encoders.at(Brick::Hc)?;
                session.executor.encode_copy_with_offsets(
                    encoder,
                    &residual,
                    offset,
                    &buffers.h[0],
                    0,
                    width,
                )?;
                session.executor.encode_copy_with_offsets(
                    encoder,
                    &embeddings,
                    (i * c.hidden * std::mem::size_of::<f32>()) as u64,
                    &buffers.embed,
                    0,
                    c.hidden,
                )?;
                post_dispatch_barrier(&encoder);
                inputs.push(residual);
                let work = if state_only_prefix && i + 1 < count {
                    MtpWork::SeedState
                } else {
                    MtpWork::Residual
                };
                session.encode_mtp(encoders, rows + i, work)?;
            }
            Ok(())
        })
    }

    pub(super) fn mtp_history_start(&self) -> Result<usize> {
        self.refuse_poisoned()?;
        self.refuse_pending()?;
        self.mtp_rows()
            .ok_or_else(|| InferError::Config("Flash-Next: MTP head missing".into()))
    }

    pub(super) fn submit_mtp_history(
        &mut self,
        rows: usize,
        profile: &mut impl PrefillProfile,
        encode: impl FnOnce(&mut Self, &mut Encoders<'_>) -> Result<()>,
    ) -> Result<()> {
        self.submit_history::<Active>(
            rows,
            self.trace.prefill("prefill MTP seed"),
            profile,
            encode,
        )
    }

    /// One transaction for a seed chunk or a decode rebuild. In particular,
    /// a failed final row must roll back the entire unsubmitted prefix.
    fn submit_history<O: Observer>(
        &mut self,
        rows: usize,
        trace: crate::chrome_trace::flash::Stage,
        profile: &mut impl PrefillProfile,
        encode: impl FnOnce(&mut Self, &mut Encoders<'_, O>) -> Result<()>,
    ) -> Result<()> {
        let encoding = O::observe(|| trace.start());
        let queue = self.queue.clone();
        let command_buffer = queue.new_command_buffer();
        let mut encoders = Encoders::<O>::single(command_buffer);
        if let Err(error) = encode(self, &mut encoders) {
            drop(encoders);
            // Encoded rows only advanced host KV lengths; their raw-key and
            // residual writes never ran, so a GPU restore would be incorrect.
            if let Some(LayerState::Full(full)) = self.states.last_mut() {
                if full.0.truncate(rows).is_err() {
                    self.poisoned = true;
                }
            }
            return Err(error);
        }
        encoders.end();
        O::observe(|| trace.finish("encode", encoding));
        let completed = if O::ENABLED {
            profile.submit(trace, command_buffer, None)
        } else {
            O::submit(command_buffer, trace)
        };
        #[cfg(test)]
        let completed = completed.and_then(|()| {
            if std::mem::take(&mut self.fail_mtp_rebuild_completion) {
                Err(InferError::Metal(
                    "MTP rebuild completion failed (injected)".to_string(),
                ))
            } else {
                Ok(())
            }
        });
        if let Err(error) = completed {
            self.poisoned = true;
            return Err(error);
        }
        Ok(())
    }
}
