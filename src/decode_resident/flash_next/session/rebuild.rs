//! MTP history rebuilds share one submission without producing predictions.

use super::{zeros, Brick, Encoders, FlashNextSession, LayerState};
use crate::metal_backend::{commit_and_wait, post_dispatch_barrier, write_f32_buffer};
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
        self.refuse_poisoned()?;
        self.refuse_pending()?;
        let rows = self
            .mtp_rows()
            .ok_or_else(|| InferError::Config("Flash-Next: MTP head missing".to_string()))?;
        if pairs.is_empty() {
            return Ok(());
        }
        let width = self.hc_dims.width();
        let queue = self.queue.clone();
        let command_buffer = queue.new_command_buffer();
        let mut encoders = Encoders::single(command_buffer);
        // Each row owns immutable Metal inputs until completion: rewriting
        // embed or h[0] on the host would alias earlier, not-yet-executed rows.
        let mut inputs = Vec::with_capacity(pairs.len());
        let encoded = (|| {
            for (i, &(h, token)) in pairs.iter().enumerate() {
                #[cfg(test)]
                if fail_at == Some(i) {
                    return Err(InferError::Metal(
                        "MTP history rebuild failed (injected)".to_string(),
                    ));
                }
                let c = &self.ckpt.config;
                if h.len() != width || token >= c.vocab {
                    return Err(InferError::Shape(format!(
                        "MTP: h of {} values (width {width}), token {token} (vocabulary {})",
                        h.len(),
                        c.vocab
                    )));
                }
                if i >= self.capacity.saturating_sub(rows) {
                    return Err(InferError::Config(format!(
                        "Flash-Next MTP: capacity of {} rows reached",
                        self.capacity
                    )));
                }
                let row = self.ckpt.affine_rows(
                    &Qwen4ExpCheckpoint::trunk("embed_tokens"),
                    None,
                    token..token + 1,
                )?;
                let residual = zeros(&self.executor, width);
                let embedding = zeros(&self.executor, c.hidden);
                write_f32_buffer(&residual, h)?;
                write_f32_buffer(&embedding, row.data())?;
                let buffers = self.mtp.as_ref().ok_or_else(|| {
                    InferError::Config("Flash-Next: MTP head missing".to_string())
                })?;
                let encoder = encoders.at(Brick::Hc)?;
                self.executor.encode_copy_with_offsets(
                    encoder,
                    &residual,
                    0,
                    &buffers.h[0],
                    0,
                    width,
                )?;
                self.executor.encode_copy_with_offsets(
                    encoder,
                    &embedding,
                    0,
                    &buffers.embed,
                    0,
                    c.hidden,
                )?;
                post_dispatch_barrier(encoder);
                inputs.push((residual, embedding));
                self.encode_mtp(&mut encoders, rows + i, false, false)?;
            }
            Ok(())
        })();
        if let Err(error) = encoded {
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
        let completed = commit_and_wait(command_buffer);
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
