//! Same-session prefix reuse. Only append-only KV and completed index blocks
//! stay in place. All mutable rings and recurrent states are snapshotted.

use super::{zeros, Buffer, FlashNextSession, LinearAttentionMetalState, SessionCheckpoint};
use crate::qwen4_generation::prefix::{configure_prefix_cache, evict_for_pressure, History};
use crate::qwen4_generation::PREFIX_CHUNK_ROWS;
use crate::{InferError, Result};
use sha2::Digest;

#[cfg(test)]
mod tests;

pub(super) struct PrefixPoint {
    state: SessionCheckpoint,
    /// Last pre-mixer trunk row. MTP pair N consumes the *next* token, so
    /// that pair cannot belong to a checkpoint keyed by just N tokens.
    residual: Option<Buffer>,
}

impl FlashNextSession {
    /// Grow the session only when the old and new storage fit together.
    /// Copy the live sequence once, regardless of the number of checkpoints.
    pub(in crate::decode_resident::flash_next) fn grow_prefix_capacity(
        &mut self,
        capacity: usize,
        guard: &crate::MemoryGuard,
    ) -> Result<bool> {
        if capacity <= self.capacity {
            return Ok(true);
        }
        if capacity > super::MAX_CAPACITY
            || self.prefix_bytes() == 0
            || self.pending.is_some()
            || self.poisoned
        {
            return Ok(false);
        }
        // QSA score stride depends on capacity. Release the old workspace
        // before asking the guard to admit the replacement KV storage.
        self.prefill_buffers = None;
        let c = &self.ckpt.config;
        // A whole fresh session is a conservative upper bound for replacing
        // just the capacity-dependent buffers. Fall back to cold open on pressure.
        let mut bytes = super::session_state_bytes(c, capacity);
        if self.verify.is_some() && self.mtp.is_none() {
            bytes = bytes.saturating_add(super::trunk_verifier_bytes(&self.ckpt, capacity));
        }
        if guard.check_allocation(bytes).is_err()
            || crate::memory_guard::process_memory_guard()
                .check_allocation(bytes)
                .is_err()
        {
            return Ok(false);
        }
        let blocks = capacity / c.indexer_compress;
        let mut replacements = Vec::new();
        for (i, state) in self.states.iter().enumerate() {
            if let super::LayerState::Full(full) = state {
                let (mut kv, pooled) = self.full_storage(capacity)?;
                kv.set_gathered_len(full.0.len())?;
                replacements.push((i, kv, pooled));
            }
        }
        let mut copies = Vec::new();
        for (i, kv, pooled) in &replacements {
            let super::LayerState::Full(full) = &self.states[*i] else {
                return Err(InferError::Config("missing prefix KV layer".into()));
            };
            let (k, v) = full.0.dense_f32_buffers()?;
            let (new_k, new_v) = kv.dense_f32_buffers()?;
            let words = kv.len() * kv.kv_dim();
            copies.extend([
                (k, new_k, words),
                (v, new_v, words),
                (
                    &*full.1.pooled,
                    &**pooled,
                    kv.len() / c.indexer_compress * c.indexer_head_dim,
                ),
            ]);
        }
        let command = self.queue.new_command_buffer();
        let blit = command.new_blit_command_encoder();
        for (src, dst, words) in copies {
            if words > 0 {
                blit.copy_from_buffer(src, 0, dst, 0, (words * size_of::<f32>()) as u64);
            }
        }
        blit.end_encoding();
        crate::metal_backend::commit_and_wait(command)?;
        for (i, kv, pooled) in replacements {
            if let super::LayerState::Full(full) = &mut self.states[i] {
                full.0 = kv;
                full.1.pooled = pooled;
            }
        }
        self.capacity = capacity;
        self.indexer_scratch.scores = zeros(&self.executor, blocks + 1);
        self.indexer_scratch.topk =
            super::super::index_topk::TopkScratch::new(self.executor.device(), blocks);
        #[cfg(test)]
        {
            self.score_capture = zeros(&self.executor, (c.layer_kinds.len() + 1) * (blocks + 1));
        }
        if self.verify.is_some() {
            let batched = self.row_buffers(super::VERIFY_ROWS);
            if let Some(verify) = &mut self.verify {
                verify.batched = batched;
            }
        }
        Ok(true)
    }

    pub(in crate::decode_resident::flash_next) fn configure_prefix_cache(
        &mut self,
        scope: [u8; 32],
        limit: usize,
        budget: usize,
    ) {
        // The loaded weights are immutable and history cannot leave their
        // owning session. Include the serving namespace and kernel policy too.
        configure_prefix_cache(
            &mut self.prefix,
            scope,
            limit,
            budget,
            self.dflash_taps.is_some(),
            |key| {
                key.update(format!("{:?}", self.ckpt.config));
                key.update(self.executor.snapshot_kernel_profile());
                key.update([
                    crate::runtime_flags::qwen4_prefill_fast() as u8,
                    crate::runtime_flags::qwen4_mtp_seed_batched() as u8,
                    crate::runtime_flags::qwen4_mtp_seed_state_only() as u8,
                ]);
            },
        );
    }

    pub(in crate::decode_resident::flash_next) fn prefix_bytes(&self) -> usize {
        self.prefix.as_ref().map_or(0, History::bytes)
    }

    pub(in crate::decode_resident::flash_next) fn has_evictable_cache(&self) -> bool {
        self.prefill_buffers.is_some() || self.prefix_bytes() > 0
    }

    pub(in crate::decode_resident::flash_next) fn evict_prefix(&mut self) -> Option<usize> {
        evict_for_pressure(&mut self.prefill_buffers, &mut self.prefix, |b| {
            b.allocated_bytes() as usize
        })
    }

    pub(super) fn clear_prefixes(&mut self) {
        self.reused_prefix_tokens = 0;
        if let Some(history) = &mut self.prefix {
            history.clear();
        }
    }

    /// Cache disabled, replay and legacy MTP keep their ordinary full reset.
    /// For row prefill defer reset until the guard selects the cold chunk size.
    pub(in crate::decode_resident::flash_next) fn begin_prompt(&mut self, mtp: bool) -> Result<()> {
        self.reused_prefix_tokens = 0;
        if self.prefix.is_none()
            || self.poisoned
            || self.pending.is_some()
            || super::prefill::prefill_rows() <= 1
            || (mtp && !crate::runtime_flags::qwen4_prefill_fast())
        {
            self.reset()?;
        }
        Ok(())
    }

    pub(super) fn rewind_prefix(
        &mut self,
        tokens: &[usize],
        rows: usize,
        mtp_prompt: Option<&[usize]>,
    ) -> Result<usize> {
        let Some(mut history) = self.prefix.take() else {
            return Ok(0);
        };
        // Keep the history detached across restore. An error drops all points.
        let point = (rows == PREFIX_CHUNK_ROWS)
            .then(|| history.rewind(tokens))
            .flatten()
            .filter(|point| point.residual.is_some() == mtp_prompt.is_some());
        if let Some(point) = point {
            self.restore(&point.state)?;
            if let (Some(h), Some(prompt)) = (&point.residual, mtp_prompt) {
                // The raw ring still contains the other slots of this block.
                // Replacing its last row also re-pools the block if complete.
                self.mtp_seed_chunk(h, &prompt[self.position..=self.position], None, &mut ())?;
            }
            // Only untouched ancestors and the base survived the rewind.
            for point in history.points_mut() {
                point.state.epoch = self.epoch;
            }
            self.reused_prefix_tokens = self.position;
        } else {
            history.clear();
            self.reset()?;
        }
        self.prefix = Some(history);
        Ok(self.reused_prefix_tokens)
    }

    pub(super) fn save_prefix(
        &mut self,
        tokens: &[usize],
        residuals: Option<&metal::BufferRef>,
    ) -> Result<()> {
        let Some(mut history) = self.prefix.take() else {
            return Ok(());
        };
        let width = self.hc_dims.width();
        let metadata = self.states.len()
            * (size_of::<Option<LinearAttentionMetalState>>()
                + size_of::<Option<usize>>()
                + size_of::<Option<Buffer>>())
            + self.ckpt.config.ngram_size.saturating_sub(1) * size_of::<u64>();
        let payload = self.checkpoint_buffer_bytes() as usize
            + metadata
            + if residuals.is_some() {
                width * size_of::<f32>()
            } else {
                0
            };
        history.capture(
            tokens,
            payload,
            |bytes| {
                crate::memory_guard::process_memory_guard()
                    .check_allocation(bytes as u64)
                    .is_ok()
            },
            || {
                let mut state = self.checkpoint(None)?;
                let residual = if let Some(source) = residuals {
                    let Some(Some(len)) = state.kv_lens.last_mut() else {
                        return Err(InferError::Config("missing MTP prefix history".into()));
                    };
                    if *len != tokens.len() {
                        return Err(InferError::Config("misaligned MTP prefix history".into()));
                    }
                    *len -= 1;
                    let stride = (width * size_of::<f32>()) as u64;
                    let h = self.checkpoint_buffer(stride)?;
                    let command = self.queue.new_command_buffer();
                    let blit = command.new_blit_command_encoder();
                    blit.copy_from_buffer(
                        source,
                        (PREFIX_CHUNK_ROWS - 1) as u64 * stride,
                        &h,
                        0,
                        stride,
                    );
                    blit.end_encoding();
                    crate::metal_backend::commit_and_wait(command)?;
                    Some(h)
                } else {
                    None
                };
                Ok(PrefixPoint { state, residual })
            },
        )?;
        self.prefix = Some(history);
        Ok(())
    }
}
