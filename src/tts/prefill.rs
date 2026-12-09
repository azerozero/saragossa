//! VoiceDesign prefixes private to the model, bounded in count and in bytes.

use super::TtsModel;
use crate::{CausalDecoderCache, Result, Tensor};
use std::collections::VecDeque;

const MAX_ENTRIES: usize = 4;
const MAX_BYTES: usize = 32 * 1024 * 1024;

#[cfg(test)]
mod tests;

#[derive(Debug)]
struct Entry {
    prefix: Tensor,
    cache: CausalDecoderCache,
    final_state: Tensor,
    bytes: usize,
}

#[derive(Debug, Default)]
pub(super) struct TtsPrefillMemo {
    entries: VecDeque<Entry>,
    bytes: usize,
}

impl TtsPrefillMemo {
    fn get(&mut self, prefix: &Tensor) -> Option<(CausalDecoderCache, Tensor)> {
        // The embeddings encode voice, language and special tokens. Comparing
        // their bits avoids hash collisions and tells signed zeros apart.
        let index = self.entries.iter().position(|entry| {
            entry.prefix.shape() == prefix.shape()
                && entry
                    .prefix
                    .data()
                    .iter()
                    .zip(prefix.data())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        })?;
        let entry = self.entries.remove(index)?;
        // Clone leaves out the resident arena and only shares the immutable
        // K/V segments: generation cannot alter the memoized prefix.
        let state = (entry.cache.clone(), entry.final_state.clone());
        self.entries.push_back(entry);
        Some(state)
    }

    fn insert(&mut self, prefix: Tensor, cache: CausalDecoderCache, final_state: Tensor) {
        // Two requests may compute the same miss without holding the mutex
        // during the forward. The second one must not create a duplicate.
        if self.get(&prefix).is_some() {
            return;
        }
        let cache = cache.compact_tts_snapshot();
        let bytes = cache
            .estimated_cpu_bytes()
            .saturating_add(prefix.capacity_bytes())
            .saturating_add(final_state.capacity_bytes());
        if bytes > MAX_BYTES {
            return;
        }
        while self.entries.len() >= MAX_ENTRIES || self.bytes.saturating_add(bytes) > MAX_BYTES {
            let Some(oldest) = self.entries.pop_front() else {
                break;
            };
            self.bytes -= oldest.bytes;
        }
        self.bytes += bytes;
        self.entries.push_back(Entry {
            prefix,
            cache,
            final_state,
            bytes,
        });
    }
}

impl TtsModel {
    pub(super) fn prefill_talker(&self, input: &Tensor) -> Result<(CausalDecoderCache, Tensor)> {
        let _qmm_scope = crate::runtime_flags::install_tts_qmm_na_dequant_scope(
            crate::runtime_flags::tts_qmm_na_dequant_enabled(),
        );
        let full = || {
            #[cfg(test)]
            tests::FULL_PREFILLS.with(|count| count.set(count.get() + 1));
            self.talker.prefill_cache_from_embeddings(input)
        };
        if !crate::runtime_flags::tts_prefill_cache_enabled() || self.clone_ctx.is_some() {
            return full();
        }
        let (rows, hidden) = input.as_matrix()?;
        if rows < 2 {
            return full();
        }
        let prefix = Tensor::from_vec(
            vec![rows - 1, hidden],
            input.data()[..(rows - 1) * hidden].to_vec(),
        )?;
        let cached = match self.prefill_memo.lock() {
            Ok(mut memo) => memo.get(&prefix),
            Err(_) => return full(),
        };
        #[cfg(test)]
        let reused = cached.is_some();
        let (mut cache, _) = match cached {
            Some(state) => state,
            None => {
                let (cache, state) = match self.talker.prefill_cache_from_embeddings(&prefix) {
                    Ok(state) => state,
                    Err(_) => return full(),
                };
                if let Ok(mut memo) = self.prefill_memo.lock() {
                    memo.insert(prefix, cache.clone(), state.clone());
                }
                (cache, state)
            }
        };
        let last = Tensor::row(input.last_row()?.to_vec())?;
        match self.talker.extend_tts_prefill(&mut cache, &last) {
            Ok(state) => {
                #[cfg(test)]
                if reused {
                    tests::MEMO_REUSES.with(|count| count.set(count.get() + 1));
                }
                Ok((cache, state))
            }
            Err(_) => full(),
        }
    }
}
