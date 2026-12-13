//! Packed decision reads: several independent sequences in
//! one resident prefill.
//!
//! Row-wise operations (norms, residual, MLP) process all the
//! rows at once: their weights are read only once per layer. The
//! position mixing (projections and gated-delta recurrence, RoPE,
//! non-causal attention) goes through the usual attention phase, once
//! per sequence, with its own positions and state. No row sees
//! another sequence, so the result is that of separate prefills.

use super::resident::{f32_byte_offset, ResidentPrefillChunk, ResidentPrefillEncodeContext};
use super::*;

thread_local! {
    static DECISION_SEGMENTS: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs `run` with, on this thread, a decision prefill split into
/// consecutive sequences of lengths `lengths`.
// ponytail: per-thread setting like `with_prefill_kv_reserve`, rather than a
// parameter threaded through the decoder and the prefill.
#[cfg(any(feature = "decision", test))]
pub(crate) fn with_decision_segments<R>(lengths: &[usize], run: impl FnOnce() -> R) -> R {
    /// Restores the previous split, including on panic.
    struct Restore(Vec<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DECISION_SEGMENTS.with(|slot| *slot.borrow_mut() = std::mem::take(&mut self.0));
        }
    }
    let _restore = Restore(DECISION_SEGMENTS.with(|slot| slot.replace(lengths.to_vec())));
    run()
}

pub(super) fn decision_segments() -> Vec<usize> {
    DECISION_SEGMENTS.with(|slot| slot.borrow().clone())
}

impl MetalExecutor {
    /// Attention phase of a layer, sequence by sequence. `caches[i]` is
    /// the state (K/V or conv/SSM, fresh) of sequence `i` at this layer.
    /// Returns the packed output `[sum of lengths, hidden]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "same contract as encode_resident_attention_phase"
    )]
    pub(super) fn encode_decision_segment_attention(
        &self,
        context: &mut ResidentPrefillEncodeContext<'_, '_>,
        attention: PrefillAttentionLayer<'_>,
        scratch: &PrefillResidentAttentionScratch,
        normed: &BufferRef,
        caches: &[&PrefillResidentLayerCacheBuffer],
        segments: &[usize],
        spec: PrefillAttentionSpec,
        hidden_dim: usize,
        q_dim: usize,
        layer_index: usize,
    ) -> Result<Buffer> {
        let rows: usize = segments.iter().sum();
        let longest = segments.iter().copied().max().unwrap_or(0);
        let packed = self.private_f32_buffer(
            checked_len(rows, hidden_dim, "packed decision")?,
            "decision_segments_output",
        )?;
        let input = self.private_f32_buffer(
            checked_len(longest, hidden_dim, "packed decision")?,
            "decision_segments_input",
        )?;
        let mut first = 0;
        for (&len, cache) in segments.iter().zip(caches) {
            let floats = checked_len(len, hidden_dim, "packed decision")?;
            let offset = f32_byte_offset(checked_len(first, hidden_dim, "packed decision")?)?;
            // The first sequence starts at the start of the buffer: no copy.
            let source: &BufferRef = if first == 0 {
                normed
            } else {
                self.run_resident_prefill_section(context, "segment_input", |encoder, _| {
                    self.encode_copy_with_offsets(encoder, normed, offset, &input, 0, floats)
                })?;
                &input
            };
            let output = self.encode_resident_attention_phase(
                context,
                attention,
                scratch.clone(),
                source,
                cache,
                ResidentPrefillChunk {
                    start: 0,
                    rows: len,
                    total: len,
                },
                PrefillAttentionSpec { seq: len, ..spec },
                hidden_dim,
                q_dim,
                layer_index,
                false,
                None,
            )?;
            self.run_resident_prefill_section(context, "segment_output", |encoder, _| {
                self.encode_copy_with_offsets(encoder, &output, 0, &packed, offset, floats)
            })?;
            first += len;
        }
        Ok(packed)
    }
}
