//! Token-major bf16 K/V for sparse one-pass QSA. The f32 cache owns history.

use crate::metal_backend::observer::DispatchEncoder;
use std::cell::Cell;

use metal::{Buffer, BufferRef, Device, MTLResourceOptions};

use super::{
    flash_sdpa_enabled, onepass_eligible, qsa_rows_enabled, split_k_supported, IndexerDims,
    QsaDecodeDims,
};
use crate::memory_guard::{MemoryGuard, MemoryGuardError};
use crate::metal_backend::{checked_buffer, MetalExecutor};
use crate::{InferError, Result};

const KV_WIDTH: usize = 2 * 256;

/// One pair of buffers per full trunk layer, ending at the last batched row.
/// The session can reserve much more space for future decode.
#[derive(Clone, Copy, Default)]
pub(in crate::decode_resident::flash_next) struct MirrorPlan {
    pub(in crate::decode_resident::flash_next) tokens: usize,
    pub(in crate::decode_resident::flash_next) layers: usize,
}

impl MirrorPlan {
    /// Return the visible length at the last batched sparse dispatch.
    pub(in crate::decode_resident::flash_next) fn eligible_end(
        dims: QsaDecodeDims,
        idx: IndexerDims,
        rows: usize,
        base: usize,
        tokens: usize,
    ) -> Option<usize> {
        if !crate::runtime_flags::qwen4_qsa_bf16_kv_enabled() || rows < 2 || tokens < 2 {
            return None;
        }
        // NOTE: Replay consumes a singleton tail from the canonical f32 cache.
        let batched = tokens - usize::from(tokens % rows == 1);
        let end = base.saturating_add(batched);
        (end > dims.dense_max
            && qsa_rows_enabled()
            && flash_sdpa_enabled()
            && split_k_supported(dims.heads, dims.kv_heads, idx)
            && onepass_eligible((dims.heads, dims.kv_heads, dims.head_dim), idx, rows, false))
        .then_some(end)
    }

    fn buffer_bytes(self) -> u64 {
        // NOTE: The session bounds the token count by MAX_SESSION_CAPACITY.
        self.tokens as u64 * (KV_WIDTH * size_of::<u16>()) as u64
    }

    pub(in crate::decode_resident::flash_next) fn bytes(self) -> u64 {
        self.buffer_bytes().saturating_mul(2 * self.layers as u64)
    }

    /// Drop the optional mirror before evicting checkpoints or changing the
    /// chunk shape. Only the required workspace can force a retry.
    pub(in crate::decode_resident::flash_next) fn admit(
        self,
        guard: &MemoryGuard,
        required: u64,
    ) -> std::result::Result<Self, MemoryGuardError> {
        let extra = self.bytes();
        let total = required.saturating_add(extra);
        if extra > 0 && guard.check_allocation(total).is_ok() {
            return Ok(self);
        }
        guard.check_allocation(required)?;
        Ok(Self::default())
    }

    pub(in crate::decode_resident::flash_next) fn allocate(
        self,
        device: &Device,
    ) -> Result<Vec<KvMirror>> {
        let alloc = || {
            checked_buffer(
                device,
                self.buffer_bytes(),
                MTLResourceOptions::StorageModePrivate,
            )
        };
        (0..self.layers)
            .map(|_| {
                Ok(KvMirror {
                    keys: alloc()?,
                    values: alloc()?,
                    filled: Cell::new(0),
                })
            })
            .collect()
    }
}

/// A layer's chunks run serially. Only a successful submission can reach
/// the next chunk, and no mirror survives the prefill call.
pub(in crate::decode_resident::flash_next) struct KvMirror {
    pub(super) keys: Buffer,
    pub(super) values: Buffer,
    pub(super) filled: Cell<usize>,
}

impl KvMirror {
    /// Backfill a dense or restored prefix on first use, then convert only
    /// newly appended rows. Both conversions follow the encoder's barrier policy.
    pub(super) fn extend(
        &self,
        executor: &MetalExecutor,
        encoder: impl DispatchEncoder,
        keys: &BufferRef,
        values: &BufferRef,
        end: usize,
    ) -> Result<()> {
        let start = self.filled.get();
        let elements = end
            .checked_mul(KV_WIDTH)
            .ok_or_else(|| InferError::Dimension("QSA bf16 KV mirror length overflow".into()))?;
        if end < start
            || elements as u64 > keys.length().min(values.length()) / 4
            || elements as u64 > self.keys.length().min(self.values.length()) / 2
        {
            return Err(InferError::Dimension(format!(
                "QSA bf16 KV mirror: invalid row range {start}..{end}"
            )));
        }
        if end > start {
            let offset = start * KV_WIDTH;
            for (input, output) in [(keys, &self.keys), (values, &self.values)] {
                executor.encode_f32_to_bf16_at(
                    encoder,
                    input,
                    output,
                    offset,
                    elements - offset,
                )?;
            }
            self.filled.set(end);
        }
        Ok(())
    }
}
