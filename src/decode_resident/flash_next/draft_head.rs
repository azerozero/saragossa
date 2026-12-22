//! Shared, draft-only subset of the native affine output projection.

use metal::{Buffer, BufferRef, MTLResourceOptions};

use super::weights::LoadStage;
use crate::metal_backend::{checked_buffer, MetalExecutor, MetalLinearWeightBuffers, SharedRows};
use crate::qwen4_generation::draft_vocab::{
    head_bytes, matches_tokenizer, DraftVocab, GROUP, HIDDEN, VOCAB,
};
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::{InferError, MemoryGuard, Result};

pub(super) struct DraftHead {
    pub(super) weight: MetalLinearWeightBuffers,
    pub(super) map: DraftVocab,
    #[cfg(all(test, feature = "devtools"))]
    pub(super) used: std::cell::Cell<bool>,
}

fn requested(ckpt: &Qwen4ExpCheckpoint) -> Option<usize> {
    let k = crate::runtime_flags::qwen4_draft_vocab()?;
    if ckpt.config.hidden != HIDDEN
        || ckpt.config.vocab != VOCAB
        || ckpt.quantization_of(Qwen4ExpCheckpoint::lm_head()) != (6, GROUP)
    {
        // Both admission and load consult the same checkpoint.
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            stderrln!("SARAGOSSA_QWEN4_DRAFT_VOCAB requires hidden={HIDDEN}, vocab={VOCAB} and a u6 g{GROUP} head, using the full head");
        });
        return None;
    }
    Some(k)
}

pub(super) fn reserve(ckpt: &Qwen4ExpCheckpoint) -> u64 {
    requested(ckpt).map_or(0, head_bytes)
}

impl DraftHead {
    pub(super) fn global(&self, local: u32) -> Result<u32> {
        self.map.global(local)
    }

    pub(super) fn allocated_bytes(&self) -> u64 {
        let MetalLinearWeightBuffers::AffineQuantized {
            packed,
            scales,
            biases,
            ..
        } = &self.weight
        else {
            return u64::MAX;
        };
        packed.allocated_size()
            + scales.allocated_size()
            + biases.allocated_size()
            + std::mem::size_of_val(self.map.ids()) as u64
    }

    pub(super) fn load(
        executor: &MetalExecutor,
        ckpt: &Qwen4ExpCheckpoint,
        full: &MetalLinearWeightBuffers,
        guard: Option<&MemoryGuard>,
    ) -> Result<Option<Self>> {
        let Some(k) = requested(ckpt) else {
            return Ok(None);
        };
        if !DraftVocab::includes_eos(k, ckpt.config.eos) {
            stderrln!(
                "Qwen4 EOS {} is outside the top {k} draft tokens, using the full head",
                ckpt.config.eos
            );
            return Ok(None);
        }
        if !matches_tokenizer(ckpt.directory()) {
            stderrln!("Qwen4 draft tokenizer differs from the ranking, using the full head");
            return Ok(None);
        }
        LoadStage {
            resident: head_bytes(k),
            transient: 0,
        }
        .check(guard)?;
        let map = DraftVocab::new(k, ckpt.config.vocab, ckpt.config.eos)?;
        let head = Self::gather(executor, full, map)?;
        if head.allocated_bytes() > 110_000_000 {
            return Err(InferError::Metal(
                "compact draft head exceeds 110 MB".into(),
            ));
        }
        Ok(Some(head))
    }

    pub(super) fn gather(
        executor: &MetalExecutor,
        full: &MetalLinearWeightBuffers,
        map: DraftVocab,
    ) -> Result<Self> {
        let MetalLinearWeightBuffers::AffineQuantized {
            packed,
            packed_offset,
            scales,
            scales_offset,
            biases,
            biases_offset,
            out_dim,
            in_dim: HIDDEN,
            packed_cols,
            group_size: GROUP,
            bits: 6,
            groups,
        } = full
        else {
            return Err(InferError::Shape("expected a native Qwen4 u6 head".into()));
        };
        if *packed_cols != HIDDEN * 6 / 32 || *groups != HIDDEN / GROUP {
            return Err(InferError::Shape("invalid Qwen4 u6 row strides".into()));
        }
        let rows = map.ids().len();
        let copy = |buffer: &BufferRef, offset: u64, stride: usize| {
            gather_plane(executor, &map, buffer, offset, *out_dim, stride)
        };
        let weight = MetalLinearWeightBuffers::AffineQuantized {
            packed: copy(packed, *packed_offset, packed_cols * 4)?,
            packed_offset: 0,
            scales: copy(scales, *scales_offset, groups * 2)?,
            scales_offset: 0,
            biases: copy(biases, *biases_offset, groups * 2)?,
            biases_offset: 0,
            out_dim: rows,
            in_dim: HIDDEN,
            packed_cols: *packed_cols,
            group_size: GROUP,
            bits: 6,
            groups: *groups,
        };
        Ok(Self {
            weight,
            map,
            #[cfg(all(test, feature = "devtools"))]
            used: std::cell::Cell::new(false),
        })
    }
}

/// A temporary host copy of the gathered codes would double peak memory.
#[expect(
    unsafe_code,
    reason = "borrow immutable shared weights and the fresh destination at load"
)]
fn gather_plane(
    executor: &MetalExecutor,
    map: &DraftVocab,
    source: &BufferRef,
    offset: u64,
    rows: usize,
    stride: usize,
) -> Result<Buffer> {
    let overflow = || InferError::Shape("draft plane size overflow".into());
    let len = rows.checked_mul(stride).ok_or_else(overflow)?;
    let offset = usize::try_from(offset).map_err(|_| overflow())?;
    let bytes = map.ids().len().checked_mul(stride).ok_or_else(overflow)?;
    let dest = checked_buffer(
        executor.device(),
        bytes as u64,
        MTLResourceOptions::StorageModeShared,
    )?;
    // SAFETY: FlashNextWeights::load resolves the host-owned affine triplet
    // through buffer_from_slice. new_buffer_with_data copies each plane into
    // shared storage synchronously. No GPU write is queued and later uses of
    // lm_head are read-only, including before a deferred DFlash gather.
    // The new shared buffer is zero-initialized and unpublished until return.
    // SharedRows checks both byte ranges and u8 needs only byte alignment.
    unsafe {
        let input = SharedRows::<u8>::borrow(source, offset, len)?;
        SharedRows::<u8>::with_mut_slice(&dest, 0, bytes, |out| map.gather(input, out, stride))??;
    }
    Ok(dest)
}
