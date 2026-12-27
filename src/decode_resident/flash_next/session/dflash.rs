//! DFlash's resident mini-decoder attached to the Flash-Next target resources.

use metal::Buffer;
use std::path::Path;

use super::super::cycle_profile::CycleProfile;
use super::{zeros, FlashNextSession};
use crate::decode_resident::dflash::DFlashResident;
use crate::dflash::{DFlashDraft, DFlashDraftInfo};
// NOTE: The independent DFlash drafter retains legacy dispatch and submit
// instrumentation. Its Flash-Next target uses the session observer.
use crate::metal_backend::observer::Active;
use crate::metal_backend::{read_f32_buffer, read_u32_buffer, write_u32_buffer};
use crate::{ForwardRuntime, InferError, LinearWeight, Result};

/// Reusable context and proposal buffers. We keep absolute positions and
/// reserve the entire requested context plus a transient block: sliding-window
/// attention never needs a lossy eviction or a RoPE position rebase.
pub(in crate::decode_resident::flash_next) struct ResidentDraft {
    drafter: DFlashResident,
    noise_ids: Buffer,
    noise: Buffer,
    states: Buffer,
    index: Buffer,
    value: Buffer,
    projected: Buffer,
    valid: bool,
    #[cfg(all(test, feature = "devtools"))]
    pub(in crate::decode_resident::flash_next) candidates: Vec<Vec<usize>>,
    #[cfg(all(test, feature = "devtools"))]
    pub(in crate::decode_resident::flash_next) draft_vocab: Option<Vec<bool>>,
}

/// Conservative scratch bound, including all terminal block widths and append
/// chunks 1..=64 retained in the arena's size-keyed pool. Dense matrices already
/// loaded as bf16 are shared by handle; only norms and convolution bases acquire
/// small f32 GPU copies. The target embedding has its own LoadStage budget.
pub(in crate::decode_resident::flash_next) fn resident_bytes(
    i: &DFlashDraftInfo,
    capacity: usize,
) -> Result<u64> {
    // Admission reads untrusted config dimensions before any weight shape
    // checks. Metal uses uint dimensions. Widen their products for budgeting.
    if [
        i.num_attention_heads,
        i.num_hidden_layers,
        i.intermediate_size,
        i.conv_kernel_size,
        i.selector_rank,
    ]
    .iter()
    .any(|&v| u32::try_from(v).is_err())
        || i.head_dim > 256
        || !i.head_dim.is_multiple_of(32)
    {
        return Err(InferError::Shape(
            "unsupported DFlash Metal dimensions".into(),
        ));
    }
    let h = i.hidden_size as u128;
    let q = (i.num_attention_heads * i.head_dim) as u128;
    let kv = (i.num_key_value_heads * i.head_dim) as u128;
    let layers = i.num_hidden_layers as u128;
    let block = i.block_size as u128;
    let cols = h * i.target_layer_ids.len() as u128;
    let dynamic = (2 * i.conv_kernel_size * i.hidden_size / i.conv_group_size) as u128;
    let context = capacity as u128 * 2 * kv * layers;
    let block_rows = block * (block + 1) / 2;
    let scratch = block_rows
        * (32 * h
            + 8 * i.intermediate_size as u128
            + 8 * q
            + 12 * kv
            + 4 * dynamic
            + i.vocab_size as u128)
        + 64 * 65 / 2 * (cols + 2 * h + 3 * kv)
        + layers * i.num_attention_heads as u128 * capacity as u128;
    let copies = layers * (4 * h + 2 * i.head_dim as u128 + 4 * i.conv_kernel_size as u128 * h);
    let outputs = block * (2 * h + i.selector_rank as u128 + 2 * i.selector_top_k as u128 + 1);
    // Executor-side matmul scratch, pipeline scratch and allocation alignment.
    u64::try_from((context + scratch + copies + outputs) * 4 + (32 << 20))
        .map_err(|_| InferError::Shape("DFlash resident budget overflow".into()))
}

fn require_bf16(draft: &DFlashDraft) -> Result<()> {
    let mut weights = vec![draft.fc.weight()];
    if let Some(selector) = &draft.selector {
        weights.push(selector.hidden_projection.weight());
    }
    for layer in &draft.layers {
        let (gate, up, down) = layer.mlp.projections();
        weights.extend([
            layer.attention.q_proj.weight(),
            layer.attention.k_proj.weight(),
            layer.attention.v_proj.weight(),
            layer.attention.o_proj.weight(),
            gate.weight(),
            up.weight(),
            down.weight(),
        ]);
        for conv in [&layer.attention_conv, &layer.mlp_conv]
            .into_iter()
            .flatten()
        {
            weights.push(conv.kernel_projection.weight());
        }
    }
    if draft.quant.is_some()
        || weights
            .iter()
            .any(|w| !matches!(w, LinearWeight::DenseBf16(_)))
    {
        return Err(InferError::Config(
            "Qwen4 resident DFlash requires native bf16 projections".into(),
        ));
    }
    Ok(())
}

impl FlashNextSession {
    pub(in crate::decode_resident::flash_next) fn load_dflash_draft(
        &mut self,
        directory: &Path,
        oracle: bool,
    ) -> Result<DFlashDraft> {
        self.prefill_buffers = None;
        let runtime = if oracle {
            ForwardRuntime::cpu()
        } else {
            ForwardRuntime::metal(&self.executor)
        };
        super::super::dflash::load_draft_with_runtime(&self.ckpt, directory, runtime)
    }

    pub(in crate::decode_resident::flash_next) fn set_dflash_readback(
        &mut self,
        readback: bool,
    ) -> Result<()> {
        self.refuse_pending()?;
        let taps = self
            .dflash_taps
            .as_mut()
            .ok_or_else(|| InferError::Config("DFlash taps not enabled".into()))?;
        taps.readback = readback;
        Ok(())
    }
}

impl ResidentDraft {
    pub(in crate::decode_resident::flash_next) fn new(
        session: &mut FlashNextSession,
        draft: &DFlashDraft,
    ) -> Result<Self> {
        require_bf16(draft)?;
        if !session.draft_head_checked {
            let guard = session
                .memory_guard
                .as_ref()
                .unwrap_or_else(|| crate::memory_guard::process_memory_guard());
            session.draft_head = super::DraftHead::load(
                &session.executor,
                &session.ckpt,
                &session.weights.lm_head,
                Some(guard),
            )?;
            session.draft_head_checked = true;
        }
        let capacity = session
            .capacity
            .checked_add(draft.info.block_size)
            .ok_or_else(|| InferError::Shape("DFlash capacity overflow".into()))?;
        session.prefill_buffers = None;
        if session.weights.embedding.is_none() {
            super::super::weights::embedding_stage(&session.ckpt)
                .check(Some(crate::memory_guard::process_memory_guard()))?;
            session
                .weights
                .load_embedding(&session.executor, &session.ckpt)?;
        }
        crate::memory_guard::process_memory_guard()
            .check_allocation(resident_bytes(&draft.info, capacity)?)
            .map_err(InferError::MemoryGuard)?;
        let i = &draft.info;
        Ok(Self {
            drafter: DFlashResident::new_with_f32_context(
                &session.arena,
                &session.executor,
                draft,
                capacity,
            )?,
            noise_ids: zeros(&session.executor, i.block_size),
            noise: zeros(&session.executor, i.block_size * i.hidden_size),
            states: zeros(&session.executor, i.block_size * i.hidden_size),
            index: zeros(&session.executor, i.block_size * i.selector_top_k),
            value: zeros(&session.executor, i.block_size * i.selector_top_k),
            projected: zeros(&session.executor, i.block_size * i.selector_rank),
            valid: true,
            #[cfg(all(test, feature = "devtools"))]
            candidates: Vec::new(),
            #[cfg(all(test, feature = "devtools"))]
            draft_vocab: None,
        })
    }

    pub(in crate::decode_resident::flash_next) fn reset(&mut self) -> Result<()> {
        self.valid = false;
        self.drafter.reset()?;
        self.valid = true;
        Ok(())
    }

    pub(in crate::decode_resident::flash_next) fn context_len(&self) -> usize {
        self.drafter.context_len()
    }

    /// Rebuilds the same prefix for each rollback oracle. Production appends the
    /// original GPU buffer and never takes this test-only host round trip.
    #[cfg(all(test, feature = "devtools"))]
    pub(in crate::decode_resident::flash_next) fn seed_captures(
        &mut self,
        session: &mut FlashNextSession,
        taps: &crate::Tensor,
    ) -> Result<()> {
        let (rows, width) = taps.as_matrix()?;
        if width != session.dflash_tap_width()? {
            return Err(InferError::Shape(
                "DFlash test capture width mismatch".into(),
            ));
        }
        let buffer = zeros(&session.executor, taps.data().len());
        crate::metal_backend::write_f32_buffer(&buffer, taps.data())?;
        self.append(session, &buffer, rows)
    }

    fn ready(&self, session: &FlashNextSession) -> Result<()> {
        session.refuse_poisoned()?;
        session.refuse_pending()?;
        if !self.valid {
            return Err(InferError::Metal(
                "DFlash context invalidated; start a new generation".into(),
            ));
        }
        Ok(())
    }

    /// Called only after target commit, with the corresponding accepted prefix.
    /// No target activation is read on the host. A failed append invalidates both
    /// states because the target may already have advanced beyond the drafter.
    pub(in crate::decode_resident::flash_next) fn append(
        &mut self,
        session: &mut FlashNextSession,
        taps: &Buffer,
        rows: usize,
    ) -> Result<()> {
        self.append_profiled(session, taps, rows, &mut ())
    }

    fn append_profiled(
        &mut self,
        session: &mut FlashNextSession,
        taps: &Buffer,
        rows: usize,
        profile: &mut impl CycleProfile,
    ) -> Result<()> {
        self.ready(session)?;
        if self.context_len().checked_add(rows) != Some(session.position) {
            return Err(InferError::Config(
                "DFlash append does not match committed target positions".into(),
            ));
        }
        if rows == 0 {
            return Ok(());
        }
        let command = session.queue.new_command_buffer();
        let _namespace =
            crate::metal_backend::install_scratch_namespace(session.arena.scratch_namespace());
        let encoder = command.new_compute_command_encoder();
        let mut owned = Vec::new();
        let result = self.drafter.encode_context_append(
            &session.arena,
            &session.executor,
            encoder,
            &mut owned,
            taps,
            rows,
        );
        encoder.end_encoding();
        let result = result.and_then(|()| {
            profile.submit::<Active>(
                "context_append",
                command,
                session.trace.decode("DFlash append"),
            )
        });
        if result.is_err() {
            self.valid = false;
            session.poisoned = true;
        }
        result
    }

    pub(in crate::decode_resident::flash_next) fn step(
        &mut self,
        session: &mut FlashNextSession,
        token: usize,
    ) -> Result<usize> {
        self.ready(session)?;
        let step = session.step(token, false, false)?;
        let taps = session
            .dflash_taps
            .as_ref()
            .ok_or_else(|| InferError::Metal("DFlash step taps missing".into()))?
            .buffer
            .clone();
        self.append(session, &taps, 1)?;
        Ok(step.argmax as usize)
    }

    #[cfg(all(test, feature = "devtools"))]
    pub(in crate::decode_resident::flash_next) fn verify(
        &mut self,
        session: &mut FlashNextSession,
        anchor: usize,
        proposals: &[usize],
    ) -> Result<(usize, usize)> {
        self.verify_profiled(session, anchor, proposals, &mut ())
    }

    pub(in crate::decode_resident::flash_next) fn verify_profiled(
        &mut self,
        session: &mut FlashNextSession,
        anchor: usize,
        proposals: &[usize],
        profile: &mut impl CycleProfile,
    ) -> Result<(usize, usize)> {
        self.ready(session)?;
        let inputs: Vec<_> = std::iter::once(anchor)
            .chain(proposals.iter().copied())
            .collect();
        profile.verify_rows(inputs.len());
        let rows = profile.span("verify", |profile| {
            session.verify_readback_profiled(&inputs, false, super::VerifyPhase::Decode, profile)
        })?;
        let accepted = profile.span("accept_rollback", |profile| {
            let accepted = proposals
                .iter()
                .zip(&rows)
                .take_while(|(proposal, row)| **proposal == row.argmax as usize)
                .count();
            session.accept_profiled(accepted, profile)?;
            Ok::<_, InferError>(accepted)
        })?;
        let taps = session
            .verify
            .as_ref()
            .and_then(|v| v.dflash_taps.as_ref())
            .ok_or_else(|| InferError::Metal("DFlash verification taps missing".into()))?
            .clone();
        profile.span("context_append", |profile| {
            self.append_profiled(session, &taps, accepted + 1, profile)
        })?;
        Ok((accepted, rows[accepted].argmax as usize))
    }

    #[cfg(all(test, feature = "devtools"))]
    pub(in crate::decode_resident::flash_next) fn propose(
        &mut self,
        session: &mut FlashNextSession,
        draft: &DFlashDraft,
        anchor: usize,
        count: usize,
    ) -> Result<Vec<usize>> {
        self.propose_profiled(session, draft, anchor, count, None, &mut ())
    }

    pub(in crate::decode_resident::flash_next) fn propose_profiled(
        &mut self,
        session: &mut FlashNextSession,
        draft: &DFlashDraft,
        anchor: usize,
        count: usize,
        gaps: Option<&mut [f32]>,
        profile: &mut impl CycleProfile,
    ) -> Result<Vec<usize>> {
        self.ready(session)?;
        if self.context_len() != session.position {
            return Err(InferError::Config(
                "DFlash proposal context is not aligned with target".into(),
            ));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let block = count + 1;
        if block > draft.info.block_size || anchor >= session.ckpt.config.vocab {
            return Err(InferError::Config("invalid DFlash proposal block".into()));
        }
        let selector = draft
            .selector
            .as_ref()
            .ok_or_else(|| InferError::Config("DFlash2 selector missing".into()))?;
        let mut ids = vec![draft.info.mask_token_id as u32; block];
        ids[0] = anchor as u32;
        write_u32_buffer(&self.noise_ids, &ids)?;
        let embedding = session
            .weights
            .embedding
            .as_ref()
            .ok_or_else(|| InferError::Metal("DFlash target embedding missing".into()))?;
        let command = session.queue.new_command_buffer();
        let _namespace =
            crate::metal_backend::install_scratch_namespace(session.arena.scratch_namespace());
        let head = session.draft_head.as_ref();
        // The GPU top-k overwrites winning logits. The acceptance oracle needs
        // an intact projection, including replacements below the first k.
        #[cfg(all(test, feature = "devtools"))]
        let oracle = self
            .draft_vocab
            .as_ref()
            .map(|_| {
                session.arena.scratch().lease(
                    block * session.ckpt.config.vocab,
                    crate::decode_resident::GpuElement::F32,
                )
            })
            .transpose()?;
        // Serial encoder: the scratch leases can be reused after their last
        // encoded dispatch; the command retains all buffers through completion.
        let encoder = command.new_compute_command_encoder();
        let mut owned = Vec::new();
        let result = (|| {
            session.executor.encode_embeddings_from_indices_scaled(
                encoder,
                embedding,
                &self.noise_ids,
                &self.noise,
                draft.info.hidden_size,
                block,
                1.0,
                false,
            )?;
            self.drafter.encode_block(
                &session.arena,
                &session.executor,
                encoder,
                &mut owned,
                &self.noise,
                block,
                &self.states,
            )?;
            #[cfg(all(test, feature = "devtools"))]
            if let Some(logits) = &oracle {
                session.executor.encode_matmul_weight_buffers(
                    encoder,
                    &self.states,
                    block,
                    draft.info.hidden_size,
                    &session.weights.lm_head,
                    logits.tensor().buffer(),
                    false,
                )?;
            }
            self.drafter.encode_block_candidates(
                &session.arena,
                &session.executor,
                encoder,
                &mut owned,
                &self.states,
                block,
                head.map_or(&session.weights.lm_head, |h| &h.weight),
                selector.top_k,
                &self.index,
                &self.value,
                Some(&self.projected),
            )
        })();
        encoder.end_encoding();
        if let Err(error) = result.and_then(|()| {
            profile.submit::<Active>("propose", command, session.trace.decode("DFlash propose"))
        }) {
            self.valid = false;
            session.poisoned = true;
            return Err(error);
        }
        // Only the small selector inputs cross to the CPU, as in the existing
        // resident drafter. Target taps and per-layer context K/V stay on GPU.
        let mut indices = profile.span("draft_indices_readback", |_| {
            read_u32_buffer(&self.index, count * selector.top_k)
        })?;
        // The selector's predecessor and successor codebooks use global IDs.
        if let Some(head) = head {
            for id in &mut indices {
                *id = head.global(*id).inspect_err(|_| {
                    self.valid = false;
                    session.poisoned = true;
                })?;
            }
        }
        let values = profile.span("draft_values_readback", |_| {
            read_f32_buffer(&self.value, indices.len())
        })?;
        let candidates: Vec<Vec<_>> = indices
            .chunks_exact(selector.top_k)
            .zip(values.chunks_exact(selector.top_k))
            .map(|(ids, scores)| {
                ids.iter()
                    .zip(scores)
                    .map(|(&id, &score)| (id as usize, score))
                    .collect()
            })
            .collect();
        #[cfg(all(test, feature = "devtools"))]
        let candidates = {
            let candidates = if let (Some(mask), Some(logits)) = (&self.draft_vocab, oracle) {
                let vocab = session.ckpt.config.vocab;
                read_f32_buffer(logits.tensor().buffer(), block * vocab)?
                    .chunks_exact(vocab)
                    .skip(1)
                    .map(|row| {
                        crate::qwen4_generation::draft_vocab::restricted_candidates(
                            row,
                            mask,
                            selector.top_k,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                candidates
            };
            self.candidates = candidates
                .iter()
                .map(|row| row.iter().map(|&(id, _)| id).collect())
                .collect();
            candidates
        };
        let projected = profile.span("draft_projected_readback", |_| {
            read_f32_buffer(&self.projected, block * selector.rank)
        })?;
        let proposals = selector.select_projected_with_gaps(
            &projected[selector.rank..],
            &candidates,
            anchor,
            gaps,
        )?;
        #[cfg(all(test, feature = "devtools"))]
        if let Some(head) = head.filter(|_| self.draft_vocab.is_none()) {
            head.used.set(true);
        }
        Ok(proposals)
    }
}
