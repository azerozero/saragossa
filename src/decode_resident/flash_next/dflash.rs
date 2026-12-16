//! Opt-in DFlash2 with eight-row target verification and a sequential oracle.

use std::path::Path;
use std::time::{Duration, Instant};

use super::cycle_profile::{CycleProfile, DFlashProfiler};
use super::session::dflash::ResidentDraft;
use super::session::{FlashNextSession, StepOutput};
use super::Qwen4GreedyRun;
use crate::devtools::dflash::{
    load_dflash_draft_for_target, load_dflash_draft_weights_with_runtime, DFlashDraft, DFlashTarget,
};
use crate::qwen4_exp::Qwen4ExpReference;
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::{ForwardRuntime, InferError, Result, Tensor};

#[cfg(test)]
mod tests;

pub(super) const TARGET_TAPS: [usize; 5] = [19, 23, 27, 31, 35];

/// Proposal counters; the initial target prediction is outside the cycles.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Qwen4DFlashStats {
    pub cycles: usize,
    pub proposed: usize,
    pub accepted: usize,
}

impl Qwen4DFlashStats {
    /// Mean committed inputs per cycle (anchor plus accepted proposals).
    /// This is acceptance length, not a wall-clock speedup.
    #[must_use]
    pub fn acceptance_length(&self) -> f64 {
        if self.cycles == 0 {
            0.0
        } else {
            1.0 + self.accepted as f64 / self.cycles as f64
        }
    }
}

#[cfg(test)]
fn load_draft(target: &Qwen4ExpCheckpoint, directory: &Path) -> Result<DFlashDraft> {
    load_draft_with_runtime(target, directory, ForwardRuntime::cpu())
}

pub(super) fn load_draft_with_runtime(
    target: &Qwen4ExpCheckpoint,
    directory: &Path,
    runtime: ForwardRuntime<'_>,
) -> Result<DFlashDraft> {
    let c = &target.config;
    let descriptor = DFlashTarget {
        hidden_size: c.hidden,
        num_hidden_layers: c.layer_kinds.len(),
        vocab_size: c.vocab,
    };
    let info = load_dflash_draft_for_target(descriptor, directory)?;
    if info.hidden_size != 2048
        || info.vocab_size != 248_320
        || info.mask_token_id != 248_077
        || info.block_size != 8
        || info.target_layer_ids != TARGET_TAPS
        || info.conv_kernel_size == 0
    {
        return Err(InferError::Config(
            "Qwen4 DFlash requires the 2048-wide DFlash2 checkpoint with block 8, \
             vocab 248320, mask 248077 and taps [19,23,27,31,35]"
                .into(),
        ));
    }
    crate::qwen4_exp::dflash_capture_layers(&info.target_layer_ids, c.layer_kinds.len())?;
    let bytes = std::fs::metadata(&info.weight_path)
        .map_err(|source| InferError::Io {
            path: info.weight_path.clone(),
            source,
        })?
        .len();
    // Covers weights, optional expanded CPU codebooks and one temporary tensor.
    // Resident BF16 matrices load directly into their final shared buffers.
    crate::memory_guard::process_memory_guard()
        .check_allocation(bytes.saturating_mul(4))
        .map_err(InferError::MemoryGuard)?;
    load_dflash_draft_weights_with_runtime(descriptor, directory, None, runtime)
}

/// Fixed-count greedy output, including EOS, as in [`super::greedy_qwen4_ids`].
/// The diagnostic oracle retains sequential prompt replay and target checks.
///
/// # Errors
/// Rejects incompatible drafts, invalid prompts/capacity and target or drafter failures.
pub fn dflash_qwen4_ids(
    mut checkpoint: Qwen4ExpCheckpoint,
    prompt: &[usize],
    count: usize,
    draft_dir: impl AsRef<Path>,
) -> Result<(Qwen4GreedyRun, Qwen4DFlashStats)> {
    if prompt.is_empty() || prompt.iter().any(|&id| id >= checkpoint.config.vocab) {
        return Err(InferError::Config("invalid Qwen4 prompt".into()));
    }
    let capacity = (prompt.len() - 1)
        .checked_add(count)
        .ok_or_else(|| InferError::Config("Qwen4 capacity too large".into()))?;
    let started = Instant::now();
    let _prefetch = checkpoint.prefetch_ngrams();
    checkpoint.config.mtp_layers = 0;
    let mut session = FlashNextSession::open(
        checkpoint,
        capacity.max(1),
        Some(crate::memory_guard::process_memory_guard()),
    )?;
    let draft = session.load_dflash_draft(
        draft_dir.as_ref(),
        crate::runtime_flags::qwen4_dflash_oracle(),
    )?;
    let load = started.elapsed();
    let (mut run, stats) = generate(&mut session, &draft, prompt, count)?;
    run.load += load;
    Ok((run, stats))
}

fn append_context(draft: &DFlashDraft, taps: &Tensor, context: &mut Vec<f32>) -> Result<()> {
    let projected = draft.project_target_hidden(taps, ForwardRuntime::cpu())?;
    context.extend_from_slice(projected.data());
    Ok(())
}

fn commit(
    session: &mut FlashNextSession,
    draft: &DFlashDraft,
    input: usize,
    context: &mut Vec<f32>,
) -> Result<usize> {
    let StepOutput {
        argmax,
        dflash_taps,
        ..
    } = session.step(input, false, false)?;
    let taps = dflash_taps.ok_or_else(|| InferError::Metal("DFlash target taps missing".into()))?;
    append_context(draft, &taps, context)?;
    Ok(argmax as usize)
}

struct CpuProposal {
    tokens: Vec<usize>,
    #[cfg(test)]
    candidates: Vec<Vec<usize>>,
}

fn propose(
    target: &Qwen4ExpCheckpoint,
    draft: &DFlashDraft,
    context: &[f32],
    anchor: usize,
    count: usize,
) -> Result<CpuProposal> {
    if count == 0 {
        return Ok(CpuProposal {
            tokens: Vec::new(),
            #[cfg(test)]
            candidates: Vec::new(),
        });
    }
    let hidden = draft.info.hidden_size;
    let context = Tensor::from_vec(vec![context.len() / hidden, hidden], context.to_vec())?;
    let mut noise = vec![draft.info.mask_token_id; count + 1];
    noise[0] = anchor;
    let embedding = Qwen4ExpReference::embed_checkpoint_rows(target, &noise)?;
    let states = draft.forward_projected_context(&embedding, &context, ForwardRuntime::cpu())?;
    // Row zero is the confirmed anchor; mask rows predict proposals at their own positions.
    let proposals = Tensor::from_vec(vec![count, hidden], states.data()[hidden..].to_vec())?;
    let logits = Qwen4ExpReference::checkpoint_logits(target, &proposals)?;
    let selector = draft
        .selector
        .as_ref()
        .ok_or_else(|| InferError::Config("Qwen4 DFlash2 selector missing".into()))?;
    let candidates: Vec<_> = logits
        .data()
        .chunks_exact(target.config.vocab)
        .map(|row| selector.top_candidates(row))
        .collect();
    Ok(CpuProposal {
        tokens: selector.select(&proposals, &candidates, anchor, ForwardRuntime::cpu())?,
        #[cfg(test)]
        candidates: candidates
            .iter()
            .map(|row| row.iter().map(|&(id, _)| id).collect())
            .collect(),
    })
}

/// The stage-1 oracle never consumes a rejected proposal.
fn check_sequential(
    session: &mut FlashNextSession,
    draft: &DFlashDraft,
    context: &mut Vec<f32>,
    anchor: usize,
    proposals: &[usize],
) -> Result<(usize, usize)> {
    let mut next = commit(session, draft, anchor, context)?;
    let mut accepted = 0;
    for &proposal in proposals {
        if proposal != next {
            break;
        }
        next = commit(session, draft, proposal, context)?;
        accepted += 1;
    }
    Ok((accepted, next))
}

/// Stage-2 CPU consumer oracle for the accepted captures.
#[cfg(test)]
fn check_batched(
    session: &mut FlashNextSession,
    draft: &DFlashDraft,
    context: &mut Vec<f32>,
    anchor: usize,
    proposals: &[usize],
) -> Result<(usize, usize)> {
    let inputs: Vec<_> = std::iter::once(anchor)
        .chain(proposals.iter().copied())
        .collect();
    let rows = session.verify(&inputs)?;
    let accepted = proposals
        .iter()
        .zip(&rows)
        .take_while(|(proposal, row)| **proposal == row.argmax as usize)
        .count();
    session.accept(accepted)?;
    for row in &rows[..=accepted] {
        let taps = row
            .dflash_taps
            .as_ref()
            .ok_or_else(|| InferError::Metal("DFlash verification taps missing".into()))?;
        append_context(draft, taps, context)?;
    }
    Ok((accepted, rows[accepted].argmax as usize))
}

fn generate(
    session: &mut FlashNextSession,
    draft: &DFlashDraft,
    prompt: &[usize],
    count: usize,
) -> Result<(Qwen4GreedyRun, Qwen4DFlashStats)> {
    generate_with_oracle(
        session,
        draft,
        prompt,
        count,
        crate::runtime_flags::qwen4_dflash_oracle(),
    )
}

fn generate_with_oracle(
    session: &mut FlashNextSession,
    draft: &DFlashDraft,
    prompt: &[usize],
    count: usize,
    oracle: bool,
) -> Result<(Qwen4GreedyRun, Qwen4DFlashStats)> {
    if super::profile::profile_requested() && !oracle {
        generate_profiled(
            session,
            draft,
            prompt,
            count,
            oracle,
            &mut DFlashProfiler::default(),
        )
    } else {
        generate_profiled(session, draft, prompt, count, oracle, &mut ())
    }
}

fn generate_profiled(
    session: &mut FlashNextSession,
    draft: &DFlashDraft,
    prompt: &[usize],
    count: usize,
    oracle: bool,
    profile: &mut impl CycleProfile,
) -> Result<(Qwen4GreedyRun, Qwen4DFlashStats)> {
    let (&last, prefix) = prompt
        .split_last()
        .ok_or_else(|| InferError::Config("empty Qwen4 prompt".into()))?;
    if prompt
        .iter()
        .any(|&id| id >= session.draft_target().config.vocab)
        || prefix
            .len()
            .checked_add(count)
            .is_none_or(|n| n > session.capacity())
    {
        return Err(InferError::Config(
            "invalid DFlash prompt or capacity".into(),
        ));
    }
    let setup = Instant::now();
    session.reset()?;
    session.enable_dflash_taps(&draft.info.target_layer_ids)?;
    session.set_dflash_readback(oracle)?;
    let mut resident = if oracle || count == 0 {
        None
    } else {
        Some(ResidentDraft::new(session, draft)?)
    };
    let mut stats = Qwen4DFlashStats::default();
    let mut run = Qwen4GreedyRun {
        tokens: Vec::with_capacity(count),
        load: setup.elapsed(),
        prefill: Duration::ZERO,
        first_step: Duration::ZERO,
        decode: Duration::ZERO,
        device_bytes: session.device_allocated_bytes(),
        tokens_per_cycle: Some(0.0),
    };
    if count == 0 {
        profile.report();
        return Ok((run, stats));
    }
    let started = Instant::now();
    let mut context = Vec::new();
    let width = session.dflash_tap_width()?;
    session.prefill_dflash_with(prefix, oracle, &mut |session, rows, buffer| {
        if let Some(resident) = resident.as_mut() {
            resident.append(session, buffer, rows)
        } else {
            let taps = Tensor::from_vec(
                vec![rows, width],
                crate::metal_backend::read_f32_buffer(buffer, rows * width)?,
            )?;
            append_context(draft, &taps, &mut context)
        }
    })?;
    run.prefill = started.elapsed();
    let started = Instant::now();
    let mut anchor = if let Some(resident) = resident.as_mut() {
        resident.step(session, last)?
    } else {
        commit(session, draft, last, &mut context)?
    };
    run.tokens.push(anchor);
    run.first_step = started.elapsed();
    while run.tokens.len() < count {
        // Reserve the bonus/replacement prediction; it becomes the next unconsumed anchor.
        let limit = (count - run.tokens.len() - 1).min(draft.info.block_size - 1);
        profile.cycle(limit + 1, |profile| {
            let proposals = profile.span("propose", |profile| {
                if let Some(resident) = resident.as_mut() {
                    resident.propose_profiled(session, draft, anchor, limit, profile)
                } else {
                    propose(session.draft_target(), draft, &context, anchor, limit)
                        .map(|proposal| proposal.tokens)
                }
            })?;
            stats.cycles += 1;
            stats.proposed += proposals.len();
            let (accepted, next) = if let Some(resident) = resident.as_mut() {
                resident.verify_profiled(session, anchor, &proposals, profile)?
            } else {
                check_sequential(session, draft, &mut context, anchor, &proposals)?
            };
            stats.accepted += accepted;
            run.tokens.extend_from_slice(&proposals[..accepted]);
            run.tokens.push(next);
            anchor = next;
            Ok::<_, InferError>(())
        })?;
    }
    run.decode = started.elapsed();
    run.device_bytes = session.device_allocated_bytes();
    run.tokens_per_cycle = Some(stats.acceptance_length());
    profile.report();
    Ok((run, stats))
}
