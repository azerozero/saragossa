//! Opt-in DFlash2 with fixed or adaptive target verification and a sequential oracle.

use std::path::Path;
use std::time::{Duration, Instant};

use super::cycle_profile::CycleProfile;
#[cfg(feature = "devtools")]
use super::cycle_profile::DFlashProfiler;
use super::session::dflash::ResidentDraft;
use super::session::{FlashNextSession, StepOutput};
use super::Qwen4GreedyRun;
use crate::dflash::{
    load_dflash_draft_for_target, load_dflash_draft_weights_with_runtime, DFlashDraft,
    DFlashDraftInfo, DFlashTarget,
};
use crate::qwen4_exp::Qwen4ExpReference;
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::runtime_flags::{self, QWEN4_DFLASH_WIDTH_ENV};
use crate::{ForwardRuntime, InferError, Result, Tensor};

mod calibration;
#[cfg(all(test, feature = "devtools"))]
mod tests;
mod width;

use calibration::Calibration;
use width::{Width, FULL_ROWS};

pub(super) const TARGET_TAPS: [usize; 5] = [19, 23, 27, 31, 35];

#[derive(Default)]
struct Options {
    oracle: bool,
    width: Width,
    calibration: Option<Calibration>,
}

pub(super) fn trace_width() -> &'static str {
    match Width::parse(runtime_flags::env_var(QWEN4_DFLASH_WIDTH_ENV).as_deref()) {
        Some(Width::Four) => "4",
        Some(Width::Eight) => "8",
        Some(Width::Adaptive) => "adaptive",
        Some(Width::LegacyAdaptive) => "legacy adaptive",
        None => "invalid",
    }
}

impl Options {
    fn from_env(oracle: bool) -> Result<Self> {
        let value = runtime_flags::env_var(QWEN4_DFLASH_WIDTH_ENV);
        let width = Width::parse(value.as_deref()).ok_or_else(|| {
            InferError::Config(format!("{QWEN4_DFLASH_WIDTH_ENV} must be 8, 4 or adaptive"))
        })?;
        Ok(Self {
            oracle,
            width,
            calibration: runtime_flags::qwen4_dflash_calib_path()
                .map(Calibration::open)
                .transpose()?,
        })
    }
}

/// Proposal counters; the initial target prediction is outside the cycles.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Qwen4DFlashStats {
    pub cycles: usize,
    /// Proposals offered to the target, excluding any suffix skipped by the policy.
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

#[cfg(all(test, feature = "devtools"))]
fn load_draft(target: &Qwen4ExpCheckpoint, directory: &Path) -> Result<DFlashDraft> {
    load_draft_with_runtime(target, directory, ForwardRuntime::cpu())
}

fn draft_info(
    target: &Qwen4ExpCheckpoint,
    directory: &Path,
) -> Result<(DFlashTarget, DFlashDraftInfo, u64)> {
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
        || info.block_size != FULL_ROWS
        || info.target_layer_ids != TARGET_TAPS
        || info.conv_kernel_size == 0
        || info.selector_top_k > info.vocab_size
        || info.num_hidden_layers > info.tensor_count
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
    Ok((descriptor, info, bytes))
}

/// Include the target embedding, verification arena, captures, draft weights
/// and all context/scratch sizes in admission before uploading the trunk.
pub(super) fn additional_bytes(
    target: &Qwen4ExpCheckpoint,
    directory: &Path,
    capacity: usize,
) -> Result<u64> {
    let (_, info, bytes) = draft_info(target, directory)?;
    let keys = crate::catalog::read_safetensors_keys(&info.weight_path)?;
    for key in crate::dflash::dflash_required_keys(&info) {
        if !keys.contains(&key) {
            return Err(InferError::MissingWeight(format!("Qwen4 DFlash {key}")));
        }
    }
    let resident = super::session::dflash::resident_bytes(&info, capacity + info.block_size)?;
    let embedding = super::weights::embedding_stage(target);
    // The target load plan may already charge the gather table.
    let extra_embedding = if super::weights::load_seed_embedding(target) {
        0
    } else {
        embedding.resident
    };
    let mut config = target.config.clone();
    // With no MTP head the same eight-row verifier is allocated on demand.
    config.mtp_layers = 1;
    let state = super::session::session_state_bytes(&config, capacity);
    let taps = (super::session::VERIFY_ROWS + 1) * TARGET_TAPS.len() * config.hidden * 4;
    Ok(state
        .saturating_add(taps as u64)
        .saturating_add(extra_embedding)
        .saturating_add(embedding.transient)
        .saturating_add(bytes.saturating_mul(4))
        .saturating_add(resident))
}

pub(super) fn load_draft_with_runtime(
    target: &Qwen4ExpCheckpoint,
    directory: &Path,
    runtime: ForwardRuntime<'_>,
) -> Result<DFlashDraft> {
    let (descriptor, _, bytes) = draft_info(target, directory)?;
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
#[cfg(feature = "devtools")]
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
    // Each tap captures the following layer. Reject a short trunk before upload.
    crate::qwen4_exp::dflash_capture_layers(&TARGET_TAPS, checkpoint.config.layer_kinds.len())?;
    let options = Options::from_env(runtime_flags::qwen4_dflash_oracle())?;
    let started = Instant::now();
    let _prefetch = checkpoint.prefetch_ngrams();
    checkpoint.config.mtp_layers = 0;
    let mut session = FlashNextSession::open(
        checkpoint,
        capacity.max(1),
        Some(crate::memory_guard::process_memory_guard()),
    )?;
    let draft = session.load_dflash_draft(draft_dir.as_ref(), options.oracle)?;
    let load = started.elapsed();
    let (mut run, stats) = generate(&mut session, &draft, prompt, count, options)?;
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
    #[cfg(all(test, feature = "devtools"))]
    candidates: Vec<Vec<usize>>,
}

fn propose(
    target: &Qwen4ExpCheckpoint,
    draft: &DFlashDraft,
    context: &[f32],
    anchor: usize,
    count: usize,
    gaps: Option<&mut [f32]>,
) -> Result<CpuProposal> {
    if count == 0 {
        return Ok(CpuProposal {
            tokens: Vec::new(),
            #[cfg(all(test, feature = "devtools"))]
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
        tokens: selector.select_with_gaps(
            &proposals,
            &candidates,
            anchor,
            ForwardRuntime::cpu(),
            gaps,
        )?,
        #[cfg(all(test, feature = "devtools"))]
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
#[cfg(all(test, feature = "devtools"))]
fn check_batched(
    session: &mut FlashNextSession,
    draft: &DFlashDraft,
    context: &mut Vec<f32>,
    anchor: usize,
    proposals: &[usize],
    oracle: &[StepOutput],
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
    let same_bits = |a: &[f32], b: &[f32]| {
        a.iter()
            .map(|x| x.to_bits())
            .eq(b.iter().map(|x| x.to_bits()))
    };
    for (index, row) in rows[..=accepted].iter().enumerate() {
        let taps = row
            .dflash_taps
            .as_ref()
            .ok_or_else(|| InferError::Metal("DFlash verification taps missing".into()))?;
        let step = &oracle[index];
        let expected = step.dflash_taps.as_ref().expect("invariant: enabled taps");
        let residual = step
            .layers
            .as_ref()
            .and_then(|layers| layers.last())
            .expect("invariant: requested residuals");
        assert_eq!(row.argmax, step.argmax, "committed argmax at {index}");
        assert!(
            same_bits(taps.data(), expected.data()),
            "committed taps at {index}"
        );
        assert!(
            same_bits(&row.residual, residual),
            "committed residual at {index}"
        );
        append_context(draft, taps, context)?;
    }
    Ok((accepted, rows[accepted].argmax as usize))
}

#[cfg(feature = "devtools")]
fn generate(
    session: &mut FlashNextSession,
    draft: &DFlashDraft,
    prompt: &[usize],
    count: usize,
    options: Options,
) -> Result<(Qwen4GreedyRun, Qwen4DFlashStats)> {
    let oracle = options.oracle;
    let setup = Instant::now();
    session.reset()?;
    session.enable_dflash_taps(&draft.info.target_layer_ids)?;
    session.set_dflash_readback(oracle)?;
    let mut resident = if oracle || count == 0 {
        None
    } else {
        Some(ResidentDraft::new(session, draft)?)
    };
    let load = setup.elapsed();
    let (mut run, stats) = if super::profile::profile_requested() && !oracle {
        generate_profiled(
            session,
            draft,
            prompt,
            count,
            resident.as_mut(),
            options,
            &mut DFlashProfiler::default(),
            |_| true,
        )?
    } else {
        generate_profiled(
            session,
            draft,
            prompt,
            count,
            resident.as_mut(),
            options,
            &mut (),
            |_| true,
        )?
    };
    run.load += load;
    Ok((run, stats))
}

/// Streaming reuses the resident draft across requests. The sequential
/// oracle is only available to the diagnostic entry point.
pub(super) fn generate_streaming(
    session: &mut FlashNextSession,
    draft: &DFlashDraft,
    resident: &mut ResidentDraft,
    prompt: &[usize],
    count: usize,
    on_token: impl FnMut(usize) -> bool,
) -> Result<(Qwen4GreedyRun, Qwen4DFlashStats)> {
    generate_profiled(
        session,
        draft,
        prompt,
        count,
        Some(resident),
        Options::from_env(false)?,
        &mut (),
        on_token,
    )
}

/// The caller resets both histories before entering this loop.
#[expect(
    clippy::too_many_arguments,
    reason = "separate resident state, per-request options, profiler and token sink"
)]
fn generate_profiled(
    session: &mut FlashNextSession,
    draft: &DFlashDraft,
    prompt: &[usize],
    count: usize,
    mut resident: Option<&mut ResidentDraft>,
    options: Options,
    profile: &mut impl CycleProfile,
    mut on_token: impl FnMut(usize) -> bool,
) -> Result<(Qwen4GreedyRun, Qwen4DFlashStats)> {
    let Options {
        oracle,
        width: policy,
        mut calibration,
    } = options;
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
    session.trace.request_mode(prompt, 0, "dflash");
    let mut stats = Qwen4DFlashStats::default();
    let mut run = Qwen4GreedyRun {
        tokens: Vec::with_capacity(count),
        load: Duration::ZERO,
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
    let collect_gaps =
        matches!(policy, Width::Adaptive | Width::LegacyAdaptive) || calibration.is_some();
    let mut keep_going = on_token(anchor);
    while keep_going && run.tokens.len() < count {
        let limit = policy.draft_count(count - run.tokens.len());
        let mut gaps = [0.0; FULL_ROWS - 1];
        let gaps = &mut gaps[..limit];
        let (width, accepted) = profile.cycle(|profile| {
            let drafted = profile.span("propose", |profile| {
                let margins = collect_gaps.then_some(&mut *gaps);
                if let Some(resident) = resident.as_mut() {
                    resident.propose_profiled(session, draft, anchor, limit, margins, profile)
                } else {
                    propose(
                        session.draft_target(),
                        draft,
                        &context,
                        anchor,
                        limit,
                        margins,
                    )
                    .map(|proposal| proposal.tokens)
                }
            })?;
            let proposals = policy.prefix(&drafted, gaps);
            let (accepted, next) = if let Some(resident) = resident.as_mut() {
                resident.verify_profiled(session, anchor, proposals, profile)?
            } else {
                check_sequential(session, draft, &mut context, anchor, proposals)?
            };
            // The target has committed this prefix. A stop inside it must
            // suppress the remaining accepted IDs and the bonus prediction.
            for &token in proposals[..accepted].iter().chain(std::iter::once(&next)) {
                run.tokens.push(token);
                if !on_token(token) {
                    keep_going = false;
                    break;
                }
            }
            anchor = next;
            Ok::<_, InferError>((proposals.len() + 1, accepted))
        })?;
        stats.cycles += 1;
        stats.proposed += width - 1;
        stats.accepted += accepted;
        if let Some(trace) = calibration.as_mut() {
            trace.record(stats.cycles, gaps, width, accepted)?;
        }
    }
    run.decode = started.elapsed();
    run.device_bytes = session.device_allocated_bytes();
    run.tokens_per_cycle = Some(stats.acceptance_length());
    profile.report();
    Ok((run, stats))
}
