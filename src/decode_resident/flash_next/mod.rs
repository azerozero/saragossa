//! Resident decode of Flash-Next (`qwen4_exp`), one token per command buffer.
//!
//! Reuses the existing Metal primitives (qmv, MoE, DeltaNet, attention)
//! without the Qwen layer orchestrator: Flash-Next has no `input_norm`
//! or `post_attention_norm`, but has 4-stream hyper-connections.

mod accelerations;
mod attention;
mod cycle_profile;
mod dflash;
mod draft_head;
mod encoders;
mod generation;
mod hc;
mod hc_boundary;
mod index_topk;
mod kernels;
mod ple;
mod prefill_kernels;
mod prefill_profile;
#[cfg(feature = "devtools")]
mod profile;
#[cfg(all(test, feature = "devtools"))]
mod profile_long;
mod qsa_rows;
mod session;
mod speculative;
mod weights;

#[cfg(test)]
mod tests;

use metal::{ComputeCommandEncoderRef, MTLSize};

#[cfg(feature = "devtools")]
pub use dflash::{dflash_qwen4_ids, Qwen4DFlashStats};
pub use generation::FlashNextGenerator;

/// Passes a small constant value (`set_bytes`) to the kernel.
fn set_value<T>(encoder: &ComputeCommandEncoderRef, index: u64, value: &T) {
    encoder.set_bytes(
        index,
        std::mem::size_of::<T>() as u64,
        (value as *const T).cast(),
    );
}

/// 1D dispatch of one thread per element, threadgroups of 256.
fn dispatch_1d(encoder: &ComputeCommandEncoderRef, n: usize) {
    crate::metal_backend::profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(n.div_ceil(256) as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
}

/// Dispatch of `groups` threadgroups of `width` threads (norms, per-stream reductions).
fn dispatch_groups(encoder: &ComputeCommandEncoderRef, groups: usize, width: u64) {
    crate::metal_backend::profile_dispatch();
    encoder.dispatch_thread_groups(MTLSize::new(groups as u64, 1, 1), MTLSize::new(width, 1, 1));
}

/// Result of [`greedy_qwen4_ids`]: generated ids and phase timings.
#[derive(Debug, Clone)]
pub struct Qwen4GreedyRun {
    /// Generated ids, `count` of them, including after EOS.
    pub tokens: Vec<usize>,
    /// Weight loading and session allocation.
    pub load: std::time::Duration,
    /// Prompt processing up to (excluding) the last prompt token.
    pub prefill: std::time::Duration,
    /// First greedy step until its id is on the host (TTFT = prefill + first step).
    pub first_step: std::time::Duration,
    /// The `count` greedy steps, the first one consuming the last prompt token.
    pub decode: std::time::Duration,
    /// Metal device memory allocated at the end of the run, in bytes.
    pub device_bytes: u64,
    /// Mean emitted tokens per completed speculative cycle (`1 + accepted
    /// drafts`), excluding the final unconsumed token. `None` for AR.
    pub tokens_per_cycle: Option<f64>,
}

/// Generates a fixed number of ids by argmax on the Metal trunk, without
/// loading the MTP weights. The prompt is already tokenized for MLX comparison.
///
/// # Errors
///
/// Returns an error if the capacity, an id or the weights are incompatible, or
/// if the memory guard or Metal fails.
pub fn greedy_qwen4_ids(
    mut checkpoint: crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint,
    prompt: &[usize],
    count: usize,
) -> crate::Result<Qwen4GreedyRun> {
    let (&last, prefix) = prompt
        .split_last()
        .ok_or_else(|| crate::InferError::Config("empty Qwen4 prompt".into()))?;
    if prompt.iter().any(|&id| id >= checkpoint.config.vocab) {
        return Err(crate::InferError::Config(
            "Qwen4 token outside the vocabulary".into(),
        ));
    }
    let capacity = prefix
        .len()
        .checked_add(count)
        .ok_or_else(|| crate::InferError::Config("Qwen4 capacity too large".into()))?;
    let started = std::time::Instant::now();
    // Warms the n-gram pages in the background while the trunk loads; held
    // for the whole run, dropped early (reads stop) if the load fails.
    let _prefetch = checkpoint.prefetch_ngrams();
    // The checkpoint inventory is already validated. This path only allocates the trunk.
    checkpoint.config.mtp_layers = 0;
    let mut session = session::FlashNextSession::open(
        checkpoint,
        capacity.max(1),
        Some(crate::memory_guard::process_memory_guard()),
    )?;
    let load = started.elapsed();
    let started = std::time::Instant::now();
    session
        .trace
        .request(prompt, &crate::qwen4_generation::GenerationMode::Greedy);
    session.prefill(prefix)?;
    let prefill = started.elapsed();
    let started = std::time::Instant::now();
    let mut input = last;
    let mut tokens = Vec::with_capacity(count);
    let mut first_step = None;
    let mut steps = session.ar_steps(false, false, true);
    for index in 0..count {
        input = steps.step(input, index + 1 < count)?.argmax as usize;
        tokens.push(input);
        first_step.get_or_insert_with(|| started.elapsed());
    }
    Ok(Qwen4GreedyRun {
        tokens,
        load,
        prefill,
        first_step: first_step.unwrap_or_default(),
        decode: started.elapsed(),
        device_bytes: session.device_allocated_bytes(),
        tokens_per_cycle: None,
    })
}

/// Generates fixed-count greedy ids at MTP depth 0 to 7. Depth zero uses
/// AR unless `SARAGOSSA_QWEN4_SUFFIX=only` selects trunk-only speculation.
/// With `hybrid`, depth controls MTP fallback, not the suffix chain length.
///
/// # Errors
///
/// Returns an error for an empty prompt, invalid depth, capacity or token,
/// missing MTP weights, or a memory guard or Metal failure.
pub fn speculative_qwen4_ids(
    mut checkpoint: crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint,
    prompt: &[usize],
    count: usize,
    depth: usize,
) -> crate::Result<Qwen4GreedyRun> {
    if depth >= session::VERIFY_ROWS {
        return Err(crate::InferError::Config(format!(
            "Qwen4 MTP depth {depth} exceeds {}",
            session::VERIFY_ROWS - 1
        )));
    }
    let mode = crate::qwen4_generation::greedy_mode(crate::runtime_flags::env_var, depth)?;
    if mode == crate::qwen4_generation::GenerationMode::Greedy {
        let mut run = greedy_qwen4_ids(checkpoint, prompt, count)?;
        run.tokens_per_cycle = Some(if count == 0 { 0.0 } else { 1.0 });
        return Ok(run);
    }
    if prompt.is_empty() || prompt.iter().any(|&id| id >= checkpoint.config.vocab) {
        return Err(crate::InferError::Config("invalid Qwen4 prompt".into()));
    }
    let capacity = (prompt.len() - 1)
        .checked_add(count)
        .ok_or_else(|| crate::InferError::Config("Qwen4 capacity too large".into()))?;
    let started = std::time::Instant::now();
    let _prefetch = checkpoint.prefetch_ngrams();
    if mode.mtp_depth() == 0 {
        checkpoint.config.mtp_layers = 0;
    }
    let mut session = session::FlashNextSession::open(
        checkpoint,
        capacity.max(1),
        Some(crate::memory_guard::process_memory_guard()),
    )?;
    let load = started.elapsed();
    session.trace.request(prompt, &mode);
    let generation = speculative::generate_speculative(
        &mut session,
        prompt,
        count,
        mode.mtp_depth(),
        &[],
        &speculative::SpecOptions::for_mode(&mode)?,
    )?;
    let tokens_per_cycle = if generation.accepted.is_empty() {
        0.0
    } else {
        generation.accepted.iter().map(|k| k + 1).sum::<usize>() as f64
            / generation.accepted.len() as f64
    };
    Ok(Qwen4GreedyRun {
        tokens: generation.tokens,
        load,
        prefill: generation.prefill,
        first_step: generation.first_step,
        decode: generation.decode,
        device_bytes: session.device_allocated_bytes(),
        tokens_per_cycle: Some(tokens_per_cycle),
    })
}
