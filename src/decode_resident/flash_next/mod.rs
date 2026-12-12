//! Decode résident de Flash-Next (`qwen4_exp`), un token par command buffer.
//!
//! Réutilise les primitives Metal existantes (qmv, MoE, DeltaNet, attention)
//! sans l'orchestrateur des couches Qwen : Flash-Next n'a pas d'`input_norm`
//! ni de `post_attention_norm`, mais des hyper-connections à 4 flux.

mod attention;
mod encoders;
mod hc;
mod kernels;
mod ple;
#[cfg(feature = "devtools")]
mod profile;
mod qsa_rows;
mod session;
mod speculative;
mod weights;

#[cfg(test)]
mod tests;

use metal::{ComputeCommandEncoderRef, MTLSize};

/// Passe une petite valeur constante (`set_bytes`) au kernel.
fn set_value<T>(encoder: &ComputeCommandEncoderRef, index: u64, value: &T) {
    encoder.set_bytes(
        index,
        std::mem::size_of::<T>() as u64,
        (value as *const T).cast(),
    );
}

/// Dispatch 1D d'un thread par élément, threadgroups de 256.
fn dispatch_1d(encoder: &ComputeCommandEncoderRef, n: usize) {
    crate::metal_backend::profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(n.div_ceil(256) as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
}

/// Dispatch de `groups` threadgroups de `width` threads (normes, réductions par flux).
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
    session.prefill(prefix)?;
    let prefill = started.elapsed();
    let started = std::time::Instant::now();
    let mut input = last;
    let mut tokens = Vec::with_capacity(count);
    let mut first_step = None;
    for _ in 0..count {
        input = session.step(input, false, false)?.argmax as usize;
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
    })
}
