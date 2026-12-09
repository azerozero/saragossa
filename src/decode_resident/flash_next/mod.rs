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

/// Génère un nombre fixe d'identifiants par argmax sur le tronc Metal, sans
/// charger les poids MTP. Le prompt est déjà tokenisé pour la comparaison MLX.
///
/// # Errors
///
/// Renvoie une erreur si la capacité, un identifiant ou les poids sont
/// incompatibles, ou en cas d'échec de la garde mémoire ou de Metal.
pub fn greedy_qwen4_ids(
    mut checkpoint: crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint,
    prompt: &[usize],
    count: usize,
) -> crate::Result<Vec<usize>> {
    let (&last, prefix) = prompt
        .split_last()
        .ok_or_else(|| crate::InferError::Config("prompt Qwen4 vide".into()))?;
    if prompt.iter().any(|&id| id >= checkpoint.config.vocab) {
        return Err(crate::InferError::Config(
            "token Qwen4 hors vocabulaire".into(),
        ));
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let capacity = prefix
        .len()
        .checked_add(count)
        .ok_or_else(|| crate::InferError::Config("capacité Qwen4 trop grande".into()))?;
    // L'inventaire du checkpoint est déjà validé. Ce parcours n'alloue que le tronc.
    checkpoint.config.mtp_layers = 0;
    let mut session = session::FlashNextSession::open(
        checkpoint,
        capacity,
        Some(crate::memory_guard::process_memory_guard()),
    )?;
    for &id in prefix {
        session.replay(id)?;
    }
    let mut input = last;
    let mut output = Vec::with_capacity(count);
    for _ in 0..count {
        input = session.step(input, false, false)?.argmax as usize;
        output.push(input);
    }
    Ok(output)
}
