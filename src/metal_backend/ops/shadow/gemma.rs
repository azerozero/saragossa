//! Test-only Gemma replay. Read routed weights after per-expert scaling.
use super::*;
use crate::{runtime_flags as flags, InferError};
use sha2::{Digest, Sha256};

/// Exercise each plan in isolation before checking their composition.
pub(crate) fn switch_cases() -> [flags::GemmaOps; 5] {
    [
        [false; 3],
        [true, false, false],
        [false, true, false],
        [false, false, true],
        [true; 3],
    ]
    .map(|[linear, norm, window]| flags::GemmaOps {
        linear,
        norm,
        window,
    })
}

pub(crate) fn routes(
    ex: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    ids: &BufferRef,
    scores: &BufferRef,
    slots: usize,
) -> Result<()> {
    super::save_mode(
        ex,
        encoder,
        &[("ids", ids, slots), ("scores", scores, slots)],
        !super::active(),
    )
}

pub(crate) fn policy() -> Result<()> {
    // CI shares one test binary. Install a process-wide preset only in
    // isolated replays, before creating the first executor.
    let Some(name) = flags::env_var_exact("OPS8_PROFILE") else {
        return Ok(());
    };
    let preset = match name.as_str() {
        "default" => None,
        "exact" => Some("exact"),
        _ => return Err(InferError::Config("invalid Gemma witness profile".into())),
    };
    let resolved =
        flags::Resolved::resolve(preset, &[]).map_err(|e| InferError::Config(e.to_string()))?;
    if !resolved.install() {
        return Err(InferError::Config("Gemma profile already installed".into()));
    }
    let math = u8::from(flags::metal_flags::metal_fast_math_enabled());
    eprintln!("ops8-policy {name} math={math}\n{}", resolved.report());
    Ok(())
}

pub(crate) fn digest<T: bytemuck::Pod>(name: &str, values: &[T]) {
    assert!(!values.is_empty(), "{name}");
    eprintln!(
        "ops8-bit {name} {} {}",
        values.len(),
        crate::hex(Sha256::digest(bytemuck::cast_slice(values)))
    );
}

pub(crate) fn dispatches<T>(run: impl FnOnce() -> Result<T>) -> Result<(T, Vec<String>)> {
    let mut output = None;
    let paths = crate::metal_backend::capture_dispatch_paths(|| {
        output = Some(run()?);
        Ok(())
    })?;
    assert!(!paths.is_empty(), "no Metal dispatch recorded");
    Ok((
        output.ok_or_else(|| InferError::Metal("missing replay output".into()))?,
        paths,
    ))
}
