//! Support for the metal-rs parity "golden" fixtures against a frozen reference.
//!
//! The cross-engine STT/TTS/clone oracles compare metal-rs to a **frozen
//! reference** stored in `tests/golden/` (vectors/codes/transcriptions captured
//! from the old mlx-rs reference). The `golden_*` tests run **without
//! mlx-rs**: the live comparison against mlx-rs was removed.
//!
//! Format: `<name>.bin` (raw little-endian bytes) + `<name>.json` (shape/dtype
//! header + provenance: mlx-rs SHA, date, tolerance). Strings (transcriptions)
//! are stored in `<name>.txt`. No alignment is assumed on read (each scalar is
//! rebuilt through `from_le_bytes`).

#![cfg(test)]
// The write/coherence helpers (`write_*`, `coherence_*`) are no longer
// called in the default build (the live comparison against mlx-rs was
// removed). The read helpers serve the `golden_*` tests. We silence the
// `dead_code` lint rather than delete code that is useful for maintenance.
#![allow(dead_code)]

use crate::error::{InferError, Result};
use crate::runtime_flags::env_flag;
use std::path::PathBuf;

mod chat;
#[cfg(feature = "embed")]
mod embedder;
pub(crate) mod external;
pub(crate) mod kld;
mod logits;
#[cfg(feature = "vision")]
mod vision;

#[cfg(gpu_metal)]
fn load_decoder(assets: &crate::ModelAssets) -> Result<crate::CausalDecoder> {
    let executor = crate::MetalExecutor::new()?;
    let load = || crate::load_causal_decoder_for_metal(assets, &executor);
    #[cfg(feature = "devtools")]
    let load = || crate::runtime_flags::with_env_dev_layer_limit(load);
    load()?.with_metal_executor(executor)
}

/// reti SHA (HEAD at capture): the vendored mlx-rs fork is frozen on MLX 0.31.2.
pub const MLX_SHA: &str = "be456e2";
/// Golden capture date (ISO).
pub const CAPTURED: &str = "2026-06-13";

/// Whether capture mode is on (`SARAGOSSA_GOLDEN_CAPTURE=1`): writes the
/// fixtures from the mlx-rs reference instead of comparing them.
pub fn capturing() -> bool {
    env_flag("SARAGOSSA_GOLDEN_CAPTURE", false)
}

/// Versioned root of the fixtures (`crates/saragossa/tests/golden`).
pub fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

/// Co-located JSON header describing a binary fixture (provenance + shape).
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Header {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub tolerance: String,
    pub source: serde_json::Value,
    pub mlx_sha: String,
    pub captured: String,
}

fn io_err(path: &std::path::Path, source: std::io::Error) -> InferError {
    InferError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn write_header(name: &str, dtype: &str, shape: &[usize], tol: &str, source: &str) -> Result<()> {
    let header = Header {
        dtype: dtype.to_string(),
        shape: shape.to_vec(),
        tolerance: tol.to_string(),
        source: source.into(),
        mlx_sha: MLX_SHA.to_string(),
        captured: CAPTURED.to_string(),
    };
    let path = dir().join(format!("{name}.json"));
    let json = serde_json::to_string_pretty(&header)
        .map_err(|err| InferError::Config(format!("golden header serialization {name}: {err}")))?;
    std::fs::create_dir_all(dir()).map_err(|source| io_err(&dir(), source))?;
    std::fs::write(&path, format!("{json}\n")).map_err(|source| io_err(&path, source))
}

fn read_header(name: &str) -> Result<Header> {
    let path = dir().join(format!("{name}.json"));
    let raw = std::fs::read_to_string(&path).map_err(|source| io_err(&path, source))?;
    serde_json::from_str(&raw)
        .map_err(|err| InferError::Config(format!("golden header read {name}: {err}")))
}

/// Writes an f32 fixture (`<name>.bin` + `<name>.json`).
pub fn write_f32(name: &str, shape: &[usize], data: &[f32], tol: &str, source: &str) -> Result<()> {
    let path = dir().join(format!("{name}.bin"));
    std::fs::create_dir_all(dir()).map_err(|source| io_err(&dir(), source))?;
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for value in data {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(&path, &bytes).map_err(|source| io_err(&path, source))?;
    write_header(name, "f32", shape, tol, source)
}

/// Lit un fixture f32 ; renvoie `(shape, data)`.
pub fn read_f32(name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let header = read_header(name)?;
    let path = dir().join(format!("{name}.bin"));
    let bytes = std::fs::read(&path).map_err(|source| io_err(&path, source))?;
    let data = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect::<Vec<_>>();
    Ok((header.shape, data))
}

/// Writes an i32 fixture (`<name>.bin` + `<name>.json`).
pub fn write_i32(name: &str, shape: &[usize], data: &[i32], tol: &str, source: &str) -> Result<()> {
    let path = dir().join(format!("{name}.bin"));
    std::fs::create_dir_all(dir()).map_err(|source| io_err(&dir(), source))?;
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for value in data {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(&path, &bytes).map_err(|source| io_err(&path, source))?;
    write_header(name, "i32", shape, tol, source)
}

/// Lit un fixture i32 ; renvoie `(shape, data)`.
pub fn read_i32(name: &str) -> Result<(Vec<usize>, Vec<i32>)> {
    let header = read_header(name)?;
    let path = dir().join(format!("{name}.bin"));
    let bytes = std::fs::read(&path).map_err(|source| io_err(&path, source))?;
    let data = bytes
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect::<Vec<_>>();
    Ok((header.shape, data))
}

/// Writes a text fixture (`<name>.txt`) + header.
pub fn write_text(name: &str, text: &str, tol: &str, source: &str) -> Result<()> {
    let path = dir().join(format!("{name}.txt"));
    std::fs::create_dir_all(dir()).map_err(|source| io_err(&dir(), source))?;
    std::fs::write(&path, text).map_err(|source| io_err(&path, source))?;
    write_header(name, "utf8", &[text.len()], tol, source)
}

/// Reads a text fixture (`<name>.txt`), trailing newline removed.
///
/// We strip trailing `\n`/`\r` to stay robust to the `end-of-file-fixer` hook
/// (prek) that adds a final newline to the versioned file, with no effect
/// on the exact equality of the transcription (never ending with a space).
pub fn read_text(name: &str) -> Result<String> {
    let path = dir().join(format!("{name}.txt"));
    let raw = std::fs::read_to_string(&path).map_err(|source| io_err(&path, source))?;
    Ok(raw.trim_end_matches(['\n', '\r']).to_string())
}

/// Checks the coherence of an f32 vector against the frozen reference
/// (length + `max_abs` bounded by `max_abs_tol`).
pub fn coherence_f32(name: &str, data: &[f32], max_abs_tol: f32) -> Result<()> {
    let (_, golden) = read_f32(name)?;
    assert_eq!(
        golden.len(),
        data.len(),
        "golden<->mlx coherence {name}: len golden={} mlx={}",
        golden.len(),
        data.len()
    );
    let max_abs = golden
        .iter()
        .zip(data.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_abs <= max_abs_tol,
        "golden<->mlx coherence {name}: max_abs={max_abs} > {max_abs_tol}"
    );
    Ok(())
}

/// Checks the coherence of an i32 vector against the frozen reference (exact equality).
pub fn coherence_i32(name: &str, data: &[i32]) -> Result<()> {
    let (_, golden) = read_i32(name)?;
    assert_eq!(
        golden, data,
        "golden<->mlx coherence {name}: i32 codes differ"
    );
    Ok(())
}

/// Checks the coherence of a string against the frozen reference (exact equality).
pub fn coherence_text(name: &str, text: &str) -> Result<()> {
    let golden = read_text(name)?;
    assert_eq!(golden, text, "golden<->mlx coherence {name}: text differs");
    Ok(())
}

mod chat_templates;
