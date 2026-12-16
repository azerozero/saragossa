//! Error types shared by the inference engine.

use safetensors::{Dtype, SafeTensorError};
use std::path::PathBuf;
use thiserror::Error;

use crate::memory_guard::MemoryGuardError;

/// Standard result type of the inference engine.
pub type Result<T> = std::result::Result<T, InferError>;

#[derive(Debug, Error)]
/// Errors produced by the inference engine.
pub enum InferError {
    /// Unknown quantization mode, with no implicit affine fallback.
    #[error("unsupported quantization mode: {0}")]
    UnsupportedQuantization(String),
    /// Invalid audio input, rejected before processing.
    #[cfg(any(feature = "stt", feature = "tts", feature = "denoise"))]
    #[error(transparent)]
    Audio(crate::wire_audio::AudioParseError),

    /// Invalid tensor shape.
    #[error("invalid tensor shape: {0}")]
    Shape(String),

    /// Incompatible dimensions.
    #[error("incompatible dimension: {0}")]
    Dimension(String),

    /// A vision buffer is refused before allocation when the profile is exceeded.
    #[cfg(feature = "vision")]
    #[error("vision budget exceeded: {pixels} pixels, maximum {max_pixels}")]
    VisionPixelBudget { pixels: u64, max_pixels: u64 },

    /// Weight missing from the model.
    #[error("missing weight: {0}")]
    MissingWeight(String),

    /// Invalid model configuration.
    #[error("invalid model config: {0}")]
    Config(String),

    /// An explicitly requested option is unavailable on the Flash-Next run path.
    #[error("unsupported Qwen4 run option: {0}")]
    UnsupportedQwen4Option(&'static str),

    /// Missing model artifact.
    #[error("missing model artifact {what}: {path}")]
    MissingArtifact { path: PathBuf, what: &'static str },

    /// Unsupported dtype.
    #[error("unsupported dtype for {name}: {dtype:?}")]
    UnsupportedDtype { name: String, dtype: Dtype },

    /// Tokenizer error.
    #[error("tokenizer {path}: {message}")]
    Tokenizer { path: PathBuf, message: String },

    /// JSON error.
    #[error("JSON {path}: {source}")]
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },

    /// Safetensors error.
    #[error("safetensors {path}: {source}")]
    Safetensors {
        path: PathBuf,
        source: SafeTensorError,
    },

    /// Safetensors header error.
    #[error("safetensors header {path}: {message}")]
    SafetensorsHeader { path: PathBuf, message: String },

    /// Metal error.
    #[error("metal: {0}")]
    Metal(String),

    /// Refusal by the memory guard.
    #[error(transparent)]
    MemoryGuard(MemoryGuardError),

    /// Admission refused while the GPU cools down or its sensor is unavailable.
    #[error(
        "GPU cooling down: submission paused for {} s, retry later",
        crate::thermal_guard::ADMISSION_TIMEOUT.as_secs()
    )]
    ThermalPaused,

    /// I/O error.
    #[error("I/O {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}
