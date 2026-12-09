//! Error boundary of the pure-Rust text embedder (`thiserror` pattern, see
//! `docs/rust-guidelines.md` R3): the caller tells a **network/cache** failure
//! (HF resolution on the reti side: retry or fall back) from a **structural**
//! one (corrupt config/tokenizer/weights: retrying changes nothing). There is
//! no inference variant: the CPU forward pass cannot fail once the shapes are
//! validated at load time.

use thiserror::Error;

/// Error of the pure-Rust semantic text embedder.
#[derive(Debug, Error)]
pub enum TextEmbedError {
    /// Download / resolution of an HF artifact (config, tokenizer, weights).
    /// Built by the caller (reti resolves the HF snapshot): typical cause is
    /// no network on first use or an incomplete cache.
    #[error("HF download '{what}': {source}")]
    Download {
        /// Artifact concerned (e.g. `model.safetensors`).
        what: String,
        /// Underlying cause (HF resolver).
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    /// Reading / parsing the model's `config.json`.
    #[error("model config: {0}")]
    Config(String),

    /// Loading the tokenizer (`tokenizer.json`) or an encoding failure.
    #[error("tokenizer: {0}")]
    Tokenizer(String),

    /// Loading the weights (`model.safetensors`): missing key, or unexpected
    /// shape or dtype.
    #[error("loading weights: {0}")]
    Weights(String),
}

impl TextEmbedError {
    /// Builds an HF download/resolution error.
    pub fn download(
        what: impl Into<String>,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::Download {
            what: what.into(),
            source: Box::new(source),
        }
    }

    /// Tells whether a retry / fallback makes sense. Single source of truth for
    /// the caller's resilience policy (`is_retryable` pattern, R3).
    ///
    /// Only a **download** failure is transient; a config / weights /
    /// tokenizer failure is structural.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        matches!(self, TextEmbedError::Download { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_download_is_retryable() {
        let dl = TextEmbedError::download(
            "model.safetensors",
            std::io::Error::new(std::io::ErrorKind::ConnectionReset, "network dropped"),
        );
        assert!(dl.is_retryable());
        assert!(!TextEmbedError::Config("x".into()).is_retryable());
        assert!(!TextEmbedError::Tokenizer("x".into()).is_retryable());
        assert!(!TextEmbedError::Weights("x".into()).is_retryable());
    }
}
