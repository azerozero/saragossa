//! Typed errors for the local OpenAI server.

// These types are also used by the REPL without an HTTP transport.
#![cfg_attr(not(feature = "serve"), allow(dead_code))]

use std::io;
use thiserror::Error;

/// Describes a failure of the `serve` subcommand.
#[derive(Debug, Error)]
pub(crate) enum ServeError {
    /// Invalid CLI argument.
    #[error("{0}")]
    Args(String),
    /// I/O error.
    #[error("I/O {context}: {source}")]
    Io {
        /// Call context.
        context: String,
        /// Low-level source.
        source: io::Error,
    },
    /// JSON error.
    #[error("JSON {context}: {source}")]
    Json {
        /// Serialization or deserialization context.
        context: String,
        /// Source serde.
        source: serde_json::Error,
    },
    /// Invalid HTTP request.
    #[error("invalid HTTP: {0}")]
    Http(String),
    /// Body rejected before reading, tagged with the protocol of the known route.
    #[error("invalid HTTP: body too large")]
    BodyTooLarge { anthropic: bool },
    /// Recognized parameter whose value is not supported.
    #[error("{param}: {message}")]
    InvalidParameter {
        param: &'static str,
        message: &'static str,
    },
    /// Guided JSON generation ended before the root object was closed.
    #[error("{0}")]
    IncompleteJson(String),
    /// Known feature that is not shipped.
    #[error("not implemented: {0}")]
    NotImplemented(String),
    /// Identified parameter whose feature is not implemented.
    #[error("not implemented: {param}: {message}")]
    NotImplementedParameter {
        param: String,
        message: &'static str,
    },
    /// Requested model is missing.
    #[error("model not loaded or unknown: {0}")]
    UnknownModel(String),
    /// Insufficient memory resources.
    #[error("memory resource: {0}")]
    Memory(String),
    /// Failure of a multi-stream batch, reported to each of its clients.
    #[error("multi-stream batch: {0}")]
    Batch(String),
    /// Inference error.
    #[error("inference: {0}")]
    Inference(#[from] saragossa::InferError),
}

impl ServeError {
    /// Builds an arguments error.
    pub(crate) fn args(message: impl Into<String>) -> Self {
        Self::Args(message.into())
    }

    /// Builds an incomplete guided JSON error.
    pub(crate) fn incomplete_json(message: impl Into<String>) -> Self {
        Self::IncompleteJson(message.into())
    }

    /// Returns the message if the error reports incomplete guided JSON.
    pub(crate) fn incomplete_json_message(&self) -> Option<&str> {
        match self {
            Self::IncompleteJson(message) => Some(message),
            _ => None,
        }
    }

    /// Builds an I/O error with context.
    pub(crate) fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }

    /// Builds a JSON error with context.
    pub(super) fn json(context: impl Into<String>, source: serde_json::Error) -> Self {
        Self::Json {
            context: context.into(),
            source,
        }
    }

    /// Builds a memory pressure error.
    pub(super) fn memory(message: impl Into<String>) -> Self {
        Self::Memory(message.into())
    }

    /// Copies the error for each client of a batch with the same HTTP status as
    /// the solo path (503 memory, 404 model...); sources that cannot be cloned
    /// keep their message.
    pub(super) fn replicate(&self) -> Self {
        match self {
            Self::Args(message) => Self::Args(message.clone()),
            Self::Http(message) => Self::Http(message.clone()),
            Self::BodyTooLarge { anthropic } => Self::BodyTooLarge {
                anthropic: *anthropic,
            },
            Self::InvalidParameter { param, message } => Self::InvalidParameter { param, message },
            Self::Json { .. } => Self::Http(self.to_string()),
            Self::IncompleteJson(message) => Self::IncompleteJson(message.clone()),
            Self::NotImplemented(message) => Self::NotImplemented(message.clone()),
            Self::NotImplementedParameter { param, message } => Self::NotImplementedParameter {
                param: param.clone(),
                message,
            },
            Self::UnknownModel(model) => Self::UnknownModel(model.clone()),
            Self::Memory(message) => Self::Memory(message.clone()),
            Self::Batch(message) => Self::Batch(message.clone()),
            Self::Inference(saragossa::InferError::ThermalPaused) => {
                Self::Inference(saragossa::InferError::ThermalPaused)
            }
            Self::Io { .. } | Self::Inference(_) => Self::Batch(self.to_string()),
        }
    }

    /// Builds a 501 error.
    pub(super) fn not_implemented(message: impl Into<String>) -> Self {
        Self::NotImplemented(message.into())
    }
}

/// Local result type of the server.
pub(crate) type ServeResult<T> = std::result::Result<T, ServeError>;
