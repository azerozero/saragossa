//! Qwen4's tiktoken vocabulary and segmented, text-only chat protocol.
//!
//! This backend loads `tiktoken.model` and `tokenizer_config.json` directly.
//! Chat data must go through [`Qwen4ChatEncoder`]: flattening its segments before
//! encoding would turn special-looking user text into protocol tokens.

mod bpe;
mod chat;
mod stream;
mod vocabulary;

pub use chat::{ChatOptions, EncodeSegment, Qwen4ChatEncoder, ReasoningEffort};
pub use stream::Qwen4DecodeStream;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::utils::SysRegex;

/// Exact `Qwen4Tokenizer.pat_str`, including combining marks and single digits.
pub const PAT_STR: &str = crate::tokenizer::QWEN35_REGEX;
/// Slots allocated after the contiguous mergeable ranks, including reserves.
pub const RESERVED_SPECIAL_TOKENS: usize = 276;
const BASE_TOKENS: usize = 248_044;

/// Capabilities deliberately rejected by the initial text-only chat encoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnsupportedFeature {
    Tools,
    ToolCalls,
    ToolMessages,
    Role(String),
    Content(String),
}

/// Tokenizer and chat failures, including machine-readable capability errors.
#[derive(Debug, thiserror::Error)]
pub enum Qwen4Error {
    #[error("Qwen4 tokenizer file {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("invalid Qwen4 tokenizer or chat input: {0}")]
    InvalidData(String),
    #[error("Qwen4 tokenizer regex: {0}")]
    Regex(String),
    #[error("unknown Qwen4 token ID: {0}")]
    UnknownToken(u32),
    #[error("unsupported Qwen4 chat feature: {0:?}")]
    Unsupported(UnsupportedFeature),
}

pub type Result<T> = std::result::Result<T, Qwen4Error>;

/// Immutable, cheaply clonable tokenizer; no model weights or GPU are needed.
#[derive(Clone)]
pub struct Qwen4Tokenizer {
    vocab: Arc<vocabulary::Vocabulary>,
    regex: Arc<SysRegex>,
}

impl std::fmt::Debug for Qwen4Tokenizer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Qwen4Tokenizer")
            .field("vocab_size", &self.vocab_size())
            .finish()
    }
}

impl Qwen4Tokenizer {
    /// Loads and validates the checkpoint's 248,044 ranks and 276 special slots.
    ///
    /// # Errors
    /// Rejects unreadable files, malformed ranks/configuration or missing bytes.
    pub fn from_dir(directory: impl AsRef<Path>) -> Result<Self> {
        let vocab = vocabulary::Vocabulary::load(directory.as_ref())?;
        Self::from_vocabulary(vocab)
    }

    fn from_vocabulary(vocab: vocabulary::Vocabulary) -> Result<Self> {
        let regex = SysRegex::new(PAT_STR).map_err(|error| Qwen4Error::Regex(error.to_string()))?;
        Ok(Self {
            vocab: Arc::new(vocab),
            regex: Arc::new(regex),
        })
    }

    /// Matches Python `encode(text)`: recognize all configured and reserved specials.
    /// Use [`Self::tokenize_segment`] with `false` for literal data.
    ///
    /// # Errors
    /// Returns an error if regex splitting or byte-pair encoding fails.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.tokenize_segment(text, true)
    }

    /// Encodes one independent segment without merging across its boundaries.
    ///
    /// # Errors
    /// Returns an error if regex splitting or byte-pair encoding fails.
    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut start = 0;
        if allow_special {
            // Visit each character once; absent spellings never scan the suffix.
            for (offset, _) in text.char_indices() {
                if offset < start {
                    continue;
                }
                let candidates =
                    &self.vocab.specials_by_first_byte[text.as_bytes()[offset] as usize];
                if let Some((special, id)) = candidates
                    .iter()
                    .find(|(special, _)| text[offset..].starts_with(special.as_str()))
                {
                    self.encode_ordinary(&text[start..offset], &mut ids)?;
                    ids.push(*id);
                    start = offset + special.len();
                }
            }
        }
        self.encode_ordinary(&text[start..], &mut ids)?;
        Ok(ids)
    }

    fn encode_ordinary(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        for piece in self.pieces(text)? {
            bpe::encode(piece.as_bytes(), &self.vocab.ranks, ids)?;
        }
        Ok(())
    }

    fn pieces<'a>(&self, text: &'a str) -> Result<Vec<&'a str>> {
        let mut pieces = Vec::new();
        let mut consumed = 0;
        for (start, end) in self.regex.find_iter(text) {
            if start != consumed || start == end {
                return Err(Qwen4Error::Regex("non-contiguous regex match".into()));
            }
            pieces.push(&text[start..end]);
            consumed = end;
        }
        // SysRegex hides fancy-regex iterator errors. Since PAT_STR covers every
        // character, incomplete coverage is an error, never a successful prefix.
        if consumed != text.len() {
            return Err(Qwen4Error::Regex(
                "regex stopped before the end of the segment".into(),
            ));
        }
        Ok(pieces)
    }

    /// Concatenates raw bytes before applying Python's UTF-8 replacement decoding.
    ///
    /// # Errors
    /// Rejects unknown token IDs, including when skipping specials.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            let token = self.token_bytes(id)?;
            if !skip_special_tokens || !self.is_special_token(id) {
                bytes.extend_from_slice(token);
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Raw token bytes, including incomplete UTF-8 and special-token spelling.
    ///
    /// # Errors
    /// Rejects unknown IDs.
    pub fn raw_token_bytes(&self, id: u32) -> Result<Vec<u8>> {
        self.token_bytes(id).map(<[u8]>::to_vec)
    }

    /// Visible bytes for streaming: specials are omitted, UTF-8 fragments retained.
    ///
    /// # Errors
    /// Rejects unknown IDs.
    pub fn decode_token_bytes(&self, id: u32) -> Result<Vec<u8>> {
        let bytes = self.token_bytes(id)?;
        Ok(if self.is_special_token(id) {
            Vec::new()
        } else {
            bytes.to_vec()
        })
    }

    fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        self.vocab
            .tokens
            .get(id as usize)
            .map(Vec::as_slice)
            .ok_or(Qwen4Error::UnknownToken(id))
    }

    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab
            .special_ids
            .get(token)
            .copied()
            .or_else(|| self.vocab.ranks.get(token.as_bytes()).copied())
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.tokens.len()
    }

    /// Whether decoding omits this ID, matching the reference's `all_special_ids`.
    #[must_use]
    pub fn is_special_token(&self, id: u32) -> bool {
        self.vocab.decode_special_ids.contains(&id)
    }

    /// Opens a byte-preserving stream with the existing detokenizer's step API.
    #[must_use]
    pub fn byte_level_decode_stream(&self, skip_special_tokens: bool) -> Qwen4DecodeStream<'_> {
        Qwen4DecodeStream::new(self, skip_special_tokens)
    }
}

#[cfg(test)]
mod tests;
