//! Conservative qualification of the tokenizers DecodeStream.

use super::RustTokenizer;
use crate::{InferError, Result};
use tokenizers::{
    decoders::DecoderWrapper, models::ModelWrapper, normalizers::NormalizerWrapper,
    pre_tokenizers::PreTokenizerWrapper, processors::PostProcessorWrapper, DecodeStream,
};

/// Exact ByteLevel stream. Encoded characters represent bytes; their
/// concatenation then `from_utf8_lossy` is the full decoding. A delta not
/// ending in U+FFFD closes a stable boundary. No cleanup or leading-space
/// rule applies to this decoder family.
/// Ordinary added tokens also go through ByteLevel: if a character
/// falls outside its alphabet, the whole token contributes its raw UTF-8 bytes.
/// This rule stays local to the token and keeps the same stable boundaries.
pub struct ByteLevelDecodeStream<'a> {
    tokenizer: &'a RustTokenizer,
    stream: DecodeStream<
        'a,
        ModelWrapper,
        NormalizerWrapper,
        PreTokenizerWrapper,
        PostProcessorWrapper,
        DecoderWrapper,
    >,
    pending: Vec<u32>,
    skip_special_tokens: bool,
}

pub(super) fn new(
    tokenizer: &RustTokenizer,
    skip_special_tokens: bool,
) -> Option<ByteLevelDecodeStream<'_>> {
    matches!(
        tokenizer.inner.get_decoder(),
        Some(DecoderWrapper::ByteLevel(_))
    )
    .then(|| ByteLevelDecodeStream {
        tokenizer,
        stream: tokenizer.inner.decode_stream(skip_special_tokens),
        pending: Vec::new(),
        skip_special_tokens,
    })
}

impl ByteLevelDecodeStream<'_> {
    /// Returns the new stable text, without the still-incomplete UTF-8 bytes.
    ///
    /// # Errors
    /// Propagates a DecodeStream prefix error or divergence.
    pub fn step(&mut self, id: u32) -> Result<Option<String>> {
        // Missing ids and ignored special tokens contribute no bytes.
        // Removing them avoids growing the window on a run of EOS.
        let Some(token) = self.tokenizer.inner.id_to_token(id) else {
            return Ok(None);
        };
        if self.skip_special_tokens
            && self
                .tokenizer
                .inner
                .get_added_vocabulary()
                .is_special_token(&token)
        {
            return Ok(None);
        }
        self.pending.push(id);
        let delta = self
            .stream
            .step(id)
            .map_err(|error| InferError::Tokenizer {
                path: self.tokenizer.path.clone(),
                message: error.to_string(),
            })?;
        if delta.is_some() {
            self.pending.clear();
        }
        Ok(delta)
    }

    /// Snapshot of the retained tail only: finds a stop even
    /// when the last token ends with a UTF-8 fragment or U+FFFD.
    ///
    /// # Errors
    /// Propagates window decoding errors.
    pub fn pending_text(&self) -> Result<String> {
        self.tokenizer
            .decode(&self.pending, self.skip_special_tokens)
    }

    /// Tail size, to bound the work before a counted full fallback.
    #[must_use]
    pub fn pending_tokens(&self) -> usize {
        self.pending.len()
    }
}
