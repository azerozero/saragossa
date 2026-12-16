use super::{Qwen4Tokenizer, Result};

/// Incremental UTF-8 decoding with the same step/pending contract as ByteLevel.
pub struct Qwen4DecodeStream<'a> {
    tokenizer: &'a Qwen4Tokenizer,
    pending: Vec<u8>,
    pending_tokens: usize,
    skip_special_tokens: bool,
}

impl<'a> Qwen4DecodeStream<'a> {
    pub(super) fn new(tokenizer: &'a Qwen4Tokenizer, skip_special_tokens: bool) -> Self {
        Self {
            tokenizer,
            pending: Vec::new(),
            pending_tokens: 0,
            skip_special_tokens,
        }
    }

    /// Emits only a stable UTF-8 prefix, retaining an incomplete final character.
    ///
    /// # Errors
    /// Rejects unknown IDs before changing stream state.
    pub fn step(&mut self, id: u32) -> Result<Option<String>> {
        let bytes = self.tokenizer.token_bytes(id)?;
        if self.skip_special_tokens && self.tokenizer.is_special_token(id) {
            return Ok(None);
        }
        self.pending.extend_from_slice(bytes);
        self.pending_tokens += 1;
        let mut end = 0;
        while end < self.pending.len() {
            match std::str::from_utf8(&self.pending[end..]) {
                Ok(_) => {
                    end = self.pending.len();
                    break;
                }
                Err(error) => {
                    end += error.valid_up_to();
                    match error.error_len() {
                        Some(invalid) => end += invalid,
                        None => break,
                    }
                }
            }
        }
        if end == 0 {
            return Ok(None);
        }
        let text = String::from_utf8_lossy(&self.pending[..end]).into_owned();
        self.pending.drain(..end);
        // Before appending, the tail contained only an unfinished character.
        // A nonempty stable prefix consumes it, so any new tail starts in this token.
        self.pending_tokens = usize::from(!self.pending.is_empty());
        Ok(Some(text))
    }

    /// Lossy tail snapshot, suitable for final flushing and textual stop checks.
    pub fn pending_text(&self) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.pending).into_owned())
    }

    #[must_use]
    pub fn pending_tokens(&self) -> usize {
        self.pending_tokens
    }
}
