//! Token encoding and decoding through tokenizers.

/// Qwen2 expression shared by the tokenizer classifiers and tests.
#[cfg(any(feature = "decision", test))]
pub(crate) const QWEN2_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

use crate::{InferError, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

mod incremental;
pub use incremental::ByteLevelDecodeStream;

#[cfg(test)]
pub(crate) mod golden_tests;

#[derive(Clone)]
pub struct RustTokenizer {
    path: PathBuf,
    inner: Tokenizer,
    qwen_profile: Option<crate::chat_template::QwenProfile>,
}

impl std::fmt::Debug for RustTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RustTokenizer")
            .field("path", &self.path)
            .field("vocab_size", &self.vocab_size())
            .finish()
    }
}

impl RustTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let inner = Tokenizer::from_file(path).map_err(|e| InferError::Tokenizer {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;
        let template = std::fs::read_to_string(path.with_file_name("chat_template.jinja"))
            .ok()
            .filter(|text| !text.trim().is_empty())
            .or_else(|| {
                let text =
                    std::fs::read_to_string(path.with_file_name("tokenizer_config.json")).ok()?;
                let config: serde_json::Value = serde_json::from_str(&text).ok()?;
                config["chat_template"].as_str().map(str::to_owned)
            });
        if let Some(message) = foreign_regex_warning(path, &inner) {
            warn_once(path, &message);
        }
        Ok(Self {
            path: path.to_path_buf(),
            qwen_profile: template
                .as_deref()
                .and_then(crate::chat_template::QwenProfile::from_template),
            inner,
        })
    }

    /// Tokenizer from an already read and adjusted `tokenizer.json`, without a
    /// template profile; `path` is only used in error messages.
    ///
    /// # Errors
    ///
    /// Returns an error if the JSON is not a valid tokenizer.
    pub fn from_json(path: impl AsRef<Path>, json: &str) -> Result<Self> {
        let path = path.as_ref();
        let inner: Tokenizer =
            json.parse()
                .map_err(|e: tokenizers::Error| InferError::Tokenizer {
                    path: path.to_path_buf(),
                    message: e.to_string(),
                })?;
        Ok(Self {
            path: path.to_path_buf(),
            inner,
            qwen_profile: None,
        })
    }

    /// Rendering profile tied to the local template, read once at load time.
    ///
    /// # Errors
    ///
    /// Rejects a missing, unreadable or unrecognized profile, with no Qwen 3.6 fallback.
    pub fn qwen_profile(&self) -> Result<crate::chat_template::QwenProfile> {
        self.qwen_profile.ok_or_else(|| InferError::Tokenizer {
            path: self.path.clone(),
            message: "unknown Qwen profile: provide chat_template.jinja or tokenizer_config.json with a recognized chat_template".into(),
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_inner(text, false)
    }

    /// Encodes a text with the tokenizer's special tokens enabled.
    ///
    /// For raw completion of Llama-type models that require their BOS
    /// (`<|begin_of_text|>`) through the post-processor. The templated path (Qwen
    /// ChatML) keeps [`Self::encode`]: its special tokens are already literal.
    ///
    /// # Errors
    ///
    /// Returns an error if the tokenizer rejects the text.
    pub fn encode_with_special_tokens(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_inner(text, true)
    }

    fn encode_inner(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let encoding =
            self.inner
                .encode(text, add_special_tokens)
                .map_err(|e| InferError::Tokenizer {
                    path: self.path.clone(),
                    message: e.to_string(),
                })?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| InferError::Tokenizer {
                path: self.path.clone(),
                message: e.to_string(),
            })
    }

    /// Opens a stream only for the pure ByteLevel decoder, without cleanup.
    /// Other decoders must keep the full decoding.
    pub fn byte_level_decode_stream(
        &self,
        skip_special_tokens: bool,
    ) -> Option<ByteLevelDecodeStream<'_>> {
        incremental::new(self, skip_special_tokens)
    }

    /// Decodes the visible bytes of an isolated token.
    ///
    /// # Errors
    ///
    /// Returns an error if the tokenizer rejects the token.
    pub fn decode_token_bytes(&self, id: u32) -> Result<Vec<u8>> {
        if let Some(byte) = self
            .inner
            .id_to_token(id)
            .as_deref()
            .and_then(byte_fallback_token)
        {
            return Ok(vec![byte]);
        }
        self.decode(&[id], true).map(String::into_bytes)
    }

    /// Raw bytes of a token, like the `bytes` field of OpenAI logprobs:
    /// a ByteLevel token that splits a UTF-8 character returns its partial
    /// bytes, a special token its text. Other decoders return the
    /// visible bytes of [`Self::decode_token_bytes`].
    ///
    /// # Errors
    ///
    /// Returns an error if the tokenizer rejects the token.
    pub fn raw_token_bytes(&self, id: u32) -> Result<Vec<u8>> {
        if matches!(
            self.inner.get_decoder(),
            Some(tokenizers::decoders::DecoderWrapper::ByteLevel(_))
        ) {
            if let Some(token) = self.inner.id_to_token(id) {
                if self.inner.get_added_vocabulary().is_special_token(&token) {
                    return Ok(token.into_bytes());
                }
                // Outside the ByteLevel alphabet, the token contributes its raw UTF-8
                // (same rule as the incremental stream).
                let bytes: Option<Vec<u8>> = token.chars().map(byte_level_byte).collect();
                return Ok(bytes.unwrap_or_else(|| token.into_bytes()));
            }
        }
        self.decode_token_bytes(id)
    }

    /// Is the token `id` a special token of the added vocabulary?
    #[must_use]
    pub fn is_special_token(&self, id: u32) -> bool {
        self.inner
            .id_to_token(id)
            .is_some_and(|token| self.inner.get_added_vocabulary().is_special_token(&token))
    }

    /// Raw HF surfaces preserve split UTF-8 bytes and SentencePiece spaces.
    pub(crate) fn schema_token_bytes(&self) -> Result<Vec<Vec<u8>>> {
        let serialized = self
            .inner
            .to_string(false)
            .map_err(|error| InferError::Config(format!("json_schema tokenizer: {error}")))?;
        let value: serde_json::Value = serde_json::from_str(&serialized)
            .map_err(|error| InferError::Config(format!("json_schema tokenizer: {error}")))?;
        // WordLevel is used by the small, single-token integration fixtures.
        if value["model"]["type"].as_str() == Some("WordLevel") && value["decoder"].is_null() {
            return (0..self.vocab_size())
                .map(|id| {
                    let id = u32::try_from(id)
                        .map_err(|_| InferError::Config("token id out of u32 range".into()))?;
                    self.decode_token_bytes(id)
                })
                .collect();
        }
        llguidance::token_bytes_from_tokenizer_json(&value)
            .map_err(|error| InferError::Config(format!("json_schema tokenizer: {error}")))
    }

    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}

/// Pre-tokenizer regex of the `tokenizer.json` of Qwen3.5, 3.6 and 3.8.
pub(crate) const QWEN35_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// `model_type` of the families shipped with [`QWEN35_REGEX`].
const QWEN35_MODEL_TYPES: &[&str] = &[
    "qwen3_5",
    "qwen3_5_text",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "qwen4_exp",
    "qwen4_exp_text",
];

/// Warns if a Qwen3.5/3.6/3.8 carries another regex, typically
/// the `Qwen2Tokenizer` one rewritten by a `save_pretrained` of
/// transformers 5.x: combining marks (Devanagari, vocalized Arabic,
/// Thai) are then split differently from training. Decision models
/// that want the Qwen2 regex go through
/// [`RustTokenizer::from_json`] and are not affected.
fn foreign_regex_warning(path: &Path, inner: &Tokenizer) -> Option<String> {
    let config = std::fs::read_to_string(path.with_file_name("config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_str(&config).ok()?;
    if !QWEN35_MODEL_TYPES.contains(&config["model_type"].as_str()?) {
        return None;
    }
    let pre = serde_json::to_value(inner.get_pre_tokenizer()).ok()?;
    let found = first_regex(&pre);
    (found != Some(QWEN35_REGEX)).then(|| {
        format!(
            "warning: {} carries the pre-tokenizer regex {}, not the Qwen3.5 one \
             expected for this model: {QWEN35_REGEX}; copy the original tokenizer.json back",
            path.display(),
            found.unwrap_or("(none)")
        )
    })
}

fn first_regex(value: &serde_json::Value) -> Option<&str> {
    match value {
        serde_json::Value::Object(map) => map
            .get("pattern")
            .and_then(|p| p["Regex"].as_str())
            .or_else(|| map.values().find_map(first_regex)),
        serde_json::Value::Array(items) => items.iter().find_map(first_regex),
        _ => None,
    }
}

fn warn_once(path: &Path, message: &str) {
    warn_once_to(path, message, &mut std::io::stderr());
}

/// Writes `message` to `out` on the first alert for this file; returns
/// `true` if the alert is emitted (even if the write fails).
fn warn_once_to(path: &Path, message: &str, out: &mut impl Write) -> bool {
    static WARNED: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());
    let mut warned = WARNED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // One file reached through two paths (link, `..`) alerts only once.
    let path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if warned.contains(&path) {
        return false;
    }
    warned.push(path);
    // NOTE: A closed or full stderr must not make loading fail.
    let _ = writeln!(out, "{message}");
    true
}

/// GPT-2 byte visible as is in the ByteLevel alphabet.
fn byte_level_direct(byte: u32) -> bool {
    matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)
}

/// Inverse of `bytes_to_unicode` (GPT-2): visible bytes
/// represent themselves, the others are numbered from U+0100 on, in
/// increasing order.
fn byte_level_byte(c: char) -> Option<u8> {
    let code = u32::from(c);
    if code < 256 {
        return byte_level_direct(code)
            .then(|| u8::try_from(code).ok())
            .flatten();
    }
    let rank = usize::try_from(code - 256).ok()?;
    (0..256_u32)
        .filter(|byte| !byte_level_direct(*byte))
        .nth(rank)
        .and_then(|byte| u8::try_from(byte).ok())
}

fn byte_fallback_token(token: &str) -> Option<u8> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

#[cfg(test)]
pub(crate) fn save_test_tokenizer(path: &Path) {
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    let vocab_path = path.with_file_name("test-vocab.json");
    std::fs::write(&vocab_path, r#"{"<unk>":0,"bonjour":1,"reti":2}"#)
        .expect("invariant: tokenizer vocab write");
    let vocab_path = vocab_path
        .to_str()
        .expect("invariant: UTF-8 vocab path")
        .to_string();
    let model = WordLevel::from_file(&vocab_path, "<unk>".to_string())
        .expect("invariant: valid WordLevel model");
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    tokenizer
        .save(path, true)
        .expect("invariant: sauvegarde tokenizer");
}

#[cfg(test)]
mod tests {
    #[test]
    fn byte_level_alphabet_inverts_gpt2_mapping() {
        // Construction directe de bytes_to_unicode (GPT-2).
        let mut next = 256_u32;
        let mut seen = std::collections::HashSet::new();
        for byte in 0..256_u32 {
            let code = if super::byte_level_direct(byte) {
                byte
            } else {
                next += 1;
                next - 1
            };
            let c = char::from_u32(code).expect("invariant: valid code point");
            assert_eq!(super::byte_level_byte(c), u8::try_from(byte).ok());
            assert!(seen.insert(c));
        }
        assert_eq!(super::byte_level_byte('\u{0144}'), None);
        assert_eq!(super::byte_level_byte('Ġ'), Some(b' '));
    }

    use super::*;

    #[test]
    fn qwen_profile_requires_readable_recognized_metadata() {
        use crate::chat_template::QwenProfile;
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("tokenizer.json");
        save_test_tokenizer(&path);
        let load_profile = || {
            RustTokenizer::from_file(&path)
                .expect("tokenizer")
                .qwen_profile()
        };
        assert!(load_profile()
            .expect_err("missing profile")
            .to_string()
            .contains("unknown Qwen profile"));
        let template = tmp.path().join("chat_template.jinja");
        std::fs::create_dir(&template).expect("unreadable template file");
        assert!(load_profile().is_err());
        std::fs::remove_dir(&template).expect("remove directory");
        let config = tmp.path().join("tokenizer_config.json");
        for invalid in [
            "{",
            "{}",
            r#"{"chat_template":"unrecognized"}"#,
            r#"{"description":"Reasoning effort is set to"}"#,
        ] {
            std::fs::write(&config, invalid).expect("write config");
            assert!(load_profile().is_err(), "{invalid}");
        }
        std::fs::write(
            &config,
            r#"{"chat_template":"<|im_start|> Reasoning effort is set to"}"#,
        )
        .expect("write config");
        assert_eq!(load_profile().expect("Qwen38"), QwenProfile::Qwen38);
        std::fs::write(&template, "<|im_start|> enable_thinking last_query_index")
            .expect("write template");
        assert_eq!(load_profile().expect("Qwen36"), QwenProfile::Qwen36);
        std::fs::write(&template, "unknown").expect("write template");
        assert!(load_profile().is_err());
    }

    #[test]
    fn loads_local_tokenizer_and_roundtrips_ids() {
        let tmp = tempfile::tempdir().expect("invariant: tempdir");
        let path = tmp.path().join("tokenizer.json");
        save_test_tokenizer(&path);
        let tokenizer = RustTokenizer::from_file(&path).expect("invariant: tokenizer chargeable");
        let ids = tokenizer
            .encode("bonjour reti")
            .expect("invariant: valid encode");
        assert_eq!(ids, vec![1, 2]);
        assert_eq!(
            tokenizer
                .decode(&ids, false)
                .expect("invariant: valid decode"),
            "bonjour reti"
        );
        assert_eq!(tokenizer.token_to_id("bonjour"), Some(1));
    }

    #[test]
    fn warns_on_foreign_qwen35_regex_only() {
        use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
        use tokenizers::SplitDelimiterBehavior;
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("tokenizer.json");
        save_test_tokenizer(&path);
        let mut inner = Tokenizer::from_file(&path).expect("tokenizer");
        let warning = |inner: &Tokenizer, model_type: &str| {
            std::fs::write(
                tmp.path().join("config.json"),
                format!(r#"{{"model_type":"{model_type}"}}"#),
            )
            .expect("config");
            foreign_regex_warning(&path, inner)
        };
        // Without a regex (Whitespace) or with the Qwen2 one: warning.
        assert!(warning(&inner, "qwen3_5").is_some());
        let qwen2 = super::QWEN2_REGEX;
        for (regex, warns) in [(qwen2, true), (QWEN35_REGEX, false)] {
            let split = Split::new(
                SplitPattern::Regex(regex.into()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .expect("split");
            inner.with_pre_tokenizer(Some(split));
            let message = warning(&inner, "qwen3_5_moe");
            assert_eq!(message.is_some(), warns, "{regex}");
            if let Some(message) = message {
                assert!(message.contains("tokenizer.json") && message.contains(QWEN35_REGEX));
            }
            // Other family: never a warning.
            assert!(warning(&inner, "qwen3").is_none());
        }
        std::fs::remove_file(tmp.path().join("config.json")).expect("remove");
        assert!(foreign_regex_warning(&path, &inner).is_none());
    }

    #[test]
    fn regex_warning_emitted_once_and_never_fails_loading() {
        use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
        use tokenizers::SplitDelimiterBehavior;
        struct Broken;
        impl Write for Broken {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("stderr closed"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Err(std::io::Error::other("stderr closed"))
            }
        }
        let tmp = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir(tmp.path().join("sub")).expect("sub");
        let path = tmp.path().join("tokenizer.json");
        // Single emission, including through another path to the same file.
        std::fs::write(&path, "").expect("file");
        let mut out = Vec::new();
        assert!(warn_once_to(&path, "alerte", &mut out));
        let alias = tmp.path().join("sub/../tokenizer.json");
        assert!(!warn_once_to(&alias, "alerte", &mut out));
        assert_eq!(out, b"alerte\n");
        // Failing writer: neither panic nor error.
        let other = tmp.path().join("sub/tokenizer.json");
        assert!(warn_once_to(&other, "alerte", &mut Broken));
        // Qwen2 regex on a qwen3_5: alert, but loading succeeds.
        save_test_tokenizer(&path);
        let mut inner = Tokenizer::from_file(&path).expect("tokenizer");
        let split = Split::new(
            SplitPattern::Regex(super::QWEN2_REGEX.into()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .expect("split");
        inner.with_pre_tokenizer(Some(split));
        inner.save(&path, false).expect("save");
        std::fs::write(
            tmp.path().join("config.json"),
            r#"{"model_type":"qwen3_5"}"#,
        )
        .expect("config");
        let tokenizer = RustTokenizer::from_file(&path).expect("chargement poursuivi");
        assert!(foreign_regex_warning(&path, &inner).is_some());
        assert_eq!(tokenizer.token_to_id("reti"), Some(2));
    }

    #[test]
    fn parses_byte_fallback_token_surface() {
        assert_eq!(byte_fallback_token("<0xC3>"), Some(0xC3));
        assert_eq!(byte_fallback_token("<0x0a>"), Some(0x0A));
        assert_eq!(byte_fallback_token("<0xZZ>"), None);
        assert_eq!(byte_fallback_token("bonjour"), None);
    }
}
