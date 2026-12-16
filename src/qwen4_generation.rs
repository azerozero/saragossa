//! Generation policy shared by Flash-Next and its CPU-only contract tests.

use crate::{GenerationOptions, InferError, Result};

#[cfg(gpu_metal)]
pub use crate::decode_resident::FlashNextGenerator;

/// Default draft count for greedy `run` generation.
// NOTE: `qwen4-greedy` selects AR without `--mtp-depth`, so it has no default
// MTP depth. Keep d1 here: d1 and d2 measured about 120 tok/s versus 81 tok/s
// for AR; d2 gave no gain to justify an extra draft.
pub const DEFAULT_MTP_DEPTH: usize = 1;

/// Maximum number of input tokens held by a Flash-Next session (256k).
pub const MAX_SESSION_CAPACITY: usize = 262_144;

/// Identifies Flash-Next exports without opening weights or a tokenizer.
///
/// # Errors
/// Propagates unreadable or malformed model configuration files.
pub fn is_model_dir(directory: &std::path::Path) -> Result<bool> {
    let path = directory.join("config.json");
    let raw = std::fs::read(&path).map_err(|source| InferError::Io {
        path: path.clone(),
        source,
    })?;
    let config: serde_json::Value =
        serde_json::from_slice(&raw).map_err(|source| InferError::Json { path, source })?;
    Ok(config["model_type"]
        .as_str()
        .is_some_and(crate::qwen_loader::qwen4_exp::Qwen4ExpConfig::supports_model_type))
}

/// Rejects speculative features that Flash-Next cannot load.
///
/// # Errors
/// DFlash mode or an enabled draft-model override is unsupported.
pub fn validate_speculation(lookup: impl Fn(&str) -> Option<String>) -> Result<()> {
    if lookup("speculation.mode").as_deref() == Some("dflash") {
        return Err(InferError::UnsupportedQwen4Option("--speculation dflash"));
    }
    if lookup(crate::runtime_flags::DFLASH_DRAFT_DIR_ENV).is_some_and(|path| {
        !crate::runtime_flags::dflash_draft_dir_is_off(std::ffi::OsStr::new(&path))
    }) {
        return Err(InferError::UnsupportedQwen4Option("--draft-model (DFlash)"));
    }
    Ok(())
}

/// Greedy stays on the GPU; sampled requests always use autoregressive decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerationMode {
    Greedy,
    Speculative { depth: usize },
    Sampled,
}

impl GenerationMode {
    /// Maps the ordinary run options without silently ignoring unsupported controls.
    /// A zero depth explicitly selects greedy AR.
    ///
    /// # Errors
    /// Rejects invalid sampling parameters, unsupported constraints and excessive depth.
    pub fn from_options(options: &GenerationOptions, depth: usize) -> Result<Self> {
        validate_speculation(crate::runtime_flags::env_var)?;
        if options.token_constraint.is_some() {
            return Err(InferError::UnsupportedQwen4Option("token constraints"));
        }
        if !options.temperature.is_finite() || options.temperature < 0.0 {
            return Err(InferError::Config("invalid sampling temperature".into()));
        }
        if !options.top_p.is_finite() || options.top_p <= 0.0 || options.top_p > 1.0 {
            return Err(InferError::Config("invalid sampling top_p".into()));
        }
        if depth > 7 {
            return Err(InferError::Config(
                "Qwen4 MTP depth must be in 0..=7".into(),
            ));
        }
        Ok(if options.temperature != 0.0 {
            Self::Sampled
        } else if depth == 0 || !crate::runtime_flags::env_flag("SARAGOSSA_RUST_MTP_DECODE", true) {
            Self::Greedy
        } else {
            Self::Speculative { depth }
        })
    }
}

/// Applies the run contract only to verified tokens. Text stops are supplied as
/// token sequences in `GenerationOptions`, as on the CausalDecoder run path.
#[cfg(any(gpu_metal, test))]
pub(crate) struct GeneratedTokens<'a> {
    pub(crate) tokens: Vec<usize>,
    options: &'a GenerationOptions,
    max_tokens: usize,
    stopped: bool,
}

#[cfg(any(gpu_metal, test))]
impl<'a> GeneratedTokens<'a> {
    pub(crate) fn new(options: &'a GenerationOptions, max_tokens: usize) -> Self {
        Self {
            tokens: Vec::new(),
            options,
            max_tokens,
            stopped: max_tokens == 0,
        }
    }

    pub(crate) fn push(&mut self, token: usize, on_token: &mut impl FnMut(usize) -> bool) -> bool {
        if self.stopped || self.options.stop_token_ids.contains(&token) {
            self.stopped = true;
            return false;
        }
        self.tokens.push(token);
        self.stopped = !on_token(token)
            || self.tokens.len() == self.max_tokens
            || self
                .options
                .stop_sequences
                .iter()
                .any(|stop| !stop.is_empty() && self.tokens.ends_with(stop));
        !self.stopped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculation_rejects_dflash_and_accepts_disabled_draft_overrides() {
        for mode in ["off", "auto", "mtp"] {
            assert!(validate_speculation(|name| {
                (name == "speculation.mode").then(|| mode.into())
            })
            .is_ok());
        }
        assert!(matches!(
            validate_speculation(|name| (name == "speculation.mode").then(|| "dflash".into())),
            Err(InferError::UnsupportedQwen4Option("--speculation dflash"))
        ));
        for path in ["", "0", "draft model"] {
            let result = validate_speculation(|name| {
                (name == crate::runtime_flags::DFLASH_DRAFT_DIR_ENV).then(|| path.into())
            });
            assert_eq!(result.is_ok(), path != "draft model");
        }
    }

    #[test]
    fn maps_greedy_mtp_and_sampled_ar() {
        let mut options = GenerationOptions::default();
        assert_eq!(
            GenerationMode::from_options(&options, DEFAULT_MTP_DEPTH).unwrap(),
            GenerationMode::Speculative {
                depth: DEFAULT_MTP_DEPTH
            }
        );
        assert_eq!(
            GenerationMode::from_options(&options, 0).unwrap(),
            GenerationMode::Greedy
        );
        options.top_k = 17;
        options.top_p = 0.8;
        options.seed = 123;
        for temperature in [f32::EPSILON / 2.0, 0.7] {
            options.temperature = temperature;
            assert_eq!(
                GenerationMode::from_options(&options, 3).unwrap(),
                GenerationMode::Sampled
            );
        }
        options.temperature = f32::NAN;
        assert!(GenerationMode::from_options(&options, 1).is_err());
        options.temperature = -1.0;
        assert!(GenerationMode::from_options(&options, 1).is_err());
        options.temperature = 0.0;
        options.top_p = 0.0;
        assert!(GenerationMode::from_options(&options, 1).is_err());
        options.top_p = 1.0;
        assert!(GenerationMode::from_options(&options, 8).is_err());
    }

    #[test]
    fn eos_is_neither_returned_nor_streamed() {
        let options = GenerationOptions {
            stop_token_ids: vec![9],
            ..Default::default()
        };
        let mut output = GeneratedTokens::new(&options, 8);
        let mut streamed = Vec::new();
        for token in [1, 9, 2] {
            output.push(token, &mut |id| {
                streamed.push(id);
                true
            });
        }
        assert_eq!(output.tokens, vec![1]);
        assert_eq!(streamed, output.tokens);
    }

    #[test]
    fn textual_stop_spans_verified_batches_and_keeps_the_sequence() {
        let options = GenerationOptions {
            stop_sequences: vec![vec![], vec![2, 3], vec![3]],
            ..Default::default()
        };
        let mut output = GeneratedTokens::new(&options, 8);
        let mut streamed = Vec::new();
        for batch in [&[1, 2][..], &[3, 4][..]] {
            for &token in batch {
                output.push(token, &mut |id| {
                    streamed.push(id);
                    true
                });
            }
        }
        assert_eq!(output.tokens, vec![1, 2, 3]);
        assert_eq!(streamed, output.tokens);
    }

    #[test]
    fn cancellation_and_budgets_never_emit_a_later_verified_token() {
        let options = GenerationOptions::default();
        for budget in 0..=4 {
            for cancel_at in 1..=4 {
                let mut output = GeneratedTokens::new(&options, budget);
                let mut streamed = Vec::new();
                for token in 1..=5 {
                    output.push(token, &mut |id| {
                        streamed.push(id);
                        streamed.len() < cancel_at
                    });
                }
                assert_eq!(
                    output.tokens,
                    (1..=budget.min(cancel_at)).collect::<Vec<_>>()
                );
                assert_eq!(streamed, output.tokens);
            }
        }
    }
}
