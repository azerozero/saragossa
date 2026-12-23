//! Generation policy shared by Flash-Next and its CPU-only contract tests.

use crate::{GenerationOptions, InferError, Result};

#[cfg(any(test, gpu_metal))]
pub(crate) mod draft_vocab;

#[cfg(any(test, gpu_metal))]
pub(crate) mod prefix;
#[cfg(any(test, gpu_metal))]
pub(crate) mod suffix;
#[cfg(all(test, not(gpu_metal)))]
mod suffix_loop;

/// Flash-Next checkpoints cover complete prefill chunks only.
pub const PREFIX_CHUNK_ROWS: usize = 2048;

/// Publish the new position only after both execution and counter readback.
/// A failed submission may already have modified the recurrent state.
#[cfg(any(test, gpu_metal))]
pub(crate) fn publish_position(
    result: Result<()>,
    poisoned: &mut bool,
    position: &mut usize,
    end: usize,
) -> Result<()> {
    result.inspect_err(|_| *poisoned = true)?;
    *position = end;
    Ok(())
}

/// Retry the cold shape after each eviction. A short prompt never grows.
#[cfg(any(test, gpu_metal))]
pub(crate) fn prefill_retry_rows(rows: usize, evicted: bool) -> Option<usize> {
    if evicted {
        Some(rows)
    } else {
        const MIN_ROWS: usize = 16;
        (rows > MIN_ROWS).then_some((rows / 2).max(MIN_ROWS))
    }
}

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

/// Resolves the shared profile/CLI policy for a particular request. A zero
/// depth means the target has no usable MTP head. DFlash needs only the trunk.
///
/// # Errors
/// Rejects invalid depth or temperature, implicit drafts and sampled DFlash.
pub fn validate_speculation(
    lookup: impl Fn(&str) -> Option<String>,
    temperature: f32,
    depth: usize,
) -> Result<GenerationMode> {
    use crate::runtime_flags::{dflash_draft_dir_is_off, DFLASH_DRAFT_DIR_ENV};

    if !temperature.is_finite() || temperature < 0.0 {
        return Err(InferError::Config("invalid sampling temperature".into()));
    }
    if depth > 7 {
        return Err(InferError::Config(
            "Qwen4 MTP depth must be in 0..=7".into(),
        ));
    }
    let mode = lookup("speculation.mode");
    let draft =
        || lookup(DFLASH_DRAFT_DIR_ENV).filter(|path| !dflash_draft_dir_is_off(path.as_ref()));
    match mode.as_deref() {
        Some("dflash") => {
            if temperature != 0.0 {
                return Err(InferError::UnsupportedQwen4Option(
                    "DFlash requires temperature = 0 (greedy decoding)",
                ));
            }
            let path = draft().ok_or_else(|| {
                InferError::Config(
                    "Qwen4 --speculation dflash requires --draft-model PATH or speculation.draft_model"
                        .into(),
                )
            })?;
            return Ok(GenerationMode::DFlash {
                draft_model: path.into(),
            });
        }
        None if draft().is_some() => {
            return Err(InferError::Config(
                "Qwen4 --draft-model requires --speculation dflash".into(),
            ));
        }
        None | Some("off" | "mtp" | "auto") => {}
        Some(other) => {
            return Err(InferError::Config(format!(
                "invalid speculation mode {other}"
            )))
        }
    }
    if temperature != 0.0 {
        return Ok(GenerationMode::Sampled);
    }
    greedy_mode(lookup, depth)
}

/// The kill switch also applies to the fixed-count diagnostic. A missing
/// MTP head (depth zero) still permits trunk-only suffix drafting.
pub(crate) fn greedy_mode(
    lookup: impl Fn(&str) -> Option<String>,
    depth: usize,
) -> Result<GenerationMode> {
    use crate::runtime_flags::{env_flag_value, qwen4_suffix_params, QWEN4_SUFFIX_ENV};

    let mode = lookup("speculation.mode");
    let enabled = lookup("SARAGOSSA_RUST_MTP_DECODE")
        .as_deref()
        .and_then(env_flag_value)
        .unwrap_or(mode.as_deref() != Some("off"));
    if !enabled {
        return Ok(GenerationMode::Greedy);
    }
    let ordinary = if depth == 0 {
        GenerationMode::Greedy
    } else {
        GenerationMode::Speculative { depth }
    };
    if matches!(mode.as_deref(), Some("mtp" | "off" | "dflash")) {
        return Ok(ordinary);
    }
    let value = lookup(QWEN4_SUFFIX_ENV).unwrap_or_default();
    let selected = match value.trim().to_ascii_lowercase().as_str() {
        "" | "off" | "0" => return Ok(ordinary),
        "only" => GenerationMode::Suffix,
        "hybrid" if depth > 0 => GenerationMode::Hybrid { depth },
        "hybrid" => GenerationMode::Greedy,
        _ => {
            return Err(InferError::Config(format!(
                "{QWEN4_SUFFIX_ENV} must be off, only or hybrid"
            )))
        }
    };
    if qwen4_suffix_params(lookup)?.is_none() {
        return Ok(ordinary);
    }
    Ok(selected)
}

/// Row i predicts draft i. A matched stop stays pending so the trunk never
/// consumes it. Row k supplies the correction or bonus after k matches.
#[cfg(any(test, gpu_metal))]
pub(crate) fn accepted_prefix(
    drafts: &[usize],
    predictions: impl Iterator<Item = usize>,
    stop: &[usize],
) -> usize {
    drafts
        .iter()
        .copied()
        .zip(predictions)
        .take_while(|(draft, target)| draft == target && !stop.contains(draft))
        .count()
}

/// Effective decoding path for one Flash-Next request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GenerationMode {
    Greedy,
    Speculative {
        depth: usize,
    },
    /// CPU suffix proposals, no MTP head.
    Suffix,
    /// Prefer a confident suffix chain, otherwise draft with MTP.
    Hybrid {
        depth: usize,
    },
    DFlash {
        draft_model: std::path::PathBuf,
    },
    Sampled,
}

impl GenerationMode {
    /// Name used in run timings and the last completed request in server status.
    #[must_use]
    pub fn decode_path(&self) -> &'static str {
        match self {
            Self::Greedy | Self::Sampled => "ar",
            Self::Speculative { .. } => "mtp",
            Self::Suffix => "suffix",
            Self::Hybrid { .. } => "hybrid",
            Self::DFlash { .. } => "dflash",
        }
    }

    /// Only MTP needs a head in the target checkpoint.
    #[must_use]
    pub fn mtp_depth(&self) -> usize {
        match self {
            Self::Speculative { depth } | Self::Hybrid { depth } => *depth,
            _ => 0,
        }
    }

    /// Maps the ordinary run options without silently ignoring unsupported controls.
    ///
    /// # Errors
    /// Rejects invalid sampling parameters, unsupported constraints and excessive depth.
    pub fn from_options(options: &GenerationOptions, depth: usize) -> Result<Self> {
        if options.token_constraint.is_some() {
            return Err(InferError::UnsupportedQwen4Option("token constraints"));
        }
        if !options.top_p.is_finite() || options.top_p <= 0.0 || options.top_p > 1.0 {
            return Err(InferError::Config("invalid sampling top_p".into()));
        }
        validate_speculation(crate::runtime_flags::env_var, options.temperature, depth)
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
    fn failed_submission_does_not_publish_a_token_or_block() -> Result<()> {
        for rows in [1, 16] {
            let (mut poisoned, mut position) = (false, 0);
            publish_position(Ok(()), &mut poisoned, &mut position, rows)?;
            assert!(!poisoned);
            assert_eq!(position, rows);
            let failed = Err(InferError::Metal("counter readback".into()));
            let result = publish_position(failed, &mut poisoned, &mut position, 2 * rows);
            assert!(
                matches!(result, Err(InferError::Metal(message)) if message == "counter readback")
            );
            assert!(poisoned);
            assert_eq!(position, rows);
        }
        Ok(())
    }

    #[test]
    fn prefill_pressure_exhausts_evictions_then_stops_at_sixteen() {
        for (start, expected) in [
            (15, &[15][..]),
            (16, &[16]),
            (17, &[17, 16]),
            (31, &[31, 16]),
            (32, &[32, 16]),
            (33, &[33, 16]),
            (63, &[63, 31, 16]),
        ] {
            let mut attempts = vec![start];
            let mut rows = start;
            loop {
                assert_eq!(prefill_retry_rows(rows, true), Some(rows));
                let Some(next) = prefill_retry_rows(rows, false) else {
                    break;
                };
                assert!(next < rows);
                attempts.push(next);
                rows = next;
            }
            assert_eq!(attempts, expected);
        }
    }

    #[test]
    fn acceptance_stops_at_the_first_disagreement_or_stop() {
        let count = |drafts: &[usize], stop: &[usize]| {
            accepted_prefix(drafts, [2, 3, 4, 5].into_iter(), stop)
        };
        assert_eq!(count(&[], &[]), 0);
        assert_eq!(count(&[0, 3, 4], &[]), 0);
        assert_eq!(count(&[2, 0, 4], &[]), 1);
        assert_eq!(count(&[2, 3, 4], &[3]), 1);
        assert_eq!(count(&[2, 3, 4], &[5]), 3);
    }

    #[test]
    fn suffix_modes_are_opt_in_and_greedy_only() -> Result<()> {
        use crate::runtime_flags::{QWEN4_SUFFIX_ENV, QWEN4_SUFFIX_PARAMS_ENV, SUFFIX_DRAFT_ENV};
        let resolve = |mode: Option<&str>, params: Option<&str>, profile, temperature, depth| {
            validate_speculation(
                |name| match name {
                    QWEN4_SUFFIX_ENV => mode.map(str::to_owned),
                    QWEN4_SUFFIX_PARAMS_ENV => params.map(str::to_owned),
                    SUFFIX_DRAFT_ENV => Some("0".into()),
                    "speculation.mode" => Some(String::from(profile)),
                    crate::runtime_flags::DFLASH_DRAFT_DIR_ENV => Some("draft".into()),
                    _ => None,
                },
                temperature,
                depth,
            )
        };
        let mtp = GenerationMode::Speculative { depth: 1 };
        assert_eq!(resolve(None, Some("1"), "auto", 0.0, 1)?, mtp);
        assert_eq!(resolve(Some("OFF"), None, "auto", 0.0, 1)?, mtp);
        assert_eq!(resolve(Some("only"), Some("0"), "auto", 0.0, 1)?, mtp);
        for value in ["", "typo", "6:2", "6:NaN", "4:", "x:0.5", "4:0.5:1"] {
            for (mode, depth) in [("only", 0), ("hybrid", 1), ("hybrid", 0)] {
                assert!(matches!(
                    resolve(Some(mode), Some(value), "auto", 0.0, depth),
                    Err(InferError::Config(message)) if message.contains(QWEN4_SUFFIX_PARAMS_ENV)
                ));
            }
        }
        assert!(resolve(Some("unknown"), None, "auto", 0.0, 1).is_err());
        for depth in [0, 1] {
            let only = resolve(Some(" Only "), None, "auto", 0.0, depth)?;
            assert_eq!(only, GenerationMode::Suffix);
            assert_eq!(only.mtp_depth(), 0);
            assert_eq!(only.decode_path(), "suffix");
        }
        let hybrid = resolve(Some("HyBrId"), Some("6:1"), "auto", 0.0, 2)?;
        assert_eq!(hybrid.mtp_depth(), 2);
        assert_eq!(hybrid.decode_path(), "hybrid");
        assert_eq!(
            resolve(Some("hybrid"), None, "auto", 0.0, 0)?,
            GenerationMode::Greedy
        );
        for mode in ["only", "hybrid"] {
            assert_eq!(resolve(Some(mode), None, "mtp", 0.0, 1)?, mtp);
            assert_eq!(
                resolve(Some(mode), Some("invalid"), "mtp", 0.0, 0)?,
                GenerationMode::Greedy
            );
            assert_eq!(
                resolve(Some(mode), None, "auto", 0.7, 1)?,
                GenerationMode::Sampled
            );
            assert_eq!(
                resolve(Some(mode), None, "off", 0.0, 1)?,
                GenerationMode::Greedy
            );
            assert_eq!(
                resolve(Some(mode), None, "dflash", 0.0, 1)?.decode_path(),
                "dflash"
            );
        }
        Ok(())
    }

    #[test]
    fn explicit_ar_overrides_both_suffix_modes() -> Result<()> {
        for mode in ["only", "hybrid"] {
            let lookup = |name: &str| match name {
                crate::runtime_flags::QWEN4_SUFFIX_ENV => Some(mode.into()),
                "SARAGOSSA_RUST_MTP_DECODE" => Some("0".into()),
                _ => None,
            };
            for depth in [0, 1] {
                assert_eq!(greedy_mode(lookup, depth)?, GenerationMode::Greedy);
                assert_eq!(
                    validate_speculation(lookup, 0.0, depth)?,
                    GenerationMode::Greedy
                );
            }
        }
        Ok(())
    }

    #[test]
    fn explicit_dflash_requires_a_draft_and_greedy_decoding() -> Result<()> {
        let resolve = |path: Option<&str>, temperature| {
            validate_speculation(
                |name| match name {
                    "speculation.mode" => Some("dflash".into()),
                    crate::runtime_flags::DFLASH_DRAFT_DIR_ENV => path.map(str::to_owned),
                    "SARAGOSSA_RUST_MTP_DECODE" => Some("0".into()),
                    _ => None,
                },
                temperature,
                0,
            )
        };
        for path in [None, Some(""), Some("0")] {
            assert!(resolve(path, 0.0)
                .unwrap_err()
                .to_string()
                .contains("--draft-model"));
        }
        let mode = resolve(Some("draft model"), 0.0)?;
        assert_eq!(
            mode,
            GenerationMode::DFlash {
                draft_model: "draft model".into()
            }
        );
        assert_eq!(mode.decode_path(), "dflash");
        for temperature in [f32::EPSILON / 2.0, 0.7] {
            assert!(resolve(Some("draft"), temperature)
                .unwrap_err()
                .to_string()
                .contains("temperature"));
        }
        Ok(())
    }

    #[test]
    fn resolved_mtp_flag_takes_precedence_over_profile_off() -> Result<()> {
        let resolve = |mtp: Option<&str>| {
            validate_speculation(
                |name| match name {
                    "speculation.mode" => Some("off".into()),
                    "SARAGOSSA_RUST_MTP_DECODE" => mtp.map(str::to_owned),
                    _ => None,
                },
                0.0,
                1,
            )
        };
        assert_eq!(resolve(None)?, GenerationMode::Greedy);
        assert_eq!(
            resolve(Some("1"))?,
            GenerationMode::Speculative { depth: 1 }
        );
        // Explicit CLI off forces the resolved flag to zero.
        assert_eq!(resolve(Some("0"))?, GenerationMode::Greedy);
        Ok(())
    }

    #[test]
    fn only_explicit_dflash_selects_the_draft() -> Result<()> {
        for mode in ["off", "auto", "mtp"] {
            let resolve = |temperature, depth| {
                validate_speculation(
                    |name| match name {
                        "speculation.mode" => Some(mode.into()),
                        crate::runtime_flags::DFLASH_DRAFT_DIR_ENV => Some("unused".into()),
                        _ => None,
                    },
                    temperature,
                    depth,
                )
            };
            let greedy = resolve(0.0, DEFAULT_MTP_DEPTH)?;
            assert_eq!(
                greedy,
                if mode == "off" {
                    GenerationMode::Greedy
                } else {
                    GenerationMode::Speculative { depth: 1 }
                }
            );
            assert_eq!(resolve(0.0, 0)?, GenerationMode::Greedy);
            assert_eq!(resolve(0.7, 1)?, GenerationMode::Sampled);
            assert_eq!(resolve(0.7, 1)?.decode_path(), "ar");
        }
        assert_eq!(
            validate_speculation(
                |name| (name == "SARAGOSSA_RUST_MTP_DECODE").then(|| "0".into()),
                0.0,
                1
            )?,
            GenerationMode::Greedy
        );
        for path in ["", "0", "draft model"] {
            let result = validate_speculation(
                |name| (name == crate::runtime_flags::DFLASH_DRAFT_DIR_ENV).then(|| path.into()),
                0.0,
                1,
            );
            assert_eq!(result.is_ok(), path != "draft model");
        }
        Ok(())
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
            stop_sequences: vec![vec![], vec![2, 3]],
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
        for budget in [0, 1, 7, 8, 9, 128] {
            for cancel_at in [1, 3, 8, 9, 129] {
                let mut output = GeneratedTokens::new(&options, budget);
                let mut streamed = Vec::new();
                for token in 1..=129 {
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
