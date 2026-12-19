//! MTP decode policy shared by the CLI, `run` and `serve`.

#[cfg(feature = "serve")]
use std::time::Duration;

#[cfg(feature = "serve")]
use saragossa::{GenerationOutput, GenerationTimings, SpeculativeOutput};

#[cfg(feature = "serve")]
use super::protocol::{ChatCompletionRequest, ResponseFormatMode};

use saragossa::ModelAssets;

const MTP_DECODE_ENV: &str = "SARAGOSSA_RUST_MTP_DECODE";
const MTP_MAX_DRAFT_ENV: &str = "SARAGOSSA_RUST_MTP_MAX_DRAFT";

/// Olala's resident loader has no speculative decoding path.
pub(crate) fn require_olala_ar() -> saragossa::Result<()> {
    if matches!(
        saragossa::runtime_flags::env_var("speculation.mode").as_deref(),
        Some("mtp" | "dflash")
    ) || saragossa::runtime_flags::dflash_draft_dir().is_some()
        || saragossa::runtime_flags::mtp_sidecar_override().is_some()
    {
        return Err(saragossa::InferError::Config(
            "Olala does not support MTP or DFlash; use --speculation off or auto \
             without draft-model or mtp-sidecar settings"
                .into(),
        ));
    }
    serve_log!("saragossa speculation: off (Olala uses autoregressive decoding)");
    Ok(())
}

/// Enforces an explicit DFlash request before loading or warming speculative weights.
pub(crate) fn require_dflash_path(mtp_active: bool) -> saragossa::Result<()> {
    if saragossa::runtime_flags::dflash_required()
        && (!mtp_active || !cfg!(all(gpu_metal, feature = "devtools")))
    {
        return Err(saragossa::InferError::Config(
            "speculation mode dflash requires Metal, a binary with devtools, an active MTP \
             head and supported generation options; use --mtp-sidecar PATH for a matching \
             MoE head, enable SARAGOSSA_RUST_MTP_DECODE, or select --speculation auto"
                .into(),
        ));
    }
    if !mtp_active {
        let reason = if decode_enabled(saragossa::runtime_flags::env_var(MTP_DECODE_ENV).as_deref())
        {
            "no supported MTP path for this model/request"
        } else {
            "requested"
        };
        serve_log!("saragossa speculation: off ({reason})");
    } else if !cfg!(all(gpu_metal, feature = "devtools")) {
        serve_log!("saragossa speculation: mtp (dflash: requires Metal and devtools)");
    }
    Ok(())
}

/// Tells whether the model can automatically load its MTP head.
///
/// Logs the choice: the MTP head selected, or the reason for the AR decode.
pub(crate) fn active_for(assets: &ModelAssets, backend: crate::RuntimeKind) -> bool {
    let flag = saragossa::runtime_flags::env_var(MTP_DECODE_ENV);
    let reason = if decode_enabled(flag.as_deref()) {
        inactive_reason(
            &assets.config,
            &assets.mtp,
            backend,
            saragossa::runtime_flags::mtp_sidecar_override().as_deref(),
        )
    } else {
        Some("disabled by SARAGOSSA_RUST_MTP_DECODE")
    };
    let Some(reason) = reason else {
        let head = if assets.mtp.embedded {
            "embedded head".to_string()
        } else {
            assets
                .mtp
                .path
                .as_ref()
                .map_or_else(String::new, |path| format!("sidecar {}", path.display()))
        };
        serve_log!("saragossa MTP: {head} (speculative decoding)");
        return true;
    };
    let dflash = saragossa::runtime_flags::dflash_draft_dir().is_some();
    serve_log!(
        "saragossa MTP inactive model_dir={} reason={reason}{} : AR decode{}",
        assets.model_dir.display(),
        if dflash {
            " (DFlash drafter ignored, reachable only through the MTP path)"
        } else {
            ""
        },
        if flag.is_some_and(|value| !decode_enabled(Some(&value))) {
            ""
        } else if assets.config.is_moe() {
            ", possible gain with an MTP head designated by SARAGOSSA_RUST_MTP_SIDECAR"
        } else {
            ", possible gain with mtp.safetensors in the model directory"
        }
    );
    false
}

/// An MoE trunk only enables MTP with a head explicitly designated by
/// `SARAGOSSA_RUST_MTP_SIDECAR` (the official 35B-A3B head, qualified in
/// greedy): no silently detected MoE sidecar has passed these gates.
#[cfg(test)]
fn supports_model(
    config: &saragossa::ModelConfig,
    mtp: &saragossa::MtpWeightsInfo,
    backend: crate::RuntimeKind,
    explicit_sidecar: Option<&std::path::Path>,
) -> bool {
    inactive_reason(config, mtp, backend, explicit_sidecar).is_none()
}

/// Reason why MTP stays inactive, `None` if it is admitted.
fn inactive_reason(
    config: &saragossa::ModelConfig,
    mtp: &saragossa::MtpWeightsInfo,
    backend: crate::RuntimeKind,
    explicit_sidecar: Option<&std::path::Path>,
) -> Option<&'static str> {
    if backend != crate::RuntimeKind::Metal {
        Some("non-Metal backend")
    } else if mtp.path.is_none() || !mtp.is_available() {
        Some("no MTP head (neither sidecar nor mtp.* tensors in a shard)")
    } else if config.is_moe()
        && explicit_sidecar.is_none_or(|path| mtp.path.as_deref() != Some(path))
    {
        Some("MoE trunk without SARAGOSSA_RUST_MTP_SIDECAR")
    } else {
        None
    }
}

/// Is sampled MTP admitted for this model? Disabled on an MoE trunk:
/// 0.94 to 0.99x the AR measured (gate G5, docs/perf/mtp-pairwise.md), so these
/// requests stay on AR. Elsewhere, kill-switch
/// `SARAGOSSA_RUST_MTP_SAMPLED=0`.
pub(crate) fn sampled_for(config: &saragossa::ModelConfig) -> bool {
    saragossa::runtime_flags::mtp_sampled_enabled() && !config.is_moe()
}

/// Temperature admitted by the MTP decode: greedy, or any finite strictly
/// positive temperature when lossless sampling is enabled
/// (see [`sampled_for`], resolved by the caller for its model).
fn temperature_supported(temperature: f32, sampled: bool) -> bool {
    temperature.abs() <= f32::EPSILON || (sampled && temperature.is_finite() && temperature > 0.0)
}

/// MTP verifies unconstrained greedy and, by default, sampling
/// (lossless accept/reject) when `sampled` (see [`sampled_for`]) admits it. Stop
/// sequences are honored by the MTP core as by DFlash (output of
/// the AR, sequence included).
///
/// NOTE: a text stop is tokenized on its own (`LoadedModel::stop_sequences`);
/// if the model writes it with another split, the stop on ids is missed and the
/// serve text filter strips it and stops the decode, streamed or not.
pub(crate) fn supports_options(options: &saragossa::GenerationOptions, sampled: bool) -> bool {
    temperature_supported(options.temperature, sampled) && options.token_constraint.is_none()
}

/// Tells whether a request must take the MTP path.
#[cfg(feature = "serve")]
pub(super) fn routes_request(
    request: &ChatCompletionRequest,
    response_format: ResponseFormatMode,
    sampled: bool,
) -> bool {
    matches!(response_format, ResponseFormatMode::Text)
        && request
            .temperature
            .is_none_or(|temperature| temperature_supported(temperature, sampled))
}

/// Returns the MTP draft depth, with a strict minimum of one.
///
/// Default 2 since 2026-10-15: cap of the adaptive depth (PW04,
/// pairwise campaign). `SARAGOSSA_RUST_MTP_MAX_DRAFT=1` restores D1.
pub(crate) fn max_draft_tokens() -> usize {
    saragossa::runtime_flags::env_var(MTP_MAX_DRAFT_ENV)
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(2)
}

/// Converts the speculative metrics to the server metrics contract.
#[cfg(feature = "serve")]
pub(super) fn into_generation_output(
    output: SpeculativeOutput,
    elapsed: Duration,
) -> GenerationOutput {
    let prefill = elapsed.saturating_sub(output.loop_duration);
    let decode_tokens = output.tokens.len();
    GenerationOutput {
        tokens: output.tokens,
        timings: GenerationTimings {
            prefill,
            decode: output.loop_duration,
            decode_tokens,
        },
    }
}

fn decode_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|value| {
        let value = value.trim();
        value == "0" || value.eq_ignore_ascii_case("false") || value.eq_ignore_ascii_case("off")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "serve")]
    fn request(json: &str) -> ChatCompletionRequest {
        serde_json::from_str(json).expect("invariant: valid test request")
    }

    #[test]
    fn model_requires_dense_config_and_detected_head() {
        let mut config: saragossa::ModelConfig = serde_json::from_value(serde_json::json!({
            "model_type": "qwen3_5_text", "hidden_size": 2, "num_hidden_layers": 1,
            "num_attention_heads": 1, "num_key_value_heads": 1,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "vocab_size": 3
        }))
        .expect("invariant: valid test configuration");
        let mut mtp = saragossa::MtpWeightsInfo::default();
        // Neither sidecar nor embedded tensors: the reason for the warning.
        assert!(
            inactive_reason(&config, &mtp, crate::RuntimeKind::Metal, None)
                .is_some_and(|reason| reason.starts_with("no MTP head"))
        );
        mtp.path = Some("mtp.safetensors".into());
        assert!(!supports_model(
            &config,
            &mtp,
            crate::RuntimeKind::Metal,
            None
        ));
        mtp.has_mtp_tensors = true;
        assert!(!supports_model(
            &config,
            &mtp,
            crate::RuntimeKind::Metal,
            None
        ));
        mtp.has_fc_weight = true;
        assert!(supports_model(
            &config,
            &mtp,
            crate::RuntimeKind::Metal,
            None
        ));
        assert!(!supports_model(
            &config,
            &mtp,
            crate::RuntimeKind::Cpu,
            None
        ));
        config.num_experts = Some(8);
        assert!(!supports_model(
            &config,
            &mtp,
            crate::RuntimeKind::Metal,
            None
        ));
        // MoE trunk: only with the explicitly designated head.
        let explicit = std::path::Path::new("mtp.safetensors");
        let other = std::path::Path::new("other.safetensors");
        assert!(supports_model(
            &config,
            &mtp,
            crate::RuntimeKind::Metal,
            Some(explicit)
        ));
        assert!(!supports_model(
            &config,
            &mtp,
            crate::RuntimeKind::Metal,
            Some(other)
        ));
        assert!(!sampled_for(&config));
        config.num_experts = None;
        config.model_type = "qwen3_moe".into();
        assert!(!supports_model(
            &config,
            &mtp,
            crate::RuntimeKind::Metal,
            None
        ));
        config.model_type = "qwen3_5_text".into();
        mtp.path = None;
        assert!(!supports_model(
            &config,
            &mtp,
            crate::RuntimeKind::Metal,
            None
        ));
    }

    #[test]
    fn options_require_finite_greedy_temperature() {
        let mut options = saragossa::GenerationOptions {
            temperature: 0.0,
            ..Default::default()
        };
        assert!(supports_options(&options, false));
        assert!(supports_options(&options, true));
        for temperature in [0.7, -0.7, f32::NAN, f32::INFINITY] {
            options.temperature = temperature;
            assert!(!supports_options(&options, false));
        }
        options.temperature = 0.7;
        assert!(supports_options(&options, true));
        for temperature in [-0.7, f32::NAN, f32::INFINITY] {
            options.temperature = temperature;
            assert!(!supports_options(&options, true));
        }
    }

    #[test]
    #[cfg(feature = "serve")]
    fn request_routing_follows_sampled_opt_in() {
        let sampled = request(r#"{"model":"m","messages":[],"temperature":0.7}"#);
        assert!(!routes_request(&sampled, ResponseFormatMode::Text, false));
        assert!(routes_request(&sampled, ResponseFormatMode::Text, true));
        let negative = request(r#"{"model":"m","messages":[],"temperature":-0.7}"#);
        assert!(!routes_request(&negative, ResponseFormatMode::Text, true));
        let greedy = request(r#"{"model":"m","messages":[],"temperature":0}"#);
        assert!(routes_request(&greedy, ResponseFormatMode::Text, false));
    }

    #[test]
    fn options_accept_custom_stop_sequences() {
        let options = saragossa::GenerationOptions {
            temperature: 0.0,
            stop_sequences: vec![vec![1, 2]],
            ..Default::default()
        };
        assert!(supports_options(&options, false));
        let sampled = saragossa::GenerationOptions {
            temperature: 0.7,
            ..options
        };
        assert!(supports_options(&sampled, true));
    }

    #[test]
    fn options_reject_guided_greedy() {
        struct Constraint;
        impl saragossa::guided::TokenConstraint for Constraint {
            fn mask_logits(&self, _: &mut [f32]) -> saragossa::Result<()> {
                Ok(())
            }
            fn accept_token(&self, _: usize) -> saragossa::Result<()> {
                Ok(())
            }
            fn is_finished(&self) -> bool {
                false
            }
        }
        let options = saragossa::GenerationOptions {
            temperature: 0.0,
            token_constraint: Some(std::sync::Arc::new(Constraint)),
            ..Default::default()
        };
        assert!(!supports_options(&options, true));
    }

    #[test]
    fn mtp_is_auto_on_except_for_explicit_kill_switch() {
        assert!(decode_enabled(None));
        assert!(decode_enabled(Some("1")));
        for value in ["0", " false ", "OFF"] {
            assert!(!decode_enabled(Some(value)), "{value} must disable MTP");
        }
    }

    #[test]
    #[cfg(feature = "serve")]
    fn routing_accepts_only_unguided_greedy_requests() {
        let absent = request(r#"{"model":"m","messages":[]}"#);
        let zero = request(r#"{"model":"m","messages":[],"temperature":0}"#);
        let sampled = request(r#"{"model":"m","messages":[],"temperature":0.7}"#);
        let negative = request(r#"{"model":"m","messages":[],"temperature":-0.7}"#);

        assert!(routes_request(&absent, ResponseFormatMode::Text, false));
        assert!(routes_request(&zero, ResponseFormatMode::Text, false));
        assert!(!routes_request(&sampled, ResponseFormatMode::Text, false));
        assert!(!routes_request(&negative, ResponseFormatMode::Text, false));
        assert!(!routes_request(
            &zero,
            ResponseFormatMode::JsonObject,
            false
        ));
        assert!(!routes_request(&zero, ResponseFormatMode::JsonLines, true));
    }
}
