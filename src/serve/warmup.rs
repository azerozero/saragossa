//! Decoder warmup when a served model is loaded.

use std::time::{Duration, Instant};

use saragossa::{CausalDecoder, ModelAssets};

use super::error::{ServeError, ServeResult};
use crate::RuntimeKind;

const WARMUP_PROMPT: &str = "warmup";
const DEFAULT_WARMUP_PASSES: usize = 2;
const DEFAULT_WARMUP_PROMPT_TOKENS: usize = 32;
const MTP_WARMUP_TOKENS: usize = 4;

/// Keeps loaded weights available if cooling prevents the optional warmup.
pub(super) fn best_effort(
    model_id: &str,
    warmup: impl FnOnce() -> ServeResult<()>,
) -> ServeResult<()> {
    match warmup() {
        Err(ServeError::Inference(saragossa::InferError::ThermalPaused)) => {
            serve_log!(
                "saragossa serve warning: warmup model={model_id} skipped: {}; continuing without warmup",
                saragossa::InferError::ThermalPaused
            );
            Ok(())
        }
        result => result,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WarmupConfig {
    passes: usize,
    prompt_tokens: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WarmupReport {
    elapsed: Duration,
    passes: usize,
    prompt_tokens: usize,
}

/// Warms up a Metal decoder with a short prompt.
///
/// # Errors
///
/// Returns an error if encoding or a warmup prefill fails.
pub(super) fn decoder(
    decoder: &mut CausalDecoder,
    assets: &ModelAssets,
    backend: RuntimeKind,
    model_id: &str,
) -> ServeResult<()> {
    let _warmup = saragossa::runtime_flags::StateSnapshotWarmup::enter();
    let Some(config) = config_from_env(backend) else {
        return Ok(());
    };
    let prompt = assets.encode_prompt_with_special(WARMUP_PROMPT)?;
    let prompt = prompt
        .into_iter()
        .map(|id| {
            usize::try_from(id).map_err(|_| {
                ServeError::args(format!("warmup token out of range for this platform: {id}"))
            })
        })
        .collect::<ServeResult<Vec<_>>>()?;

    #[cfg(gpu_metal)]
    let warmup_prompt = &prompt[..prompt.len().min(config.prompt_tokens)];
    // Builds and frees the weights layer by layer before the first prefill,
    // which would otherwise materialize all the Metal buffers with the CPU copy intact.
    #[cfg(gpu_metal)]
    let _ = decoder.warmup_and_release_cpu_weights(warmup_prompt)?;
    let report = run(config, &prompt, |tokens| {
        let _ = decoder.prefill_cache_uncached(tokens)?;
        Ok(())
    })?;
    serve_log!(
        "saragossa serve warmup model={model_id} passes={} prompt_tokens={} elapsed_ms={}",
        report.passes,
        report.prompt_tokens,
        report.elapsed.as_millis()
    );
    Ok(())
}

/// Warms up the Metal MTP lane with four tokens.
///
/// # Errors
///
/// Returns an error if encoding or MTP generation fails.
pub(super) fn mtp_decoder(
    decoder: &CausalDecoder,
    assets: &ModelAssets,
    backend: RuntimeKind,
    model_id: &str,
) -> ServeResult<()> {
    let _warmup = saragossa::runtime_flags::StateSnapshotWarmup::enter();
    if backend != RuntimeKind::Metal {
        return Ok(());
    }
    let prompt = assets
        .encode_prompt_with_special(WARMUP_PROMPT)?
        .into_iter()
        .map(|id| {
            usize::try_from(id).map_err(|_| {
                ServeError::args(format!(
                    "MTP warmup token out of range for this platform: {id}"
                ))
            })
        })
        .collect::<ServeResult<Vec<_>>>()?;
    if prompt.is_empty() {
        return Err(ServeError::args("empty token prompt for the MTP warmup"));
    }
    let options = saragossa::GenerationOptions {
        stop_token_ids: assets.stop_token_ids(),
        ..saragossa::GenerationOptions::default()
    };
    let started = Instant::now();
    let _ = decoder.generate_greedy_mtp_batched_with_options(
        &prompt,
        MTP_WARMUP_TOKENS,
        &options,
        super::mtp::max_draft_tokens(),
    )?;
    serve_log!(
        "saragossa serve warmup MTP model={model_id} tokens={MTP_WARMUP_TOKENS} elapsed_ms={}",
        started.elapsed().as_millis()
    );
    Ok(())
}

fn config_from_env(backend: RuntimeKind) -> Option<WarmupConfig> {
    warmup_config(
        backend,
        saragossa::runtime_flags::env_var("SARAGOSSA_RUST_WARMUP").as_deref(),
        positive_env_usize("SARAGOSSA_RUST_WARMUP_PASSES", DEFAULT_WARMUP_PASSES),
        positive_env_usize(
            "SARAGOSSA_RUST_WARMUP_PROMPT_TOKENS",
            DEFAULT_WARMUP_PROMPT_TOKENS,
        ),
    )
}

fn warmup_config(
    backend: RuntimeKind,
    enabled_value: Option<&str>,
    passes: usize,
    prompt_tokens: usize,
) -> Option<WarmupConfig> {
    if backend != RuntimeKind::Metal || warmup_disabled(enabled_value) {
        return None;
    }
    Some(WarmupConfig {
        passes,
        prompt_tokens,
    })
}

fn warmup_disabled(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        value == "0" || value.eq_ignore_ascii_case("false") || value.eq_ignore_ascii_case("off")
    })
}

fn positive_env_usize(name: &str, default: usize) -> usize {
    saragossa::runtime_flags::env_var(name)
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

fn run(
    config: WarmupConfig,
    prompt: &[usize],
    mut prefill: impl FnMut(&[usize]) -> ServeResult<()>,
) -> ServeResult<WarmupReport> {
    if prompt.is_empty() {
        return Err(ServeError::args("empty token prompt for the serve warmup"));
    }
    let started = Instant::now();
    let prompt = &prompt[..prompt.len().min(config.prompt_tokens)];
    for _ in 0..config.passes {
        prefill(prompt)?;
    }
    Ok(WarmupReport {
        elapsed: started.elapsed(),
        passes: config.passes,
        prompt_tokens: prompt.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thermal_pause_skips_warmup_but_other_failures_propagate() {
        let thermal = saragossa::InferError::ThermalPaused;
        assert!(best_effort("fixture", || Err(thermal.into())).is_ok());
        assert!(best_effort("fixture", || Ok(())).is_ok());
        let config = saragossa::InferError::Config("fixture".into());
        assert!(matches!(
            best_effort("fixture", || Err(config.into())),
            Err(ServeError::Inference(saragossa::InferError::Config(_)))
        ));
    }

    #[test]
    fn warmup_is_metal_only_and_honors_kill_switch() {
        assert_eq!(
            warmup_config(RuntimeKind::Cpu, None, 2, 32),
            None,
            "the CPU must never run the warmup"
        );
        for disabled in ["0", "false", "FALSE", "off", "OFF"] {
            assert_eq!(
                warmup_config(RuntimeKind::Metal, Some(disabled), 2, 32),
                None,
                "kill-switch {disabled} must disable the warmup"
            );
        }
        assert!(warmup_config(RuntimeKind::Metal, None, 2, 32).is_some());
        assert!(warmup_config(RuntimeKind::Metal, Some("1"), 2, 32).is_some());
    }

    #[test]
    fn warmup_runs_every_pass_on_the_short_prompt() {
        let config = WarmupConfig {
            passes: 3,
            prompt_tokens: 2,
        };
        let mut seen = Vec::new();

        let report = run(config, &[10, 11, 12], |tokens| {
            seen.push(tokens.to_vec());
            Ok(())
        })
        .expect("invariant: dummy prefill cannot fail");

        assert_eq!(seen, vec![vec![10, 11], vec![10, 11], vec![10, 11]]);
        assert_eq!(report.passes, 3);
        assert_eq!(report.prompt_tokens, 2);
    }
}
