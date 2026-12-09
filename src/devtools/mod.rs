//! Diagnostic harnesses and loaders that sit outside the nominal engine.

pub mod convert;
pub mod dflash;
pub mod kl_eval;
pub mod kl_ref;
pub(crate) mod layer_dump;
pub mod paired;
#[cfg(gpu_metal)]
mod pairwise;

use std::time::{Duration, Instant};

pub use dflash::{
    dflash_beats_mtp, first_loadable, load_dflash_draft_for_target,
    load_dflash_draft_weights_for_target, load_dflash_draft_weights_quantized,
    resolve_dflash_draft, DFlashAttentionWeights, DFlashCodebook, DFlashConv, DFlashDraft,
    DFlashDraftInfo, DFlashDraftLayer, DFlashQuant, DFlashSelector, DraftResolution,
    DFLASH_DRAFT_DIR_ENV, DFLASH_SIBLING_DIR, DFLASH_SKIPPED_NOTE,
};

use crate::runtime_flags::env_flag;
use crate::{CausalDecoder, GenerationOptions, InferError, ModelAssets, Result};

pub fn mtp_acceptance_enabled() -> bool {
    env_flag("SARAGOSSA_RUST_MTP_ACCEPTANCE", false)
}

pub fn dflash_acceptance_enabled() -> bool {
    env_flag("SARAGOSSA_RUST_DFLASH_ACCEPTANCE", false)
}

pub fn lightbatch_acceptance_enabled() -> bool {
    env_flag("SARAGOSSA_RUST_LIGHTBATCH_ACCEPTANCE", false)
}

#[cfg(gpu_metal)]
pub fn resident_linear_xray_enabled() -> bool {
    env_flag("SARAGOSSA_RUST_RESIDENT_LINEAR_XRAY", false)
}

/// Light-batch acceptance harness (E2.1): per-stream byte-identity oracle.
///
/// Decodes each prompt ALONE (reference, production API), then both in light-batch
/// M=2; each stream of the batch must produce EXACTLY the tokens of its solo run.
/// Throughputs are indicative (the GPU may be shared): draw no performance
/// conclusion without an idle GPU.
#[allow(
    clippy::too_many_arguments,
    reason = "diagnostic harness: inputs, options and measured durations stay visible at the call site"
)]
pub fn run_lightbatch_acceptance(
    assets: &ModelAssets,
    decoder: &CausalDecoder,
    prompt_a: &[usize],
    prompt_b: &[usize],
    max_tokens: usize,
    options: &GenerationOptions,
    load_elapsed: Duration,
    warmup_elapsed: Duration,
) -> Result<()> {
    if let Some(streams) = lightbatch_streams() {
        return run_lightbatch_streams(decoder, prompt_a, prompt_b, streams, max_tokens, options);
    }
    let solo_a = decoder.generate_greedy_timed_with_options(prompt_a, max_tokens, options)?;
    let solo_b = decoder.generate_greedy_timed_with_options(prompt_b, max_tokens, options)?;
    let batch_started = Instant::now();
    let batch = decoder.generate_greedy_lightbatch_with_options(
        &[prompt_a.to_vec(), prompt_b.to_vec()],
        max_tokens,
        options,
    )?;
    let batch_elapsed = batch_started.elapsed();
    let [batch_a, batch_b] = batch.as_slice() else {
        return Err(InferError::Dimension(format!(
            "light-batch expected 2 streams, got {}",
            batch.len()
        )));
    };
    let tokens_equal_a = batch_a.tokens == solo_a.tokens;
    let tokens_equal_b = batch_b.tokens == solo_b.tokens;
    for (label, output) in [("A", batch_a), ("B", batch_b)] {
        let generated = output
            .tokens
            .iter()
            .copied()
            .map(checked_generated_token)
            .collect::<Result<Vec<_>>>()?;
        let text = assets.decode_tokens(&generated, true)?;
        println!("--- stream {label} ---");
        println!("{}", text.trim());
    }

    let tok_s = |tokens: usize, seconds: f64| {
        if seconds > 0.0 {
            tokens as f64 / seconds
        } else {
            0.0
        }
    };
    // Batch decode wall time = total time minus the prefills (valid for
    // time-slicing as well as for the duo step, where each stream counts the shared step).
    let batch_decode = batch_elapsed
        .saturating_sub(batch_a.timings.prefill)
        .saturating_sub(batch_b.timings.prefill);
    let batch_tokens = batch_a.timings.decode_tokens + batch_b.timings.decode_tokens;
    eprintln!(
        "lightbatch_acceptance tokens_equal_a={} tokens_equal_b={} generated_a={} generated_b={} \
         solo_a_decode_tok_s={:.3} solo_b_decode_tok_s={:.3} \
         batch_eff_a_tok_s={:.3} batch_eff_b_tok_s={:.3} batch_agg_tok_s={:.3} \
         load_ms={} warmup_ms={} (indicative throughputs: measure with the GPU idle)",
        tokens_equal_a,
        tokens_equal_b,
        batch_a.tokens.len(),
        batch_b.tokens.len(),
        tok_s(
            solo_a.timings.decode_tokens,
            solo_a.timings.decode.as_secs_f64()
        ),
        tok_s(
            solo_b.timings.decode_tokens,
            solo_b.timings.decode.as_secs_f64()
        ),
        tok_s(batch_a.timings.decode_tokens, batch_decode.as_secs_f64()),
        tok_s(batch_b.timings.decode_tokens, batch_decode.as_secs_f64()),
        tok_s(batch_tokens, batch_decode.as_secs_f64()),
        load_elapsed.as_millis(),
        warmup_elapsed.as_millis(),
    );
    if !tokens_equal_a || !tokens_equal_b {
        return Err(InferError::Config(
            "light-batch oracle failed: a stream of the batch diverges from its solo run"
                .to_string(),
        ));
    }
    Ok(())
}

/// Number of streams of the multi-stream harness (`SARAGOSSA_RUST_LIGHTBATCH_STREAMS=N`,
/// N >= 1); absent or invalid selects the historical two-stream harness.
fn lightbatch_streams() -> Option<usize> {
    crate::runtime_flags::env_var("SARAGOSSA_RUST_LIGHTBATCH_STREAMS")
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|streams| *streams >= 1)
}

/// Index of the first token where `batch` leaves `solo` (`None` if identical).
fn first_divergence(batch: &[usize], solo: &[usize]) -> Option<usize> {
    if batch == solo {
        return None;
    }
    Some(
        batch
            .iter()
            .zip(solo)
            .position(|(left, right)| left != right)
            .unwrap_or(batch.len().min(solo.len())),
    )
}

/// Multi-stream harness: stream `i` decodes `prompt_{i % 2}` stripped of its first `i`
/// first tokens (all `prompt_a` with `SARAGOSSA_RUST_LIGHTBATCH_SAME_PROMPT=1`).
/// Each stream is first decoded alone (production reference), then all together;
/// each shared step is timed once with its active width.
///
/// Gain = sum of solo decode times / batch decode time. Fails if the
/// dense multi-stream step did not run (N >= 2) or if streams with an identical prompt
/// diverge from each other; differences from solo are reported (near-ties are possible).
fn run_lightbatch_streams(
    decoder: &CausalDecoder,
    prompt_a: &[usize],
    prompt_b: &[usize],
    streams: usize,
    max_tokens: usize,
    options: &GenerationOptions,
) -> Result<()> {
    let same_prompt = env_flag("SARAGOSSA_RUST_LIGHTBATCH_SAME_PROMPT", false);
    let prompts = (0..streams)
        .map(|stream| {
            let (base, skip) = match (same_prompt, stream % 2) {
                (true, _) => (prompt_a, 0),
                (false, 0) => (prompt_a, stream),
                (false, _) => (prompt_b, stream),
            };
            base.get(skip..)
                .filter(|prompt| !prompt.is_empty())
                .map(<[usize]>::to_vec)
                .ok_or_else(|| {
                    InferError::Dimension(format!(
                        "stream {stream}: prompt of {} tokens is too short to drop {skip}",
                        base.len()
                    ))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut solos = Vec::with_capacity(streams);
    for prompt in &prompts {
        solos.push(decoder.generate_greedy_timed_with_options(prompt, max_tokens, options)?);
    }
    let budgets = vec![max_tokens; streams];
    let (batch, profile) =
        decoder.generate_greedy_lightbatch_profiled(&prompts, &budgets, options)?;

    let batch_decode: Duration = profile.steps.iter().map(|(_, elapsed)| *elapsed).sum();
    let solo_decode: Duration = solos.iter().map(|solo| solo.timings.decode).sum();
    let batch_tokens: usize = batch
        .iter()
        .map(|output| output.timings.decode_tokens)
        .sum();
    let solo_tokens: usize = solos.iter().map(|solo| solo.timings.decode_tokens).sum();
    let per_second = |tokens: usize, elapsed: Duration| {
        let seconds = elapsed.as_secs_f64();
        if seconds > 0.0 {
            tokens as f64 / seconds
        } else {
            0.0
        }
    };
    for (stream, (output, solo)) in batch.iter().zip(&solos).enumerate() {
        eprintln!(
            "lightbatch_streams stream={stream} prompt_tokens={} generated={} solo_generated={} \
             first_divergence={} solo_decode_tok_s={:.3}",
            prompts[stream].len(),
            output.tokens.len(),
            solo.tokens.len(),
            first_divergence(&output.tokens, &solo.tokens)
                .map_or_else(|| "none".to_string(), |index| index.to_string()),
            per_second(solo.timings.decode_tokens, solo.timings.decode),
        );
    }
    let mut widths = std::collections::BTreeMap::<usize, (usize, Duration)>::new();
    for (width, elapsed) in &profile.steps {
        let entry = widths.entry(*width).or_default();
        entry.0 += 1;
        entry.1 += *elapsed;
    }
    let widths = widths
        .iter()
        .map(|(width, (count, elapsed))| {
            format!(
                "N{width}:{count}x{:.2}ms",
                elapsed.as_secs_f64() * 1000.0 / *count as f64
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    let gain = if batch_decode.is_zero() {
        0.0
    } else {
        solo_decode.as_secs_f64() / batch_decode.as_secs_f64()
    };
    let identical = batch
        .iter()
        .zip(&solos)
        .filter(|(output, solo)| output.tokens == solo.tokens)
        .count();
    let cross_identical = batch.iter().all(|output| output.tokens == batch[0].tokens);
    eprintln!(
        "lightbatch_streams streams={streams} same_prompt={same_prompt} multi_steps={} \
         steps={} widths=[{widths}] solo_agg_tok_s={:.3} batch_agg_tok_s={:.3} gain={gain:.3} \
         identical_to_solo={identical}/{streams} identical_across_streams={cross_identical}",
        profile.multi_steps,
        profile.steps.len(),
        per_second(solo_tokens, solo_decode),
        per_second(batch_tokens, batch_decode),
    );
    if streams >= 2 && profile.multi_steps == 0 {
        return Err(InferError::Config(
            "multi-stream harness: the dense multi-stream step did not run (time-slicing fallback)"
                .to_string(),
        ));
    }
    if same_prompt && !cross_identical {
        return Err(InferError::Config(
            "multi-stream harness: streams with an identical prompt diverge from each other"
                .to_string(),
        ));
    }
    Ok(())
}

pub fn run_mtp_acceptance(
    assets: &ModelAssets,
    decoder: &CausalDecoder,
    prompt_ids: &[usize],
    max_tokens: usize,
    options: &GenerationOptions,
    load_elapsed: Duration,
    warmup_elapsed: Duration,
) -> Result<()> {
    #[cfg(gpu_metal)]
    if env_flag("SARAGOSSA_RUST_PAIRWISE", false) {
        // Phase 7: the DFlash drafter is loaded only when the directory is set; MTP-only
        // campaigns stay unchanged.
        let draft = match crate::runtime_flags::env_var_os("SARAGOSSA_RUST_DFLASH_DRAFT_DIR") {
            Some(dir) => Some(load_dflash_draft_weights_quantized(
                &assets.config,
                std::path::PathBuf::from(dir),
                DFlashQuant::from_env()?,
            )?),
            None => None,
        };
        return pairwise::run(decoder, prompt_ids, max_tokens, options, draft.as_ref());
    }
    let max_draft = crate::runtime_flags::env_var("SARAGOSSA_RUST_MTP_MAX_DRAFT")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(2);
    // Reference AR: TIMED variant (same greedy tokens as
    // `generate_greedy_cached_with_options`, which delegates to this same function)
    // in order to expose the decode loop ALONE (`timings.decode`, excluding prefill/seed)
    // and make the AR throughput apples-to-apples comparable with the speculative throughput
    // (`spec.loop_duration`). The token SEQUENCE is unchanged: the
    // byte-identity oracle `tokens_equal` stays identical.
    let ar_started = Instant::now();
    let ar = decoder.generate_greedy_timed_with_options(prompt_ids, max_tokens, options)?;
    let ar_elapsed = ar_started.elapsed();
    let spec_started = Instant::now();
    let spec = decoder
        .generate_greedy_mtp_batched_with_options(prompt_ids, max_tokens, options, max_draft)?;
    let spec_elapsed = spec_started.elapsed();
    let tokens_equal = ar.tokens == spec.tokens;
    if !tokens_equal && crate::runtime_flags::env_var_os("SARAGOSSA_RUST_MTP_ORACLE_DUMP").is_some()
    {
        let first_diff = ar
            .tokens
            .iter()
            .zip(spec.tokens.iter())
            .position(|(left, right)| left != right);
        let diff_index = first_diff.unwrap_or_else(|| ar.tokens.len().min(spec.tokens.len()));
        let ar_token = ar.tokens.get(diff_index).copied();
        let spec_token = spec.tokens.get(diff_index).copied();
        eprintln!(
            "mtp_oracle_diff index={} ar={:?} spec={:?} ar_len={} spec_len={}",
            diff_index,
            ar_token,
            spec_token,
            ar.tokens.len(),
            spec.tokens.len()
        );
        let start = diff_index.saturating_sub(6);
        let end = diff_index
            .checked_add(7)
            .map(|value| value.min(ar.tokens.len().max(spec.tokens.len())))
            .unwrap_or_else(|| ar.tokens.len().max(spec.tokens.len()));
        eprintln!(
            "mtp_oracle_window ar={:?} spec={:?}",
            ar.tokens
                .get(start..end.min(ar.tokens.len()))
                .unwrap_or(&[]),
            spec.tokens
                .get(start..end.min(spec.tokens.len()))
                .unwrap_or(&[])
        );
    }
    let generated = spec
        .tokens
        .iter()
        .copied()
        .map(checked_generated_token)
        .collect::<Result<Vec<_>>>()?;
    let text = assets.decode_tokens(&generated, true)?;
    println!("{}", text.trim());

    // STANDARD speculative-decoding acceptance rate = accepted drafts /
    // proposed drafts (Leviathan/Chen). This is THE figure comparable to MTPLX
    // (`accepted_by_depth / drafted_by_depth`).
    let acceptance_rate = if spec.stats.proposed > 0 {
        spec.stats.accepted as f64 / spec.stats.proposed as f64
    } else {
        0.0
    };
    // NOTE: `avg_accepted_per_verify` = accepted / verification forwards. It
    // is NOT the acceptance rate: each accepted depth-1 step triggers ~2
    // forwards (verify + bonus), so this value is ~1/2 of the real rate even at
    // perfect acceptance. Kept for diagnostics, never as acceptance.
    let avg_accepted_per_verify = if spec.stats.verifications > 0 {
        spec.stats.accepted as f64 / spec.stats.verifications as f64
    } else {
        0.0
    };
    let spec_loop_ms = spec.loop_duration.as_millis();
    let spec_decode_tok_s = if spec.loop_duration.as_secs_f64() > 0.0 {
        spec.tokens.len() as f64 / spec.loop_duration.as_secs_f64()
    } else {
        0.0
    };
    // IN-LOOP AR throughput (decode loop only, `timings.decode`), same convention
    // as `spec_decode_tok_s` (tokens / loop duration, excluding prefill+seed).
    let ar_loop_ms = ar.timings.decode.as_millis();
    let ar_decode_tok_s = if ar.timings.decode.as_secs_f64() > 0.0 {
        ar.tokens.len() as f64 / ar.timings.decode.as_secs_f64()
    } else {
        0.0
    };
    // In-loop apples-to-apples ratio = the only honest figure for the PURE decode gain:
    // `ar_ms`/`spec_ms` include prefill and seed (fixed bias), so they cannot be used
    // to compare per-token speed.
    let inloop_speedup = if ar_decode_tok_s > 0.0 {
        spec_decode_tok_s / ar_decode_tok_s
    } else {
        0.0
    };
    eprintln!(
        "mtp_acceptance tokens_equal={} generated={} max_draft={} proposed={} accepted={} rejected={} acceptance_rate={:.3} verifications={} avg_accepted_per_verify={:.3} load_ms={} warmup_ms={} ar_ms={} spec_ms={} spec_loop_ms={} spec_decode_tok_s={:.3} ar_loop_ms={} ar_decode_tok_s={:.3} inloop_speedup={:.3}",
        tokens_equal,
        spec.tokens.len(),
        max_draft,
        spec.stats.proposed,
        spec.stats.accepted,
        spec.stats.rejected,
        acceptance_rate,
        spec.stats.verifications,
        avg_accepted_per_verify,
        load_elapsed.as_millis(),
        warmup_elapsed.as_millis(),
        ar_elapsed.as_millis(),
        spec_elapsed.as_millis(),
        spec_loop_ms,
        spec_decode_tok_s,
        ar_loop_ms,
        ar_decode_tok_s,
        inloop_speedup,
    );
    for position in 0..max_draft {
        let proposed = spec
            .stats
            .proposed_by_position
            .get(position)
            .copied()
            .unwrap_or(0);
        let accepted = spec
            .stats
            .accepted_by_position
            .get(position)
            .copied()
            .unwrap_or(0);
        let rate = if proposed > 0 {
            accepted as f64 / proposed as f64
        } else {
            0.0
        };
        eprintln!(
            "mtp_acceptance_pos{} proposed={} accepted={} rate={:.3}",
            position + 1,
            proposed,
            accepted,
            rate
        );
    }
    if options.temperature <= f32::EPSILON && !tokens_equal {
        return Err(InferError::Config(
            "AR==MTP oracle failed: tokens diverge in greedy mode".to_string(),
        ));
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "diagnostic harness: model, draft, options and measured durations stay visible at the call site"
)]
pub fn run_dflash_acceptance(
    assets: &ModelAssets,
    decoder: &CausalDecoder,
    draft: &DFlashDraft,
    prompt_ids: &[usize],
    max_tokens: usize,
    options: &GenerationOptions,
    load_elapsed: Duration,
    warmup_elapsed: Duration,
) -> Result<()> {
    let max_draft = crate::runtime_flags::env_var("SARAGOSSA_RUST_DFLASH_MAX_DRAFT")
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(draft.info.block_size);
    // The switch ends in the MTP loop: require the sidecar before starting,
    // rather than failing mid-generation.
    let switch_requested = crate::runtime_flags::env_var("SARAGOSSA_RUST_DFLASH_SWITCH_MIN")
        .and_then(|value| value.trim().parse::<f64>().ok())
        .is_some_and(|value| value > 0.0);
    if switch_requested && !decoder.has_mtp_head() {
        return Err(InferError::Config(
            "DFlash switch (SARAGOSSA_RUST_DFLASH_SWITCH_MIN) without a loaded MTP sidecar"
                .to_string(),
        ));
    }
    let reference_started = Instant::now();
    let reference = decoder
        .generate_greedy_dflash_reference_with_options(prompt_ids, max_tokens, options, draft)?;
    let reference_elapsed = reference_started.elapsed();
    // Resident drafter: Metal only; without Metal the harness keeps the CPU loop.
    let resident = cfg!(gpu_metal) && env_flag("SARAGOSSA_RUST_DFLASH_RESIDENT", false);
    let spec_started = Instant::now();
    #[cfg(gpu_metal)]
    let mut spec = if resident {
        decoder.generate_greedy_dflash_resident_with_options(
            prompt_ids, max_tokens, options, draft, max_draft,
        )?
    } else {
        decoder.generate_greedy_dflash_batched_with_options(
            prompt_ids, max_tokens, options, draft, max_draft,
        )?
    };
    #[cfg(not(gpu_metal))]
    let mut spec = decoder.generate_greedy_dflash_batched_with_options(
        prompt_ids, max_tokens, options, draft, max_draft,
    )?;
    let mut spec_elapsed = spec_started.elapsed();
    // Switch: the DFlash loop handed control back, the default MTP loop
    // finishes from prompt + generated (re-prefill included in the measured time).
    let mut fallback_ms = 0u128;
    if let Some(switched_at) = spec.stats.dflash_switched_at {
        // Same reading as `serve::mtp::max_draft_tokens`: strict minimum of one.
        let mtp_draft = crate::runtime_flags::env_var("SARAGOSSA_RUST_MTP_MAX_DRAFT")
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(2);
        let fallback_started = Instant::now();
        let mut fallback_prompt = prompt_ids.to_vec();
        fallback_prompt.extend_from_slice(&spec.tokens);
        let fallback = decoder.generate_greedy_mtp_batched_with_options(
            &fallback_prompt,
            max_tokens.saturating_sub(spec.tokens.len()),
            options,
            mtp_draft,
        )?;
        let fallback_elapsed = fallback_started.elapsed();
        fallback_ms = fallback_elapsed.as_millis();
        spec_elapsed += fallback_elapsed;
        spec.loop_duration += fallback_elapsed;
        spec.tokens.extend(fallback.tokens);
        spec.stats.proposed += fallback.stats.proposed;
        spec.stats.accepted += fallback.stats.accepted;
        spec.stats.rejected += fallback.stats.rejected;
        spec.stats.verifications += fallback.stats.verifications;
        spec.stats.dflash_switched_at = Some(switched_at);
    }
    let tokens_equal = reference == spec.tokens;
    let generated = spec
        .tokens
        .iter()
        .copied()
        .map(checked_generated_token)
        .collect::<Result<Vec<_>>>()?;
    let text = assets.decode_tokens(&generated, true)?;
    println!("{}", text.trim());

    let avg_accepted = if spec.stats.verifications > 0 {
        spec.stats.accepted as f64 / spec.stats.verifications as f64
    } else {
        0.0
    };
    eprintln!(
        "dflash_acceptance mode={} switched_at={} fallback_ms={} tokens_equal={} generated={} max_draft={} block_size={} proposed={} accepted={} rejected={} verifications={} avg_accepted_per_verify={:.3} load_ms={} warmup_ms={} ref_ms={} spec_ms={} spec_tok_s={:.1}",
        if resident { "resident" } else { "cpu" },
        spec.stats.dflash_switched_at.unwrap_or(0),
        fallback_ms,
        tokens_equal,
        spec.tokens.len(),
        max_draft,
        draft.info.block_size,
        spec.stats.proposed,
        spec.stats.accepted,
        spec.stats.rejected,
        spec.stats.verifications,
        avg_accepted,
        load_elapsed.as_millis(),
        warmup_elapsed.as_millis(),
        reference_elapsed.as_millis(),
        spec_elapsed.as_millis(),
        spec.tokens.len() as f64 / spec.loop_duration.as_secs_f64().max(1.0e-9),
    );
    for position in 0..max_draft.min(draft.info.block_size) {
        let proposed = spec
            .stats
            .proposed_by_position
            .get(position)
            .copied()
            .unwrap_or(0);
        let accepted = spec
            .stats
            .accepted_by_position
            .get(position)
            .copied()
            .unwrap_or(0);
        let rate = if proposed > 0 {
            accepted as f64 / proposed as f64
        } else {
            0.0
        };
        eprintln!(
            "dflash_acceptance_pos{} proposed={} accepted={} rate={:.3}",
            position + 1,
            proposed,
            accepted,
            rate
        );
    }
    if !tokens_equal {
        eprintln!(
            "dflash_acceptance_mismatch ref_prefix={} spec_prefix={}",
            token_prefix(&reference, 16),
            token_prefix(&spec.tokens, 16)
        );
        return Err(InferError::Config(
            "AR==DFlash oracle failed: tokens diverge in greedy mode".to_string(),
        ));
    }
    Ok(())
}

#[cfg(gpu_metal)]
pub fn run_resident_linear_xray(
    assets: &ModelAssets,
    decoder: &CausalDecoder,
    prompt_ids: &[usize],
    options: &GenerationOptions,
) -> Result<()> {
    let report = decoder.resident_linear_xray(prompt_ids, options)?;
    let input_text = decode_one_token(assets, report.input_token)?;
    let reference_text = decode_one_token(assets, report.reference_token)?;
    let resident_text = decode_one_token(assets, report.resident_token)?;
    println!(
        "input={} reference={} resident={}",
        input_text.trim(),
        reference_text.trim(),
        resident_text.trim()
    );

    let first_divergent = report.layer_diffs.iter().find(|diff| diff.max_abs > 1.0e-4);
    eprintln!(
        "resident_linear_xray input_token={} reference_token={} resident_token={} final_max_abs={:.6e} final_mean_abs={:.6e}",
        report.input_token,
        report.reference_token,
        report.resident_token,
        report.final_max_abs,
        report.final_mean_abs
    );
    if let Some(layer_index) = report.probe_layer_index {
        eprintln!(
            "resident_linear_xray_probe layer={} normed_max_abs={:.6e} normed_mean_abs={:.6e} attn_max_abs={:.6e} attn_mean_abs={:.6e} attn_cpu_normed_max_abs={:.6e} attn_cpu_normed_mean_abs={:.6e}",
            layer_index,
            report.probe_normed_max_abs.unwrap_or_default(),
            report.probe_normed_mean_abs.unwrap_or_default(),
            report.probe_attn_max_abs.unwrap_or_default(),
            report.probe_attn_mean_abs.unwrap_or_default(),
            report.probe_attn_cpu_normed_max_abs.unwrap_or_default(),
            report.probe_attn_cpu_normed_mean_abs.unwrap_or_default()
        );
        eprintln!(
            "resident_linear_xray_init_state layer={} conv_max_abs={:.6e} conv_mean_abs={:.6e} ssm_max_abs={:.6e} ssm_mean_abs={:.6e}",
            layer_index,
            report
                .probe_init_state_conv_max_abs
                .unwrap_or_default(),
            report
                .probe_init_state_conv_mean_abs
                .unwrap_or_default(),
            report
                .probe_init_state_ssm_max_abs
                .unwrap_or_default(),
            report
                .probe_init_state_ssm_mean_abs
                .unwrap_or_default()
        );
        eprintln!(
            "resident_linear_xray_state layer={} conv_max_abs={:.6e} conv_mean_abs={:.6e} ssm_max_abs={:.6e} ssm_mean_abs={:.6e} cpu_normed_conv_max_abs={:.6e} cpu_normed_conv_mean_abs={:.6e} cpu_normed_ssm_max_abs={:.6e} cpu_normed_ssm_mean_abs={:.6e}",
            layer_index,
            report.probe_state_conv_max_abs.unwrap_or_default(),
            report.probe_state_conv_mean_abs.unwrap_or_default(),
            report.probe_state_ssm_max_abs.unwrap_or_default(),
            report.probe_state_ssm_mean_abs.unwrap_or_default(),
            report
                .probe_state_cpu_normed_conv_max_abs
                .unwrap_or_default(),
            report
                .probe_state_cpu_normed_conv_mean_abs
                .unwrap_or_default(),
            report
                .probe_state_cpu_normed_ssm_max_abs
                .unwrap_or_default(),
            report
                .probe_state_cpu_normed_ssm_mean_abs
                .unwrap_or_default()
        );
    }
    if let Some(diff) = first_divergent {
        eprintln!(
            "resident_linear_xray_first layer={} kind={} max_abs={:.6e} mean_abs={:.6e}",
            diff.layer_index, diff.attention_kind, diff.max_abs, diff.mean_abs
        );
    } else {
        eprintln!("resident_linear_xray_first none");
    }

    let mut top = report.layer_diffs.clone();
    top.sort_by(|left, right| {
        right
            .max_abs
            .partial_cmp(&left.max_abs)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for diff in top.into_iter().take(12) {
        eprintln!(
            "resident_linear_xray_layer layer={} kind={} max_abs={:.6e} mean_abs={:.6e}",
            diff.layer_index, diff.attention_kind, diff.max_abs, diff.mean_abs
        );
    }
    Ok(())
}

pub fn print_dflash_draft(draft: &DFlashDraft) {
    let info = &draft.info;
    println!(
        "dflash_draft loaded tensors={} layers={} loaded_layers={} hidden={} block_size={} mask_token={} target_layers={} variant={} quant={}",
        info.tensor_count,
        info.num_hidden_layers,
        draft.layers.len(),
        info.hidden_size,
        info.block_size,
        info.mask_token_id,
        info.target_layer_ids
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(","),
        if draft.selector.is_some() {
            format!(
                "dflash2(conv {}x{}, selector rank {} top {})",
                info.conv_kernel_size, info.conv_group_size, info.selector_rank, info.selector_top_k
            )
        } else {
            "dflash1".to_string()
        },
        draft
            .quant
            .map_or("dense".to_string(), |q| format!("u{}g{}", q.bits, q.group_size))
    );
}

#[cfg(gpu_metal)]
fn decode_one_token(assets: &ModelAssets, token: usize) -> Result<String> {
    let token = u32::try_from(token)
        .map_err(|_| InferError::Dimension(format!("diagnostic token out of range: {token}")))?;
    assets.decode_tokens(&[token], true)
}

fn checked_generated_token(token: usize) -> Result<u32> {
    u32::try_from(token)
        .map_err(|_| InferError::Dimension(format!("generated token out of range: {token}")))
}

fn token_prefix(tokens: &[usize], limit: usize) -> String {
    let mut out = tokens
        .iter()
        .take(limit)
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    if tokens.len() > limit {
        out.push_str(",...");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::first_divergence;

    #[test]
    fn first_divergence_reports_mismatch_or_length_gap() {
        assert_eq!(first_divergence(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(first_divergence(&[1, 9, 3], &[1, 2, 3]), Some(1));
        assert_eq!(first_divergence(&[1, 2], &[1, 2, 3]), Some(2));
    }
}
