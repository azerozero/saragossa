//! Oracles for the fused paths of the TTS code predictor and talker.
//!
//! Thresholds fixed before the first measurement, never widened:
//! - fused logits against step by step (CPU projection, same forced codes):
//!   `max_abs <= 1e-3`, since the projection moves from CPU to GPU ahead of 5 layers;
//! - GPU probabilities against `token_distribution_top_k_top_p` on the same
//!   logits, compared as dense vectors (outside the support = 0): `max_abs <= 1e-6`,
//!   same order except for ties. With `top_p = 1`, the CPU cuts the nucleus as soon as
//!   the rounded cumulative sum reaches 1; the remaining tail, below the ulp of 1, can therefore
//!   differ between the two sides: it is counted and stays under this threshold;
//! - draws: the CPU draw on the GPU logits, at the same RNG state, returns the same
//!   code; a gap is only allowed if the uniform falls within 1e-5 of a
//!   CPU cumulative boundary (near tie), and it is counted.

use super::*;
use crate::decode_resident::TtsCodebookSample;
use crate::runtime_flags::TTS_FUSED_LAYER_ENCODES;
use crate::sampling::token_distribution_top_k_top_p;
use std::cell::Cell;

const LOGITS_MAX_ABS: f32 = 1e-3;
const PROBS_MAX_ABS: f32 = 1e-6;
const NEAR_TIE: f32 = 1e-5;

/// Fused talker layers against the kill-switch: final state and logits
/// bit-identical over 3 seeds x 16 frames, with two independent caches.
#[test]
#[ignore = "inference: local TTS snapshots and the GPU lock are required"]
fn tts_talker_fused_kernels_match_general_layers() -> Result<()> {
    use crate::runtime_flags::with_tts_talker_fused_kernels_override;

    for (env, repo) in [
        (
            "SARAGOSSA_QWEN3_TTS_CUSTOMVOICE_DIR",
            "models--mlx-community--Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit",
        ),
        (
            "SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR",
            "models--mlx-community--Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
        ),
    ] {
        let path = local_tts_snapshot(env, repo)
            .ok_or_else(|| InferError::Config(format!("snapshot required: {repo}")))?;
        let model = TtsModel::load_local(path)?;
        let config = model
            .generation_config
            .as_ref()
            .expect("invariant: snapshot has sampling");
        let weights = model
            .code_predictor
            .resolve_tts_codebook_weights(
                &model.code_predictor_projection,
                &model.code_predictor_heads,
                &model.code_predictor_embeddings,
            )?
            .expect("invariant: fused frame is available");
        let prepared = model.prepare_inputs("Bonjour, comment allez-vous ?")?;
        let mut frames = 0;
        for seed in [0, 17, 42] {
            let sub = config.subtalker_params(seed);
            let sample = TtsCodebookSample {
                temperature: sub.temperature,
                top_k: sub.top_k,
                top_p: sub.top_p,
            };
            let mut rng = DeterministicSampler::new(seed);
            let (mut fused_cache, mut state) = model.prefill_talker(&prepared.input)?;
            let (mut general_cache, _) = model.prefill_talker(&prepared.input)?;
            for cache in [&mut fused_cache, &mut general_cache] {
                assert!(model.talker.setup_resident_decode_from_prefill(cache, 16)?);
            }
            assert!(
                with_tts_talker_fused_kernels_override(true, || {
                    model.enable_talker_fused_layers(&mut fused_cache)
                })?,
                "fused talker layers inactive on {repo}"
            );
            assert!(
                !with_tts_talker_fused_kernels_override(false, || {
                    model.enable_talker_fused_layers(&mut general_cache)
                })?,
                "talker kill-switch inactive on {repo}"
            );
            let mut cp = model
                .code_predictor
                .new_resident_decode_cache(17)?
                .expect("invariant: code predictor is resident");
            let mut trailing = 0;
            for frame in 0..16 {
                let tok = (seed as i32 + frame) % 2048;
                let e0 = model.codec_embed(&[tok])?;
                let (codes, _) = model
                    .code_predictor
                    .decode_tts_codebooks_resident(
                        &mut cp,
                        &weights,
                        state.data(),
                        e0.data(),
                        sample,
                        rng.state(),
                        false,
                    )?
                    .expect("invariant: arena is resident");
                for _ in 0..codes.len() {
                    rng.advance();
                }
                let mut frame_codes = vec![tok];
                frame_codes.extend(codes.iter().map(|&code| code as i32));
                // The same codes feed both KV histories over the whole sequence.
                let next = model.next_talker_input(&prepared, &mut trailing, &frame_codes)?;
                let encoded_before = TTS_FUSED_LAYER_ENCODES.with(Cell::get);
                let (fused_state, fused_logits) =
                    with_tts_talker_fused_kernels_override(true, || {
                        model
                            .talker
                            .decode_state_logits_resident_from_embedding(&mut fused_cache, &next)
                    })?
                    .expect("invariant: fused talker is resident");
                let encoded_fused = TTS_FUSED_LAYER_ENCODES.with(Cell::get) - encoded_before;
                assert_eq!(
                    encoded_fused,
                    model.assets.model_config.talker_config.num_hidden_layers as usize,
                    "every talker layer must go through the fused path ({repo})"
                );
                let (general_state, general_logits) =
                    with_tts_talker_fused_kernels_override(false, || {
                        model
                            .talker
                            .decode_state_logits_resident_from_embedding(&mut general_cache, &next)
                    })?
                    .expect("invariant: general talker is resident");
                assert_eq!(
                    TTS_FUSED_LAYER_ENCODES.with(Cell::get) - encoded_before,
                    encoded_fused,
                    "the general path must encode no fused layer ({repo})"
                );
                for (name, fused, general) in [
                    ("state", &fused_state, &general_state),
                    ("logits", &fused_logits, &general_logits),
                ] {
                    assert!(!fused.data().is_empty(), "{name} empty on {repo}");
                    assert_eq!(
                        fused.shape(),
                        general.shape(),
                        "{name} {repo} seed={seed} frame={frame}"
                    );
                    assert_eq!(fused.data().len(), general.data().len());
                    for (index, (a, b)) in fused.data().iter().zip(general.data()).enumerate() {
                        assert!(
                            a.is_finite() && b.is_finite(),
                            "{name} not finite {repo} seed={seed} frame={frame} index={index}"
                        );
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{name} {repo} seed={seed} frame={frame} index={index}"
                        );
                    }
                }
                state = fused_state;
                frames += 1;
            }
        }
        assert_eq!(frames, 48);
        eprintln!("fused talker layers {repo}: {frames} frames, state and logits bit-identical");
    }
    Ok(())
}

#[test]
#[ignore = "inference: local TTS snapshots and the GPU lock are required"]
fn fused_codebooks_match_cpu_oracle() -> Result<()> {
    for (env, repo) in [
        (
            "SARAGOSSA_QWEN3_TTS_CUSTOMVOICE_DIR",
            "models--mlx-community--Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit",
        ),
        (
            "SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR",
            "models--mlx-community--Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
        ),
    ] {
        let path = local_tts_snapshot(env, repo)
            .ok_or_else(|| InferError::Config(format!("snapshot required: {repo}")))?;
        let model = TtsModel::load_local(path)?;
        let config = model
            .generation_config
            .as_ref()
            .expect("invariant: snapshot has sampling");
        let weights = model
            .code_predictor
            .resolve_tts_codebook_weights(
                &model.code_predictor_projection,
                &model.code_predictor_heads,
                &model.code_predictor_embeddings,
            )?
            .expect("invariant: fused frame is available");
        let prepared = model.prepare_inputs("Bonjour, comment allez-vous ?")?;
        let cfg = &model.assets.model_config.talker_config;
        let eos = cfg.codec_eos_token_id;
        let suppress = ((cfg.vocab_size - 1024)..cfg.vocab_size)
            .filter(|id| *id != eos)
            .collect::<Vec<_>>();
        let (mut max_logits, mut max_probs) = (0.0_f32, 0.0_f32);
        let (mut draws, mut near_ties, mut support_diffs) = (0_usize, 0_usize, 0_usize);
        for seed in [0, 17, 42] {
            let params = config.talker_params(seed);
            let sub = config.subtalker_params(seed);
            assert!(
                sub.top_k <= crate::decode_resident::TTS_SAMPLER_TRACE_K,
                "top_k {} exceeds the GPU trace of {} ranks",
                sub.top_k,
                crate::decode_resident::TTS_SAMPLER_TRACE_K
            );
            let sample = TtsCodebookSample {
                temperature: sub.temperature,
                top_k: sub.top_k,
                top_p: sub.top_p,
            };
            let mut rng = DeterministicSampler::new(seed);
            let (mut talker, mut state) = model.prefill_talker(&prepared.input)?;
            assert!(model
                .talker
                .setup_resident_decode_from_prefill(&mut talker, 16)?);
            let mut fused_cp = model
                .code_predictor
                .new_resident_decode_cache(17)?
                .expect("invariant: code predictor is resident");
            let mut step_cp = model
                .code_predictor
                .new_resident_decode_cache(17)?
                .expect("invariant: code predictor is resident");
            let mut logits = model.talker.logits_from_final_state(&state)?;
            let mut history = Vec::new();
            let mut trailing = 0;
            for frame in 0..16 {
                let tok = sample_talker_token(
                    logits.data(),
                    &params,
                    &suppress,
                    &history,
                    Some(eos),
                    &mut rng,
                )?;
                if tok == eos {
                    break;
                }
                let e0 = model.codec_embed(&[tok])?;
                let (codes, trace) = model
                    .code_predictor
                    .decode_tts_codebooks_resident(
                        &mut fused_cp,
                        &weights,
                        state.data(),
                        e0.data(),
                        sample,
                        rng.state(),
                        true,
                    )?
                    .expect("invariant: arena is resident");
                let trace = trace.expect("invariant: trace was requested");
                let vocab = weights.vocab();

                // Reference step by step, fused codes forced.
                model
                    .code_predictor
                    .reset_resident_decode_cache(&mut step_cp)?;
                let seed_row = model.code_predictor_projection.forward(&state)?;
                model
                    .code_predictor
                    .decode_step_resident_from_embedding(&mut step_cp, &seed_row)?
                    .expect("invariant: seed state is resident");
                let mut input = model.code_predictor_projection.forward(&e0)?;
                let mut frame_codes = vec![tok];
                for (head_index, head) in model.code_predictor_heads.iter().enumerate() {
                    let reference = model
                        .code_predictor
                        .decode_logits_resident_from_embedding_head(&mut step_cp, &input, head)?
                        .expect("invariant: logits are resident");
                    let fused = &trace.logits[head_index * vocab..(head_index + 1) * vocab];
                    for (&a, &b) in reference.data().iter().zip(fused) {
                        assert!(a.is_finite() && b.is_finite());
                        max_logits = max_logits.max((a - b).abs());
                    }

                    let cpu = token_distribution_top_k_top_p(
                        fused,
                        sample.temperature,
                        sample.top_p,
                        sample.top_k,
                    )?;
                    let gpu = &trace.distributions[head_index];
                    // Dense comparison: a token outside a support counts as 0.
                    let mut dense = vec![(0.0_f32, 0.0_f32); vocab];
                    for &(token, prob) in &cpu {
                        dense[token].0 = prob;
                    }
                    for &(token, prob) in gpu {
                        dense[token].1 = prob;
                    }
                    for &(cp, gp) in &dense {
                        max_probs = max_probs.max((cp - gp).abs());
                    }
                    if cpu.len() != gpu.len() {
                        support_diffs += 1;
                    }
                    for (rank, (&(ct, cp), &(gt, gp))) in cpu.iter().zip(gpu).enumerate() {
                        assert!(
                            ct == gt || (cp - gp).abs() <= PROBS_MAX_ABS,
                            "ordre {repo} seed={seed} frame={frame} rang={rank}"
                        );
                    }

                    let mut probe = rng.clone();
                    let cpu_code = crate::sampling::sample_from_token_distribution(&cpu, &mut rng)?;
                    let gpu_code = codes[head_index] as usize;
                    draws += 1;
                    if cpu_code != gpu_code {
                        let total = cpu.iter().map(|(_, p)| *p).sum::<f32>();
                        let roll = probe.next_unit_f32() * total;
                        let mut acc = 0.0_f32;
                        let gap = cpu
                            .iter()
                            .map(|(_, p)| {
                                acc += p;
                                (roll - acc).abs()
                            })
                            .fold(f32::INFINITY, f32::min);
                        assert!(
                            gap < NEAR_TIE,
                            "draw {repo} seed={seed} frame={frame} head={head_index}: CPU {cpu_code} GPU {gpu_code}, gap {gap:e}"
                        );
                        near_ties += 1;
                    }
                    let code = i32::try_from(gpu_code).expect("invariant: code < vocab");
                    frame_codes.push(code);
                    input = model
                        .code_predictor_projection
                        .forward(&model.code_predictor_embed(head_index, &[code])?)?;
                }
                let next = model.next_talker_input(&prepared, &mut trailing, &frame_codes)?;
                (state, logits) = model
                    .talker
                    .decode_state_logits_resident_from_embedding(&mut talker, &next)?
                    .expect("invariant: talker is resident");
                history.push(tok);
            }
        }
        eprintln!(
            "fused oracle {repo}: logits max_abs={max_logits:e}, probabilities max_abs={max_probs:e}, draws={draws}, near_ties={near_ties}, different supports={support_diffs}"
        );
        assert!(max_logits <= LOGITS_MAX_ABS, "fused logits: {max_logits:e}");
        assert!(max_probs <= PROBS_MAX_ABS, "probabilities: {max_probs:e}");
    }
    Ok(())
}

/// Fused TTS layers (`SARAGOSSA_TTS_CP_FUSED_KERNELS`) against the general
/// path: bit-identical logits and same codes over 3 seeds x 16 frames.
#[test]
#[ignore = "inference: local TTS snapshots and the GPU lock are required"]
fn tts_cp_fused_kernels_match_general_layers() -> Result<()> {
    for (env, repo) in [
        (
            "SARAGOSSA_QWEN3_TTS_CUSTOMVOICE_DIR",
            "models--mlx-community--Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit",
        ),
        (
            "SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR",
            "models--mlx-community--Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
        ),
    ] {
        let path = local_tts_snapshot(env, repo)
            .ok_or_else(|| InferError::Config(format!("snapshot required: {repo}")))?;
        let model = TtsModel::load_local(path)?;
        let config = model
            .generation_config
            .as_ref()
            .expect("invariant: snapshot has sampling");
        let resolve = || {
            model
                .code_predictor
                .resolve_tts_codebook_weights(
                    &model.code_predictor_projection,
                    &model.code_predictor_heads,
                    &model.code_predictor_embeddings,
                )
                .map(|weights| weights.expect("invariant: fused frame is available"))
        };
        let fused_weights = resolve()?;
        let mut general_weights = resolve()?;
        assert!(
            general_weights.take_fused_kernels(),
            "fused layers inactive on {repo}"
        );
        let prepared = model.prepare_inputs("Bonjour, comment allez-vous ?")?;
        let mut frames = 0_usize;
        for seed in [0, 17, 42] {
            let sub = config.subtalker_params(seed);
            let sample = TtsCodebookSample {
                temperature: sub.temperature,
                top_k: sub.top_k,
                top_p: sub.top_p,
            };
            let mut rng = DeterministicSampler::new(seed);
            let (mut talker, mut state) = model.prefill_talker(&prepared.input)?;
            assert!(model
                .talker
                .setup_resident_decode_from_prefill(&mut talker, 16)?);
            let mut caches = [(); 2].map(|()| {
                model
                    .code_predictor
                    .new_resident_decode_cache(17)
                    .map(|cache| cache.expect("invariant: code predictor is resident"))
            });
            let [Ok(fused_cp), Ok(general_cp)] = &mut caches else {
                return Err(InferError::Config("cache code predictor".into()));
            };
            let mut trailing = 0;
            for frame in 0..16 {
                let tok = (seed as i32 + frame) % 2048;
                let e0 = model.codec_embed(&[tok])?;
                let run = |cache: &mut _, weights| {
                    model
                        .code_predictor
                        .decode_tts_codebooks_resident(
                            cache,
                            weights,
                            state.data(),
                            e0.data(),
                            sample,
                            rng.state(),
                            true,
                        )
                        .map(|out| out.expect("invariant: arena is resident"))
                };
                let (codes, fused_trace) = run(fused_cp, &fused_weights)?;
                let (general_codes, general_trace) = run(general_cp, &general_weights)?;
                let (fused_trace, general_trace) = (
                    fused_trace.expect("invariant: trace"),
                    general_trace.expect("invariant: trace"),
                );
                assert_eq!(codes, general_codes, "{repo} seed={seed} frame={frame}");
                assert!(
                    fused_trace
                        .logits
                        .iter()
                        .zip(&general_trace.logits)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "logits {repo} seed={seed} frame={frame}"
                );
                for _ in 0..codes.len() {
                    rng.advance();
                }
                let mut frame_codes = vec![tok];
                frame_codes.extend(codes.iter().map(|&code| code as i32));
                let next = model.next_talker_input(&prepared, &mut trailing, &frame_codes)?;
                (state, _) = model
                    .talker
                    .decode_state_logits_resident_from_embedding(&mut talker, &next)?
                    .expect("invariant: talker is resident");
                frames += 1;
            }
        }
        eprintln!("fused TTS layers {repo}: {frames} bit-identical frames");
    }
    Ok(())
}
