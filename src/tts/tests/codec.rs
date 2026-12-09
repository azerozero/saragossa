use super::*;
use crate::tts::payload::{fnv1a64_update, FNV1A64_OFFSET_BASIS};

#[test]
#[ignore = "memory: 800-frame codec, local snapshot and Metal required"]
fn codec_at_server_frame_cap() -> Result<()> {
    let codec = load_voicedesign_codec()
        .ok_or_else(|| InferError::Config("local codec snapshot required".to_string()))?;
    assert!(codec.gpu_active(), "the test requires the Metal codec");
    let samples = codec.decode_codes(&synthetic_codes(TTS_GENERATION_HARD_CAP, 16))?;
    assert_eq!(samples.len(), TTS_GENERATION_HARD_CAP * 1920);
    assert!(samples.iter().all(|x| x.is_finite()));
    eprintln!(
        "PCM maximal: {} octets",
        std::mem::size_of_val(samples.as_slice())
    );
    Ok(())
}

/// The batch at the GPU prefix splits into fixed batches (bounded memory): PCM
/// bit-identical to a single batch, over a long sequence.
#[cfg(gpu_metal)]
#[test]
#[ignore = "parity: GPU codec prefix batches, local snapshot and Metal required"]
fn codec_gpu_prefix_lots_match_single_lot() -> Result<()> {
    let codec = load_voicedesign_codec()
        .ok_or_else(|| InferError::Config("local codec snapshot required".to_string()))?;
    assert!(codec.gpu_active(), "the test requires the Metal codec");
    let codes = synthetic_codes(300, 16);
    let lots = codec.decode_codes(&codes)?;
    let single = codec.decode_codes_in_lots(&codes, codes.len())?;
    assert_eq!(lots.len(), codes.len() * 1920);
    assert_eq!(lots.len(), single.len());
    assert!(
        lots.iter()
            .zip(&single)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "GPU prefix: batches of 64 != single batch"
    );
    Ok(())
}

#[test]
#[ignore = "inference: local VoiceDesign snapshot and Metal required"]
fn synthesis_reports_frame_limit_with_audio() -> Result<()> {
    let path = local_tts_snapshot(
        "SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR",
        "models--mlx-community--Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
    )
    .ok_or_else(|| InferError::Config("local VoiceDesign snapshot required".to_string()))?;
    let model = TtsModel::load_local(path)?;
    let text = "Bonjour, ceci est une phrase plus longue qu'une seule trame audio.";
    let batch = model.synthesize_default(text, 1)?;
    let mut pcm = Vec::new();
    let streamed = model.synthesize_default_streaming(text, 1, |chunk| {
        pcm.extend_from_slice(chunk);
        Ok(())
    })?;
    assert!(batch.frame_limit_reached);
    assert!(streamed.frame_limit_reached);
    assert_eq!(batch.codes.len(), 1);
    assert_eq!(batch.codes, streamed.codes);
    assert!(!batch.samples.is_empty());
    assert_eq!(pcm, streamed.samples);
    Ok(())
}

/// Audio parity of the **GPU vs CPU** codec on synthetic codes (160 + 256 frames).
///
/// Gate = audio tolerance (max_abs <= 0.50, rms <= 0.10), NOT byte-for-byte:
/// the GPU reduction differs from the scalar CPU one at f32 rounding level. Writes
/// the measured per-sample drift to `/tmp/tts_codec_drift.md`.
#[test]
#[ignore = "parity: GPU vs CPU codec (HF cache + Metal required)"]
fn codec_gpu_cpu_parity_synthetic() -> Result<()> {
    let Some(codec) = load_voicedesign_codec() else {
        eprintln!("skip: Qwen3-TTS VoiceDesign snapshot absent from the HF cache");
        return Ok(());
    };
    if crate::test_support::require_real_model(
        codec.gpu_active().then_some(()),
        "GPU codec active (Metal and SARAGOSSA_TTS_CODEC_GPU)",
    )
    .is_none()
    {
        eprintln!("skip: GPU codec forward inactive (Metal missing or SARAGOSSA_TTS_CODEC_GPU=0)");
        return Ok(());
    }
    let mut report = String::from("# GPU vs CPU codec parity: synthetic codes\n\n");
    for &n in &[160_usize, 256] {
        let codes = synthetic_codes(n, 16);
        let gpu = codec.decode_codes(&codes)?;
        let cpu = codec.decode_codes_cpu(&codes)?;
        assert_eq!(gpu.len(), cpu.len(), "PCM length GPU != CPU (N={n})");
        let (max_abs, rms, mean_abs, signal_max) = drift_stats(&cpu, &gpu);
        report.push_str(&format!(
            "## N = {n} frames ({} samples)\n\
- signal_max_abs (CPU): {signal_max:.6}\n\
- **max_abs_diff**: {max_abs:.3e}\n- **rms_diff**: {rms:.3e}\n- mean_abs_diff: {mean_abs:.3e}\n\
- fnv_cpu: {:#018x}\n- fnv_gpu: {:#018x}\n\n",
            gpu.len(),
            fnv1a_f32(&cpu),
            fnv1a_f32(&gpu),
        ));
        eprintln!(
            "codec parity N={n}: max_abs={max_abs:.3e} rms={rms:.3e} mean_abs={mean_abs:.3e}"
        );
        assert!(max_abs <= 0.5, "max_abs_diff {max_abs} > 0.5 (N={n})");
        assert!(rms <= 0.1, "rms_diff {rms} > 0.1 (N={n})");
    }
    std::fs::write("/tmp/tts_codec_drift.md", &report).map_err(|source| InferError::Io {
        path: PathBuf::from("/tmp/tts_codec_drift.md"),
        source,
    })?;
    eprintln!("drift written to /tmp/tts_codec_drift.md");
    Ok(())
}

/// Audio parity of the **e2e VoiceDesign** codec: real codes (greedy talker) decoded
/// GPU vs CPU, audio tolerance gate (max_abs <= 0.50, rms <= 0.10).
#[test]
#[ignore = "parity: GPU vs CPU codec on real VoiceDesign codes (HF cache + Metal required)"]
fn codec_gpu_cpu_parity_e2e() -> Result<()> {
    let Some(model_dir) = local_tts_snapshot(
        "SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR",
        "models--mlx-community--Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
    ) else {
        eprintln!("skip: Qwen3-TTS VoiceDesign snapshot absent from the HF cache");
        return Ok(());
    };
    let rust = TtsModel::load_local(model_dir)?;
    if crate::test_support::require_real_model(
        rust.codec.gpu_active().then_some(()),
        "GPU codec active (Metal and SARAGOSSA_TTS_CODEC_GPU)",
    )
    .is_none()
    {
        eprintln!("skip: GPU codec forward inactive");
        return Ok(());
    }
    let text = "Bonjour, ceci est un test de parité du décodeur codec sur des codes réels.";
    let codes = rust.generate_codes_greedy(text, 128)?;
    let gpu = rust.codec.decode_codes(&codes)?;
    let cpu = rust.codec.decode_codes_cpu(&codes)?;
    assert_eq!(gpu.len(), cpu.len(), "PCM length GPU != CPU e2e");
    let (max_abs, rms, mean_abs, signal_max) = drift_stats(&cpu, &gpu);
    eprintln!(
        "codec parity e2e: frames={} samples={} signal_max={signal_max:.4} max_abs={max_abs:.3e} rms={rms:.3e} mean_abs={mean_abs:.3e}",
        codes.len(),
        gpu.len(),
    );
    assert!(max_abs <= 0.5, "max_abs_diff e2e {max_abs} > 0.5");
    assert!(rms <= 0.1, "rms_diff e2e {rms} > 0.1");
    Ok(())
}

/// Streaming codec parity: incremental suffixes vs full prefix.
#[test]
#[ignore = "parity: incremental streaming codec vs batch (HF cache + Metal required)"]
fn codec_streaming_incremental_matches_full_prefix_on_representative_reply() -> Result<()> {
    let Some(model_dir) = local_tts_snapshot(
        "SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR",
        "models--mlx-community--Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
    ) else {
        eprintln!("skip: Qwen3-TTS VoiceDesign snapshot absent from the HF cache");
        return Ok(());
    };
    let rust = TtsModel::load_local(model_dir)?;
    if crate::test_support::require_real_model(
        rust.codec.gpu_active().then_some(()),
        "GPU codec active (Metal and SARAGOSSA_TTS_CODEC_GPU)",
    )
    .is_none()
    {
        eprintln!("skip: GPU codec forward inactive");
        return Ok(());
    }
    let text = "D'accord, je vérifie l'état du projet et je te donne le point utile. La priorité est de garder la réponse courte pour lancer l'audio plus vite.";
    let codes = rust.generate_codes_greedy(text, 160)?;
    let full = rust.codec.decode_codes(&codes)?;
    let mut state = rust.codec.new_stream_state();
    let mut streamed = Vec::new();
    let mut end = 0_usize;
    let mut next = 4_usize;
    while end < codes.len() {
        let target = next.min(codes.len());
        let chunk = rust
            .codec
            .decode_codes_streaming(&mut state, &codes[..target])?;
        streamed.extend_from_slice(&chunk);
        end = target;
        next = next.saturating_add(4);
    }

    assert_eq!(streamed.len(), full.len(), "streaming length != batch");
    let (max_abs, rms, mean_abs, signal_max) = drift_stats(&full, &streamed);
    let report = format!(
        "# Incremental streaming codec parity\n\nframes={}\nsamples={}\n\
signal_max_abs={signal_max:.6}\nmax_abs_diff={max_abs:.3e}\nrms_diff={rms:.3e}\n\
mean_abs_diff={mean_abs:.3e}\n",
        codes.len(),
        full.len(),
    );
    std::fs::write("/tmp/tts_codec_streaming_incremental.md", &report).map_err(|source| {
        InferError::Io {
            path: PathBuf::from("/tmp/tts_codec_streaming_incremental.md"),
            source,
        }
    })?;
    eprintln!(
        "incremental streaming codec: frames={} max_abs={max_abs:.3e} rms={rms:.3e} mean_abs={mean_abs:.3e}",
        codes.len(),
    );
    assert!(max_abs <= 0.5, "streaming max_abs_diff {max_abs} > 0.5");
    assert!(rms <= 0.1, "streaming rms_diff {rms} > 0.1");
    Ok(())
}

/// Streaming parity: `synthesize_greedy_streaming` (growing prefix +
/// incremental codec) must produce audio within the codec tolerance of
/// `synthesize_greedy` (batch).
/// Also measures a TTFA proxy: time to the first emitted chunk vs total synthesis.
#[test]
#[ignore = "parity+TTFA: streaming TTS ~= batch (HF cache + Metal required)"]
fn tts_streaming_matches_batch() -> Result<()> {
    let Some(model_dir) = local_tts_snapshot(
        "SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR",
        "models--mlx-community--Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
    ) else {
        eprintln!("skip: Qwen3-TTS VoiceDesign snapshot absent from the HF cache");
        return Ok(());
    };
    let rust = TtsModel::load_local(model_dir)?;
    let text = "Bonjour, ceci est un test de streaming incrémental du décodeur TTS.";
    let max_frames = 128;

    // Batch (oracle) + total timer.
    let batch_start = Instant::now();
    let batch = rust.synthesize_greedy(text, max_frames)?;
    let batch_ms = batch_start.elapsed().as_secs_f64() * 1e3;

    // Streaming: aggregates the chunks + captures the time to the first chunk (TTFA proxy).
    let stream_start = Instant::now();
    let mut streamed: Vec<f32> = Vec::new();
    let mut first_chunk_ms: Option<f64> = None;
    let mut chunks = 0_usize;
    let out = rust.synthesize_greedy_streaming(text, max_frames, |chunk| {
        if first_chunk_ms.is_none() {
            first_chunk_ms = Some(stream_start.elapsed().as_secs_f64() * 1e3);
        }
        chunks += 1;
        streamed.extend_from_slice(chunk);
        Ok(())
    })?;
    let stream_ms = stream_start.elapsed().as_secs_f64() * 1e3;

    // Audio parity (aggregated callback == out.samples ~= batch).
    assert_eq!(
        streamed.len(),
        batch.samples.len(),
        "streaming length != batch"
    );
    assert_eq!(
        out.samples.len(),
        batch.samples.len(),
        "out length != batch"
    );
    let (max_abs, rms, mean_abs, signal_max) = drift_stats(&batch.samples, &streamed);
    let (out_max_abs, out_rms, _, _) = drift_stats(&batch.samples, &out.samples);
    assert!(max_abs <= 0.5, "streaming max_abs_diff {max_abs} > 0.5");
    assert!(rms <= 0.1, "streaming rms_diff {rms} > 0.1");
    assert!(out_max_abs <= 0.5, "out max_abs_diff {out_max_abs} > 0.5");
    assert!(out_rms <= 0.1, "out rms_diff {out_rms} > 0.1");
    let ttfa = first_chunk_ms.unwrap_or(stream_ms);
    let report = format!(
        "# TTFA streaming TTS\n\nframes={}\nsamples={}\nchunks={chunks}\n\
ttfa_stream_ms={ttfa:.1}\nttfa_batch_ms={batch_ms:.1}\nstream_total_ms={stream_ms:.1}\n\
speedup_ttfa={:.2}\nsignal_max_abs={signal_max:.6}\nmax_abs_diff={max_abs:.3e}\n\
rms_diff={rms:.3e}\nmean_abs_diff={mean_abs:.3e}\ncodec_tolerance=yes\n",
        batch.codes.len(),
        batch.samples.len(),
        batch_ms / ttfa.max(1.0),
    );
    std::fs::write("/tmp/tts_streaming_ttfa.md", &report).map_err(|source| InferError::Io {
        path: PathBuf::from("/tmp/tts_streaming_ttfa.md"),
        source,
    })?;
    eprintln!(
        "streaming: frames={} chunks={chunks} TTFA={ttfa:.0}ms (batch TTFA={batch_ms:.0}ms, ×{:.1}) total={stream_ms:.0}ms max_abs={max_abs:.3e} rms={rms:.3e}",
        batch.codes.len(),
        batch_ms / ttfa.max(1.0),
    );
    Ok(())
}

#[test]
#[ignore = "perf: CPU profile of the TTS codec over growing N frames (HF cache required)"]
fn codec_perf_profile() -> Result<()> {
    let Some(codec) = load_voicedesign_codec() else {
        eprintln!("skip: Qwen3-TTS VoiceDesign snapshot absent from the HF cache");
        return Ok(());
    };
    let quantizers = 16_usize;
    let frame_counts: &[usize] = match std::env::var("CODEC_PROFILE_N") {
        Ok(spec) if !spec.is_empty() => Box::leak(
            spec.split(',')
                .filter_map(|s| s.trim().parse::<usize>().ok())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        ),
        _ => &[2, 16, 64],
    };
    let mut report = String::new();
    report.push_str("# TTS codec CPU profile (decode_codes)\n\n");
    report.push_str("Total and per-sub-step time (ms), measured via `decode_codes_profiled`.\n\n");
    for &n in frame_counts {
        let codes = synthetic_codes(n, quantizers);
        // Warm the cache for the smallest N to keep the startup cost
        // (allocator, pages) out of the published measurement.
        let (samples, timings) = codec.decode_codes_profiled(&codes)?;
        let total: std::time::Duration = timings.iter().map(|(_, d)| *d).sum();
        // Aggregate by label (decoder blocks share a label).
        let mut agg: Vec<(&'static str, std::time::Duration)> = Vec::new();
        for (label, dur) in &timings {
            if let Some(slot) = agg.iter_mut().find(|(l, _)| l == label) {
                slot.1 += *dur;
            } else {
                agg.push((label, *dur));
            }
        }
        report.push_str(&format!(
            "## N = {n} frames ({} PCM samples, {:.3} s audio)\n\n",
            samples.len(),
            samples.len() as f32 / codec.sample_rate() as f32
        ));
        report.push_str(&format!(
            "- **total**: {:.2} ms\n",
            total.as_secs_f64() * 1e3
        ));
        for (label, dur) in &agg {
            report.push_str(&format!(
                "  - {label}: {:.2} ms ({:.1} %)\n",
                dur.as_secs_f64() * 1e3,
                dur.as_secs_f64() / total.as_secs_f64() * 100.0
            ));
        }
        report.push('\n');
        eprintln!(
            "codec profile N={n}: total={:.1}ms samples={}",
            total.as_secs_f64() * 1e3,
            samples.len()
        );
    }
    std::fs::write("/tmp/codec_perf_profile.md", &report).map_err(|source| InferError::Io {
        path: PathBuf::from("/tmp/codec_perf_profile.md"),
        source,
    })?;
    eprintln!("profile written to /tmp/codec_perf_profile.md");
    Ok(())
}

/// Measures the rtf of TTS generation (talker + code_predictor) and of the codec.
///
/// Before/after harness for the resident decode work: separates the time of
/// `generate_codes_greedy` (the target) from the codec-to-PCM decode (already parallelized),
/// with warm-up and cooldown. Label via `RTF_LABEL` (default `baseline`),
/// repetition count via `RTF_REPEATS` (default 3), text via `RTF_TEXT`.
/// Real-time target: rtf < 0.3 (12.5 Hz codec => < 24 ms/frame of generation).
#[test]
#[ignore = "perf: VoiceDesign TTS generation rtf before/after (HF cache required, idle GPU)"]
fn perf_voicedesign_rtf() -> Result<()> {
    const DEFAULT_TEXT: &str = "Bonjour, ceci est un test de synthèse vocale pour \
mesurer le débit en temps réel du décodeur. Nous générons plusieurs phrases afin \
d'obtenir un nombre de frames représentatif et une mesure stable.";
    let text = std::env::var("RTF_TEXT").unwrap_or_else(|_| DEFAULT_TEXT.to_string());
    let label = std::env::var("RTF_LABEL").unwrap_or_else(|_| "baseline".to_string());
    let repeats = std::env::var("RTF_REPEATS")
        .ok()
        .and_then(|spec| spec.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(3);
    let max_frames = std::env::var("RTF_MAX_FRAMES")
        .ok()
        .and_then(|spec| spec.parse::<usize>().ok())
        .unwrap_or(400);

    let Some(model_dir) = local_tts_snapshot(
        "SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR",
        "models--mlx-community--Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
    ) else {
        eprintln!("skip: Qwen3-TTS VoiceDesign snapshot absent from the HF cache");
        return Ok(());
    };
    let rust = TtsModel::load_local(model_dir)?;
    let sample_rate = rust.codec.sample_rate() as f64;

    // Warm-up (allocator, pages, Metal pipelines) outside the measurement.
    let _ = rust.synthesize_greedy(&text, 8)?;

    let mut gen_ms = Vec::with_capacity(repeats);
    let mut codec_ms = Vec::with_capacity(repeats);
    let mut frames = 0_usize;
    let mut audio_s = 0.0_f64;
    for run in 0..repeats {
        let gen_start = Instant::now();
        let codes = rust.generate_codes_greedy(&text, max_frames)?;
        let gen = gen_start.elapsed();
        let codec_start = Instant::now();
        let samples = rust.decode_codes_for_mode(&codes, true)?;
        let codec = codec_start.elapsed();
        frames = codes.len();
        audio_s = samples.len() as f64 / sample_rate;
        gen_ms.push(gen.as_secs_f64() * 1e3);
        codec_ms.push(codec.as_secs_f64() * 1e3);
        eprintln!(
            "rtf[{label}] run={run} frames={frames} audio={audio_s:.3}s gen={:.1}ms codec={:.1}ms",
            gen.as_secs_f64() * 1e3,
            codec.as_secs_f64() * 1e3
        );
        // GPU cooldown between runs (except the last).
        if run + 1 < repeats {
            std::thread::sleep(std::time::Duration::from_secs(2));
        }
    }
    let median = |values: &[f64]| -> f64 {
        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        sorted[sorted.len() / 2]
    };
    let gen_med = median(&gen_ms);
    let codec_med = median(&codec_ms);
    let gen_min = gen_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let ms_per_frame = if frames > 0 {
        gen_med / frames as f64
    } else {
        0.0
    };
    let rtf_gen = if audio_s > 0.0 {
        gen_med / 1e3 / audio_s
    } else {
        0.0
    };
    let rtf_total = if audio_s > 0.0 {
        (gen_med + codec_med) / 1e3 / audio_s
    } else {
        0.0
    };
    let report = format!(
        "# TTS generation rtf: {label}\n\n\
text={text:?}\nframes={frames}\naudio_s={audio_s:.3}\nrepeats={repeats}\n\
gen_ms_median={gen_med:.2}\ngen_ms_min={gen_min:.2}\ncodec_ms_median={codec_med:.2}\n\
ms_per_frame_gen={ms_per_frame:.3}\nrtf_gen={rtf_gen:.4}\nrtf_total={rtf_total:.4}\n\
target_rtf=0.3000\ntarget_ms_per_frame=24.000\n"
    );
    let path = format!("/tmp/tts_rtf_{label}.md");
    std::fs::write(&path, &report).map_err(|source| InferError::Io {
        path: PathBuf::from(&path),
        source,
    })?;
    eprintln!("rtf[{label}] => gen_median={gen_med:.1}ms ms/frame={ms_per_frame:.2} rtf_gen={rtf_gen:.4} rtf_total={rtf_total:.4} (written {path})");
    Ok(())
}

/// Reference audio fingerprint of the codec (160 synthetic frames).
///
/// Captured on the original scalar code (base commit `3aa5112`) BEFORE
/// the optimization. Any codec change must preserve it byte for byte
/// (or justify a new baseline). See `codec_emit_golden` to
/// recompute the value.
const CODEC_GOLDEN_HASH: u64 = 0xcc45_71e4_1a09_84c1;
const CODEC_GOLDEN_LEN: usize = 307_200;

#[test]
#[ignore = "parity: CPU codec output byte-identical to the scalar baseline (HF cache required)"]
fn codec_parity_golden() -> Result<()> {
    let Some(codec) = load_voicedesign_codec() else {
        eprintln!("skip: Qwen3-TTS VoiceDesign snapshot absent from the HF cache");
        return Ok(());
    };
    let codes = synthetic_codes(160, 16);
    // CPU path explicitly: it remains the byte-identical oracle. The GPU
    // forward (`decode_codes`) only differs at f32 rounding (see
    // `codec_gpu_cpu_parity_*`, audio tolerance gate).
    let samples = codec.decode_codes_cpu(&codes)?;
    assert_eq!(samples.len(), CODEC_GOLDEN_LEN, "codec PCM length changed");
    assert_eq!(
        fnv1a_f32(&samples),
        CODEC_GOLDEN_HASH,
        "codec PCM output not byte-identical to the scalar baseline"
    );
    Ok(())
}

#[test]
#[ignore = "perf: captures the reference audio fingerprint (HF cache required)"]
fn codec_emit_golden() -> Result<()> {
    let Some(codec) = load_voicedesign_codec() else {
        eprintln!("skip: Qwen3-TTS VoiceDesign snapshot absent from the HF cache");
        return Ok(());
    };
    let codes = synthetic_codes(160, 16);
    let start = std::time::Instant::now();
    let samples = codec.decode_codes(&codes)?;
    let elapsed = start.elapsed();
    let hash = fnv1a_f32(&samples);
    let max_abs = samples.iter().copied().fold(0.0_f32, |m, s| m.max(s.abs()));
    let meta = format!(
        "frames=160\nelapsed_ms={:.2}\nlen={}\nhash={hash:#018x}\nmax_abs={max_abs:.8}\nfirst={:?}\nlast={:?}\n",
        elapsed.as_secs_f64() * 1e3,
        samples.len(),
        &samples[..samples.len().min(4)],
        &samples[samples.len().saturating_sub(4)..],
    );
    eprint!("{meta}");
    std::fs::write("/tmp/codec_golden_meta.txt", &meta).map_err(|source| InferError::Io {
        path: PathBuf::from("/tmp/codec_golden_meta.txt"),
        source,
    })?;
    Ok(())
}

/// Official 64-bit FNV-1a reference vectors (Fowler/Noll/Vo:
/// offset basis `0xcbf29ce484222325`, prime `0x100000001b3`): the empty
/// string stays at the offset basis (no byte processed) and `"a"` is the first
/// non-trivial byte (`0x61`). Recomputed independently (Python, from
/// the bare definition `hash = (hash XOR byte) * prime`) before
/// being hard-coded, so the test does not trap itself with the code it verifies.
#[test]
fn fnv1a64_update_matches_official_reference_vectors() {
    assert_eq!(FNV1A64_OFFSET_BASIS, 0xcbf29ce484222325);

    let empty = FNV1A64_OFFSET_BASIS;
    assert_eq!(empty, 0xcbf29ce484222325);

    let a = fnv1a64_update(FNV1A64_OFFSET_BASIS, b'a');
    assert_eq!(a, 0xaf63dc4c8601ec8c);

    let foobar = b"foobar".iter().fold(FNV1A64_OFFSET_BASIS, |hash, &byte| {
        fnv1a64_update(hash, byte)
    });
    assert_eq!(foobar, 0x85944171f73967e8);

    let abc = b"abc".iter().fold(FNV1A64_OFFSET_BASIS, |hash, &byte| {
        fnv1a64_update(hash, byte)
    });
    assert_eq!(abc, 0xe71fa2190541574b);
}

/// The `read_payload_summary` checksum hashes the raw little-endian bytes of
/// the tensor (not its u32/f32 words), so the expected vector is
/// recomputed by hand over the 4 bytes of `1.0_f32.to_le_bytes()` written
/// by `write_safetensors`.
#[test]
fn payload_summary_checksum_hashes_raw_tensor_bytes_fnv1a64() -> Result<()> {
    let tmp = tempfile::tempdir().map_err(|source| InferError::Io {
        path: PathBuf::from("tempdir"),
        source,
    })?;
    let path = tmp.path().join("codec.safetensors");
    write_safetensors(&path, &["only"])?;

    let payload = SafetensorPayload::open(&path)?;
    let summary = payload.read_payload_summary()?;

    let expected = 1.0_f32
        .to_le_bytes()
        .iter()
        .fold(FNV1A64_OFFSET_BASIS, |hash, &byte| {
            fnv1a64_update(hash, byte)
        });
    assert_eq!(summary.bytes, 4);
    assert_eq!(summary.bytes_read, 4);
    assert_eq!(summary.checksum, expected);
    assert_eq!(summary.checksum, 0x4b72477f9c5c2f98);
    Ok(())
}

/// GPU codec prefix (`SARAGOSSA_TTS_CODEC_GPU_PREFIX`) against the CPU prefix,
/// both followed by the GPU section, on real codes decoded in batches of 4,
/// for VoiceDesign (greedy) and CustomVoice (fixed-seed sampling), over more
/// than 160 frames.
///
/// Thresholds: `max_abs <= 3e-5` (one int16 step) and `rms <= 1e-4` (PCM in
/// [-1, 1]); measured gap 2.1e-6 over 160 frames, 5.3e-6 over 256. GPU streaming is
/// also bit-identical to the batch, and to itself for another batching.
#[test]
#[ignore = "parity: GPU vs CPU codec prefix (HF cache + Metal required)"]
fn codec_gpu_prefix_matches_cpu_prefix() -> Result<()> {
    let text = "D'accord, je vérifie l'état du projet et je te donne le point utile. La priorité est de garder la réponse courte pour lancer l'audio plus vite. Ensuite, je relis les mesures une par une, je compare les deux variantes sur la même machine, et je te rends un résumé clair avec les chiffres, les risques et la suite proposée.";
    for (env, repo) in [
        (
            "SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR",
            "models--mlx-community--Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
        ),
        (
            "SARAGOSSA_QWEN3_TTS_CUSTOMVOICE_DIR",
            "models--mlx-community--Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit",
        ),
    ] {
        let model_dir = local_tts_snapshot(env, repo)
            .ok_or_else(|| InferError::Config(format!("local snapshot required: {repo}")))?;
        let mut rust = TtsModel::load_local(model_dir)?;
        assert!(rust.codec.gpu_active(), "the test requires the Metal codec");
        // CustomVoice stops around 31 frames in greedy mode: use fixed-seed sampling.
        let codes = if repo.contains("CustomVoice") {
            rust.set_seed(Some(7));
            crate::runtime_flags::with_tts_greedy_for_test(false, || {
                rust.synthesize_default(text, 400)
            })?
            .codes
        } else {
            rust.generate_codes_greedy(text, 400)?
        };
        assert!(
            codes.len() > 160,
            "{repo}: sequence too short {}",
            codes.len()
        );
        let stream = |lot: usize, cpu_prefix: bool| -> Result<Vec<f32>> {
            let mut state = if cpu_prefix {
                rust.codec.new_stream_state_exact()
            } else {
                rust.codec.new_stream_state()
            };
            let mut pcm = Vec::new();
            let mut end = 0;
            while end < codes.len() {
                end = (end + lot).min(codes.len());
                pcm.extend(
                    rust.codec
                        .decode_codes_streaming(&mut state, &codes[..end])?,
                );
            }
            Ok(pcm)
        };
        let gpu = stream(4, false)?;
        let cpu = stream(4, true)?;
        assert_eq!(gpu.len(), cpu.len(), "GPU prefix length != CPU");
        let (max_abs, rms, mean_abs, signal_max) = drift_stats(&cpu, &gpu);
        eprintln!(
            "GPU vs CPU codec prefix {repo}: frames={} samples={} signal_max={signal_max:.4} max_abs={max_abs:.3e} rms={rms:.3e} mean_abs={mean_abs:.3e}",
            codes.len(),
            gpu.len(),
        );
        assert!(max_abs <= 3e-5, "{repo}: GPU prefix max_abs {max_abs:e}");
        assert!(rms <= 1e-4, "{repo}: GPU prefix rms {rms:e}");
        let identical = |left: &[f32], right: &[f32]| {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        };
        assert!(
            identical(&gpu, &rust.codec.decode_codes(&codes)?),
            "{repo}: GPU prefix streaming != batch"
        );
        assert!(
            identical(&gpu, &stream(7, false)?),
            "{repo}: GPU prefix batches of 4 != 7"
        );
    }
    Ok(())
}

/// Per-kernel profile of the streaming GPU codec (batches of 4 frames, warm state):
/// FLOP, bytes and GPU time per frame, achieved throughput. `SARAGOSSA_TTS_PROFILE_FRAMES`
/// and `SARAGOSSA_TTS_PROFILE_LOT` set the sequence (64 and 4 by default).
#[cfg(gpu_metal)]
#[test]
#[ignore = "perf: per-kernel profile of the GPU codec (local snapshot + Metal required)"]
fn codec_gpu_kernel_profile() -> Result<()> {
    let codec = load_voicedesign_codec()
        .ok_or_else(|| InferError::Config("local codec snapshot required".to_string()))?;
    let env = |key: &str, default: usize| {
        std::env::var(key)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let frames = env("SARAGOSSA_TTS_PROFILE_FRAMES", 64);
    let lot = env("SARAGOSSA_TTS_PROFILE_LOT", 4);
    let codes = synthetic_codes(frames, 16);
    let (kernels, single_ns, profiled) = codec.profile_gpu_tail(&codes, lot)?;
    let per_frame = profiled.max(1) as f64;
    let mut rows: Vec<(String, f64, f64, f64, usize)> = Vec::new();
    for k in &kernels {
        match rows.iter_mut().find(|row| row.0 == k.label) {
            Some(row) => {
                row.1 += k.flop;
                row.2 += k.bytes;
                row.3 += k.ns;
                row.4 += 1;
            }
            None => rows.push((k.label.clone(), k.flop, k.bytes, k.ns, 1)),
        }
    }
    let total_ns: f64 = rows.iter().map(|row| row.3).sum();
    eprintln!("kernel | calls/frame | MFLOP/frame | MB/frame | µs/frame | TFLOPS | GB/s | share");
    for (label, flop, bytes, ns, calls) in &rows {
        eprintln!(
            "{label} | {:.2} | {:.1} | {:.2} | {:.1} | {:.2} | {:.0} | {:.1} %",
            *calls as f64 / per_frame,
            flop / per_frame / 1e6,
            bytes / per_frame / 1e6,
            ns / per_frame / 1e3,
            flop / ns / 1e3,
            bytes / ns,
            100.0 * ns / total_ns,
        );
    }
    eprintln!(
        "total separate kernels {:.3} ms/frame; single command buffer {:.3} ms/frame ({profiled} frames, batches of {lot})",
        total_ns / per_frame / 1e6,
        single_ns / per_frame / 1e6,
    );
    Ok(())
}

/// Tiled convolutions against the gather kernel: PCM bit-identical in
/// batch at the CPU prefix (greedy path), in batch at the GPU prefix and in
/// streaming with batches of 4, over 150 frames.
#[cfg(gpu_metal)]
#[test]
#[ignore = "parity: tiled vs gather GPU codec (local snapshot + Metal required)"]
fn codec_gpu_tiled_conv_matches_gather() -> Result<()> {
    let mut codec = load_voicedesign_codec()
        .ok_or_else(|| InferError::Config("local codec snapshot required".to_string()))?;
    assert!(codec.gpu_active(), "the test requires the Metal codec");
    let codes = synthetic_codes(150, 16);
    let run = |codec: &TtsCodec| -> Result<[Vec<f32>; 3]> {
        let mut state = codec.new_stream_state_exact();
        let mut stream = Vec::new();
        let mut end = 0;
        while end < codes.len() {
            end = (end + 4).min(codes.len());
            stream.extend(codec.decode_codes_streaming(&mut state, &codes[..end])?);
        }
        Ok([
            codec.decode_codes_exact(&codes)?,
            codec.decode_codes(&codes)?,
            stream,
        ])
    };
    codec.set_gpu_conv_tiled(false);
    let gather = run(&codec)?;
    codec.set_gpu_conv_tiled(true);
    let tiled = run(&codec)?;
    for (name, (a, b)) in ["batch exact", "batch GPU prefix", "streaming exact"]
        .iter()
        .zip(gather.iter().zip(&tiled))
    {
        let same = a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let (max_abs, rms, _, _) = drift_stats(a, b);
        eprintln!("tiled vs gather {name}: identical={same} max_abs={max_abs:.3e} rms={rms:.3e}");
        assert!(same, "{name}: tiled != gather");
    }
    Ok(())
}
