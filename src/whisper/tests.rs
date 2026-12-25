use super::*;
use std::path::PathBuf;

#[test]
fn conv1d_mel_matches_manual_padding_stride() {
    let mel =
        Tensor::from_vec(vec![1, 4], vec![1.0, 2.0, 3.0, 4.0]).expect("invariant: mel is valid");
    let weight = Tensor::from_vec(vec![1, 1, 3], vec![1.0, 10.0, 100.0])
        .expect("invariant: weight is valid");
    let bias = Tensor::from_vec(vec![1], vec![0.5]).expect("invariant: bias is valid");
    let out = conv1d_mel_hf(&mel, &weight, &bias, 2, 1).expect("invariant: conv is valid");
    assert_eq!(out.shape(), &[2, 1]);
    assert_eq!(out.data(), &[210.5, 432.5]);
}

#[test]
fn non_causal_attention_identity_values() {
    let q =
        Tensor::from_vec(vec![2, 2], vec![10.0, 0.0, 0.0, 10.0]).expect("invariant: q is valid");
    let k = q.clone();
    let v = Tensor::from_vec(vec![2, 2], vec![1.0, 2.0, 4.0, 8.0]).expect("invariant: v is valid");
    let out =
        multi_head_attention(&q, &k, &v, 1, false, ForwardRuntime::cpu()).expect("invariant: attn");
    assert!((out.data()[0] - 1.0).abs() < 1.0e-5);
    assert!((out.data()[1] - 2.0).abs() < 1.0e-5);
    assert!((out.data()[2] - 4.0).abs() < 1.0e-5);
    assert!((out.data()[3] - 8.0).abs() < 1.0e-5);
}

#[test]
fn causal_attention_masks_future_values() {
    let q = Tensor::from_vec(vec![2, 1], vec![1.0, 1.0]).expect("invariant: q is valid");
    let k = Tensor::from_vec(vec![2, 1], vec![1.0, 1.0]).expect("invariant: k is valid");
    let v = Tensor::from_vec(vec![2, 1], vec![3.0, 30.0]).expect("invariant: v is valid");
    let out = multi_head_attention(&q, &k, &v, 1, true, ForwardRuntime::cpu())
        .expect("invariant: causal attn");
    assert!((out.data()[0] - 3.0).abs() < 1.0e-5);
    assert!(out.data()[1] > 3.0);
}

#[test]
fn cross_attention_accepts_distinct_lengths() {
    let q = Tensor::from_vec(vec![1, 2], vec![1.0, 0.0]).expect("invariant: q is valid");
    let k = Tensor::from_vec(vec![2, 2], vec![4.0, 0.0, 0.0, 4.0]).expect("invariant: k is valid");
    let v =
        Tensor::from_vec(vec![2, 2], vec![10.0, 0.0, 0.0, 20.0]).expect("invariant: v is valid");
    let out = multi_head_attention(&q, &k, &v, 1, false, ForwardRuntime::cpu())
        .expect("invariant: cross-attn");
    assert_eq!(out.shape(), &[1, 2]);
    assert!(out.data()[0] > out.data()[1]);
}

#[test]
fn rejects_invalid_config_heads() {
    let cfg = WhisperConfig {
        d_model: 5,
        encoder_attention_heads: 2,
        encoder_layers: 1,
        decoder_attention_heads: 1,
        decoder_layers: 1,
        num_mel_bins: 80,
        max_target_positions: 16,
        vocab_size: 8,
    };
    assert!(cfg.validate().is_err());
}

/// metal-rs mel frontend ≡ frozen mlx-rs golden (no mlx-rs, no model: pure DSP
/// on the golden 16 kHz PCM input). Same tolerances as `live_log_mel_*`.
// NOTE: the golden was captured on Apple Silicon (aarch64); on x86 the FFT and
// libm rounding differ (gap measured on Linux/Windows CI), so the tolerance is
// not widened and the test stays limited to the capture architecture.
#[test]
#[cfg(target_arch = "aarch64")]
fn golden_log_mel_matches_fixture() -> Result<()> {
    let (_, samples) = crate::golden::read_f32("whisper_samples16k")?;
    let (mel_shape, ref_mel) = crate::golden::read_f32("whisper_mel")?;
    let n_mels = mel_shape[0];
    let frames = mel_shape[1];
    let mel = log_mel_spectrogram(&samples, n_mels)?;
    assert_eq!(mel.shape(), &[n_mels, frames]);
    let (max_abs, mean_abs) = drift(mel.data(), &ref_mel);
    assert!(mean_abs < 1.0e-6, "mean mel drift too high: {mean_abs:.6e}");
    assert!(max_abs < 1.0e-5, "max mel drift too high: {max_abs:.6e}");
    Ok(())
}

/// The frame-parallel log-mel stays bit-identical to the sequential computation.
#[test]
fn log_mel_parallel_matches_serial_bitwise() -> Result<()> {
    let samples: Vec<f32> = (0..N_SAMPLES / 3)
        .map(|i| ((i as f32) * 0.013).sin() * 0.5 + ((i * 7919) % 101) as f32 * 1.0e-3)
        .collect();
    for bins in [80, 128] {
        let serial = log_mel_impl(&samples, bins, false)?;
        let parallel = log_mel_impl(&samples, bins, true)?;
        let bits = |t: &Tensor| t.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&serial), bits(&parallel), "bins={bins}");
    }
    Ok(())
}

/// metal-rs Whisper encoder ≡ frozen mlx-rs golden (no mlx-rs; loads the local
/// whisper-tiny snapshot for metal-rs inference). Same tolerances as `live_encoder_*`.
#[test]
#[ignore = "golden: loads whisper-tiny (HF cache) for metal-rs Metal inference"]
fn golden_encoder_matches_fixture() -> Result<()> {
    let Some(model_dir) = local_whisper_tiny_dir() else {
        eprintln!("skip: openai/whisper-tiny snapshot missing from the HF cache");
        return Ok(());
    };
    let (in_shape, mel_prefix) = crate::golden::read_f32("whisper_encoder_input_mel")?;
    let n_mels = in_shape[0];
    let keep_frames = in_shape[1];
    let (out_shape, ref_data) = crate::golden::read_f32("whisper_encoder_out")?;
    let ref_seq = out_shape[0];
    let ref_dim = out_shape[1];

    let encoder = WhisperEncoder::from_model_dir(model_dir)?;
    let mel_tensor = Tensor::from_vec(vec![n_mels, keep_frames], mel_prefix)?;
    let got = encoder.encode_mel(&mel_tensor, ForwardRuntime::cpu())?;
    assert_eq!(got.shape(), &[ref_seq, ref_dim]);
    let (max_abs, mean_abs) = drift(got.data(), &ref_data);

    #[cfg(gpu_metal)]
    if let Some(metal) = crate::test_support::metal_executor()? {
        let got_metal = encoder.encode_mel(&mel_tensor, ForwardRuntime::metal(&metal))?;
        assert_eq!(got_metal.shape(), &[ref_seq, ref_dim]);
        let (metal_max_abs, metal_mean_abs) = drift(got_metal.data(), &ref_data);
        assert!(
            metal_mean_abs < 2.0e-2,
            "mean Metal drift too high: {metal_mean_abs:.6e}"
        );
        assert!(
            metal_max_abs < 3.0e-1,
            "max Metal drift too high: {metal_max_abs:.6e}"
        );
    }
    assert!(mean_abs < 1.0e-2, "mean drift too high: {mean_abs:.6e}");
    assert!(max_abs < 2.0e-1, "max drift too high: {max_abs:.6e}");
    Ok(())
}

/// Resident features (no intermediate readback) against the host path
/// `SARAGOSSA_STT_FEATURES_HOST=1`: bit-identical on whisper-tiny.
#[cfg(gpu_metal)]
#[test]
#[ignore = "inference: local whisper-tiny and GPU lock required"]
fn resident_features_match_host_path_bitwise() -> Result<()> {
    let Some(model_dir) = local_whisper_tiny_dir() else {
        return Err(crate::InferError::Config(
            "whisper-tiny snapshot required".into(),
        ));
    };
    let encoder = WhisperEncoder::from_model_dir(model_dir)?;
    let metal = crate::MetalExecutor::new()?;
    // Deterministic 5 s signal at 16 kHz: sum of two sines.
    let samples: Vec<f32> = (0..80_000)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            0.3 * (440.0 * std::f32::consts::TAU * t).sin()
                + 0.1 * (1_234.0 * std::f32::consts::TAU * t).sin()
        })
        .collect();
    let host = encoder.encode_samples(&samples, ForwardRuntime::metal(&metal))?;
    let resident = encoder
        .encode_samples_resident(&samples, &metal)?
        .ok_or_else(|| crate::InferError::Config("resident path unavailable".into()))?;
    let (rows, cols) = host.as_matrix()?;
    assert_eq!((resident.rows, resident.cols), (rows, cols));
    let got = crate::metal_backend::read_f32_buffer(&resident.buffer, rows * cols)?;
    assert!(!got.is_empty() && got.iter().all(|v| v.is_finite()));
    for (index, (a, b)) in got.iter().zip(host.data()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "feature {index}");
    }
    // With NA, the resident encoder keeps no f32 GPU copy of the projections.
    let enc = encoder.build_resident(&metal)?;
    let na = metal.whisper_encoder_na_available();
    assert!(enc
        .layers
        .iter()
        .all(|l| l.q.weight.is_none() == na && l.fc2.weight.is_none() == na));
    Ok(())
}

fn local_whisper_tiny_dir() -> Option<PathBuf> {
    if let Some(path) = crate::runtime_flags::env_var("SARAGOSSA_WHISPER_TINY_DIR") {
        let path = PathBuf::from(path);
        if path.join("config.json").is_file() && path.join("model.safetensors").is_file() {
            return Some(path);
        }
    }
    let snapshot = crate::hf_resolve::hf_cache_dir_from_env().and_then(|hub| {
        let snapshots = hub.join("models--openai--whisper-tiny/snapshots");
        std::fs::read_dir(snapshots)
            .ok()?
            .flatten()
            .map(|entry| entry.path())
            .find(|path| {
                path.join("config.json").is_file() && path.join("model.safetensors").is_file()
            })
    });
    crate::test_support::require_real_model(snapshot, "openai/whisper-tiny snapshot")
}

fn drift(left: &[f32], right: &[f32]) -> (f32, f32) {
    assert_eq!(left.len(), right.len());
    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f32;
    for (left, right) in left.iter().zip(right.iter()) {
        let diff = (left - right).abs();
        max_abs = max_abs.max(diff);
        sum_abs += diff;
    }
    (max_abs, sum_abs / left.len().max(1) as f32)
}
