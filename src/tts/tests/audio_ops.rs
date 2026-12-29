//! Capture the predictor before discretization and the public sampled stream.
use super::*;
use crate::decode_resident::{TtsCodebookSample, TTS_SAMPLER_TRACE_K};
use crate::metal_backend::ops::shadow::{self, audio};
use crate::runtime_flags::{with_audio_ops, AudioOps};
use crate::tts::synth::StreamSchedule;

const TEXT: &str = "Bonjour, comment allez-vous ?";

fn replay_snapshot() -> Result<PathBuf> {
    // Runner only. OPS9_CUSTOM=1 selects CustomVoice instead of VoiceDesign.
    let custom = crate::runtime_flags::env_var_exact("OPS9_CUSTOM").as_deref() == Some("1");
    let (key, repo) = if custom {
        (
            "SARAGOSSA_QWEN3_TTS_CUSTOMVOICE_DIR",
            "models--mlx-community--Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit",
        )
    } else {
        (
            "SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR",
            "models--mlx-community--Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
        )
    };
    local_tts_snapshot(key, repo).ok_or_else(|| InferError::Config("missing TTS snapshot".into()))
}

#[test]
#[ignore = "inference: local Qwen3-TTS snapshot and Metal required"]
fn tts_audio_replay_real() -> Result<()> {
    let path = replay_snapshot()?;
    audio::replay("tts", || {
        let mut model = TtsModel::load_local(&path)?;
        // The worker can merge pending lots. Keep callback and dispatch
        // boundaries identical across both full shadow captures.
        model.stream_schedule = Some(StreamSchedule {
            overlap: false,
            first_lot: 2,
        });
        let config = model
            .generation_config
            .as_ref()
            .ok_or_else(|| InferError::Config("missing sampling parameters".into()))?;
        let predictor = &model.code_predictor;
        let weights = predictor
            .resolve_tts_codebook_weights(
                &model.code_predictor_projection,
                &model.code_predictor_heads,
                &model.code_predictor_embeddings,
            )?
            .ok_or_else(|| InferError::Metal("missing fused frame".into()))?;
        let mut cache = predictor
            .new_resident_decode_cache(17)?
            .ok_or_else(|| InferError::Metal("missing predictor cache".into()))?;
        let prepared = model.prepare_inputs(TEXT)?;
        let (_, state) = model.prefill_talker(&prepared.input)?;
        audio::floats(
            "talker",
            model.talker.logits_from_final_state(&state)?.data(),
        );
        // NOTE: Force cb0, the hidden row and the starting draw independently
        // of any preceding frame. Reuse the cache to check its reset.
        for seed in [0, 17, 42] {
            let sub = config.subtalker_params(seed);
            assert!((1..=TTS_SAMPLER_TRACE_K).contains(&sub.top_k));
            let sample = TtsCodebookSample {
                temperature: sub.temperature,
                top_k: sub.top_k,
                top_p: sub.top_p,
            };
            let first = model.codec_embed(&[seed as i32])?;
            let Some((codes, Some(trace))) = predictor.decode_tts_codebooks_resident(
                &mut cache,
                &weights,
                state.data(),
                first.data(),
                sample,
                DeterministicSampler::new(seed).state(),
                true,
            )?
            else {
                return Err(InferError::Metal("missing predictor trace".into()));
            };
            assert_eq!(codes.len(), 15);
            assert_eq!(trace.logits.len(), codes.len() * weights.vocab());
            assert_eq!(trace.distributions.len(), codes.len());
            for (head, dist) in trace.distributions.iter().enumerate() {
                assert!(!dist.is_empty() && dist.len() <= sub.top_k);
                assert!(dist
                    .iter()
                    .all(|&(id, p)| id < weights.vocab() && p.is_finite()));
                let row = &trace.logits[head * weights.vocab()..(head + 1) * weights.vocab()];
                audio::floats(&format!("logits {seed} {head}"), row);
                shadow::terminal(
                    &format!("distribution {seed} {head}"),
                    dist.iter()
                        .flat_map(|&(id, p)| [id as u32, p.to_bits()])
                        .collect(),
                );
            }
            shadow::terminal(&format!("codes {seed}"), codes);
        }
        model.set_seed(Some(17));
        let mut chunks = Vec::new();
        let stream = model.synthesize_default_streaming(TEXT, 5, |pcm| {
            audio::floats(&format!("chunk {}", chunks.len()), pcm);
            chunks.extend_from_slice(pcm);
            Ok(())
        })?;
        assert_eq!(stream.codes.len(), 5);
        assert!(stream.frame_limit_reached);
        assert!(stream.codes.iter().all(|row| row.len() == 16));
        assert_eq!(stream.sample_rate, 24000);
        assert_eq!(
            bytemuck::cast_slice::<_, u32>(&chunks),
            bytemuck::cast_slice::<_, u32>(&stream.samples)
        );
        shadow::terminal(
            "sampled",
            stream.codes.iter().flatten().map(|&id| id as u32).collect(),
        );
        audio::floats("stream", &stream.samples);
        audio::floats("pcm", &model.codec.decode_codes(&stream.codes)?);
        // Uneven chunks, no-op repeated boundary and one final row.
        let mut state = model.codec.new_stream_state();
        assert!(state.is_incremental());
        for end in [1, 4, 5] {
            let codes = &stream.codes[..end];
            let pcm = model.codec.decode_codes_streaming(&mut state, codes)?;
            audio::floats(&format!("prefix {end}"), &pcm);
            assert!(model
                .codec
                .decode_codes_streaming(&mut state, codes)?
                .is_empty());
            state.capture_audio_state()?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "inference: local Qwen3-TTS snapshot and Metal required"]
fn tts_audio_overlap_real() -> Result<()> {
    use sha2::{Digest, Sha256};

    let path = replay_snapshot()?;
    let run = |overlap| {
        let ops = AudioOps {
            predictor: overlap,
            cpu: overlap,
            ..AudioOps::default()
        };
        with_audio_ops(ops, || {
            let mut model = TtsModel::load_local(&path)?;
            model.set_seed(Some(17));
            model.stream_schedule = Some(StreamSchedule {
                overlap,
                first_lot: 2,
            });
            model.synthesize_default_streaming(TEXT, 5, |_| Ok(()))
        })
    };
    // Compare the public result only. The worker may coalesce any two lots.
    let control = run(false)?;
    let stream = run(true)?;
    assert_eq!(stream.codes, control.codes);
    assert_eq!(stream.codes.len(), 5);
    assert!(stream.codes.iter().all(|row| row.len() == 16));
    let samples = bytemuck::cast_slice::<_, u32>(&stream.samples);
    assert_eq!(samples.len(), 9600);
    assert_eq!(samples, bytemuck::cast_slice::<_, u32>(&control.samples));

    // The external runner also compares both records with the frozen stream.
    let codes = stream.codes.into_iter().flatten().collect::<Vec<_>>();
    let digest = |bytes: &[u8]| crate::hex(Sha256::digest(bytes));
    let math = crate::runtime_flags::metal_flags::metal_fast_math_enabled();
    eprintln!(
        "ops9-overlap math={} sampled={} stream={}",
        u8::from(math),
        digest(bytemuck::cast_slice(&codes)),
        digest(bytemuck::cast_slice(samples)),
    );
    Ok(())
}

#[test]
#[ignore = "inference: local Qwen3-TTS Base snapshot and Metal required"]
fn tts_clone_replay_real() -> Result<()> {
    let path = local_tts_snapshot(
        "SARAGOSSA_QWEN3_TTS_BASE_DIR",
        "models--mlx-community--Qwen3-TTS-12Hz-1.7B-Base-6bit",
    )
    .ok_or_else(|| InferError::Config("missing Base snapshot".into()))?;
    let (wav, text) = clone_reference_assets()?;
    audio::replay("clone", || {
        let model = TtsModel::load_clone_local(&path, &wav, &text)?;
        let ctx = model
            .clone_ctx
            .as_ref()
            .ok_or_else(|| InferError::Config("missing ICL context".into()))?;
        audio::floats("speaker", ctx.speaker_embed.data());
        shadow::terminal(
            "mimi",
            ctx.ref_codes
                .iter()
                .flatten()
                .map(|&id| id as u32)
                .collect(),
        );
        audio::floats(
            "codec_cpu",
            &model.codec.decode_codes_cpu(&synthetic_codes(5, 16))?,
        );
        Ok(())
    })
}
