//! Forced prefix followed by an independent argmax and timestamped decode.
use super::*;
use crate::metal_backend::{
    ops::shadow::{self, audio},
    read_f32_buffer, WhisperStepEmit, WhisperStepOutput,
};

#[test]
#[ignore = "inference: local Whisper checkpoint and Metal required"]
fn whisper_audio_replay_real() -> Result<()> {
    // Runner only. OPS9_SMALL=1 selects the small checkpoint instead of tiny.
    let key = if crate::runtime_flags::env_var_exact("OPS9_SMALL").as_deref() == Some("1") {
        "SARAGOSSA_WHISPER_SMALL_DIR"
    } else {
        "SARAGOSSA_WHISPER_TINY_DIR"
    };
    let path = crate::runtime_flags::env_var_exact(key)
        .ok_or_else(|| InferError::Config("missing Whisper snapshot".into()))?;
    let (_, samples) = crate::golden::read_f32("whisper_samples16k")?;
    let model = WhisperModel::from_model_dir(path)?;
    audio::replay("whisper", || {
        let ex = crate::MetalExecutor::new()?;
        let runtime = ForwardRuntime::metal(&ex);
        let features = model
            .encoder
            .encode_samples_resident(&samples, &ex)?
            .ok_or_else(|| InferError::Metal("missing resident features".into()))?;
        let dim = features.cols;
        let dec = model.decoder.build_resident_decoder(&ex)?;
        let prompt = model.prompt("fr", WhisperTask::Transcribe, false)?;
        let mut kv = ex.build_whisper_decode_kv_from_resident(&features, &dec, prompt.len() + 1)?;
        assert_eq!(kv.cross_len, features.rows);
        audio::floats(
            "features",
            &read_f32_buffer(&features.buffer, features.rows * dim)?,
        );
        for (i, (k, v)) in kv.cross_keys.iter().zip(&kv.cross_values).enumerate() {
            for (name, buffer) in [("cross_k", k), ("cross_v", v)] {
                audio::floats(
                    &format!("{name} {i}"),
                    &read_f32_buffer(buffer, kv.cross_len * dim)?,
                );
            }
        }
        shadow::terminal("prompt", prompt.clone());
        for (pos, &token) in prompt.iter().chain([&42]).enumerate() {
            let input = model.decoder.embed_tokens_at(&[token], pos)?;
            let emit = if pos == prompt.len() {
                WhisperStepEmit::Argmax
            } else {
                WhisperStepEmit::Hidden
            };
            match ex.encode_whisper_decode_step(&input, &dec, &mut kv, emit)? {
                WhisperStepOutput::Hidden(h) => {
                    let logits = model.decoder.decoder_head(&Tensor::row(h)?, runtime)?;
                    audio::floats(&format!("logits {pos}"), logits.data());
                }
                WhisperStepOutput::Token(next) => shadow::terminal("next", vec![next]),
                WhisperStepOutput::Advanced => {
                    return Err(InferError::Metal("missing output".into()))
                }
            }
            assert_eq!(kv.len, pos + 1);
            for (i, (k, v)) in kv.self_keys.iter().zip(&kv.self_values).enumerate() {
                for (name, buffer) in [("self_k", k), ("self_v", v)] {
                    audio::floats(
                        &format!("{name} {pos} {i}"),
                        &read_f32_buffer(buffer, kv.len * dim)?,
                    );
                }
            }
        }
        // NOTE: Include the actual time rules and text, separately from forced logits.
        let transcript = model.transcribe_verbose(&samples, "fr", runtime)?;
        assert!(!transcript.segments.is_empty());
        let bytes =
            serde_json::to_vec(&transcript).map_err(|e| InferError::Config(e.to_string()))?;
        shadow::terminal("timestamps", bytes.into_iter().map(u32::from).collect());
        Ok(())
    })
}
