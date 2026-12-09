//! Local recipes: the long PCM is built from the embedded voice.
use super::*;

fn voice_16k() -> Vec<f32> {
    let bytes = include_bytes!("../../../../assets/voices/reti-fr.wav");
    let mut wav = hound::WavReader::new(std::io::Cursor::new(bytes))
        .expect("invariant: embedded WAV is valid");
    assert_eq!(wav.spec().channels, 1);
    assert_eq!(wav.spec().bits_per_sample, 16);
    let rate = wav.spec().sample_rate;
    let pcm: Vec<f32> = wav
        .samples::<i16>()
        .map(|s| f32::from(s.expect("invariant: embedded PCM is valid")) / 32768.0)
        .collect();
    crate::audio_resample::resample(&pcm, rate, 16_000)
        .expect("invariant: embedded WAV sample rate is valid")
}

fn long_voice() -> Vec<f32> {
    let voice = voice_16k();
    assert!(voice.len() < 28 * 16_000);
    // Two identical 30 s windows; each pause leaves the cut at 30 s.
    let mut block = vec![0.0; 16_000];
    block.extend_from_slice(&voice);
    block.resize(30 * 16_000, 0.0);
    block.repeat(2)
}

#[test]
fn long_fixture_covers_every_sample() {
    let pcm = long_voice();
    let ranges = super::super::super::segments::audio_segments(&pcm);
    assert_eq!(ranges, vec![0..480_000, 480_000..960_000]);
    assert_eq!(ranges.iter().map(|r| r.len()).sum::<usize>(), pcm.len());
    for range in ranges {
        assert!(pcm[range].iter().any(|x| x.abs() > 0.01));
    }
}

#[test]
#[ignore = "quality: local Whisper and Metal required, no download"]
fn quality_whisper_long_audio_keeps_every_chunk() -> Result<()> {
    let path = local_whisper_tiny_dir()
        .ok_or_else(|| InferError::Config("local Whisper snapshot required".into()))?;
    let model = WhisperModel::from_model_dir(path)?;
    let runtime = live_runtime();
    let pcm = long_voice();
    let (one, language) = model.transcribe(&pcm[..480_000], "fr", runtime)?;
    assert_eq!(language, "fr");
    assert!(
        !one.trim().is_empty(),
        "the spoken control must be transcribed"
    );
    let (all, language) = model.transcribe(&pcm, "fr", runtime)?;
    assert_eq!(language, "fr");
    // Oracle independent of the segmentation: two occurrences, in the same order.
    assert_eq!(all, format!("{one} {one}"));
    Ok(())
}

#[test]
#[ignore = "quality: local Whisper and Metal required, no download"]
fn quality_whisper_five_seconds_silence_is_empty() -> Result<()> {
    let path = local_whisper_tiny_dir()
        .ok_or_else(|| InferError::Config("local Whisper snapshot required".into()))?;
    let model = WhisperModel::from_model_dir(path)?;
    let (text, language) = model.transcribe(&vec![0.0; 5 * 16_000], "fr", live_runtime())?;
    assert_eq!(language, "fr");
    assert!(text.trim().is_empty(), "hallucination on silence: {text:?}");
    Ok(())
}

#[test]
#[ignore = "quality: local Whisper and Metal required, no download"]
fn quality_whisper_translate_french_voice_to_english() -> Result<()> {
    let path = local_whisper_tiny_dir()
        .ok_or_else(|| InferError::Config("local Whisper snapshot required".into()))?;
    let model = WhisperModel::from_model_dir(path)?;
    let runtime = live_runtime();
    let voice = voice_16k();
    let (french, _) = model.transcribe(&voice, "fr", runtime)?;
    // `auto` detects French and sets its token: same prefix as `fr`.
    assert_eq!(
        model.translate(&voice, "auto", runtime)?.0,
        model.translate(&voice, "fr", runtime)?.0
    );
    for lang in ["fr", "auto"] {
        let (english, language) = model.translate(&voice, lang, runtime)?;
        eprintln!("{lang}: {french:?} -> {english:?}");
        assert_eq!(language, lang);
        assert!(!english.trim().is_empty(), "empty translation");
        assert_ne!(english, french, "the translate task must change the text");
        // Coarse but independent oracle: English has no accents.
        assert!(
            !english.contains(['é', 'è', 'à', 'ê', 'ç']),
            "non-English text: {english:?}"
        );
    }
    let verbose = model.translate_verbose(&voice, "auto", runtime)?;
    eprintln!("verbose auto: {:?}", verbose.text);
    assert_eq!(verbose.language, "fr", "detected source language");
    assert!(!verbose.segments.is_empty());
    assert!(!verbose.text.contains(['é', 'è', 'à', 'ê', 'ç']));
    Ok(())
}
