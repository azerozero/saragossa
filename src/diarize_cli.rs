//! `saragossa diarize` : offline diarization of a WAV to RTTM or JSON.
use crate::{cli_error, CliResult};
use saragossa::diarization::{to_json, to_rttm, DiarizationModel};
use saragossa::wire_audio::{AudioParseError, MAX_WAV_SAMPLES};
use saragossa::ForwardRuntime;
use std::io::Read;
use std::path::PathBuf;

// PCM up to 32 bits, with a bounded margin for headers and metadata.
const MAX_WAV_BYTES: u64 = MAX_WAV_SAMPLES * 4 + 64 * 1024;

fn read_audio(reader: impl Read) -> saragossa::wire_audio::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    // The sentinel byte also detects a file that grows while it is read.
    reader
        .take(MAX_WAV_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| AudioParseError(format!("WAV read: {e}")))?;
    if bytes.len() as u64 > MAX_WAV_BYTES {
        return Err(AudioParseError(format!(
            "WAV exceeds {MAX_WAV_BYTES} bytes"
        )));
    }
    Ok(bytes)
}

const HELP: &str = "saragossa diarize --model-dir DOSSIER [--format rttm|json] [--cpu] AUDIO.wav\n\
Offline diarization with nvidia/Nemotron-3-Diarization (at most 8 speakers, in order of arrival).\n\
Mono or multichannel WAV, resampled to 16 kHz; segments at threshold 0.5 on stdout.";

pub(crate) fn run(args: impl Iterator<Item = String>) -> CliResult<()> {
    let mut model_dir = None;
    let mut audio = None;
    let mut json = false;
    let mut metal = true;
    let mut args = args;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--model-dir" => {
                model_dir = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| cli_error("--model-dir requires a path"))?,
                ));
            }
            "--format" => match args.next().as_deref() {
                Some("rttm") => json = false,
                Some("json") => json = true,
                other => return Err(cli_error(format!("--format rttm|json, got {other:?}"))),
            },
            "--cpu" => metal = false,
            _ if !arg.starts_with('-') && audio.is_none() => audio = Some(PathBuf::from(arg)),
            _ => return Err(cli_error(format!("argument diarize inconnu : {arg}"))),
        }
    }
    let model_dir = model_dir.ok_or_else(|| cli_error("--model-dir requis"))?;
    let audio = audio.ok_or_else(|| cli_error("audio file required"))?;
    let file =
        std::fs::File::open(&audio).map_err(|e| cli_error(format!("{}: {e}", audio.display())))?;
    let bytes = read_audio(file)?;
    let samples = saragossa::wire_audio::wav_to_mono_16k(&bytes)?;
    let model = DiarizationModel::from_model_dir(&model_dir)?;
    #[cfg(gpu_metal)]
    let executor = if metal {
        Some(saragossa::MetalExecutor::new()?)
    } else {
        None
    };
    #[cfg(gpu_metal)]
    let runtime = executor
        .as_ref()
        .map_or_else(ForwardRuntime::cpu, ForwardRuntime::metal);
    #[cfg(not(gpu_metal))]
    let runtime = if metal {
        return Err(cli_error(
            "Metal diarization backend unavailable: use --cpu or rebuild with --features metal",
        ));
    } else {
        ForwardRuntime::cpu()
    };
    let out = model.diarize(&samples, runtime)?;
    let uri = audio
        .file_stem()
        .map_or_else(|| "audio".to_string(), |s| s.to_string_lossy().into_owned());
    if json {
        println!(
            "{}",
            serde_json::json!({"uri": uri, "duration": samples.len() as f64 / 16_000.0, "segments": to_json(&out.segments)})
        );
    } else {
        print!("{}", to_rttm(&out.segments, &uri));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diar_audio_read_is_bounded() -> saragossa::wire_audio::Result<()> {
        // A stream larger than the limit must consume only the sentinel.
        let mut source = std::io::repeat(0).take(MAX_WAV_BYTES + 100);
        let result = read_audio(&mut source);
        assert!(matches!(result, Err(AudioParseError(message)) if message.contains("bytes")));
        assert_eq!(source.limit(), 99);
        let at_limit = read_audio(std::io::repeat(0).take(MAX_WAV_BYTES))?;
        assert_eq!(at_limit.len() as u64, MAX_WAV_BYTES);
        assert_eq!(read_audio(&b"RIFF"[..])?, b"RIFF");
        Ok(())
    }
}
