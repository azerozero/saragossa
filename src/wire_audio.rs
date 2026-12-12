//! Decoding of transport audio inputs, with no model or GPU runtime.
use hound::{SampleFormat, WavReader};
use std::io::Cursor;

/// Invalid WAV or multipart input.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct AudioParseError(pub String);

/// Audio decoding result.
pub type Result<T> = std::result::Result<T, AudioParseError>;

/// PCM sample rate expected by Whisper.
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;
/// Sample rates accepted for WAV inputs.
pub const WAV_SAMPLE_RATE_RANGE: std::ops::RangeInclusive<u32> = 8_000..=192_000;
/// Bound on interleaved PCM values before allocation.
pub const MAX_WAV_SAMPLES: u64 = 8_000_000;

/// Un champ de formulaire `multipart/form-data`.
#[derive(Debug)]
pub struct MultipartField {
    pub name: String,
    #[allow(dead_code, reason = "kept for diagnosing multipart parts")]
    pub filename: Option<String>,
    pub data: Vec<u8>,
}

pub fn text_field(fields: &[MultipartField], name: &str) -> Option<String> {
    let value = fields
        .iter()
        .find(|field| field.name == name)
        .map(|field| String::from_utf8_lossy(&field.data).trim().to_string())?;
    (!value.is_empty()).then_some(value)
}

/// Extracts the `boundary` value of a multipart Content-Type.
pub fn extract_boundary(content_type: &str) -> Option<String> {
    for part in content_type.split(';') {
        let Some((name, value)) = part.trim().split_once('=') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("boundary") {
            let value = value.trim().trim_matches('"');
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    None
}

/// Parses a `multipart/form-data` body by hand (the server has no HTTP crate).
pub fn parse_multipart(body: &[u8], boundary: &str) -> Result<Vec<MultipartField>> {
    let delimiter = format!("--{boundary}");
    let delimiter = delimiter.as_bytes();
    let closing = format!("\r\n--{boundary}");
    let closing = closing.as_bytes();
    let mut index = find_sub(body, delimiter)
        .ok_or_else(|| AudioParseError("multipart delimiter missing".to_string()))?;
    let mut fields = Vec::new();
    loop {
        let after_delim = index + delimiter.len();
        // `--` after the delimiter marks the closing boundary.
        if body[after_delim..].starts_with(b"--") {
            break;
        }
        let part_start = if body[after_delim..].starts_with(b"\r\n") {
            after_delim + 2
        } else {
            return Err(AudioParseError(
                "multipart delimiter without line end".to_string(),
            ));
        };
        let next = find_sub(&body[part_start..], closing).ok_or_else(|| {
            AudioParseError("multipart part without following delimiter".to_string())
        })?;
        fields.push(parse_part(&body[part_start..part_start + next])?);
        // Repositions on the next delimiter (skips the leading `\r\n`).
        index = part_start + next + 2;
    }
    Ok(fields)
}

fn parse_part(part: &[u8]) -> Result<MultipartField> {
    let split = find_sub(part, b"\r\n\r\n")
        .ok_or_else(|| AudioParseError("multipart part without headers".to_string()))?;
    let headers = std::str::from_utf8(&part[..split])
        .map_err(|e| AudioParseError(format!("multipart headers are not UTF-8: {e}")))?;
    let data = part[split + 4..].to_vec();
    let mut name = None;
    let mut filename = None;
    for line in headers.split("\r\n") {
        let Some((header, value)) = line.split_once(':') else {
            continue;
        };
        if header.trim().eq_ignore_ascii_case("content-disposition") {
            (name, filename) = parse_content_disposition(value);
        }
    }
    let name =
        name.ok_or_else(|| AudioParseError("Content-Disposition without name".to_string()))?;
    Ok(MultipartField {
        name,
        filename,
        data,
    })
}

fn parse_content_disposition(value: &str) -> (Option<String>, Option<String>) {
    let mut name = None;
    let mut filename = None;
    for part in value.split(';') {
        let Some((key, raw)) = part.trim().split_once('=') else {
            continue;
        };
        let raw = raw.trim().trim_matches('"').to_string();
        match key.trim().to_ascii_lowercase().as_str() {
            "name" => name = Some(raw),
            "filename" => filename = Some(raw),
            _ => {}
        }
    }
    (name, filename)
}

fn find_sub(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Decodes a WAV into mono f32 samples @ 16 kHz (Whisper format).
pub fn wav_to_mono_16k(bytes: &[u8]) -> Result<Vec<f32>> {
    let (mono, rate) = wav_to_mono(bytes)?;
    downsample(&mono, rate, WHISPER_SAMPLE_RATE)
}

/// Input formats decoded by [`audio_to_mono_16k`], for error messages.
pub const SUPPORTED_AUDIO_INPUTS: &str =
    "WAV, MP3, M4A/MP4 (AAC-LC), OGG (Vorbis, Opus), WebM/MKV (Opus, Vorbis), FLAC";

/// Decodes an audio file (WAV or, with the `stt` feature, a compressed
/// format) into mono f32 @ 16 kHz. WAV keeps its strict decoder.
pub fn audio_to_mono_16k(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.starts_with(b"RIFF") {
        return wav_to_mono_16k(bytes);
    }
    #[cfg(feature = "stt")]
    {
        let (mono, rate) = compressed::decode_to_mono(bytes)?;
        downsample(&mono, rate, WHISPER_SAMPLE_RATE)
    }
    #[cfg(not(feature = "stt"))]
    Err(AudioParseError(
        "unsupported audio format: WAV only (compressed formats need the stt feature)".into(),
    ))
}

/// Compressed formats through Symphonia (pure Rust) and `symphonia-opus`.
#[cfg(feature = "stt")]
mod compressed {
    use std::io::Cursor;
    use std::sync::OnceLock;

    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::codecs::registry::CodecRegistry;
    use symphonia::core::common::Tier;
    use symphonia::core::errors::Error;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    use super::{validate_wav_limits, AudioParseError, Result, SUPPORTED_AUDIO_INPUTS};

    fn codecs() -> &'static CodecRegistry {
        static CODECS: OnceLock<CodecRegistry> = OnceLock::new();
        CODECS.get_or_init(|| {
            let mut registry = CodecRegistry::new();
            symphonia::default::register_enabled_codecs(&mut registry);
            // NOTE: as a fallback, a Symphonia Opus decoder would take precedence.
            registry.register_audio_decoder_at_tier::<symphonia_opus::OpusDecoder>(Tier::Fallback);
            registry
        })
    }

    fn unsupported(cause: impl std::fmt::Display) -> AudioParseError {
        AudioParseError(format!(
            "unsupported audio format ({cause}); accepted formats: {SUPPORTED_AUDIO_INPUTS}"
        ))
    }

    /// Decodes the first audio track to mono f32 at its original sample rate.
    pub(super) fn decode_to_mono(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
        let source = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
        let mut format = symphonia::default::get_probe()
            .probe(
                &Hint::new(),
                source,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .map_err(unsupported)?;
        let (track_id, params) = format
            .first_track_known_codec(TrackType::Audio)
            .and_then(|track| Some((track.id, track.codec_params.as_ref()?.audio()?.clone())))
            .ok_or_else(|| unsupported("no audio track"))?;
        let mut decoder = codecs()
            .make_audio_decoder(&params, &AudioDecoderOptions::default())
            .map_err(unsupported)?;
        let invalid = |e: Error| AudioParseError(format!("invalid audio: {e}"));
        let mut rate = params.sample_rate.unwrap_or(0);
        let mut mono = Vec::new();
        let mut frame: Vec<f32> = Vec::new();
        loop {
            let packet = match format.next_packet() {
                Ok(Some(packet)) => packet,
                Ok(None) => break,
                // Truncated end of stream: keep what was decoded.
                Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(invalid(e)),
            };
            if packet.track_id != track_id {
                continue;
            }
            let buffer = match decoder.decode(&packet) {
                Ok(buffer) => buffer,
                // A corrupted packet is skipped, as a player would.
                Err(Error::DecodeError(_)) => continue,
                Err(e) => return Err(invalid(e)),
            };
            rate = buffer.spec().rate();
            let channels = buffer.spec().channels().count().max(1);
            buffer.copy_to_vec_interleaved(&mut frame);
            mono.extend(
                frame
                    .chunks(channels)
                    .map(|samples| samples.iter().sum::<f32>() / channels as f32),
            );
            validate_wav_limits(rate, 1, mono.len() as u64)?;
        }
        if mono.is_empty() {
            return Err(AudioParseError("audio without decoded samples".into()));
        }
        validate_wav_limits(rate, 1, mono.len() as u64)?;
        Ok((mono, rate))
    }
}

/// Decodes and validates a WAV into mono f32 samples, at its original sample rate.
pub fn wav_to_mono(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    wav_to_mono_validated(bytes, |_, _| Ok(()))
}

/// Applies a business limit before any allocation of the decoded samples.
pub(crate) fn wav_to_mono_validated(
    bytes: &[u8],
    validate: impl FnOnce(u64, u32) -> Result<()>,
) -> Result<(Vec<f32>, u32)> {
    let invalid_wav = |e| AudioParseError(format!("invalid WAV: {e}"));
    let mut cursor = Cursor::new(bytes);
    let file_len = hound::read_wave_header(&mut cursor).map_err(invalid_wav)?;
    if file_len > bytes.len() as u64 {
        return Err(AudioParseError(
            "truncated WAV: RIFF size larger than body".into(),
        ));
    }
    let reader = WavReader::new(Cursor::new(bytes)).map_err(invalid_wav)?;
    let spec = reader.spec();
    let samples_len = u64::from(reader.len());
    let data_start = reader.into_inner().position() as usize;
    // Hound's cursor sits right after the data chunk size.
    let size_bytes = bytes
        .get(data_start.saturating_sub(4)..data_start)
        .and_then(|raw| raw.try_into().ok())
        .ok_or_else(|| AudioParseError("WAV without data size".into()))?;
    let data_len = u32::from_le_bytes(size_bytes);
    // Hound infers the iterator length from the header, without checking the body.
    // Check the stored bytes (including sample padding) before collect.
    if data_start as u64 + u64::from(data_len) > file_len {
        return Err(AudioParseError(
            "truncated WAV: data chunk larger than RIFF body".into(),
        ));
    }
    validate_wav_limits(spec.sample_rate, spec.channels, samples_len)?;
    validate(
        samples_len.div_ceil(u64::from(spec.channels)),
        spec.sample_rate,
    )?;
    let mut reader = WavReader::new(Cursor::new(bytes)).map_err(invalid_wav)?;
    let samples: Vec<f32> = match spec.sample_format {
        SampleFormat::Int => match spec.bits_per_sample {
            16 => reader
                .samples::<i16>()
                .map(|sample| sample.map(|value| f32::from(value) / f32::from(i16::MAX)))
                .collect::<std::result::Result<Vec<_>, _>>(),
            bits @ (24 | 32) => {
                // hound returns the 24-bit value as is in an i32, without shifting it.
                let full_scale = ((1_u64 << (bits - 1)) - 1) as f32;
                reader
                    .samples::<i32>()
                    .map(|sample| sample.map(|value| value as f32 / full_scale))
                    .collect()
            }
            other => {
                return Err(AudioParseError(format!(
                    "unsupported WAV depth: {other} bits"
                )))
            }
        },
        SampleFormat::Float => reader.samples::<f32>().collect(),
    }
    .map_err(invalid_wav)?;
    Ok((to_mono(&samples, spec.channels as usize), spec.sample_rate))
}

pub fn validate_wav_limits(sample_rate: u32, channels: u16, samples: u64) -> Result<()> {
    if !WAV_SAMPLE_RATE_RANGE.contains(&sample_rate) {
        return Err(AudioParseError(format!(
            "WAV sample rate out of range 8000–192000 Hz: {sample_rate}"
        )));
    }
    if channels == 0 {
        return Err(AudioParseError("WAV without channels".into()));
    }
    if samples > MAX_WAV_SAMPLES {
        return Err(AudioParseError(format!(
            "WAV exceeds {MAX_WAV_SAMPLES} samples"
        )));
    }
    Ok(())
}

/// Folds interleaved channels to mono by averaging.
fn to_mono(samples: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return samples.to_vec();
    }
    samples
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

/// Linearly resamples to `target_rate` (up/downsampling).
pub fn downsample(samples: &[f32], input_rate: u32, target_rate: u32) -> Result<Vec<f32>> {
    validate_wav_limits(input_rate, 1, samples.len() as u64)?;
    validate_wav_limits(target_rate, 1, 0)?;
    if input_rate == target_rate || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    if input_rate < target_rate {
        let ratio = f64::from(target_rate) / f64::from(input_rate);
        let out_len = (samples.len() as f64 * ratio) as usize;
        validate_wav_limits(target_rate, 1, out_len as u64)?;
        return Ok((0..out_len)
            .map(|i| samples[((i as f64 / ratio) as usize).min(samples.len() - 1)])
            .collect());
    }
    let ratio = f64::from(input_rate) / f64::from(target_rate);
    let out_len = (samples.len() as f64 / ratio) as usize;
    validate_wav_limits(target_rate, 1, out_len as u64)?;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let start = (i as f64 * ratio) as usize;
        let end = (((i + 1) as f64) * ratio) as usize;
        let slice = &samples[start..end.min(samples.len())];
        if !slice.is_empty() {
            out.push(slice.iter().sum::<f32>() / slice.len() as f32);
        }
    }
    Ok(out)
}
