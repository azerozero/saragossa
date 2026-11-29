use super::*;
use std::cell::Cell;
use std::io;
use std::rc::Rc;

#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
    flushes: Rc<Cell<usize>>,
    fail_after: Option<usize>,
    fail_flush: Option<usize>,
}

impl Write for Writer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let available = self
            .fail_after
            .unwrap_or(usize::MAX)
            .saturating_sub(self.bytes.len());
        if available == 0 {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        let count = available.min(bytes.len());
        self.bytes.extend_from_slice(&bytes[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        let count = self.flushes.get() + 1;
        self.flushes.set(count);
        if self.fail_flush == Some(count) {
            return Err(io::ErrorKind::TimedOut.into());
        }
        Ok(())
    }
}

fn output(samples: Vec<f32>, reached: bool) -> TtsSynthesisOutput {
    TtsSynthesisOutput {
        codes: Vec::new(),
        samples,
        sample_rate: 24_000,
        frame_limit_reached: reached,
        stop_reason: if reached {
            saragossa::TtsStopReason::Cap
        } else {
            saragossa::TtsStopReason::Eos
        },
    }
}

#[test]
fn pcm_chunks_are_s16le_with_hex_lengths_and_no_empty_chunk() -> io::Result<()> {
    let mut writer = Writer::default();
    write_pcm_chunk(&mut writer, &[])?;
    assert!(writer.bytes.is_empty());
    assert_eq!(writer.flushes.get(), 0);
    write_pcm_chunk(&mut writer, &[0.0, 1.0, -1.0, 2.0, -2.0, 0.5])?;
    assert_eq!(
        writer.bytes,
        b"c\r\n\x00\x00\xff\x7f\x01\x80\xff\x7f\x01\x80\xff\x3f\r\n"
    );
    assert_eq!(writer.flushes.get(), 1);
    Ok(())
}

#[test]
fn speech_route_selects_pcm_stream_or_complete_wav() -> ServeResult<()> {
    struct Synthesis {
        flushes: Rc<Cell<usize>>,
        batch_calls: usize,
        stream_calls: usize,
    }

    impl SpeechSynthesis for Synthesis {
        fn configure_voice(
            &mut self,
            voice: Option<&str>,
            _: Option<u64>,
        ) -> ServeResult<Option<String>> {
            Ok(voice.filter(|voice| *voice == "alloy").map(str::to_owned))
        }

        fn synthesize(&mut self, text: &str, _: usize) -> ServeResult<TtsSynthesisOutput> {
            assert_eq!(text, "Bonjour.");
            assert_eq!(self.flushes.get(), 0);
            self.batch_calls += 1;
            Ok(output(vec![1.0], true))
        }

        fn stream_sample_rate(&mut self) -> ServeResult<u32> {
            assert_eq!(self.flushes.get(), 0);
            Ok(24_000)
        }

        fn synthesize_streaming(
            &mut self,
            text: &str,
            _: usize,
            on_audio: &mut dyn FnMut(&[f32]) -> saragossa::Result<()>,
        ) -> ServeResult<TtsSynthesisOutput> {
            assert_eq!(text, "Bonjour.");
            self.stream_calls += 1;
            assert_eq!(self.flushes.get(), 1);
            on_audio(&[0.25])?;
            assert_eq!(self.flushes.get(), 2);
            on_audio(&[-0.25])?;
            assert_eq!(self.flushes.get(), 3);
            // Des samples finaux distincts détectent leur réémission à la place
            // des chunks déjà transmis pendant la synthèse.
            Ok(output(vec![1.0], true))
        }
    }

    for (mode, voice) in [None, Some(false), Some(true)]
        .into_iter()
        .flat_map(|mode| [None, Some("serena"), Some("alloy")].map(|voice| (mode, voice)))
    {
        let mut writer = Writer::default();
        let mut synthesis = Synthesis {
            flushes: Rc::clone(&writer.flushes),
            batch_calls: 0,
            stream_calls: 0,
        };
        let mut request = json!({"input": " Bonjour. ", "voice": voice});
        if let Some(streaming) = mode {
            request["stream"] = json!(streaming);
        }
        handle_speech(&mut writer, &mut synthesis, request.to_string().as_bytes())?;
        let split = find_sub(&writer.bytes, b"\r\n\r\n").expect("invariant: en-têtes écrits") + 4;
        let headers = String::from_utf8_lossy(&writer.bytes[..split]);
        let body = &writer.bytes[split..];
        assert!(headers.starts_with("HTTP/1.1 200 OK\r\n"));
        assert_eq!(
            headers.contains("X-Saragossa-TTS-Voice-Fallback: alloy\r\n"),
            voice == Some("alloy")
        );
        if mode == Some(true) {
            assert!(headers.contains("Content-Type: audio/pcm\r\n"));
            assert!(headers.contains("Transfer-Encoding: chunked\r\n"));
            assert!(headers.contains("X-Saragossa-Audio-Sample-Rate: 24000\r\n"));
            assert!(headers.contains(
                "Trailer: X-Saragossa-TTS-Frame-Limit-Reached, X-Saragossa-TTS-Stop-Reason\r\n"
            ));
            assert!(!headers.contains("Content-Length:"));
            assert_eq!(
                body,
                b"2\r\n\xff\x1f\r\n2\r\n\x01\xe0\r\n0\r\nX-Saragossa-TTS-Frame-Limit-Reached: true\r\nX-Saragossa-TTS-Stop-Reason: cap\r\n\r\n"
            );
            assert_eq!((synthesis.batch_calls, synthesis.stream_calls), (0, 1));
        } else {
            assert!(headers.contains("Content-Type: audio/wav\r\n"));
            assert!(headers.contains(&format!("Content-Length: {}\r\n", body.len())));
            assert_eq!(body, mono_f32_to_wav(&[1.0], 24_000)?);
            assert_eq!((synthesis.batch_calls, synthesis.stream_calls), (1, 0));
        }
    }
    Ok(())
}

#[test]
fn speech_stream_is_flushed_during_synthesis_and_matches_batch_wav() -> ServeResult<()> {
    for reached in [false, true] {
        for samples in [vec![], vec![0.0, 0.25, -0.25, 1.0, -1.0, 2.0, -2.0]] {
            let mut writer = Writer::default();
            let flushes = Rc::clone(&writer.flushes);
            handle_speech_with(
                &mut writer,
                br#"{"input":" Bonjour. ","stream":true}"#,
                Some("12"),
                |stream, text, max_frames, format, voice, seed| {
                    assert_eq!(voice, None);
                    assert_eq!(seed, None);
                    assert_eq!(text, "Bonjour.");
                    assert_eq!(max_frames, 12);
                    assert_eq!(
                        format,
                        SpeechFormat {
                            container: AudioContainer::Pcm,
                            stream: true
                        }
                    );
                    send_speech_stream(stream, AudioContainer::Pcm, 24_000, None, |on_audio| {
                        assert_eq!(flushes.get(), 1);
                        on_audio(&[])?;
                        for (index, chunk) in samples.chunks(2).enumerate() {
                            on_audio(chunk)?;
                            assert_eq!(flushes.get(), index + 2);
                        }
                        Ok(output(samples.clone(), reached))
                    })
                },
            )?;
            let split =
                find_sub(&writer.bytes, b"\r\n\r\n").expect("invariant: en-têtes écrits") + 4;
            let headers = String::from_utf8_lossy(&writer.bytes[..split]);
            assert!(headers.contains("Content-Type: audio/pcm\r\n"));
            assert!(headers.contains("Transfer-Encoding: chunked\r\n"));
            assert!(headers.contains("X-Saragossa-Audio-Sample-Rate: 24000\r\n"));
            assert!(headers.contains(
                "Trailer: X-Saragossa-TTS-Frame-Limit-Reached, X-Saragossa-TTS-Stop-Reason\r\n"
            ));
            assert!(!headers.contains("Content-Length:"));
            let mut body = &writer.bytes[split..];
            let mut pcm = Vec::new();
            loop {
                let end = find_sub(body, b"\r\n").expect("invariant: taille chunk terminée");
                let size = usize::from_str_radix(
                    std::str::from_utf8(&body[..end]).expect("invariant: taille ASCII"),
                    16,
                )
                .expect("invariant: taille hexadécimale");
                body = &body[end + 2..];
                if size == 0 {
                    break;
                }
                assert_eq!(size % 2, 0);
                pcm.extend_from_slice(&body[..size]);
                assert_eq!(&body[size..size + 2], b"\r\n");
                body = &body[size + 2..];
            }
            assert_eq!(
                body,
                format!("X-Saragossa-TTS-Frame-Limit-Reached: {reached}\r\nX-Saragossa-TTS-Stop-Reason: {}\r\n\r\n", if reached { "cap" } else { "eos" }).as_bytes()
            );
            let wav = mono_f32_to_wav(&samples, 24_000)?;
            let mut reader =
                WavReader::new(Cursor::new(wav)).expect("invariant: WAV encodé valide");
            let batch: Vec<u8> = reader
                .samples::<i16>()
                .flat_map(|s| s.expect("invariant: sample valide").to_le_bytes())
                .collect();
            assert_eq!(pcm, batch);
        }
    }
    Ok(())
}

#[test]
fn disconnect_and_timeout_stop_synthesis_without_second_response() -> ServeResult<()> {
    let mut reference = Vec::new();
    send_speech_stream(&mut reference, AudioContainer::Pcm, 24_000, None, |_| {
        Ok(output(Vec::new(), false))
    })?;
    let header_len = find_sub(&reference, b"\r\n\r\n").expect("invariant: en-têtes écrits") + 4;
    for (fail_after, fail_flush, expected_callbacks) in [
        (Some(8), None, 0),
        (Some(header_len), None, 1),
        (Some(header_len + 4), None, 1),
        (None, Some(1), 0),
        (None, Some(2), 1),
        (None, Some(3), 2),
        (None, Some(4), 2),
    ] {
        let mut writer = Writer {
            fail_after,
            fail_flush,
            ..Writer::default()
        };
        let mut callbacks = 0;
        let mut finished = false;
        let result =
            send_speech_stream(&mut writer, AudioContainer::Pcm, 24_000, None, |on_audio| {
                for _ in 0..2 {
                    callbacks += 1;
                    on_audio(&[0.25, -0.25])?;
                }
                finished = true;
                Ok(output(Vec::new(), false))
            });
        // Même le gestionnaire externe ne doit pas ajouter de JSON au PCM.
        super::super::http::reply_on_error(&mut writer, result)?;
        assert_eq!(callbacks, expected_callbacks);
        assert_eq!(finished, fail_flush == Some(4));
        assert_eq!(
            writer.bytes.windows(5).filter(|s| *s == b"HTTP/").count(),
            1
        );
        if !finished {
            assert!(!writer
                .bytes
                .ends_with(b"0\r\nX-Saragossa-TTS-Frame-Limit-Reached: false\r\nX-Saragossa-TTS-Stop-Reason: eos\r\n\r\n"));
        }
    }
    Ok(())
}

#[test]
fn inference_failure_leaves_an_incomplete_chunked_body() -> ServeResult<()> {
    let mut bytes = Vec::new();
    let result = send_speech_stream(&mut bytes, AudioContainer::Pcm, 24_000, None, |on_audio| {
        on_audio(&[0.25])?;
        Err(ServeError::args("codec factice interrompu"))
    });
    super::super::http::reply_on_error(&mut bytes, result)?;
    assert!(bytes.ends_with(b"2\r\n\xff\x1f\r\n"));
    assert_eq!(bytes.windows(5).filter(|s| *s == b"HTTP/").count(), 1);
    Ok(())
}

#[test]
fn invalid_stream_option_is_rejected_before_synthesis() {
    let mut bytes = Vec::new();
    let result = handle_speech_with(
        &mut bytes,
        br#"{"input":"Bonjour","stream":"true"}"#,
        None,
        |_, _, _, _, _, _| unreachable!("invariant: requête invalide rejetée avant synthèse"),
    );
    assert!(result.is_err());
    assert!(bytes.is_empty());
}

#[cfg(unix)]
#[test]
fn closed_socket_does_not_start_synthesis() -> ServeResult<()> {
    let (mut server, client) =
        std::os::unix::net::UnixStream::pair().map_err(|e| ServeError::io("socket de test", e))?;
    drop(client);
    send_speech_stream(&mut server, AudioContainer::Pcm, 24_000, None, |_| {
        unreachable!("invariant: socket fermée détectée avant synthèse")
    })
}

#[test]
fn stop_reason_is_exposed_in_wav_headers_and_stream_trailers() -> ServeResult<()> {
    for reason in [
        saragossa::TtsStopReason::Eos,
        saragossa::TtsStopReason::Repeat,
        saragossa::TtsStopReason::Cap,
    ] {
        let make_output = || {
            let mut out = output(vec![0.0], reason == saragossa::TtsStopReason::Cap);
            out.stop_reason = reason;
            out
        };
        let mut wav = Vec::new();
        send_speech(&mut wav, AudioContainer::Wav, &make_output(), None)?;
        let header = format!("X-Saragossa-TTS-Stop-Reason: {}\r\n", reason.as_str());
        assert!(String::from_utf8_lossy(&wav).contains(&header));
        let mut pcm = Vec::new();
        send_speech_stream(&mut pcm, AudioContainer::Pcm, 24_000, None, |_| {
            Ok(make_output())
        })?;
        assert!(String::from_utf8_lossy(&pcm).ends_with(&format!("{header}\r\n")));
    }
    Ok(())
}

#[test]
fn fallback_header_survives_wav_and_pcm_and_escapes_controls() -> ServeResult<()> {
    for (requested, expected) in [
        (None, None),
        (Some("alloy"), Some("alloy")),
        (Some("nova"), Some("nova")),
        (
            Some("voix\r\nInjected: yes%"),
            Some("voix%0D%0AInjected: yes%25"),
        ),
    ] {
        let mut wav = Vec::new();
        send_speech(
            &mut wav,
            AudioContainer::Wav,
            &output(vec![0.0], false),
            requested,
        )?;
        let mut pcm = Vec::new();
        send_speech_stream(&mut pcm, AudioContainer::Pcm, 24_000, requested, |_| {
            Ok(output(Vec::new(), false))
        })?;
        for response in [wav, pcm] {
            assert!(response.starts_with(b"HTTP/1.1 200 OK\r\n"));
            let response = String::from_utf8_lossy(&response);
            match expected {
                Some(value) => {
                    assert!(response
                        .contains(&format!("\r\nX-Saragossa-TTS-Voice-Fallback: {value}\r\n")))
                }
                None => assert!(!response.contains("X-Saragossa-TTS-Voice-Fallback")),
            }
            assert!(!response.contains("\r\nInjected:"));
        }
    }
    Ok(())
}

#[test]
fn response_format_and_stream_format_follow_openai_names() {
    for (body, expected) in [
        (json!({"input": "a"}), Some((AudioContainer::Wav, false))),
        (
            json!({"input": "a", "stream": true}),
            Some((AudioContainer::Pcm, true)),
        ),
        (
            json!({"input": "a", "response_format": "PCM"}),
            Some((AudioContainer::Pcm, false)),
        ),
        (
            json!({"input": "a", "response_format": "wav", "stream": true}),
            Some((AudioContainer::Wav, true)),
        ),
        (
            json!({"input": "a", "stream_format": "audio"}),
            Some((AudioContainer::Wav, false)),
        ),
        (json!({"input": "a", "response_format": "mp3"}), None),
        (json!({"input": "a", "response_format": "opus"}), None),
        (json!({"input": "a", "response_format": "flac"}), None),
        (json!({"input": "a", "response_format": "ogg"}), None),
        (json!({"input": "a", "stream_format": "sse"}), None),
    ] {
        let mut bytes = Vec::new();
        let mut seen = None;
        let result = handle_speech_with(
            &mut bytes,
            body.to_string().as_bytes(),
            None,
            |_, _, _, format, _, _| {
                seen = Some((format.container, format.stream));
                Ok(())
            },
        );
        match expected {
            Some(expected) => assert_eq!(seen, Some(expected), "{body}"),
            None => {
                let error = result.expect_err("invariant: format refusé avant synthèse");
                assert_eq!(super::super::http::error_status(&error), 400, "{body}");
                assert!(seen.is_none() && bytes.is_empty());
            }
        }
    }
}

#[test]
fn pcm_response_is_raw_s16le_with_its_sample_rate() -> ServeResult<()> {
    let mut bytes = Vec::new();
    send_speech(
        &mut bytes,
        AudioContainer::Pcm,
        &output(vec![0.25, -0.25], false),
        None,
    )?;
    let split = find_sub(&bytes, b"\r\n\r\n").expect("invariant: en-têtes écrits") + 4;
    let headers = String::from_utf8_lossy(&bytes[..split]);
    assert!(headers.contains("Content-Type: audio/pcm\r\n"));
    assert!(headers.contains("Content-Length: 4\r\n"));
    assert!(headers.contains("X-Saragossa-Audio-Sample-Rate: 24000\r\n"));
    assert_eq!(&bytes[split..], b"\xff\x1f\x01\xe0");
    Ok(())
}

#[test]
fn wav_stream_starts_with_an_open_ended_wav_header() -> ServeResult<()> {
    let mut bytes = Vec::new();
    send_speech_stream(&mut bytes, AudioContainer::Wav, 24_000, None, |on_audio| {
        on_audio(&[0.25])?;
        Ok(output(Vec::new(), false))
    })?;
    let split = find_sub(&bytes, b"\r\n\r\n").expect("invariant: en-têtes écrits") + 4;
    assert!(String::from_utf8_lossy(&bytes[..split]).contains("Content-Type: audio/wav\r\n"));
    let body = &bytes[split..];
    assert!(body.starts_with(b"2c\r\n"));
    let header = &body[4..48];
    // Même en-tête que le WAV complet, tailles RIFF et data mises à « inconnue ».
    let mut complete = mono_f32_to_wav(&[], 24_000)?;
    complete[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    complete[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(header, &complete[..]);
    assert!(body[48..].starts_with(b"\r\n2\r\n\xff\x1f\r\n0\r\n"));
    Ok(())
}

#[test]
fn unknown_voice_lists_model_voices_but_openai_names_fall_back() {
    assert!(is_openai_voice("alloy") && is_openai_voice("Nova"));
    assert!(!is_openai_voice("serena"));
    let voices = ["vivian".to_string(), "serena".to_string()];
    let error = unknown_voice("bob", voices.iter());
    assert_eq!(super::super::http::error_status(&error), 400);
    assert!(error.to_string().contains("\"bob\""));
    assert!(error
        .to_string()
        .contains("voix disponibles: serena, vivian"));
}
