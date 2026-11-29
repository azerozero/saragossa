//! `/v1/realtime` sur poids réels : un tour audio rend la même transcription,
//! la même réponse et le même PCM (SHA-256) que la chaîne HTTP
//! transcriptions → chat → speech (une requête par clause), à température 0.
//!
//! Ignoré par défaut. Le WAV est mono 16 ou 24 kHz, 16 bits.
//!
//! ```text
//! SARAGOSSA_REALTIME_LLM=<llm> SARAGOSSA_WHISPER_DIR=<whisper> \
//!   SARAGOSSA_TTS_DIR=<tts> SARAGOSSA_REALTIME_WAV=<clip.wav> \
//!   cargo test --release --test serve_realtime -- --ignored --nocapture
//! ```
#![cfg(all(unix, gpu_metal, feature = "ws", feature = "stt", feature = "tts"))]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const KEY: &str = "k";

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} requis"))
}

struct Serve(Child, u16);

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn serve() -> Serve {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .expect("port libre")
        .port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_saragossa"))
        .args(["serve", "--port", &port.to_string()])
        .args(["--model", &format!("m={}", env("SARAGOSSA_REALTIME_LLM"))])
        .args(["--stt-model", &env("SARAGOSSA_WHISPER_DIR")])
        .args(["--tts-model", &env("SARAGOSSA_TTS_DIR")])
        .env("SARAGOSSA_API_KEY", KEY)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("lancement serve");
    let stderr = child.stderr.take().expect("stderr");
    thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            eprintln!("[serve] {line}");
        }
    });
    let deadline = Instant::now() + Duration::from_secs(120);
    while http(port, "GET", "/health", "", &[]).is_none() {
        assert!(Instant::now() < deadline, "serve ne répond pas");
        thread::sleep(Duration::from_millis(200));
    }
    Serve(child, port)
}

/// Requête HTTP/1.1 fermée après réponse : (en-têtes, corps brut).
fn http(port: u16, method: &str, path: &str, kind: &str, body: &[u8]) -> Option<(String, Vec<u8>)> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream
        .set_read_timeout(Some(Duration::from_secs(600)))
        .ok()?;
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY}\r\nConnection: close\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).ok()?;
    stream.write_all(body).ok()?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).ok()?;
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    head.starts_with("HTTP/1.1 200")
        .then(|| (head, raw[split + 4..].to_vec()))
}

fn dechunk(mut body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let line = body
            .windows(2)
            .position(|w| w == b"\r\n")
            .expect("taille chunk");
        let size = usize::from_str_radix(std::str::from_utf8(&body[..line]).expect("hex"), 16)
            .expect("taille hex");
        if size == 0 {
            return out;
        }
        out.extend_from_slice(&body[line + 2..line + 2 + size]);
        body = &body[line + 4 + size..];
    }
}

/// Client WebSocket minimal (trames masquées, texte).
struct Ws(TcpStream);

impl Ws {
    fn connect(port: u16) -> Self {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connexion WS");
        stream
            .set_read_timeout(Some(Duration::from_secs(600)))
            .expect("timeout");
        write!(
            stream,
            "GET /v1/realtime?model=m HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Protocol: realtime, openai-insecure-api-key.{KEY}\r\n\r\n"
        )
        .expect("handshake");
        let mut head = Vec::new();
        while !head.ends_with(b"\r\n\r\n") {
            let mut byte = [0];
            stream.read_exact(&mut byte).expect("réponse handshake");
            head.push(byte[0]);
        }
        let head = String::from_utf8_lossy(&head);
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        assert!(head.contains("Sec-WebSocket-Protocol: realtime"), "{head}");
        Self(stream)
    }

    fn send(&mut self, event: Value) {
        let payload = event.to_string().into_bytes();
        let mut frame = vec![0x81];
        match payload.len() {
            n @ 0..=125 => frame.push(0x80 | n as u8),
            n @ 126..=65535 => {
                frame.push(0x80 | 126);
                frame.extend((n as u16).to_be_bytes());
            }
            n => {
                frame.push(0x80 | 127);
                frame.extend((n as u64).to_be_bytes());
            }
        }
        let mask = [1, 2, 3, 4];
        frame.extend(mask);
        frame.extend(payload.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
        self.0.write_all(&frame).expect("écriture WS");
    }

    fn next(&mut self) -> Value {
        loop {
            let mut head = [0; 2];
            self.0.read_exact(&mut head).expect("trame");
            let len = match head[1] & 127 {
                126 => {
                    let mut b = [0; 2];
                    self.0.read_exact(&mut b).expect("longueur");
                    u64::from(u16::from_be_bytes(b))
                }
                127 => {
                    let mut b = [0; 8];
                    self.0.read_exact(&mut b).expect("longueur");
                    u64::from_be_bytes(b)
                }
                n => u64::from(n),
            };
            // Borne la trame avant d'allouer, comme le serveur (4 MiB).
            assert!(len <= 4 << 20, "trame de {len} octets");
            let mut payload = vec![0; len as usize];
            self.0.read_exact(&mut payload).expect("charge");
            if head[0] & 15 == 1 {
                let text = std::str::from_utf8(&payload).expect("texte UTF-8");
                return serde_json::from_str::<Value>(text).expect("JSON");
            }
        }
    }
}

#[test]
#[ignore = "poids LLM, Whisper et TTS requis"]
fn realtime_turn_matches_http_chain_at_temperature_zero() {
    let wav = std::fs::read(env("SARAGOSSA_REALTIME_WAV")).expect("WAV");
    let reader = hound::WavReader::new(std::io::Cursor::new(&wav)).expect("WAV lisible");
    let spec = reader.spec();
    assert_eq!(
        (spec.channels, spec.bits_per_sample),
        (1, 16),
        "WAV mono 16 bits"
    );
    let pcm: Vec<u8> = reader
        .into_samples::<i16>()
        .flat_map(|s| s.expect("échantillon").to_le_bytes())
        .collect();
    let serve = serve();
    let port = serve.1;

    // Temps réel : tour manuel (VAD coupée), comme un client push-to-talk.
    let mut ws = Ws::connect(port);
    assert_eq!(ws.next()["type"], "session.created");
    ws.send(
        json!({"type": "session.update", "session": {"type": "realtime",
        "temperature": 0,
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": spec.sample_rate},
            "turn_detection": null}}}}),
    );
    assert_eq!(ws.next()["type"], "session.updated");
    let started = Instant::now();
    for chunk in pcm.chunks(spec.sample_rate as usize / 5) {
        ws.send(json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(chunk)}));
    }
    ws.send(json!({"type": "input_audio_buffer.commit"}));
    ws.send(json!({"type": "response.create"}));
    let (mut transcription, mut clauses, mut audio) = (None, Vec::new(), Vec::new());
    let mut first_audio = None;
    loop {
        let event = ws.next();
        match event["type"].as_str().unwrap_or_default() {
            "error" => panic!("erreur realtime: {event}"),
            "conversation.item.input_audio_transcription.completed" => {
                transcription = event["transcript"].as_str().map(str::to_owned);
            }
            "response.output_audio_transcript.delta" => {
                clauses.push(event["delta"].as_str().unwrap_or_default().to_owned());
            }
            "response.output_audio.delta" => {
                first_audio.get_or_insert_with(|| started.elapsed());
                audio.extend(
                    STANDARD
                        .decode(event["delta"].as_str().unwrap_or_default())
                        .expect("b64"),
                );
            }
            "response.done" => {
                assert_eq!(event["response"]["status"], "completed", "{event}");
                break;
            }
            _ => {}
        }
    }
    eprintln!(
        "realtime: premier son {:?}, {} clauses, {} octets",
        first_audio,
        clauses.len(),
        audio.len()
    );

    // Chaîne HTTP sur le même serveur.
    let boundary = "saragossa-realtime";
    let mut form = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
    )
    .into_bytes();
    form.extend(&wav);
    form.extend(format!("\r\n--{boundary}--\r\n").as_bytes());
    let (_, body) = http(
        port,
        "POST",
        "/v1/audio/transcriptions",
        &format!("multipart/form-data; boundary={boundary}"),
        &form,
    )
    .expect("transcription HTTP");
    let text = serde_json::from_slice::<Value>(&body).expect("JSON")["text"]
        .as_str()
        .expect("text")
        .to_owned();
    assert_eq!(transcription.as_deref(), Some(text.as_str()));
    let chat = json!({"model": "m", "temperature": 0,
        "messages": [{"role": "user", "content": text}]});
    let (_, body) = http(
        port,
        "POST",
        "/v1/chat/completions",
        "application/json",
        chat.to_string().as_bytes(),
    )
    .expect("chat HTTP");
    let content = serde_json::from_slice::<Value>(&body).expect("JSON")["choices"][0]["message"]
        ["content"]
        .as_str()
        .expect("content")
        .to_owned();
    assert_eq!(clauses.concat(), content);
    let mut reference = Vec::new();
    for clause in clauses.iter().filter(|c| !c.trim().is_empty()) {
        let speech = json!({"input": clause, "stream": true});
        let (_, body) = http(
            port,
            "POST",
            "/v1/audio/speech",
            "application/json",
            speech.to_string().as_bytes(),
        )
        .expect("speech HTTP");
        reference.extend(dechunk(&body));
    }
    assert_eq!(audio.len(), reference.len());
    assert_eq!(hex(&audio), hex(&reference));
}
