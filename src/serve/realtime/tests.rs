//! Realtime session over a local socket pair, with a simulated engine:
//! event order, VAD, interruption and full queue, without weights.

use std::os::unix::net::UnixStream;
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc;

use super::*;

/// Simulated engine: fixed transcription, LLM in deltas, 3 audio batches per clause.
struct Fake {
    /// Delay between LLM deltas, to interrupt a generation in progress.
    delay: Duration,
    deltas: Vec<&'static str>,
    /// Deltas emitted by the last `complete`.
    emitted: Arc<AtomicUsize>,
    /// Number of messages of each chat request.
    prompts: Arc<Mutex<Vec<usize>>>,
    /// Audio batches of the first synthesis only (3 afterwards).
    first_lots: Option<usize>,
    /// Finished syntheses, successful or failed.
    calls: Arc<AtomicUsize>,
}

impl Engine for Fake {
    fn transcribe(&mut self, audio: &[f32], language: &str) -> ServeResult<String> {
        assert_eq!(language, "auto");
        assert!(!audio.is_empty());
        Ok("Quelle heure est-il ?".to_string())
    }

    fn complete(
        &mut self,
        chat: ChatCompletionRequest,
        on_delta: &mut dyn FnMut(&str) -> ServeResult<()>,
    ) -> ServeResult<()> {
        self.prompts
            .lock()
            .expect("invariant: test lock")
            .push(chat.messages.len());
        self.emitted.store(0, Ordering::Release);
        for delta in &self.deltas {
            thread::sleep(self.delay);
            on_delta(delta)?;
            self.emitted.fetch_add(1, Ordering::AcqRel);
        }
        Ok(())
    }

    fn speak(
        &mut self,
        _text: &str,
        _voice: Option<&str>,
        on_audio: &mut dyn FnMut(&[f32]) -> saragossa::Result<()>,
    ) -> ServeResult<()> {
        let lots = self.first_lots.take().unwrap_or(3);
        let result = (0..lots).try_for_each(|_| on_audio(&[0.5; 240]));
        self.calls.fetch_add(1, Ordering::AcqRel);
        Ok(result?)
    }
}

struct Harness {
    client: UnixStream,
    emitted: Arc<AtomicUsize>,
    prompts: Arc<Mutex<Vec<usize>>>,
    calls: Arc<AtomicUsize>,
}

fn start(deltas: Vec<&'static str>, delay: Duration, accept: bool) -> Harness {
    start_with(None, deltas, delay, accept)
}

/// Starts a session served by `fake` on its engine thread; `accept`:
/// does the queue accept jobs?
fn start_with(
    first_lots: Option<usize>,
    deltas: Vec<&'static str>,
    delay: Duration,
    accept: bool,
) -> Harness {
    let (client, server) = UnixStream::pair().expect("invariant: Unix pair");
    client
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("invariant: client timeout");
    let emitted = Arc::new(AtomicUsize::new(0));
    let prompts = Arc::new(Mutex::new(Vec::new()));
    let calls = Arc::new(AtomicUsize::new(0));
    let mut fake = Fake {
        delay,
        deltas,
        emitted: Arc::clone(&emitted),
        prompts: Arc::clone(&prompts),
        first_lots,
        calls: Arc::clone(&calls),
    };
    thread::spawn(move || {
        let (jobs, queue) = mpsc::channel::<(TurnToken, Work)>();
        let engine = thread::spawn(move || {
            for (token, work) in queue {
                // Same as `dispatch::run_internal`.
                if !token.is_stale() {
                    work(&mut fake as &mut dyn Engine);
                }
            }
        });
        let reader = server.try_clone().expect("invariant: clone");
        let mut writer = server;
        let run =
            |token: TurnToken, _lane: Lane, work: Work| accept && jobs.send((token, work)).is_ok();
        let _ = serve_session(reader, &mut writer, Some("m".to_string()), &run);
        let _ = writer.shutdown(std::net::Shutdown::Both);
        drop(jobs);
        let _ = engine.join();
    });
    Harness {
        client,
        emitted,
        prompts,
        calls,
    }
}

impl Harness {
    fn send(&mut self, event: Value) {
        let payload = event.to_string().into_bytes();
        let mask = [0x12, 0x34, 0x56, 0x78];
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
        frame.extend(mask);
        frame.extend(payload.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
        self.client
            .write_all(&frame)
            .expect("invariant: client write");
    }

    /// Next text event from the server.
    fn next(&mut self) -> Value {
        loop {
            let mut head = [0; 2];
            self.client
                .read_exact(&mut head)
                .expect("invariant: server frame");
            let len = match head[1] & 127 {
                126 => {
                    let mut b = [0; 2];
                    self.client.read_exact(&mut b).expect("length");
                    u64::from(u16::from_be_bytes(b))
                }
                127 => {
                    let mut b = [0; 8];
                    self.client.read_exact(&mut b).expect("length");
                    u64::from_be_bytes(b)
                }
                n => u64::from(n),
            };
            let mut payload = vec![0; len as usize];
            self.client.read_exact(&mut payload).expect("payload");
            match head[0] & 15 {
                1 => return serde_json::from_slice(&payload).expect("invariant: server JSON"),
                8 => panic!("unexpected close"),
                _ => continue,
            }
        }
    }

    /// Events up to and including the first one of type `last`.
    fn until(&mut self, last: &str) -> Vec<Value> {
        let mut events = Vec::new();
        loop {
            let event = self.next();
            let done = event["type"] == last;
            events.push(event);
            if done {
                return events;
            }
        }
    }
}

fn types(events: &[Value]) -> Vec<&str> {
    events
        .iter()
        .map(|e| e["type"].as_str().unwrap_or("?"))
        .collect()
}

fn pcm_event(ms: u32, amplitude: f32) -> Value {
    let n = 16 * ms as usize;
    let bytes: Vec<u8> = (0..n)
        .flat_map(|i| {
            let s = amplitude * (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin();
            ((s * 32767.0) as i16).to_le_bytes()
        })
        .collect();
    json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(bytes)})
}

const REPLY: [&str; 4] = ["Il est ", "midi. Bonne", " journée", "."];

#[test]
fn text_turn_streams_clauses_in_order_and_remembers_the_reply() {
    let mut h = start(REPLY.to_vec(), Duration::ZERO, true);
    let created = h.next();
    assert_eq!(created["type"], "session.created");
    assert_eq!(
        created["session"]["audio"]["output"]["format"]["rate"],
        24_000
    );
    assert!(created["event_id"].is_string());
    h.send(
        json!({"type": "conversation.item.create", "item": {"type": "message",
        "role": "user", "content": [{"type": "input_text", "text": "Heure ?"}]}}),
    );
    h.send(json!({"type": "response.create"}));
    let events = h.until("response.done");
    let kinds = types(&events);
    assert_eq!(
        kinds[..5],
        [
            "conversation.item.added",
            "conversation.item.done",
            "response.created",
            "response.output_item.added",
            "response.content_part.added"
        ]
    );
    // Clause k: its transcript, then its 3 audio batches, before clause k+1.
    let body: Vec<&str> = kinds[5..kinds.len() - 5].to_vec();
    let clause = [
        "response.output_audio_transcript.delta",
        "response.output_audio.delta",
        "response.output_audio.delta",
        "response.output_audio.delta",
    ];
    assert_eq!(body, [clause, clause].concat());
    assert_eq!(
        kinds[kinds.len() - 5..],
        [
            "response.output_audio.done",
            "response.output_audio_transcript.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.done"
        ]
    );
    assert_eq!(
        events[events.len() - 2]["item"]["content"][0]["transcript"],
        REPLY.concat()
    );
    assert!(events[events.len() - 1]["response"]["usage"].is_null());
    let transcript: String = events
        .iter()
        .filter(|e| e["type"] == "response.output_audio_transcript.delta")
        .map(|e| e["delta"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(transcript, REPLY.concat());
    let audio = events
        .iter()
        .find(|e| e["type"] == "response.output_audio.delta")
        .and_then(|e| e["delta"].as_str())
        .map(|delta| STANDARD.decode(delta).expect("base64"))
        .expect("invariant: audio");
    assert_eq!(audio.len(), 480);
    assert_eq!(
        i16::from_le_bytes([audio[0], audio[1]]),
        super::super::audio::pcm_i16(0.5)
    );
    let done = &events[events.len() - 1]["response"];
    assert_eq!(done["status"], "completed");
    assert_eq!(
        done["output"][0]["content"][0]["transcript"],
        REPLY.concat()
    );
    let response_id = done["id"].clone();
    assert!(events[3..]
        .iter()
        .all(|e| e.get("response_id").is_none_or(|id| *id == response_id)));

    // The next turn sees the question and the answer.
    h.send(json!({"type": "response.create"}));
    h.until("response.done");
    assert_eq!(*h.prompts.lock().expect("lock"), [1, 2]);
}

#[test]
fn server_vad_turn_transcribes_then_answers() {
    let mut h = start(REPLY.to_vec(), Duration::ZERO, true);
    h.next();
    h.send(
        json!({"type": "session.update", "session": {"type": "realtime",
        "instructions": "Réponds en français.",
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000},
            "turn_detection": {"type": "server_vad", "silence_duration_ms": 300}}}}}),
    );
    let updated = h.next();
    assert_eq!(updated["type"], "session.updated");
    assert_eq!(
        updated["session"]["audio"]["input"]["format"]["rate"],
        16_000
    );
    for (ms, amplitude) in [(500, 0.0), (800, 0.3), (600, 0.0)] {
        for _ in 0..ms / 100 {
            h.send(pcm_event(100, amplitude));
        }
    }
    let events = h.until("response.done");
    let kinds = types(&events);
    assert_eq!(
        kinds[..5],
        [
            "input_audio_buffer.speech_started",
            "input_audio_buffer.speech_stopped",
            "input_audio_buffer.committed",
            "conversation.item.input_audio_transcription.completed",
            "response.created"
        ]
    );
    assert_eq!(events[0]["audio_start_ms"], 500);
    assert_eq!(events[1]["audio_end_ms"], 1300);
    assert_eq!(events[0]["item_id"], events[2]["item_id"]);
    assert_eq!(events[3]["transcript"], "Quelle heure est-il ?");
    assert_eq!(events[events.len() - 1]["response"]["status"], "completed");
    // System instructions + transcribed question.
    assert_eq!(*h.prompts.lock().expect("lock"), [2]);
}

#[test]
fn speech_during_a_response_cancels_it_and_stops_the_decode() {
    let mut h = start(vec!["mot "; 200], Duration::from_millis(5), true);
    h.next();
    h.send(json!({"type": "session.update", "session": {
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}}}));
    h.until("session.updated");
    h.send(
        json!({"type": "conversation.item.create", "item": {"type": "message",
        "role": "user", "content": [{"type": "input_text", "text": "Parle."}]}}),
    );
    h.send(json!({"type": "response.create"}));
    let created = h.until("response.created");
    let id = created[created.len() - 1]["response"]["id"].clone();
    h.send(pcm_event(400, 0.3));
    let events = h.until("response.done");
    let started = events
        .iter()
        .position(|e| e["type"] == "input_audio_buffer.speech_started");
    assert!(started.is_some(), "{:?}", types(&events));
    let done = &events[events.len() - 1]["response"];
    assert_eq!(done["id"], id);
    assert_eq!(done["status"], "cancelled");
    assert_eq!(done["status_details"]["reason"], "turn_detected");
    // The simulated decode stops at the delta following the cancellation.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let mut emitted = h.emitted.load(Ordering::Acquire);
    loop {
        thread::sleep(Duration::from_millis(50));
        let now = h.emitted.load(Ordering::Acquire);
        if now == emitted {
            break;
        }
        assert!(std::time::Instant::now() < deadline);
        emitted = now;
    }
    assert!(emitted < 200, "decode ran to the end: {emitted}");

    // A client cancel with no response in progress does nothing; the session lives.
    h.send(json!({"type": "response.cancel"}));
    h.send(json!({"type": "input_audio_buffer.clear"}));
    assert_eq!(h.until("input_audio_buffer.cleared").len(), 1);
}

#[test]
fn full_queue_answers_error_and_failed_response_at_once() {
    let mut h = start(REPLY.to_vec(), Duration::ZERO, false);
    h.next();
    h.send(json!({"type": "response.create"}));
    let events = h.until("response.done");
    assert_eq!(
        types(&events),
        [
            "response.created",
            "response.output_item.added",
            "response.content_part.added",
            "error",
            "response.content_part.done",
            "response.output_item.done",
            "response.done"
        ]
    );
    assert_eq!(events[3]["error"]["code"], "queue_full");
    assert_eq!(events[5]["item"]["status"], "incomplete");
    assert_eq!(events[6]["response"]["status"], "failed");
}

/// A client that stops reading saturates the audio batches: the response is
/// cut, but the job completion still arrives and the session answers the next turn.
#[test]
fn saturated_audio_fails_the_response_but_not_the_session() {
    let mut h = start_with(Some(100_000), REPLY.to_vec(), Duration::ZERO, true);
    h.next();
    h.send(json!({"type": "response.create"}));
    // The client does not read until the first synthesis has finished.
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while h.calls.load(Ordering::Acquire) == 0 {
        assert!(std::time::Instant::now() < deadline, "synthesis stuck");
        thread::sleep(Duration::from_millis(10));
    }
    let events = h.until("response.done");
    let error = events
        .iter()
        .find(|e| e["type"] == "error")
        .expect("invariant: slow client error");
    assert!(error["error"]["message"]
        .as_str()
        .is_some_and(|m| m.contains("too slow")));
    assert_eq!(events[events.len() - 1]["response"]["status"], "failed");
    h.send(json!({"type": "response.create"}));
    let events = h.until("response.done");
    assert_eq!(events[events.len() - 1]["response"]["status"], "completed");
}

#[test]
fn invalid_events_get_error_events_without_closing() {
    let mut h = start(REPLY.to_vec(), Duration::ZERO, true);
    h.next();
    h.send(json!({"type": "foo.bar", "event_id": "evt_9"}));
    let error = h.next();
    assert_eq!(error["type"], "error");
    assert_eq!(error["error"]["event_id"], "evt_9");
    h.send(json!({"type": "input_audio_buffer.commit"}));
    assert_eq!(h.next()["error"]["code"], "input_audio_buffer_commit_empty");
    h.send(
        json!({"type": "session.update", "session": {"audio": {"input": {
        "format": {"type": "audio/pcmu"}}}}}),
    );
    assert_eq!(h.next()["type"], "error");
    h.send(json!({"type": "conversation.item.truncate", "item_id": "x", "audio_end_ms": 0}));
    assert_eq!(h.next()["error"]["code"], "item_not_found");
}

#[test]
fn truncate_keeps_only_clauses_heard_before_audio_end() {
    let mut memory = Memory::default();
    memory.push(
        "item_1".into(),
        "assistant",
        "Un. Deux. Trois.".into(),
        vec![(100, 3), (200, 9), (300, 16)],
    );
    assert!(memory.truncate("item_1", 250));
    assert_eq!(memory.items[0].text, "Un. Deux.");
    assert!(!memory.truncate("item_2", 0));
}

#[test]
fn memory_drops_oldest_items_beyond_the_token_budget() {
    let mut memory = Memory::default();
    for i in 0..10 {
        memory.push(
            format!("item_{i}"),
            "user",
            "x".repeat(3 * 1000),
            Vec::new(),
        );
    }
    assert_eq!(memory.items.len(), 4);
    assert_eq!(memory.items[0].id, "item_6");
}

#[test]
fn realtime_auth_accepts_header_or_subprotocols_and_picks_realtime() {
    let request = |protocols: &str| {
        let raw = format!(
            "GET /v1/realtime?model=m HTTP/1.1\r\nSec-WebSocket-Protocol: {protocols}\r\n\r\n"
        );
        super::super::http::read_request(
            &mut Cursor::new(raw),
            std::time::Instant::now() + Duration::from_secs(5),
        )
        .expect("invariant: readable request")
        .expect("invariant: request present")
    };
    let is_authorized = super::super::http::is_authorized;
    assert!(is_authorized(
        &request("realtime, openai-insecure-api-key.k"),
        "k"
    ));
    assert!(is_authorized(&request("bearer.k"), "k"));
    assert!(!is_authorized(
        &request("realtime, openai-insecure-api-key.x"),
        "k"
    ));
    assert_eq!(
        chosen_protocol(Some("realtime, openai-insecure-api-key.k")),
        Some("realtime")
    );
    // A key is never sent back to the client.
    assert_eq!(chosen_protocol(Some("bearer.k")), None);
    assert_eq!(chosen_protocol(Some("openai-insecure-api-key.k")), None);
    assert_eq!(query_model("model=gpt&x=1").as_deref(), Some("gpt"));
}

fn outbox() -> (Outbox, Receiver<(bool, Msg)>) {
    let (tx, rx) = channel();
    let outbox = Outbox {
        tx,
        pending: Arc::new(AtomicUsize::new(0)),
    };
    (outbox, rx)
}

/// A job whose session is gone stops (`BrokenPipe`) without counting a
/// message; a session that is behind cuts it (`WouldBlock`).
#[test]
fn try_stream_stops_on_dead_or_lagging_session() {
    let (tx, rx) = outbox();
    for _ in 0..CHANNEL {
        assert!(tx.try_stream(Msg::Pong(Vec::new())).is_ok());
    }
    let full = tx.try_stream(Msg::Pong(Vec::new())).map_err(|e| e.kind());
    assert_eq!(full, Err(io::ErrorKind::WouldBlock));
    assert_eq!(tx.pending.load(Ordering::Acquire), CHANNEL);

    drop(rx);
    tx.pending.store(0, Ordering::Release);
    let dead = tx.try_stream(Msg::Pong(Vec::new())).map_err(|e| e.kind());
    assert_eq!(dead, Err(io::ErrorKind::BrokenPipe));
    assert_eq!(tx.pending.load(Ordering::Acquire), 0);
    assert!(!tx.send_waiting(Msg::Pong(Vec::new())));
    assert_eq!(tx.pending.load(Ordering::Acquire), 0);
}

/// Several waiting writers never exceed [`CHANNEL`] counted messages: the
/// slot is taken atomically.
#[test]
fn send_waiting_never_overfills_the_channel() {
    let (tx, rx) = outbox();
    for _ in 0..CHANNEL - 1 {
        assert!(tx.try_stream(Msg::Pong(Vec::new())).is_ok());
    }
    let writers: Vec<_> = (0..8)
        .map(|_| {
            let tx = tx.clone();
            thread::spawn(move || tx.send_waiting(Msg::Pong(Vec::new())))
        })
        .collect();
    let start = std::time::Instant::now();
    while tx.pending.load(Ordering::Acquire) < CHANNEL {
        assert!(start.elapsed() < Duration::from_secs(10), "no writer");
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(tx.pending.load(Ordering::Acquire), CHANNEL);
    for _ in 0..CHANNEL + 7 {
        let (counted, _) = rx.recv().expect("invariant: writers alive");
        assert!(counted);
        assert!(tx.pending.fetch_sub(1, Ordering::AcqRel) <= CHANNEL);
    }
    for writer in writers {
        assert!(writer.join().expect("invariant: writer finished"));
    }
    assert_eq!(tx.pending.load(Ordering::Acquire), 0);
}

/// Masked client frame (`fin`, `opcode`, payload).
fn client_frame(fin: bool, opcode: u8, payload: &[u8]) -> Vec<u8> {
    let mask = [0x12, 0x34, 0x56, 0x78];
    let mut frame = vec![u8::from(fin) << 7 | opcode];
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
    frame.extend(mask);
    frame.extend(payload.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
    frame
}

/// Messages returned by the reader for the `frames` frames, close included.
fn read_frames(frames: &[Vec<u8>]) -> Vec<Msg> {
    let (tx, rx) = outbox();
    let config = Mutex::new(SessionConfig::new(None));
    read_loop(Cursor::new(frames.concat()), &tx, &config, &Ids::default());
    drop(tx);
    rx.iter().map(|(_, msg)| msg).collect()
}

fn closed_with(msgs: &[Msg]) -> Option<u16> {
    match msgs.last() {
        Some(Msg::Closed(code)) => Some(*code),
        _ => None,
    }
}

#[test]
fn read_loop_reassembles_fragmented_text_and_answers_pings() {
    let event = br#"{"type":"input_audio_buffer.clear"}"#;
    let (head, tail) = event.split_at(10);
    let msgs = read_frames(&[
        client_frame(false, 1, head),
        client_frame(true, 9, b"p"),
        client_frame(true, 0, tail),
        client_frame(true, 8, &1000_u16.to_be_bytes()),
    ]);
    assert!(
        matches!(msgs.as_slice(), [Msg::Pong(p), Msg::Cleared, Msg::Closed(1000)] if p == b"p")
    );
    // End of stream without a close: 1001.
    assert_eq!(closed_with(&read_frames(&[])), Some(1001));
}

#[test]
fn read_loop_closes_1009_on_oversized_fragmented_message() {
    let msgs = read_frames(&[
        client_frame(false, 1, &vec![b' '; MAX_MESSAGE]),
        client_frame(true, 0, b" "),
    ]);
    assert_eq!(closed_with(&msgs), Some(1009));
    assert_eq!(msgs.len(), 1);
}

#[test]
fn read_loop_closes_1002_on_invalid_close_or_fragmentation() {
    for frames in [
        vec![client_frame(true, 8, &999_u16.to_be_bytes())],
        vec![client_frame(true, 8, &[3])],
        vec![client_frame(true, 8, &[0x03, 0xe8, 0xff])],
        vec![client_frame(true, 0, b"{}")],
        vec![client_frame(false, 1, b"{"), client_frame(true, 1, b"}")],
        vec![client_frame(true, 2, b"binaire")],
    ] {
        assert_eq!(closed_with(&read_frames(&frames)), Some(1002));
    }
    let custom = read_frames(&[client_frame(true, 8, &4000_u16.to_be_bytes())]);
    assert_eq!(closed_with(&custom), Some(4000));
}

/// An internal job that panics still delivers its job completion (drop
/// fallback), uncounted; a finished job delivers it only once.
#[test]
fn reply_falls_back_when_the_internal_job_panics() {
    let (tx, rx) = outbox();
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _reply = Reply::new(
            tx.clone(),
            Msg::Completed {
                seq: 7,
                result: Err("generation interrupted".to_string()),
            },
        );
        panic!("internal job");
    }));
    assert!(caught.is_err());
    let (counted, msg) = rx.try_recv().expect("invariant: fallback sent");
    assert!(!counted);
    assert!(matches!(
        msg,
        Msg::Completed {
            seq: 7,
            result: Err(_)
        }
    ));

    Reply::new(tx.clone(), Msg::Cleared).send(Msg::Completed {
        seq: 8,
        result: Ok(()),
    });
    assert!(matches!(
        rx.try_recv(),
        Ok((
            false,
            Msg::Completed {
                seq: 8,
                result: Ok(())
            }
        ))
    ));
    assert!(rx.try_recv().is_err());
}
