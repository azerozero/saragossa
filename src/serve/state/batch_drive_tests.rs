//! Distribution of a batch's tokens to the clients, without a GPU: simulated generator
//! on the tiny model of the JSON tests.

use std::cell::RefCell;
use std::rc::Rc;

use saragossa::InferError;

use super::json_tests::{tiny_loaded_model, tiny_loaded_model_with_vocab};
use super::*;

/// Client that logs its events into a log shared across the streams.
struct Recorder {
    flux: usize,
    log: Rc<RefCell<Vec<String>>>,
    started: bool,
}

impl Recorder {
    fn push(&self, what: &str) {
        self.log.borrow_mut().push(format!("{}:{what}", self.flux));
    }
}

impl CompletionSink for Recorder {
    fn event(&mut self, event: CompletionStreamEvent<'_>) -> ServeResult<()> {
        match event {
            CompletionStreamEvent::Start(_) => {
                self.started = true;
                self.push("start");
            }
            CompletionStreamEvent::Delta(_) => self.push("delta"),
            CompletionStreamEvent::TerminalError(_) => self.push("error"),
            CompletionStreamEvent::Logprob(_) => self.push("logprob"),
        }
        Ok(())
    }

    // Same contract as the SSE clients: an error after start is already
    // reported in the stream, before start it bubbles up for the HTTP response.
    fn finish(&mut self, result: ServeResult<ServedCompletion>) -> ServeResult<()> {
        match result {
            Ok(completion) => {
                self.push(&format!("done:{}", completion.finish_reason));
                Ok(())
            }
            Err(error) => {
                self.push("fail");
                if self.started {
                    Ok(())
                } else {
                    Err(error)
                }
            }
        }
    }
}

/// Short stream (stop token), long stream cut by a late decoder error,
/// never-started stream: the short one is finished as soon as it stops,
/// before the error; only the streams still active receive it.
#[test]
fn short_stream_finishes_before_late_decoder_error() {
    let loaded = tiny_loaded_model();
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "tiny", "messages": [{"role": "user", "content": "{}"}],
        "temperature": 0, "stream": true, "max_tokens": 8
    }))
    .expect("invariant: valid test request");
    let prepared = loaded
        .prepare(&request, 8)
        .expect("invariant: prepared request");
    let stop = *prepared
        .options
        .stop_token_ids
        .first()
        .expect("invariant: stop token of the tiny model");
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut boxes: Vec<Box<dyn CompletionSink + '_>> = (0..3)
        .map(|flux| {
            Box::new(Recorder {
                flux,
                log: Rc::clone(&log),
                started: false,
            }) as Box<dyn CompletionSink + '_>
        })
        .collect();
    let mut sinks: Vec<&mut Box<dyn CompletionSink + '_>> = boxes.iter_mut().collect();
    let streams = [&prepared, &prepared, &prepared];
    let generator_log = Rc::clone(&log);

    let (outcomes, _) = loaded.drive_batch(&streams, &mut sinks, &[stop], |on_token| {
        assert!(on_token(0, 0));
        assert!(on_token(1, 0));
        assert!(!on_token(0, stop), "the stop token ends the short stream");
        generator_log.borrow_mut().push("gen:error".to_string());
        assert!(on_token(1, 0));
        Err(InferError::Config("simulated failure".to_string()))
    });

    let log = log.borrow();
    let at = |entry: &str| {
        log.iter()
            .position(|line| line == entry)
            .unwrap_or_else(|| panic!("entry missing: {entry} in {log:?}"))
    };
    assert!(at("0:done:stop") < at("gen:error"), "{log:?}");
    assert!(!log.contains(&"0:error".to_string()), "{log:?}");
    assert!(at("gen:error") < at("1:error") && at("1:error") < at("1:fail"));
    assert!(!log.contains(&"2:start".to_string()), "{log:?}");
    assert!(log.contains(&"2:fail".to_string()));
    assert!(outcomes[0].is_ok() && outcomes[1].is_ok());
    assert!(matches!(outcomes[2], Err(ServeError::Batch(_))));
}

/// Text stop whose ids close no sequence (`}` alone tokenizes to
/// `<pad>`): the stream stops at the token that writes it, with nothing visible
/// beyond, finished as `stop`.
#[test]
fn text_stop_finishes_stream_without_token_sequence() {
    let loaded = tiny_loaded_model_with_vocab(r#"{"{}":0,"<pad>":1,"<eos>":2}"#, "<pad>");
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "tiny", "messages": [{"role": "user", "content": "x"}],
        "temperature": 0, "stream": true, "stop": "}", "max_tokens": 8
    }))
    .expect("invariant: valid test request");
    let prepared = loaded
        .prepare(&request, 8)
        .expect("invariant: prepared request");
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut boxes: Vec<Box<dyn CompletionSink + '_>> = vec![Box::new(Recorder {
        flux: 0,
        log: Rc::clone(&log),
        started: false,
    })];
    let mut sinks: Vec<&mut Box<dyn CompletionSink + '_>> = boxes.iter_mut().collect();

    let (outcomes, _) = loaded.drive_batch(&[&prepared], &mut sinks, &[], |on_token| {
        assert!(!on_token(0, 0), "stop texte vu au premier token");
        assert!(!on_token(0, 0), "stream already finished");
        Ok(0)
    });

    assert!(outcomes[0].is_ok());
    assert_eq!(log.borrow().last().map(String::as_str), Some("0:done:stop"));
}

/// Reaching the budget ends the stream on its last token.
#[test]
fn budget_reached_finishes_stream_with_length() {
    let loaded = tiny_loaded_model();
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "tiny", "messages": [{"role": "user", "content": "{}"}],
        "temperature": 0, "stream": true, "max_tokens": 2
    }))
    .expect("invariant: valid test request");
    let prepared = loaded
        .prepare(&request, 2)
        .expect("invariant: prepared request");
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut boxes: Vec<Box<dyn CompletionSink + '_>> = vec![Box::new(Recorder {
        flux: 0,
        log: Rc::clone(&log),
        started: false,
    })];
    let mut sinks: Vec<&mut Box<dyn CompletionSink + '_>> = boxes.iter_mut().collect();

    let (outcomes, _) = loaded.drive_batch(&[&prepared], &mut sinks, &[], |on_token| {
        assert!(on_token(0, 0));
        assert!(!on_token(0, 0), "budget atteint");
        Ok(0)
    });

    assert!(outcomes[0].is_ok());
    assert_eq!(
        log.borrow().last().map(String::as_str),
        Some("0:done:length")
    );
}

/// A sub-batch reduced to one request goes solo WITHOUT a session: a session
/// request (header key) is only admitted there if that solo is MTP,
/// `stop` included.
#[test]
fn batched_session_request_alone_would_be_served_by_mtp() {
    let mut loaded = tiny_loaded_model();
    loaded.llm_mut().mtp_active = true;
    for (stop, admitted) in [("", true), (r#","stop":"{}""#, true)] {
        let body = format!(
            r#"{{"model":"tiny","messages":[{{"role":"user","content":"x"}}],"stream":true{stop}}}"#
        );
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nx-saragossa-session: s1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let deadline = Instant::now() + Duration::from_secs(60);
        let http =
            super::super::http::read_request(&mut std::io::Cursor::new(raw.into_bytes()), deadline)
                .expect("invariant: readable request")
                .expect("invariant: request present");
        let batched = super::super::http::batch_chat(&http, 1024, |_| loaded.llm.mtp_active);
        assert_eq!(batched.is_some(), admitted, "stop {stop}");
        let chat: ChatCompletionRequest =
            serde_json::from_str(&body).expect("invariant: valid test request");
        let prepared = loaded
            .prepare(&chat, 4)
            .expect("invariant: prepared request");
        assert_eq!(loaded.routes_mtp(&chat, &prepared), admitted, "stop {stop}");
    }
}

#[test]
fn bytelevel_batch_preserves_content_stop_position_and_usage() {
    struct ExactSink {
        expected: &'static str,
        tokens: usize,
        emitted: String,
    }
    impl CompletionSink for ExactSink {
        fn event(&mut self, event: CompletionStreamEvent<'_>) -> ServeResult<()> {
            if let CompletionStreamEvent::Delta(delta) = event {
                self.emitted.push_str(delta);
            }
            Ok(())
        }
        fn finish(&mut self, result: ServeResult<ServedCompletion>) -> ServeResult<()> {
            let completion = result?;
            assert_eq!(completion.content, self.expected);
            assert_eq!(self.emitted, self.expected);
            assert_eq!(completion.finish_reason, "stop");
            let usage = serde_json::to_value(completion.usage).expect("usage");
            assert_eq!(usage["completion_tokens"], self.tokens);
            Ok(())
        }
    }
    let mut loaded = tiny_loaded_model();
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model":"tiny", "messages":[{"role":"user","content":"x"}],
        "temperature":0, "stream":true, "stop":"STOP", "max_tokens":16
    }))
    .expect("request");
    let prepared = loaded.prepare(&request, 16).expect("preparation");
    loaded.llm_mut().assets = super::super::streaming::incremental_tests::synthetic();
    let mut boxes: Vec<Box<dyn CompletionSink>> = vec![
        Box::new(ExactSink {
            expected: "",
            tokens: 1,
            emitted: String::new(),
        }),
        Box::new(ExactSink {
            expected: "é",
            tokens: 6,
            emitted: String::new(),
        }),
    ];
    let mut sinks: Vec<&mut Box<dyn CompletionSink>> = boxes.iter_mut().collect();
    let (outcomes, _) = loaded.drive_batch(&[&prepared, &prepared], &mut sinks, &[], |on_token| {
        assert!(on_token(1, 0xc3));
        // STOP followed by a UTF-8 fragment in the same token: usage = 1.
        assert!(!on_token(0, 258));
        assert!(!on_token(0, 65), "no token consumed after the stop");
        for byte in "éSTOP".bytes().skip(1).take(4) {
            assert!(on_token(1, usize::from(byte)));
        }
        assert!(!on_token(1, usize::from(b'P')));
        Ok(6)
    });
    assert!(outcomes.iter().all(Result::is_ok));
}
