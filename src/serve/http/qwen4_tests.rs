//! Full HTTP envelope tests with no model, plus opt-in real-weight parity.

use std::io::Cursor;

use serde_json::{json, Value};

use super::*;
use crate::serve::args::ServeArgs;

pub(in crate::serve) fn chat(state: &mut ServeState, body: &Value) -> String {
    let body = body.to_string();
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let offset = raw.len();
    let mut stream = Cursor::new(raw.into_bytes());
    // Request errors are returned for logging after the HTTP response is written.
    // Callers assert on that response, including expected error envelopes.
    let _ = super::tests::handle_connection(
        &mut stream,
        state,
        None,
        Instant::now() + Duration::from_secs(30),
    );
    String::from_utf8(stream.into_inner()[offset..].to_vec()).unwrap()
}

fn configured(directory: &std::path::Path) -> ServeState {
    let args = ServeArgs::parse([
        "--model".into(),
        format!("qwen4={}", directory.display()),
        "--backend".into(),
        "metal".into(),
        "--engines".into(),
        "1".into(),
    ])
    .unwrap();
    ServeState::new(&args)
}

#[test]
fn unsupported_qwen4_requests_return_openai_400_before_loading_or_sse() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("config.json"),
        r#"{"model_type":"qwen4_exp_text"}"#,
    )
    .unwrap();
    let mut state = configured(directory.path());
    for stream in [false, true] {
        for (extra, feature) in [
            (json!({"logprobs": true}), "logprobs"),
            (
                json!({"response_format": {"type": "json_object"}}),
                "guided decoding",
            ),
            (
                json!({"tools": [{"type": "function", "function": {"name": "f"}}]}),
                "tools",
            ),
            (json!({"prefix_cache_unknown": true}), "prefix cache"),
            (json!({"ssd_cache": true}), "SSD caching"),
            (json!({"light_batch": true}), "light-batch"),
            (json!({"dflash": true}), "DFlash"),
        ] {
            let mut request = json!({"model": "qwen4", "messages": [{"role": "user", "content": "Hi"}], "stream": stream});
            request
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let wire = chat(&mut state, &request);
            assert!(wire.starts_with("HTTP/1.1 400 "), "{wire}");
            assert_eq!(wire.matches("HTTP/1.1").count(), 1, "{wire}");
            assert!(wire.contains("\r\nContent-Type: application/json; charset=utf-8\r\n"));
            assert!(!wire.contains("text/event-stream") && !wire.contains("data:"));
            let error: Value =
                serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap();
            assert_eq!(error["error"]["type"], "invalid_request_error");
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(feature),
                "{error}"
            );
            assert!(error["error"]["param"].as_str().unwrap().contains(feature));
        }
    }
}

#[test]
fn qwen4_invalid_draft_settings_fail_before_loading_or_sse() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("config.json"),
        r#"{"model_type":"qwen4_exp_text"}"#,
    )
    .unwrap();
    let models = [crate::serve::args::ServeModelConfig {
        id: "qwen4".into(),
        path: directory.path().into(),
        hf_repo: None,
    }];
    for mode in ["off", "auto", "mtp"] {
        crate::serve::qwen4::validate_speculation(&models, |name| {
            (name == "speculation.mode").then(|| mode.into())
        })
        .unwrap();
    }
    for (name, value, option) in [
        ("speculation.mode", "dflash", "--speculation dflash"),
        (
            saragossa::runtime_flags::DFLASH_DRAFT_DIR_ENV,
            "draft-model",
            "--draft-model requires --speculation dflash",
        ),
    ] {
        let error = crate::serve::qwen4::validate_speculation(&models, |key| {
            (key == name).then(|| value.into())
        })
        .unwrap_err();
        assert!(matches!(
            &error,
            ServeError::Inference(saragossa::InferError::Config(actual))
                if actual.contains(option)
        ));
        let mut wire = Vec::new();
        send_failure(&mut wire, &error, false).unwrap();
        let wire = String::from_utf8(wire).unwrap();
        assert!(wire.starts_with("HTTP/1.1 500 "), "{wire}");
        assert_eq!(wire.matches("HTTP/1.1").count(), 1, "{wire}");
        assert!(!wire.contains("text/event-stream") && !wire.contains("data:"));
        let body: Value = serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(body["error"]["type"], "saragossa_error");
        assert!(body["error"]["message"].as_str().unwrap().contains(option));
    }
}

#[cfg(gpu_metal)]
fn completed(state: &mut ServeState, request: &Value) -> Value {
    let wire = chat(state, request);
    assert!(wire.starts_with("HTTP/1.1 200 "), "{wire}");
    serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap()
}

#[test]
#[cfg(gpu_metal)]
#[ignore = "real weights and Metal: SARAGOSSA_QWEN4EXP_DIR"]
fn qwen4_http_matches_run_after_resets_and_idle_unload() -> crate::CliResult<()> {
    let directory = std::path::PathBuf::from(std::env::var("SARAGOSSA_QWEN4EXP_DIR")?);
    let prompt = "Reply with a brief greeting.";
    let budget = 32;
    // The run session is dropped before constructing the server: one weight copy.
    let expected = crate::run_repl::qwen4_completion_for_test(&directory, prompt, budget)?;
    let mut state = configured(&directory);
    assert!(!state.qwen4_loaded("qwen4"));
    let request = json!({
        "model": "qwen4", "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": budget, "user": "same-session"
    });
    let first = completed(&mut state, &request);
    assert_eq!(first["choices"][0]["message"]["content"], expected);
    assert!(state.qwen4_loaded("qwen4"));
    assert!(first["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
    assert!(first["usage"]["completion_tokens"].as_u64().unwrap() <= budget as u64);
    assert_eq!(
        first["usage"]["total_tokens"].as_u64().unwrap(),
        first["usage"]["prompt_tokens"].as_u64().unwrap()
            + first["usage"]["completion_tokens"].as_u64().unwrap()
    );

    // Interleave sampled AR with a different prompt and the same session key.
    let mut other = request.clone();
    other["messages"][0]["content"] = "Write three words about the sea.".into();
    other["temperature"] = 0.7.into();
    other["seed"] = 17.into();
    other["max_tokens"] = 8.into();
    let _ = completed(&mut state, &other);

    let mut streaming = request.clone();
    streaming["stream"] = true.into();
    streaming["stream_options"] = json!({"include_usage": true});
    assert_stream(&mut state, &streaming, &first);

    // A disconnected sink and a zero-budget request must not leak history.
    let cancel = ChatCompletionRequest::parse(&serde_json::to_vec(&streaming)?)?;
    let result = state.complete_streaming(cancel, Some("same-session"), |_| {
        Err(ServeError::Http("test disconnect".into()))
    });
    assert!(result.is_err());
    let mut zero = request.clone();
    zero["max_tokens"] = 0.into();
    let empty = completed(&mut state, &zero);
    assert_eq!(empty["choices"][0]["message"]["content"], "");
    assert_eq!(
        completed(&mut state, &request)["choices"][0]["message"]["content"],
        expected
    );

    state.unload_idle(1);
    assert!(!state.qwen4_loaded("qwen4"));
    assert_eq!(
        completed(&mut state, &request)["choices"][0]["message"]["content"],
        expected
    );
    Ok(())
}

#[cfg(gpu_metal)]
fn assert_stream(state: &mut ServeState, streaming: &Value, first: &Value) {
    let wire = chat(state, streaming);
    assert!(wire.starts_with("HTTP/1.1 200 "), "{wire}");
    assert!(wire.contains("text/event-stream") && wire.ends_with("data: [DONE]\n\n"));
    let frames: Vec<Value> = wire
        .split_once("\r\n\r\n")
        .unwrap()
        .1
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).unwrap())
        .collect();
    let text: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(first["choices"][0]["message"]["content"], text);
    assert_eq!(frames.last().unwrap()["usage"], first["usage"]);
    let reason = frames
        .iter()
        .find_map(|frame| frame["choices"][0]["finish_reason"].as_str())
        .unwrap();
    assert_eq!(
        reason,
        first["choices"][0]["finish_reason"].as_str().unwrap()
    );
}

#[test]
#[cfg(gpu_metal)]
#[ignore = "real weights and Metal: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DFLASH_DIR"]
fn qwen4_dflash_matches_ar_across_engine_run_http_and_sse() -> crate::CliResult<()> {
    use saragossa::qwen4_generation::FlashNextGenerator;
    use saragossa::qwen4_tokenizer::Qwen4Tokenizer;
    use saragossa::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    use saragossa::GenerationOptions;

    // Profile installation is process-wide. Isolate it from other test cases.
    const CHILD: &str = "SARAGOSSA_TEST_QWEN4_DFLASH_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--ignored",
                "qwen4_dflash_matches_ar_across_engine_run_http_and_sse",
            ])
            .env(CHILD, "1")
            .env("SARAGOSSA_QWEN4_PREFILL_ROWS", "16")
            .env("SARAGOSSA_QWEN4_PREFILL_FAST", "0")
            .env("SARAGOSSA_QWEN4_QSA_DENSE_STEEL", "0")
            .status()?;
        assert!(status.success());
        return Ok(());
    }
    let directory = std::path::PathBuf::from(std::env::var("SARAGOSSA_QWEN4EXP_DIR")?);
    let draft = std::env::var("SARAGOSSA_QWEN4_DFLASH_DIR")?;
    let flags = crate::profile_args::ProfileArgs::take_with_source(
        ["--speculation", "dflash", "--draft-model", &draft].map(str::to_owned),
        None,
    )?;
    assert!(flags.resolve()?.install());
    let text = "List the first twenty prime numbers in words.";
    let mut request = json!({
        "model": "qwen4", "messages": [{"role": "user", "content": text}],
        "temperature": 0, "max_tokens": 128
    });
    let tokenizer = Qwen4Tokenizer::from_dir(&directory)?;
    let prompt = crate::serve::qwen4::encode_prompt(
        &tokenizer,
        &ChatCompletionRequest::parse(&serde_json::to_vec(&request)?)?,
    )?;
    let checkpoint = Qwen4ExpCheckpoint::open(&directory)?;
    let eos = usize::try_from(checkpoint.config.eos)?;
    let ar = saragossa::greedy_qwen4_ids(checkpoint, &prompt, 128)?.tokens;
    let budgets = [0, 1, 7, 8, 9, 128];
    {
        let mut checkpoint = Qwen4ExpCheckpoint::open(&directory)?;
        checkpoint.config.mtp_layers = 0;
        let mut engine = FlashNextGenerator::open(checkpoint, prompt.len() + 127)?;
        let mut check = |budget,
                         options: &GenerationOptions,
                         cancel_at,
                         expected: &[usize]|
         -> crate::CliResult<()> {
            let mut ids = Vec::new();
            let output = engine.generate(&prompt, budget, options, 0, |id| {
                ids.push(id);
                ids.len() < cancel_at
            })?;
            assert_eq!(ids, expected);
            assert_eq!(output.tokens, expected);
            Ok(())
        };
        let mut options = GenerationOptions::default();
        for budget in budgets {
            check(budget, &options, usize::MAX, &ar[..budget])?;
        }
        check(128, &options, 3, &ar[..3])?;
        options.stop_sequences = vec![ar[..10].to_vec()];
        check(128, &options, usize::MAX, &ar[..10])?;
        options.stop_token_ids = vec![ar[0]];
        check(128, &options, usize::MAX, &[])?;
        assert!(engine
            .generate(&[usize::MAX], 1, &options, 0, |_| unreachable!())
            .is_err());
        engine.reset()?;
        assert_eq!(
            engine
                .generate(&prompt, 9, &GenerationOptions::default(), 0, |_| true)?
                .tokens,
            ar[..9]
        );
    }

    let visible: Vec<u32> = ar
        .iter()
        .copied()
        .take_while(|&id| {
            id != eos
                && !["<|endoftext|>", "<|im_end|>", "<|endofprompt|>"]
                    .iter()
                    .any(|name| tokenizer.token_to_id(name) == Some(id as u32))
        })
        .map(|id| id as u32)
        .collect();
    let expected = tokenizer.decode(&visible, true)?;
    assert!(visible.len() >= 10, "stop fixture must span a draft block");
    assert_eq!(
        crate::run_repl::qwen4_completion_for_test(&directory, text, 128)?,
        expected
    );
    let mut state = configured(&directory);
    let mut invalid = request.clone();
    invalid["stream"] = true.into();
    invalid["temperature"] = 0.1.into();
    let error = chat(&mut state, &invalid);
    assert!(error.starts_with("HTTP/1.1 400 ") && error.contains("temperature"));
    assert!(!error.contains("text/event-stream") && !state.qwen4_loaded("qwen4"));
    for budget in budgets {
        request["max_tokens"] = budget.into();
        let reply = completed(&mut state, &request);
        let count = budget.min(visible.len());
        assert_eq!(reply["usage"]["completion_tokens"], count);
        assert_eq!(
            reply["choices"][0]["message"]["content"],
            tokenizer.decode(&visible[..count], true)?
        );
        let mut streaming = request.clone();
        streaming["stream"] = true.into();
        streaming["stream_options"] = json!({"include_usage": true});
        assert_stream(&mut state, &streaming, &reply);
    }
    assert_eq!(
        state.status().snapshot()["models"][0]["speculation"],
        "dflash"
    );
    let mut stopped = request.clone();
    stopped["stop"] = tokenizer.decode(&visible[..10], true)?.into();
    let reply = completed(&mut state, &stopped);
    assert_eq!(reply["choices"][0]["message"]["content"], "");
    stopped["stream"] = true.into();
    stopped["stream_options"] = json!({"include_usage": true});
    assert_stream(&mut state, &stopped, &reply);
    let mut other = request.clone();
    other["messages"][0]["content"] = "Say hello.".into();
    other["max_tokens"] = 7.into();
    let _ = completed(&mut state, &other);
    let mut calls = 0;
    let cancel = ChatCompletionRequest::parse(&serde_json::to_vec(&request)?)?;
    assert!(state
        .complete_streaming(cancel, None, |_| {
            calls += 1;
            Err(ServeError::Http("disconnect".into()))
        })
        .is_err());
    assert_eq!(calls, 1);
    assert_eq!(
        completed(&mut state, &request)["choices"][0]["message"]["content"],
        expected
    );
    Ok(())
}
