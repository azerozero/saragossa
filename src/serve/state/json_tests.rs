use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use saragossa::{
    CausalDecoder, CausalDecoderConfig, ModelAssets, ModelConfig, MtpWeightsInfo, RustTokenizer,
    Tensor, WeightCatalog,
};

use super::*;

#[test]
fn json_schema_required_content_greedy_sampled_and_streaming() {
    for temperature in [0.0, 0.8] {
        for streaming in [false, true] {
            for budget in [1, 8] {
                let mut loaded = tiny_loaded_model_with_vocab(
                    r#"{"{}":0,"{\"city\":\"Paris\"}":1,"<eos>":2}"#,
                    "{}",
                );
                let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                    "model":"tiny", "messages":[{"role":"user","content":"Return {}"}],
                    "temperature":temperature, "top_k":1, "top_p":0.5, "seed":42,
                    "stream":streaming, "max_tokens":budget,
                    "response_format":{"type":"json_schema", "json_schema":{
                        "name":"weather", "strict":true, "schema":{
                            "type":"object", "properties":{"city":{"enum":["Paris"]}},
                            "required":["city"], "additionalProperties":false
                        }
                    }}
                }))
                .expect("request");
                assert!(!request.batchable(8));
                let mut deltas = String::new();
                let completion = if streaming {
                    loaded.complete_streaming(
                        request,
                        budget,
                        None,
                        &MemoryGuard::serve(),
                        &mut |event| {
                            if let CompletionStreamEvent::Delta(delta) = event {
                                deltas.push_str(delta);
                            }
                            Ok(())
                        },
                    )
                } else {
                    loaded.complete(request, budget, None, &MemoryGuard::serve())
                }
                .expect("completion");
                assert_eq!(completion.content, r#"{"city":"Paris"}"#);
                assert_eq!(completion.finish_reason, "stop");
                if streaming {
                    assert_eq!(deltas, completion.content);
                }
            }
        }
    }
}

#[test]
fn json_schema_incomplete_budget_fails_and_text_keeps_lazy_catalogs() {
    for streaming in [false, true] {
        let mut loaded = tiny_loaded_model_with_vocab(r#"{"{":0,"}":1,"<eos>":2}"#, "{");
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"tiny", "messages":[], "response_format":{"type":"json_schema", "json_schema":{
                "name":"empty", "schema":{"type":"object", "additionalProperties":false}
            }}
        }))
        .expect("request");
        let mut terminal = false;
        let result = if streaming {
            loaded.complete_streaming(request, 1, None, &MemoryGuard::serve(), &mut |event| {
                terminal |= matches!(event, CompletionStreamEvent::TerminalError(_));
                Ok(())
            })
        } else {
            loaded.complete(request, 1, None, &MemoryGuard::serve())
        };
        assert!(matches!(result, Err(ServeError::IncompleteJson(_))));
        assert_eq!(terminal, streaming);
    }
    let loaded = tiny_loaded_model();
    let request: ChatCompletionRequest =
        serde_json::from_value(serde_json::json!({"model":"tiny", "messages":[]}))
            .expect("request");
    assert!(loaded
        .generation_options(&request, &[], ResponseFormatMode::Text)
        .expect("options")
        .token_constraint
        .is_none());
    assert!(loaded.schema_token_catalog.get().is_none());
    assert!(loaded.json_token_catalog.get().is_none());
}

#[test]
fn missing_qwen_profile_fails_before_prompt_encoding() {
    let mut loaded = tiny_loaded_model();
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("tokenizer.json");
    save_json_tokenizer(&path, r#"{"{}":0,"<pad>":1,"<eos>":2}"#, "<pad>");
    loaded.llm_mut().assets.tokenizer =
        RustTokenizer::from_file(&path).expect("tokenizer without profile");
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model":"tiny", "messages":[{"role":"user","content":"test"}]
    }))
    .expect("request");
    let error = loaded
        .prompt_encoding(&request)
        .err()
        .expect("missing profile");
    assert!(error.to_string().contains("unknown Qwen profile"));
}

#[test]
fn custom_stop_routes_to_mtp_when_active() {
    for streaming in [false, true] {
        let mut loaded = tiny_loaded_model();
        // No head loaded: the MTP routing shows in its error.
        loaded.llm_mut().mtp_active = true;
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "tiny", "messages": [{"role": "user", "content": "JSON"}],
            "temperature": 0, "stop": "{}", "stream": streaming
        }))
        .expect("invariant: valid test request");
        let error = if streaming {
            loaded.complete_streaming(request, 4, None, &MemoryGuard::serve(), &mut |_| Ok(()))
        } else {
            loaded.complete(request, 4, None, &MemoryGuard::serve())
        }
        .expect_err("invariant: custom stop routed to MTP without a head");
        assert!(error.to_string().contains("MTP"), "{error}");
    }
}

#[test]
fn text_stop_ends_decode_when_token_ids_differ() {
    // `}` alone tokenizes to `<pad>`: the id sequence never ends,
    // only the text stop seen in `{}` can stop the decode, streamed or not.
    for streaming in [false, true] {
        let mut loaded = tiny_loaded_model_with_vocab(r#"{"{}":0,"<pad>":1,"<eos>":2}"#, "<pad>");
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "tiny", "messages": [{"role": "user", "content": "JSON"}],
            "temperature": 0, "stop": "}", "stream": streaming
        }))
        .expect("invariant: valid test request");
        let mut deltas = String::new();
        let completion = if streaming {
            loaded.complete_streaming(request, 8, None, &MemoryGuard::serve(), &mut |event| {
                if let CompletionStreamEvent::Delta(delta) = event {
                    deltas.push_str(delta);
                }
                Ok(())
            })
        } else {
            loaded.complete(request, 8, None, &MemoryGuard::serve())
        }
        .expect("invariant: stop texte");
        assert_eq!(completion.content, "{", "streaming={streaming}");
        if streaming {
            assert_eq!(deltas, "{");
        }
        assert_eq!(completion.finish_reason, "stop");
        let usage = serde_json::to_value(completion.usage).expect("invariant: serializable usage");
        assert_eq!(usage["completion_tokens"], 1, "streaming={streaming}");
        assert_eq!(
            completion.timings.decode_tokens, 0,
            "decode continued after the stop (streaming={streaming})"
        );
    }
}

/// A sink whose turn is cancelled returns an error at the next delta: the
/// decode stops there instead of running to the end of the budget.
#[test]
fn cancelled_sink_stops_decode() {
    let run = |cancel: bool| {
        let mut loaded = tiny_loaded_model();
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "tiny", "messages": [{"role": "user", "content": "JSON"}],
            "temperature": 0, "stream": true
        }))
        .expect("invariant: valid test request");
        let turns = super::super::cancel::Turns::default();
        let token = turns.token();
        let mut deltas = 0;
        let result =
            loaded.complete_streaming(request, 8, None, &MemoryGuard::serve(), &mut |event| {
                if let CompletionStreamEvent::Delta(_) = event {
                    token.check()?;
                    deltas += 1;
                    if cancel {
                        turns.cancel();
                    }
                }
                Ok(())
            });
        (result.is_ok(), deltas)
    };
    let (complete, full) = run(false);
    assert!(
        complete && full > 1,
        "the control decode must emit several deltas: {full}"
    );
    assert_eq!(run(true), (false, 1));
}

#[test]
fn json_object_completion_is_parseable_with_tiny_model() {
    let mut loaded = tiny_loaded_model();
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "JSON"}],
        "max_tokens": 1,
        "response_format": {"type": "json_object"}
    }))
    .expect("invariant: valid test request");

    let completion = loaded
        .complete(request, 1, None, &MemoryGuard::serve())
        .expect("invariant: valid guided completion");

    serde_json::from_str::<serde_json::Value>(&completion.content)
        .expect("invariant: output JSON parseable");
    assert_eq!(completion.content, "{}");
    assert_eq!(completion.finish_reason, "stop");
}

#[test]
fn json_object_stops_before_whitespace_with_or_without_remaining_budget() {
    for streaming in [false, true] {
        for budget in [1, 256] {
            // Equal logits: without a terminal mask, the space (id 1) always beats
            // EOS (id 2) after the empty object (id 0).
            let mut loaded = tiny_loaded_model_with_vocab(r#"{"{}":0," ":1,"<eos>":2}"#, "{}");
            let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "tiny", "messages": [{"role": "user", "content": "JSON"}],
                "temperature": 0, "max_tokens": budget, "stream": streaming,
                "response_format": {"type": "json_object"}
            }))
            .expect("JSON request");
            let mut deltas = String::new();
            let completion = if streaming {
                loaded.complete_streaming(
                    request,
                    budget,
                    None,
                    &MemoryGuard::serve(),
                    &mut |event| {
                        if let CompletionStreamEvent::Delta(delta) = event {
                            deltas.push_str(delta);
                        }
                        Ok(())
                    },
                )
            } else {
                loaded.complete(request, budget, None, &MemoryGuard::serve())
            }
            .expect("closed object");
            assert_eq!(completion.content, "{}");
            assert_eq!(completion.finish_reason, "stop");
            assert_eq!(
                serde_json::to_value(completion.usage).expect("usage")["completion_tokens"],
                1
            );
            if streaming {
                assert_eq!(deltas, "{}");
            }
        }
    }
}

#[test]
fn json_object_streaming_too_short_emits_terminal_error() {
    let mut loaded = tiny_loaded_model_with_vocab(r#"{"{":0,"}":1,"<eos>":2}"#, "{");
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "JSON"}],
        "max_tokens": 1,
        "stream": true,
        "response_format": {"type": "json_object"}
    }))
    .expect("invariant: valid test request");
    let mut deltas = String::new();
    let mut terminal = None;

    let error = loaded
        .complete_streaming(request, 1, None, &MemoryGuard::serve(), &mut |event| {
            match event {
                CompletionStreamEvent::Delta(delta) => deltas.push_str(delta),
                CompletionStreamEvent::TerminalError(error) => {
                    terminal = Some((error.error_type, error.message.to_string()));
                }
                CompletionStreamEvent::Start(_) | CompletionStreamEvent::Logprob(_) => {}
            }
            Ok(())
        })
        .expect_err("invariant: unclosed root JSON rejected");

    assert!(matches!(error, ServeError::IncompleteJson(_)));
    assert_eq!(deltas, "{");
    assert_eq!(
        terminal,
        Some((
            "incomplete_json",
            "structured JSON output incomplete before the end of the max_tokens budget".to_string()
        ))
    );
}

#[test]
fn json_object_streaming_closed_object_finishes_without_terminal_error() {
    let mut loaded = tiny_loaded_model();
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "JSON"}],
        "max_tokens": 1,
        "stream": true,
        "response_format": {"type": "json_object"}
    }))
    .expect("invariant: valid test request");
    let mut saw_terminal_error = false;

    let completion = loaded
        .complete_streaming(request, 1, None, &MemoryGuard::serve(), &mut |event| {
            if let CompletionStreamEvent::TerminalError(_) = event {
                saw_terminal_error = true;
            }
            Ok(())
        })
        .expect("invariant: closed JSON object accepted");

    assert_eq!(completion.content, "{}");
    assert!(!saw_terminal_error);
}

#[test]
fn json_lines_streaming_multiple_objects_finishes_normally() {
    let mut loaded = tiny_loaded_model_with_vocab(r#"{"{}":0,"\n":1,"<eos>":2}"#, "{}");
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "NDJSON"}],
        "max_tokens": 5,
        "stream": true,
        "response_format": {"type": "json_lines"}
    }))
    .expect("invariant: valid test request");
    let mut deltas = String::new();
    let mut saw_terminal_error = false;

    let completion = loaded
        .complete_streaming(request, 5, None, &MemoryGuard::serve(), &mut |event| {
            match event {
                CompletionStreamEvent::Delta(delta) => deltas.push_str(delta),
                CompletionStreamEvent::TerminalError(_) => saw_terminal_error = true,
                CompletionStreamEvent::Start(_) | CompletionStreamEvent::Logprob(_) => {}
            }
            Ok(())
        })
        .expect("invariant: NDJSON finished on an object boundary");

    assert_eq!(deltas, completion.content);
    assert!(!saw_terminal_error);
    assert_eq!(completion.content.matches('\n').count(), 2);
    assert_eq!(completion.finish_reason, "length");
    for line in completion.content.split('\n') {
        let value: serde_json::Value =
            serde_json::from_str(line).expect("invariant: line NDJSON parseable");
        assert!(value.is_object());
    }
}

#[test]
fn json_lines_completion_returns_full_ndjson_content() {
    let mut loaded = tiny_loaded_model_with_vocab(r#"{"{}":0,"\n":1,"<eos>":2}"#, "{}");
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "NDJSON"}],
        "max_tokens": 5,
        "response_format": {"type": "json_lines"}
    }))
    .expect("invariant: valid test request");

    let completion = loaded
        .complete(request, 5, None, &MemoryGuard::serve())
        .expect("invariant: non-stream NDJSON finished on a boundary");

    assert_eq!(completion.content.matches('\n').count(), 2);
    assert_eq!(completion.finish_reason, "length");
    for line in completion.content.split('\n') {
        let value: serde_json::Value =
            serde_json::from_str(line).expect("invariant: line NDJSON parseable");
        assert!(value.is_object());
    }
}

#[test]
fn json_lines_streaming_too_short_emits_terminal_error() {
    let mut loaded = tiny_loaded_model_with_vocab(r#"{"{":0,"}":1,"<eos>":2}"#, "{");
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "NDJSON"}],
        "max_tokens": 1,
        "stream": true,
        "response_format": {"type": "json_lines"}
    }))
    .expect("invariant: valid test request");
    let mut deltas = String::new();
    let mut terminal = None;

    let error = loaded
        .complete_streaming(request, 1, None, &MemoryGuard::serve(), &mut |event| {
            match event {
                CompletionStreamEvent::Delta(delta) => deltas.push_str(delta),
                CompletionStreamEvent::TerminalError(error) => {
                    terminal = Some((error.error_type, error.message.to_string()));
                }
                CompletionStreamEvent::Start(_) | CompletionStreamEvent::Logprob(_) => {}
            }
            Ok(())
        })
        .expect_err("invariant: unclosed NDJSON object rejected");

    assert!(matches!(error, ServeError::IncompleteJson(_)));
    assert_eq!(deltas, "{");
    assert_eq!(
        terminal,
        Some((
            "incomplete_json",
            "structured JSON output incomplete before the end of the max_tokens budget".to_string()
        ))
    );
}

#[test]
fn json_lines_rejects_user_stop_sequences() {
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "NDJSON"}],
        "stop": "\n",
        "response_format": {"type": "json_lines"}
    }))
    .expect("invariant: valid test request");

    let error = stop_texts_for_response_format(&request, ResponseFormatMode::JsonLines)
        .expect_err("invariant: user stop rejected in json_lines");

    assert!(error.to_string().contains("json_lines"));
}

pub(super) fn tiny_loaded_model() -> LoadedModel {
    tiny_loaded_model_with_vocab(r#"{"{}":0,"<pad>":1,"<eos>":2}"#, "{}")
}

pub(super) fn tiny_loaded_model_with_vocab(vocab_json: &str, unk_token: &str) -> LoadedModel {
    let tmp = tempfile::tempdir().expect("invariant: tempdir");
    let model_dir = tmp.path().to_path_buf();
    let config_path = tmp.path().join("config.json");
    fs::write(
        &config_path,
        r#"{
          "model_type":"qwen3",
          "hidden_size":2,
          "num_hidden_layers":1,
          "num_attention_heads":1,
          "num_key_value_heads":1,
          "rms_norm_eps":1e-6,
          "rope_theta":10000.0,
          "vocab_size":3,
          "eos_token_id":2
        }"#,
    )
    .expect("invariant: test config written");
    let tokenizer_path = tmp.path().join("tokenizer.json");
    fs::write(
        tmp.path().join("chat_template.jinja"),
        "<|im_start|> enable_thinking last_query_index",
    )
    .expect("invariant: Qwen36 profile of the synthetic fixture");
    save_json_tokenizer(&tokenizer_path, vocab_json, unk_token);
    let catalog_path = tmp.path().join("empty.safetensors");
    write_empty_safetensors_header(&catalog_path);
    let tokenizer = RustTokenizer::from_file(&tokenizer_path).expect("invariant: tokenizer test");
    let assets = ModelAssets {
        model_dir,
        config: ModelConfig::from_file(&config_path).expect("invariant: config test"),
        tokenizer,
        shards: vec![catalog_path.clone()],
        catalog: WeightCatalog::from_shards(&[catalog_path]).expect("invariant: catalogue test"),
        mtp: MtpWeightsInfo::default(),
    };
    LoadedModel {
        id: "tiny".to_string(),
        metrics: Arc::default(),
        llm: std::sync::Arc::new(SharedLlm {
            assets,
            decoder: CausalDecoder::from_tensors(tiny_weights(), CausalDecoderConfig::default())
                .expect("invariant: valid tiny model"),
            preset: None,
            mtp_active: false,
        }),
        json_token_catalog: OnceLock::new(),
        schema_token_catalog: OnceLock::new(),
        prefix_cache: BlockAwarePrefixCache::new(1, 0),
    }
}

fn save_json_tokenizer(path: &Path, vocab_json: &str, unk_token: &str) {
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    use tokenizers::Tokenizer;

    let vocab_path = path.with_file_name("json-vocab.json");
    fs::write(&vocab_path, vocab_json).expect("invariant: test vocab written");
    let vocab = vocab_path
        .to_str()
        .expect("invariant: path vocab UTF-8")
        .to_string();
    let model = WordLevel::from_file(&vocab, unk_token.to_string())
        .expect("invariant: test WordLevel model");
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    tokenizer
        .save(path, true)
        .expect("invariant: test tokenizer written");
}

fn write_empty_safetensors_header(path: &Path) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&2_u64.to_le_bytes());
    bytes.extend_from_slice(b"{}");
    fs::write(path, bytes).expect("invariant: test safetensors written");
}

pub(super) fn tiny_weights() -> HashMap<String, Tensor> {
    let mut tensors = HashMap::new();
    tensors.insert(
        "embed_tokens.weight".to_string(),
        Tensor::from_vec(vec![3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
            .expect("invariant: embedding tiny"),
    );
    tensors.insert(
        "layers.0.input_layernorm.weight".to_string(),
        Tensor::from_vec(vec![2], vec![1.0, 1.0]).expect("invariant: norm tiny"),
    );
    tensors.insert(
        "norm.weight".to_string(),
        Tensor::from_vec(vec![2], vec![1.0, 1.0]).expect("invariant: norm finale tiny"),
    );
    for prefix in [
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.k_proj",
        "layers.0.self_attn.v_proj",
        "layers.0.self_attn.o_proj",
    ] {
        tensors.insert(
            format!("{prefix}.weight"),
            Tensor::from_vec(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0])
                .expect("invariant: tiny identity"),
        );
    }
    tensors.insert(
        "lm_head.weight".to_string(),
        Tensor::from_vec(vec![3, 2], vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .expect("invariant: lm head tiny"),
    );
    tensors
}
