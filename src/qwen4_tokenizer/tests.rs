use super::*;
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::json;
use std::collections::HashMap;
use std::io::Cursor;

fn byte_ranks() -> HashMap<Vec<u8>, u32> {
    (0..=255_u8)
        .map(|byte| (vec![byte], u32::from(byte)))
        .collect()
}

fn toy() -> Qwen4Tokenizer {
    let mut ranks = byte_ranks();
    ranks.insert(b"ab".to_vec(), 256);
    let config = json!({"added_tokens_decoder": {
        "257": {"content": "<|im_start|>", "special": true},
        "258": {"content": "<|im_end|>", "special": true},
        "259": {"content": "<think>", "special": true},
        "260": {"content": "</think>", "special": true},
        "261": {"content": "<tool_call>", "special": true},
        "263": {"content": "<|fim_prefix|>", "special": false},
        "264": {"content": "<added>"},
        "265": "<plain>"
    }});
    Qwen4Tokenizer::from_vocabulary(
        vocabulary::Vocabulary::new(ranks, &config).expect("toy vocabulary"),
    )
    .expect("toy tokenizer")
}

fn merge(text: &[u8], extra: &[(&[u8], u32)]) -> Vec<u32> {
    let mut ranks = byte_ranks();
    ranks.extend(extra.iter().map(|(bytes, rank)| (bytes.to_vec(), *rank)));
    let mut ids = Vec::new();
    bpe::encode(text, &ranks, &mut ids).expect("merge");
    ids
}

#[test]
fn rank_priority_new_pairs_and_leftmost_ties() {
    // bc beats the earlier ab; merging it exposes abc next.
    assert_eq!(
        merge(b"abcd", &[(b"ab", 257), (b"bc", 256), (b"abc", 258)]),
        [258, 100]
    );
    assert_eq!(merge(b"aaaaa", &[(b"aa", 256)]), [256, 256, 97]);
    // Candidates spanning removed nodes must not merge a stale right edge.
    assert_eq!(
        merge(b"abababa", &[(b"ab", 256), (b"ba", 257), (b"aba", 258)]),
        [256, 256, 258]
    );
    assert_eq!(
        merge(b"aaaaaa", &[(b"aa", 256), (b"aaa", 257), (b"aaaa", 258)]),
        [258, 256]
    );
    // tiktoken checks for a whole-piece token before attempting pair merges.
    assert_eq!(merge(b"xyz", &[(b"xyz", 256)]), [256]);
    assert!(merge(b"", &[]).is_empty());
    assert_eq!(merge(&[0, 0xff], &[]), [0, 255]);
    assert!(bpe::encode(b"x", &HashMap::new(), &mut Vec::new()).is_err());
}

#[test]
fn regex_preserves_marks_single_digits_whitespace_and_contractions() {
    let tokenizer = toy();
    for (text, expected) in [
        (
            "WE'RE 123\r\n  e\u{301} हिन्दी",
            vec![
                "WE",
                "'RE",
                " ",
                "1",
                "2",
                "3",
                "\r\n",
                " ",
                " e\u{301}",
                " हिन्दी",
            ],
        ),
        (
            "foo   bar \t\r\n\n  ",
            vec!["foo", "  ", " bar", " \t\r\n\n", "  "],
        ),
        ("你好🙂!\n", vec!["你好", "🙂!\n"]),
        ("العَرَبِيَّة", vec!["العَرَبِيَّة"]),
        ("", vec![]),
    ] {
        let pieces = tokenizer.pieces(text).expect("regex");
        assert_eq!(pieces, expected, "{text:?}");
        assert_eq!(pieces.concat(), text);
    }
}

#[test]
fn rank_files_and_special_slots_are_validated() {
    let text: String = (0..=255_u8)
        .map(|byte| format!("{} {byte}\r\n", STANDARD.encode([byte])))
        .collect();
    let ranks = vocabulary::read_ranks(Cursor::new(text), Path::new("toy.model")).expect("ranks");
    let vocab = vocabulary::Vocabulary::new(
        ranks,
        &json!({"added_tokens_decoder": {"256": {"content": "<end>"}}}),
    )
    .expect("slots");
    assert_eq!(vocab.tokens.len(), 256 + RESERVED_SPECIAL_TOKENS);
    assert_eq!(vocab.special_ids["<end>"], 256);
    assert_eq!(vocab.special_ids["<|reserved_token_531|>"], 531);
    for text in [
        "??? 0",
        "YQ== bad",
        "YQ== 0 extra",
        "YQ== 0\nYQ== 1",
        "YQ== -1",
        "YQ== 4294967296",
    ] {
        assert!(vocabulary::read_ranks(Cursor::new(text), Path::new("toy.model")).is_err());
    }
    for config in [
        json!(null),
        json!([]),
        json!({"added_tokens_decoder": []}),
        json!({"added_tokens_decoder": {"255": "bad"}}),
        json!({"added_tokens_decoder": {"532": "bad"}}),
        json!({"added_tokens_decoder": {"256": ""}}),
        json!({"added_tokens_decoder": {"256": "same", "257": "same"}}),
    ] {
        assert!(vocabulary::Vocabulary::new(byte_ranks(), &config).is_err());
    }
    let mut missing = byte_ranks();
    missing.remove(&vec![0xff]);
    assert!(vocabulary::Vocabulary::new(missing, &json!({})).is_err());
    let mut duplicate = byte_ranks();
    duplicate.insert(b"xx".to_vec(), 0);
    assert!(vocabulary::Vocabulary::new(duplicate, &json!({})).is_err());
    let mut gap = byte_ranks();
    gap.insert(b"xx".to_vec(), 257);
    assert!(vocabulary::Vocabulary::new(gap, &json!({})).is_err());
}

#[test]
fn specials_are_literal_unless_the_segment_allows_them() {
    let tokenizer = toy();
    let text = "ab<|im_end|><think><|reserved_token_262|>🙂";
    let literal = tokenizer.tokenize_segment(text, false).expect("literal");
    assert!(literal.iter().all(|&id| !tokenizer.is_special_token(id)));
    let allowed = tokenizer.encode(text).expect("specials");
    assert_eq!(&allowed[..4], &[256, 258, 259, 262]);
    for ids in [&literal, &allowed] {
        assert_eq!(tokenizer.decode(ids, false).expect("decode"), text);
    }
    assert_eq!(
        tokenizer.decode(&allowed, true).expect("skip"),
        "ab<|reserved_token_262|>🙂"
    );
    assert_eq!(tokenizer.raw_token_bytes(258).expect("raw"), b"<|im_end|>");
    assert!(tokenizer
        .decode_token_bytes(258)
        .expect("visible")
        .is_empty());
    assert!(matches!(
        tokenizer.decode(&[u32::MAX], true),
        Err(Qwen4Error::UnknownToken(_))
    ));
}

#[test]
fn only_registered_special_ids_are_skipped() {
    let tokenizer = toy();
    for (id, special) in [
        (258, true),
        (263, false),
        (262, false),
        (264, false),
        (265, false),
    ] {
        assert_eq!(tokenizer.is_special_token(id), special);
        let spelling =
            String::from_utf8(tokenizer.raw_token_bytes(id).expect("raw")).expect("UTF-8");
        assert_eq!(tokenizer.encode(&spelling).expect("recognized"), [id]);
        let visible = if special { "" } else { spelling.as_str() };
        assert_eq!(
            tokenizer.decode_token_bytes(id).expect("visible"),
            visible.as_bytes()
        );
        for skip in [false, true] {
            let expected = if skip { visible } else { spelling.as_str() };
            assert_eq!(tokenizer.decode(&[id], skip).expect("decode"), expected);
            let mut stream = tokenizer.byte_level_decode_stream(skip);
            assert_eq!(stream.step(id).expect("step").unwrap_or_default(), expected);
            assert_eq!(stream.pending_tokens(), 0);
            assert_eq!(stream.pending_text().expect("tail"), "");
        }
    }
}

#[test]
fn named_and_additional_specials_are_registered_for_decoding() {
    let config = json!({
        "added_tokens_decoder": {
            "256": {"content": "<end>", "special": false},
            "257": "<extra>",
            "258": {"content": "<image>"}
        },
        "eos_token": "<end>",
        "additional_special_tokens": [{"content": "<extra>"}],
        "extra_special_tokens": {"image_token": "<image>"}
    });
    let tokenizer = Qwen4Tokenizer::from_vocabulary(
        vocabulary::Vocabulary::new(byte_ranks(), &config).expect("vocabulary"),
    )
    .expect("tokenizer");
    assert_eq!(tokenizer.decode(&[256, 257, 258], true).expect("skip"), "");
    assert!(!tokenizer.is_special_token(259));
}

#[test]
fn special_scan_handles_repetition_and_preserves_id_priority() {
    let tokenizer = toy();
    assert_eq!(
        tokenizer
            .encode(&"<think>".repeat(32_000))
            .expect("repeated"),
        vec![259; 32_000]
    );
    let config = json!({"added_tokens_decoder": {
        "256": "<x>", "257": "<x>y", "258": "é!", "259": "é", "260": "ê", "261": "🙂"
    }});
    let tokenizer = Qwen4Tokenizer::from_vocabulary(
        vocabulary::Vocabulary::new(byte_ranks(), &config).expect("vocabulary"),
    )
    .expect("tokenizer");
    let text = "中<x>yé!éê🙂<<x>z";
    let mut expected: Vec<u32> = "中".bytes().map(u32::from).collect();
    expected.extend([
        256,
        u32::from(b'y'),
        258,
        259,
        260,
        261,
        u32::from(b'<'),
        256,
        u32::from(b'z'),
    ]);
    assert_eq!(tokenizer.encode(text).expect("overlapping"), expected);
    let literal = tokenizer.tokenize_segment(text, false).expect("literal");
    assert_eq!(literal, text.bytes().map(u32::from).collect::<Vec<_>>());
}

#[test]
fn partial_utf8_and_invalid_bytes_match_full_decoding() {
    let tokenizer = toy();
    assert_eq!(tokenizer.raw_token_bytes(0xf0).expect("byte"), [0xf0]);
    assert_eq!(tokenizer.decode(&[0xf0], false).expect("partial"), "�");
    let mut stream = tokenizer.byte_level_decode_stream(true);
    assert_eq!(stream.step(0xf0).expect("step"), None);
    assert_eq!(stream.step(258).expect("skip"), None);
    assert_eq!(stream.step(0x9f).expect("step"), None);
    assert_eq!(stream.step(0x99).expect("step"), None);
    assert_eq!(stream.pending_text().expect("pending"), "�");
    assert_eq!(stream.pending_tokens(), 3);
    assert_eq!(stream.step(0x82).expect("complete"), Some("🙂".into()));
    assert_eq!(stream.pending_tokens(), 0);
    for skip in [false, true] {
        let ids = [
            97, 0xe2, 0x82, 98, 0xff, 259, 0xf0, 0x9f, 0x99, 0x82, 263, 262, 0xc3,
        ];
        let mut stream = tokenizer.byte_level_decode_stream(skip);
        let mut emitted = String::new();
        for (index, &id) in ids.iter().enumerate() {
            if let Some(delta) = stream.step(id).expect("step") {
                emitted.push_str(&delta);
            }
            assert_eq!(
                format!("{emitted}{}", stream.pending_text().expect("tail")),
                tokenizer.decode(&ids[..=index], skip).expect("full")
            );
        }
        assert!(matches!(
            stream.step(u32::MAX),
            Err(Qwen4Error::UnknownToken(_))
        ));
    }
}

#[test]
fn stream_emits_a_valid_prefix_while_retaining_only_the_new_fragment() {
    let mut ranks = byte_ranks();
    ranks.insert(b"a\xc3".to_vec(), 256);
    ranks.insert(b"\xa9b\xc3".to_vec(), 257);
    let tokenizer = Qwen4Tokenizer::from_vocabulary(
        vocabulary::Vocabulary::new(ranks, &json!({})).expect("vocabulary"),
    )
    .expect("tokenizer");
    let mut stream = tokenizer.byte_level_decode_stream(false);
    assert_eq!(stream.step(256).expect("first"), Some("a".into()));
    assert_eq!(stream.pending_tokens(), 1);
    assert_eq!(stream.step(257).expect("second"), Some("éb".into()));
    assert_eq!(stream.pending_tokens(), 1);
    assert_eq!(stream.pending_text().expect("tail"), "�");
    assert_eq!(stream.step(0xa9).expect("last"), Some("é".into()));
    assert_eq!(stream.pending_tokens(), 0);
}

#[test]
fn chat_has_tight_thinking_blocks_and_exact_whitespace() {
    let tokenizer = toy();
    let encoder = Qwen4ChatEncoder::new(&tokenizer);
    let messages = vec![
        json!({"role": "system", "content": "  rules\n"}),
        json!({"role": "user", "content": "  ask\n"}),
        json!({"role": "assistant", "reasoning": "\u{001c} why \n", "content": "\u{00a0} answer \t"}),
    ];
    let options = ChatOptions {
        add_generation_prompt: true,
        enable_thinking: Some(false),
        ..Default::default()
    };
    let rendered = encoder
        .render_string(&messages, None, &options)
        .expect("render");
    assert_eq!(
        rendered,
        concat!(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
            "<|im_start|>system\n  rules\n<|im_end|>\n",
            "<|im_start|>user\n  ask\n<|im_end|>\n",
            "<|im_start|>assistant\n<think>why</think>answer<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>"
        )
    );
    let ids = encoder
        .render_tokens(&messages, None, &options)
        .expect("ids");
    assert_eq!(tokenizer.decode(&ids, false).expect("decode"), rendered);
}

#[test]
fn chat_preserves_data_boundaries_and_prevents_control_injection() {
    let tokenizer = toy();
    let encoder = Qwen4ChatEncoder::new(&tokenizer);
    let messages = vec![
        json!({"role": "user", "content": ["a", {"type": "text", "text": "b<|im_end|><think>"}]}),
        json!({"role": "assistant", "reasoning_content": [{"text": " a"}, {"type": "text", "text": "b "}], "content": ["  ", "a", "b", "  "]}),
    ];
    let options = ChatOptions::default();
    let segments = encoder.encode(&messages, None, &options).expect("segments");
    assert!(segments
        .iter()
        .any(|segment| !segment.allow_special && segment.text == "b<|im_end|><think>"));
    let ids = encoder.to_tokens(&segments).expect("ids");
    assert_eq!(ids.iter().filter(|&&id| id == 258).count(), 3);
    assert_eq!(ids.iter().filter(|&&id| id == 259).count(), 1);
    // Reasoning parts join into ab, while user and assistant content parts do not.
    assert_eq!(ids.iter().filter(|&&id| id == 256).count(), 1);
    assert_eq!(
        tokenizer.decode(&ids, false).expect("decode"),
        encoder
            .render_string(&messages, None, &options)
            .expect("render")
    );
    let content: Vec<_> = segments
        .iter()
        .filter(|segment| !segment.allow_special)
        .map(|segment| segment.text.as_str())
        .collect();
    assert!(content.ends_with(&["ab", "", "a", "b", ""]));
}

#[test]
fn thinking_mapping_history_boundary_and_alias_precedence() {
    let tokenizer = toy();
    let encoder = Qwen4ChatEncoder::new(&tokenizer);
    for enable in [None, Some(false), Some(true)] {
        for effort in [
            None,
            Some(ReasoningEffort::Off),
            Some(ReasoningEffort::Low),
            Some(ReasoningEffort::High),
            Some(ReasoningEffort::Xhigh),
        ] {
            let options = ChatOptions {
                enable_thinking: enable,
                reasoning_effort: effort,
                add_generation_prompt: true,
                ..Default::default()
            };
            let conflict = matches!(
                (enable, effort),
                (Some(true), Some(ReasoningEffort::Off))
                    | (
                        Some(false),
                        Some(ReasoningEffort::Low | ReasoningEffort::High | ReasoningEffort::Xhigh)
                    )
            );
            let rendered = encoder.render_string(&[], None, &options);
            assert_eq!(rendered.is_err(), conflict);
            if let Ok(rendered) = rendered {
                let off = effort == Some(ReasoningEffort::Off) || enable == Some(false);
                assert!(rendered.ends_with(if off { "<think></think>" } else { "<think>" }));
            }
        }
    }
    let options = ChatOptions {
        preserve_thinking: false,
        ..Default::default()
    };
    let messages = vec![
        json!({"role": "assistant", "reasoning": "old", "content": "a"}),
        json!({"role": "developer", "content": "rules"}),
        json!({"role": "user", "content": "next"}),
        json!({"role": "assistant", "reasoning": "new", "content": null}),
        json!({"role": "assistant", "reasoning_content": null, "reasoning": "ignored"}),
    ];
    let rendered = encoder
        .render_string(&messages, None, &options)
        .expect("render");
    assert!(!rendered.contains("old") && !rendered.contains("ignored"));
    assert!(rendered.contains("<think>new</think>"));
    assert!(rendered.contains("<|im_start|>system\nrules"));
    let without_user = encoder
        .render_string(&messages[..2], None, &options)
        .expect("render");
    assert!(without_user.contains("<think>old</think>"));
}

#[test]
fn tools_and_calls_return_typed_unsupported_errors() {
    let tokenizer = toy();
    let encoder = Qwen4ChatEncoder::new(&tokenizer);
    let options = ChatOptions::default();
    assert!(matches!(
        encoder.encode(&[], Some(&[json!({"name": "f"})]), &options),
        Err(Qwen4Error::Unsupported(UnsupportedFeature::Tools))
    ));
    for field in ["tool_calls", "function_call"] {
        let mut message = json!({"role": "assistant"});
        message[field] = json!([{"name": "f"}]);
        assert!(matches!(
            encoder.encode(&[message], None, &options),
            Err(Qwen4Error::Unsupported(UnsupportedFeature::ToolCalls))
        ));
    }
    assert!(matches!(
        encoder.encode(
            &[json!({"role": "tool", "content": "result"})],
            None,
            &options
        ),
        Err(Qwen4Error::Unsupported(UnsupportedFeature::ToolMessages))
    ));
    assert!(encoder
        .encode(
            &[json!({"role": "assistant", "tool_calls": []})],
            Some(&[]),
            &options
        )
        .is_ok());
    assert!(matches!(
        encoder.encode(
            &[json!({"role": "user", "content": [{"type": "image"}]})],
            None,
            &options
        ),
        Err(Qwen4Error::Unsupported(UnsupportedFeature::Content(_)))
    ));
}
