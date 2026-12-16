//! Generate fixtures with tools/qwen4_tokenizer_goldens.py before opting in.
//! Requires only tokenizer sidecars through SARAGOSSA_QWEN4EXP_DIR, never weights.

use saragossa::qwen4_tokenizer::{
    ChatOptions, EncodeSegment, Qwen4ChatEncoder, Qwen4Tokenizer, PAT_STR,
};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Deserialize)]
struct Goldens {
    format: u32,
    pat_str: String,
    vocab_size: usize,
    source_sha256: BTreeMap<String, String>,
    texts: Vec<TextGolden>,
    chats: Vec<ChatGolden>,
    decodes: Vec<DecodeGolden>,
}

#[derive(Deserialize)]
struct TextGolden {
    text: String,
    allow_special: bool,
    ids: Vec<u32>,
}

#[derive(Deserialize)]
struct DecodeGolden {
    ids: Vec<u32>,
    skip_special_tokens: bool,
    text: String,
}

#[derive(Deserialize)]
struct ChatGolden {
    name: String,
    messages: Vec<Value>,
    options: ChatOptions,
    rendered: String,
    ids: Vec<u32>,
    segments: Vec<EncodeSegment>,
}

fn assert_stream(tokenizer: &Qwen4Tokenizer, ids: &[u32], skip: bool, expected: &str) {
    let mut stream = tokenizer.byte_level_decode_stream(skip);
    let mut text = String::new();
    for (index, &id) in ids.iter().enumerate() {
        if let Some(delta) = stream.step(id).expect("stream token") {
            text.push_str(&delta);
        }
        assert_eq!(
            format!("{text}{}", stream.pending_text().expect("tail")),
            tokenizer
                .decode(&ids[..=index], skip)
                .expect("prefix decode")
        );
    }
    text.push_str(&stream.pending_text().expect("flush"));
    assert_eq!(text, expected);
}

#[test]
#[ignore = "generate tests/data/qwen4_tokenizer_goldens.json and set SARAGOSSA_QWEN4EXP_DIR"]
fn qwen4_matches_python_tiktoken_and_segmented_chat() {
    let directory = PathBuf::from(
        std::env::var_os("SARAGOSSA_QWEN4EXP_DIR").expect("set SARAGOSSA_QWEN4EXP_DIR"),
    );
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/qwen4_tokenizer_goldens.json");
    let data = std::fs::read(fixture)
        .expect("run tools/qwen4_tokenizer_goldens.py before this ignored test");
    let goldens: Goldens = serde_json::from_slice(&data).expect("golden JSON");
    assert_eq!(goldens.format, 2);
    assert_eq!(goldens.pat_str, PAT_STR);
    for name in [
        "tiktoken.model",
        "tokenizer_config.json",
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
    ] {
        let bytes = std::fs::read(directory.join(name)).expect("oracle sidecar");
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            goldens.source_sha256.get(name),
            Some(&digest),
            "stale fixture: {name}"
        );
    }
    let tokenizer = Qwen4Tokenizer::from_dir(directory).expect("Qwen4 tokenizer");
    assert_eq!(tokenizer.vocab_size(), goldens.vocab_size);
    assert_eq!(goldens.texts.len(), 32);
    assert_eq!(goldens.chats.len(), 6);
    assert_eq!(goldens.decodes.len(), 12);
    for case in goldens.decodes {
        assert_eq!(
            tokenizer
                .decode(&case.ids, case.skip_special_tokens)
                .expect("decode"),
            case.text,
            "ids={:?}, skip_special_tokens={}",
            case.ids,
            case.skip_special_tokens
        );
        assert_stream(&tokenizer, &case.ids, case.skip_special_tokens, &case.text);
    }
    for case in goldens.texts {
        let ids = tokenizer
            .tokenize_segment(&case.text, case.allow_special)
            .expect("encode");
        assert_eq!(
            ids, case.ids,
            "text={:?}, allow_special={}",
            case.text, case.allow_special
        );
        assert_eq!(tokenizer.decode(&ids, false).expect("decode"), case.text);
        assert_stream(&tokenizer, &ids, false, &case.text);
    }
    let encoder = Qwen4ChatEncoder::new(&tokenizer);
    for case in goldens.chats {
        let segments = encoder
            .encode(&case.messages, None, &case.options)
            .expect("segments");
        assert_eq!(segments, case.segments, "segments: {}", case.name);
        let ids = encoder
            .render_tokens(&case.messages, None, &case.options)
            .expect("chat ids");
        assert_eq!(ids, case.ids, "chat: {}", case.name);
        assert_eq!(
            encoder
                .render_string(&case.messages, None, &case.options)
                .expect("render"),
            case.rendered
        );
        assert_eq!(
            tokenizer.decode(&ids, false).expect("decode"),
            case.rendered
        );
        assert_stream(&tokenizer, &ids, false, &case.rendered);
    }
}
