//! Opt-in parity with the entry points used by `qwen4-greedy`.
#![cfg(gpu_metal)]

use saragossa::qwen4_generation::{FlashNextGenerator, DEFAULT_MTP_DEPTH};
use saragossa::qwen4_tokenizer::{ChatOptions, Qwen4ChatEncoder, Qwen4Tokenizer};
use saragossa::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use saragossa::{greedy_qwen4_ids, speculative_qwen4_ids, GenerationOptions};

#[test]
#[ignore = "real weights and Metal: SARAGOSSA_QWEN4EXP_DIR"]
fn chat_run_matches_qwen4_greedy_ar_and_mtp() -> Result<(), Box<dyn std::error::Error>> {
    let directory = std::path::PathBuf::from(std::env::var("SARAGOSSA_QWEN4EXP_DIR")?);
    let tokenizer = Qwen4Tokenizer::from_dir(&directory)?;
    let encoder = Qwen4ChatEncoder::new(&tokenizer);
    let chat = ChatOptions {
        add_generation_prompt: true,
        enable_thinking: Some(false),
        ..ChatOptions::default()
    };
    let mut messages = vec![serde_json::json!({
        "role": "user", "content": "Continue this sequence briefly: "
    })];
    let base = encoder.render_tokens(&messages, None, &chat)?.len();
    assert!(base < 128);
    // Qwen4's regex tokenizes digits individually; keep the complete chat
    // envelope and its assistant prefix instead of truncating encoded control tokens.
    messages[0]["content"] =
        format!("Continue this sequence briefly: {}", "1".repeat(128 - base)).into();
    let prompt: Vec<_> = encoder
        .render_tokens(&messages, None, &chat)?
        .into_iter()
        .map(|id| id as usize)
        .collect();
    assert_eq!(prompt.len(), 128);

    let count = 32;
    for depth in [0, DEFAULT_MTP_DEPTH] {
        let checkpoint = Qwen4ExpCheckpoint::open(&directory)?;
        let mut stop_token_ids = vec![usize::try_from(checkpoint.config.eos)?];
        for name in ["<|endoftext|>", "<|im_end|>", "<|endofprompt|>"] {
            if let Some(id) = tokenizer.token_to_id(name) {
                stop_token_ids.push(id as usize);
            }
        }
        let oracle = if depth == 0 {
            greedy_qwen4_ids(checkpoint, &prompt, count)?
        } else {
            speculative_qwen4_ids(checkpoint, &prompt, count, depth)?
        };
        let expected: Vec<_> = oracle
            .tokens
            .into_iter()
            .take_while(|id| !stop_token_ids.contains(id))
            .collect();
        // The oracle has dropped its session before allocating the adapter.
        let mut checkpoint = Qwen4ExpCheckpoint::open(&directory)?;
        if depth == 0 {
            checkpoint.config.mtp_layers = 0;
        }
        let mut generator = FlashNextGenerator::open(checkpoint, prompt.len() - 1 + count)?;
        let options = GenerationOptions {
            stop_token_ids,
            ..GenerationOptions::default()
        };
        let mut streamed = Vec::new();
        let cancelled = generator.generate(&prompt, count, &options, depth, |token| {
            streamed.push(token);
            streamed.len() < 3
        })?;
        assert_eq!(cancelled.tokens, expected[..expected.len().min(3)]);
        assert_eq!(streamed, cancelled.tokens);
        for _ in 0..2 {
            let mut streamed = Vec::new();
            let output = generator.generate(&prompt, count, &options, depth, |token| {
                streamed.push(token);
                true
            })?;
            assert_eq!(output.tokens, expected, "depth={depth}");
            assert_eq!(streamed, output.tokens, "depth={depth}");
        }
    }
    Ok(())
}
