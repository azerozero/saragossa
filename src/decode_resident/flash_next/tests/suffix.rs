//! Greedy oracles and paired decode measurements. Each real-weight pair
//! shares one warm target. The trunk-only pair never loads an MTP head.

mod synthetic;

use super::super::session::FlashNextSession;
use super::super::speculative::{generate_speculative, CycleTiming, SpecOptions};
use super::DiagResult;
use crate::qwen4_generation::{GenerationMode, DEFAULT_MTP_DEPTH};
use crate::qwen4_tokenizer::{ChatOptions, Qwen4ChatEncoder, Qwen4Tokenizer};
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::{runtime_flags, Result};
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};

const COUNT: usize = 128;

fn prompt(
    tokenizer: &Qwen4Tokenizer,
    case: &str,
    len: usize,
) -> crate::qwen4_tokenizer::Result<Vec<usize>> {
    let rewrite;
    let (task, source) = match (case, len) {
        ("code-edit-repeat", 4096) => {
            // NOTE: Keep the complete Dijkstra example and edit instruction at
            // the end. Only the unrelated context may be truncated.
            let context = include_str!("../../../../tests/fixtures/rowsexact/code4k-2.txt");
            let file = include_str!("../../../../tests/fixtures/rowsexact/code4k-1.txt")
                .split("\n//! ```")
                .nth(1)
                .expect("invariant: fenced Rust example")
                .replace("\n//! ", "\n")
                .replace("\n//!", "\n");
            rewrite = format!(
                "\n\nFile: path.rs\n```rust{file}\n```\n\nRewrite path.rs in full. Rename State to PathState everywhere. Copy every other byte exactly, including whitespace and comments. Return only the file, starting with the first use statement, without fences."
            );
            (rewrite.as_str(), context)
        }
        ("code-edit", _) | ("code-edit-neutral", 4096) => (
            "Change only the request ID to 42. Copy every other line of this Rust file exactly, including comments and whitespace. Return the edited file without fences.\n\n",
            concat!(
                include_str!("../../../../tests/fixtures/rowsexact/code4k-1.txt"),
                include_str!("../../../../tests/fixtures/rowsexact/code4k-2.txt")
            ),
        ),
        ("prose", _) => (
            "Write an original scene of at least 250 words from the point of view of a minor character. Use the passage as background and avoid quoting it.\n\n",
            include_str!("../../../../tests/fixtures/goldens/kld/corpus.txt"),
        ),
        _ => return Err(crate::qwen4_tokenizer::Qwen4Error::InvalidData("expected code-edit, prose or a 4096-token code-edit-repeat or code-edit-neutral".into())),
    };
    let content = if case == "code-edit-repeat" {
        [source, task]
    } else {
        [task, source]
    };
    let encoder = Qwen4ChatEncoder::new(tokenizer);
    let segments = encoder.encode(
        &[serde_json::json!({"role": "user", "content": content})],
        None,
        &ChatOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..ChatOptions::default()
        },
    )?;
    // Truncate only the source. Keep all control tokens and the task intact.
    let at = segments
        .iter()
        .position(|s| s.text == source)
        .expect("invariant: separate source segment");
    let mut ids = encoder.to_tokens(&segments[..at])?;
    let end = encoder.to_tokens(&segments[at + 1..])?;
    let body = encoder.to_tokens(&segments[at..=at])?;
    ids.extend_from_slice(&body[..len - ids.len() - end.len()]);
    if case == "code-edit-neutral" {
        // Change just the competing instruction at the 4k truncation point.
        let tail = ids.last_chunk_mut::<5>().expect("invariant: 4k prompt");
        assert_eq!(
            tokenizer.decode(tail, false)?,
            " Write a detailed technical review"
        );
        tail.copy_from_slice(&tokenizer.tokenize_segment(" This file contains examples.", false)?);
    }
    ids.extend(end);
    assert_eq!(ids.len(), len);
    Ok(ids.into_iter().map(|id| id as usize).collect())
}

pub(super) struct Measurement {
    pub(super) tokens: Vec<usize>,
    pub(super) decode: Duration,
    pub(super) cycles: usize,
    pub(super) accepted: usize,
    suffix_cycles: usize,
    suffix_accepted: usize,
    pub(super) timings: Vec<CycleTiming>,
}

/// Group after decode so formatting and aggregation stay outside the timer.
fn report_cycles(
    timings: &[CycleTiming],
    mode: &GenerationMode,
    case: &str,
    len: usize,
    index: usize,
) {
    let mut groups = std::collections::BTreeMap::<_, Vec<_>>::new();
    for cycle in timings {
        let source = if cycle.suffix {
            "suffix"
        } else if mode.mtp_depth() > 0 {
            "mtp"
        } else {
            "ar"
        };
        groups
            .entry((source, cycle.depth, cycle.accepted))
            .or_default()
            .push(cycle);
    }
    for ((source, depth, accepted), cycles) in groups {
        let mean_us = |phase: fn(&CycleTiming) -> Duration| {
            cycles
                .iter()
                .map(|c| phase(c))
                .sum::<Duration>()
                .as_secs_f64()
                * 1e6
                / cycles.len() as f64
        };
        println!(
            "qwen4_suffix_cycles case={case} rows={len} index={index} mode={} source={source} depth={depth} accepted={accepted} calls={} draft_us={:.3} verify_us={:.3} accept_us={:.3} rebuild_us={:.3} extend_us={:.3}",
            mode.decode_path(), cycles.len(), mean_us(|c| c.draft), mean_us(|c| c.verify),
            mean_us(|c| c.accept), mean_us(|c| c.rebuild), mean_us(|c| c.extend),
        );
    }
}

pub(super) fn measure(
    session: &mut FlashNextSession,
    prompt: &[usize],
    mode: &GenerationMode,
) -> Result<Measurement> {
    if *mode == GenerationMode::Greedy {
        // Same prefill and solo steps as greedy_qwen4_ids. Avoid the AR
        // residual oracle's per-layer readbacks in a throughput comparison.
        session.begin_prompt(false)?;
        session.prefill(&prompt[..prompt.len() - 1])?;
        let mut tokens = Vec::with_capacity(COUNT);
        let mut input = prompt[prompt.len() - 1];
        let start = Instant::now();
        for _ in 0..COUNT {
            input = session.greedy_step(input, false, false)?.argmax as usize;
            tokens.push(input);
        }
        return Ok(Measurement {
            tokens,
            decode: start.elapsed(),
            cycles: COUNT - 1,
            accepted: 0,
            suffix_cycles: 0,
            suffix_accepted: 0,
            timings: Vec::new(),
        });
    }
    let run = generate_speculative(
        session,
        prompt,
        COUNT,
        mode.mtp_depth(),
        &[],
        &SpecOptions::for_mode(mode)?,
    )?;
    let suffix = run.cycles.iter().filter(|cycle| cycle.suffix);
    let accepted = run.accepted.iter().sum::<usize>();
    assert_eq!(run.cycles.len() + accepted, COUNT - 1);
    Ok(Measurement {
        tokens: run.tokens,
        decode: run.decode,
        cycles: run.cycles.len(),
        accepted,
        suffix_cycles: suffix.clone().count(),
        suffix_accepted: suffix.map(|cycle| cycle.accepted).sum(),
        timings: run.cycles,
    })
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, optional paired ABBA timings"]
fn qwen4_suffix_greedy_identity_and_abba() -> DiagResult {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing SARAGOSSA_QWEN4EXP_DIR")?;
    let case =
        runtime_flags::env_var("SARAGOSSA_QWEN4_SUFFIX_CASE").unwrap_or_else(|| "code-edit".into());
    let len = runtime_flags::env_var("SARAGOSSA_QWEN4_SUFFIX_ROWS")
        .unwrap_or_else(|| "512".into())
        .parse()?;
    assert!(matches!(len, 512 | 4096));
    let abba = runtime_flags::env_flag("SARAGOSSA_QWEN4_SUFFIX_ABBA", false);
    let prompt = prompt(&Qwen4Tokenizer::from_dir(&dir)?, &case, len)?;
    let capacity = len + COUNT - 1;
    let mut reference = None;
    let mut trunk = None;
    let depth = DEFAULT_MTP_DEPTH;
    for [a, b] in [
        [GenerationMode::Greedy, GenerationMode::Suffix],
        [
            GenerationMode::Speculative { depth },
            GenerationMode::Hybrid { depth },
        ],
    ] {
        let mut checkpoint = Qwen4ExpCheckpoint::open(&dir)?;
        if a.mtp_depth() == 0 {
            checkpoint.config.mtp_layers = 0;
        }
        let _prefetch = checkpoint.prefetch_ngrams();
        let mut session = FlashNextSession::open(
            checkpoint,
            capacity,
            Some(crate::memory_guard::process_memory_guard()),
        )?;
        assert_eq!(session.mtp_rows().is_some(), a.mtp_depth() > 0);
        let mut history = None;
        let blocks = if abba { 3 } else { 0 };
        let order = [&a, &b]
            .into_iter()
            .chain((0..blocks).flat_map(|_| [&a, &b, &b, &a]));
        for (index, mode) in order.enumerate() {
            let run = measure(&mut session, &prompt, mode)?;
            let name = mode.decode_path();
            assert_eq!(run.tokens.len(), COUNT);
            assert_eq!(
                &run.tokens,
                reference.get_or_insert_with(|| run.tokens.clone()),
                "{name} vs AR"
            );
            assert_eq!(session.position(), capacity);
            if index < 2 {
                let state = session.state_digest()?;
                let bits = Sha256::digest(bytemuck::cast_slice(&state.bits));
                let digest = (bits, state.context);
                assert_eq!(
                    &digest,
                    trunk.get_or_insert_with(|| digest.clone()),
                    "{name} trunk vs AR"
                );
                if mode.mtp_depth() > 0 {
                    assert_eq!(session.mtp_rows(), Some(capacity - 1));
                    let bits = Sha256::digest(bytemuck::cast_slice(&session.mtp_state_digest()?));
                    assert_eq!(&bits, history.get_or_insert(bits), "hybrid vs MTP history");
                }
            }
            if matches!(case.as_str(), "code-edit" | "code-edit-repeat") && index == 1 {
                assert!(
                    run.suffix_accepted > 0,
                    "{name} never accepted a suffix draft"
                );
            }
            let phase = if index < 2 { "identity" } else { "abba" };
            let block = (index + 2) / 4;
            let accepted = run.accepted as f64 / run.cycles as f64;
            let speed = COUNT as f64 / run.decode.as_secs_f64();
            println!(
                "qwen4_suffix case={case} rows={len} phase={phase} block={block} index={index} mode={name} tokens={COUNT} tok_s={speed:.3} cycles={} accepted_per_cycle={accepted:.3} tokens_per_cycle={:.3} suffix_cycles={} suffix_accepted={} identity=ok",
                run.cycles, 1.0 + accepted, run.suffix_cycles, run.suffix_accepted,
            );
            report_cycles(&run.timings, mode, &case, len, index);
        }
    }
    Ok(())
}
