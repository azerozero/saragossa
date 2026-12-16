use super::*;
use crate::qwen4_tokenizer::{ChatOptions, Qwen4ChatEncoder, Qwen4Tokenizer};

fn directories() -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let target = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or_else(|| InferError::Config("SARAGOSSA_QWEN4EXP_DIR is required".into()))?;
    let draft = crate::runtime_flags::qwen4_dflash_dir()
        .ok_or_else(|| InferError::Config("SARAGOSSA_QWEN4_DFLASH_DIR is required".into()))?;
    Ok((target, draft))
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DFLASH_DIR"]
fn flash_next_dflash_greedy_matches_ar_64_tokens() -> Result<()> {
    let (directory, draft_dir) = directories()?;
    let tokenizer = Qwen4Tokenizer::from_dir(&directory)
        .map_err(|error| InferError::Config(error.to_string()))?;
    let encoder = Qwen4ChatEncoder::new(&tokenizer);
    let options = ChatOptions {
        add_generation_prompt: true,
        enable_thinking: Some(true),
        ..ChatOptions::default()
    };
    let prompts: Vec<_> = [
        ("math", "Solve 3x + 7 = 28 and explain each step."),
        (
            "code",
            "Write a Rust function that returns the nth Fibonacci number.",
        ),
        ("prose", "Describe a quiet morning in a small seaside town."),
    ]
    .into_iter()
    .map(|(name, text)| {
        let ids = encoder
            .render_tokens(
                &[serde_json::json!({"role": "user", "content": text})],
                None,
                &options,
            )
            .map_err(|error| InferError::Config(error.to_string()))?;
        Ok((
            name,
            ids.into_iter().map(|id| id as usize).collect::<Vec<_>>(),
        ))
    })
    .collect::<Result<_>>()?;
    let mut checkpoint = Qwen4ExpCheckpoint::open(&directory)?;
    let draft = load_draft(&checkpoint, &draft_dir)?;
    checkpoint.config.mtp_layers = 0;
    let capacity = prompts
        .iter()
        .map(|(_, ids)| ids.len() + 63)
        .max()
        .unwrap_or(1);
    let mut session = FlashNextSession::open(checkpoint, capacity, None)?;
    for (name, prompt) in prompts {
        // The AR oracle uses the same sequential replay and single-token kernels.
        let ar = super::super::speculative::generate_ar(&mut session, &prompt, 64, &[])?;
        let (run, stats) = generate(&mut session, &draft, &prompt, 64)?;
        eprintln!(
            "dflash prompt={name} tokens={} cycles={} proposed={} accepted={} acceptance_length={:.3}",
            run.tokens.len(), stats.cycles, stats.proposed, stats.accepted, stats.acceptance_length()
        );
        assert_eq!(run.tokens.len(), 64, "{name}");
        assert_eq!(run.tokens, ar.tokens, "{name}: DFlash vs AR");
        assert_eq!(
            session.position(),
            prompt.len() + 63,
            "{name}: committed inputs"
        );
        assert_eq!(
            stats.cycles + stats.accepted,
            63,
            "{name}: cycle accounting"
        );
        assert!(stats.accepted <= stats.proposed);
        assert!((1.0..=8.0).contains(&stats.acceptance_length()));
        // Zero budget, the initial prediction alone, and a cycle with no proposal slots.
        for count in 0..=2 {
            let (tail, counters) = generate(&mut session, &draft, &prompt, count)?;
            assert_eq!(tail.tokens, ar.tokens[..count], "{name}: budget {count}");
            assert_eq!(counters.cycles, count.saturating_sub(1));
            assert_eq!((counters.proposed, counters.accepted), (0, 0));
        }
    }
    Ok(())
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DFLASH_DIR"]
fn flash_next_dflash_taps_match_cpu_hc_inputs() -> Result<()> {
    let (directory, draft_dir) = directories()?;
    let mut checkpoint = Qwen4ExpCheckpoint::open(&directory)?;
    let c = checkpoint.config.clone();
    let info = load_dflash_draft_for_target(
        DFlashTarget {
            hidden_size: c.hidden,
            num_hidden_layers: c.layer_kinds.len(),
            vocab_size: c.vocab,
        },
        &draft_dir,
    )?;
    assert_eq!(info.target_layer_ids, TARGET_TAPS);
    assert_eq!(c.hidden, 2048);
    let layers =
        crate::qwen4_exp::dflash_capture_layers(&info.target_layer_ids, c.layer_kinds.len())?;
    let reference = Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(&directory)?);
    let ids = [1, 2];
    checkpoint.config.mtp_layers = 0;
    let mut session = FlashNextSession::open(checkpoint, ids.len(), None)?;
    session.enable_dflash_taps(&info.target_layer_ids)?;
    let steps = ids
        .iter()
        .map(|&id| session.step(id, false, true))
        .collect::<Result<Vec<_>>>()?;
    for (slot, &layer) in layers.iter().enumerate() {
        // Feed the CPU layer the GPU residuals to isolate HC capture semantics
        // from cumulative expert-routing and recurrent floating-point drift.
        let mut input = Vec::new();
        for step in &steps {
            input.extend_from_slice(
                &step
                    .layers
                    .as_ref()
                    .expect("invariant: requested residuals")[layer - 1],
            );
            assert_eq!(
                step.dflash_taps
                    .as_ref()
                    .expect("invariant: enabled taps")
                    .shape(),
                &[1, 10_240]
            );
        }
        let input = Tensor::from_vec(vec![ids.len(), c.hc_width()], input)?;
        let expected = reference.layer(layer, &input, &ids)?.attention_input;
        for (row, step) in steps.iter().enumerate() {
            let taps = step.dflash_taps.as_ref().expect("invariant: enabled taps");
            let actual = &taps.data()[slot * c.hidden..(slot + 1) * c.hidden];
            let (error, max_abs) =
                crate::qwen4_exp::math::relative_error(actual, expected.row_slice(row)?);
            eprintln!(
                "dflash tap={} layer={layer} row={row} relative_error={error:.6e} max_abs={max_abs:.6e}",
                info.target_layer_ids[slot]
            );
            assert!(
                error < 1e-4,
                "attention HC input at layer {layer}, row {row}: {error}"
            );
        }
    }
    session.reset()?;
    let packed = session.prefill_dflash_taps(&ids)?;
    assert_eq!(packed.shape(), &[2, 10_240]);
    session.reset()?;
    let mut rowwise = Vec::new();
    for id in ids {
        rowwise.extend_from_slice(session.prefill_dflash_taps(&[id])?.data());
    }
    assert_eq!(
        packed.data(),
        rowwise,
        "prompt taps are packed in row order"
    );
    Ok(())
}
