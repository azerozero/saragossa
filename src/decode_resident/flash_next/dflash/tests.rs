use super::*;
use crate::qwen4_generation::DEFAULT_MTP_DEPTH;
use crate::qwen4_tokenizer::{ChatOptions, Qwen4ChatEncoder, Qwen4Tokenizer};

fn directories() -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let target = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or_else(|| InferError::Config("SARAGOSSA_QWEN4EXP_DIR is required".into()))?;
    let draft = crate::runtime_flags::qwen4_dflash_dir()
        .ok_or_else(|| InferError::Config("SARAGOSSA_QWEN4_DFLASH_DIR is required".into()))?;
    Ok((target, draft))
}

fn prompts(directory: &Path) -> Result<Vec<(&'static str, Vec<usize>)>> {
    let tokenizer = Qwen4Tokenizer::from_dir(directory)
        .map_err(|error| InferError::Config(error.to_string()))?;
    let encoder = Qwen4ChatEncoder::new(&tokenizer);
    let options = ChatOptions {
        add_generation_prompt: true,
        enable_thinking: Some(true),
        ..ChatOptions::default()
    };
    [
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
    .collect::<Result<_>>()
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DFLASH_DIR and SARAGOSSA_QWEN4_PREFILL_ROWS=16"]
fn flash_next_dflash_greedy_matches_ar_128_tokens() -> Result<()> {
    // FAST prefill/verify and dense Steel are not bit-exact. Pin the equivalents
    // of SARAGOSSA_QWEN4_PREFILL_FAST=0 and SARAGOSSA_QWEN4_QSA_DENSE_STEEL=0
    // locally; the cached row count has no test override.
    assert_eq!(
        crate::runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_ROWS").as_deref(),
        Some("16"),
        "AR identity requires SARAGOSSA_QWEN4_PREFILL_ROWS=16"
    );
    crate::runtime_flags::with_qwen4_prefill_fast(false, || {
        super::super::qsa_rows::with_qsa_dense_steel(
            false,
            check_dflash_greedy_matches_ar_128_tokens,
        )
    })
}

fn check_dflash_greedy_matches_ar_128_tokens() -> Result<()> {
    let (directory, draft_dir) = directories()?;
    let prompts = prompts(&directory)?;
    let mut checkpoint = Qwen4ExpCheckpoint::open(&directory)?;
    checkpoint.config.mtp_layers = 0;
    let capacity = prompts
        .iter()
        .map(|(_, ids)| ids.len() + 127)
        .max()
        .unwrap_or(1);
    let mut session = FlashNextSession::open(checkpoint, capacity, None)?;
    let draft = session.load_dflash_draft(&draft_dir, false)?;
    session.enable_dflash_taps(&draft.info.target_layer_ids)?;
    for (name, prompt) in prompts {
        session.set_dflash_readback(true)?;
        // AR keeps the sequential target kernels; the fast path uses row verification.
        let ar = super::super::speculative::generate_ar(&mut session, &prompt, 128, &[])?;
        let (run, stats) = generate_with_oracle(&mut session, &draft, &prompt, 128, false)?;
        eprintln!(
            "dflash prompt={name} tokens={} cycles={} proposed={} accepted={} acceptance_length={:.3}",
            run.tokens.len(), stats.cycles, stats.proposed, stats.accepted, stats.acceptance_length()
        );
        assert_eq!(run.tokens.len(), 128, "{name}");
        assert_eq!(run.tokens, ar.tokens, "{name}: DFlash vs AR");
        assert_eq!(
            session.position(),
            prompt.len() + 127,
            "{name}: committed inputs"
        );
        assert_eq!(
            stats.cycles + stats.accepted,
            127,
            "{name}: cycle accounting"
        );
        assert!(stats.accepted <= stats.proposed);
        assert!((1.0..=8.0).contains(&stats.acceptance_length()));
        // Zero budget, the initial prediction alone, and a cycle with no proposal slots.
        for count in 0..=2 {
            let (tail, counters) =
                generate_with_oracle(&mut session, &draft, &prompt, count, false)?;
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
    // Batched FAST prompt taps differ from single-row taps by design; compare
    // the exact paths.
    crate::runtime_flags::with_qwen4_prefill_fast(false, || {
        super::super::qsa_rows::with_qsa_dense_steel(false, check_dflash_taps_match_cpu_hc_inputs)
    })
}

fn check_dflash_taps_match_cpu_hc_inputs() -> Result<()> {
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
    assert_eq!(packed.data().len(), rowwise.len());
    // Batched and single-row kernels may differ numerically; bound each row's
    // relative L2 error to 1% while preserving the prompt's row order.
    const MAX_RELATIVE_ERROR: f64 = 1e-2;
    for (row, expected) in rowwise.chunks_exact(packed.shape()[1]).enumerate() {
        let (error, max_abs) =
            crate::qwen4_exp::math::relative_error(packed.row_slice(row)?, expected);
        eprintln!(
            "dflash prompt taps row={row} relative_error={error:.6e} bound={MAX_RELATIVE_ERROR:.6e} max_abs={max_abs:.6e}"
        );
        assert!(
            error < MAX_RELATIVE_ERROR,
            "prompt taps row {row}: relative error {error} exceeds bound {MAX_RELATIVE_ERROR}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DFLASH_DIR"]
fn flash_next_dflash_rejection_every_prefix_matches_oracle() -> Result<()> {
    let (directory, draft_dir) = directories()?;
    let mut checkpoint = Qwen4ExpCheckpoint::open(&directory)?;
    let draft = load_draft(&checkpoint, &draft_dir)?;
    let compress = checkpoint.config.indexer_compress;
    let contexts = [0, compress.saturating_sub(1), 2047];
    checkpoint.config.mtp_layers = 0;
    let mut session = FlashNextSession::open(checkpoint, 2060.max(compress + 12), None)?;
    session.enable_dflash_taps(&draft.info.target_layer_ids)?;
    session.verify_batched = Some(true);
    let resident_draft = session.load_dflash_draft(&draft_dir, false)?;
    for context in contexts {
        session.reset()?;
        session.set_dflash_readback(true)?;
        let prefix_taps = session.prefill_dflash_taps(&vec![1; context])?;
        let base = session.checkpoint(None)?;
        let anchor = 2;
        let mut next = anchor;
        let mut greedy = Vec::new();
        for _ in 0..7 {
            next = session.step(next, false, false)?.argmax as usize;
            greedy.push(next);
        }
        // Include short terminal blocks as well as all eight acceptance positions.
        for width in [1, 3, 8] {
            for k in 0..width {
                let mut proposals = greedy[..width - 1].to_vec();
                if k < proposals.len() {
                    proposals[k] = (proposals[k] + 1) % session.draft_target().config.vocab;
                }
                session.restore(&base)?;
                session.set_dflash_readback(true)?;
                let mut expected_taps = Vec::new();
                let expected =
                    check_sequential(&mut session, &draft, &mut expected_taps, anchor, &proposals)?;
                assert_eq!(expected.0, k);
                let digest = session.state_digest()?;
                let raw = session.raw_ring_bits()?;
                let continuation = session.step(3, false, false)?.argmax;
                let continued = session.state_digest()?;
                session.restore(&base)?;
                let mut actual_taps = Vec::new();
                let actual =
                    check_batched(&mut session, &draft, &mut actual_taps, anchor, &proposals)?;
                assert_eq!(actual, expected, "P={context}, width={width}, k={k}");
                assert_eq!(session.state_digest()?, digest, "committed target state");
                assert_eq!(session.raw_ring_bits()?, raw, "QSA raw ring");
                assert_eq!(
                    actual_taps, expected_taps,
                    "only committed taps may enter context"
                );
                assert_eq!(actual_taps.len(), (k + 1) * draft.info.hidden_size);
                assert_eq!(session.step(3, false, false)?.argmax, continuation);
                assert_eq!(session.state_digest()?, continued, "divergent continuation");
                session.restore(&base)?;
                session.set_dflash_readback(false)?;
                let mut resident = ResidentDraft::new(&mut session, &resident_draft)?;
                resident.seed_captures(&mut session, &prefix_taps)?;
                assert_eq!(resident.verify(&mut session, anchor, &proposals)?, expected);
                assert_eq!(
                    resident.context_len(),
                    context + k + 1,
                    "resident append prefix"
                );
                assert_eq!(session.state_digest()?, digest, "resident committed state");
                assert_eq!(session.raw_ring_bits()?, raw, "resident raw ring");
                assert_eq!(session.step(3, false, false)?.argmax, continuation);
                assert_eq!(session.state_digest()?, continued, "resident continuation");
            }
        }
        session.restore(&base)?;
        session.set_dflash_readback(true)?;
        let before = session.state_digest()?;
        session.fail_verify_row = Some(3);
        let mut context_taps = Vec::new();
        assert!(check_batched(&mut session, &draft, &mut context_taps, anchor, &greedy).is_err());
        session.fail_verify_row = None;
        assert!(
            context_taps.is_empty(),
            "failed verify must not append taps"
        );
        assert_eq!(
            session.state_digest()?,
            before,
            "failed encode must not commit"
        );
    }
    Ok(())
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DFLASH_DIR"]
fn flash_next_dflash_resident_candidates_match_cpu() -> Result<()> {
    let (directory, draft_dir) = directories()?;
    let prompts = prompts(&directory)?;
    let mut checkpoint = Qwen4ExpCheckpoint::open(&directory)?;
    let cpu = load_draft(&checkpoint, &draft_dir)?;
    checkpoint.config.mtp_layers = 0;
    let capacity = prompts
        .iter()
        .map(|(_, ids)| ids.len() + 16)
        .max()
        .unwrap_or(1)
        .max(2064);
    let mut session = FlashNextSession::open(checkpoint, capacity, None)?;
    let draft = session.load_dflash_draft(&draft_dir, false)?;
    session.enable_dflash_taps(&draft.info.target_layer_ids)?;
    // The additional contexts cross the drafter's 2048-position attention window.
    let cases = prompts.into_iter().chain([
        ("window-before", vec![1; 2047]),
        ("window-after", vec![1; 2050]),
    ]);
    for (name, prompt) in cases {
        session.reset()?;
        session.set_dflash_readback(false)?;
        let mut resident = ResidentDraft::new(&mut session, &draft)?;
        let mut context = Vec::new();
        let width = session.dflash_tap_width()?;
        session.prefill_dflash_with(&prompt, false, &mut |session, rows, buffer| {
            // Deliberate readback in the test only: both drafters see identical
            // target inputs, so numerical differences belong to the mini-decoder.
            let taps = Tensor::from_vec(
                vec![rows, width],
                crate::metal_backend::read_f32_buffer(buffer, rows * width)?,
            )?;
            append_context(&cpu, &taps, &mut context)?;
            resident.append(session, buffer, rows)
        })?;
        assert_eq!(resident.context_len(), prompt.len());
        for count in [1, 3, 7] {
            let anchor = 2;
            let expected = propose(session.draft_target(), &cpu, &context, anchor, count)?;
            let actual = resident.propose(&mut session, &draft, anchor, count)?;
            assert_eq!(
                actual, expected.tokens,
                "{name}, proposals={count}: selected ids"
            );
            assert_eq!(
                resident.candidates.len(),
                expected.candidates.len(),
                "{name}, proposals={count}: candidate rows"
            );
            // bf16 resident and f32 CPU scores may reorder near-tied candidates.
            // Sort each row's ids to compare membership, preserving multiplicity.
            for (row, (actual, expected)) in resident
                .candidates
                .iter()
                .zip(&expected.candidates)
                .enumerate()
            {
                let mut actual = actual.clone();
                let mut expected = expected.clone();
                actual.sort_unstable();
                expected.sort_unstable();
                assert_eq!(
                    actual, expected,
                    "{name}, proposals={count}, row={row}: top-k candidate sets"
                );
            }
            assert_eq!(
                resident.context_len(),
                prompt.len(),
                "proposals must leave context unchanged"
            );
            assert_eq!(
                resident.propose(&mut session, &draft, anchor, count)?,
                actual,
                "repeat proposal"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DFLASH_DIR; timing, no speed threshold"]
fn flash_next_dflash_timing_ar_mtp_dflash_128_tokens() -> Result<()> {
    let (directory, draft_dir) = directories()?;
    assert!(
        !crate::runtime_flags::qwen4_dflash_oracle(),
        "timing requires the resident fast path"
    );
    for (name, prompt) in prompts(&directory)? {
        // Independent sessions prevent DFlash captures, embedding tables and
        // MTP histories from changing the baseline. Each call drops its model
        // before the next loads; loading and prompt work have separate timings.
        let ar =
            super::super::greedy_qwen4_ids(Qwen4ExpCheckpoint::open(&directory)?, &prompt, 128)?;
        let mtp = super::super::speculative_qwen4_ids(
            Qwen4ExpCheckpoint::open(&directory)?,
            &prompt,
            128,
            DEFAULT_MTP_DEPTH,
        )?;
        let (dflash, stats) = dflash_qwen4_ids(
            Qwen4ExpCheckpoint::open(&directory)?,
            &prompt,
            128,
            &draft_dir,
        )?;
        let speed = |run: &Qwen4GreedyRun| {
            run.tokens.len() as f64 / run.decode.as_secs_f64().max(f64::MIN_POSITIVE)
        };
        eprintln!("qwen4_timing prompt={name} tokens=128 mtp_depth={DEFAULT_MTP_DEPTH} ar_tok_s={:.3} mtp_tok_s={:.3} dflash_tok_s={:.3} cycles={} AL={:.3} ar_prefill_s={:.6} mtp_prefill_s={:.6} dflash_prefill_s={:.6}",
            speed(&ar), speed(&mtp), speed(&dflash), stats.cycles, stats.acceptance_length(),
            ar.prefill.as_secs_f64(), mtp.prefill.as_secs_f64(), dflash.prefill.as_secs_f64());
        assert_eq!(mtp.tokens, ar.tokens, "{name}: MTP vs AR");
        assert_eq!(dflash.tokens, ar.tokens, "{name}: DFlash vs AR");
    }
    Ok(())
}
