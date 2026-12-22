use super::*;
use crate::qwen4_generation::DEFAULT_MTP_DEPTH;
use crate::qwen4_tokenizer::{ChatOptions, Qwen4ChatEncoder, Qwen4Tokenizer};

#[cfg(gpu_metal)]
mod fast_taps;
mod rvocab;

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
    with_exact_dflash(check_dflash_greedy_matches_ar_128_tokens)
}

fn with_exact_dflash(run: impl FnOnce() -> Result<()>) -> Result<()> {
    // FAST prefill/verify and dense Steel are not bit-exact. Pin the equivalents
    // of SARAGOSSA_QWEN4_PREFILL_FAST=0 and SARAGOSSA_QWEN4_QSA_DENSE_STEEL=0
    // locally; the cached row count has no test override.
    assert_eq!(
        crate::runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_ROWS").as_deref(),
        Some("16"),
        "AR identity requires SARAGOSSA_QWEN4_PREFILL_ROWS=16"
    );
    assert!(!runtime_flags::env_flag(
        "SARAGOSSA_QWEN4_PREFILL_COOP",
        false
    ));
    assert!(
        !crate::KernelProfile::for_legacy_executor().qmv_u8_dot4,
        "dot4 disables batched verification"
    );
    runtime_flags::with_qwen4_prefill_fast(false, || {
        super::super::qsa_rows::with_qsa_dense_steel(false, run)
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
    let cpu = load_draft(session.draft_target(), &draft_dir)?;
    session.enable_dflash_taps(&draft.info.target_layer_ids)?;
    for (name, prompt) in prompts {
        session.set_dflash_readback(true)?;
        // AR keeps the sequential target kernels; the fast path uses row verification.
        let ar = super::super::speculative::generate_ar(&mut session, &prompt, 128, &[])?;
        for width in [
            Width::Eight,
            Width::Four,
            Width::Adaptive,
            Width::LegacyAdaptive,
        ] {
            let options = || Options {
                width,
                ..Options::default()
            };
            session.verify_batched = Some(true);
            let (run, stats) = generate(&mut session, &draft, &prompt, 128, options())?;
            eprintln!(
                "dflash prompt={name} width={width:?} tokens={} cycles={} proposed={} accepted={} acceptance_length={:.3}",
                run.tokens.len(), stats.cycles, stats.proposed, stats.accepted, stats.acceptance_length()
            );
            assert_eq!(run.tokens.len(), 128, "{name}");
            assert_eq!(run.tokens, ar.tokens, "{name}: {width:?} vs AR");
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
            assert!(stats.proposed <= stats.cycles * width.draft_count(FULL_ROWS));
            assert!((1.0..=8.0).contains(&stats.acceptance_length()));

            // Same resident proposals with the sequential target must also
            // preserve the cycle boundaries, including adaptive decisions.
            session.verify_batched = Some(false);
            let (replay, counters) = generate(&mut session, &draft, &prompt, 128, options())?;
            assert_eq!(run.tokens, replay.tokens, "{name}: {width:?} vs replay");
            assert_eq!(stats, counters, "{name}: {width:?} replay accounting");

            // CPU draft and sequential commit on the first full block. Its
            // floating-point margins need not give the same cycle boundaries.
            let (oracle, _) = generate(
                &mut session,
                &cpu,
                &prompt,
                9,
                Options {
                    oracle: true,
                    ..options()
                },
            )?;
            session.verify_batched = Some(true);
            for count in [0, 1, 2, 4, 5, 7, 8, 9] {
                let (tail, counters) = generate(&mut session, &draft, &prompt, count, options())?;
                assert_eq!(
                    tail.tokens,
                    oracle.tokens[..count],
                    "{name}: {width:?} budget {count}"
                );
                assert_eq!(counters.cycles + counters.accepted, count.saturating_sub(1));
                if count <= 2 {
                    assert_eq!((counters.proposed, counters.accepted), (0, 0));
                }
            }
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
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DFLASH_DIR and SARAGOSSA_QWEN4_PREFILL_ROWS=16"]
fn flash_next_dflash_rejection_every_prefix_matches_oracle() -> Result<()> {
    with_exact_dflash(check_dflash_rejection_every_prefix)
}

fn check_dflash_rejection_every_prefix() -> Result<()> {
    let (directory, draft_dir) = directories()?;
    let mut checkpoint = Qwen4ExpCheckpoint::open(&directory)?;
    let draft = load_draft(&checkpoint, &draft_dir)?;
    let compress = checkpoint.config.indexer_compress;
    let sparse = checkpoint.config.indexer_budget + compress;
    let contexts = [
        0,
        compress.saturating_sub(1),
        2047,
        2048,
        2049,
        2050,
        2051,
        2052,
        sparse,
    ];
    checkpoint.config.mtp_layers = 0;
    let mut session = FlashNextSession::open(checkpoint, 2052.max(sparse) + FULL_ROWS + 1, None)?;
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
        let mut oracle = Vec::new();
        for _ in 0..FULL_ROWS {
            let step = session.step(next, false, true)?;
            next = step.argmax as usize;
            oracle.push(step);
        }
        let greedy: Vec<_> = oracle[..FULL_ROWS - 1]
            .iter()
            .map(|step| step.argmax as usize)
            .collect();
        // A mismatch at k and a block ending just before k must commit exactly
        // the same inputs. Reuse that sequential reference for every wider suffix.
        for k in 0..FULL_ROWS {
            let mut drafted = greedy.clone();
            let vocab = session.draft_target().config.vocab;
            if let Some(token) = drafted.get_mut(k) {
                *token = (*token + 1) % vocab;
            }
            session.restore(&base)?;
            session.set_dflash_readback(true)?;
            let mut expected_taps = Vec::new();
            let expected =
                check_sequential(&mut session, &draft, &mut expected_taps, anchor, &drafted)?;
            assert_eq!(expected.0, k);
            let digest = session.state_digest()?;
            let raw = session.raw_ring_bits()?;
            let continuation = session.step(3, false, false)?.argmax;
            let continued = session.state_digest()?;
            let mut alternate = drafted.clone();
            for token in alternate.iter_mut().skip(k + 1) {
                *token = (*token + 17) % vocab;
            }
            for width in k + 1..=FULL_ROWS {
                let fixed = if width == 4 {
                    Width::Four
                } else {
                    Width::Eight
                };
                let proposals = &drafted[..fixed.draft_count(width)];
                session.restore(&base)?;
                session.set_dflash_readback(true)?;
                let mut actual_taps = Vec::new();
                let actual = check_batched(
                    &mut session,
                    &draft,
                    &mut actual_taps,
                    anchor,
                    proposals,
                    &oracle,
                )?;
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

                // Force adaptive truncation from eight to four and exercise the
                // long choice at every budget, varying the rejected suffix.
                let (available, gap) = if width == 4 {
                    (FULL_ROWS, 2.0)
                } else {
                    (width, 20.0)
                };
                let count = Width::Adaptive.draft_count(available);
                let prefix = Width::Adaptive.prefix(&alternate[..count], &[gap; 7][..count]);
                assert_eq!(prefix.len() + 1, width);
                session.restore(&base)?;
                session.set_dflash_readback(false)?;
                let mut resident = ResidentDraft::new(&mut session, &resident_draft)?;
                resident.seed_captures(&mut session, &prefix_taps)?;
                assert_eq!(resident.verify(&mut session, anchor, prefix)?, expected);
                assert_eq!(session.position(), context + k + 1);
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
        for width in [4, 8] {
            session.fail_verify_row = Some(width - 1);
            let mut context_taps = Vec::new();
            assert!(check_batched(
                &mut session,
                &draft,
                &mut context_taps,
                anchor,
                &greedy[..width - 1],
                &oracle
            )
            .is_err());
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
    }
    Ok(())
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DFLASH_DIR and SARAGOSSA_QWEN4_PREFILL_ROWS=16"]
fn flash_next_dflash_resident_candidates_match_cpu() -> Result<()> {
    with_exact_dflash(check_dflash_resident_candidates)
}

fn check_dflash_resident_candidates() -> Result<()> {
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
        let mut full = Vec::new();
        for count in [7, 3, 1] {
            let anchor = 2;
            let mut cpu_gaps = vec![f32::NAN; count];
            let expected = propose(
                session.draft_target(),
                &cpu,
                &context,
                anchor,
                count,
                Some(&mut cpu_gaps),
            )?;
            let mut gaps = vec![f32::NAN; count];
            let actual = resident.propose_profiled(
                &mut session,
                &draft,
                anchor,
                count,
                Some(&mut gaps),
                &mut (),
            )?;
            assert!(gaps
                .iter()
                .chain(&cpu_gaps)
                .all(|g| g.is_finite() && *g >= 0.0));
            if count == 7 {
                full.clone_from(&expected.tokens);
            }
            for policy in [
                Width::Eight,
                Width::Four,
                Width::Adaptive,
                Width::LegacyAdaptive,
            ] {
                let prefix = policy.prefix(&actual, &gaps);
                assert_eq!(
                    prefix,
                    &full[..prefix.len()],
                    "{name}: {policy:?} vs CPU prefix"
                );
            }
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
