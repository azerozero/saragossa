//! Run both schedules on the same weights and compare every output as words.
//! The submitted-command counters make a silent serial fallback fail the test.

use super::super::session::{MtpInput, StateDigest};
use super::super::speculative::{generate_speculative, SpecOptions};
use super::{diag_ids, DiagResult, FlashNextSession};
use crate::metal_backend::row_trace::{self, Capture};
use crate::qwen_loader::qwen4_exp::{fixture, Qwen4ExpCheckpoint};
use crate::runtime_flags::{with_qwen4_encode_ahead, with_qwen4_prefill_fast};
use crate::Result;

fn bits(values: &[f32]) -> Vec<u32> {
    assert!(values.iter().all(|v| v.is_finite()));
    values.iter().map(|v| v.to_bits()).collect()
}

fn open(path: &std::path::Path, capacity: usize) -> Result<FlashNextSession> {
    let ckpt = Qwen4ExpCheckpoint::open_full(path)?;
    assert_eq!(ckpt.native_layers, ckpt.config.layer_kinds.len());
    with_qwen4_encode_ahead(true, || {
        FlashNextSession::open(
            ckpt,
            capacity,
            Some(crate::memory_guard::process_memory_guard()),
        )
    })
}

#[test]
#[ignore = "Metal on synthetic Flash-Next weights, AR cancellation and failure"]
fn qwen4_encode_ahead_ar_synthetic() -> DiagResult {
    let dir = tempfile::tempdir()?;
    fixture::resident_fixture(dir.path(), false, 3)?;
    let mut s = open(dir.path(), 16)?;
    with_qwen4_prefill_fast(false, || check_ar(&mut s, &[1, 2, 3, 4, 5]))?;
    with_qwen4_encode_ahead(true, || -> DiagResult {
        s.reset()?;
        s.step(1, false, false)?;
        let committed = s.state_digest()?;
        s.reset()?;
        // NOTE: Cancelling leaves a fully recorded successor unsubmitted.
        s.ar_steps(false, false).step(1, true)?;
        assert!(s.state_digest()? == committed);
        s.fail_next_ngram_read = true;
        assert!(s.ar_steps(false, false).step(2, true).is_err());
        assert!(s.state_digest()? == committed);
        s.fail_encode_after_layer = Some(2);
        assert!(s.ar_steps(false, false).step(2, true).is_err());
        assert!(s.state_digest()? == committed);
        s.ar_steps(false, false).step(2, true)?;
        assert_eq!(s.position(), 2);
        Ok(())
    })
}

#[test]
#[ignore = "Metal on synthetic Flash-Next weights, MTP verification and rollback"]
fn qwen4_encode_ahead_mtp_synthetic() -> DiagResult {
    let dir = tempfile::tempdir()?;
    fixture::resident_fixture_with_head(dir.path(), false, 3, true)?;
    let mut s = open(dir.path(), 20)?;
    let prompt = [1, 2, 3, 4, 5, 6];
    with_qwen4_prefill_fast(false, || -> DiagResult {
        check_mtp(&mut s, &prompt)?;
        let fail = SpecOptions {
            fail_verify_cycle: Some(0),
            ..Default::default()
        };
        let mut run = |enabled| -> Result<_> {
            let error = with_qwen4_encode_ahead(enabled, || {
                generate_speculative(&mut s, &prompt, 5, 1, &[], &fail)
            })
            .err()
            .expect("invariant: injected verification failure");
            assert!(error.to_string().contains("injected encoding failure"));
            assert_eq!(s.position(), prompt.len());
            assert_eq!(s.mtp_rows(), Some(prompt.len()));
            Ok((
                s.state_digest()?,
                s.mtp_state_digest()?,
                s.step(7, true, false)?.argmax,
            ))
        };
        assert!(run(false)? == run(true)?);
        Ok(())
    })
}

#[test]
#[ignore = "full-depth Metal identity with SARAGOSSA_QWEN4EXP_DIR and MTP weights"]
fn qwen4_encode_ahead_full_depth_bitwise() -> DiagResult {
    let dir =
        crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR").ok_or("missing Qwen4 weights")?;
    let ids = if crate::runtime_flags::env_var_os("SARAGOSSA_QWEN4_DIAG_IDS").is_some() {
        diag_ids()?
    } else {
        (1..=32).collect()
    };
    let mut s = open(&dir, ids.len() + 16)?;
    check_ar(&mut s, &ids)?;
    check_mtp(&mut s, &ids)
}

fn check_ar(s: &mut FlashNextSession, prompt: &[usize]) -> DiagResult {
    let (&last, prefix) = prompt.split_last().ok_or("empty prompt")?;
    s.reset()?;
    s.prefill(prefix)?;
    let base = s.checkpoint(Some(crate::memory_guard::process_memory_guard()))?;
    for logits in [false, true] {
        let mut run = |enabled| -> Result<_> {
            s.restore(&base)?;
            s.prepared_steps = [0; 2];
            let mut input = last;
            let mut outputs = Vec::new();
            with_qwen4_encode_ahead(enabled, || -> Result<()> {
                let mut steps = s.ar_steps(logits, logits);
                for i in 0..8 {
                    let step = steps.step(input, i != 7)?;
                    let layers: Vec<_> = step.layers.iter().flatten().map(|v| bits(v)).collect();
                    outputs.push((
                        step.argmax,
                        step.logits.as_deref().map(bits),
                        layers,
                        step.routing,
                    ));
                    // A host sampler may choose a different ID after recording.
                    input = if logits && i == 2 {
                        7
                    } else {
                        step.argmax as usize
                    };
                }
                Ok(())
            })?;
            assert_eq!(s.prepared_steps, [if enabled { 7 } else { 0 }, 0]);
            assert_eq!(s.position(), prompt.len() + 7);
            Ok((outputs, s.state_digest()?, s.raw_ring_bits()?))
        };
        assert!(
            run(false)? == run(true)?,
            "AR output or state mismatch, logits={logits}"
        );
    }
    Ok(())
}

#[derive(PartialEq)]
struct Cycle {
    draft: (u32, Vec<u32>),
    verify: Vec<row_trace::Layer>,
    rows: Vec<(u32, Vec<u32>)>,
    state: StateDigest,
    rings: Vec<u32>,
    history: Vec<u32>,
    next: (u32, Vec<u32>),
}

fn check_mtp(s: &mut FlashNextSession, prompt: &[usize]) -> DiagResult {
    let options = SpecOptions::default();
    let mut generate = |enabled| -> Result<_> {
        s.prepared_steps = [0; 2];
        let run = with_qwen4_encode_ahead(enabled, || {
            generate_speculative(s, prompt, 9, 1, &[], &options)
        })?;
        let cycles = run.cycles.iter().filter(|cycle| cycle.depth == 1).count();
        assert!(cycles > 0);
        assert_eq!(s.prepared_steps, [0, if enabled { cycles } else { 0 }]);
        let residuals: Vec<_> = run.residuals.iter().map(|v| bits(v)).collect();
        Ok((
            run.tokens,
            run.accepted,
            residuals,
            s.state_digest()?,
            s.mtp_state_digest()?,
        ))
    };
    assert!(
        generate(false)? == generate(true)?,
        "MTP generation differs"
    );

    // Force both branches independently of the model's natural acceptance.
    let anchor = generate_speculative(s, prompt, 1, 1, &[], &options)?;
    let y = anchor.tokens[0];
    let h = &anchor.residuals[0];
    let base = s.checkpoint(Some(crate::memory_guard::process_memory_guard()))?;
    let target = s.verify(&[y])?[0].argmax as usize;
    s.accept(0)?;
    for keep in [0, 1] {
        let draft = if keep == 1 {
            target
        } else {
            usize::from(target == 0)
        };
        let mut run = |enabled| -> Result<Cycle> {
            s.restore(&base)?;
            s.prepared_steps = [0; 2];
            let ((proposal, rows), verify) = with_qwen4_encode_ahead(enabled, || {
                row_trace::capture(Capture::Free, || {
                    let (proposal, prepared) = s.mtp_draft(MtpInput::Host(h), y, true, true)?;
                    s.mtp_snapshot_raw()?;
                    let rows = s.verify_after_draft(&[y, draft], true, prepared)?;
                    Ok((proposal, rows))
                })
            })?;
            assert_eq!(s.prepared_steps, [0, usize::from(enabled)]);
            let logits = &verify.last().expect("invariant: full trunk")["verify_logits"];
            assert_eq!(logits.len(), 2 * s.draft_target().config.vocab);
            assert!(logits.iter().all(|&x| f32::from_bits(x).is_finite()));
            assert_eq!(usize::from(rows[0].argmax as usize == draft), keep);
            s.accept(keep)?;
            s.mtp_truncate(prompt.len())?;
            if keep == 1 {
                s.mtp_rebuild(&[(&rows[0].residual, draft)], None)?;
            }
            assert_eq!(s.position(), prompt.len() + 1 + keep);
            let state = s.state_digest()?;
            let rings = s.raw_ring_bits()?;
            let history = s.mtp_state_digest()?;
            let next = s.step(rows[keep].argmax as usize, true, false)?;
            Ok(Cycle {
                draft: (
                    proposal.argmax,
                    bits(&proposal.logits.expect("invariant: draft logits")),
                ),
                verify,
                rows: rows
                    .iter()
                    .map(|row| (row.argmax, bits(&row.residual)))
                    .collect(),
                state,
                rings,
                history,
                next: (
                    next.argmax,
                    bits(&next.logits.expect("invariant: continuation logits")),
                ),
            })
        };
        assert!(
            run(false)? == run(true)?,
            "verification differs at accept({keep})"
        );
    }
    Ok(())
}
