//! Full-depth identity and decode-only paired timing on a warm executor.

use super::super::session::{MtpInput, StateDigest, StepOutput};
use super::abba::{run, Observation};
use super::hc_decode::assert_step;
use super::shared_u8::capture;
use super::{diag_ids, suffix, DiagResult, FlashNextSession};
use crate::metal_backend::row_trace::{self, Capture};
use crate::qwen4_generation::{accepted_prefix, GenerationMode};
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::runtime_flags::{self, with_qwen4_moe_decode};
use crate::test_support::abba::Arm;
use crate::Result;

const LAYERS: usize = 40;

fn open(n: usize, mtp: bool) -> std::result::Result<FlashNextSession, Box<dyn std::error::Error>> {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing SARAGOSSA_QWEN4EXP_DIR")?;
    let mut ckpt = Qwen4ExpCheckpoint::open(&dir)?;
    assert_eq!(
        ckpt.config.layer_kinds.len(),
        LAYERS,
        "full 35B trunk required"
    );
    if !mtp {
        ckpt.config.mtp_layers = 0;
    }
    let guard = crate::memory_guard::process_memory_guard();
    let session =
        with_qwen4_moe_decode(true, || FlashNextSession::open(ckpt, n + 128, Some(guard)))?;
    assert_eq!(session.mtp_rows().is_some(), mtp);
    Ok(session)
}

fn folded(paths: &[String], rows: usize) -> usize {
    let count = |kernel: &str| {
        let prefix = format!("{kernel} M={rows} ");
        paths.iter().filter(|p| p.starts_with(&prefix)).count()
    };
    let n = count("moe_select_swiglu");
    assert_eq!(n, count("moe_down_combine"));
    n
}

#[derive(PartialEq)]
struct State {
    trunk: StateDigest,
    rings: Vec<u32>,
    mtp: Vec<u32>,
    position: usize,
}

fn state(s: &FlashNextSession) -> Result<State> {
    Ok(State {
        trunk: s.state_digest()?,
        rings: s.raw_ring_bits()?,
        mtp: s.mtp_state_digest()?,
        position: s.position(),
    })
}

struct Cycle {
    pending: usize,
    draft: u32,
    draft_bits: Vec<u32>,
    proposal: usize,
    predictions: Vec<usize>,
    accepted: usize,
    residuals: Vec<u32>,
    trace: Vec<row_trace::Layer>,
    committed: State,
    continuation: StepOutput,
}

fn cycle(
    s: &mut FlashNextSession,
    last: usize,
    proposal: Option<usize>,
    enabled: bool,
) -> Result<Cycle> {
    let first = s.verify(&[last])?;
    s.accept(0)?;
    let pending = first[0].argmax as usize;
    let (draft, paths) =
        capture(|| s.mtp_draft(MtpInput::Host(&first[0].residual), pending, true))?;
    assert_eq!(folded(&paths, 1), usize::from(enabled), "MTP draft");
    let mut draft_bits = draft
        .routing
        .expect("invariant: test captures draft routing");
    if let Some((ids, scores)) = &draft.qsa {
        draft_bits.extend(ids);
        draft_bits.extend(scores.iter().map(|x| x.to_bits()));
    }
    let hidden = crate::metal_backend::read_f32_buffer(
        s.mtp_hidden_buffer().expect("invariant: loaded MTP head"),
        first[0].residual.len(),
    )?;
    for values in [
        first[0].residual.as_slice(),
        &draft.input,
        draft
            .logits
            .as_deref()
            .expect("invariant: requested draft logits"),
        &hidden,
    ] {
        assert!(values.iter().all(|v| v.is_finite()));
        draft_bits.extend(values.iter().map(|v| v.to_bits()));
    }
    let clean = s.mtp_rows().expect("invariant: loaded MTP head");
    s.mtp_snapshot_raw()?;
    let proposal = proposal.unwrap_or(draft.argmax as usize);
    let ((verified, mut trace), paths) =
        capture(|| row_trace::capture(Capture::Free, || s.verify(&[pending, proposal])))?;
    assert_eq!(folded(&paths, 2), if enabled { LAYERS } else { 0 });
    assert_eq!(trace.len(), LAYERS);
    for layer in &mut trace {
        // NOTE: These two intermediates only exist in the control. Compare
        // every common tensor, including the fused output and each row's IDs.
        layer.remove("down");
        layer.remove("shared_down");
        assert_eq!(layer["ids"].len(), 16);
        assert_eq!(layer["scores"].len(), 16);
    }
    let logits = &trace[LAYERS - 1]["verify_logits"];
    assert_eq!(logits.len(), 2 * draft.logits.as_ref().map_or(0, Vec::len));
    assert!(logits.iter().all(|&x| f32::from_bits(x).is_finite()));
    let predictions: Vec<_> = verified.iter().map(|r| r.argmax as usize).collect();
    let accepted = accepted_prefix(&[proposal], predictions.iter().copied(), &[]);
    s.accept(accepted)?;
    s.mtp_truncate(clean)?;
    if accepted == 1 {
        s.mtp_rebuild(&[(&verified[0].residual, proposal)], None)?;
    }
    let committed = state(s)?;
    let residuals = verified
        .into_iter()
        .flat_map(|r| r.residual.into_iter().map(f32::to_bits))
        .collect();
    let (continuation, paths) = capture(|| s.step(predictions[accepted], true, true))?;
    assert_eq!(folded(&paths, 1), if enabled { LAYERS } else { 0 });
    Ok(Cycle {
        pending,
        draft: draft.argmax,
        draft_bits,
        proposal,
        predictions,
        accepted,
        residuals,
        trace,
        committed,
        continuation,
    })
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn moe_decode_trunk_and_rollback_bitwise() -> DiagResult {
    let ids = diag_ids()?;
    let last = *ids.last().ok_or("empty prompt")?;
    let mut s = open(ids.len(), true)?;
    s.verify_batched = Some(true);
    let (_, paths) = with_qwen4_moe_decode(true, || capture(|| s.prefill_mtp(&ids)))?;
    assert_eq!(folded(&paths, 1) + folded(&paths, 2), 0, "prefill");
    let base = s.checkpoint(Some(crate::memory_guard::process_memory_guard()))?;
    let mut ar = |enabled| -> Result<_> {
        s.restore(&base)?;
        with_qwen4_moe_decode(enabled, || {
            let mut steps = Vec::new();
            let mut token = last;
            for _ in 0..8 {
                let (step, paths) = capture(|| s.step(token, true, true))?;
                assert_eq!(folded(&paths, 1), if enabled { LAYERS } else { 0 });
                token = step.argmax as usize;
                steps.push(step);
            }
            Ok((steps, state(&s)?))
        })
    };
    {
        let (old, a) = ar(false)?;
        let (new, b) = ar(true)?;
        for (reference, candidate) in old.iter().zip(&new) {
            assert_step(candidate, reference);
        }
        assert!(a == b, "AR state");
    }
    let mut next = None;
    let mut seen = [false; 2];
    for _ in 0..2 {
        s.restore(&base)?;
        let a = with_qwen4_moe_decode(false, || cycle(&mut s, last, next, false))?;
        s.restore(&base)?;
        let b = with_qwen4_moe_decode(true, || cycle(&mut s, last, next, true))?;
        assert_eq!(
            (a.pending, a.draft, a.proposal, a.accepted),
            (b.pending, b.draft, b.proposal, b.accepted)
        );
        assert_eq!(a.predictions, b.predictions);
        assert!(
            a.draft_bits == b.draft_bits,
            "MTP inputs, routes, hidden or logits"
        );
        for (index, (old, new)) in a.trace.iter().zip(&b.trace).enumerate() {
            assert!(old.keys().eq(new.keys()), "verify layer {index} captures");
            for (name, words) in old {
                let candidate = &new[name];
                assert_eq!(words.len(), candidate.len(), "verify layer {index} {name}");
                for (i, (x, y)) in words.iter().zip(candidate).enumerate() {
                    assert_eq!(x, y, "verify layer {index} {name} word {i}");
                }
            }
        }
        assert!(a.residuals == b.residuals, "verify residuals");
        assert!(
            a.committed == b.committed,
            "committed trunk, rings or MTP state"
        );
        assert_step(&b.continuation, &a.continuation);
        seen[a.accepted] = true;
        // Exercise the opposite decision from the natural draft.
        next = Some(if a.accepted == 0 {
            a.predictions[0]
        } else {
            usize::from(a.predictions[0] == 0)
        });
    }
    assert_eq!(seen, [true; 2]);
    Ok(())
}

#[test]
#[ignore = "real weights: paired AR decode throughput"]
fn moe_decode_ar_abba() -> DiagResult {
    bench(GenerationMode::Greedy, "decode-ar-moe")
}

#[test]
#[ignore = "real weights: paired depth-one MTP decode throughput"]
fn moe_decode_mtp1_abba() -> DiagResult {
    bench(GenerationMode::Speculative { depth: 1 }, "decode-mtp1-moe")
}

fn bench(mode: GenerationMode, endpoint: &str) -> DiagResult {
    let ids = diag_ids()?;
    let mtp = mode.mtp_depth() == 1;
    let mut session = open(ids.len(), mtp)?;
    assert!(session.profiler_mut().is_none());
    assert!(!runtime_flags::decode_profile_enabled() && !runtime_flags::qwen4_prefill_profile());
    assert!(runtime_flags::qwen4_prefill_fast());
    let mut expected = None;
    run(&ids, endpoint, 1, false, |slot| {
        let enabled = slot.arm == Arm::B;
        let mut measure =
            || with_qwen4_moe_decode(enabled, || suffix::measure(&mut session, &ids, &mode));
        let obs = if slot.warm {
            let (obs, paths) = capture(measure)?;
            let single = folded(&paths, 1);
            let pair = folded(&paths, 2);
            if enabled && mtp {
                // NOTE: With one output left after the pending token, the
                // final cycle still updates history but verifies no draft.
                let pairs = obs.timings.iter().filter(|c| c.depth == 1).count();
                assert!(pairs > 0);
                assert_eq!(single, obs.cycles);
                assert_eq!(pair, pairs * LAYERS);
            } else {
                assert_eq!(single, if enabled { LAYERS * 128 } else { 0 });
                assert_eq!(pair, 0);
            }
            obs
        } else {
            measure()?
        };
        assert_eq!(obs.tokens.len(), 128);
        assert_eq!(
            &obs.tokens,
            expected.get_or_insert_with(|| obs.tokens.clone())
        );
        let tok_s = obs.tokens.len() as f64 / obs.decode.as_secs_f64();
        println!(
            "{endpoint} n={} arm={:?} warm={} decode_tok_s={tok_s:.3}",
            ids.len(),
            slot.arm,
            slot.warm
        );
        // NOTE: The ABBA wire field carries the scored duration. For these
        // endpoints it covers exactly 128 outputs, starting at the last input.
        Ok(Observation {
            ttft: obs.decode,
            prefill: None,
            first: obs.tokens[0] as u32,
            rows: session.guarded_chunk_rows.max(1),
            reused: session.reused_prefix_tokens,
            dispatch: serde_json::json!({"decode_tok_s": tok_s, "tokens": obs.tokens.len(), "cycles": obs.cycles, "accepted": obs.accepted}),
        })
    })
}
