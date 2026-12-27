//! Run the production loop against a deterministic CPU trunk and MTP log.

use super::draft_vocab::DraftVocab;
use crate::Result;
use speculative::{generate_speculative, generate_speculative_streaming, SpecOptions};

// NOTE: Only the session is synthetic. Keep the actual verification, rollback,
// streaming and history assembly in the test, including on CPU-only builds.
use super::suffix_loop as session;
#[path = "../decode_resident/flash_next/speculative.rs"]
#[allow(dead_code, reason = "only the CPU loop and its history are under test")]
mod speculative;

const VERIFY_ROWS: usize = 8;
const PROMPT: &[usize] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5];

#[derive(Default)]
struct FlashNextSession {
    trace: crate::chrome_trace::flash::Tracing,
    draft_head: Option<DraftVocab>,
    fold_requests: usize,
    committed: Vec<usize>,
    pending: Vec<usize>,
    history: Option<Vec<(Vec<f32>, usize)>>,
    replay_mtp: bool,
    replay_verifications: usize,
    reused_prefix_tokens: usize,
    fail_verify_row: Option<usize>,
    skip_mtp_raw_restore: bool,
}

enum MtpInput<'a> {
    Host(&'a [f32]),
    Resident(&'a [f32]),
}

struct ArSteps<'a> {
    session: &'a mut FlashNextSession,
    logits: bool,
    capture: bool,
    fold: bool,
}

impl ArSteps<'_> {
    fn step(&mut self, token: usize, _more: bool) -> Result<Row> {
        if self.fold {
            self.session.greedy_step(token, self.logits, self.capture)
        } else {
            self.session.step(token, self.logits, self.capture)
        }
    }
}

// The CPU oracle tracks the draft's handoff without recording any GPU work.
struct VerifyAhead {
    position: usize,
    anchor: usize,
}

#[derive(Default)]
struct Row {
    argmax: u32,
    residual: Vec<f32>,
    layers: Option<Vec<Vec<f32>>>,
    logits: Option<Vec<f32>>,
}

impl FlashNextSession {
    fn with_moe_decode<T>(
        &mut self,
        eligible: bool,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.fold_requests += usize::from(eligible);
        run(self)
    }

    fn greedy_step(&mut self, token: usize, logits: bool, capture: bool) -> Result<Row> {
        self.with_moe_decode(true, |s| s.step(token, logits, capture))
    }

    fn capacity(&self) -> usize {
        PROMPT.len() + 9
    }

    fn position(&self) -> usize {
        self.committed.len()
    }

    fn reset(&mut self) -> Result<()> {
        self.begin_prompt(false)
    }

    fn begin_prompt(&mut self, replay_mtp: bool) -> Result<()> {
        assert!(!replay_mtp || self.history.is_some());
        self.replay_mtp = replay_mtp;
        assert!(self.committed.is_empty());
        Ok(())
    }

    fn replay(&mut self, token: usize) -> Result<()> {
        self.committed.push(token);
        Ok(())
    }

    fn prefill(&mut self, tokens: &[usize]) -> Result<()> {
        self.committed.extend_from_slice(tokens);
        Ok(())
    }

    fn prefill_mtp(&mut self, tokens: &[usize]) -> Result<()> {
        assert!(!self.replay_mtp, "row prefill must retain checkpoints");
        for pair in tokens.windows(2) {
            let h = self.row(pair[0], 0).residual;
            self.history.as_mut().unwrap().push((h, pair[1]));
            self.replay(pair[0])?;
        }
        Ok(())
    }

    fn row(&self, token: usize, offset: usize) -> Row {
        // Diverge from the copied span after two accepted drafts.
        Row {
            argmax: if token == 8 { 90 } else { token as u32 + 1 },
            residual: vec![(self.position() + offset) as f32, token as f32],
            ..Row::default()
        }
    }

    fn ar_steps(&mut self, logits: bool, capture: bool, fold: bool) -> ArSteps<'_> {
        ArSteps {
            session: self,
            logits,
            capture,
            fold,
        }
    }

    fn step(&mut self, token: usize, _: bool, capture: bool) -> Result<Row> {
        let mut row = self.row(token, 0);
        row.layers = capture.then(|| vec![row.residual.clone()]);
        self.replay(token)?;
        Ok(row)
    }

    fn ensure_verifier(&mut self) -> Result<()> {
        Ok(())
    }

    fn verify_replay(&mut self, token: usize) -> Result<Vec<Row>> {
        assert!(self.replay_mtp);
        self.replay_verifications += 1;
        self.verify(&[token])
    }

    fn verify(&mut self, tokens: &[usize]) -> Result<Vec<Row>> {
        self.verify_readback(tokens, true)
    }

    fn verify_after_draft(
        &mut self,
        tokens: &[usize],
        capture: bool,
        prepared: Option<VerifyAhead>,
    ) -> Result<Vec<Row>> {
        if let Some(command) = prepared {
            assert_eq!(tokens.len(), 2);
            assert_eq!(command.position, self.position());
            assert_eq!(command.anchor, tokens[0]);
        }
        self.verify_readback(tokens, capture)
    }

    fn verify_readback(&mut self, tokens: &[usize], capture: bool) -> Result<Vec<Row>> {
        assert_eq!(capture, self.history.is_some());
        assert!(self.pending.is_empty() && tokens.len() <= VERIFY_ROWS);
        assert!(self.position() + tokens.len() <= self.capacity());
        self.pending.extend_from_slice(tokens);
        Ok(tokens
            .iter()
            .enumerate()
            .map(|(i, &t)| self.row(t, i))
            .collect())
    }

    fn accept(&mut self, k: usize) -> Result<()> {
        self.committed.extend_from_slice(&self.pending[..=k]);
        self.pending.clear();
        Ok(())
    }

    fn mtp_rows(&self) -> Option<usize> {
        self.history.as_ref().map(Vec::len)
    }

    fn mtp_step(&mut self, input: MtpInput<'_>, token: usize, _: bool, _: bool) -> Result<Row> {
        let (MtpInput::Host(h) | MtpInput::Resident(h)) = input;
        self.history.as_mut().unwrap().push((h.to_vec(), token));
        Ok(Row::default()) // Always miss so d1 appends one anchor per step.
    }

    fn mtp_draft(
        &mut self,
        input: MtpInput<'_>,
        token: usize,
        logits: bool,
        prepare_verify: bool,
    ) -> Result<(Row, Option<VerifyAhead>)> {
        let mut row = self.mtp_step(input, token, logits, false)?;
        if let Some(map) = self.draft_head.as_ref().filter(|_| !logits) {
            row.argmax = map.global(u32::from(token == 91))?;
        }
        let prepared = prepare_verify.then_some(VerifyAhead {
            position: self.position(),
            anchor: token,
        });
        Ok((row, prepared))
    }

    fn mtp_hidden_buffer(&self) -> Option<&[f32; 2]> {
        // A chained input must be discarded before rebuilding verified pairs.
        self.history.as_ref().map(|_| &[0.0; 2])
    }

    fn mtp_snapshot_raw(&self) -> Result<()> {
        Ok(())
    }

    fn mtp_truncate(&mut self, rows: usize) -> Result<()> {
        self.history.as_mut().unwrap().truncate(rows);
        Ok(())
    }

    fn mtp_rebuild(&mut self, pairs: &[(&[f32], usize)], _: Option<usize>) -> Result<()> {
        for &(h, token) in pairs {
            self.history.as_mut().unwrap().push((h.to_vec(), token));
        }
        Ok(())
    }
}

#[test]
fn refused_tree_keeps_greedy_tokens_and_verified_history() -> Result<()> {
    let guard = crate::MemoryGuard::from_limits(
        true,
        crate::MemoryLimits {
            static_cap: Some(1),
            host_memory: None,
            headroom_bytes: 0,
            metal_cap: None,
        },
        std::sync::Arc::new(|| Some(0)),
    );
    let options = SpecOptions {
        suffix: Some(crate::runtime_flags::DEFAULT_SUFFIX_PARAMS),
        suffix_guard: Some(&guard),
        ..Default::default()
    };
    for depth in [0, 1] {
        let fresh = || FlashNextSession {
            history: (depth > 0).then(Vec::new),
            ..Default::default()
        };
        let mut baseline = fresh();
        let reference = generate_speculative(
            &mut baseline,
            PROMPT,
            10,
            depth,
            &[],
            &SpecOptions::default(),
        )?;
        let mut session = fresh();
        let mut streamed = Vec::new();
        let run = generate_speculative_streaming(
            &mut session,
            PROMPT,
            10,
            depth,
            &[],
            &options,
            |token, _| {
                streamed.push(token);
                true
            },
        )?;
        assert_eq!(streamed, reference.tokens);
        assert_eq!(run.tokens, reference.tokens);
        assert_eq!(session.committed, baseline.committed);
        assert_eq!(session.history, baseline.history);
        assert!(!session.replay_mtp);
        assert!(!run.cycles.is_empty());
        assert!(run.cycles.iter().all(|c| !c.suffix && c.depth <= depth));
    }
    Ok(())
}

#[test]
fn suffix_and_hybrid_match_ar_and_rebuild_the_d1_history() -> Result<()> {
    for stop in [&[][..], &[8][..]] {
        let mut ar = FlashNextSession::default();
        let reference = speculative::generate_ar(&mut ar, PROMPT, 10, stop)?;
        let with_mtp = || FlashNextSession {
            history: Some(Vec::new()),
            ..Default::default()
        };
        let mut mtp = with_mtp();
        generate_speculative(&mut mtp, PROMPT, 10, 1, stop, &SpecOptions::default())?;
        for depth in [0, 1] {
            let mut session = if depth == 0 {
                FlashNextSession::default()
            } else {
                with_mtp()
            };
            let mut streamed = Vec::new();
            let options = SpecOptions {
                suffix: Some(crate::runtime_flags::DEFAULT_SUFFIX_PARAMS),
                ..Default::default()
            };
            let run = generate_speculative_streaming(
                &mut session,
                PROMPT,
                10,
                depth,
                stop,
                &options,
                |token, _| {
                    streamed.push(token);
                    true
                },
            )?;
            assert_eq!(streamed, reference.tokens);
            assert_eq!(run.tokens, reference.tokens);
            assert_eq!(session.committed, ar.committed);
            assert!(run.cycles[0].suffix);
            assert_eq!(run.accepted[0], if stop.is_empty() { 2 } else { 1 });
            if stop.is_empty() {
                assert!(!run.cycles[1].suffix);
            }
            if depth == 0 {
                assert!(run.residuals.is_empty());
            } else {
                assert_eq!(run.residuals, reference.residuals);
                assert_eq!(session.history, mtp.history);
            }
        }
    }
    Ok(())
}

#[test]
fn hybrid_verifies_full_vocab_then_chains_compact_mtp_like_plain_mtp() -> Result<()> {
    let run = |suffix| -> Result<_> {
        let mut session = FlashNextSession {
            draft_head: Some(DraftVocab::from_ranked(vec![91, 92], 100, 92)?),
            history: Some(Vec::new()),
            ..Default::default()
        };
        let options = SpecOptions {
            suffix,
            ..Default::default()
        };
        let output = generate_speculative(&mut session, PROMPT, 7, 2, &[], &options)?;
        Ok((output, session.history))
    };
    let (plain, history) = run(None)?;
    let (hybrid, rebuilt) = run(Some(crate::runtime_flags::DEFAULT_SUFFIX_PARAMS))?;
    // Neither the copied 7 and 8 nor the correction 90 is in the draft map.
    // The fallback must then map both the host and resident predictions.
    assert_eq!(hybrid.tokens, [6, 7, 8, 90, 91, 92, 93]);
    assert_eq!(hybrid.tokens, plain.tokens);
    assert_eq!(plain.accepted, [0, 0, 0, 2]);
    assert_eq!(hybrid.accepted, [2, 2]);
    assert!(hybrid.cycles[0].suffix && !hybrid.cycles[1].suffix);
    assert_eq!(rebuilt, history);
    Ok(())
}

#[test]
fn moe_decode_uses_requested_depth_even_for_a_short_last_cycle() -> Result<()> {
    for (depth, suffix, compact, fold) in [
        (0, false, false, true),
        (1, false, false, true),
        (2, false, false, false),
        (1, false, true, false),
        (0, true, false, false),
        (1, true, false, false),
    ] {
        let mut session = FlashNextSession {
            history: (depth > 0).then(Vec::new),
            draft_head: compact
                .then(|| DraftVocab::from_ranked(vec![91, 92], 100, 92))
                .transpose()?,
            ..Default::default()
        };
        let options = SpecOptions {
            suffix: suffix.then_some(crate::runtime_flags::DEFAULT_SUFFIX_PARAMS),
            ..Default::default()
        };
        let run = generate_speculative(&mut session, PROMPT, 3, depth, &[], &options)?;
        assert_eq!(run.tokens.len(), 3);
        assert!(run.cycles.iter().all(|c| c.depth <= 1));
        assert_eq!(
            session.fold_requests > 0,
            fold,
            "depth={depth} suffix={suffix} compact={compact}"
        );
    }
    Ok(())
}

#[test]
fn legacy_prompt_ends_with_one_decode_verification(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    const CHILD: &str = "SARAGOSSA_TEST_LEGACY_PROMPT";
    if crate::runtime_flags::env_var_os_exact(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "qwen4_generation::suffix_loop::legacy_prompt_ends_with_one_decode_verification",
            ])
            .env(CHILD, "1")
            .env("SARAGOSSA_QWEN4_PREFILL_FAST", "0")
            .env("SARAGOSSA_QWEN4_PREFILL_PROFILE", "1")
            .env("SARAGOSSA_RUST_DECODE_PROFILE", "0")
            .env_remove("SARAGOSSA_TRACE_CHROME")
            .status()?;
        assert!(status.success());
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("trace.json");
    let mut session = FlashNextSession {
        trace: crate::chrome_trace::flash::Tracing::configured(Some(&path), false, || {
            serde_json::json!({})
        }),
        history: Some(Vec::new()),
        ..Default::default()
    };
    let run = generate_speculative(&mut session, PROMPT, 1, 1, &[], &SpecOptions::default())?;
    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let snapshot = &doc["traceEvents"][0];
    assert_eq!(snapshot["name"], "accelerations");
    assert_eq!(snapshot["args"]["mtp_depth"]["value"], 1);
    assert!(snapshot["args"]["prompt_sha256"].is_string());
    assert_eq!(session.replay_verifications, PROMPT.len() - 1);
    assert_eq!(session.committed, PROMPT);
    assert_eq!(run.tokens, [6]);
    Ok(())
}
