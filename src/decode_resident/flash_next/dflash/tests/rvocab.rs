//! Real-checkpoint diagnostics. Only the MTP draft counter splits GPU passes.
//! DFlash uses the normal proposal command's timestamps, including its selector
//! projection but excluding host selection, target verification and rollback.

use super::*;
use crate::decode_resident::flash_next::{
    encoders::Brick,
    profile::StepProfiler,
    speculative::{generate_ar, generate_speculative, SpecOptions},
};
use crate::qwen4_generation::draft_vocab::{head_bytes, matches_tokenizer, DraftVocab, VOCAB};

const OUTPUT: usize = 128;

fn open(directory: &Path, capacity: usize) -> Result<FlashNextSession> {
    let mut session = FlashNextSession::open(
        Qwen4ExpCheckpoint::open(directory)?,
        capacity,
        Some(crate::memory_guard::process_memory_guard()),
    )?;
    session.verify_batched = Some(true);
    Ok(session)
}

fn resident_draft(
    session: &mut FlashNextSession,
    directory: &Path,
) -> Result<(DFlashDraft, ResidentDraft)> {
    session.reset()?;
    let draft = session.load_dflash_draft(directory, false)?;
    session.enable_dflash_taps(&draft.info.target_layer_ids)?;
    session.set_dflash_readback(false)?;
    let resident = ResidentDraft::new(session, &draft)?;
    Ok((draft, resident))
}

fn run_dflash(
    session: &mut FlashNextSession,
    draft: &DFlashDraft,
    resident: &mut ResidentDraft,
    prompt: &[usize],
    width: Width,
    profile: &mut impl CycleProfile,
) -> Result<(Qwen4GreedyRun, Qwen4DFlashStats)> {
    session.reset()?;
    resident.reset()?;
    generate_profiled(
        session,
        draft,
        prompt,
        OUTPUT,
        Some(resident),
        Options {
            width,
            ..Options::default()
        },
        profile,
        |_| true,
    )
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DFLASH_DIR"]
fn qwen4_draft_gpu_timing() -> Result<()> {
    with_exact_dflash(|| {
        assert_eq!(runtime_flags::qwen4_draft_vocab(), None);
        let (directory, draft_dir) = directories()?;
        let (_, prompt) = prompts(&directory)?.remove(1);
        let mut session = open(&directory, prompt.len() + OUTPUT)?;
        let ar = generate_ar(&mut session, &prompt, OUTPUT, &[])?;
        for depth in [1, 2] {
            let run = |s: &mut FlashNextSession| {
                generate_speculative(s, &prompt, OUTPUT, depth, &[], &SpecOptions::default())
            };
            run(&mut session)?;
            session.draft_profile = Some(StepProfiler::new(session.head_parts().0.device())?);
            let output = run(&mut session)?;
            assert_eq!(output.tokens, ar.tokens);
            let profile = session
                .draft_profile
                .take()
                .expect("invariant: draft counters were installed before the run");
            let cycles = output.cycles.len();
            // The final zero-depth cycle still appends its verified MTP pair.
            let steps: usize = output.cycles.iter().map(|c| c.depth.max(1)).sum();
            assert_eq!(profile.steps(), steps as u64);
            assert_eq!(profile.invalid_pairs(), 0);
            let head = profile
                .report()
                .rows
                .into_iter()
                .find(|r| r.brick == Brick::LmHead)
                .expect("invariant: MTP projection and argmax share the final encoder");
            assert!(head.ms_per_step > 0.0 && cycles > 0);
            eprintln!(
                "rvocab_gpu mode=mtp-d{depth} cycles={cycles} steps={steps} head_argmax_ms_per_cycle={:.6}",
                head.ms_per_step * steps as f64 / cycles as f64,
            );
        }
        let (draft, mut resident) = resident_draft(&mut session, &draft_dir)?;
        for width in [Width::Eight, Width::Adaptive] {
            run_dflash(&mut session, &draft, &mut resident, &prompt, width, &mut ())?;
            let mut profile = DFlashProfiler::default();
            let (output, stats) = run_dflash(
                &mut session,
                &draft,
                &mut resident,
                &prompt,
                width,
                &mut profile,
            )?;
            assert_eq!(output.tokens, ar.tokens);
            let ms = profile.proposal_gpu_ms();
            assert!(ms.is_finite() && ms > 0.0);
            eprintln!(
                "rvocab_gpu mode=dflash-{width:?} cycles={} proposal_ms_per_cycle={ms:.6}",
                stats.cycles,
            );
        }
        Ok(())
    })
}

struct Case {
    label: &'static str,
    ids: Vec<usize>,
}

// Held out from both calibration sources. Keep thought tags closed so the
// language of the answer is observable within the same short output budget.
fn cases(directory: &Path) -> Result<Vec<Case>> {
    assert!(matches_tokenizer(directory), "ranking/tokenizer mismatch");
    let tokenizer =
        Qwen4Tokenizer::from_dir(directory).map_err(|e| InferError::Config(e.to_string()))?;
    let chat = Qwen4ChatEncoder::new(&tokenizer);
    let options = ChatOptions {
        enable_thinking: Some(false),
        add_generation_prompt: true,
        ..ChatOptions::default()
    };
    [
        ("code-en", "Implement an LRU cache in Python. Explain eviction in comments."),
        ("code-fr", "Écris une fonction Rust qui fusionne deux listes triées. Commente les cas limites en français."),
        ("code-zh", "用 JavaScript 实现二分查找，返回第一个匹配的下标。用中文注释并给出测试。"),
        ("prose-en", "Describe the last trip of a ferry before a new bridge opens, from the captain's point of view."),
        ("prose-fr", "Raconte en français la journée d’une horlogère qui restaure la pendule d’une gare de montagne."),
        ("prose-zh", "请用中文写一篇短文，描写老街上的一家书店在春雨过后重新开门的情景。"),
        ("math-en", "Prove by induction that the sum of the first n odd integers is n squared. Explain the base case."),
        ("math-fr", "Un sac contient cinq billes rouges et trois vertes. Calcule en détaillant la probabilité de tirer deux couleurs différentes sans remise."),
        ("math-zh", "已知等比数列的第二项为6，第五项为162，求公比和前六项的和。请用中文说明推导过程。"),
    ].into_iter().map(|(label, text)| {
        let ids = chat.render_tokens(&[serde_json::json!({"role":"user","content":text})], None, &options)
            .map_err(|e| InferError::Config(e.to_string()))?;
        Ok(Case { label, ids: ids.into_iter().map(|id| id as usize).collect() })
    }).collect()
}

struct Trial {
    tokens: Vec<usize>,
    cycles: usize,
    accepted: usize,
    decode: Duration,
}

impl Trial {
    fn check(&self, ar: &[usize]) {
        assert_eq!(self.tokens, ar);
        assert_eq!(self.cycles + self.accepted, OUTPUT - 1);
    }

    fn print_acceptance(&self, label: &str, mode: &str, k: usize, covered: usize) {
        let drafts = self.accepted as f64 / self.cycles as f64;
        eprintln!(
            "rvocab_accept case={label} mode={mode} k={k} cycles={} accepted={} accepted_drafts_per_cycle={drafts:.5} tokens_per_cycle={:.5} ar_covered={covered}/{OUTPUT} identity=ok",
            self.cycles, self.accepted, 1.0 + drafts,
        );
    }
}

enum Drafter {
    Mtp(usize),
    DFlash(Box<(DFlashDraft, ResidentDraft)>),
}

impl Drafter {
    fn label(&self) -> &'static str {
        match self {
            Self::Mtp(1) => "mtp-d1",
            Self::Mtp(_) => "mtp-d2",
            Self::DFlash(_) => "dflash-adaptive",
        }
    }

    fn run(
        &mut self,
        session: &mut FlashNextSession,
        prompt: &[usize],
        mask: Option<&[bool]>,
    ) -> Result<Trial> {
        match self {
            Self::Mtp(depth) => {
                let out = generate_speculative(
                    session,
                    prompt,
                    OUTPUT,
                    *depth,
                    &[],
                    &SpecOptions {
                        draft_vocab: mask,
                        ..SpecOptions::default()
                    },
                )?;
                Ok(Trial {
                    cycles: out.accepted.len(),
                    accepted: out.accepted.iter().sum(),
                    tokens: out.tokens,
                    // Both timers include the prompt's final target step.
                    decode: out.decode - out.first_step,
                })
            }
            Self::DFlash(pair) => {
                let (draft, resident) = pair.as_mut();
                resident.draft_vocab = mask.map(<[bool]>::to_vec);
                let (run, stats) =
                    run_dflash(session, draft, resident, prompt, Width::Adaptive, &mut ())?;
                Ok(Trial {
                    cycles: stats.cycles,
                    accepted: stats.accepted,
                    tokens: run.tokens,
                    decode: run.decode - run.first_step,
                })
            }
        }
    }
}

fn for_each_case(
    mut visit: impl FnMut(&mut FlashNextSession, &mut Drafter, &Case, &[usize]) -> Result<()>,
) -> Result<()> {
    let (directory, draft_dir) = directories()?;
    let cases = cases(&directory)?;
    let capacity = cases
        .iter()
        .map(|case| case.ids.len())
        .max()
        .expect("invariant: the evaluation suite contains nine cases")
        + OUTPUT;
    let mut session = open(&directory, capacity)?;
    let mut references = Vec::new();
    for case in &cases {
        let ar = generate_ar(&mut session, &case.ids, OUTPUT, &[])?.tokens;
        for depth in [1, 2] {
            visit(&mut session, &mut Drafter::Mtp(depth), case, &ar)?;
        }
        references.push(ar);
    }
    // Exercise DFlash's trunk-only loader too, with no retained MTP weights.
    drop(session);
    let mut checkpoint = Qwen4ExpCheckpoint::open(&directory)?;
    checkpoint.config.mtp_layers = 0;
    let mut session = FlashNextSession::open(
        checkpoint,
        capacity,
        Some(crate::memory_guard::process_memory_guard()),
    )?;
    session.verify_batched = Some(true);
    let mut dflash = Drafter::DFlash(Box::new(resident_draft(&mut session, &draft_dir)?));
    for (case, ar) in cases.iter().zip(references) {
        visit(&mut session, &mut dflash, case, &ar)?;
    }
    Ok(())
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DFLASH_DIR"]
fn qwen4_draft_vocab_acceptance() -> Result<()> {
    with_exact_dflash(|| {
        assert_eq!(runtime_flags::qwen4_draft_vocab(), None);
        for_each_case(|session, drafter, case, ar| {
            let c = &session.draft_target().config;
            let (vocab, eos) = (c.vocab, c.eos);
            assert_eq!(vocab, VOCAB);
            for k in [VOCAB, 64_000, 32_000, 16_000] {
                let mask = (k != VOCAB)
                    .then(|| DraftVocab::new(k, vocab, eos))
                    .transpose()?
                    .map(|map| map.mask());
                let covered = ar
                    .iter()
                    .filter(|&&id| mask.as_ref().is_none_or(|m| m[id]))
                    .count();
                let trial = drafter.run(session, &case.ids, mask.as_deref())?;
                trial.check(ar);
                trial.print_acceptance(case.label, drafter.label(), k, covered);
            }
            Ok(())
        })
    })
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DFLASH_DIR and SARAGOSSA_QWEN4_DRAFT_VOCAB=64000 or 32000"]
fn qwen4_draft_vocab_identity_abba() -> Result<()> {
    let k = runtime_flags::qwen4_draft_vocab().ok_or_else(|| {
        InferError::Config("set SARAGOSSA_QWEN4_DRAFT_VOCAB to 64000 or 32000".into())
    })?;
    assert!(!crate::decode_resident::flash_next::profile::profile_requested());
    with_exact_dflash(|| {
        for_each_case(|session, drafter, case, ar| {
            let head = session
                .draft_head
                .as_ref()
                .expect("invariant: the evaluation checkpoint supports the requested compact head");
            assert_eq!(head.map.ids().len(), k);
            let bytes = head.allocated_bytes();
            assert!((head_bytes(k)..=110_000_000).contains(&bytes));
            let mut parked = session.draft_head.take();
            // Project the full head and mask before selection. Keep the oracle
            // independent of the gathered rows and outside the timed sequence.
            let c = &session.draft_target().config;
            let mask = DraftVocab::new(k, c.vocab, c.eos)?.mask();
            let oracle = drafter.run(session, &case.ids, Some(&mask))?;
            oracle.check(ar);
            let mut warm_cycles = [0; 2];
            let mut seconds = [0.0; 2];
            // Retain one allocation across both arms. Every call resets both
            // histories. Neither model loading nor prompt work enters the rate.
            for (index, reduced) in [false, true, false, true, true, false]
                .into_iter()
                .enumerate()
            {
                let arm = usize::from(reduced);
                if reduced {
                    session.draft_head = parked.take();
                }
                let trial = drafter.run(session, &case.ids, None)?;
                trial.check(ar);
                if reduced {
                    let head = session
                        .draft_head
                        .take()
                        .expect("invariant: the compact arm retained its head");
                    assert!(head.used.replace(false), "no compact proposal was used");
                    assert_eq!(
                        (trial.cycles, trial.accepted),
                        (oracle.cycles, oracle.accepted),
                        "compact and masked proposals diverged for {} {} k={k}",
                        case.label,
                        drafter.label(),
                    );
                    parked = Some(head);
                }
                if index < 2 {
                    warm_cycles[arm] = trial.cycles;
                } else {
                    assert_eq!(warm_cycles[arm], trial.cycles, "cycle count changed");
                    seconds[arm] += trial.decode.as_secs_f64();
                }
                let rate = (OUTPUT - 1) as f64 / trial.decode.as_secs_f64();
                assert!(rate.is_finite() && rate > 0.0);
                eprintln!(
                    "rvocab_run case={} mode={} k={k} phase={} arm={} cycles={} accepted={} tok_s={rate:.4} identity=ok",
                    case.label, drafter.label(), if index < 2 { "warmup" } else { "abba" },
                    if reduced { "B" } else { "A" }, trial.cycles, trial.accepted,
                );
            }
            session.draft_head = parked;
            eprintln!(
                "rvocab_abba case={} mode={} k={k} head_bytes={bytes} mask_cycles={} mask_accepted={} full_tok_s={:.4} compact_tok_s={:.4} ratio={:.6} identity=ok",
                case.label, drafter.label(), oracle.cycles, oracle.accepted,
                2.0 * (OUTPUT - 1) as f64 / seconds[0],
                2.0 * (OUTPUT - 1) as f64 / seconds[1], seconds[0] / seconds[1],
            );
            Ok(())
        })
    })
}
