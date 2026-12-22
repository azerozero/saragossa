//! Real-checkpoint diagnostics. Only the MTP draft counter splits GPU passes.
//! DFlash uses the normal proposal command's timestamps, including its selector
//! projection but excluding host selection, target verification and rollback.

use super::*;
use crate::decode_resident::flash_next::{
    encoders::Brick,
    profile::StepProfiler,
    speculative::{generate_ar, generate_speculative, SpecOptions},
};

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
            let profile = session.draft_profile.take().expect("draft counters");
            let cycles = output.cycles.len();
            // The final zero-depth cycle still appends its verified MTP pair.
            let steps: usize = output.cycles.iter().map(|c| c.depth.max(1)).sum();
            assert_eq!(profile.steps(), steps as u64);
            assert_eq!(profile.invalid_pairs(), 0);
            let head = profile
                .report()
                .0
                .into_iter()
                .find(|r| r.brick == Brick::LmHead)
                .expect("MTP projection and argmax share the final encoder");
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

use crate::qwen4_generation::draft_vocab::{matches_tokenizer, DraftVocab, VOCAB};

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
        .expect("nine cases")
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
