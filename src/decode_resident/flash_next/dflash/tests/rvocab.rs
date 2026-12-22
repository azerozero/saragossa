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
