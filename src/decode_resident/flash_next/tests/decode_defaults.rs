//! Token identity alone cannot detect a lost fold or a serial fallback.

use super::super::speculative::{generate_speculative, SpecOptions};
use super::super::FlashNextGenerator;
use super::{moe_decode::folded, shared_u8::capture, DiagResult};
use crate::qwen_loader::qwen4_exp::{fixture, Qwen4ExpCheckpoint};
use crate::{runtime_flags, GenerationOptions, Result};
use std::path::Path;

const PROMPT: &[usize] = &[1, 2, 3, 4, 5, 6];
const COUNT: usize = 6;

#[test]
#[ignore = "real weights: combined Flash-Next defaults on the full oQ4e-MTP checkpoint"]
fn qwen4_decode_defaults_bitwise() -> DiagResult {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing SARAGOSSA_QWEN4EXP_DIR")?;
    check(&dir, 40)
}

#[test]
#[ignore = "Metal on synthetic Flash-Next weights without the 2048-wide MoE specialization"]
fn qwen4_decode_defaults_fallback_synthetic() -> DiagResult {
    let dir = tempfile::tempdir()?;
    fixture::resident_fixture_with_head(dir.path(), false, 3, true)?;
    // The mini trunk is 64-wide. Declining the fold must preserve recording.
    check(dir.path(), 0)
}

fn check(dir: &Path, folded_layers: usize) -> DiagResult {
    for name in ["SARAGOSSA_QWEN4_MOE_DECODE", "SARAGOSSA_QWEN4_ENCODE_AHEAD"] {
        assert!(
            runtime_flags::env_var_os(name).is_none(),
            "unset {name} and its legacy alias"
        );
    }
    assert_eq!(runtime_flags::qwen4_moe_decode_override(), None);
    assert!(runtime_flags::qwen4_encode_ahead());
    let open = || {
        let checkpoint = Qwen4ExpCheckpoint::open_full(dir)?;
        if folded_layers > 0 {
            assert_eq!(checkpoint.config.layer_kinds.len(), folded_layers);
        }
        FlashNextGenerator::open(checkpoint, PROMPT.len() + COUNT)
    };
    // Cold-open each executor under its actual settings. Release the control
    // and its autoreleased commands before uploading the candidate.
    let reference = runtime_flags::with_qwen4_moe_decode(false, || {
        runtime_flags::with_qwen4_encode_ahead(false, || {
            metal::objc::rc::autoreleasepool(|| streams(&mut open()?, 0, false))
        })
    })?;
    let mut generator = open()?;
    assert_eq!(streams(&mut generator, folded_layers, true)?, reference);
    if folded_layers > 0 {
        // The serial AR and non-prepared verifier must still use folded MoE.
        let serial = runtime_flags::with_qwen4_encode_ahead(false, || {
            streams(&mut generator, folded_layers, false)
        })?;
        assert_eq!(serial, reference);
    }
    Ok(())
}

fn streams(
    generator: &mut FlashNextGenerator,
    folded_layers: usize,
    ahead: bool,
) -> Result<[Vec<usize>; 3]> {
    let mut ar = |temperature| -> Result<_> {
        let options = GenerationOptions {
            temperature,
            ..Default::default()
        };
        let (output, paths) = capture(|| generator.generate(PROMPT, COUNT, &options, 0, |_| true))?;
        assert_eq!(output.tokens.len(), COUNT);
        // The first step records itself. Every later command is a successor.
        assert_eq!(output.timings.decode_tokens, COUNT - 1);
        assert_eq!(
            std::mem::take(&mut generator.session_for_test().prepared_steps),
            [if ahead { COUNT - 1 } else { 0 }, 0]
        );
        let expected = if temperature == 0.0 {
            COUNT * folded_layers
        } else {
            0
        };
        assert_eq!(folded(&paths, 1), expected, "AR temperature={temperature}");
        assert_eq!(folded(&paths, 2), 0);
        Ok(output.tokens)
    };
    let greedy = ar(0.0)?;
    let sampled = ar(0.7)?;

    let session = generator.session_for_test();
    let (mtp, paths) =
        capture(|| generate_speculative(session, PROMPT, COUNT, 1, &[], &SpecOptions::default()))?;
    assert_eq!(mtp.tokens.len(), COUNT);
    // A final depth-zero cycle still appends one MTP history row.
    let pairs = mtp.cycles.iter().filter(|c| c.depth == 1).count();
    assert!(pairs > 0);
    assert_eq!(
        std::mem::take(&mut session.prepared_steps),
        [0, if ahead { pairs } else { 0 }]
    );
    let drafts = if folded_layers > 0 {
        mtp.cycles.len()
    } else {
        0
    };
    assert_eq!(folded(&paths, 1), drafts, "MTP draft");
    assert_eq!(folded(&paths, 2), pairs * folded_layers, "MTP verification");
    Ok([greedy, sampled, mtp.tokens])
}
