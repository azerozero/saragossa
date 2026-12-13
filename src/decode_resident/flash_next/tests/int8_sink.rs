//! Byte identities of the two sink endpoints on the actual prefill state and
//! the following scored decode step. Test overrides never mutate process env.
use super::{diag_ids, DiagResult, FlashNextSession};
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::runtime_flags::qwen4_int8::{with_mode, with_sink_settings, PrefillInt8, SinkSettings};

fn compare_endpoint(settings: SinkSettings, reference: PrefillInt8) -> DiagResult {
    let dir = crate::runtime_flags::env_var("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("SARAGOSSA_QWEN4EXP_DIR is not set")?;
    let mut ids = diag_ids()?;
    ids.truncate(70);
    if ids.len() < 4 {
        return Err("sink identity needs at least four real prompt ids".into());
    }
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    // Include a short chunk, a chunk boundary, and a nonzero starting position
    // even for the short court prompt. Longer prompts also reach the NA GEMM.
    let rows = if prefix.len() >= 34 {
        32
    } else {
        prefix.len().div_ceil(2)
    };
    type Bits = std::result::Result<(Vec<u32>, Vec<u32>), Box<dyn std::error::Error>>;
    let execute = |selected| -> Bits {
        with_mode(selected, || {
            with_sink_settings(settings, || {
                let mut ckpt = Qwen4ExpCheckpoint::open(std::path::Path::new(&dir))?;
                ckpt.config.mtp_layers = 0;
                let mut session =
                    FlashNextSession::open(ckpt, ids.len(), Some(&crate::MemoryGuard::process()))?;
                // Separate invocations exercise absolute positions, not chunk-local
                // offsets, and the per-prefill diagnostic reset.
                session.prefill_with_rows(&prefix[..2], rows)?;
                session.prefill_with_rows(&prefix[2..], rows)?;
                let state = session.state_digest()?.bits;
                let logits = session
                    .step(last, true, false)?
                    .logits
                    .ok_or("missing logits")?;
                Ok((state, logits.into_iter().map(f32::to_bits).collect()))
            })
        })
    };
    let expected = execute(reference)?;
    assert_eq!(
        execute(PrefillInt8::AllExactG64DxKeepSink)?,
        expected,
        "sink endpoint differs from {reference:?}"
    );
    Ok(())
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DIAG_IDS; GPU/CPU lock required"]
fn qwen4_int8_sink_disabled_byte_equal_keep() -> DiagResult {
    compare_endpoint(SinkSettings::default(), PrefillInt8::AllExactG64DxKeep)
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DIAG_IDS; GPU/CPU lock required"]
fn qwen4_int8_sink_all_rows_byte_equal_off() -> DiagResult {
    compare_endpoint(
        SinkSettings {
            n0: usize::MAX,
            theta: f32::INFINITY,
        },
        PrefillInt8::Off,
    )
}

/// Every row with a nonzero input is selected by the ratio test (absmax/rms >= 1),
/// so the per-row mask and select path, not the whole-chunk bypass, must give
/// back the flag-off bytes for dense and routed GEMMs.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DIAG_IDS; GPU/CPU lock required"]
fn qwen4_int8_sink_all_ratio_rows_byte_equal_off() -> DiagResult {
    compare_endpoint(
        SinkSettings {
            n0: 0,
            theta: f32::MIN_POSITIVE,
        },
        PrefillInt8::Off,
    )
}
