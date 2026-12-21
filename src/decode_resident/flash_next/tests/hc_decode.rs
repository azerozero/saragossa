//! Decode parity against the separate HC dispatches. A missing device or
//! checkpoint must fail an explicitly requested identity run.

use super::*;
use crate::decode_resident::flash_next::hc::{DOWN_CHUNKS, HC_DECODE_DISPATCHES, INJECT_CHUNKS};
use crate::decode_resident::flash_next::session::StepOutput;
use crate::runtime_flags::with_qwen4_hc_decode_fusion;

fn take_counts() -> (usize, usize) {
    HC_DECODE_DISPATCHES.with(|counts| counts.take())
}

fn assert_bits(label: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len(), "{label}");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(a.is_finite(), "{label}[{i}] is nonfinite");
        assert_eq!(a.to_bits(), b.to_bits(), "{label}[{i}]");
    }
}

#[test]
#[ignore = "Metal HC identity on synthetic inputs"]
fn hc_decode_fusion_intermediates_bitwise() -> Result<()> {
    let executor = MetalExecutor::new()?;
    let kernels = with_qwen4_hc_decode_fusion(true, || FlashNextKernels::new(executor.device()))?;
    let mut rng = DeterministicF32::new(0x4843_0035);
    // Both checkpoint geometries, the register limit and the wide-group fallback.
    for (hidden, lowrank) in [(2048, 256), (2560, 320), (4096, 64), (4112, 64)] {
        let dims = HcDims {
            hidden,
            hc: 4,
            lowrank,
            eps: 1.0e-6,
        };
        let width = dims.width();
        let weights = HcWeights {
            norm: buffer(&executor, &rng.fill(width, -0.3, 0.3)),
            down: u8_weight(&executor, &mut rng, lowrank, width, 0.02)?.0,
            up: u8_weight(&executor, &mut rng, width, lowrank, 0.05)?.0,
            inject: Some(buffer(&executor, &rng.fill(dims.hc * width, -0.02, 0.02))),
            inject_bf16: None,
        };
        let h = buffer(&executor, &rng.fill(width, -2.0, 2.0));
        let f = buffer(&executor, &rng.fill(hidden, -1.0, 1.0));
        let initial = rng.fill(dims.hc * INJECT_CHUNKS, -1.0, 1.0);
        let run = || -> Result<_> {
            let scratch = HcScratch {
                normed: zeros(&executor, width),
                low: zeros(&executor, lowrank),
                up: zeros(&executor, width),
                inject: buffer(&executor, &initial),
                down_partial: zeros(&executor, lowrank * DOWN_CHUNKS),
            };
            let residual = zeros(&executor, width);
            let x = zeros(&executor, hidden);
            let mut decode = HcDecode::new(&kernels, true);
            let queue = executor.device().new_command_queue();
            let command = queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            take_counts();
            decode.combine(
                &kernels,
                encoder,
                &scratch,
                dims,
                &h,
                &f,
                &residual,
                Some(&weights.norm),
            );
            encode_hc_mix(
                &kernels,
                &executor,
                encoder,
                &weights,
                &scratch,
                dims,
                &residual,
                &x,
                &mut decode,
                #[cfg(feature = "devtools")]
                None,
            )?;
            encoder.end_encoding();
            commit_and_wait(command)?;
            Ok((scratch, residual, x))
        };
        let (old, old_h, old_x) = with_qwen4_hc_decode_fusion(false, run)?;
        assert_eq!(take_counts(), (0, 0));
        let (new, new_h, new_x) = with_qwen4_hc_decode_fusion(true, run)?;
        assert_eq!(take_counts(), (usize::from(hidden <= 4096), 1));
        for (label, got, expected) in [
            ("residual", &new_h, &old_h),
            ("norm", &new.normed, &old.normed),
            ("down partials", &new.down_partial, &old.down_partial),
            ("injection partials", &new.inject, &old.inject),
            ("SiLU", &new.low, &old.low),
            ("up", &new.up, &old.up),
            ("mix", &new_x, &old_x),
        ] {
            let len = (expected.length() / 4) as usize;
            assert_bits(
                label,
                &read_f32_buffer(got, len)?,
                &read_f32_buffer(expected, len)?,
            );
        }
    }
    Ok(())
}

fn assert_step(got: &StepOutput, expected: &StepOutput) {
    assert_eq!(got.argmax, expected.argmax);
    assert!(got.routing.is_some());
    assert_eq!(got.routing, expected.routing);
    assert_bits(
        "logits",
        got.logits.as_deref().expect("invariant: logits requested"),
        expected
            .logits
            .as_deref()
            .expect("invariant: logits requested"),
    );
    let layers = got.layers.as_ref().expect("invariant: layers requested");
    let reference = expected
        .layers
        .as_ref()
        .expect("invariant: layers requested");
    assert_eq!(layers.len(), reference.len());
    for (i, (a, b)) in layers.iter().zip(reference).enumerate() {
        assert_bits(&format!("layer {i}"), a, b);
    }
    let qsa = got.qsa.as_ref().expect("invariant: QSA captures requested");
    let expected_qsa = expected
        .qsa
        .as_ref()
        .expect("invariant: QSA captures requested");
    assert_eq!(qsa.len(), expected_qsa.len());
    for (a, b) in qsa.iter().zip(expected_qsa) {
        assert_eq!(a.is_some(), b.is_some());
        if let (Some((ids, scores)), Some((want_ids, want_scores))) = (a, b) {
            assert_eq!(ids, want_ids);
            assert_bits("QSA scores", scores, want_scores);
        }
    }
}

#[test]
#[ignore = "Metal HC identity with SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn hc_decode_fusion_trunk_and_rollback_bitwise() -> DiagResult {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;

    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty context")?;
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("SARAGOSSA_QWEN4EXP_DIR is not set")?;
    let checkpoint = Qwen4ExpCheckpoint::open(&dir)?;
    let sites = 2 * checkpoint.config.layer_kinds.len();
    let boundary = usize::from(checkpoint.config.ple_layer != 0);
    let guard = crate::MemoryGuard::process();
    let mut session = with_qwen4_hc_decode_fusion(true, || {
        FlashNextSession::open(checkpoint, ids.len() + 2, Some(&guard))
    })?;
    session.prefill(prefix)?;
    let base = session.checkpoint(Some(&guard))?;
    take_counts();
    let reference = with_qwen4_hc_decode_fusion(false, || session.step(last, true, true))?;
    let state = session.state_digest()?;
    let rings = session.raw_ring_bits()?;
    let next = reference.argmax as usize;
    let continuation = with_qwen4_hc_decode_fusion(false, || session.step(next, true, true))?;
    assert_eq!(take_counts(), (0, 0));

    with_qwen4_hc_decode_fusion(true, || -> DiagResult {
        session.restore(&base)?;
        let got = session.step(last, true, true)?;
        assert_eq!(take_counts(), (sites - boundary, sites));
        assert_step(&got, &reference);
        assert!(session.state_digest()? == state);
        assert!(session.raw_ring_bits()? == rings);
        assert_step(&session.step(next, true, true)?, &continuation);
        assert_eq!(take_counts(), (sites - boundary, sites));

        // Reject a divergent second row. Sequential verification is a
        // separate reference path even when the decode flag is enabled.
        session.restore(&base)?;
        session.verify_batched = Some(false);
        let rows = session.verify(&[last, usize::from(next == 0)])?;
        assert_eq!(rows[0].argmax, reference.argmax);
        assert_bits(
            "verified residual",
            &rows[0].residual,
            reference
                .layers
                .as_ref()
                .and_then(|v| v.last())
                .ok_or("missing residual")?,
        );
        session.accept(0)?;
        assert_eq!(take_counts(), (0, 0));
        assert!(session.state_digest()? == state);
        assert!(session.raw_ring_bits()? == rings);
        assert_step(&session.step(next, true, true)?, &continuation);
        assert_eq!(take_counts(), (sites - boundary, sites));
        Ok(())
    })
}
