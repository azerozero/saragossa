//! Two-token DFlash prompt diagnostics. Only the target checkpoint is needed.

use super::*;
use crate::metal_backend::row_trace::{self, Capture, Layer};
use crate::qwen4_exp::math::relative_error;
use serde_json::json;
use std::io::{BufWriter, Write};
use std::process::{Command, Stdio};

mod oracle;
mod trace;

type Diagnostic = std::result::Result<(), Box<dyn std::error::Error>>;
const CHILD: &str = "SARAGOSSA_TEST_DFLASH_TAPS_ARM";
const REFERENCE: &str = "SARAGOSSA_TEST_DFLASH_TAPS_REFERENCE";
const IDS: [usize; 2] = [1, 2];
const HIDDEN: usize = 2048;
const WIDTH: usize = 5 * HIDDEN;
const K: usize = 8;

fn children(test: &str, arms: &[&str]) -> Diagnostic {
    let dir = tempfile::tempdir()?;
    let (_, module) = module_path!()
        .split_once("::")
        .expect("invariant: nested test module");
    for arm in arms {
        let mut cmd = Command::new(std::env::current_exe()?);
        cmd.args([
            "--exact",
            &format!("{module}::{test}"),
            "--include-ignored",
            "--nocapture",
            "--test-threads=1",
        ]);
        // Clear inherited kernel overrides, including the legacy aliases. The
        // two FAST processes must differ only in the explicit COOP override.
        for (name, _) in std::env::vars_os() {
            if name.to_str().is_some_and(|n| {
                n.strip_prefix("SARAGOSSA_")
                    .or_else(|| n.strip_prefix("RETI_"))
                    .is_some_and(|k| k.starts_with("QWEN4_") || k.starts_with("RUST_"))
            }) {
                cmd.env_remove(name);
            }
        }
        cmd.env(CHILD, arm)
            .env(REFERENCE, dir.path().join("reference.json"))
            .env("SARAGOSSA_QWEN4_PREFILL_FAST", "1");
        match *arm {
            "exact" => {
                cmd.env("SARAGOSSA_QWEN4_PREFILL_FAST", "0")
                    .env("SARAGOSSA_QWEN4_PREFILL_ROWS", "16")
                    .env("SARAGOSSA_QWEN4_QSA_DENSE_STEEL", "0");
            }
            "fast_no_coop" => {
                cmd.env("SARAGOSSA_QWEN4_PREFILL_COOP", "0");
            }
            "fast" => {}
            _ => unreachable!(),
        }
        let output = cmd.stderr(Stdio::inherit()).output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{arm}: {stdout}"
        );
    }
    Ok(())
}

// Exercise the exact child filter and process-wide flag resolution without
// opening the target or creating a Metal device.
#[test]
fn cpu_arm_isolation() -> Diagnostic {
    let Ok(arm) = std::env::var(CHILD) else {
        return children("cpu_arm_isolation", &["exact", "fast", "fast_no_coop"]);
    };
    assert_eq!(runtime_flags::qwen4_prefill_fast(), arm != "exact");
    assert_eq!(
        runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_COOP").as_deref(),
        (arm == "fast_no_coop").then_some("0")
    );
    assert_eq!(
        runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_ROWS").as_deref(),
        (arm == "exact").then_some("16")
    );
    assert_eq!(
        runtime_flags::env_flag("SARAGOSSA_QWEN4_QSA_DENSE_STEEL", true),
        arm != "exact"
    );
    Ok(())
}

fn session(arm: &str) -> Result<FlashNextSession> {
    assert_eq!(runtime_flags::qwen4_prefill_fast(), arm != "exact");
    let directory = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or_else(|| InferError::Config("SARAGOSSA_QWEN4EXP_DIR is required".into()))?;
    let mut checkpoint = Qwen4ExpCheckpoint::open(&directory)?;
    let c = &mut checkpoint.config;
    c.mtp_layers = 0;
    assert_eq!((c.hidden, c.top_k), (HIDDEN, K));
    assert_eq!(
        crate::qwen4_exp::dflash_capture_layers(&TARGET_TAPS, c.layer_kinds.len())?,
        [20, 24, 28, 32, 36]
    );
    let mut session = FlashNextSession::open(checkpoint, IDS.len(), None)?;
    session.enable_dflash_taps(&TARGET_TAPS)?;
    Ok(session)
}

fn batch(session: &mut FlashNextSession, arm: &str) -> Result<Tensor> {
    let before = row_trace::grouped_calls();
    let taps = session.prefill_dflash_taps(&IDS)?;
    assert_eq!(taps.shape(), &[IDS.len(), WIDTH]);
    assert_eq!(session.guarded_chunk_rows, IDS.len());
    let layers = session.draft_target().config.layer_kinds.len();
    assert_eq!(
        row_trace::grouped_calls() - before,
        if arm == "fast" { layers } else { 0 },
        "{arm}: unexpected grouped MoE dispatch count (FAST requires MPP)"
    );
    Ok(taps)
}

#[derive(serde::Serialize)]
struct Delta {
    differing_bits: u64,
    relative_l2: f64,
    max_abs: f64,
}

fn delta(actual: &[f32], reference: &[f32]) -> Delta {
    assert_eq!(actual.len(), reference.len());
    assert!(actual.iter().chain(reference).all(|x| x.is_finite()));
    let differing_bits = actual
        .iter()
        .zip(reference)
        .map(|(x, y)| u64::from((x.to_bits() ^ y.to_bits()).count_ones()))
        .sum();
    let (relative_l2, max_abs) = relative_error(actual, reference);
    Delta {
        differing_bits,
        relative_l2,
        max_abs,
    }
}

#[test]
#[ignore = "real weights and Metal with MPP: SARAGOSSA_QWEN4EXP_DIR"]
fn fast_taps_vs_replay() -> Diagnostic {
    let Ok(arm) = std::env::var(CHILD) else {
        return children("fast_taps_vs_replay", &["exact", "fast", "fast_no_coop"]);
    };
    let mut session = session(&arm)?;
    let packed = batch(&mut session, &arm)?;
    session.reset()?;
    let mut bits = 0;
    for (row, id) in IDS.into_iter().enumerate() {
        // Keep the first token's recurrent state and KV for row 1.
        let replay = session.prefill_dflash_taps(&[id])?;
        assert_eq!(replay.shape(), &[1, WIDTH]);
        let (x, y) = (packed.row_slice(row)?, replay.data());
        let diff = delta(x, y);
        bits += diff.differing_bits;
        let max_relative_error = x
            .iter()
            .zip(y)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() / f64::from(b).abs().max(1e-30))
            .fold(0.0, f64::max);
        let max_tap_relative_l2 = x
            .chunks_exact(HIDDEN)
            .zip(y.chunks_exact(HIDDEN))
            .map(|(a, b)| relative_error(a, b).0)
            .fold(0.0, f64::max);
        eprintln!(
            "{}",
            json!({"event": "taps_vs_replay", "arm": arm, "row": row,
            "delta": diff, "max_relative_error": max_relative_error,
            "max_tap_relative_l2": max_tap_relative_l2})
        );
    }
    if arm == "fast_no_coop" {
        assert_eq!(bits, 0, "FAST without COOP must match replay bit for bit");
    }
    Ok(())
}

#[test]
#[ignore = "real weights and Metal with MPP: SARAGOSSA_QWEN4EXP_DIR"]
fn fast_taps_layer_trace() -> Diagnostic {
    let Ok(arm) = std::env::var(CHILD) else {
        return children("fast_taps_layer_trace", &["fast_no_coop", "fast"]);
    };
    let path = std::env::var_os(REFERENCE).expect("invariant: reference file in child");
    let mut session = session(&arm)?;
    let mode = if arm == "fast" {
        Capture::FreeWithSwiGlu
    } else {
        Capture::Free
    };
    let (taps, free) = row_trace::capture(mode, || batch(&mut session, &arm))?;
    assert_eq!(free.len(), session.draft_target().config.layer_kinds.len());
    trace::check_taps(&arm, &free, &taps)?;
    if arm == "fast_no_coop" {
        // Children run serially so the two checkpoints never coexist on Metal.
        let mut file = BufWriter::new(std::fs::File::create_new(path)?);
        serde_json::to_writer(&mut file, &free)?;
        file.flush()?;
        return Ok(());
    }
    let reference: Vec<Layer> = serde_json::from_slice(&std::fs::read(path)?)?;
    assert_eq!(reference.len(), free.len());
    session.reset()?;
    let (forced_taps, forced) =
        row_trace::capture(Capture::Forced(&reference), || batch(&mut session, &arm))?;
    assert_eq!(forced.len(), free.len());
    trace::check_taps("fast_forced", &forced, &forced_taps)?;
    session.reset()?;
    let (restored, ordinary) = row_trace::capture(Capture::Free, || batch(&mut session, &arm))?;
    // The last tap precedes several MoE layers. Check the instrumented
    // epilogue against the ordinary kernel all the way through the trunk.
    assert_eq!(ordinary.len(), free.len());
    for (index, (plain, traced)) in ordinary.iter().zip(&free).enumerate() {
        for name in ["moe_hc", "ids", "down"] {
            assert!(
                plain[name] == traced[name],
                "SwiGLU trace changed {name} at layer {index}"
            );
        }
    }
    trace::compare(session.draft_target(), &reference, &free, &forced)?;
    assert_eq!(
        delta(restored.data(), taps.data()).differing_bits,
        0,
        "restored free routing"
    );
    Ok(())
}
