//! Diagnostics for the Qwen4 FAST prefill experiments. Both arms share
//! one warm AR engine. Never include a trace or GPU counters in TTFT.

use super::abba::{run, Observation};
use super::{diag_ids, prefill_diag_session, DiagResult};
use crate::test_support::abba::Arm;
use crate::{metal_backend, runtime_flags, Result};
use std::time::Instant;

fn rows() -> std::result::Result<usize, Box<dyn std::error::Error>> {
    let rows = runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_ROWS")
        .unwrap_or_else(|| "2048".into())
        .parse()?;
    assert!(rows >= 3);
    Ok(rows)
}

#[test]
#[ignore = "real weights and diagnostic IDs, cold-prefix TTFT or per-block profile"]
fn qwen4_dn_abba() -> DiagResult {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing Qwen4 checkpoint")?;
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let rows = rows()?.min(prefix.len());
    let candidate = runtime_flags::qwen4_dn_requested();
    assert!(runtime_flags::qwen4_prefill_fast() && candidate != [false; 2]);
    assert!(
        !runtime_flags::qwen4_prefill_profile() && !runtime_flags::trace_dispatch_path_enabled()
    );
    let profiled = super::super::profile::profile_requested();
    assert!(profiled || !runtime_flags::decode_profile_enabled());
    let mut session = prefill_diag_session(&dir, ids.len())?;
    let layers = session.deltanet_and_moe().linear.len();
    assert!(layers > 0 && rows >= 3);
    println!(
        "DN n={} rows={rows} layers={layers} B [scan, prework]={candidate:?}",
        ids.len()
    );
    // Warm both routes and count their actual dispatches before the timed ABBA.
    run(
        &ids,
        if profiled { "dn-profile" } else { "ar-dn" },
        1,
        false,
        |slot| {
            let arm = usize::from(slot.arm == Arm::B);
            let mut counts = serde_json::Map::new();
            let flags = if arm == 0 { [false; 2] } else { candidate };
            assert_eq!(session.profiler_mut().is_some(), profiled);
            if let Some(p) = session.profiler_mut() {
                p.clear();
            }
            let (token, elapsed) = runtime_flags::with_dn_baseline(arm == 0, || -> Result<_> {
                let start = Instant::now();
                session.begin_prompt(false)?;
                if slot.warm {
                    let paths = metal_backend::capture_dispatch_paths(|| {
                        session.prefill_with_rows(prefix, rows)
                    })?;
                    for (name, enabled, minimum) in [
                        ("dn_pipelined ", flags[0], 2),
                        ("dn_prework ", flags[1], 3),
                        ("dn_norm_gate ", flags[1], 3),
                    ] {
                        let actual = paths.iter().filter(|path| path.starts_with(name)).count();
                        let chunks = prefix.chunks(rows).filter(|c| c.len() >= minimum).count();
                        counts.insert(name.trim().into(), actual.into());
                        assert_eq!(actual, if enabled { layers * chunks } else { 0 }, "{name}");
                    }
                } else {
                    session.prefill_with_rows(prefix, rows)?;
                }
                let step = session.without_profiling(|s| s.step(last, false, false))?;
                Ok((step.argmax, start.elapsed()))
            })?;
            assert_eq!(session.guarded_chunk_rows, rows, "guard changed partition");
            let label = ["A", "B"][arm];
            if let Some(p) = session.profiler_mut().filter(|_| !slot.warm) {
                println!(
                    "{label} invalid_pairs={} valid_pairs={}",
                    p.invalid_pairs(),
                    p.valid_pairs()
                );
                assert!(p.valid_pairs() > 0, "no valid DN timestamps");
                let scale = p.steps() as f64 / ids.len() as f64;
                let report = p.report();
                if let Some(span) = report.wall_ms_per_step.filter(|_| p.invalid_pairs() == 0) {
                    report.print_header(
                        format!(
                            "GPU step wall {span:.6} ms/step, {:.6} ms/token",
                            span * scale
                        ),
                        |line| println!("{label} {line}"),
                    );
                }
                for row in report.rows {
                    println!(
                        "{label} {} {}{}",
                        row.brick.label(),
                        super::super::profile::timing(
                            row.ms_per_step * scale,
                            row.invalid_pairs,
                            "token"
                        ),
                        row.occupancy_suffix(p.stages_enabled(), scale, "token"),
                    );
                    for stage in row.stages {
                        println!("{label} {}", stage.per_token_line(scale));
                    }
                }
            }
            Ok(Observation {
                ttft: elapsed,
                prefill: None,
                first: token,
                rows,
                reused: session.reused_prefix_tokens,
                dispatch: serde_json::json!({"scan": flags[0], "prework": flags[1], "warm_counts": counts}),
            })
        },
    )
}

#[test]
#[ignore = "real Qwen4 weights, M5 NAX projection timings"]
fn qwen4_dn_projection_tiles() -> DiagResult {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing Qwen4 checkpoint")?;
    let rows = rows()?;
    assert!(runtime_flags::qwen4_prefill_fast() && !runtime_flags::decode_profile_enabled());
    let session = prefill_diag_session(&dir, rows)?;
    let (ex, _, _, _) = session.head_parts();
    let parts = session.deltanet_and_moe();
    let (layer, _) = parts.linear.first().ok_or("no DeltaNet layers")?;
    metal_backend::tests::dn_tiles::profile(ex, layer, rows)?;
    Ok(())
}

#[test]
#[ignore = "real Qwen4 weights and diagnostic IDs, both DeltaNet switches requested"]
fn qwen4_dn_exact_control() -> DiagResult {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing Qwen4 checkpoint")?;
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let rows = rows()?.min(prefix.len());
    assert_eq!(
        runtime_flags::qwen4_dn_requested(),
        [true; 2],
        "request both DeltaNet flags"
    );
    runtime_flags::with_qwen4_prefill_fast(false, || -> DiagResult {
        let mut session = prefill_diag_session(&dir, ids.len())?;
        let mut run = |baseline| {
            runtime_flags::with_dn_baseline(baseline, || -> Result<_> {
                session.reset()?;
                let paths = metal_backend::capture_dispatch_paths(|| {
                    session.prefill_with_rows(prefix, rows)
                })?;
                assert!(!paths.iter().any(|path| path.starts_with("dn_")));
                assert_eq!(session.guarded_chunk_rows, rows);
                assert_eq!(session.reused_prefix_tokens, 0);
                let state = session.state_digest()?;
                let logits = session
                    .step(last, true, false)?
                    .logits
                    .expect("invariant: requested logits");
                assert!(logits.iter().all(|v| v.is_finite()));
                Ok((
                    state,
                    logits.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                ))
            })
        };
        let (expected, logits) = run(true)?;
        let (actual, got) = run(false)?;
        assert!(expected == actual, "exact trunk state changed");
        assert!(logits == got, "exact logits changed");
        println!(
            "exact n={} rows={rows} identical state words={} logits={}",
            ids.len(),
            actual.bits.len(),
            got.len()
        );
        Ok(())
    })
}
