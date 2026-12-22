//! Diagnostics for the Qwen4 FAST prefill experiments. Both arms share
//! one warm AR engine. Never include a trace or GPU counters in TTFT.

use super::{diag_ids, prefill_diag_session, DiagResult};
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
    let mut totals = [0.0; 2];
    let mut first = [None; 2];
    println!(
        "DN n={} rows={rows} layers={layers} B [scan, prework]={candidate:?}",
        ids.len()
    );
    // Warm both routes and count their actual dispatches before the timed ABBA.
    for (i, arm) in [0, 1, 0, 1, 1, 0].into_iter().enumerate() {
        let flags = if arm == 0 { [false; 2] } else { candidate };
        assert_eq!(session.profiler_mut().is_some(), profiled);
        if let Some(p) = session.profiler_mut() {
            p.clear();
        }
        let (token, elapsed) = runtime_flags::with_dn_baseline(arm == 0, || -> Result<_> {
            let start = Instant::now();
            session.begin_prompt(false)?;
            if i < 2 {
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
                    assert_eq!(actual, if enabled { layers * chunks } else { 0 }, "{name}");
                }
            } else {
                session.prefill_with_rows(prefix, rows)?;
            }
            let step = session.without_profiling(|s| s.step(last, false, false))?;
            Ok((step.argmax, start.elapsed().as_secs_f64()))
        })?;
        assert_eq!(session.reused_prefix_tokens, 0);
        assert_eq!(session.guarded_chunk_rows, rows, "guard changed partition");
        assert_eq!(
            *first[arm].get_or_insert(token),
            token,
            "unstable first token within arm"
        );
        if i < 2 {
            continue;
        }
        let label = ["A", "B"][arm];
        if let Some(p) = session.profiler_mut() {
            assert_eq!(p.invalid_pairs(), 0);
            let scale = p.steps() as f64 / ids.len() as f64;
            let report = p.report();
            if let Some(span) = report.wall_ms_per_step {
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
                    "{label} {} {:.6} ms/token{}",
                    row.brick.label(),
                    row.ms_per_step * scale,
                    row.occupancy_suffix(p.stages_enabled(), scale, "token"),
                );
                for stage in row.stages {
                    println!("{label} {}", stage.per_token_line(scale));
                }
            }
        } else {
            println!(
                "{label} TTFT {elapsed:.6} s, {:.1} tok/s, first={token}",
                ids.len() as f64 / elapsed
            );
            totals[arm] += elapsed;
        }
    }
    if !profiled {
        let [a, b] = totals;
        println!(
            "ABBA TTFT A={:.6} B={:.6} s, speedup={:.4}x first={first:?}",
            a / 2.0,
            b / 2.0,
            a / b
        );
    }
    Ok(())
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
