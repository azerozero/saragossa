//! Diagnostics for the Qwen4 FAST prefill experiments. Both arms share
//! one warm AR engine. Never include a trace or GPU counters in TTFT.

use super::super::session::StateDigest;
use super::abba::{run, Observation};
use super::{diag_ids, DiagResult, FlashNextSession};
use crate::runtime_flags::DnU8Gemm;
use crate::test_support::abba::Arm;
use crate::{metal_backend, runtime_flags, Result};
use std::time::Instant;

const GEMM_REQUIRED: &str = "enable FAST and use DN_U8_GEMM=2x2 (default) or 4x1";

fn rows() -> std::result::Result<usize, Box<dyn std::error::Error>> {
    let rows = runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_ROWS")
        .unwrap_or_else(|| "2048".into())
        .parse()?;
    assert!(rows >= 3);
    Ok(rows)
}

fn dn_session(
    capacity: usize,
) -> std::result::Result<FlashNextSession, Box<dyn std::error::Error>> {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing Qwen4 checkpoint")?;
    Ok(runtime_flags::with_env_dev_layer_limit(|| {
        super::prefill_diag_session(&dir, capacity)
    })?)
}

fn expected_projections(session: &FlashNextSession, prefix: &[usize], rows: usize) -> usize {
    use metal_backend::MetalLinearAttnResidentPairWeights::{Concat, Split};
    let per_chunk: usize = session
        .deltanet_and_moe()
        .linear
        .iter()
        .map(|(layer, _)| match &layer.qkv_z {
            Concat(_) => 2,
            Split { .. } => 3,
        })
        .sum();
    per_chunk * prefix.chunks(rows).filter(|c| c.len() >= 32).count()
}

fn check_gemm(paths: &[String], mode: Option<DnU8Gemm>, expected: usize) -> usize {
    let count = paths
        .iter()
        .filter(|p| p.starts_with("dn_u8_gemm_"))
        .count();
    assert_eq!(count, if mode.is_some() { expected } else { 0 });
    if let Some(mode) = mode {
        assert!(expected > 0, "no eligible DeltaNet projections");
        let label = match mode {
            DnU8Gemm::Simd4x1 => "dn_u8_gemm_4x1 ",
            DnU8Gemm::Simd2x2 => "dn_u8_gemm_2x2 ",
        };
        assert_eq!(
            paths.iter().filter(|p| p.starts_with(label)).count(),
            expected
        );
    }
    count
}

pub(super) fn check_ba_nax(
    paths: &[String],
    requested: bool,
    layers: usize,
    prefix: &[usize],
    rows: usize,
) -> usize {
    let count = paths
        .iter()
        .filter(|path| path.starts_with("gemm_nax_bf16_nt M=") && path.ends_with(" N=64 K=2048"))
        .count();
    let eligible = prefix
        .chunks(rows)
        .filter(|chunk| chunk.len() >= 32)
        .count();
    assert_eq!(
        count,
        if requested { layers * eligible } else { 0 },
        "DeltaNet B+A NAX"
    );
    assert!(!requested || count > 0, "no eligible B+A dispatch");
    count
}

#[test]
fn ba_dispatch_count_excludes_other_shapes_and_short_tails() {
    let mut paths = vec![
        "gemm_nax_bf16_nt M=64 N=64 K=4096".into(),
        "gemm_nax_bf16_nt M=64 N=640 K=2048".into(),
        "other M=64 N=64 K=2048".into(),
    ];
    assert_eq!(check_ba_nax(&paths, false, 2, &[0; 159], 64), 0);
    paths.extend(std::iter::repeat_n(
        "gemm_nax_bf16_nt M=64 N=64 K=2048".into(),
        4,
    ));
    assert_eq!(check_ba_nax(&paths, true, 2, &[0; 159], 64), 4);
    paths.extend(std::iter::repeat_n(
        "gemm_nax_bf16_nt M=32 N=64 K=2048".into(),
        2,
    ));
    assert_eq!(check_ba_nax(&paths, true, 2, &[0; 160], 64), 6);
}

#[test]
#[should_panic(expected = "DeltaNet B+A NAX")]
fn ba_dispatch_count_rejects_resident_fallback() {
    let paths = ["dense_qmv_fast_f32 M=32 N=64 K=2048".into()];
    check_ba_nax(&paths, true, 1, &[0; 32], 32);
}

#[test]
#[ignore = "real weights and diagnostic IDs, cold-prefix TTFT or per-block profile"]
fn qwen4_dn_abba() -> DiagResult {
    // Keep the scan/prework comparison on the original projections from session open.
    runtime_flags::with_dn_u8_gemm(None, || dn_abba(None))
}

#[test]
#[ignore = "real weights and diagnostic IDs, DeltaNet u8 off versus one schedule"]
fn qwen4_dn_u8_abba() -> DiagResult {
    let mode = runtime_flags::qwen4_dn_u8_gemm().ok_or(GEMM_REQUIRED)?;
    dn_abba(Some(mode))
}

fn dn_abba(gemm: Option<DnU8Gemm>) -> DiagResult {
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let rows = rows()?.min(prefix.len());
    let candidate = runtime_flags::qwen4_dn_requested();
    let ba_nax = runtime_flags::qwen4_dn_ba_nax_requested();
    assert!(runtime_flags::qwen4_prefill_fast() && (gemm.is_some() || candidate != [false; 2]));
    assert!(
        !runtime_flags::qwen4_prefill_profile() && !runtime_flags::trace_dispatch_path_enabled()
    );
    let profiled = super::super::profile::profile_requested();
    assert!(profiled || !runtime_flags::decode_profile_enabled());
    let mut session = dn_session(ids.len())?;
    let layers = session.deltanet_and_moe().linear.len();
    assert!(layers > 0 && rows >= 3);
    let projections = expected_projections(&session, prefix, rows);
    println!(
        "DN n={} rows={rows} layers={layers} B [scan, prework]={candidate:?} gemm={gemm:?}",
        ids.len()
    );
    // Warm both routes and count their actual dispatches before the timed ABBA.
    run(
        &ids,
        if profiled {
            "dn-profile"
        } else if gemm.is_some() {
            "ar-dn-u8"
        } else {
            "ar-dn"
        },
        1,
        false,
        |slot| {
            let arm = usize::from(slot.arm == Arm::B);
            let mut counts = serde_json::Map::new();
            // NOTE: Isolate the GEMM against FAST with the same scan and prework.
            let baseline = arm == 0 && gemm.is_none();
            let flags = if baseline { [false; 2] } else { candidate };
            let mode = if arm == 0 { None } else { gemm };
            assert_eq!(session.profiler_mut().is_some(), profiled);
            if let Some(p) = session.profiler_mut() {
                p.clear();
            }
            let measure = || -> Result<_> {
                let start = Instant::now();
                session.begin_prompt(false)?;
                if slot.warm {
                    let paths = metal_backend::capture_dispatch_paths(|| {
                        session.prefill_with_rows(prefix, rows)
                    })?;
                    let launches = check_gemm(&paths, mode, projections);
                    counts.insert("dn_u8_gemm".into(), launches.into());
                    let ba = check_ba_nax(&paths, ba_nax, layers, prefix, rows);
                    counts.insert("dn_ba_nax".into(), ba.into());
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
            };
            let (token, elapsed) = runtime_flags::with_dn_u8_gemm(mode, || {
                runtime_flags::with_dn_baseline(baseline, measure)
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
                elapsed,
                prefill: None,
                first: token,
                rows,
                reused: session.reused_prefix_tokens,
                dispatch: serde_json::json!({
                    "scan": flags[0], "prework": flags[1], "ba_nax": ba_nax,
                    "gemm": mode.map(|v| format!("{v:?}")), "warm_counts": counts,
                }),
            })
        },
    )
}

fn prefill_bits(
    session: &mut FlashNextSession,
    prefix: &[usize],
    last: usize,
    rows: usize,
) -> Result<(StateDigest, Vec<u32>)> {
    session.reset()?;
    let paths = metal_backend::capture_dispatch_paths(|| session.prefill_with_rows(prefix, rows))?;
    check_ba_nax(
        &paths,
        runtime_flags::qwen4_dn_ba_nax(),
        session.deltanet_and_moe().linear.len(),
        prefix,
        rows,
    );
    if runtime_flags::qwen4_prefill_fast() {
        check_gemm(
            &paths,
            runtime_flags::qwen4_dn_u8_gemm(),
            expected_projections(session, prefix, rows),
        );
    } else {
        assert!(!paths.iter().any(|path| path.starts_with("dn_")));
    }
    assert_eq!(session.guarded_chunk_rows, rows);
    assert_eq!(session.reused_prefix_tokens, 0);
    let state = session.state_digest()?;
    let logits = session
        .step(last, true, false)?
        .logits
        .expect("invariant: requested logits");
    assert!(logits.iter().all(|v| v.is_finite()));
    Ok((state, logits.into_iter().map(f32::to_bits).collect()))
}

#[test]
#[ignore = "real full-depth Qwen4 weights and diagnostic IDs, DFlash projection controls"]
fn qwen4_dn_tapped_prefill_identity() -> DiagResult {
    use super::super::dflash::TARGET_TAPS;
    use sha2::{Digest, Sha256};

    let ids = diag_ids()?;
    let (_, prefix) = ids.split_last().ok_or("empty prompt")?;
    let rows = rows()?.min(prefix.len());
    assert!(rows >= 32 && runtime_flags::qwen4_prefill_fast());
    let mode = runtime_flags::qwen4_dn_u8_gemm().ok_or(GEMM_REQUIRED)?;
    assert!(runtime_flags::qwen4_dn_ba_nax(), "set DN_BA_NAX=1");
    let mut session = dn_session(ids.len())?;
    let layers = session.deltanet_and_moe().linear.len();
    // NOTE: Establish both positive controls on the identical untapped partition.
    let paths = metal_backend::capture_dispatch_paths(|| session.prefill_with_rows(prefix, rows))?;
    assert_eq!(session.guarded_chunk_rows, rows);
    check_gemm(
        &paths,
        Some(mode),
        expected_projections(&session, prefix, rows),
    );
    let ba = check_ba_nax(&paths, true, layers, prefix, rows);
    session.reset()?;
    session.enable_dflash_taps(&TARGET_TAPS)?;
    session.set_dflash_readback(false)?;
    let width = session.dflash_tap_width()?;
    let mut tapped = || -> Result<_> {
        session.reset()?;
        let mut observed = 0;
        let mut digest = Sha256::new();
        let paths = metal_backend::capture_dispatch_paths(|| {
            session.prefill_dflash_with(prefix, false, &mut |_, n, buffer| {
                let taps = metal_backend::read_f32_buffer(buffer, n * width)?;
                digest.update(bytemuck::cast_slice::<f32, u8>(&taps));
                observed += n;
                Ok(())
            })
        })?;
        assert_eq!(observed, prefix.len());
        assert_eq!(session.guarded_chunk_rows, rows);
        assert_eq!(session.reused_prefix_tokens, 0);
        check_gemm(&paths, None, 0);
        check_ba_nax(&paths, false, layers, prefix, rows);
        Ok(digest.finalize())
    };
    let reference =
        runtime_flags::with_dn_ba_nax(false, || runtime_flags::with_dn_u8_gemm(None, &mut tapped))?;
    assert_eq!(reference, tapped()?, "DFlash taps changed");
    println!("{mode:?} untapped B+A={ba}, zero candidate dispatches with identical taps");
    Ok(())
}

#[test]
#[ignore = "real Qwen4 weights and diagnostic IDs, DeltaNet projection identity"]
fn qwen4_dn_u8_identity() -> DiagResult {
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let rows = rows()?.min(prefix.len());
    assert!(rows >= 32, "need at least one FAST projection");
    for fast in [false, true] {
        runtime_flags::with_qwen4_prefill_fast(fast, || -> DiagResult {
            let mut session = dn_session(ids.len())?;
            let mut observe = |mode| {
                runtime_flags::with_dn_u8_gemm(mode, || {
                    prefill_bits(&mut session, prefix, last, rows)
                })
            };
            let (state, logits) = observe(None)?;
            for mode in [DnU8Gemm::Simd4x1, DnU8Gemm::Simd2x2] {
                let (actual, got) = observe(Some(mode))?;
                assert!(state == actual, "FAST={fast} {mode:?} trunk state changed");
                assert!(logits == got, "FAST={fast} {mode:?} logits changed");
                println!(
                    "FAST={fast} {mode:?} n={} identical state and logits",
                    ids.len()
                );
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "real Qwen4 weights, M5 NAX projection timings"]
fn qwen4_dn_projection_tiles() -> DiagResult {
    let rows = rows()?;
    assert!(runtime_flags::qwen4_prefill_fast() && !runtime_flags::decode_profile_enabled());
    let session = dn_session(rows)?;
    let (ex, _, _, _) = session.head_parts();
    let parts = session.deltanet_and_moe();
    let (layer, _) = parts.linear.first().ok_or("no DeltaNet layers")?;
    metal_backend::tests::dn_tiles::profile(ex, layer, rows)?;
    Ok(())
}

#[test]
#[ignore = "real Qwen4 weights and diagnostic IDs, both DeltaNet switches requested"]
fn qwen4_dn_exact_control() -> DiagResult {
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let rows = rows()?.min(prefix.len());
    assert_eq!(
        runtime_flags::qwen4_dn_requested(),
        [true; 2],
        "request both DeltaNet flags"
    );
    runtime_flags::with_qwen4_prefill_fast(false, || -> DiagResult {
        let mut session = dn_session(ids.len())?;
        let mut run = |baseline| {
            runtime_flags::with_dn_baseline(baseline, || {
                prefill_bits(&mut session, prefix, last, rows)
            })
        };
        let (expected, logits) = runtime_flags::with_dn_ba_nax(false, || {
            runtime_flags::with_dn_u8_gemm(None, || run(true))
        })?;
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
