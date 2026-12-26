//! Same-device witnesses. A different GPU or compiler can change the absolute
//! bits. Compare the printed rows from two revisions with identical settings.

use super::*;
use crate::decode_resident::olala::OlalaSampling;
use crate::metal_backend::MetalLinearWeightBuffers;
use crate::runtime_flags::{ops_shadow, shared_ops, with_shared_ops, SharedOps};
use crate::Result;

const CHUNK: usize = 32;
const CALLS: [usize; 7] = [2, 8, 31, 32, 33, 1, 1];
const ARMS: [(&str, OlalaFast, Option<usize>); 6] = [
    ("exact", OlalaFast::EXACT, None),
    ("E", OlalaFast::BASELINE, None),
    ("Xp", OlalaFast::XP, None),
    ("v4-X", OlalaFast::V4_X, None),
    ("u4", OlalaFast::BASELINE, Some(4)),
    ("u8", OlalaFast::BASELINE, Some(8)),
];

fn reference(bits: Option<usize>) -> Result<OlalaReference> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/olala_mini");
    let checkpoint = OlalaCheckpoint::open(&path)?;
    Ok(OlalaReference::new(match bits {
        Some(bits) => checkpoint.with_quant_bits(bits)?,
        None => checkpoint,
    }))
}

#[derive(Default, Hash, PartialEq, Eq)]
struct Witness {
    words: Vec<(String, Vec<u32>)>,
    paths: Vec<String>,
}

impl Witness {
    fn record(&mut self, label: impl Into<String>, words: Vec<u32>) {
        self.words.push((label.into(), words));
    }

    fn compare(&self, other: &Self, arm: &str) {
        assert_eq!(self.words.len(), other.words.len(), "{arm}: trace length");
        for ((label, a), (name, b)) in self.words.iter().zip(&other.words) {
            assert_eq!(label, name, "{arm}: trace order");
            assert_eq!(a.len(), b.len(), "{arm}: {label} length");
            if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
                assert_eq!(
                    a[i], b[i],
                    "{arm}: {label} word {i}: {:08x} vs {:08x}",
                    a[i], b[i]
                );
            }
        }
        assert_eq!(self.paths, other.paths, "{arm}: dispatch paths");
    }
}

fn replay(gpu: &mut OlalaSession, fast: OlalaFast, bits: Option<usize>) -> Result<Witness> {
    gpu.reset()?;
    assert_attention_route(gpu, fast);
    for layer in gpu.blocks.v.layers.iter().flatten() {
        match (&layer.proj, bits) {
            (MetalLinearWeightBuffers::AffineQuantized { bits, .. }, Some(width)) => {
                assert_eq!(*bits, width);
            }
            (MetalLinearWeightBuffers::DenseBf16 { .. }, None) => assert!(fast.weights),
            (MetalLinearWeightBuffers::Dense { .. }, None) => assert!(!fast.weights),
            _ => return Err(crate::InferError::Config("unexpected V projection".into())),
        }
    }
    let tokens = CALLS.iter().sum::<usize>() + 2;
    gpu.blocks.moe.capture_routes(tokens);
    let mut trace = Witness::default();
    let before = Dispatches::snapshot(gpu);
    let fused = gpu.blocks.moe.fused_tails.get();
    let mut pos = 0;
    let paths = super::super::witness_paths::capture(|| {
        for (call, len) in CALLS.into_iter().enumerate() {
            let ids: Vec<_> = (pos..pos + len).map(|i| (i * 37 + 11) % 256).collect();
            let logits = gpu.logits(&ids)?;
            assert!(logits.iter().all(|v| v.is_finite()));
            trace.record(
                format!("call {call} logits"),
                logits.into_iter().map(f32::to_bits).collect(),
            );
            for (name, words) in gpu.snapshot()? {
                trace.record(format!("call {call} {name}"), words);
            }
            pos += len;
            assert_eq!(gpu.position(), pos);
        }
        let sampling = OlalaSampling {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 8,
            seed: 0x51ad,
        };
        for (i, request) in [None, Some((sampling, 3))].into_iter().enumerate() {
            let token = gpu.next_token(&[17 + i], request)?;
            trace.record(format!("head {i}"), vec![token as u32]);
        }
        Ok(())
    })?;
    trace.paths = paths;
    trace.words.extend(gpu.snapshot()?);
    trace.record("routes", gpu.blocks.moe.take_routes()?);
    assert_eq!(gpu.position(), tokens);
    assert!(gpu.blocks.v.max_wrapping_rows > 1);
    // NOTE: Mini's d16 attention uses Steel. Its N=16 scan and 16-wide
    // expert input cannot use the tiled scan or grouped NAX products.
    let counts = Dispatches::snapshot(gpu).since(before);
    let v_layers = gpu.blocks.v.layers.iter().flatten().count();
    let tiled = if fast.attention_tiled.is_some() {
        5 * v_layers
    } else {
        0
    };
    assert_eq!(counts.tiled_attention_steel, tiled);
    assert_eq!((counts.tiled_scan, counts.grouped_products), (0, 0));
    let nax = fast.linear.is_some() && gpu.blocks.v.executor.linear_nax_test_pipelines_available();
    assert_eq!(counts.linear_precise > 0, nax);
    assert_eq!(counts.linear_nax, counts.linear_precise);
    let fused = gpu.blocks.moe.fused_tails.get() - fused;
    // NOTE: Two decode calls plus two head probes. A 32+1 prefill never fuses.
    assert_eq!(
        fused,
        if fast.moe_decode {
            4 * gpu.blocks.v.layers.len()
        } else {
            0
        }
    );
    trace.paths.push(format!("{counts:?} fused={fused}"));
    Ok(trace)
}

#[test]
#[ignore = "Metal GPU, synthetic Olala session witnesses"]
fn olala_session_bits_digest_synthetic() -> Result<()> {
    let expected = runner_selection()?;
    let ops = shared_ops();
    if ops_shadow() {
        let name = expected.as_deref().ok_or_else(|| {
            crate::InferError::Config("isolated shadow requires OLALA_EXPECT_OPS".into())
        })?;
        let compared = compare_shadow(ops)?;
        assert_eq!(compared, 12);
        eprintln!("olala-shadow-ok {name} {compared}");
        return Ok(());
    }
    replay_sessions()?;
    if let Some(name) = expected {
        eprintln!("olala-replay-ok {name} 12");
    }
    Ok(())
}

fn runner_selection() -> Result<Option<String>> {
    let expected = std::env::var("OLALA_EXPECT_OPS").ok();
    if let Some(name) = expected.as_deref() {
        check_selection(name, ops_shadow(), shared_ops())?;
        let math = crate::runtime_flags::metal_flags::metal_fast_math_enabled();
        assert_eq!(
            std::env::var("SARAGOSSA_RUST_METAL_FAST_MATH").ok(),
            Some(u8::from(math).to_string()),
            "unexpected effective fast math"
        );
    }
    Ok(expected)
}

#[test]
fn runner_selection_matches_process() -> Result<()> {
    if let Some(name) = runner_selection()? {
        eprintln!("olala-selection-ok {name}");
    }
    Ok(())
}

fn replay_sessions() -> Result<()> {
    for (arm, fast, bits) in ARMS {
        let reference = reference(bits)?;
        for mode in [OlalaStateMode::Exact, OlalaStateMode::Upstream] {
            let mut session =
                OlalaSession::with_chunk(&reference, mode, &MemoryGuard::disabled(), CHUNK, fast)?;
            let cold = replay(&mut session, fast, bits)?;
            let warm = replay(&mut session, fast, bits)?;
            cold.compare(&warm, arm);
            eprintln!(
                "olala-witness {arm} {mode:?} {:016x} {:016x}",
                fingerprint(&cold.words),
                fingerprint(&cold.paths)
            );
        }
    }
    Ok(())
}

/// Quantizing once gives both sessions and the CPU oracle the same codes,
/// scales and biases. Only compare bits within one reduction policy.
#[test]
#[ignore = "Metal GPU, synthetic packed and dequantized Olala sessions"]
fn olala_ops_quantized_session_synthetic() -> Result<()> {
    for bits in [4, 8] {
        let reference = reference(Some(bits))?;
        let ids = synthetic_chunks(49, reference.checkpoint().config.vocab);
        for mode in [OlalaStateMode::Exact, OlalaStateMode::Upstream] {
            for fast in [OlalaFast::EXACT, OlalaFast::BASELINE] {
                let mut session = OlalaSession::with_chunk(
                    &reference,
                    mode,
                    &MemoryGuard::disabled(),
                    CHUNK,
                    fast,
                )?;
                let (failures, outputs) = compare(&reference, &mut session, mode, &ids);
                assert!(outputs.iter().flatten().all(|v| v.is_finite()));
                assert!(failures.is_empty(), "u{bits} {fast:?} {failures:?}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "Metal GPU, synthetic legacy and shared Olala operations"]
fn olala_ops_shadow_synthetic() -> Result<()> {
    // NOTE: Only this explicit CI test supplies its own all-on candidate.
    assert_eq!(compare_shadow(ALL_OLALA)?, 12);
    Ok(())
}

const ALL_OLALA: SharedOps = SharedOps {
    arena_compile: false,
    expert_compile: true,
    linear: true,
    moe_products: true,
    moe_combine: true,
    moe_plan: true,
    scan: true,
    norm: true,
    kv_ring: true,
};

// The runner supplies an expectation independent of the runtime flag reader.
fn check_selection(name: &str, shadow: bool, actual: SharedOps) -> Result<()> {
    let mut expected = SharedOps::default();
    match name {
        "off" => (),
        "default" => expected = ALL_OLALA,
        "all" => {
            expected = SharedOps {
                arena_compile: true,
                ..ALL_OLALA
            }
        }
        "EXPERT_COMPILE" => expected.expert_compile = true,
        "LINEAR" => expected.linear = true,
        "NORM" => expected.norm = true,
        "KV_RING" => expected.kv_ring = true,
        "SCAN" => expected.scan = true,
        "MOE_PLAN" => expected.moe_plan = true,
        "MOE_PRODUCTS" => expected.moe_products = true,
        "MOE_COMBINE" => expected.moe_combine = true,
        _ => {
            return Err(crate::InferError::Config(format!(
                "unknown ops selection {name}"
            )))
        }
    }
    let isolated = !matches!(name, "off" | "default" | "all");
    if actual != expected || shadow != isolated {
        return Err(crate::InferError::Config(format!(
            "expected {name}, resolved {actual:?}, shadow={shadow}"
        )));
    }
    Ok(())
}

#[test]
fn isolated_shadow_rejects_missing_flags() -> std::io::Result<()> {
    // NOTE: Use fresh processes so the actual environment and OnceLock
    // resolution are tested without touching other tests' flags.
    const CHILD: &str = "OLALA_SELECTION_PROBE";
    if let Ok(expected) = std::env::var(CHILD) {
        let result = runner_selection();
        assert_eq!(result.is_ok(), expected == "pass", "{result:?}");
        return Ok(());
    }
    for (shadow, linear, extra) in [
        (true, true, false),
        (false, true, false),
        (true, false, false),
        (true, true, true),
    ] {
        let mut cmd = std::process::Command::new(std::env::current_exe()?);
        for (key, _) in std::env::vars_os() {
            if key
                .to_str()
                .is_some_and(|k| k.starts_with("SARAGOSSA_OPS_") || k.starts_with("RETI_OPS_"))
            {
                cmd.env_remove(key);
            }
        }
        // NOTE: The Olala switches default to on, so an isolated selection
        // must spell out every other switch as 0.
        for key in [
            "ARENA_COMPILE",
            "EXPERT_COMPILE",
            "LINEAR",
            "NORM",
            "KV_RING",
            "SCAN",
            "MOE_PLAN",
            "MOE_PRODUCTS",
            "MOE_COMBINE",
        ] {
            cmd.env(format!("SARAGOSSA_OPS_{key}"), "0");
        }
        for (key, set) in [("SHADOW", shadow), ("LINEAR", linear), ("SCAN", extra)] {
            if set {
                cmd.env(format!("SARAGOSSA_OPS_{key}"), "1");
            }
        }
        let output = cmd.env("OLALA_EXPECT_OPS", "LINEAR")
            .env("SARAGOSSA_RUST_METAL_FAST_MATH", "0")
            .env(CHILD, if shadow && linear && !extra { "pass" } else { "fail" })
            .args(["--exact", "decode_resident::olala::session_tests::witnesses::isolated_shadow_rejects_missing_flags"])
            .output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed;"),
            "{stdout}"
        );
    }
    Ok(())
}

fn compare_shadow(candidate: SharedOps) -> Result<usize> {
    use crate::metal_backend::ops::shadow;
    let mut compared = 0;
    for (arm, fast, bits) in ARMS {
        let reference = reference(bits)?;
        for mode in [OlalaStateMode::Exact, OlalaStateMode::Upstream] {
            let run = |ops| {
                with_shared_ops(ops, || {
                    shadow::capture(|| {
                        let mut session = OlalaSession::with_chunk(
                            &reference,
                            mode,
                            &MemoryGuard::disabled(),
                            CHUNK,
                            fast,
                        )?;
                        replay(&mut session, fast, bits)
                    })
                })
            };
            let old = run(SharedOps::default())?;
            let new = run(candidate)?;
            let label = format!("{arm} {mode:?} {candidate:?}");
            assert!(old.visited.is_empty(), "{label}");
            assert_eq!(
                candidate.expert_compile && bits.is_some(),
                new.visited.contains("expert_compile"),
                "{label}"
            );
            assert_eq!(
                candidate.moe_products,
                new.visited.contains("moe_products"),
                "{label}"
            );
            assert_eq!(
                candidate.moe_combine,
                new.visited.contains("moe_combine"),
                "{label}"
            );
            assert_eq!(
                candidate.moe_plan,
                new.visited.contains("moe_plan"),
                "{label}"
            );
            assert_eq!(candidate.scan, new.visited.contains("scan"), "{label}");
            assert_eq!(candidate.norm, new.visited.contains("norm"), "{label}");
            assert_eq!(
                candidate.kv_ring,
                new.visited.contains("kv_ring"),
                "{label}"
            );
            assert_eq!(candidate.linear, new.visited.contains("linear"), "{label}");
            assert!(!old.words.is_empty(), "{label}: missing snapshots");
            let intermediates = |words| Witness {
                words,
                paths: Vec::new(),
            };
            intermediates(old.words).compare(&intermediates(new.words), &label);
            old.output.compare(&new.output, &label);
            compared += 1;
        }
    }
    Ok(compared)
}
