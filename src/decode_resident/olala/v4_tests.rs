//! One v4 arm and one T prefix sequence per process. Unlike a greedy probe,
//! the last prompt row and every forced decode row go through the same head.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;
use serde_json::{json, Value};

use super::{OlalaFast, OlalaSession, OlalaStateMode, MAX_ROWS};
use crate::metal_backend::capture_dispatch_paths;
use crate::olala_ref::tests::v4::{Case, Dump, TestResult};
use crate::runtime_flags::{env_var, TiledPrecision};
use crate::MemoryGuard;

/// Check the actual binary's fields, including any independently integrated
/// levers. The production parser warns and skips unknown names.
fn validate_levers(list: &str, fast: OlalaFast) -> TestResult {
    let resolved = serde_json::to_value(fast)?;
    let fields = resolved.as_object().ok_or("expected OlalaFast fields")?;
    let mut names = BTreeSet::new();
    if !list.is_empty() {
        for name in list.split(',').map(str::trim) {
            if !fields.contains_key(name) || !names.insert(name) {
                return Err(format!("unknown or repeated Olala lever {name:?}").into());
            }
        }
    }
    for (name, value) in fields {
        // The legacy bundle also switches on the three decode reductions.
        let bundled = names.contains("reductions")
            && matches!(name.as_str(), "geodesic" | "router" | "experts");
        let requested = bundled || names.contains(name.as_str());
        let matches = match name.as_str() {
            "attention_tiled" => {
                fast.attention_tiled == requested.then_some(TiledPrecision::Precise)
            }
            // Both variants are valid on the pilot. The judge checks the
            // serialized precision and observed products against the arm.
            "linear" => fast.linear.is_some() == requested,
            "grouped_experts" => fast.grouped_experts.is_some() == requested,
            _ => value.as_bool() == Some(requested),
        };
        if !matches {
            return Err(format!("Olala lever override: {list:?} resolved to {fast:?}").into());
        }
    }
    Ok(())
}

struct Arm {
    list: String,
    fast: OlalaFast,
    chunk: usize,
}

fn configuration() -> TestResult<Arm> {
    let list = env_var("SARAGOSSA_OLALA_FAST").ok_or("set SARAGOSSA_OLALA_FAST explicitly")?;
    let fast = OlalaFast::from_flags(false);
    validate_levers(&list, fast)?;
    let chunk = env_var("SARAGOSSA_OLALA_PREFILL_CHUNK")
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(crate::runtime_flags::OLALA_PREFILL_DEFAULT);
    if !(1..=MAX_ROWS).contains(&chunk) {
        return Err(format!("invalid prefill chunk {chunk}").into());
    }
    Ok(Arm { list, fast, chunk })
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(super) struct Dispatches {
    pub(super) linear_nax: usize,
    pub(super) linear_precise: usize,
    pub(super) tiled_scan: usize,
    pub(super) grouped_products: usize,
    grouped_precise: usize,
    pub(super) tiled_attention_steel: usize,
    tiled_attention_nax: usize,
}

impl Dispatches {
    pub(super) fn snapshot(session: &OlalaSession) -> Self {
        let blocks = &session.blocks;
        // A single prompt can use both backends when the KV ring wraps.
        let (tiled_attention_steel, tiled_attention_nax) = blocks
            .v
            .kernels
            .tiled
            .as_ref()
            .map_or((0, 0), |op| op.dispatches());
        // The linear counter is thread-local to the shared executor.
        // The optional tiled and grouped kernels own their session counters.
        Self {
            linear_nax: blocks.v.executor.linear_by_quant_shape_dispatches(),
            linear_precise: blocks.v.executor.linear_precise_dispatches(),
            tiled_scan: blocks.m.tiled_dispatches,
            grouped_products: blocks.moe.grouped_products.get(),
            grouped_precise: blocks.moe.grouped_precise.get(),
            tiled_attention_steel,
            tiled_attention_nax,
        }
    }

    pub(super) fn since(self, before: Self) -> Self {
        Self {
            linear_nax: self.linear_nax - before.linear_nax,
            linear_precise: self.linear_precise - before.linear_precise,
            tiled_scan: self.tiled_scan - before.tiled_scan,
            grouped_products: self.grouped_products - before.grouped_products,
            grouped_precise: self.grouped_precise - before.grouped_precise,
            tiled_attention_steel: self.tiled_attention_steel - before.tiled_attention_steel,
            tiled_attention_nax: self.tiled_attention_nax - before.tiled_attention_nax,
        }
    }
}

struct Step {
    position: usize,
    logits: Vec<f32>,
    paths: Vec<String>,
    counters: Dispatches,
}

fn replay(
    case: &Case,
    dump: &mut Dump<'_>,
    arm: &Arm,
    before: Dispatches,
    mut step: impl FnMut(&[usize]) -> TestResult<Step>,
) -> TestResult<Value> {
    let mut prefill = Dispatches::default();
    let mut total = Dispatches::default();
    let mut paths = BTreeMap::<String, usize>::new();
    for (row, ids) in case.calls().enumerate() {
        let output = step(ids)?;
        if output.position != case.prompt_len() + row || output.paths.is_empty() {
            return Err(format!("missing prefix or projection trace at row {row}").into());
        }
        for path in output.paths {
            *paths.entry(path).or_default() += 1;
        }
        total = output.counters.since(before);
        if row == 0 {
            prefill = total;
        }
        dump.row(&output.logits)?;
    }
    Ok(json!({
        "source": "saragossa", "fast": arm.list, "resolved": arm.fast,
        "chunk": arm.chunk, "state_mode": "upstream", "quant": 0,
        "dispatches": total, "prefill_dispatches": prefill,
        "decode_dispatches": total.since(prefill), "projection_paths": paths,
    }))
}

#[test]
#[ignore = "Metal GPU, unquantized Olala weights and v4 seq.ids"]
fn olala_v4_teacher_forced_logits() -> TestResult {
    let arm = configuration()?;
    let (case, reference, out) = Case::load()?;
    let mut dump = Dump::new(&case, &out, "metal-tf-logits.f32")?;
    let mut session = OlalaSession::with_chunk(
        &reference,
        OlalaStateMode::Upstream,
        &MemoryGuard::process(),
        arm.chunk,
        arm.fast,
    )?;
    let meta = replay(
        &case,
        &mut dump,
        &arm,
        Dispatches::snapshot(&session),
        |ids| {
            let mut logits = Vec::new();
            let paths = capture_dispatch_paths(|| {
                logits = session.logits(ids)?;
                Ok(())
            })?;
            Ok(Step {
                position: session.position(),
                logits,
                paths,
                counters: Dispatches::snapshot(&session),
            })
        },
    )?;
    eprintln!(
        "{} chunk={} dispatches={}",
        arm.list, arm.chunk, meta["dispatches"]
    );
    dump.finish(meta)
}

#[test]
#[ignore = "preflight SARAGOSSA_OLALA_FAST on the replay binary without opening a device"]
fn olala_v4_check_levers() -> TestResult {
    let arm = configuration()?;
    println!(
        "olala_v4_config={}",
        json!({
            "resolved": arm.fast, "chunk": arm.chunk,
            "quant": crate::runtime_flags::olala_quant_bits().unwrap_or(0),
        })
    );
    Ok(())
}

// The registered v4 list stays frozen when serving defaults change.
const X: &str =
    "weights,reorg,linear,attention,geodesic,router,experts,scan,grouped_experts,attention_tiled";

/// Exercise the production reader in fresh processes so each OnceLock sees
/// only one configuration. No checkpoint or Metal device is needed.
#[test]
fn olala_xp_defaults_and_exact_overrides() -> TestResult {
    const CHILD: &str = "SARAGOSSA_TEST_XP_CASE";
    let xp = format!("{X},moe_decode,mamba_decode");
    if let Ok(case) = std::env::var(CHILD) {
        if case == "profile" {
            assert!(crate::runtime_flags::Resolved::resolve(Some("exact"), &[])?.install());
        }
        let dense = OlalaFast::from_flags(false);
        let packed = OlalaFast::from_flags(true);
        match case.as_str() {
            "unset" => {
                validate_levers(&xp, dense)?;
                assert_eq!(dense, OlalaFast::DEFAULT);
                assert_eq!(
                    serde_json::to_value(dense)?,
                    serde_json::to_value(OlalaFast::XP)?
                );
                assert_eq!(packed, OlalaFast::BASELINE);
                assert!(packed.affine_kernels());
            }
            "xp" => assert_eq!(dense, OlalaFast::XP),
            "x" => assert_eq!(dense, OlalaFast::V4_X),
            "unfused" => {
                assert_eq!(
                    dense,
                    OlalaFast {
                        moe_decode: false,
                        mamba_decode: false,
                        ..OlalaFast::DEFAULT
                    }
                );
                assert_eq!(packed, OlalaFast::BASELINE);
            }
            "linear-switch" | "linear-list" => {
                assert_eq!(dense.linear, Some(TiledPrecision::Precise));
                assert_eq!(packed.linear, Some(TiledPrecision::Fast));
                assert!(packed.affine_kernels());
            }
            "precision" => {
                assert_eq!(
                    dense,
                    OlalaFast {
                        linear: Some(TiledPrecision::Fast),
                        ..OlalaFast::DEFAULT
                    }
                );
            }
            "empty" | "profile" | "exact" => {
                assert_eq!(dense, OlalaFast::EXACT);
                assert_eq!(packed, OlalaFast::EXACT);
            }
            _ => return Err(format!("unknown case {case}").into()),
        }
        return Ok(());
    }

    for case in [
        "unset",
        "xp",
        "x",
        "empty",
        "profile",
        "exact",
        "unfused",
        "precision",
        "linear-switch",
        "linear-list",
    ] {
        let mut child = std::process::Command::new(std::env::current_exe()?);
        for (key, _) in std::env::vars_os() {
            if key.as_encoded_bytes().starts_with(b"SARAGOSSA_OLALA_")
                || key.as_encoded_bytes().starts_with(b"RETI_OLALA_")
            {
                child.env_remove(key);
            }
        }
        child.env(CHILD, case);
        if case == "empty" {
            child.env("SARAGOSSA_OLALA_FAST", "");
        } else if case == "x" {
            child.env("SARAGOSSA_OLALA_FAST", X);
        } else if case == "unfused" {
            child.env("SARAGOSSA_OLALA_FAST", "-moe_decode,-mamba_decode");
        } else if case == "linear-switch" {
            child.env("SARAGOSSA_OLALA_FAST_LINEAR", "1");
        } else if case == "linear-list" {
            child.env("SARAGOSSA_OLALA_FAST", "weights,reorg,linear");
        } else if case == "precision" {
            child
                .env("SARAGOSSA_OLALA_FAST_LINEAR", "fast")
                .env("SARAGOSSA_OLALA_FAST_ATTENTION", "0");
        } else if case != "unset" {
            child.env("SARAGOSSA_OLALA_FAST", &xp);
        }
        if case == "exact" {
            child
                .env("SARAGOSSA_OLALA_EXACT", "1")
                .env("SARAGOSSA_OLALA_FAST_LINEAR", "fast");
        }
        let output = child
            .args([
                "--exact",
                "decode_resident::olala::v4_tests::olala_xp_defaults_and_exact_overrides",
            ])
            .output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{case}: {stdout} {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    Ok(())
}

#[test]
fn v4_candidate_adds_precise_tiling_without_legacy_reductions() -> TestResult {
    let base = X
        .strip_suffix(",attention_tiled")
        .ok_or("missing tiled lever")?;
    let untiled = OlalaFast::EXACT.resolve(false, Some(base), OlalaFast::EXACT);
    validate_levers(base, untiled)?;
    assert!(serde_json::to_value(untiled)?["attention_tiled"].is_null());

    let candidate = OlalaFast::EXACT.resolve(false, Some(X), OlalaFast::EXACT);
    validate_levers(X, candidate)?;
    assert_eq!(candidate, OlalaFast::V4_X);
    assert_eq!(
        candidate,
        OlalaFast {
            reductions: false,
            ..OlalaFast::ALL
        }
    );
    let resolved = serde_json::to_value(candidate)?;
    for lever in ["linear", "grouped_experts", "attention_tiled"] {
        assert_eq!(resolved[lever], "precise");
    }
    let fast = OlalaFast {
        attention_tiled: Some(TiledPrecision::Fast),
        ..candidate
    };
    assert!(validate_levers(X, fast).is_err());
    assert!(validate_levers(X, untiled).is_err());
    assert!(validate_levers(base, candidate).is_err());
    assert!(validate_levers(X, OlalaFast::ALL).is_err());
    Ok(())
}

#[test]
fn v4_refuses_unknown_or_overridden_levers() -> TestResult {
    validate_levers("weights,reorg", OlalaFast::BASELINE)?;
    validate_levers("", OlalaFast::EXACT)?;
    let list = format!("{X},moe_decode");
    let fused = OlalaFast::EXACT.resolve(false, Some(&list), OlalaFast::EXACT);
    validate_levers(&list, fused)?;
    assert!(validate_levers(X, fused).is_err());
    assert!(validate_levers(&list, OlalaFast::V4_X).is_err());
    assert!(validate_levers(&list, OlalaFast::XP).is_err());
    let xp = serde_json::to_value(OlalaFast::XP)?;
    let registered = serde_json::to_value(OlalaFast::V4_X)?;
    for lever in ["moe_decode", "mamba_decode"] {
        assert_eq!(xp[lever], true);
        assert!(registered.get(lever).is_none());
    }
    for list in [
        "weights,reorg,moe_decod",
        "weights,reorg,future",
        "weights,weights,reorg",
        "weights,reorg,",
        "weights",
        "",
    ] {
        assert!(validate_levers(list, OlalaFast::BASELINE).is_err());
    }
    assert!(validate_levers("weights,reorg", OlalaFast::EXACT).is_err());
    Ok(())
}

#[test]
fn v4_replay_keeps_forced_ids_and_observed_dispatch_deltas() -> TestResult {
    let case = Case::parse("1,0,1,1", 3, 2)?;
    let tmp = tempfile::tempdir()?;
    let mut dump = Dump::new(&case, tmp.path(), "metal-tf-logits.f32")?;
    let mut seen = Vec::new();
    let mut counts = Dispatches {
        linear_nax: 17,
        linear_precise: 8,
        tiled_scan: 3,
        grouped_products: 6,
        grouped_precise: 4,
        tiled_attention_steel: 5,
        tiled_attention_nax: 11,
    };
    let arm = Arm {
        list: X.into(),
        fast: OlalaFast::V4_X,
        chunk: 256,
    };
    validate_levers(X, arm.fast)?;
    let meta = replay(&case, &mut dump, &arm, counts, |ids| {
        seen.extend_from_slice(ids);
        if ids.len() > 1 {
            counts.linear_nax += ids.len();
            counts.linear_precise += ids.len();
            counts.grouped_precise += 2;
            counts.tiled_scan += 1;
            counts.grouped_products += 2;
            counts.tiled_attention_steel += 2;
            counts.tiled_attention_nax += 5;
        }
        Ok(Step {
            position: seen.len(),
            logits: vec![seen.len() as f32, -1.], // Greedy would always choose zero.
            paths: vec!["projection".into()],
            counters: counts,
        })
    })?;
    assert_eq!(seen, [1, 0, 1, 1]);
    assert_eq!(meta["fast"], X);
    assert_eq!(meta["resolved"]["attention_tiled"], "precise");
    assert_eq!(meta["resolved"]["reductions"], false);
    assert_eq!(meta["resolved"]["linear"], "precise");
    assert_eq!(meta["resolved"]["grouped_experts"], "precise");
    assert_eq!(
        meta["dispatches"],
        json!({"linear_nax":2,"linear_precise":2,"tiled_scan":1,"grouped_products":2,"grouped_precise":2,
               "tiled_attention_steel":2,"tiled_attention_nax":5})
    );
    assert_eq!(meta["prefill_dispatches"]["linear_nax"], 2);
    assert_eq!(meta["decode_dispatches"]["linear_nax"], 0);
    assert_eq!(meta["decode_dispatches"]["grouped_products"], 0);
    for name in ["tiled_attention_steel", "tiled_attention_nax"] {
        assert_eq!(meta["prefill_dispatches"][name], meta["dispatches"][name]);
        assert_eq!(meta["decode_dispatches"][name], 0);
    }
    assert_eq!(meta["projection_paths"]["projection"], 3);
    dump.finish(meta)?;
    let data = std::fs::read(tmp.path().join("metal-tf-logits.f32"))?;
    assert_eq!(
        data,
        [2_f32, -1., 3., -1., 4., -1.]
            .map(f32::to_le_bytes)
            .concat()
    );
    Ok(())
}
