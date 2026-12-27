//! Compare the actual decode outputs with and without section sampling.
//! Run in separate processes because the sink and switches are process-wide.

use super::{check_child, flag_child, DiagResult, FlashNextSession};
use crate::decode_resident::flash_next::session::MtpInput;
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

const CHILD: &str = "SARAGOSSA_TEST_GPU_SECTIONS";
const WITNESS: &str = "SARAGOSSA_TEST_SECTION_WITNESS";
const FOLDED: &str = "SARAGOSSA_TEST_SECTION_FOLDED";
const ALLOW_NO_COUNTERS: &str = "SARAGOSSA_TEST_ALLOW_NO_COUNTERS";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Case {
    Ar,
    Batched,
    Replay,
    Folded,
}

// The mini trunk is only 64 wide. Use the same eligible 2048-wide affine
// weights as the folded driver oracle and the real Flash-Next section hook.
fn exercise_folded() -> DiagResult {
    use super::super::encoders::{Brick, Encoders};
    use crate::chrome_trace::flash::Tracing;
    use crate::metal_backend::{self, ops::moe::decode::Decode, KernelTiming, MetalExecutor};

    const WIDTH: usize = 2048;
    let ex = MetalExecutor::new_for_flash_next()?;
    let weights = metal_backend::tests::folded_weights(&ex)?;
    let input = super::buffer(
        &ex,
        &crate::linear_attention::tests::DeterministicF32::new(73).fill(WIDTH, -0.5, 0.5),
    );
    let output = super::zeros(&ex, WIDTH);
    let trace = Tracing::configured(
        crate::runtime_flags::chrome_trace_path(),
        false,
        || json!({"device":ex.device().name(), "nax_available":ex.trace_matmul_settings().0}),
    )
    .decode("AR step");
    let mut timer = trace
        .sections_enabled()
        .then(|| KernelTiming::new(ex.device(), 1).map(Box::new))
        .transpose()?;
    let queue = ex.device().new_command_queue();
    let command = queue.new_command_buffer();
    let started = trace.start();
    let _scope = metal_backend::install_dispatch_barrier_scope();
    let dispatch = crate::metal_backend::Passes::new(command);
    let mut encoders: Encoders<'_> = Encoders::for_step(command, trace, &mut timer, &dispatch);
    encoders.layer(0);
    let mut owned = Vec::new();
    let paths = metal_backend::capture_dispatch_paths(|| {
        let enc = encoders.at(Brick::Moe)?;
        let mut stages = encoders.moe_hook();
        Decode {
            input: &input,
            output: &output,
            weights: &weights,
            hidden: WIDTH,
            top_k: 8,
            residual: None,
        }
        .encode(
            &ex,
            enc,
            &mut owned,
            true,
            None,
            stages.as_mut().map(|hook| hook as &mut _),
        )
    })?;
    encoders.end_step(&mut timer)?;
    trace.finish("encode", started);
    // Assert the selected driver independently of the timestamps in both arms.
    assert_eq!(paths.len(), 3, "{paths:?}");
    assert!(paths[0].starts_with("qwen4_dec_router_wide_f32 "));
    assert!(paths[1].starts_with("moe_select_swiglu "));
    assert!(paths[2].starts_with("moe_down_combine "));
    trace.submit(command, None)?;
    trace.emit_sections(command, timer.as_deref());
    let values = metal_backend::read_f32_buffer(&output, WIDTH)?;
    assert!(values.iter().all(|v| v.is_finite()) && values.iter().any(|&v| v != 0.0));
    std::fs::write(
        std::env::var_os(WITNESS).ok_or("missing witness path")?,
        bytemuck::cast_slice::<f32, u8>(&values),
    )?;
    Ok(())
}

fn exercise(path: &Path, mtp: bool) -> DiagResult {
    let mut session = FlashNextSession::open(Qwen4ExpCheckpoint::open_full(path)?, 32, None)?;
    let mut hash = Sha256::new();
    if mtp {
        let prompt = [1, 2, 3, 4, 5];
        session.prefill_mtp(&prompt)?;
        let anchor = session.step(prompt[4], false, true)?;
        let residual = anchor
            .layers
            .as_ref()
            .and_then(|v| v.last())
            .ok_or("missing residual")?;
        let token = anchor.argmax as usize;
        let (draft, prepared) = session.with_moe_decode(true, |s| {
            s.mtp_draft(MtpInput::Host(residual), token, true, true)
        })?;
        assert_eq!(
            prepared.is_some(),
            crate::runtime_flags::qwen4_verify_batched_enabled()
        );
        hash.update(anchor.argmax.to_le_bytes());
        hash.update(draft.argmax.to_le_bytes());
        hash.update(bytemuck::cast_slice::<f32, u8>(
            &draft.logits.ok_or("missing logits")?,
        ));
        session.mtp_snapshot_raw()?;
        let rows = session.with_moe_decode(true, |s| {
            s.verify_after_draft(&[token, draft.argmax as usize], true, prepared)
        })?;
        assert_eq!(rows.len(), 2);
        for row in &rows {
            assert!(!row.residual.is_empty());
            hash.update(row.argmax.to_le_bytes());
            hash.update(bytemuck::cast_slice::<f32, u8>(&row.residual));
        }
        session.accept(usize::from(rows[0].argmax == draft.argmax))?;
    } else {
        // Cross the sparse QSA threshold. Drop a fifth, unsubmitted recording.
        session.prefill_with_rows(&(1..=20).collect::<Vec<_>>(), 4)?;
        let mut steps = session.ar_steps(false, true, true);
        let mut token = 21;
        for _ in 0..4 {
            let step = steps.step(token, true)?;
            token = step.argmax as usize;
            hash.update(step.argmax.to_le_bytes());
            for layer in step.layers.ok_or("missing hidden states")? {
                hash.update(bytemuck::cast_slice::<f32, u8>(&layer));
            }
        }
        drop(steps);
        let sampled = session.trace.decode("AR step").sections_enabled();
        assert_eq!(session.idle_section_timers(), if sampled { 2 } else { 0 });
    }
    std::fs::write(
        std::env::var_os(WITNESS).ok_or("missing witness path")?,
        hash.finalize(),
    )?;
    Ok(())
}

pub(super) fn identity(module: &str, test: &str, mtp: bool, mode: &str) -> DiagResult {
    if let Some(root) = std::env::var_os(CHILD) {
        return if std::env::var_os(FOLDED).is_some() {
            exercise_folded()
        } else {
            exercise(Path::new(&root), mtp)
        };
    }
    let dir = tempfile::tempdir()?;
    // The converter lives behind devtools. Share only its synthetic output
    // with the second build, which exercises the production encoder hooks.
    let root = std::env::var_os("SARAGOSSA_TEST_SECTION_FIXTURE")
        .map_or_else(|| dir.path().to_owned(), PathBuf::from)
        .join(if mtp { "mtp" } else { "ar" });
    #[cfg(feature = "devtools")]
    {
        std::fs::create_dir(&root)?;
        crate::qwen_loader::qwen4_exp::fixture::resident_fixture_with_head(&root, false, 3, mtp)?;
    }
    #[cfg(not(feature = "devtools"))]
    if !root.join("config.json").is_file() {
        return Err(
            "run the devtools oracle first with the same SARAGOSSA_TEST_SECTION_FIXTURE".into(),
        );
    }
    let device = metal::Device::system_default().ok_or("missing Metal device")?;
    let timed = crate::metal_backend::device_counter_sets(&device)
        .iter()
        .any(|set| set.name().to_ascii_lowercase().contains("timestamp"));
    if !timed {
        assert_eq!(
            std::env::var(ALLOW_NO_COUNTERS).as_deref(),
            Ok("1"),
            "device lacks timestamp counters"
        );
        eprintln!("::warning::No Metal timestamps. Checking actual encoder plans and output bits.");
    }
    let cases = if mtp {
        [Case::Batched, Case::Replay]
    } else {
        [Case::Ar, Case::Folded]
    };
    for case in cases {
        let dir = tempfile::tempdir()?;
        let run = |mode: &str| {
            let witness = dir.path().join(format!("witness-{mode}"));
            let mut command = flag_child(module, test);
            // flag_child removes engine variables and check_child captures
            // successful output. Pass through only the requested diagnostics.
            const DEBUG: &str = "SARAGOSSA_TRACE_GPU_SECTIONS_DEBUG";
            if mode != "0" && std::env::var(DEBUG).as_deref() == Ok("1") {
                command
                    .env(DEBUG, "1")
                    .arg("--nocapture")
                    .stderr(std::process::Stdio::inherit());
            }
            if !timed {
                command.env(ALLOW_NO_COUNTERS, "1");
            }
            if case == Case::Folded {
                command.env(FOLDED, "1");
            }
            command
                .arg("--ignored")
                .env(CHILD, &root)
                .env(WITNESS, &witness)
                .env(
                    "SARAGOSSA_QWEN4_VERIFY_BATCHED",
                    if case == Case::Replay { "0" } else { "1" },
                )
                .env(
                    "SARAGOSSA_TRACE_CHROME",
                    dir.path().join(format!("{mode}.json")),
                );
            check_child(&mut command, "SARAGOSSA_TRACE_GPU_SECTIONS", mode);
            std::fs::read(witness)
        };
        assert_eq!(
            run("0")?,
            run(mode)?,
            "token, logit, residual or folded output bits changed"
        );
        let off: Value = serde_json::from_slice(&std::fs::read(dir.path().join("0.json"))?)?;
        assert!(!off["traceEvents"]
            .as_array()
            .ok_or("missing events")?
            .iter()
            .any(|e| e["cat"] == "GPU section"
                || e["cat"] == "GPU dispatch"
                || e["name"] == "GPU section totals"
                || e["name"] == "GPU section plan"
                || e["name"] == "GPU section error"));
        let on: Value =
            serde_json::from_slice(&std::fs::read(dir.path().join(format!("{mode}.json")))?)?;
        check_trace(
            on["traceEvents"].as_array().ok_or("missing events")?,
            case,
            timed,
            mode == "dispatch",
        )?;
    }
    Ok(())
}

fn check_trace(events: &[Value], case: Case, timed: bool, split: bool) -> DiagResult {
    let snapshots: Vec<_> = events
        .iter()
        .filter(|e| e["name"] == "accelerations")
        .collect();
    assert_eq!(snapshots.len(), 1);
    let meta = &snapshots[0]["args"];
    assert!(meta["device"].is_string());
    assert!(meta["nax_available"].is_boolean());
    if case != Case::Folded {
        assert_eq!(meta["model_layers"], 3);
        assert_eq!(meta["SARAGOSSA_QWEN4_ENCODE_AHEAD"]["value"], true);
        assert_eq!(
            meta["SARAGOSSA_QWEN4_VERIFY_BATCHED"]["value"],
            case != Case::Replay
        );
    }
    let stages: &[&str] = match case {
        Case::Ar => &["AR step"; 4],
        Case::Folded => &["AR step"],
        Case::Batched | Case::Replay => &["AR step", "MTP draft", "MTP verify"],
    };
    assert!(!events.iter().any(|e| e["name"] == "GPU section error"));
    let parents: Vec<_> = events
        .iter()
        .filter(|e| e["pid"] == 2 && e["ph"] == "X" && e["args"]["sections_requested"] == true)
        .collect();
    assert_eq!(parents.len(), stages.len());
    for (parent, &stage) in parents.iter().zip(stages) {
        assert_eq!(parent["name"], stage);
        assert!(parent["dur"].as_f64().is_some_and(|us| us > 0.0));
        assert!(parent["args"]["clock"].is_string());
    }
    for lane in ["encode", "submit", "wait"] {
        let names: Vec<_> = events
            .iter()
            .filter(|e| {
                e["pid"] == 1
                    && e["ph"] == "X"
                    && e["cat"] == lane
                    && stages.contains(&e["name"].as_str().unwrap_or_default())
            })
            .map(|e| e["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, stages, "{lane}");
    }

    let mut slices = Vec::new();
    let mut kernels = Vec::new();
    let mut index = 0;
    for event in events {
        if event["cat"] == "GPU dispatch" {
            assert!(timed && split);
            kernels.push(event);
        } else if event["cat"] == "GPU section" {
            assert!(timed);
            slices.push(event);
        } else if event["name"] == "GPU section totals" || event["name"] == "GPU section plan" {
            assert_eq!(event["name"] == "GPU section totals", timed, "{event}");
            let stage = stages[index];
            let parent = parents[index];
            assert_eq!(event["cat"], stage);
            assert_eq!(event["tid"], parent["tid"]);
            assert_eq!(event["ts"], parent["ts"]);
            let args = &event["args"];
            if timed {
                check_times(args, parent, &slices, split)?;
            } else {
                if split {
                    kernels.extend(
                        args["dispatches"]
                            .as_array()
                            .ok_or("missing dispatch plan")?,
                    );
                }
                slices.extend(args["sections"].as_array().ok_or("missing encoder plan")?);
                assert!(slices
                    .iter()
                    .all(|s| s["args"]["sampling_mode"] == "untimed"
                        && s.get("ts").is_none()
                        && s.get("dur").is_none()));
            }
            assert!(!slices.is_empty());
            let count = if split { kernels.len() } else { slices.len() };
            assert_eq!(args["expected"], count, "{event}");
            if timed {
                assert_eq!(args["emitted"], count);
            }
            if split {
                let mut launches = 0;
                for (i, section) in slices.iter().enumerate() {
                    assert_eq!(section["args"]["section_index"], i);
                    let n = section["args"]["launches"].as_u64().ok_or("launches")? as usize;
                    assert!(n > 0);
                    for (j, kernel) in kernels[launches..launches + n].iter().enumerate() {
                        assert!(kernel["name"].as_str().is_some_and(|s| !s.is_empty()));
                        let a = &kernel["args"];
                        assert_eq!(a["section"], section["name"]);
                        assert_eq!(a["layer"], section["args"]["layer"]);
                        assert_eq!(a["section_index"], i);
                        assert_eq!(a["dispatch_index"], launches + j);
                        assert_eq!(a["launches"], 1);
                        if timed {
                            assert_eq!(kernel["tid"], section["tid"]);
                            assert_eq!(a["sampling_mode"], "dispatch");
                            let start = kernel["ts"].as_f64().ok_or("dispatch time")?;
                            let dur = kernel["dur"].as_f64().ok_or("dispatch duration")?;
                            let base = section["ts"].as_f64().ok_or("section time")?;
                            assert!(
                                dur > 0.
                                    && start >= base
                                    && start + dur
                                        <= base
                                            + section["dur"].as_f64().ok_or("section duration")?
                                            + 1e-6
                            );
                        } else {
                            assert!(kernel.get("dur").is_none());
                        }
                    }
                    launches += n;
                }
                assert_eq!(launches, kernels.len());
                if case == Case::Folded {
                    assert_eq!(
                        kernels
                            .iter()
                            .map(|k| k["name"].as_str().unwrap())
                            .collect::<Vec<_>>(),
                        [
                            "qwen4_dec_router_wide_f32",
                            "moe_select_swiglu",
                            "moe_down_combine"
                        ]
                    );
                }
            }
            kernels.clear();
            assert_eq!(args["dropped"], 0);
            check_sections(&slices, stage, case, index)?;
            slices.clear();
            index += 1;
        }
    }
    assert!(slices.is_empty() && kernels.is_empty());
    assert_eq!(index, stages.len());
    Ok(())
}

fn check_times(args: &Value, parent: &Value, slices: &[&Value], split: bool) -> DiagResult {
    if split {
        assert_eq!(args["sampling_mode"], "dispatch");
    } else {
        assert!(matches!(
            args["sampling_mode"].as_str(),
            Some("stage_boundary" | "dispatch_boundary")
        ));
    }
    assert_eq!(args["truncated"], false);
    for key in ["invalid", "clipped", "outside_buffer", "unresolved"] {
        assert_eq!(args[key], 0, "{key}: {args}");
    }
    let start = parent["ts"].as_f64().ok_or("parent time")?;
    let duration = parent["dur"].as_f64().ok_or("parent duration")?;
    let mut counts = std::collections::BTreeMap::new();
    for slice in slices {
        assert_eq!(slice["tid"], parent["tid"]);
        assert_eq!(slice["args"]["sampling_mode"], args["sampling_mode"]);
        let ts = slice["ts"].as_f64().ok_or("slice time")?;
        let us = slice["dur"].as_f64().ok_or("slice duration")?;
        assert!(us > 0.0 && ts >= start && ts + us <= start + duration + 1e-6);
        *counts
            .entry(slice["name"].as_str().ok_or("kind")?)
            .or_insert(0_u64) += slice["args"]["launches"].as_u64().ok_or("launches")?;
    }
    let totals = args["totals"].as_object().ok_or("missing totals")?;
    assert_eq!(counts.len(), totals.len());
    for (kind, launches) in counts {
        let row = &totals[kind];
        assert_eq!(row["launches"], launches);
        let union = row["union_ms"].as_f64().ok_or("union")?;
        let exclusive = row["exclusive_ms"].as_f64().ok_or("exclusive")?;
        let sum = row["sum_ms"].as_f64().ok_or("sum")?;
        assert!(union > 0.0 && exclusive >= 0.0 && exclusive <= union && union <= sum);
    }
    if split {
        assert!(args.get("untracked_ms").is_none());
        return Ok(());
    }
    let union = args["all"]["union_ms"].as_f64().ok_or("step union")?;
    let untracked = args["untracked_ms"].as_f64().ok_or("untracked time")?;
    assert!((union + untracked - duration / 1000.).abs() < 1e-8);
    Ok(())
}

fn check_sections(slices: &[&Value], stage: &str, case: Case, index: usize) -> DiagResult {
    let rows = stage == "MTP verify" && case == Case::Batched;
    let ahead = rows || (case == Case::Ar && index > 0);
    for slice in slices {
        assert_eq!(
            slice["args"]["encode"],
            if ahead { "ahead" } else { "serial" }
        );
        if slice["name"] == "MoE" || slice["name"] == "shared expert" {
            let driver = match case {
                Case::Folded => "fused3",
                _ if rows => "rows",
                _ => "legacy",
            };
            assert_eq!(slice["args"]["moe"], driver, "{slice}");
        }
    }
    if case == Case::Folded {
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0]["name"], "MoE");
        assert_eq!(slices[0]["args"]["launches"], 3);
        assert_eq!(slices[0]["args"]["layer"], 0);
        assert_eq!(slices[0]["args"]["topk"], "fused");
    } else {
        let replay = stage == "MTP verify" && case == Case::Replay;
        assert_eq!(slices.last().unwrap()["name"], "lm_head/argmax");
        assert_eq!(
            slices
                .iter()
                .filter(|s| s["name"] == "lm_head/argmax")
                .count(),
            if replay { 2 } else { 1 }
        );
        let mut required = vec!["MoE", "shared expert", "lm_head/argmax", "QSA", "HC"];
        if stage == "AR step" {
            required.extend(["PLE", "DeltaNet", "final norm/mixer"]);
        }
        for kind in required {
            assert!(
                slices
                    .iter()
                    .any(|s| s["name"] == kind
                        && s["args"]["launches"].as_u64().is_some_and(|n| n > 0)),
                "{kind}: {slices:?}"
            );
        }
        if replay {
            let staging = slices
                .iter()
                .filter(|s| s["name"] == "HC" && s["args"]["layer"].is_null());
            assert!(staging.count() >= 2);
            let first = slices
                .iter()
                .position(|s| s["name"] == "lm_head/argmax")
                .ok_or("missing head")?;
            assert_eq!(slices[first + 1]["name"], "HC");
            assert!(slices[first + 1]["args"]["layer"].is_null());
        }
    }
    Ok(())
}

// Exercise both verdicts without opening Metal. A plan must never satisfy
// the measured path, even if a runner normally permits absent counters.
#[test]
fn untimed_plan_requires_the_selected_driver_and_cannot_replace_samples() -> DiagResult {
    let mut events = vec![json!({"name":"accelerations",
        "args":{"device":"fixture", "nax_available":false}})];
    for lane in ["encode", "submit", "wait"] {
        events.push(json!({"ph":"X", "pid":1, "name":"AR step", "cat":lane}));
    }
    events.push(
        json!({"ph":"X", "pid":2, "tid":1, "name":"AR step", "ts":0, "dur":60,
                       "args":{"sections_requested":true, "clock":"GPU"}}),
    );
    events.push(
        json!({"ph":"i", "pid":2, "tid":1, "ts":0, "name":"GPU section plan", "cat":"AR step",
        "args":{"expected":1, "dropped":0, "sections":[{"name":"MoE",
            "args":{"encode":"serial", "layer":0, "moe":"fused3", "launches":3,
                    "topk":"fused", "sampling_mode":"untimed"}}]}}),
    );
    check_trace(&events, Case::Folded, false, false)?;
    let rejects = |events: &[Value], timed| {
        !matches!(
            std::panic::catch_unwind(|| check_trace(events, Case::Folded, timed, false)),
            Ok(Ok(()))
        )
    };
    assert!(rejects(&events, true));
    events.last_mut().unwrap()["args"]["sections"][0]["args"]["moe"] = json!("legacy");
    assert!(rejects(&events, false));
    events.pop();
    assert!(rejects(&events, false));
    Ok(())
}
