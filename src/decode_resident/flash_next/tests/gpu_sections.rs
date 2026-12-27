//! Compare the actual decode outputs with and without section sampling.
//! Run in separate processes because the sink and switches are process-wide.

use super::{check_child, flag_child, DiagResult, FlashNextSession};
use crate::decode_resident::flash_next::session::MtpInput;
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

const CHILD: &str = "SARAGOSSA_TEST_GPU_SECTIONS";
const WITNESS: &str = "SARAGOSSA_TEST_SECTION_WITNESS";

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
    }
    std::fs::write(
        std::env::var_os(WITNESS).ok_or("missing witness path")?,
        hash.finalize(),
    )?;
    Ok(())
}

pub(super) fn identity(module: &str, test: &str, mtp: bool) -> DiagResult {
    if let Some(root) = std::env::var_os(CHILD) {
        return exercise(Path::new(&root), mtp);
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
    for &batched in if mtp { &[true, false][..] } else { &[true][..] } {
        let run = |mode: &str| {
            let witness = dir.path().join("witness");
            let mut command = flag_child(module, test);
            command
                .arg("--ignored")
                .env(CHILD, &root)
                .env(WITNESS, &witness)
                .env(
                    "SARAGOSSA_QWEN4_VERIFY_BATCHED",
                    if batched { "1" } else { "0" },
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
            run("1")?,
            "token, logit or residual bits changed"
        );
        let off: Value = serde_json::from_slice(&std::fs::read(dir.path().join("0.json"))?)?;
        assert!(!off["traceEvents"]
            .as_array()
            .ok_or("missing events")?
            .iter()
            .any(|e| e["cat"] == "GPU section" || e["name"] == "GPU section totals"));
        let on: Value = serde_json::from_slice(&std::fs::read(dir.path().join("1.json"))?)?;
        check_trace(
            on["traceEvents"].as_array().ok_or("missing events")?,
            mtp,
            batched,
        )?;
    }
    Ok(())
}

fn check_trace(events: &[Value], mtp: bool, batched: bool) -> DiagResult {
    use metal::MTLCounterSamplingPoint::{AtDispatchBoundary, AtStageBoundary};
    let snapshots: Vec<_> = events
        .iter()
        .filter(|e| e["name"] == "accelerations")
        .collect();
    assert_eq!(snapshots.len(), 1);
    assert!(snapshots[0]["args"]["device"].is_string());
    assert!(snapshots[0]["args"]["nax_available"].is_boolean());
    let stages = if mtp {
        vec!["AR step", "MTP draft", "MTP verify"]
    } else {
        vec!["AR step"; 4]
    };
    let parents: Vec<_> = events
        .iter()
        .filter(|e| e["pid"] == 2 && e["ph"] == "X" && e["args"]["sections_requested"] == true)
        .collect();
    assert_eq!(parents.len(), stages.len());
    for (parent, name) in parents.iter().zip(&stages) {
        assert_eq!(parent["name"], *name);
    }
    let device = metal::Device::system_default().ok_or("missing Metal device")?;
    let supported = crate::metal_backend::device_counter_sets(&device)
        .iter()
        .any(|set| set.name().to_ascii_lowercase().contains("timestamp"))
        && (device.supports_counter_sampling(AtDispatchBoundary)
            || device.supports_counter_sampling(AtStageBoundary));
    if !supported && std::env::var_os("SARAGOSSA_TEST_ALLOW_NO_COUNTERS").is_some() {
        eprintln!("::warning::Metal timestamps unavailable. Only output identity and command spans checked.");
        return Ok(());
    }
    assert!(supported, "device lacks timestamp counters");
    let mut slices = Vec::new();
    let mut index = 0;
    for event in events {
        if event["cat"] == "GPU section" {
            slices.push(event);
        } else if event["name"] == "GPU section totals" {
            let stage = stages[index];
            assert_eq!(event["cat"], stage);
            let args = &event["args"];
            assert!(!slices.is_empty());
            assert_eq!(args["expected"], slices.len(), "{event}");
            assert_eq!(args["emitted"], slices.len(), "{event}");
            assert_eq!(args["truncated"], false);
            for key in ["invalid", "clipped", "outside_buffer", "dropped"] {
                assert_eq!(args[key], 0, "{event}");
            }
            assert_eq!(slices.last().unwrap()["name"], "lm_head/argmax", "{event}");
            assert_eq!(
                slices
                    .iter()
                    .filter(|s| s["name"] == "lm_head/argmax")
                    .count(),
                if stage == "MTP verify" && !batched {
                    2
                } else {
                    1
                }
            );
            let rows = stage == "MTP verify" && batched;
            let ahead = rows || (!mtp && index > 0);
            for slice in &slices {
                assert_eq!(slice["tid"], parents[index]["tid"]);
                assert_eq!(
                    slice["args"]["encode"],
                    if ahead { "ahead" } else { "serial" }
                );
                if slice["name"] == "MoE" || slice["name"] == "shared expert" {
                    assert_eq!(
                        slice["args"]["moe"],
                        if rows { "rows" } else { "legacy" },
                        "{slice}"
                    );
                }
            }
            for name in ["MoE", "shared expert", "lm_head/argmax", "QSA", "HC"] {
                let row = &args["totals"][name];
                assert!(
                    row["launches"].as_u64().is_some_and(|n| n > 0),
                    "{name}: {event}"
                );
                assert!(row["union_ms"].as_f64().is_some_and(|ms| ms > 0.0));
            }
            if stage == "AR step" {
                for name in ["PLE", "DeltaNet", "final norm/mixer"] {
                    assert!(args["totals"][name]["launches"]
                        .as_u64()
                        .is_some_and(|n| n > 0));
                }
            }
            if stage == "MTP verify" && !batched {
                // Both rows stage embeddings outside the preceding trunk.
                let staging: Vec<_> = slices
                    .iter()
                    .filter(|s| s["name"] == "HC" && s["args"]["layer"].is_null())
                    .collect();
                assert!(staging.len() >= 2);
                let first = slices
                    .iter()
                    .position(|s| s["name"] == "lm_head/argmax")
                    .ok_or("missing head")?;
                assert_eq!(slices[first + 1]["name"], "HC");
                assert!(slices[first + 1]["args"]["layer"].is_null());
            }
            slices.clear();
            index += 1;
        }
    }
    assert!(slices.is_empty());
    assert_eq!(index, stages.len());
    Ok(())
}
