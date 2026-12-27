//! Exercise the real CLI and worker with an isolated fake lock, sensors,
//! checkpoint-free libtest executable and deterministic nanoseconds.
#![cfg(unix)]
use serde_json::Value;
use std::{fs, os::unix::fs::PermissionsExt, path::Path, process::Command};
use tempfile::TempDir;

fn script(dir: &Path, name: &str, body: &str) {
    let path = dir.join(name);
    fs::write(&path, format!("#!/usr/bin/env python3\n{body}")).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn fixture() -> TempDir {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    // Intercept the interpreter on PATH. Only accept absolute workspace
    // tools, regardless of the CLI working directory.
    let python = dir.join("python3");
    fs::write(
        &python,
        r#"#!/bin/sh
real=$(PATH="${PATH#*:}" command -v python3)
case "$3" in
    "$WORKSPACE/tools/gpulock.py"|"$WORKSPACE/tools/bench_gate.py"|"$WORKSPACE/tools/metal_trace_record.py")
        name=${3##*/}
        shift 3
        exec "$real" -I -B "./tools/$name" "$@" ;;
    */gpulock.py|*/bench_gate.py|*/metal_trace_record.py) exit 98 ;;
    *) exec "$real" "$@" ;;
esac
"#,
    )
    .unwrap();
    fs::set_permissions(python, fs::Permissions::from_mode(0o755)).unwrap();
    fs::create_dir(dir.join("tools")).unwrap();
    fs::write(dir.join("p4.ids"), "1, 2, 3, 4\n").unwrap();
    fs::write(dir.join("p5.ids"), "1, 2, 3, 4, 5\n").unwrap();
    script(
        dir,
        "git",
        "import sys\nif sys.argv[1] == 'rev-parse': print('test-revision')",
    );
    script(dir, "sysctl", "print('test-device')");
    script(
        dir,
        "tools/gpulock.py",
        r#"
import os, sys
with open('tickets', 'a') as f: print(' '.join(sys.argv[1:6]), file=f)
os.environ['GPU_LOCK_HELD'] = 'fake'
cmd = sys.argv[sys.argv.index('--') + 1:]
assert cmd[-1] == '__locked' and len(cmd) == 2, cmd
assert 'CARGO_BUILD_JOBS' not in os.environ
assert int(os.environ['XTASK_HARNESS_PID']) == os.getppid()
def main(*, after_child):
    import subprocess
    from pathlib import Path
    result = subprocess.run(cmd, start_new_session=True)
    after_child()
    if Path("target-pid").exists():
        try:
            os.killpg(int(Path("target-pid").read_text()), 0)
        except (ProcessLookupError, PermissionError):
            pass
        else:
            raise AssertionError("target still running at lock release")
    Path("released").touch()
    return result.returncode

if __name__ == "__main__" and os.path.exists('late-signal'):
    import signal, subprocess
    subprocess.run(cmd, start_new_session=True, check=True)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    os.kill(os.getppid(), signal.SIGHUP)
    sys.exit(0)
if __name__ == "__main__":
    os.execvp(cmd[0], cmd)
"#,
    );
    script(
        dir,
        "tools/bench_gate.py",
        r#"
import os, sys
assert os.environ['GPU_LOCK_HELD'] == 'fake'
from pathlib import Path
if Path('veto').exists(): sys.exit(3)
phase = sys.argv[1]
if phase == 'slot':
    if Path('deny-start').exists(): sys.exit(3)
    Path('started').touch()
    print('XTASK_READY', flush=True)
    if sys.stdin.readline() == 'end\n':
        Path('closed').touch()
if phase == 'rest' and Path('no-ac').exists():
    print('XTASK_GATE_FAULT {"phase":"rest","error":"sensor_error"}')
    print('XTASK_GATE_FAULT {"phase":"rest","on_ac":false}')
    print('XTASK_VETO {"phase":"rest","reason":"AC power or low-power mode check failed"}')
    sys.exit(3)
if phase == 'rest' and Path('recover').exists():
    print('XTASK_GATE_FAULT {"phase":"rest","error":"sensor_error"}')
print('XTASK_SENSOR {"phase":"' + phase + '"}')
if phase == 'end' and Path('pause-on-veto').exists():
    assert os.environ["XTASK_ALLOW_DAEMONS"] == '["Local Helper","GPUService"]'
    Path('run/PAUSE').touch()
    print('XTASK_VETO {"phase":"end","reason":"sensor_error"}')
    sys.exit(3)
if phase == 'end' and (Path('hot').exists() or
        Path('hot-second').exists() and len(Path('tickets').read_text().splitlines()) >= 2):
    print('XTASK_VETO {"phase":"end","reason":"thermal cap"}')
    sys.exit(3)
"#,
    );
    script(dir, "probe", include_str!("probe.py"));
    temp
}

fn command(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_xtask"));
    cmd.current_dir(dir)
        .env_remove("GPU_LOCK_HELD")
        .env("XTASK_HARNESS_PID", "1")
        .env("FIXTURE", dir)
        .env(
            "WORKSPACE",
            Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap(),
        )
        .env_remove("SARAGOSSA_QWEN4EXP_DIR")
        .env_remove("SARAGOSSA_QWEN4_DIAG_IDS")
        .env_remove("SARAGOSSA_QWEN4_PREFILL_FAST")
        .env_remove("SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT")
        .env("SARAGOSSA_QWEN4_PREFILL_ROWS", "2")
        .env("RETI_QWEN4_PREFILL_PROFILE", "1")
        .env(
            "PATH",
            format!("{}:{}", dir.display(), std::env::var("PATH").unwrap()),
        );
    cmd
}

fn cli(dir: &Path, action: &str, test: &str) -> Command {
    let mut cmd = command(dir);
    cmd.args([action, "--bin", "./probe", "--test", test, "--out", "run"]);
    if action == "abba" {
        let key = if test.contains("::moe_decode::") {
            "SARAGOSSA_QWEN4_MOE_DECODE"
        } else {
            "SARAGOSSA_QWEN4_PREFILL_MOE_SEG"
        };
        cmd.args([
            "--arm",
            &format!("B={key}=1"),
            "--arm",
            &format!("A={key}=0"),
            "--seed",
            "42",
            "--len",
            "4,5",
            "--ids",
            "p{len}.ids",
            "--blocks",
            "3",
        ]);
    }
    cmd
}

fn read(dir: &Path, name: &str) -> String {
    fs::read_to_string(dir.join(name)).unwrap()
}

#[test]
fn one_ticket_per_block_for_both_session_policies() {
    for test in ["qwen4_warm_prefill_ttft", "qwen4_moe_seg_ttft_abba"] {
        let temp = fixture();
        let dir = temp.path();
        let result = cli(dir, "abba", test).output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let report: Value = serde_json::from_str(&read(dir, "run/results.json")).unwrap();
        let tickets = read(dir, "tickets");
        assert_eq!(tickets.lines().count(), 6);
        assert!(tickets.lines().all(|l| l == "run --owner xtask --prio 15"));
        for n in ["4", "5"] {
            let s = &report["summary"][n];
            assert_eq!(s["a"]["samples"], 6);
            assert_eq!(s["b"]["median_ns"], 100.0);
            assert_eq!(s["p_log"], 0.25);
            assert_eq!(s["p_raw"], 0.25);
            assert!((s["speedup"].as_f64().unwrap() - 2.).abs() < 1e-10);
        }
        let schedule: Value = serde_json::from_str(&read(dir, "run/schedule.json")).unwrap();
        assert_eq!(schedule[1]["n"], schedule[2]["n"]);
        assert!(!cli(dir, "abba", test).output().unwrap().status.success());
    }
}

#[test]
fn moe_decode_results_keep_their_own_clock() -> Result<(), Box<dyn std::error::Error>> {
    for mode in ["ar", "mtp1"] {
        let test =
            format!("decode_resident::flash_next::tests::moe_decode::moe_decode_{mode}_abba");
        let temp = fixture();
        let dir = temp.path();
        let result = cli(dir, "abba", &test).output()?;
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let report: Value = serde_json::from_str(&read(dir, "run/results.json"))?;
        for n in ["4", "5"] {
            let takes = report["cells"][n]["takes"]
                .as_array()
                .ok_or("missing takes")?;
            assert_eq!(takes.len(), 18);
            assert!(takes
                .iter()
                .all(|t| t["decode_ns"].is_u64() && t.get("ttft_ns").is_none()));
            assert_eq!(report["summary"][n]["b"]["median_ns"], 100.0);
        }
        let wrong = fixture();
        fs::write(wrong.path().join("wrong-clock"), "")?;
        assert!(!cli(wrong.path(), "abba", &test).output()?.status.success());
    }
    Ok(())
}

#[test]
fn rejects_missing_duplicate_mismatched_and_failed_observations() {
    for error in [
        "exit",
        "zero",
        "skip",
        "missing",
        "duplicate",
        "mismatch",
        "prompt",
        "revision",
        "slot",
        "warm",
        "time",
        "reuse",
        "rows",
        "veto",
    ] {
        let temp = fixture();
        let dir = temp.path();
        fs::write(dir.join(error), "").unwrap();
        let out = cli(dir, "abba", "qwen4_warm_prefill_ttft")
            .output()
            .unwrap();
        assert!(!out.status.success(), "{error}");
        assert!(dir.join("run/failure.json").is_file(), "{error}");
        assert!(!dir.join("run/results.json").exists(), "{error}");
        assert_eq!(read(dir, "tickets").lines().count(), 1);
    }
}

#[test]
fn oracle_stops_on_a_failed_test_and_profile_runs_both_modes() {
    let temp = fixture();
    let dir = temp.path();
    let out = cli(dir, "oracle", "pass")
        .args(["--test", "bad", "--test", "never"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_eq!(read(dir, "tickets").lines().count(), 2);
    let temp = fixture();
    let dir = temp.path();
    let out = cli(dir, "profile", "profile").output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    for n in 1..=2 {
        assert!(read(dir, &format!("run/job-{n}.log")).contains(&format!("mode={n}")));
    }
}

#[test]
fn confirmation_preserves_counts_and_distinguishes_the_margin() {
    let temp = fixture();
    let dir = temp.path();
    let mut cmd = command(dir);
    let output = cmd
        .args([
            "abba",
            "--bin",
            "./probe",
            "--test",
            "qwen4_moe_seg_ttft_abba",
            "--out",
            "run",
            "--owner",
            "confirm",
            "--prio",
            "20",
            "--arm",
            "A=SARAGOSSA_QWEN4_PREFILL_MOE_SEG=0",
            "--arm",
            "B=SARAGOSSA_QWEN4_PREFILL_MOE_SEG=1",
            "--len",
            "4",
            "--ids",
            "p4.ids",
            "--blocks",
            "12",
            "--margin",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_str(&read(dir, "run/results.json")).unwrap();
    let summary = &report["summary"]["4"];
    assert_eq!(summary["a"]["samples"], 24);
    assert_eq!(summary["p_margin"], 1.0);
    assert_eq!(summary["p_log"], 2.0 / 4096.0);
    assert!(read(dir, "tickets")
        .lines()
        .all(|l| l == "run --owner confirm --prio 20"));
}

fn report(dir: &Path, file: &str) -> Value {
    serde_json::from_str(&read(dir, &format!("run/{file}.json"))).unwrap()
}

#[test]
fn recovered_gate_faults_stay_in_the_job_log() {
    let temp = fixture();
    let dir = temp.path();
    fs::write(dir.join("recover"), "").unwrap();
    let out = cli(dir, "oracle", "pass").output().unwrap();
    assert!(out.status.success(), "{out:?}");
    assert!(read(dir, "run/job-1.log").contains("XTASK_GATE_FAULT"));
    let clean = serde_json::json!([{"phase": "rest"}, {"phase": "end"}]);
    assert_eq!(report(dir, "partial")["accepted"][0]["sensors"], clean);
    assert_eq!(report(dir, "results")["sensors_by_job"]["1"], clean);
}

#[test]
fn release_build_is_throttled_before_the_first_ticket() {
    let temp = fixture();
    let dir = temp.path();
    script(
        dir,
        "nice",
        r#"
import json, os, sys
from pathlib import Path
assert os.getcwd() == os.environ["WORKSPACE"]
assert "GPU_LOCK_HELD" not in os.environ
assert sys.argv[1:7] == ["-n", "10", "env", "CARGO_BUILD_JOBS=2", "cargo", "test"]
assert "--release" in sys.argv and "--no-run" in sys.argv
fixture = Path(os.environ["FIXTURE"])
assert not (fixture / "tickets").exists()
(fixture / "built").touch()
print("build diagnostic", file=sys.stderr)
print(json.dumps(dict(reason="compiler-artifact", profile=dict(test=True),
                      target=dict(name="saragossa"), executable=str(fixture / "probe"))))
"#,
    );
    let (reader, diagnostics) = std::io::pipe().unwrap();
    drop(reader);
    let output = command(dir)
        .stderr(diagnostics)
        .args(["oracle", "--test", "pass", "--out", "run"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(dir.join("built").exists());
    assert_eq!(read(dir, "tickets").lines().count(), 1);
}

#[test]
fn interrupted_build_has_no_terminal_and_cannot_ignore_termination() {
    let temp = fixture();
    let dir = temp.path();
    script(
        dir,
        "nice",
        r#"
import os, signal, stat, sys, time
from pathlib import Path
fixture = Path(os.environ["FIXTURE"])
assert os.path.sameopenfile(0, os.open(os.devnull, os.O_RDONLY))
assert all(stat.S_ISREG(os.fstat(fd).st_mode) for fd in (1, 2))
def ignore(signum, frame):
    (fixture / "forwarded").touch()
signal.signal(signal.SIGTERM, ignore)
os.kill(os.getppid(), signal.SIGTERM)
time.sleep(10)
(fixture / "survived").touch()
"#,
    );
    let out = command(dir)
        .args(["oracle", "--test", "pass", "--out", "run"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(dir.join("forwarded").exists(), "{out:?}");
    assert!(!dir.join("survived").exists());
    assert!(read(dir, "run/failure.json").contains("SIGTERM"));
    assert!(!dir.join("tickets").exists());
}

#[test]
fn competitor_discards_the_entire_block_and_replays_its_warmups() {
    let temp = fixture();
    let dir = temp.path();
    fs::write(dir.join("busy-once"), "").unwrap();
    let out = cli(dir, "abba", "qwen4_warm_prefill_ttft")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(read(dir, "slots").starts_with("1 0\n1 1\n1 2\n1 0\n1 1\n1 2\n1 3\n"));
    let results = report(dir, "results");
    assert_eq!(results["valid_jobs"], 6);
    assert_eq!(results["excluded_jobs"], 1);
    let excluded = &results["exclusions"][0];
    assert_eq!(excluded["slot"]["slot"], 2);
    assert_eq!(excluded["sensors"][1]["peak_competitor_cpu"], 90);
    assert_eq!(
        excluded["sensors"][1]["peak_competitor"],
        serde_json::json!({"pid":42, "ppid":1, "comm":"editor", "cpu":90})
    );
    assert_eq!(
        excluded["reason"],
        "competitor exceeded 50% CPU (pid=42 ppid=1 comm=editor cpu=90%)"
    );
    assert_eq!(results["summary"]["4"]["a"]["samples"], 6);
    assert_eq!(read(dir, "tickets").lines().count(), 7);
}

fn resume(dir: &Path) -> std::process::Output {
    command(dir)
        .args(["resume", "run/partial.json"])
        .output()
        .unwrap()
}

#[test]
fn measured_slot_zero_start_veto_replays_and_charges_both_session_policies() {
    for test in ["qwen4_warm_prefill_ttft", "qwen4_moe_seg_ttft_abba"] {
        let temp = fixture();
        let dir = temp.path();
        fs::write(dir.join("cooldown-measured-0"), "").unwrap();
        let out = cli(dir, "abba", test).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let partial = report(dir, "partial");
        let veto = &partial["exclusions"][0];
        assert_eq!(veto["phase"], "start");
        assert_eq!(veto["slot"]["slot"], 0);
        assert_eq!(veto["slot"]["warm"], false);
        assert_eq!(veto["sensors"], serde_json::json!([{"phase": "rest"}]));
        assert_eq!(
            veto["gate_faults"],
            serde_json::json!([{"phase": "start", "gpu_temp_c": 51}])
        );
        assert_eq!(partial["retry_counts"]["1"], 1);
        assert_eq!(partial["accepted"][0]["stem"], "job-1-retry-1");
        assert_eq!(partial["accepted"][0]["takes"][0]["position"]["warm"], true);
        assert_eq!(read(dir, "tickets").lines().count(), 7);
    }
}

#[test]
fn later_start_vetoes_replay_the_block_and_exhaust_its_budget() {
    let temp = fixture();
    let dir = temp.path();
    for slot in 1..=3 {
        fs::write(dir.join(format!("cooldown-warm-{slot}")), "").unwrap();
    }
    let out = cli(dir, "abba", "qwen4_warm_prefill_ttft")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(read(dir, "run/failure.json").contains("retry limit"));
    let partial = report(dir, "partial");
    assert_eq!(partial["valid_jobs"], 0);
    assert_eq!(partial["retry_counts"]["1"], 2);
    for i in 0..3 {
        let veto = &partial["exclusions"][i];
        assert_eq!(veto["phase"], "start");
        assert_eq!(veto["slot"]["slot"], i + 1);
    }
    assert_eq!(
        read(dir, "slots"),
        "1 0\n1 1\n1 0\n1 1\n1 2\n1 0\n1 1\n1 2\n1 3\n"
    );
    assert!(!resume(dir).status.success());
    assert!(read(dir, "run/failure.json").contains("retry limit"));
    assert_eq!(read(dir, "tickets").lines().count(), 3);
}

#[test]
fn repaired_admission_resumes_without_spending_measurement_retries() {
    let temp = fixture();
    let dir = temp.path();
    fs::write(dir.join("no-ac"), "").unwrap();
    let first = cli(dir, "abba", "qwen4_moe_seg_ttft_abba")
        .output()
        .unwrap();
    assert!(!first.status.success());
    assert_eq!(read(dir, "tickets").lines().count(), 1);
    fs::remove_file(dir.join("no-ac")).unwrap();
    fs::write(dir.join("no-sensor"), "").unwrap();
    for attempt in 2..=3 {
        assert!(!resume(dir).status.success());
        assert_eq!(read(dir, "tickets").lines().count(), attempt);
        assert!(read(dir, "run/failure.json").contains("sensor_error"));
    }
    let partial = report(dir, "partial");
    assert_eq!(partial["retry_counts"], serde_json::json!({}));
    assert_eq!(partial["exclusions"][0]["phase"], "rest");
    let faults = serde_json::json!([
        {"phase": "rest", "error": "sensor_error"},
        {"phase": "rest", "on_ac": false}
    ]);
    assert_eq!(partial["exclusions"][0]["gate_faults"], faults);
    assert_eq!(partial["exclusions"][0]["sensors"], serde_json::json!([]));
    assert_eq!(partial["exclusions"][1]["phase"], "start");
    assert_eq!(partial["exclusions"][2]["slot"]["slot"], 0);
    fs::remove_file(dir.join("no-sensor")).unwrap();
    fs::write(dir.join("late-signal"), "").unwrap();
    assert!(!resume(dir).status.success());
    assert_eq!(report(dir, "partial")["valid_jobs"], 1);
    fs::remove_file(dir.join("late-signal")).unwrap();
    let out = resume(dir);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(read(dir, "tickets").lines().count(), 9);
    let results = report(dir, "results");
    assert_eq!(results["excluded_jobs"], 3);
    assert_eq!(results["exclusions"][0]["gate_faults"], faults);
    assert_eq!(
        report(dir, "partial")["retry_counts"],
        serde_json::json!({})
    );
    assert!(!dir.join("run/job-1-retry-1.log").exists());
}

#[test]
fn resume_refuses_retry_logs_missing_from_the_checkpoint() {
    let temp = fixture();
    let dir = temp.path();
    fs::write(dir.join("no-ac"), "").unwrap();
    let first = cli(dir, "oracle", "pass").output().unwrap();
    assert!(!first.status.success());
    fs::remove_file(dir.join("no-ac")).unwrap();
    fs::write(dir.join("run/job-1-retry-1.log"), "interrupted").unwrap();
    assert!(!resume(dir).status.success());
    assert!(read(dir, "run/failure.json").contains("inconsistent retry count for job-1"));
    assert_eq!(read(dir, "tickets").lines().count(), 1);
    let mut partial = report(dir, "partial");
    partial["retry_counts"]["1"] = 1.into();
    fs::write(dir.join("run/partial.json"), partial.to_string()).unwrap();
    fs::write(dir.join("run/job-1-retry-2.log"), "interrupted").unwrap();
    assert!(!resume(dir).status.success());
    assert!(read(dir, "run/failure.json").contains("found 2 retry logs"));
    assert_eq!(read(dir, "tickets").lines().count(), 1);
}

#[test]
fn exhausted_veto_budget_stays_exhausted_after_resume() {
    let temp = fixture();
    let dir = temp.path();
    fs::write(dir.join("hot-second"), "").unwrap();
    let out = cli(dir, "abba", "qwen4_moe_seg_ttft_abba")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(read(dir, "run/failure.json").contains("retry limit"));
    let partial = report(dir, "partial");
    assert_eq!(partial["valid_jobs"], 1);
    assert_eq!(partial["accepted"][0]["takes"].as_array().unwrap().len(), 6);
    assert_eq!(partial["excluded_jobs"], 3);
    assert_eq!(partial["retry_counts"]["2"], 2);
    assert_eq!(partial["exclusions"][2]["reason"], "thermal cap");
    assert_eq!(read(dir, "tickets").lines().count(), 4);
    fs::remove_file(dir.join("hot-second")).unwrap();
    let ids = read(dir, "p4.ids");
    fs::write(dir.join("p4.ids"), "4,3,2,1").unwrap();
    assert!(!resume(dir).status.success());
    assert!(read(dir, "run/failure.json").contains("schedule or prompt changed"));
    fs::write(dir.join("p4.ids"), ids).unwrap();
    let probe = read(dir, "probe");
    fs::write(dir.join("probe"), "changed").unwrap();
    assert!(!resume(dir).status.success());
    assert!(read(dir, "run/failure.json").contains("artifact changed"));
    fs::write(dir.join("probe"), probe).unwrap();
    assert_eq!(read(dir, "tickets").lines().count(), 4);
    assert!(!resume(dir).status.success());
    assert!(read(dir, "run/failure.json").contains("retry limit"));
    assert_eq!(read(dir, "tickets").lines().count(), 4);
    assert!(!dir.join("run/job-2-retry-3.log").exists());
}

#[test]
fn quiet_window_stops_before_first_ticket() {
    let temp = fixture();
    let dir = temp.path();
    fs::write(dir.join("PAUSE.quiet.test"), "").unwrap();
    let out = cli(dir, "oracle", "pass").output().unwrap();
    assert!(!out.status.success());
    assert!(read(dir, "run/failure.json").contains("campaign paused"));
    assert!(!dir.join("tickets").exists());
}

fn pause_after_first_retry() -> TempDir {
    let temp = fixture();
    let dir = temp.path();
    fs::write(dir.join("pause-on-veto"), "").unwrap();
    let out = cli(dir, "oracle", "pass")
        .args([
            "--allow-daemon",
            "Local Helper",
            "--allow-daemon",
            "GPUService",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_eq!(report(dir, "partial")["retry_counts"]["1"], 0);
    fs::remove_file(dir.join("run/PAUSE")).unwrap();
    assert!(!resume(dir).status.success());
    assert_eq!(report(dir, "partial")["retry_counts"]["1"], 1);
    fs::remove_file(dir.join("run/PAUSE")).unwrap();
    fs::remove_file(dir.join("pause-on-veto")).unwrap();
    temp
}

#[test]
fn resume_rejects_unversioned_and_older_checkpoints_before_reading_options() {
    let temp = fixture();
    let dir = temp.path();
    fs::create_dir(dir.join("run")).unwrap();
    for checkpoint in [r#"{}"#, r#"{"version":1}"#] {
        fs::write(dir.join("run/partial.json"), checkpoint).unwrap();
        let out = resume(dir);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr)
            .contains("checkpoint from an older xtask, start a new campaign"));
    }
    assert!(!dir.join("tickets").exists());
}

#[test]
fn current_checkpoint_requires_explicit_retry_counts() {
    let temp = fixture();
    let dir = temp.path();
    fs::write(dir.join("no-ac"), "").unwrap();
    let first = cli(dir, "oracle", "pass").output().unwrap();
    assert!(!first.status.success());
    let mut partial = report(dir, "partial");
    assert_eq!(partial["version"], 2);
    partial.as_object_mut().unwrap().remove("retry_counts");
    fs::write(dir.join("run/partial.json"), partial.to_string()).unwrap();
    let out = resume(dir);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("missing field `retry_counts`"));
    assert_eq!(read(dir, "tickets").lines().count(), 1);
}

#[test]
fn only_measurement_retries_consume_the_budget_across_pauses_and_admission_faults() {
    let temp = pause_after_first_retry();
    let dir = temp.path();
    // Admission on the last available retry must leave it available.
    fs::write(dir.join("no-ac"), "").unwrap();
    assert!(!resume(dir).status.success());
    let partial = report(dir, "partial");
    assert_eq!(partial["retry_counts"]["1"], 1);
    let admission = partial["exclusions"][2]["log"].as_str().unwrap();
    assert!(read(dir, &format!("run/{admission}")).contains("AC power"));
    assert!(dir.join("run/job-1-retry-1.log").exists());
    assert!(!dir.join("run/job-1-retry-2.log").exists());
    fs::remove_file(dir.join("no-ac")).unwrap();
    let out = resume(dir);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let results = report(dir, "results");
    assert_eq!(results["valid_jobs"], 1);
    assert_eq!(results["excluded_jobs"], 3);
    assert_eq!(results["exclusions"][1]["reason"], "sensor_error");
    assert_eq!(report(dir, "partial")["retry_counts"]["1"], 2);
    assert_eq!(read(dir, "tickets").lines().count(), 4);
    assert!(dir.join("run/job-1-retry-2.log").exists());
    assert!(read(dir, &format!("run/{admission}")).contains("AC power"));
    assert!(!dir.join("run/failure.json").exists());
    assert!(!resume(dir).status.success());
}

#[test]
fn an_oracle_failure_precedes_the_end_gate() {
    let temp = fixture();
    let dir = temp.path();
    fs::write(dir.join("hot"), "").unwrap();
    let out = cli(dir, "oracle", "bad").output().unwrap();
    assert!(!out.status.success());
    assert!(read(dir, "run/failure.json").contains("bad failed"));
    assert_eq!(report(dir, "partial")["excluded_jobs"], 0);
    assert_eq!(read(dir, "tickets").lines().count(), 1);
}

#[test]
fn partial_profile_is_usable_only_with_valid_pairs() {
    for invalid in [false, true] {
        let temp = fixture();
        let dir = temp.path();
        if invalid {
            fs::write(dir.join("invalid"), "").unwrap();
        }
        let out = cli(
            dir,
            "profile",
            "decode_resident::flash_next::tests::profile_qwen4_row_prefill",
        )
        .args(["--mode", "2", "--len", "4", "--ids", "p4.ids"])
        .output()
        .unwrap();
        assert_eq!(
            out.status.success(),
            !invalid,
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(read(dir, "run/job-1.log").contains("unavailable (invalid_pairs=3)"));
    }
}

#[test]
fn child_timeout_fails_without_replaying() {
    let temp = fixture();
    let dir = temp.path();
    fs::write(dir.join("hang"), "").unwrap();
    let out = cli(dir, "oracle", "slow")
        .args(["--timeout-secs", "1"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(read(dir, "run/failure.json").contains("slow timed out after 1s"));
    let log = read(dir, "run/job-1.log");
    assert!(log.contains("unfinished output"));
    assert!(log.contains("probe diagnostic"));
    assert_eq!(read(dir, "tickets").lines().count(), 1);
}

#[test]
fn admission_pauses_the_timeout_and_measurement_restarts_it() {
    for hang in [false, true] {
        let temp = fixture();
        let dir = temp.path();
        fs::write(dir.join("admit"), "").unwrap();
        if hang {
            fs::write(dir.join("hang"), "").unwrap();
        }
        let out = cli(dir, "oracle", "slow")
            .args(["--timeout-secs", "1"])
            .output()
            .unwrap();
        assert_eq!(out.status.success(), !hang, "{out:?}");
        assert!(read(dir, "run/job-1.log").contains("XTASK_GATE_DONE"));
        if hang {
            assert!(read(dir, "run/failure.json").contains("slow timed out after 1s"));
        }
    }
}

fn comparison(dir: &Path, revision: &str) -> std::io::Result<Command> {
    use sha2::{Digest, Sha256};

    script(
        dir,
        "baseline",
        &include_str!("probe.py").replace("test-revision", revision),
    );
    for (name, features) in [
        ("baseline", ["metal", "devtools"]),
        ("probe", ["devtools", "metal"]),
    ] {
        let hash: String = Sha256::digest(fs::read(dir.join(name))?)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let record = serde_json::json!({
            "sha256": hash, "features": features, "profile_dir": "release",
            "profile": {"opt_level": "3", "debuginfo": 0, "test": true,
                        "debug_assertions": false, "overflow_checks": false}
        });
        fs::write(dir.join(format!("{name}.build.json")), record.to_string())?;
    }
    let mut cmd = command(dir);
    cmd.env("SARAGOSSA_TRACE_CHROME", "unused.json")
        .env("SARAGOSSA_TRACE_GPU_SECTIONS", "1")
        .env("SARAGOSSA_RUST_DECODE_PROFILE_SITES", "1")
        .args([
            "abba",
            "--baseline",
            &format!("{revision}=./baseline"),
            "--bin",
            "./probe",
            "--test",
            "tests::decode_abba::qwen4_decode_ar_abba",
            "--out",
            "run",
            "--len",
            "4",
            "--ids",
            "p4.ids",
            "--blocks",
            "3",
            "--env",
            "SARAGOSSA_QWEN4_ENCODE_AHEAD=1",
        ]);
    Ok(cmd)
}

#[test]
fn decode_baseline_refuses_incompatible_builds_before_a_ticket() -> std::io::Result<()> {
    for (field, value, reason) in [
        (
            "/profile_dir",
            serde_json::json!("debug"),
            "profiles differ",
        ),
        (
            "/profile/opt_level",
            serde_json::json!("2"),
            "profiles differ",
        ),
        ("/features", serde_json::json!(["metal"]), "features differ"),
        ("/sha256", serde_json::json!("stale"), "stale libtest"),
        ("/profile", Value::Null, "incomplete Cargo libtest profile"),
    ] {
        let temp = fixture();
        let dir = temp.path();
        let mut cmd = comparison(dir, &"a".repeat(40))?;
        let mut record: Value = serde_json::from_str(&read(dir, "probe.build.json"))?;
        *record.pointer_mut(field).unwrap() = value;
        fs::write(dir.join("probe.build.json"), record.to_string())?;
        let result = cmd.output()?;
        assert!(!result.status.success());
        assert!(
            String::from_utf8_lossy(&result.stderr).contains(reason),
            "{result:?}"
        );
        assert!(!dir.join("tickets").exists());
    }
    let temp = fixture();
    let dir = temp.path();
    let mut cmd = comparison(dir, &"a".repeat(40))?;
    fs::remove_file(dir.join("baseline.build.json"))?;
    let result = cmd.output()?;
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("open libtest build metadata"));
    assert!(!dir.join("tickets").exists());
    Ok(())
}

#[test]
fn decode_baseline_runs_the_matching_binary_for_every_slot() -> std::io::Result<()> {
    let temp = fixture();
    let dir = temp.path();
    let revision = "a".repeat(40);
    let result = comparison(dir, &revision)?.output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let results = report(dir, "results");
    assert_eq!(results["artifact"]["baseline"]["revision"], revision);
    assert_eq!(
        results["artifact"]["baseline"]["build"]["features"],
        serde_json::json!(["devtools", "metal"])
    );
    assert_eq!(results["artifact"]["revision"], "test-revision");
    assert_eq!(results["summary"]["4"]["a"]["samples"], 6);
    assert_eq!(results["summary"]["4"]["b"]["samples"], 6);
    assert_eq!(read(dir, "tickets").lines().count(), 3);
    assert_eq!(read(dir, "slots").lines().count(), 12);
    Ok(())
}

#[test]
fn decode_resume_rechecks_the_whole_generated_stream() -> std::io::Result<()> {
    let temp = fixture();
    let dir = temp.path();
    fs::write(dir.join("late-signal"), "")?;
    let result = command(dir)
        .args([
            "abba",
            "--bin",
            "./probe",
            "--test",
            "tests::decode_abba::qwen4_decode_ar_abba",
            "--out",
            "run",
            "--len",
            "4",
            "--ids",
            "p4.ids",
            "--blocks",
            "3",
            "--arm",
            "A=SARAGOSSA_QWEN4_ENCODE_AHEAD=0",
            "--arm",
            "B=SARAGOSSA_QWEN4_ENCODE_AHEAD=1",
        ])
        .output()?;
    assert!(!result.status.success());
    assert_eq!(report(dir, "partial")["valid_jobs"], 1);
    assert_eq!(read(dir, "slots").lines().count(), 1);
    fs::remove_file(dir.join("late-signal"))?;
    fs::write(dir.join("changed-tail"), "")?;
    assert!(!resume(dir).status.success());
    assert!(read(dir, "run/failure.json").contains("decode token stream mismatch"));
    assert_eq!(report(dir, "partial")["valid_jobs"], 1);
    assert!(!dir.join("run/results.json").exists());
    fs::remove_file(dir.join("changed-tail"))?;
    assert!(resume(dir).status.success());
    assert_eq!(report(dir, "results")["valid_jobs"], 3);
    Ok(())
}

#[test]
fn successful_record_is_checkpointed_before_observing_a_late_signal() {
    let temp = fixture();
    let dir = temp.path();
    fs::write(dir.join("late-signal"), "").unwrap();
    let mut child = cli(dir, "abba", "qwen4_moe_seg_ttft_abba")
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    assert!(!child.wait().unwrap().success());
    assert!(read(dir, "run/failure.json").contains("SIGHUP"));
    let partial = report(dir, "partial");
    assert_eq!(partial["valid_jobs"], 1);
    assert_eq!(partial["accepted"][0]["stem"], "job-1");
    assert_eq!(partial["accepted"][0]["takes"].as_array().unwrap().len(), 6);
    assert!(dir.join("run/job-1.json").exists());
    fs::remove_file(dir.join("late-signal")).unwrap();
    assert!(resume(dir).status.success());
    assert_eq!(read(dir, "tickets").lines().count(), 6);
    assert!(!dir.join("run/job-1-retry-1.log").exists());
}

#[test]
fn interruption_reaches_the_probe_group_and_records_the_signal() {
    use std::{
        thread,
        time::{Duration, Instant},
    };
    for signal in ["INT", "TERM", "HUP"] {
        let temp = fixture();
        let dir = temp.path();
        fs::write(dir.join("hang"), "").unwrap();
        let mut child = cli(dir, "oracle", "slow")
            .args(["--timeout-secs", "20"])
            .spawn()
            .unwrap();
        let start = Instant::now();
        while !dir.join("probe-pid").exists() {
            assert!(child.try_wait().unwrap().is_none());
            assert!(start.elapsed() < Duration::from_secs(10));
            thread::sleep(Duration::from_millis(20));
        }
        assert!(Command::new("kill")
            .args([&format!("-{signal}"), &child.id().to_string()])
            .status()
            .unwrap()
            .success());
        assert!(!child.wait().unwrap().success());
        assert!(read(dir, "run/failure.json").contains(&format!("SIG{signal}")));
        let pid = read(dir, "probe-pid");
        for _ in 0..100 {
            if !Command::new("kill")
                .args(["-0", &pid])
                .output()
                .unwrap()
                .status
                .success()
            {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert!(!Command::new("kill")
            .args(["-0", &pid])
            .output()
            .unwrap()
            .status
            .success());
    }
}

fn metal_cli(dir: &Path) -> Command {
    metal_cli_with_tokens(dir, "2")
}

fn metal_cli_with_tokens(dir: &Path, tokens: &str) -> Command {
    // Let the real recording helper import the fixture's gpulock module.
    fs::write(
        dir.join("tools/metal_trace_record.py"),
        include_str!("../../tools/metal_trace_record.py"),
    )
    .unwrap();
    script(
        dir,
        "saragossa",
        r#"
import os, signal, sys, time
from pathlib import Path
assert os.environ["GPU_LOCK_HELD"] == "fake"
assert os.getpgrp() == os.getpid()
if Path("detach").exists():
    def stopped(*_):
        if not Path("released").exists():
            Path("stopped-under-lock").touch()
        sys.exit(0)
    signal.signal(signal.SIGTERM, stopped)
    Path("target-pid").write_text(str(os.getpid()))
    time.sleep(15)
"#,
    );
    script(
        dir,
        "xcrun",
        "import os, sys\nassert sys.argv[1] == 'xctrace'\nos.execvp('xctrace', sys.argv[1:])",
    );
    script(dir, "xctrace", include_str!("xctrace.py"));
    script(
        dir,
        "xcode-select",
        r#"
from pathlib import Path
import plistlib
p = Path("Applications/Instruments.app/Contents/Packages/GPU.instrdst/Contents/Templates/Metal System Trace.tracetemplate")
p.parent.mkdir(parents=True, exist_ok=True)
uid = plistlib.UID
p.write_bytes(plistlib.dumps({"$top":{"templateRunCommand":uid(0)}, "$objects":[
    {"_recordingControlState":uid(1)}, {"state":uid(2),"switchAttributes":uid(2)},
    {"NS.keys":[uid(3)],"NS.objects":[uid(4)]}, "shaderprofiler", False]}, fmt=plistlib.FMT_BINARY))
print(Path.cwd() / 'Developer')
"#,
    );
    fs::create_dir(dir.join("model")).unwrap();
    fs::write(dir.join("model/config.json"), "{}").unwrap();
    let mut cmd = command(dir);
    cmd.env("SARAGOSSA_QWEN4EXP_DIR", "model")
        .env("SARAGOSSA_TRACE_GPU_SECTIONS", "inherited")
        .args([
            "profile",
            "--metal",
            "--bin",
            "./saragossa",
            "--len",
            "4",
            "--ids",
            "p4.ids",
            "--tokens",
            tokens,
            "--out",
            "run",
            "--owner",
            "tester",
            "--prio",
            "25",
        ]);
    cmd
}

#[test]
fn metal_registers_target_inside_gate_and_exports_decode_only() {
    for (mode, flags, expected) in [
        ("", vec![], "encoder ms/step"),
        (
            "1",
            vec!["--sections", "--shader-timeline"],
            "sampled ms/step",
        ),
        (
            "dispatch",
            vec!["--dispatch", "--untraced-ms", "1.5"],
            "= +0.500000 ms/step",
        ),
        (
            "dispatch",
            vec!["--dispatch", "--abba", "abba.json", "--abba-arm", "B"],
            "= +0.250000 ms/step",
        ),
    ] {
        let temp = fixture();
        let dir = temp.path();
        if flags.contains(&"--abba") {
            let abba = serde_json::json!({
                "status":"passed","options":{"tests":["probe::moe_decode_ar_abba"]},
                "cells":{"4":{"takes":[{"position":{"arm":"B","warm":false},
                    "dispatch":{"tokens":128}, "decode_ns":160000000}]},"8":{}},
                "summary":{"4":{"b":{"median_ns":160000000}}}
            });
            fs::write(dir.join("abba.json"), abba.to_string()).unwrap();
        }
        let output = metal_cli(dir)
            .args(&flags)
            .env("FAKE_MODE", mode)
            .env(
                "FAKE_SHADER",
                if flags.contains(&"--shader-timeline") {
                    "1"
                } else {
                    ""
                },
            )
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(read(dir, "tickets").trim(), "run --owner tester --prio 25");
        assert!(dir.join("closed").exists());
        assert!(dir.join("released").exists());
        assert!(read(dir, "run/top.txt").contains(expected));
        assert!(String::from_utf8_lossy(&output.stdout).contains(expected));
        let doc: Value = serde_json::from_str(&read(dir, "run/decode.json")).unwrap();
        let steps: Vec<_> = doc["traceEvents"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|e| e["ph"] == "X" && e["pid"] == 3)
            .map(|e| e["args"]["decode_step"].as_u64().unwrap())
            .collect();
        assert_eq!(steps, [0, 1]);
    }
}

#[test]
fn metal_reaps_detached_target_after_recorder_exit_or_watchdog_kill() {
    for (scenario, cause) in [
        ("early-stop", None),
        ("failure", Some("xctrace record failed")),
        ("hang", Some("xctrace timed out after 2s")),
    ] {
        let temp = fixture();
        let dir = temp.path();
        fs::write(dir.join("detach"), "").unwrap();
        fs::write(dir.join(scenario), "").unwrap();
        let mut cmd = metal_cli(dir);
        if scenario == "hang" {
            cmd.args(["--timeout-secs", "2"]);
        }
        let output = cmd.env("FAKE_MODE", "").output().unwrap();
        let log = read(dir, "run/job-1.log");
        assert_eq!(output.status.success(), cause.is_none(), "{log}");
        if let Some(cause) = cause {
            assert!(log.contains(cause), "{log}");
        }
        assert!(dir.join("stopped-under-lock").exists(), "{log}");
        assert!(dir.join("released").exists(), "{log}");
        assert_eq!(dir.join("run/results.json").exists(), cause.is_none());
    }
}

#[test]
fn metal_rejects_oversized_dispatch_tables_before_admission() {
    for tokens in ["401".to_owned(), usize::MAX.to_string()] {
        let temp = fixture();
        let dir = temp.path();
        let output = metal_cli_with_tokens(dir, &tokens)
            .arg("--dispatch")
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("encoder row limit"));
        assert!(!dir.join("tickets").exists());
    }
    for (mode, tokens) in [("--dispatch", "400"), ("--sections", "401")] {
        let temp = fixture();
        let dir = temp.path();
        fs::write(dir.join("deny-start"), "").unwrap();
        let output = metal_cli_with_tokens(dir, tokens)
            .arg(mode)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(dir.join("tickets").exists());
        assert!(!dir.join("recorded").exists());
    }
}

#[test]
fn metal_fails_closed_and_can_repeat_export_without_a_second_gpu_ticket() {
    for fail in [
        "deny-start",
        "bad-record",
        "unregistered",
        "bad-export",
        "short",
        "no-counters",
    ] {
        let temp = fixture();
        let dir = temp.path();
        fs::write(dir.join(fail), "").unwrap();
        let output = metal_cli(dir)
            .arg("--dispatch")
            .env("FAKE_MODE", "dispatch")
            .output()
            .unwrap();
        assert!(!output.status.success(), "{fail}");
        assert!(!dir.join("run/results.json").exists());
        assert_eq!(dir.join("recorded").exists(), fail != "deny-start");
        if fail == "unregistered" {
            assert!(read(dir, "run/job-1.log").contains("before the target registered"));
        }
        if fail == "bad-export" {
            fs::remove_file(dir.join(fail)).unwrap();
            let output = command(dir)
                .args(["resume", "run/partial.json"])
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(read(dir, "tickets").lines().count(), 1);
            assert!(read(dir, "run/top.txt").contains("exact kernel sum"));
        }
    }
}

#[test]
fn metal_rejects_conflicting_options_and_bad_prompts_before_admission() {
    for args in [
        vec!["--sections", "--dispatch"],
        vec!["--mode", "1"],
        vec!["--top", "0"],
        vec!["--untraced-ms", "2"],
        vec![],
    ] {
        let temp = fixture();
        let dir = temp.path();
        let mut cmd = metal_cli(dir);
        if args.is_empty() {
            fs::write(dir.join("p4.ids"), "1, 2").unwrap();
        }
        assert!(!cmd.args(args).output().unwrap().status.success());
        assert!(!dir.join("tickets").exists());
    }
}
