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
os.execvp(cmd[0], cmd)
"#,
    );
    script(
        dir,
        "tools/bench_gate.py",
        r#"
import os, sys
assert os.environ['GPU_LOCK_HELD'] == 'fake'
if os.path.exists('veto'): sys.exit(3)
"#,
    );
    script(dir, "probe", include_str!("probe.py"));
    temp
}

fn command(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_xtask"));
    cmd.current_dir(dir)
        .env_remove("GPU_LOCK_HELD")
        .env_remove("SARAGOSSA_QWEN4EXP_DIR")
        .env_remove("SARAGOSSA_QWEN4_DIAG_IDS")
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
        cmd.args([
            "--arm",
            "B=SARAGOSSA_QWEN4_PREFILL_MOE_SEG=1",
            "--arm",
            "A=SARAGOSSA_QWEN4_PREFILL_MOE_SEG=0",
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
