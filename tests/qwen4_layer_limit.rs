//! CLI depth reporting and CPU generation with the actual process environment.
#![cfg(feature = "devtools")]

use saragossa::devtools;
use std::path::Path;
use std::process::Command;

#[path = "support/qwen4exp_mini.rs"]
mod fixture;

fn greedy(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_saragossa"));
    command
        .arg("qwen4-greedy")
        .arg(dir)
        .args(["--backend", "cpu"])
        .env_remove("SARAGOSSA_QWEN4_DFLASH_DIR")
        .env_remove("SARAGOSSA_DEV_LAYER_LIMIT");
    command
}

#[test]
fn qwen4_layer_limit_cli_matches_physical_prefix() -> Result<(), Box<dyn std::error::Error>> {
    let full = tempfile::tempdir()?;
    let prefix = tempfile::tempdir()?;
    fixture::resident_fixture(full.path(), false, 4)?;
    fixture::resident_fixture(prefix.path(), false, 3)?;
    let limited = || {
        let mut command = greedy(full.path());
        command.env("SARAGOSSA_DEV_LAYER_LIMIT", "3");
        command
    };
    let check = limited().arg("--check").output()?;
    assert!(check.status.success(), "{check:?}");
    let notice = "saragossa: SARAGOSSA_DEV_LAYER_LIMIT=3, running 3 of 4 layers (development only)";
    let report: serde_json::Value = serde_json::from_slice(&check.stdout)?;
    assert_eq!(report["layers"], 3);
    assert_eq!(report["native_layers"], 4);
    assert_eq!(report["truncated"], true);

    let args = ["--input-ids", "1,2,3,4", "--max-tokens", "3"];
    let actual = limited().args(args).output()?;
    let oracle = greedy(prefix.path()).args(args).output()?;
    assert!(actual.status.success(), "{actual:?}");
    assert!(oracle.status.success(), "{oracle:?}");
    for output in [&check, &actual] {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let notices: Vec<_> = stderr
            .lines()
            .filter(|line| line.contains("SARAGOSSA_DEV_LAYER_LIMIT"))
            .collect();
        assert_eq!(notices, [notice]);
    }
    assert!(!String::from_utf8_lossy(&oracle.stderr).contains("SARAGOSSA_DEV_LAYER_LIMIT"));
    assert_eq!(actual.stdout, oracle.stdout);
    let invalid = greedy(full.path())
        .env("SARAGOSSA_DEV_LAYER_LIMIT", "2")
        .arg("--check")
        .output()?;
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("QSA"));
    Ok(())
}
