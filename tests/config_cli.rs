//! Configuration, startup errors and diagnostic output without model weights.

use std::process::Command;

fn run(args: &[&str]) -> std::process::Output {
    command().args(args).output().expect("launch")
}

fn command() -> Command {
    let mut command = cli();
    command.arg("config");
    command
}

fn cli() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_saragossa"));
    // Test only the supplied configuration, without mutating the parent process.
    for (name, _) in std::env::vars_os() {
        if name
            .to_str()
            .is_some_and(|n| n.starts_with("SARAGOSSA_") || n.starts_with("RETI_"))
        {
            command.env_remove(name);
        }
    }
    command
}

const PREFIX_LIMITS: [&str; 3] = [
    "SARAGOSSA_RUST_PREFIX_CACHE_CAP",
    "SARAGOSSA_RUST_PREFIX_CACHE_BYTES",
    "SARAGOSSA_SERVE_PREFIX_CACHE_BYTES",
];

#[test]
fn malformed_prefix_limits_fail_before_model_resolution() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    for args in [
        &["run", "./missing"][..],
        &["run", "./missing", "--prompt", "hello"],
        &["--model-dir", "./missing", "--prompt", "hello"],
        &["bench", "--model-dir", "./missing"],
        #[cfg(feature = "serve")]
        &[
            "serve",
            "--model",
            "a=./missing",
            "--preload",
            "--socket",
            "./test.sock",
            "--set",
            "serve.prefix_cache_bytes=512",
            "--qwen4-prefix-cache-bytes",
            "1024",
        ],
    ] {
        for name in PREFIX_LIMITS {
            let output = cli()
                .current_dir(dir.path())
                .args(args)
                .env("SARAGOSSA_RUST_PREFIX_CACHE_CAP", "0")
                .env(name, "bad")
                .output()?;
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(2), "{args:?}: {stderr}");
            assert!(stderr.contains(name), "{args:?}: {stderr}");
            assert!(!stderr.contains("missing"), "{args:?}: {stderr}");
        }
    }
    Ok(())
}

#[test]
fn doctor_reports_invalid_prefix_limits_and_continues() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    for name in PREFIX_LIMITS {
        let output = cli()
            .current_dir(dir.path())
            .args(["doctor", "--json", "--model-dir", "./missing"])
            .env(name, "-1")
            .output()?;
        assert_eq!(output.status.code(), Some(2));
        let report: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(report["ok"], false);
        let checks = report["health"]
            .as_array()
            .expect("invariant: health array");
        let prefix: Vec<_> = checks
            .iter()
            .filter(|c| c["name"] == "prefix-cache")
            .collect();
        assert_eq!(prefix.len(), 1);
        assert_eq!(prefix[0]["result"], "fail");
        assert!(prefix[0]["detail"]
            .as_str()
            .is_some_and(|s| s.contains(name)));
        assert!(checks.iter().any(|c| c["name"] == "model missing"));
    }
    let output = cli()
        .current_dir(dir.path())
        .args(["doctor", "--model-dir", "."])
        .env(PREFIX_LIMITS[0], "bad")
        .output()?;
    assert_eq!(output.status.code(), Some(2));
    let markdown = String::from_utf8_lossy(&output.stdout);
    assert!(markdown.contains("✗ **prefix-cache**"));
    assert!(markdown.contains(PREFIX_LIMITS[0]));
    assert!(markdown.contains("### FIT-CHECK"));
    Ok(())
}

#[test]
fn print_tracks_qwen4_fast_default_presets_and_overrides() -> std::io::Result<()> {
    let flag = "SARAGOSSA_QWEN4_PREFILL_FAST";
    let default = if cfg!(gpu_metal) {
        "true  # default"
    } else {
        "false  # default"
    };
    for (preset, value, expected) in [
        (None, None, default),
        (None, Some("invalid"), default),
        (Some("exact"), None, "false  # preset exact"),
        (Some("fast"), None, "true  # preset fast"),
        (
            Some("fast"),
            Some("0"),
            "false  # env SARAGOSSA_QWEN4_PREFILL_FAST",
        ),
        (
            Some("exact"),
            Some("1"),
            "true  # env SARAGOSSA_QWEN4_PREFILL_FAST",
        ),
    ] {
        let mut cmd = command();
        cmd.arg("print");
        if let Some(name) = preset {
            cmd.args(["--profile", name]);
        }
        if let Some(value) = value {
            cmd.env(flag, value);
        }
        let output = cmd.output()?;
        assert!(output.status.success());
        let text = String::from_utf8_lossy(&output.stdout);
        let line = format!("acceleration.qwen4_prefill_fast = {expected}");
        assert!(
            text.lines().any(|row| row == line),
            "missing {line}: {text}"
        );
    }
    Ok(())
}

#[test]
fn greedy_help_lists_encode_ahead_with_the_default_switches() -> std::io::Result<()> {
    let output = cli().args(["qwen4-greedy", "--help"]).output()?;
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    assert!(help.lines().any(|line| line
        .trim_start()
        .starts_with("SARAGOSSA_QWEN4_ENCODE_AHEAD ")));
    assert!(help.contains("--set acceleration.qwen4_encode_ahead=false"));
    Ok(())
}

#[test]
fn print_tracks_flash_next_kernels_and_schedule() -> std::io::Result<()> {
    let help = cli().args(["qwen4-greedy", "--help"]).output()?;
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).lines().any(|line| {
        line.trim_start().starts_with("SARAGOSSA_QWEN4_MOE_DECODE ")
            && line.contains("Three-dispatch MoE")
    }));
    let output = run(&["print"]);
    assert!(output.status.success());
    let text = String::from_utf8_lossy(&output.stdout);
    let follows_fast = "same as acceleration.qwen4_prefill_fast  # default";
    for key in [
        "qwen4_qsa_onepass",
        "qwen4_prefill_dn_pipelined",
        "qwen4_prefill_moe_seg",
    ] {
        let line = format!("acceleration.{key} = {follows_fast}");
        assert!(text.contains(&line), "{text}");
    }
    for line in [
        "acceleration.qwen4_prefill_moe_seg_variant = bm32  # default",
        "acceleration.qwen4_qsa_indexed_ar = true  # default",
        "acceleration.qwen4_moe_decode = true  # default",
        "acceleration.moe_shared_u8 = true for Flash-Next, false elsewhere  # default",
        "acceleration.qwen4_hc_boundary = true  # default",
        "acceleration.qwen4_encode_ahead = true  # default",
    ] {
        assert!(text.contains(line), "{text}");
    }
    for value in [None, Some("invalid")] {
        let mut cmd = command();
        cmd.args(["print", "--profile", "exact"]);
        if let Some(value) = value {
            cmd.env("SARAGOSSA_QWEN4_ENCODE_AHEAD", value);
        }
        let output = cmd.output()?;
        assert!(output.status.success());
        let text = String::from_utf8_lossy(&output.stdout);
        for key in ["qwen4_moe_decode", "qwen4_encode_ahead"] {
            assert!(
                text.contains(&format!("acceleration.{key} = false  # preset exact")),
                "{text}"
            );
        }
    }
    let output = command()
        .args(["print", "--profile", "fast"])
        .env("SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT", "base")
        .env("SARAGOSSA_QWEN4_MOE_DECODE", "0")
        .env("SARAGOSSA_RUST_MOE_SHARED_U8", "0")
        .env("SARAGOSSA_QWEN4_ENCODE_AHEAD", "0")
        .output()?;
    assert!(output.status.success());
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("acceleration.qwen4_prefill_moe_seg_variant = base  # env"));
    assert!(text.contains("acceleration.qwen4_moe_decode = false  # env"));
    assert!(text.contains("acceleration.moe_shared_u8 = false  # env"));
    assert!(text.contains("acceleration.qwen4_encode_ahead = false  # env"));
    Ok(())
}

#[test]
fn check_and_print() {
    let dir = std::env::temp_dir().join(format!("saragossa-config-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("directory");
    let good = dir.join("good.toml");
    let bad = dir.join("bad.toml");
    std::fs::write(
        &good,
        "extends = \"low-mem\"\n[serve]\nread_timeout_secs = 9\n",
    )
    .expect("good");
    std::fs::write(&bad, "[serve]\nqueue = 1\nnope = 2\n").expect("bad");
    let (good, bad) = (good.to_str().expect("utf8"), bad.to_str().expect("utf8"));

    assert!(run(&["check", good]).status.success());
    let out = run(&["check", bad]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("line 3, column 1"));
    assert!(!run(&["check", "/nonexistent.toml"]).status.success());

    let out = run(&["print", good, "--set", "serve.queue=5"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}");
    assert!(text.contains("serve.queue = 5  # --set"), "{text}");
    assert!(
        text.contains("serve.model_pool = 1  # preset low-mem"),
        "{text}"
    );
    assert!(
        text.contains("serve.max_tokens_cap = 4096  # default"),
        "{text}"
    );
    // Empty or invalid env: no env origin; valid legacy alias: env origin.
    let print_with = |name: &str, value: &str| {
        let out = command()
            .arg("print")
            .env(name, value)
            .output()
            .expect("launch");
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    assert!(print_with("SARAGOSSA_SERVE_QUEUE", "").contains("serve.queue = 32  # default"));
    assert!(print_with("SARAGOSSA_SERVE_QUEUE", "abc").contains("serve.queue = 32  # default"));
    assert!(print_with("RETI_SERVE_QUEUE", "7").contains("serve.queue = 7  # env RETI_SERVE_QUEUE"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn help_exits_zero_even_with_an_invalid_inherited_config() {
    for args in [vec!["--help"], vec!["check", "--help"], vec!["print", "-h"]] {
        let output = command()
            .args(args)
            .env("SARAGOSSA_CONFIG", "/nonexistent/profile.toml")
            .output()
            .expect("invariant: test binary available");
        assert_eq!(output.status.code(), Some(0));
        assert!(output.stderr.is_empty());
        assert!(String::from_utf8_lossy(&output.stdout).starts_with("Usage:"));
    }
}

#[test]
fn named_presets_files_and_environment_config_resolve_consistently() {
    let dir = std::env::temp_dir().join(format!("saragossa-config-names-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("invariant: temporary directory");
    std::fs::write(
        dir.join("fast"),
        "extends = \"exact\"\n[serve]\nqueue = 9\n",
    )
    .expect("invariant: temporary profile");
    for (source, expected) in [
        (
            "fast",
            "acceleration.qwen4_prefill_fast = true  # preset fast",
        ),
        (
            "./fast",
            "acceleration.qwen4_prefill_fast = false  # preset exact",
        ),
    ] {
        let out = command()
            .current_dir(&dir)
            .args(["print", "--profile", source])
            .output()
            .expect("invariant: test binary available");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains(expected));
    }
    let out = command()
        .current_dir(&dir)
        .arg("print")
        .env("SARAGOSSA_CONFIG", "./fast")
        .output()
        .expect("invariant: test binary available");
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("serve.queue = 9  # profile ./fast"));
    assert!(!command()
        .current_dir(&dir)
        .args(["print", "./missing/fast"])
        .output()
        .expect("invariant: test binary available")
        .status
        .success());
    std::fs::remove_dir_all(dir).expect("invariant: remove fixture");
}

#[test]
fn effective_output_preserves_rates_disable_values_and_boolean_meaning() {
    let output = command()
        .args(["print", "--profile", "fast", "--set", "serve.queue=5"])
        .env("SARAGOSSA_SERVE_QUEUE", "7")
        .env("SARAGOSSA_RUST_MAX_TOK_S", "2.5")
        .env("SARAGOSSA_SERVE_PREFIX_CACHE_BYTES", "0")
        .env("SARAGOSSA_RUST_IDLE_UNLOAD_SECS", "0")
        .env("SARAGOSSA_SERVE_AUTO_YIELD_DYNAMIC", "off")
        .env("SARAGOSSA_SERVE_AUTO_YIELD", "ON")
        .env("SARAGOSSA_QWEN4_PREFILL_FAST", "false")
        .output()
        .expect("invariant: test binary available");
    assert_eq!(output.status.code(), Some(0));
    let text = String::from_utf8_lossy(&output.stdout);
    for line in [
        "serve.queue = 5  # --set",
        "serve.max_tok_s = 2.5  # env SARAGOSSA_RUST_MAX_TOK_S",
        "serve.prefix_cache_bytes = 0  # env SARAGOSSA_SERVE_PREFIX_CACHE_BYTES",
        "serve.idle_unload_secs = 0  # env SARAGOSSA_RUST_IDLE_UNLOAD_SECS",
        "serve.auto_yield_dynamic = false  # env SARAGOSSA_SERVE_AUTO_YIELD_DYNAMIC",
        "serve.auto_yield = true  # env SARAGOSSA_SERVE_AUTO_YIELD",
        "acceleration.qwen4_prefill_fast = false  # env SARAGOSSA_QWEN4_PREFILL_FAST",
    ] {
        assert!(text.contains(line), "missing {line}: {text}");
    }
}
