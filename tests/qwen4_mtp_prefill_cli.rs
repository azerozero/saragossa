//! Opt-in CLI check against a prebuilt main binary. No build or benchmark is
//! launched by default. Supply SARAGOSSA_QWEN4_BASELINE_BIN,
//! SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_MTP_PROMPTS (comma-separated
//! paths to code512, prose512, code4096 and prose4096 token-id files).
//! Run this ignored test only under the campaign's normal GPU admission.

#![cfg(gpu_metal)]

use std::path::Path;
use std::process::Command;

type CheckResult<T> = Result<T, Box<dyn std::error::Error>>;

fn run(
    binary: &Path,
    model: &Path,
    prompt: &str,
    fast: bool,
    depth: usize,
    count: usize,
) -> CheckResult<(Vec<usize>, serde_json::Value)> {
    let output = Command::new(binary)
        .arg("qwen4-greedy")
        .arg(model)
        .args(["--backend", "metal", "--input-ids"])
        .arg(format!("@{prompt}"))
        .arg("--max-tokens")
        .arg(count.to_string())
        .arg("--mtp-depth")
        .arg(depth.to_string())
        .arg("--timings")
        .env("SARAGOSSA_QWEN4_PREFILL_FAST", if fast { "1" } else { "0" })
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "qwen4-greedy failed (FAST={fast}, depth={depth}): {}",
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    let tokens: Vec<usize> = serde_json::from_slice(&output.stdout)?;
    assert_eq!(tokens.len(), count);
    let timings = String::from_utf8(output.stderr)?
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .find(|value| value.get("prefill_s").is_some())
        .ok_or("CLI timing report missing")?;
    for key in ["prefill_s", "first_step_s", "decode_s", "tokens_per_cycle"] {
        let value = timings[key].as_f64().ok_or("CLI timing field missing")?;
        assert!(value.is_finite() && value >= 0.0, "invalid {key}");
    }
    assert_eq!(timings["mtp_depth"].as_u64(), Some(depth as u64));
    Ok((tokens, timings))
}

#[test]
#[ignore = "real weights, prebuilt main binary and four prompt-id files; GPU admission required"]
fn qwen4_mtp_prefill_cli_p1_and_fast_first_token() -> CheckResult<()> {
    let baseline = std::env::var("SARAGOSSA_QWEN4_BASELINE_BIN")?;
    let model = std::env::var("SARAGOSSA_QWEN4EXP_DIR")?;
    let prompts = std::env::var("SARAGOSSA_QWEN4_MTP_PROMPTS")?;
    let prompts: Vec<_> = prompts.split(',').map(str::trim).collect();
    assert_eq!(prompts.len(), 4, "P1 requires the four registered prompts");
    let candidate = Path::new(env!("CARGO_BIN_EXE_saragossa"));
    for prompt in prompts {
        let (main_off, _) = run(
            Path::new(&baseline),
            Path::new(&model),
            prompt,
            false,
            1,
            128,
        )?;
        let (off, _) = run(candidate, Path::new(&model), prompt, false, 1, 128)?;
        assert_eq!(off, main_off, "P1 flag-off ids differ: {prompt}");
        let (fast, timings) = run(candidate, Path::new(&model), prompt, true, 1, 128)?;
        let (trunk, _) = run(candidate, Path::new(&model), prompt, true, 0, 1)?;
        assert_eq!(
            fast.first(),
            trunk.first(),
            "FAST trunk first token: {prompt}"
        );
        let agreement = fast.iter().zip(&off).filter(|(a, b)| a == b).count();
        let first = fast
            .iter()
            .zip(&off)
            .position(|(a, b)| a != b)
            .map(|i| (i, off[i], fast[i]));
        eprintln!(
            "{prompt}: FAST agreement={agreement}/128 first_divergence(step,off,fast)={first:?} prefill_s={} tokens_per_cycle={}",
            timings["prefill_s"], timings["tokens_per_cycle"]
        );
    }
    Ok(())
}
