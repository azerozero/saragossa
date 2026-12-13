//! Qwen4 validation entry point on token ids, independent of the chat template.

use std::path::PathBuf;

use saragossa::qwen4_exp::Qwen4ExpReference;
use saragossa::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;

use crate::{cli_error, next_value, CliResult, RuntimeKind};

const USAGE: &str = "saragossa qwen4-greedy <dossier> (--check | --input-ids 1,2,...|@file [--max-tokens N] [--backend cpu|metal] [--mtp-depth 0..7] [--timings])";

pub(super) fn run(args: impl IntoIterator<Item = String>) -> CliResult<()> {
    let mut args = args.into_iter();
    let Some(dir) = args.next() else {
        return Err(cli_error(USAGE));
    };
    if matches!(dir.as_str(), "--help" | "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let mut check = false;
    let mut timings = false;
    let mut ids = None;
    let mut count = 1;
    let mut mtp_depth = None;
    let mut backend = RuntimeKind::default_backend();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--check" => check = true,
            "--timings" => timings = true,
            "--input-ids" => {
                // `@path` reads the list from a file: a 256k-token list
                // exceeds the command-line limit.
                let value = next_value(&mut args, "--input-ids")?;
                let value = match value.strip_prefix('@') {
                    Some(path) => std::fs::read_to_string(path)?,
                    None => value,
                };
                ids = Some(
                    value
                        .split(',')
                        .map(|s| s.trim().parse::<usize>())
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
            "--backend" => backend = RuntimeKind::parse(&next_value(&mut args, "--backend")?)?,
            "--max-tokens" => count = next_value(&mut args, "--max-tokens")?.parse::<usize>()?,
            "--mtp-depth" => {
                mtp_depth = Some(next_value(&mut args, "--mtp-depth")?.parse::<usize>()?)
            }
            _ => return Err(cli_error(USAGE)),
        }
    }
    if check == ids.is_some() || count == 0 {
        return Err(cli_error(USAGE));
    }
    if mtp_depth.is_some() && (check || !matches!(backend, RuntimeKind::Metal)) {
        return Err(cli_error(
            "--mtp-depth requires --input-ids and --backend metal",
        ));
    }
    if mtp_depth.is_some_and(|depth| depth > 7) {
        return Err(cli_error("--mtp-depth must be between 0 and 7"));
    }
    let checkpoint = Qwen4ExpCheckpoint::open(&PathBuf::from(dir))?;
    if check {
        println!(
            "{}",
            serde_json::json!({"layers": checkpoint.config.layer_kinds.len(), "experts": checkpoint.config.experts, "experts_per_token": checkpoint.config.top_k, "ngram_width": checkpoint.ngram_width()})
        );
        return Ok(());
    }
    let ids = ids.ok_or_else(|| cli_error(USAGE))?;
    let tokens = match backend {
        RuntimeKind::Cpu => Qwen4ExpReference::new(checkpoint).greedy_ids(&ids, count)?,
        #[cfg(gpu_metal)]
        RuntimeKind::Metal => {
            let run = match mtp_depth {
                Some(depth) => saragossa::speculative_qwen4_ids(checkpoint, &ids, count, depth)?,
                None => saragossa::greedy_qwen4_ids(checkpoint, &ids, count)?,
            };
            if timings {
                let mut report = serde_json::json!({
                    "prompt": ids.len(),
                    "tokens": run.tokens.len(),
                    "load_s": run.load.as_secs_f64(),
                    "prefill_s": run.prefill.as_secs_f64(),
                    "first_step_s": run.first_step.as_secs_f64(),
                    "decode_s": run.decode.as_secs_f64(),
                    "device_bytes": run.device_bytes,
                });
                if let Some(depth) = mtp_depth {
                    report["mtp_depth"] = serde_json::json!(depth);
                    report["tokens_per_cycle"] = serde_json::json!(run.tokens_per_cycle);
                }
                eprintln!("{report}");
            }
            run.tokens
        }
        #[cfg(not(gpu_metal))]
        RuntimeKind::Metal => {
            let _ = timings; // only reported by the Metal backend
            return Err(cli_error("backend Metal indisponible"));
        }
    };
    println!("{}", serde_json::to_string(&tokens)?);
    Ok(())
}
