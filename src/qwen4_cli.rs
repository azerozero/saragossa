//! Qwen4 validation entry point on token ids, independent of the chat template.

use std::path::PathBuf;

use saragossa::qwen4_exp::Qwen4ExpReference;
use saragossa::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;

use crate::{cli_error, next_value, CliResult, RuntimeKind};

const USAGE: &str = "saragossa qwen4-greedy <directory> (--check | --input-ids 1,2,...|@file [--max-tokens N] [--backend cpu|metal] [--mtp-depth 0..7] [--timings]) [--profile NAME|FILE] [--set section.key=value]...
Profiles: exact, fast, low-mem, throughput or a TOML file. --config is an alias. SARAGOSSA_CONFIG supplies the default profile.
Flash-Next Metal defaults to FAST prefill (2048 rows) and the following optimizations where eligible.
Set a switch in the left column to 0 before startup to disable that optimization.
  SARAGOSSA_QWEN4_QSA_ONEPASS           One-pass sparse prefill
  SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED  Pipelined DeltaNet scan
  SARAGOSSA_QWEN4_PREFILL_MOE_SEG       Compact MoE (SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT=bm32)
  SARAGOSSA_QWEN4_QSA_INDEXED_AR        Indexed sparse AR attention
  SARAGOSSA_QWEN4_ENCODE_AHEAD          Record one AR step or depth-one MTP verifier ahead on the CPU
  SARAGOSSA_RUST_MOE_SHARED_U8          Fused u8 shared expert (default on for Flash-Next only)
  SARAGOSSA_QWEN4_HC_BOUNDARY           Two-dispatch hyper-connection boundaries
  SARAGOSSA_QWEN4_QSA_BF16_KV           Temporary bf16 KV mirror for one-pass sparse prefill
  SARAGOSSA_QWEN4_MOE_DECODE            Three-dispatch MoE for greedy AR and depth-one MTP (requires shared u8)
Use --profile exact for reference arithmetic. Inspect settings with saragossa config print.
Use --set acceleration.qwen4_encode_ahead=false for serial command recording.
SARAGOSSA_QWEN4_DECODE_TRACE=1 prints decode encode/wait times (devtools only, off by default).
SARAGOSSA_DEV_LAYER_LIMIT=N keeps the first N trunk layers for development only.
SARAGOSSA_QWEN4_DFLASH_DIR opts into resident BF16 DFlash2 drafting with Metal verification (devtools feature, without --mtp-depth).
SARAGOSSA_QWEN4_DFLASH_WIDTH accepts adaptive (default), 8 or 4. SARAGOSSA_QWEN4_DFLASH_CALIBRATED=0 restores the DF04 4/8 adaptive rule.
SARAGOSSA_QWEN4_DFLASH_CALIB appends per-cycle JSONL to the given path. SARAGOSSA_QWEN4_DFLASH_ORACLE=1 restores the sequential oracle.";

pub(super) fn run(args: impl IntoIterator<Item = String>) -> CliResult<()> {
    let raw: Vec<_> = args.into_iter().collect();
    if raw
        .iter()
        .any(|arg| matches!(arg.as_str(), "--help" | "-h"))
    {
        println!("{USAGE}");
        return Ok(());
    }
    let profile_args = crate::profile_args::ProfileArgs::take(raw)?;
    let resolved = profile_args.resolve()?;
    let parsed = Qwen4Args::parse(&resolved.profile, profile_args.rest)?;
    resolved.install();
    saragossa::initialize_kernel_environment();
    execute(parsed)
}

#[derive(Debug)]
struct Qwen4Args {
    dir: PathBuf,
    check: bool,
    timings: bool,
    ids: Option<Vec<usize>>,
    count: usize,
    mtp_depth: Option<usize>,
    backend: RuntimeKind,
}

impl Qwen4Args {
    fn parse(
        profile: &saragossa::runtime_flags::Profile,
        args: impl IntoIterator<Item = String>,
    ) -> CliResult<Self> {
        let mut args = args.into_iter();
        let dir = args.next().ok_or_else(|| cli_error(USAGE))?;
        let mut check = false;
        let mut timings = false;
        let mut ids = None;
        let mut count = 1;
        let mut mtp_depth = None;
        let mut backend = match profile.engine.backend.as_deref() {
            Some(value) => RuntimeKind::parse(value)?,
            None => RuntimeKind::default_backend(),
        };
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
                "--max-tokens" => {
                    count = next_value(&mut args, "--max-tokens")?.parse::<usize>()?
                }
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
        Ok(Self {
            dir: dir.into(),
            check,
            timings,
            ids,
            count,
            mtp_depth,
            backend,
        })
    }
}

fn execute(args: Qwen4Args) -> CliResult<()> {
    let Qwen4Args {
        dir,
        check,
        timings,
        ids,
        count,
        mtp_depth,
        backend,
    } = args;
    let dflash_dir = saragossa::runtime_flags::qwen4_dflash_dir();
    if dflash_dir.is_some()
        && (check || !matches!(backend, RuntimeKind::Metal) || mtp_depth.is_some())
    {
        return Err(cli_error(
            "SARAGOSSA_QWEN4_DFLASH_DIR requires --input-ids and --backend metal, without --mtp-depth",
        ));
    }
    let checkpoint = Qwen4ExpCheckpoint::open(&dir)?;
    let layers = checkpoint.config.layer_kinds.len();
    let native_layers = checkpoint.native_layers;
    let truncated = layers != native_layers;
    if check {
        println!(
            "{}",
            serde_json::json!({
                "layers": layers,
                "native_layers": native_layers,
                "truncated": truncated,
                "experts": checkpoint.config.experts,
                "experts_per_token": checkpoint.config.top_k,
                "ngram_width": checkpoint.ngram_width(),
            })
        );
        return Ok(());
    }
    let ids = ids.ok_or_else(|| cli_error(USAGE))?;
    let tokens = match backend {
        RuntimeKind::Cpu => Qwen4ExpReference::new(checkpoint).greedy_ids(&ids, count)?,
        #[cfg(gpu_metal)]
        RuntimeKind::Metal => {
            let (run, dflash_report) = match (dflash_dir.as_deref(), mtp_depth) {
                (Some(directory), _) => {
                    let (run, stats) =
                        saragossa::dflash_qwen4_ids(checkpoint, &ids, count, directory)?;
                    let report = serde_json::json!({
                        "cycles": stats.cycles,
                        "proposed": stats.proposed,
                        "accepted": stats.accepted,
                        "acceptance_length": stats.acceptance_length(),
                        "tok_s": run.tokens.len() as f64
                            / run.decode.as_secs_f64().max(f64::MIN_POSITIVE),
                        "oracle": saragossa::runtime_flags::qwen4_dflash_oracle(),
                    });
                    (run, Some(report))
                }
                (_, Some(depth)) => (
                    saragossa::speculative_qwen4_ids(checkpoint, &ids, count, depth)?,
                    None,
                ),
                (_, None) => (saragossa::greedy_qwen4_ids(checkpoint, &ids, count)?, None),
            };
            if timings || dflash_report.is_some() {
                let mut report = serde_json::json!({
                    "layers": layers,
                    "native_layers": native_layers,
                    "truncated": truncated,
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
                if let Some(stats) = dflash_report {
                    report["dflash"] = stats;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_options_are_accepted_before_or_after_the_model() {
        for raw in [
            vec!["--profile", "fast", "local-model", "--check"],
            vec!["local-model", "--config", "fast", "--check"],
        ] {
            let profile_args = crate::profile_args::ProfileArgs::take_with_source(
                raw.into_iter().map(String::from),
                None,
            )
            .expect("invariant: profile arguments");
            let resolved = profile_args.resolve().expect("invariant: built-in preset");
            let args = Qwen4Args::parse(&resolved.profile, profile_args.rest)
                .expect("invariant: parse without loading a model");
            assert!(args.check);
            assert_eq!(args.dir, PathBuf::from("local-model"));
            assert_eq!(resolved.profile.acceleration.qwen4_prefill_fast, Some(true));
        }
    }

    #[test]
    fn dedicated_backend_overrides_set_and_legacy_token_default_is_kept() {
        let resolved = saragossa::runtime_flags::Resolved::resolve(
            Some("exact"),
            &["engine.backend=cpu".into()],
        )
        .expect("invariant: valid profile");
        let args = Qwen4Args::parse(
            &resolved.profile,
            ["local-model", "--input-ids", "1,2", "--backend", "metal"].map(String::from),
        )
        .expect("invariant: parse only");
        assert_eq!(args.backend, RuntimeKind::Metal);
        assert_eq!(args.count, 1);
        assert_eq!(args.ids, Some(vec![1, 2]));
    }
}
