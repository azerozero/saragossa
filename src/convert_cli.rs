//! Subcommands `convert-qwen4exp` (official FP8 → mixed q4e8 MLX affine)
//! and `convert` (official HF BF16 → affine u4/u8 gs64, MTP head kept).

use std::path::PathBuf;

use saragossa::devtools::convert::{
    convert_hf, convert_qwen4exp, plan_hf, ConvertOptions, HfConvertOptions,
};

use crate::{cli_error, CliResult};

const USAGE: &str = "usage: saragossa convert-qwen4exp --src <fp8> --dst <out> --source-revision <sha> [--source-repo <org/name>] [--converter-commit <sha>] [--only <unit,…>] [--verify] [--plan]";

pub(crate) fn run(args: impl Iterator<Item = String>) -> CliResult<()> {
    let mut src = None;
    let mut dst = None;
    let mut revision = None;
    let mut repo = None;
    let mut commit = None;
    let mut only = None;
    let mut verify = false;
    let mut plan_only = false;
    let mut args = args.peekable();
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| {
            args.next()
                .ok_or_else(|| cli_error(format!("{flag} expects a value\n{USAGE}")))
        };
        match arg.as_str() {
            "--src" => src = Some(PathBuf::from(value("--src")?)),
            "--dst" => dst = Some(PathBuf::from(value("--dst")?)),
            "--source-revision" => revision = Some(value("--source-revision")?),
            "--source-repo" => repo = Some(value("--source-repo")?),
            "--converter-commit" => commit = Some(value("--converter-commit")?),
            "--only" => {
                only = Some(
                    value("--only")?
                        .split(',')
                        .map(str::to_string)
                        .collect::<Vec<_>>(),
                )
            }
            "--verify" => verify = true,
            "--plan" => plan_only = true,
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(cli_error(format!("unknown argument: {other}\n{USAGE}"))),
        }
    }
    let options = ConvertOptions {
        src: src.ok_or_else(|| cli_error(format!("--src requis\n{USAGE}")))?,
        dst: dst.ok_or_else(|| cli_error(format!("--dst requis\n{USAGE}")))?,
        source_revision: revision
            .ok_or_else(|| cli_error(format!("--source-revision requis\n{USAGE}")))?,
        source_repo: repo,
        converter_commit: commit,
        only,
        verify,
        plan_only,
    };
    let report = convert_qwen4exp(&options)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

const HF_USAGE: &str = "usage: saragossa convert <HF bf16 dir> <out> [--bits 4|8] [--minmax] [--keep-8bit pattern,…] [--keep-bf16 pattern,…] [--bits-for pattern=N,…] [--imatrix <file>] [--audit-report <json>] [--verify] [--plan]\n\
--plan checks headers and estimates shard bytes without writing or reading weights;\n\
default: u4 gs64 least squares; a pattern is a substring of the HF tensor name;\n\
--imatrix weights the least squares by E[x²] (format tools/quant/imatrix.py);\n\
--audit-report writes the input columns that concentrate the weighted error or have an abnormally small |w|";

fn patterns(value: &str) -> Vec<String> {
    value
        .split(',')
        .filter(|item| !item.is_empty())
        .map(str::to_string)
        .collect()
}

pub(crate) fn run_hf(args: impl Iterator<Item = String>) -> CliResult<()> {
    let mut positional = Vec::new();
    let mut plan_only = false;
    let mut options = HfConvertOptions {
        src: PathBuf::new(),
        dst: PathBuf::new(),
        bits: 4,
        minmax: false,
        keep_8bit: Vec::new(),
        keep_bf16: Vec::new(),
        verify: false,
        imatrix: None,
        bits_for: Vec::new(),
        audit_report: None,
    };
    let mut args = args.peekable();
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| {
            args.next()
                .ok_or_else(|| cli_error(format!("{flag} expects a value\n{HF_USAGE}")))
        };
        match arg.as_str() {
            "--bits" => {
                options.bits = value("--bits")?
                    .parse()
                    .map_err(|_| cli_error(format!("--bits: 4 or 8\n{HF_USAGE}")))?
            }
            "--minmax" => options.minmax = true,
            "--keep-8bit" => options.keep_8bit = patterns(&value("--keep-8bit")?),
            "--keep-bf16" => options.keep_bf16 = patterns(&value("--keep-bf16")?),
            "--imatrix" => options.imatrix = Some(PathBuf::from(value("--imatrix")?)),
            "--bits-for" => {
                for item in patterns(&value("--bits-for")?) {
                    let parsed = item.rsplit_once('=').and_then(|(pattern, bits)| {
                        Some((pattern.to_string(), bits.parse().ok()?))
                    });
                    options.bits_for.push(parsed.ok_or_else(|| {
                        cli_error(format!(
                            "--bits-for: expected pattern=bits, {item}\n{HF_USAGE}"
                        ))
                    })?);
                }
            }
            "--audit-report" => {
                options.audit_report = Some(PathBuf::from(value("--audit-report")?));
            }
            "--verify" => options.verify = true,
            "--plan" => plan_only = true,
            "--help" | "-h" => {
                println!("{HF_USAGE}");
                return Ok(());
            }
            other if other.starts_with('-') => {
                return Err(cli_error(format!("unknown argument: {other}\n{HF_USAGE}")))
            }
            other => positional.push(PathBuf::from(other)),
        }
    }
    let [src, dst] = <[PathBuf; 2]>::try_from(positional)
        .map_err(|_| cli_error(format!("source and output required\n{HF_USAGE}")))?;
    options.src = src;
    options.dst = dst;
    if plan_only {
        println!("{}", serde_json::to_string_pretty(&plan_hf(&options)?)?);
    } else {
        let report = convert_hf(&options)?;
        for (option, names) in &report.skipped_bf16 {
            let count = names.len();
            let noun = if count == 1 { "tensor" } else { "tensors" };
            eprintln!("{option}: {count} {noun} kept in BF16 by Qwen4 recipe");
        }
        println!("{}", serde_json::to_string_pretty(&report)?);
    }
    Ok(())
}
