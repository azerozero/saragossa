//! Entrée de validation Qwen4 sur identifiants, indépendante du template chat.

use std::path::PathBuf;

use saragossa::qwen4_exp::Qwen4ExpReference;
use saragossa::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;

use crate::{cli_error, next_value, CliResult, RuntimeKind};

const USAGE: &str = "saragossa qwen4-greedy <dossier> (--check | --input-ids 1,2,... [--max-tokens N] [--backend cpu|metal])";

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
    let mut ids = None;
    let mut count = 1;
    let mut backend = RuntimeKind::default_backend();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--check" => check = true,
            "--input-ids" => {
                ids = Some(
                    next_value(&mut args, "--input-ids")?
                        .split(',')
                        .map(|s| s.trim().parse::<usize>())
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
            "--backend" => backend = RuntimeKind::parse(&next_value(&mut args, "--backend")?)?,
            "--max-tokens" => count = next_value(&mut args, "--max-tokens")?.parse::<usize>()?,
            _ => return Err(cli_error(USAGE)),
        }
    }
    if check == ids.is_some() || count == 0 {
        return Err(cli_error(USAGE));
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
        RuntimeKind::Metal => saragossa::greedy_qwen4_ids(checkpoint, &ids, count)?,
        #[cfg(not(gpu_metal))]
        RuntimeKind::Metal => return Err(cli_error("backend Metal indisponible")),
    };
    println!("{}", serde_json::to_string(&tokens)?);
    Ok(())
}
