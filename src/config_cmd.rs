//! `saragossa config check|print`: inspect profiles without a model or device.

use saragossa::runtime_flags::{Resolved, PRESETS};

use crate::profile_args::ProfileArgs;
use crate::{cli_error, CliResult};

const USAGE: &str = "Usage: saragossa config check [NAME|FILE] [--profile NAME|FILE] [--set section.key=value]...\n       \
saragossa config print [NAME|FILE] [--profile NAME|FILE] [--set section.key=value]...\n\n\
Profiles: exact, fast, low-mem, throughput or a TOML file.\n\
--config is an alias for --profile. With no source, SARAGOSSA_CONFIG is used.\n\
A bare preset name selects the built-in; use ./fast to select a file named fast.\n\
Precedence: CLI > --set > environment > TOML > preset > default.\n";

/// Validates (`check`) or prints (`print`) the effective configuration.
pub(crate) fn run(args: impl IntoIterator<Item = String>) -> CliResult<()> {
    let output = render(
        args,
        saragossa::runtime_flags::env_var_exact("SARAGOSSA_CONFIG"),
    )?;
    print!("{output}");
    Ok(())
}

fn render(args: impl IntoIterator<Item = String>, inherited: Option<String>) -> CliResult<String> {
    let raw: Vec<_> = args.into_iter().collect();
    // Help succeeds even if an inherited profile is missing or malformed.
    if raw
        .iter()
        .any(|arg| matches!(arg.as_str(), "--help" | "-h"))
    {
        return Ok(USAGE.to_string());
    }
    let mut iter = raw.into_iter();
    let sub = iter.next().unwrap_or_default();
    if !matches!(sub.as_str(), "check" | "print") {
        return Err(cli_error(USAGE));
    }
    let mut parsed = ProfileArgs::take_with_source(iter, None)?;
    for arg in parsed.rest {
        if arg.starts_with('-') {
            return Err(cli_error(format!("unknown option {arg}\n{USAGE}")));
        }
        if parsed.source.replace(arg).is_some() {
            return Err(cli_error(format!("only one profile expected\n{USAGE}")));
        }
    }
    let source = parsed
        .source
        .or_else(|| inherited.filter(|s| !s.is_empty()));
    if sub == "check" && source.is_none() {
        return Err(cli_error(USAGE));
    }
    let resolved = Resolved::resolve(source.as_deref(), &parsed.sets)?;
    if sub == "check" {
        Ok(format!(
            "{}: valid (presets: {})\n",
            source.as_deref().unwrap_or("default"),
            PRESETS.map(|(n, _)| n).join(", ")
        ))
    } else {
        Ok(resolved.report())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_returns_success_without_resolving_a_profile() {
        for args in [vec!["--help"], vec!["check", "--help"], vec!["print", "-h"]] {
            let help = render(
                args.into_iter().map(String::from),
                Some("/missing/profile".into()),
            )
            .expect("invariant: help succeeds");
            assert!(help.starts_with("Usage:"));
            assert!(help.contains("exact, fast, low-mem, throughput"));
        }
    }

    #[test]
    fn print_inherits_source_and_accepts_explicit_aliases() {
        let inherited =
            render(["print".into()], Some("fast".into())).expect("invariant: built-in preset");
        assert!(inherited.contains("# preset fast"));
        for flag in ["--config", "--profile"] {
            let output = render(
                ["print", flag, "exact"].map(String::from),
                Some("/missing".into()),
            )
            .expect("invariant: explicit preset overrides environment");
            assert!(output.contains("# preset exact"));
        }
        assert!(render(["check".into()], None).is_err());
    }
}
