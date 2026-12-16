//! Download-only CLI entry point.

use std::io::{self, Write};
use std::path::Path;

use crate::hf_resolve::{self, ResolveOptions};
use crate::{cli_error, next_value, CliResult};

pub(super) fn run(args: impl IntoIterator<Item = String>) -> CliResult<()> {
    let Some(args) = PullArgs::parse(args)? else {
        println!(
            "Usage: saragossa pull <org/repo|path> [--revision REV] [--cache-dir DIR]\n\n\
             Downloads a model without loading it. Prints the local snapshot path and total size.\n\
             --revision selects an HF branch, tag or commit (default: main).\n\
             --cache-dir overrides HF_HUB_CACHE, HF_HOME and the default HF cache.\n\
             Existing local paths are used directly; revision and cache options apply only to HF ids.\n\
             Paths starting with ./, ../, / or ~ must exist; ~/ expands HOME.\n\
             HF_TOKEN or HUGGING_FACE_HUB_TOKEN is required for gated models."
        );
        return Ok(());
    };
    let model = hf_resolve::pull_model(&args.model, &args.options)?;
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{}", model.snapshot.display())?;
    writeln!(stdout, "Total size: {} bytes", model.size_bytes)?;
    Ok(())
}

#[derive(Debug)]
struct PullArgs {
    model: String,
    options: ResolveOptions,
}

impl PullArgs {
    fn parse(args: impl IntoIterator<Item = String>) -> CliResult<Option<Self>> {
        let home = saragossa::runtime_flags::env_var_os("HOME").filter(|home| !home.is_empty());
        Self::parse_with_home(args, home.as_deref().map(Path::new))
    }

    fn parse_with_home(
        args: impl IntoIterator<Item = String>,
        home: Option<&Path>,
    ) -> CliResult<Option<Self>> {
        let mut model = None;
        let mut options = ResolveOptions::default();
        let mut iter = args.into_iter().peekable();
        if iter.peek().is_none() {
            return Ok(None);
        }
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--help" | "-h" => return Ok(None),
                "--revision" => options.revision = Some(option_value(&mut iter, "--revision")?),
                "--cache-dir" => {
                    options.cache_dir = Some(hf_resolve::expand_home(
                        &option_value(&mut iter, "--cache-dir")?,
                        home,
                    )?);
                }
                other if other.starts_with('-') => {
                    return Err(cli_error(format!("unknown pull argument: {other}")));
                }
                other => {
                    if model.replace(other.to_string()).is_some() {
                        return Err(cli_error("saragossa pull accepts a single model"));
                    }
                }
            }
        }
        let model = model.ok_or_else(|| cli_error("saragossa pull requires a model"))?;
        Ok(Some(Self { model, options }))
    }
}

fn option_value(iter: &mut impl Iterator<Item = String>, flag: &'static str) -> CliResult<String> {
    let value = next_value(iter, flag)?;
    if value.trim().is_empty() || value.starts_with('-') {
        return Err(cli_error(format!("missing value for {flag}")));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn parses_model_revision_and_cache_directory() -> CliResult<()> {
        let args = PullArgs::parse(
            [
                "org/repo",
                "--revision",
                "release/v1",
                "--cache-dir",
                "cache",
            ]
            .map(String::from),
        )?
        .ok_or_else(|| cli_error("expected pull arguments"))?;
        assert_eq!(args.model, "org/repo");
        assert_eq!(args.options.revision.as_deref(), Some("release/v1"));
        assert_eq!(args.options.cache_dir, Some(PathBuf::from("cache")));
        Ok(())
    }

    #[test]
    fn expands_cache_directory_before_downloading() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        for (value, suffix) in [("~", ""), ("~/cache", "cache"), ("~//cache", "cache")] {
            let args = PullArgs::parse_with_home(
                ["org/repo", "--cache-dir", value].map(String::from),
                Some(temp.path()),
            )?
            .ok_or_else(|| cli_error("expected pull arguments"))?;
            assert_eq!(args.options.cache_dir, Some(temp.path().join(suffix)));
        }
        assert!(PullArgs::parse_with_home(
            ["org/repo", "--cache-dir", "~/cache"].map(String::from),
            None,
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn parses_local_model_with_default_options() -> CliResult<()> {
        let args = PullArgs::parse(["./models/chat".to_string()])?
            .ok_or_else(|| cli_error("expected pull arguments"))?;
        assert_eq!(args.model, "./models/chat");
        assert!(args.options.revision.is_none());
        assert!(args.options.cache_dir.is_none());
        Ok(())
    }

    #[test]
    fn rejects_invalid_arguments() {
        for args in [
            vec!["org/repo", "--revision"],
            vec!["org/repo", "--cache-dir"],
            vec!["org/repo", "--revision", "--cache-dir", "cache"],
            vec!["org/repo", "--revision", ""],
            vec!["org/repo", "--cache-dir", ""],
            vec!["org/repo", "--unknown"],
            vec!["org/repo", "other/model"],
            vec!["--revision", "main"],
        ] {
            assert!(
                PullArgs::parse(args.iter().map(|arg| arg.to_string())).is_err(),
                "{args:?}"
            );
        }
    }

    #[test]
    fn empty_arguments_and_help_request_help() -> CliResult<()> {
        assert!(PullArgs::parse(Vec::<String>::new())?.is_none());
        assert!(PullArgs::parse(["--help".to_string()])?.is_none());
        Ok(())
    }
}
