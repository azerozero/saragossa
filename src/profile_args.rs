//! Shared startup profile arguments. Parsing never installs process globals.

use saragossa::runtime_flags::Resolved;

use crate::{cli_error, CliResult};

#[derive(Debug)]
pub(crate) struct ProfileArgs {
    pub source: Option<String>,
    pub sets: Vec<String>,
    pub rest: Vec<String>,
}

impl ProfileArgs {
    pub fn take(args: impl IntoIterator<Item = String>) -> CliResult<Self> {
        Self::take_with_source(
            args,
            saragossa::runtime_flags::env_var_exact("SARAGOSSA_CONFIG"),
        )
    }

    pub(crate) fn take_with_source(
        args: impl IntoIterator<Item = String>,
        source: Option<String>,
    ) -> CliResult<Self> {
        let mut parsed = Self {
            source: source.filter(|s| !s.is_empty()),
            sets: Vec::new(),
            rest: Vec::new(),
        };
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--profile" | "--config" | "--set" => {
                    let value = iter
                        .next()
                        .ok_or_else(|| cli_error(format!("{arg} expects a value")))?;
                    if arg == "--set" {
                        parsed.sets.push(value);
                    } else {
                        parsed.source = Some(value);
                    }
                }
                _ => parsed.rest.push(arg),
            }
        }
        Ok(parsed)
    }

    pub fn resolve(&self) -> CliResult<Resolved> {
        Ok(Resolved::resolve(self.source.as_deref(), &self.sets)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_override_environment_and_preserve_command_arguments() {
        for flag in ["--config", "--profile"] {
            let parsed = ProfileArgs::take_with_source(
                [
                    "model",
                    flag,
                    "fast",
                    "--set",
                    "engine.backend=cpu",
                    "--backend",
                    "metal",
                ]
                .map(String::from),
                Some("exact".into()),
            )
            .expect("invariant: valid arguments");
            assert_eq!(parsed.source.as_deref(), Some("fast"));
            assert_eq!(parsed.sets, ["engine.backend=cpu"]);
            assert_eq!(parsed.rest, ["model", "--backend", "metal"]);
            let resolved = parsed.resolve().expect("invariant: built-in preset");
            assert_eq!(resolved.profile.acceleration.qwen4_prefill_fast, Some(true));
            assert_eq!(resolved.profile.engine.backend.as_deref(), Some("cpu"));
        }
    }

    #[test]
    fn inherits_config_and_rejects_missing_option_values() {
        let parsed = ProfileArgs::take_with_source([], Some("exact".into()))
            .expect("invariant: inherited source");
        assert_eq!(parsed.source.as_deref(), Some("exact"));
        assert!(ProfileArgs::take_with_source([], Some(String::new()))
            .expect("invariant: empty source")
            .source
            .is_none());
        for flag in ["--profile", "--config", "--set"] {
            assert!(ProfileArgs::take_with_source([flag.to_string()], None).is_err());
        }
    }
}
