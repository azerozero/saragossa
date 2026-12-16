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
        let mut dedicated = Vec::new();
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
                "--speculation" | "--draft-model" | "--mtp-sidecar" => {
                    let value = iter
                        .next()
                        .ok_or_else(|| cli_error(format!("{arg} expects a value")))?;
                    let key = match arg.as_str() {
                        "--speculation" => "mode",
                        "--draft-model" => "draft_model",
                        _ => "mtp_sidecar",
                    };
                    if let Some(control) = value.chars().find(|c| c.is_control()) {
                        return Err(cli_error(format!(
                            "{arg} value must not contain control characters (found U+{:04X})",
                            u32::from(control)
                        )));
                    }
                    // Quote paths so spaces, numeric names and backslashes stay strings.
                    let quoted = value.replace('\\', "\\\\").replace('"', "\\\"");
                    dedicated.push(format!("speculation.{key}=\"{quoted}\""));
                }
                _ => parsed.rest.push(arg),
            }
        }
        // Dedicated CLI flags outrank --set regardless of their argument order.
        parsed.sets.extend(dedicated);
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
        for flag in [
            "--profile",
            "--config",
            "--set",
            "--speculation",
            "--draft-model",
            "--mtp-sidecar",
        ] {
            assert!(ProfileArgs::take_with_source([flag.to_string()], None).is_err());
        }
    }

    #[test]
    fn speculation_flag_is_a_profile_override() -> CliResult<()> {
        let parsed = ProfileArgs::take_with_source(
            [
                "model",
                "--set",
                "speculation.mode=auto",
                "--speculation",
                "off",
            ]
            .map(String::from),
            None,
        )?;
        assert_eq!(parsed.rest, ["model"]);
        let resolved = parsed.resolve()?;
        assert_eq!(resolved.profile.speculation.mode.as_deref(), Some("off"));
        assert_eq!(
            resolved.env_var("SARAGOSSA_RUST_MTP_DECODE").as_deref(),
            Some("0")
        );
        Ok(())
    }

    #[test]
    fn dedicated_flags_outrank_set_in_any_order() -> CliResult<()> {
        for (flag, value, set, env) in [
            (
                "--speculation",
                "off",
                "speculation.mode=auto",
                "speculation.mode",
            ),
            (
                "--draft-model",
                "cli draft",
                "speculation.draft_model=set-draft",
                "SARAGOSSA_RUST_DFLASH_DRAFT_DIR",
            ),
            (
                "--mtp-sidecar",
                "cli head",
                "speculation.mtp_sidecar=set-head",
                "SARAGOSSA_RUST_MTP_SIDECAR",
            ),
        ] {
            for args in [
                ["model", flag, value, "--set", set],
                ["model", "--set", set, flag, value],
            ] {
                let parsed = ProfileArgs::take_with_source(args.map(String::from), None)?;
                assert_eq!(parsed.rest, ["model"]);
                assert_eq!(parsed.resolve()?.env_var(env).as_deref(), Some(value));
            }
        }
        Ok(())
    }

    #[test]
    fn repeated_dedicated_flags_keep_the_last_value() -> CliResult<()> {
        let parsed = ProfileArgs::take_with_source(
            [
                "--speculation",
                "off",
                "--speculation",
                "mtp",
                "--set",
                "speculation.mode=auto",
            ]
            .map(String::from),
            None,
        )?;
        assert_eq!(
            parsed.resolve()?.profile.speculation.mode.as_deref(),
            Some("mtp")
        );
        Ok(())
    }

    #[test]
    fn draft_model_flag_preserves_paths() -> CliResult<()> {
        for flag in ["--draft-model", "--mtp-sidecar"] {
            for path in [
                "",
                " draft with spaces ",
                "0",
                "C:\\draft\\weights",
                "a\"b",
                "é模型",
            ] {
                let parsed = ProfileArgs::take_with_source([flag, path].map(String::from), None)?;
                assert!(parsed.rest.is_empty());
                let speculation = parsed.resolve()?.profile.speculation;
                let actual = if flag == "--draft-model" {
                    speculation.draft_model
                } else {
                    speculation.mtp_sidecar
                };
                assert_eq!(actual.as_deref(), Some(path));
            }
        }
        Ok(())
    }

    #[test]
    fn dedicated_flags_reject_control_characters_without_echoing_them() {
        for flag in ["--speculation", "--draft-model", "--mtp-sidecar"] {
            for control in ['\n', '\r', '\t', '\0', '\u{1b}', '\u{7f}', '\u{85}'] {
                let error = ProfileArgs::take_with_source(
                    [flag.to_string(), format!("before{control}after")],
                    None,
                )
                .expect_err("invariant: control characters are rejected")
                .to_string();
                assert!(error.contains(flag), "{error}");
                assert!(
                    error.contains("must not contain control characters"),
                    "{error}"
                );
                assert!(
                    error.contains(&format!("U+{:04X}", u32::from(control))),
                    "{error}"
                );
                assert!(!error.contains(control));
            }
        }
    }

    #[test]
    fn mtp_sidecar_flag_is_a_profile_override() -> CliResult<()> {
        let parsed = ProfileArgs::take_with_source(
            ["--mtp-sidecar", "head weights.safetensors"].map(String::from),
            None,
        )?;
        assert_eq!(
            parsed.resolve()?.profile.speculation.mtp_sidecar.as_deref(),
            Some("head weights.safetensors")
        );
        Ok(())
    }
}
