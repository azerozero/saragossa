//! Opt-in `SARAGOSSA_QWEN4_PREFILL_INT8` modes. The superseded `dense-replace`
//! mode is not decode-exact: it replaces decode weights as well as prefill.
//! All other modes retain the original decode weights.
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PrefillInt8 {
    #[default]
    Off,
    Moe,
    MoeExact,
    Dense,
    /// Superseded; not decode-exact because the original affine weights are replaced.
    DenseReplace,
    All,
    AllExact,
    AllExactG64,
    AllExactG64Keep,
    AllExactG64Dx,
    AllExactG64DxKeep,
    AllExactG64DxKeepSink,
}

impl PrefillInt8 {
    pub(crate) fn moe(self) -> bool {
        matches!(
            self,
            Self::Moe
                | Self::All
                | Self::MoeExact
                | Self::AllExact
                | Self::AllExactG64
                | Self::AllExactG64Keep
                | Self::AllExactG64Dx
                | Self::AllExactG64DxKeep
                | Self::AllExactG64DxKeepSink
        )
    }
    pub(crate) fn moe_exact(self) -> bool {
        matches!(
            self,
            Self::MoeExact
                | Self::AllExact
                | Self::AllExactG64
                | Self::AllExactG64Keep
                | Self::AllExactG64Dx
                | Self::AllExactG64DxKeep
                | Self::AllExactG64DxKeepSink
        )
    }
    pub(crate) fn dense(self) -> bool {
        matches!(
            self,
            Self::Dense
                | Self::DenseReplace
                | Self::All
                | Self::AllExact
                | Self::AllExactG64
                | Self::AllExactG64Keep
                | Self::AllExactG64Dx
                | Self::AllExactG64DxKeep
                | Self::AllExactG64DxKeepSink
        )
    }
    pub(crate) fn activation_g64(self) -> bool {
        matches!(
            self,
            Self::AllExactG64
                | Self::AllExactG64Keep
                | Self::AllExactG64Dx
                | Self::AllExactG64DxKeep
                | Self::AllExactG64DxKeepSink
        )
    }
    pub(crate) fn keep_sensitive(self) -> bool {
        matches!(
            self,
            Self::AllExactG64Keep | Self::AllExactG64DxKeep | Self::AllExactG64DxKeepSink
        )
    }
    pub(crate) fn dense_exact(self) -> bool {
        matches!(
            self,
            Self::AllExactG64Dx | Self::AllExactG64DxKeep | Self::AllExactG64DxKeepSink
        )
    }
    pub(crate) fn sink(self) -> bool {
        self == Self::AllExactG64DxKeepSink
    }
    pub(crate) fn replaces_dense(self) -> bool {
        self == Self::DenseReplace
    }
}

pub(crate) fn parse(value: Option<&str>) -> PrefillInt8 {
    match value {
        Some("moe") => PrefillInt8::Moe,
        Some("moe-exact") => PrefillInt8::MoeExact,
        Some("dense") => PrefillInt8::Dense,
        Some("dense-replace") => PrefillInt8::DenseReplace,
        Some("all") => PrefillInt8::All,
        Some("all-exact") => PrefillInt8::AllExact,
        Some("all-exact-g64") => PrefillInt8::AllExactG64,
        Some("all-exact-g64-keep") => PrefillInt8::AllExactG64Keep,
        Some("all-exact-g64-dx") => PrefillInt8::AllExactG64Dx,
        Some("all-exact-g64-dx-keep") => PrefillInt8::AllExactG64DxKeep,
        Some("all-exact-g64-dx-keep-sink") => PrefillInt8::AllExactG64DxKeepSink,
        _ => PrefillInt8::Off,
    }
}

pub(crate) fn mode() -> PrefillInt8 {
    #[cfg(test)]
    if let Some(value) = QWEN4_PREFILL_INT8_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return value;
    }
    static MODE: OnceLock<PrefillInt8> = OnceLock::new();
    *MODE.get_or_init(|| parse(super::env_var("SARAGOSSA_QWEN4_PREFILL_INT8").as_deref()))
}

#[cfg(test)]
thread_local! {
    pub(crate) static QWEN4_PREFILL_INT8_TEST_OVERRIDE: std::cell::Cell<Option<PrefillInt8>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_mode<R>(mode: PrefillInt8, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<PrefillInt8>);
    impl Drop for Restore {
        fn drop(&mut self) {
            QWEN4_PREFILL_INT8_TEST_OVERRIDE.with(|v| v.set(self.0));
        }
    }
    let _restore = Restore(QWEN4_PREFILL_INT8_TEST_OVERRIDE.with(|v| v.replace(Some(mode))));
    run()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn qwen4_prefill_int8_flag_values() {
        for (text, expected) in [
            ("moe", PrefillInt8::Moe),
            ("moe-exact", PrefillInt8::MoeExact),
            ("dense", PrefillInt8::Dense),
            ("dense-replace", PrefillInt8::DenseReplace),
            ("all", PrefillInt8::All),
            ("all-exact", PrefillInt8::AllExact),
            ("all-exact-g64", PrefillInt8::AllExactG64),
            ("all-exact-g64-keep", PrefillInt8::AllExactG64Keep),
            ("all-exact-g64-dx", PrefillInt8::AllExactG64Dx),
            ("all-exact-g64-dx-keep", PrefillInt8::AllExactG64DxKeep),
            (
                "all-exact-g64-dx-keep-sink",
                PrefillInt8::AllExactG64DxKeepSink,
            ),
        ] {
            assert_eq!(parse(Some(text)), expected);
            assert_eq!(
                expected.moe(),
                matches!(
                    text,
                    "moe"
                        | "all"
                        | "moe-exact"
                        | "all-exact"
                        | "all-exact-g64"
                        | "all-exact-g64-keep"
                        | "all-exact-g64-dx"
                        | "all-exact-g64-dx-keep"
                        | "all-exact-g64-dx-keep-sink"
                )
            );
            assert_eq!(
                expected.moe_exact(),
                matches!(
                    text,
                    "moe-exact"
                        | "all-exact"
                        | "all-exact-g64"
                        | "all-exact-g64-keep"
                        | "all-exact-g64-dx"
                        | "all-exact-g64-dx-keep"
                        | "all-exact-g64-dx-keep-sink"
                )
            );
            assert_eq!(
                expected.dense(),
                matches!(
                    text,
                    "dense"
                        | "dense-replace"
                        | "all"
                        | "all-exact"
                        | "all-exact-g64"
                        | "all-exact-g64-keep"
                        | "all-exact-g64-dx"
                        | "all-exact-g64-dx-keep"
                        | "all-exact-g64-dx-keep-sink"
                )
            );
            assert_eq!(expected.sink(), text == "all-exact-g64-dx-keep-sink");
            assert_eq!(expected.replaces_dense(), text == "dense-replace");
            assert_eq!(
                expected.activation_g64(),
                matches!(
                    text,
                    "all-exact-g64"
                        | "all-exact-g64-keep"
                        | "all-exact-g64-dx"
                        | "all-exact-g64-dx-keep"
                        | "all-exact-g64-dx-keep-sink"
                )
            );
            assert_eq!(
                expected.keep_sensitive(),
                matches!(
                    text,
                    "all-exact-g64-keep" | "all-exact-g64-dx-keep" | "all-exact-g64-dx-keep-sink"
                )
            );
            assert_eq!(
                expected.dense_exact(),
                matches!(
                    text,
                    "all-exact-g64-dx" | "all-exact-g64-dx-keep" | "all-exact-g64-dx-keep-sink"
                )
            );
            with_mode(expected, || assert_eq!(mode(), expected));
        }
        for text in [
            None,
            Some(""),
            Some("1"),
            Some("off"),
            Some("ALL"),
            Some(" all"),
            Some("dense "),
            Some("dense-replace "),
            Some("DENSE-REPLACE"),
            Some("MOE-EXACT"),
            Some("moe-exact "),
            Some(" all-exact"),
            Some("ALL-EXACT"),
            Some("invalid"),
            Some("ALL-EXACT-G64"),
            Some("all-exact-g64 "),
            Some(" all-exact-g64-keep"),
            Some("all-exact-g64-keep-sink"),
            Some("ALL-EXACT-G64-DX"),
            Some("all-exact-g64-dx "),
            Some(" all-exact-g64-dx-keep"),
            Some("all-exact-g64-dx-keep-sink "),
            Some("ALL-EXACT-G64-DX-KEEP-SINK"),
        ] {
            assert_eq!(parse(text), PrefillInt8::Off);
        }
        with_mode(PrefillInt8::Moe, || {
            with_mode(PrefillInt8::Off, || assert_eq!(mode(), PrefillInt8::Off));
            assert_eq!(mode(), PrefillInt8::Moe);
        });
    }
}

// S1 diagnostics keep their environment access in the same central module.
#[cfg(all(test, gpu_metal))]
pub(crate) fn test_env(name: &str) -> Result<String, std::env::VarError> {
    std::env::var(name)
}
#[cfg(all(test, gpu_metal))]
pub(crate) fn test_env_os(name: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(name)
}

/// Frozen at load, and consulted only by the sink arm. Other modes ignore
/// these settings, including malformed ones, to retain their existing behavior.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SinkSettings {
    pub n0: usize,
    pub theta: f32,
}

impl Default for SinkSettings {
    fn default() -> Self {
        Self {
            n0: 0,
            theta: f32::INFINITY,
        }
    }
}

impl SinkSettings {
    pub(crate) fn disabled(self) -> bool {
        self.n0 == 0 && self.theta == f32::INFINITY
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SinkSettingsError {
    N0,
    Theta,
}

impl std::fmt::Display for SinkSettingsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::N0 => "SARAGOSSA_QWEN4_PREFILL_INT8_SINK_N0 must be a usize",
            Self::Theta => {
                "SARAGOSSA_QWEN4_PREFILL_INT8_SINK_THETA must be a positive finite f32 or inf"
            }
        })
    }
}
impl std::error::Error for SinkSettingsError {}

fn parse_sink(n0: Option<&str>, theta: Option<&str>) -> Result<SinkSettings, SinkSettingsError> {
    let n0 = match n0 {
        None => 0,
        Some(value) => value.parse::<usize>().map_err(|_| SinkSettingsError::N0)?,
    };
    let theta = match theta {
        None | Some("inf") => f32::INFINITY,
        Some(value) => {
            let parsed = value.parse::<f32>().map_err(|_| SinkSettingsError::Theta)?;
            if !parsed.is_finite() || parsed <= 0.0 {
                return Err(SinkSettingsError::Theta);
            }
            parsed
        }
    };
    Ok(SinkSettings { n0, theta })
}

pub(crate) fn sink_settings() -> crate::Result<SinkSettings> {
    #[cfg(test)]
    if let Some(value) = SINK_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return Ok(value);
    }
    static SETTINGS: OnceLock<Result<SinkSettings, SinkSettingsError>> = OnceLock::new();
    SETTINGS
        .get_or_init(|| {
            let read = |name, error| match std::env::var(name) {
                Ok(value) => Ok(Some(value)),
                Err(std::env::VarError::NotPresent) => Ok(None),
                Err(std::env::VarError::NotUnicode(_)) => Err(error),
            };
            let n0 = read(
                "SARAGOSSA_QWEN4_PREFILL_INT8_SINK_N0",
                SinkSettingsError::N0,
            )?;
            let theta = read(
                "SARAGOSSA_QWEN4_PREFILL_INT8_SINK_THETA",
                SinkSettingsError::Theta,
            )?;
            parse_sink(n0.as_deref(), theta.as_deref())
        })
        .clone()
        .map_err(|error| crate::InferError::Config(error.to_string()))
}

pub(crate) fn sink_diag_enabled() -> bool {
    super::env_var("SARAGOSSA_QWEN4_DIAG_IDS").is_some()
}

#[cfg(test)]
thread_local! {
    static SINK_TEST_OVERRIDE: std::cell::Cell<Option<SinkSettings>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_sink_settings<R>(settings: SinkSettings, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<SinkSettings>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SINK_TEST_OVERRIDE.with(|value| value.set(self.0));
        }
    }
    let _restore = Restore(SINK_TEST_OVERRIDE.with(|value| value.replace(Some(settings))));
    run()
}

#[cfg(test)]
mod sink_tests {
    use super::*;

    #[test]
    fn qwen4_prefill_int8_sink_settings_valid() -> Result<(), SinkSettingsError> {
        assert_eq!(parse_sink(None, None)?, SinkSettings::default());
        for (n0, theta) in [
            (0, 0.5_f32),
            (1, 16.0),
            (4, 32.0),
            (8, 64.0),
            (usize::MAX, f32::MAX),
        ] {
            assert_eq!(
                parse_sink(Some(&n0.to_string()), Some(&theta.to_string()))?,
                SinkSettings { n0, theta }
            );
        }
        assert_eq!(
            parse_sink(Some("4"), Some("inf"))?,
            SinkSettings {
                n0: 4,
                theta: f32::INFINITY
            }
        );
        Ok(())
    }

    #[test]
    fn qwen4_prefill_int8_sink_settings_invalid() {
        for value in ["", "-1", "1.5", " 4", "4 ", "184467440737095516160", "nan"] {
            assert_eq!(parse_sink(Some(value), None), Err(SinkSettingsError::N0));
        }
        for value in [
            "", "0", "-0", "-1", "NaN", "nan", "-inf", "+inf", "infinity", "1e100", "1e-100",
            " 32", "32 ",
        ] {
            assert_eq!(parse_sink(None, Some(value)), Err(SinkSettingsError::Theta));
        }
    }
}

/// Shared by the original prefill dispatch and the sink fallback.
#[cfg(gpu_metal)]
pub(crate) fn prefill_coop_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::env_flag("SARAGOSSA_QWEN4_PREFILL_COOP", false))
}
