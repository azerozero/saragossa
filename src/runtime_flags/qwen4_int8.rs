//! Opt-in Flash-Next int8 modes. DenseReplace also replaces decode weights.
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PrefillInt8 {
    #[default]
    Off,
    Moe,
    MoeExact,
    Dense,
    DenseReplace,
    All,
    AllExact,
    AllExactG64,
    AllExactG64Keep,
    AllExactG64Dx,
    AllExactG64DxKeep,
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
        )
    }
    pub(crate) fn activation_g64(self) -> bool {
        matches!(
            self,
            Self::AllExactG64
                | Self::AllExactG64Keep
                | Self::AllExactG64Dx
                | Self::AllExactG64DxKeep
        )
    }
    pub(crate) fn keep_sensitive(self) -> bool {
        matches!(self, Self::AllExactG64Keep | Self::AllExactG64DxKeep)
    }
    pub(crate) fn dense_exact(self) -> bool {
        matches!(self, Self::AllExactG64Dx | Self::AllExactG64DxKeep)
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
                )
            );
            assert_eq!(expected.replaces_dense(), text == "dense-replace");
            assert_eq!(
                expected.activation_g64(),
                matches!(
                    text,
                    "all-exact-g64"
                        | "all-exact-g64-keep"
                        | "all-exact-g64-dx"
                        | "all-exact-g64-dx-keep"
                )
            );
            assert_eq!(
                expected.keep_sensitive(),
                matches!(text, "all-exact-g64-keep" | "all-exact-g64-dx-keep")
            );
            assert_eq!(
                expected.dense_exact(),
                matches!(text, "all-exact-g64-dx" | "all-exact-g64-dx-keep")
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
            Some("all-exact-g64-dx-keep-sink"),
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
