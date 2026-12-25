//! Resident KV format selection shared by prefill and decode.

use super::{env_flag_value, env_var};
#[cfg(test)]
use std::cell::Cell;
use std::sync::OnceLock;

/// Format of the resident KV of a full-attn layer.
///
/// K and V each carry their own encoding: an error on K distorts the scores
/// before the softmax, an error on V only the weighted mean, hence the
/// mixed K8V4 mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum KvFormat {
    F32,
    Bf16,
    Q8,
    K8V4,
    Q4,
}

/// Resolves the dtype of the resident full-attn KV according to the C1B product policy.
///
/// An explicit `SARAGOSSA_RUST_KV_BF16` (0/1) always wins. Otherwise
/// `default_bf16`, chosen by the caller (`resident_kv_bf16`: sampled generation
/// or long prompt; `false` for arenas whose rows are read back to the CPU).
///
/// Rationale: bf16 halves the KV bandwidth (long-context decode
/// +12 % @32k → 89.8 tok/s) for a
// NOTE: the "beats mlx 88.1" comparison was removed on 2026-07-22. The margin
// (+1.9 %) is far below the machine's measurement noise (7-16 % range on a
// single run), and the mlx reference itself varied by 12 % between readings.
// The +12 % from bf16 is still supported (monotonic dose-response +
// independent replication). It is the ranking against mlx that was not.
/// **near-tie** perturbation (0.03 median logit ≪ the model's 4.5-6.0 margin;
/// byte-identical at 30k), drowned by the sampling noise at T > 0.
fn kv_bf16_for(default_bf16: bool) -> bool {
    resolve_kv_bf16(kv_bf16_env_override(), default_bf16)
}

/// Resolves the format of the resident full-attn KV: the single decision point.
/// f32/bf16 according to [`kv_bf16_for`] (`SARAGOSSA_RUST_KV_BF16=0` keeps f32),
/// then, if bf16, the format of `SARAGOSSA_RUST_KV_QUANT` (bf16 by default).
/// The layer's capabilities are checked afterwards (`kv_quant_refusal`).
pub(crate) fn kv_format_for(default_bf16: bool) -> KvFormat {
    #[cfg(test)]
    if let Some(format) = KV_FORMAT_OVERRIDE.with(Cell::get) {
        return format;
    }
    resolve_kv_format(kv_bf16_for(default_bf16), kv_quant_format())
}

#[cfg(test)]
thread_local! {
    static KV_FORMAT_OVERRIDE: Cell<Option<KvFormat>> = const { Cell::new(None) };
}

/// Test: forces the format returned by [`kv_format_for`] during `run`, on this
/// thread. The flags are frozen by `OnceLock`: without this lever, one process
/// cannot compare two formats. The capability fallbacks (`kv_quant_refusal`,
/// sliding windows) still apply.
#[cfg(test)]
pub(crate) fn with_kv_format_override<R>(format: KvFormat, run: impl FnOnce() -> R) -> R {
    let previous = KV_FORMAT_OVERRIDE.with(|cell| cell.replace(Some(format)));
    let result = run();
    KV_FORMAT_OVERRIDE.with(|cell| cell.set(previous));
    result
}

/// Combines the resolved dtype and the requested quantized format: only a bf16
/// KV is quantized, so exact f32 arenas stay f32.
fn resolve_kv_format(bf16: bool, quant: KvFormat) -> KvFormat {
    match (bf16, quant) {
        (false, _) => KvFormat::F32,
        (true, KvFormat::F32 | KvFormat::Bf16) => KvFormat::Bf16,
        (true, quant @ (KvFormat::Q8 | KvFormat::K8V4 | KvFormat::Q4)) => quant,
    }
}

/// Combines the explicit override and the default: the override always wins.
fn resolve_kv_bf16(env_override: Option<bool>, default_bf16: bool) -> bool {
    env_override.unwrap_or(default_bf16)
}

/// Explicit override of `SARAGOSSA_RUST_KV_BF16` (read once), see [`kv_bf16_for`].
fn kv_bf16_env_override() -> Option<bool> {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        env_var("SARAGOSSA_RUST_KV_BF16")
            .as_deref()
            .and_then(parse_kv_bf16_override)
    })
}

/// Parses an env value into a tri-state override: `Some(true)` for 1/true/on,
/// `Some(false)` for 0/false/off (case-insensitive, whitespace ignored),
/// `None` otherwise (→ default driven by the temperature).
fn parse_kv_bf16_override(value: &str) -> Option<bool> {
    env_flag_value(value)
}

/// Will the arena of a KV with default `default_bf16` be dense bf16, the only
/// format that adopts a prefill's buffers?
pub(crate) fn kv_bf16_dense(default_bf16: bool) -> bool {
    kv_format_for(default_bf16) == KvFormat::Bf16
}

/// Format of the full-attn resident KV where the resolved dtype is bf16
/// (`SARAGOSSA_RUST_KV_QUANT`): `bf16` (default), `8`, `k8v4` or `4`. The
/// f32 arenas (short greedy, extension, TTS, CPU DFlash loop,
/// `SARAGOSSA_RUST_KV_BF16=0`) are never quantized; the long resident DFlash
/// follows the greedy bf16 rule, hence this setting; a layer without quantized attention (sliding
/// window, head_dim ≠ 128/256, GQA 1, flash or 2-pass off) stays bf16.
/// An unknown value keeps bf16, with a warning.
///
/// NOTE: bf16 stays the default. Measured on M5 Max with Qwen3.8 27B in AR, the
/// decode only gains 2 to 3% at 115k/256k and loses 1% at 32k: the 2-pass
/// is bound by the latency of its row-by-row loop, not by the bytes
/// read. Q8 changes the text at 32k (integrity intact) and does not reduce the peak
/// RSS at 256k.
pub(crate) fn kv_quant_format() -> KvFormat {
    static FORMAT: OnceLock<KvFormat> = OnceLock::new();
    *FORMAT.get_or_init(|| {
        let Some(value) = env_var("SARAGOSSA_RUST_KV_QUANT") else {
            return KvFormat::Bf16;
        };
        parse_kv_quant(&value).unwrap_or_else(|| {
            stderrln!(
                "saragossa: SARAGOSSA_RUST_KV_QUANT={value:?} unknown (bf16|8|k8v4|4), using bf16 KV"
            );
            KvFormat::Bf16
        })
    })
}

/// Parses `SARAGOSSA_RUST_KV_QUANT` (case-insensitive, whitespace ignored).
fn parse_kv_quant(value: &str) -> Option<KvFormat> {
    match value.trim().to_ascii_lowercase().as_str() {
        "bf16" => Some(KvFormat::Bf16),
        "8" | "q8" => Some(KvFormat::Q8),
        "k8v4" => Some(KvFormat::K8V4),
        "4" | "q4" => Some(KvFormat::Q4),
        _ => None,
    }
}

#[cfg(test)]
mod kv_bf16_resolution_tests {
    use super::*;

    #[test]
    fn parse_reconnait_les_formes_explicites() {
        for on in ["1", "true", "TRUE", "on", "On", " 1 "] {
            assert_eq!(parse_kv_bf16_override(on), Some(true), "{on:?} -> true");
        }
        for off in ["0", "false", "FALSE", "off", "Off", " 0 "] {
            assert_eq!(parse_kv_bf16_override(off), Some(false), "{off:?} -> false");
        }
        for none in ["", "2", "bf16", "yes", "no"] {
            assert_eq!(parse_kv_bf16_override(none), None, "{none:?} -> None");
        }
    }

    #[test]
    fn precedence_env_explicite_puis_defaut() {
        // An explicit override always wins, whatever the default.
        assert!(
            resolve_kv_bf16(Some(true), false),
            "env=1 + default f32 -> bf16"
        );
        assert!(
            !resolve_kv_bf16(Some(false), true),
            "env=0 + default bf16 -> f32"
        );
        assert!(resolve_kv_bf16(None, true), "default bf16");
        assert!(!resolve_kv_bf16(None, false), "default f32");
    }

    #[test]
    fn table_de_verite_du_format_kv() {
        // (SARAGOSSA_RUST_KV_BF16, caller default, SARAGOSSA_RUST_KV_QUANT) → format.
        let cases = [
            // Exact f32 arenas (short greedy, extension, TTS, CPU DFlash loop):
            // never quantized.
            (None, false, KvFormat::Q8, KvFormat::F32),
            (None, false, KvFormat::Bf16, KvFormat::F32),
            // KV_QUANT default: bf16 unchanged.
            (None, true, KvFormat::Bf16, KvFormat::Bf16),
            (None, true, KvFormat::Q8, KvFormat::Q8),
            (None, true, KvFormat::K8V4, KvFormat::K8V4),
            (None, true, KvFormat::Q4, KvFormat::Q4),
            // KV_BF16=0 keeps f32 first; KV_BF16=1 extends quantization.
            (Some(false), true, KvFormat::Q4, KvFormat::F32),
            (Some(true), false, KvFormat::Q8, KvFormat::Q8),
            (Some(true), false, KvFormat::Bf16, KvFormat::Bf16),
        ];
        for (bf16_override, default_bf16, quant, expected) in cases {
            assert_eq!(
                resolve_kv_format(resolve_kv_bf16(bf16_override, default_bf16), quant),
                expected,
                "KV_BF16={bf16_override:?} default={default_bf16} KV_QUANT={quant:?}"
            );
        }
        for (value, expected) in [
            ("bf16", Some(KvFormat::Bf16)),
            ("8", Some(KvFormat::Q8)),
            (" Q8 ", Some(KvFormat::Q8)),
            ("k8v4", Some(KvFormat::K8V4)),
            ("K8V4", Some(KvFormat::K8V4)),
            ("4", Some(KvFormat::Q4)),
            ("q4", Some(KvFormat::Q4)),
            ("", None),
            ("f32", None),
            ("16", None),
        ] {
            assert_eq!(parse_kv_quant(value), expected, "{value:?}");
        }
    }

    #[test]
    fn prefill_and_decode_share_the_format_override() {
        for format in [
            KvFormat::F32,
            KvFormat::Bf16,
            KvFormat::Q8,
            KvFormat::K8V4,
            KvFormat::Q4,
        ] {
            with_kv_format_override(format, || {
                assert_eq!(kv_format_for(true), format);
                assert_eq!(
                    super::super::kv_bf16_dense_by_default(),
                    format == KvFormat::Bf16
                );
            });
        }
    }
}
