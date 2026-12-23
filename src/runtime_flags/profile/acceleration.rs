//! Explicit kernel choices; absent fields retain the engine's existing policy.

use serde::Deserialize;

use super::{err, ProfileError, Row};
use crate::runtime_flags::{
    env_flag_value, olala::OlalaFast, parse_olala_quant_bits, qwen4_prefill_fast_value,
};

/// Reference arithmetic for Qwen4, ordinary LLM prefill/verification and Olala.
/// Keep these overrides in TOML so files and `--set` can override each key.
pub(super) const EXACT: &str = "\
[acceleration]
qwen4_prefill_fast = false
qwen4_prefill_coop = false
qwen4_qsa_dense_steel = false
na_exact = \"off\"
opt_profile = \"default\"
prefill_resident = false
mtp_prefill_resident = false
prefill_batch = false
prefill_linear_batch = false
prefill_moe_rows = false
kv_bf16 = false
linear_ssm_bf16 = false
qmm_na = false
qmm_skinny = false
small_nax_gemm = \"0\"
moe_coop = false
moe_routed_coop_prefill = false
dense_bf16_gemm = false
dense_bf16_gemm_x1 = false
dense_bf16_la_ba_gemm = false
verify_rows_nax = false
verify_strict = true
olala_exact = true
";

/// Paths judged using KL rather than bit identity. Qwen4 FAST is already the
/// default (card 46, criterion v4); the other keys stay opt-in.
/// See docs/perf/flashnext-row-prefill-na-exact.md and perf/prefill-bf16.md.
/// Leave X1 unforced so it stays within dense Qwen resident and Qwen4 FAST prefill.
pub(super) const FAST: &str = "\
[acceleration]
qwen4_prefill_fast = true
qwen4_prefill_coop = true
qwen4_qsa_dense_steel = true
dense_bf16_gemm = true
dense_bf16_la_ba_gemm = true
";

/// `[acceleration]`: explicit overrides of existing runtime switches.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct AccelerationSection {
    /// Non-exact Qwen4 prefill projections and grouped experts.
    pub qwen4_prefill_fast: Option<bool>,
    /// Grouped bf16 routed experts, independent of the FAST umbrella.
    pub qwen4_prefill_coop: Option<bool>,
    /// Dense QSA Steel attention, with a different f32 summation order.
    pub qwen4_qsa_dense_steel: Option<bool>,
    /// Exact-weight NA GEMM: `off`, `0`, `a`, `b`, `c` or `1` (= `b`).
    /// Exact weights do not imply bit-identical accumulation.
    pub na_exact: Option<String>,
    /// Kernel preset: `default`, `qwen36-oq8` or `explore-fused`.
    /// Explicit `default` disables automatic model-specific kernel presets.
    pub opt_profile: Option<String>,
    /// Resident batched prefill instead of the reference path.
    pub prefill_resident: Option<bool>,
    /// Resident MTP prefill instead of the reference path.
    pub mtp_prefill_resident: Option<bool>,
    /// Batched projection prefill.
    pub prefill_batch: Option<bool>,
    /// Batched linear-attention prefill.
    pub prefill_linear_batch: Option<bool>,
    /// Row MoE prefill instead of per-token evaluation.
    pub prefill_moe_rows: Option<bool>,
    /// Rounded bf16 KV instead of f32 KV.
    pub kv_bf16: Option<bool>,
    /// Rounded bf16 recurrent state instead of f32 state.
    pub linear_ssm_bf16: Option<bool>,
    /// Quantized NA GEMM instead of per-row QMV.
    pub qmm_na: Option<bool>,
    /// Skinny verification GEMM instead of per-row QMV.
    pub qmm_skinny: Option<bool>,
    /// Small-projection NAX GEMM: `0`, `1`, `x3` or `x4`.
    pub small_nax_gemm: Option<String>,
    /// Cooperative shared-expert prefill.
    pub moe_coop: Option<bool>,
    /// Cooperative routed-expert prefill.
    pub moe_routed_coop_prefill: Option<bool>,
    /// Dense bf16 GEMM instead of per-row QMV.
    pub dense_bf16_gemm: Option<bool>,
    /// Single-product bf16 GEMM, including rounding of activations.
    pub dense_bf16_gemm_x1: Option<bool>,
    /// Batched b/a projections with a different accumulation order.
    pub dense_bf16_la_ba_gemm: Option<bool>,
    /// NAX prefix attention during verification.
    pub verify_rows_nax: Option<bool>,
    /// Bit-identical greedy verification against the single-row step.
    pub verify_strict: Option<bool>,
    /// Olala f32 reference weights and sequential reductions.
    pub olala_exact: Option<bool>,
}

impl AccelerationSection {
    pub(super) fn validate(&self) -> Result<(), ProfileError> {
        if self
            .opt_profile
            .as_deref()
            .is_some_and(|v| !matches!(v, "default" | "qwen36-oq8" | "explore-fused"))
        {
            return Err(err(
                "acceleration.opt_profile",
                "expected default, qwen36-oq8 or explore-fused",
            ));
        }
        if self
            .na_exact
            .as_deref()
            .is_some_and(|v| !matches!(v, "off" | "0" | "a" | "b" | "c" | "1"))
        {
            return Err(err(
                "acceleration.na_exact",
                "expected off, 0, a, b, c or 1",
            ));
        }
        if self
            .small_nax_gemm
            .as_deref()
            .is_some_and(|v| !matches!(v, "0" | "1" | "x3" | "x4"))
        {
            return Err(err(
                "acceleration.small_nax_gemm",
                "expected 0, 1, x3 or x4",
            ));
        }
        Ok(())
    }

    pub(super) fn rows(&self) -> Vec<Row> {
        let flags = [
            (
                "acceleration.qwen4_prefill_fast",
                "SARAGOSSA_QWEN4_PREFILL_FAST",
                if cfg!(gpu_metal) && qwen4_prefill_fast_value(None) {
                    "true"
                } else {
                    "false"
                },
                self.qwen4_prefill_fast,
            ),
            (
                "acceleration.qwen4_prefill_coop",
                "SARAGOSSA_QWEN4_PREFILL_COOP",
                "same as acceleration.qwen4_prefill_fast",
                self.qwen4_prefill_coop,
            ),
            (
                "acceleration.qwen4_qsa_dense_steel",
                "SARAGOSSA_QWEN4_QSA_DENSE_STEEL",
                "true",
                self.qwen4_qsa_dense_steel,
            ),
            (
                "acceleration.prefill_resident",
                "SARAGOSSA_RUST_PREFILL_RESIDENT",
                "true",
                self.prefill_resident,
            ),
            (
                "acceleration.mtp_prefill_resident",
                "SARAGOSSA_RUST_MTP_PREFILL_RESIDENT",
                "true",
                self.mtp_prefill_resident,
            ),
            (
                "acceleration.prefill_batch",
                "SARAGOSSA_RUST_PREFILL_BATCH",
                "true",
                self.prefill_batch,
            ),
            (
                "acceleration.prefill_linear_batch",
                "SARAGOSSA_RUST_PREFILL_LINEAR_BATCH",
                "true",
                self.prefill_linear_batch,
            ),
            (
                "acceleration.prefill_moe_rows",
                "SARAGOSSA_RUST_PREFILL_MOE_ROWS",
                "true",
                self.prefill_moe_rows,
            ),
            (
                "acceleration.kv_bf16",
                "SARAGOSSA_RUST_KV_BF16",
                "automatic by temperature and context",
                self.kv_bf16,
            ),
            (
                "acceleration.linear_ssm_bf16",
                "SARAGOSSA_RUST_LINEAR_SSM_BF16",
                "model-dependent",
                self.linear_ssm_bf16,
            ),
            (
                "acceleration.qmm_na",
                "SARAGOSSA_RUST_QMM_NA",
                "true",
                self.qmm_na,
            ),
            (
                "acceleration.qmm_skinny",
                "SARAGOSSA_RUST_QMM_SKINNY",
                "true",
                self.qmm_skinny,
            ),
            (
                "acceleration.moe_coop",
                "SARAGOSSA_RUST_MOE_COOP",
                "true",
                self.moe_coop,
            ),
            (
                "acceleration.moe_routed_coop_prefill",
                "SARAGOSSA_RUST_MOE_ROUTED_COOP_PREFILL",
                "true",
                self.moe_routed_coop_prefill,
            ),
            (
                "acceleration.dense_bf16_gemm",
                "SARAGOSSA_RUST_DENSE_BF16_GEMM",
                "true",
                self.dense_bf16_gemm,
            ),
            (
                "acceleration.dense_bf16_gemm_x1",
                "SARAGOSSA_RUST_DENSE_BF16_GEMM_X1",
                "dense bf16 resident prefill only",
                self.dense_bf16_gemm_x1,
            ),
            (
                "acceleration.dense_bf16_la_ba_gemm",
                "SARAGOSSA_RUST_DENSE_BF16_LA_BA_GEMM",
                "false",
                self.dense_bf16_la_ba_gemm,
            ),
            (
                "acceleration.verify_rows_nax",
                "SARAGOSSA_RUST_VERIFY_ROWS_NAX",
                "true",
                self.verify_rows_nax,
            ),
            (
                "acceleration.verify_strict",
                "SARAGOSSA_RUST_VERIFY_STRICT",
                "false",
                self.verify_strict,
            ),
            (
                "acceleration.olala_exact",
                "SARAGOSSA_OLALA_EXACT",
                "false",
                self.olala_exact,
            ),
        ];
        let mut rows: Vec<_> = flags
            .into_iter()
            .map(|(key, env, default, value)| Row {
                key,
                env: Some(env),
                default,
                value: value.map(|v| v.to_string()),
            })
            .collect();
        rows.extend([
            // Environment-only list. Never install a diagnostic as an override.
            Row {
                key: "acceleration.olala_fast",
                env: Some("SARAGOSSA_OLALA_FAST"),
                default: "unset",
                value: None,
            },
            Row {
                key: "acceleration.opt_profile",
                env: Some("SARAGOSSA_RUST_OPT_PROFILE"),
                default: "model-dependent",
                value: self.opt_profile.clone(),
            },
            Row {
                key: "acceleration.na_exact",
                env: Some("SARAGOSSA_RUST_NA_EXACT"),
                default: "b in Qwen4 row prefill, off elsewhere",
                value: self.na_exact.clone(),
            },
            Row {
                key: "acceleration.small_nax_gemm",
                env: Some("SARAGOSSA_RUST_SMALL_NAX_GEMM"),
                default: "x4 for Qwen MoE, x3 for Flint, off elsewhere",
                value: self.small_nax_gemm.clone(),
            },
        ]);
        rows
    }
}

/// The profile has no checkpoint inventory. Preview both defaults silently
/// unless load-time quantization already selects the packed path.
pub(super) fn olala_fast_report(
    list: Option<&str>,
    read: impl Fn(&str) -> Option<String>,
) -> String {
    let exact = read("SARAGOSSA_OLALA_EXACT")
        .as_deref()
        .and_then(env_flag_value)
        .unwrap_or(false);
    let raw = list.map_or_else(|| "unset".to_string(), |s| format!("{s:?}"));
    let preview = |packed| {
        let fast = OlalaFast::for_checkpoint(packed, exact, list, OlalaFast::EXACT, |_| {});
        format!(
            "moe_decode={}, mamba_decode={}",
            fast.moe_decode, fast.mamba_decode
        )
    };
    let selection = match parse_olala_quant_bits(read("SARAGOSSA_OLALA_QUANT").as_deref()) {
        Some(bits @ (4 | 8)) => format!("u{bits} requested, {}", preview(true)),
        Some(_) => "invalid SARAGOSSA_OLALA_QUANT".into(),
        None => {
            let bf16 = preview(false);
            let packed = preview(true);
            if bf16 == packed {
                bf16
            } else {
                format!("bf16 [{bf16}], packed [{packed}]")
            }
        }
    };
    format!("{raw} (checkpoint quantization unknown, {selection})")
}
