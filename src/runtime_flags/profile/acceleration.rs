//! Explicit kernel choices; absent fields retain the engine's existing policy.

use serde::Deserialize;

use super::{err, ProfileError, Row};
use crate::runtime_flags::{
    env_flag_value, olala::OlalaFast, parse_olala_quant_bits, qwen4_prefill_fast_value,
    MoeSegVariant,
};

/// Reference arithmetic for Qwen4, ordinary LLM prefill/verification and Olala.
/// Keep these overrides in TOML so files and `--set` can override each key.
pub(super) const EXACT: &str = "\
[acceleration]
qwen4_prefill_fast = false
qwen4_prefill_coop = false
qwen4_qsa_dense_steel = false
qwen4_qsa_onepass = false
qwen4_prefill_dn_pipelined = false
qwen4_prefill_moe_seg = false
qwen4_qsa_indexed_ar = false
qwen4_moe_decode = false
qwen4_encode_ahead = false
moe_shared_u8 = false
qwen4_hc_boundary = false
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

/// Qwen4 FAST already includes one-pass QSA, pipelined DeltaNet and BM32.
/// Leave shared u8 automatic so other model families keep their own defaults.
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
    /// Record the next Flash-Next AR step or depth-one verifier before waiting.
    pub qwen4_encode_ahead: Option<bool>,
    /// Non-exact Qwen4 prefill projections and cooperative experts.
    pub qwen4_prefill_fast: Option<bool>,
    /// Cooperative bf16 routed experts, independently overridable.
    pub qwen4_prefill_coop: Option<bool>,
    /// Dense QSA Steel attention, with a different f32 summation order.
    pub qwen4_qsa_dense_steel: Option<bool>,
    /// One-pass bf16 attention on sparse FAST prefill rows.
    pub qwen4_qsa_onepass: Option<bool>,
    /// Pipelined DeltaNet scan during FAST prefill without captures.
    pub qwen4_prefill_dn_pipelined: Option<bool>,
    /// Compact expert routing for eligible cooperative FAST chunks.
    pub qwen4_prefill_moe_seg: Option<bool>,
    /// Compact routing schedule: `bm32` (default), `base`, `single` or `staged`.
    pub qwen4_prefill_moe_seg_variant: Option<String>,
    /// Read selected K/V rows in place on sparse AR steps.
    pub qwen4_qsa_indexed_ar: Option<bool>,
    /// Fold MoE for eligible Flash-Next greedy and depth-one steps.
    pub qwen4_moe_decode: Option<bool>,
    /// Fuse eligible u8 shared experts across all executors when explicitly set.
    pub moe_shared_u8: Option<bool>,
    /// Two-dispatch hyper-connection boundaries for resident single-token steps.
    pub qwen4_hc_boundary: Option<bool>,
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
            .qwen4_prefill_moe_seg_variant
            .as_deref()
            .is_some_and(|v| MoeSegVariant::parse(v).is_none())
        {
            return Err(err(
                "acceleration.qwen4_prefill_moe_seg_variant",
                "expected base, single, bm32 or staged",
            ));
        }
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
                "acceleration.qwen4_encode_ahead",
                "SARAGOSSA_QWEN4_ENCODE_AHEAD",
                "true",
                self.qwen4_encode_ahead,
            ),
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
                "acceleration.qwen4_qsa_onepass",
                "SARAGOSSA_QWEN4_QSA_ONEPASS",
                "same as acceleration.qwen4_prefill_fast",
                self.qwen4_qsa_onepass,
            ),
            (
                "acceleration.qwen4_prefill_dn_pipelined",
                "SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED",
                "same as acceleration.qwen4_prefill_fast",
                self.qwen4_prefill_dn_pipelined,
            ),
            (
                "acceleration.qwen4_prefill_moe_seg",
                "SARAGOSSA_QWEN4_PREFILL_MOE_SEG",
                "same as acceleration.qwen4_prefill_fast",
                self.qwen4_prefill_moe_seg,
            ),
            (
                "acceleration.qwen4_qsa_indexed_ar",
                "SARAGOSSA_QWEN4_QSA_INDEXED_AR",
                "true",
                self.qwen4_qsa_indexed_ar,
            ),
            (
                "acceleration.qwen4_moe_decode",
                "SARAGOSSA_QWEN4_MOE_DECODE",
                "true",
                self.qwen4_moe_decode,
            ),
            (
                "acceleration.moe_shared_u8",
                "SARAGOSSA_RUST_MOE_SHARED_U8",
                "true for Flash-Next, false elsewhere",
                self.moe_shared_u8,
            ),
            (
                "acceleration.qwen4_hc_boundary",
                "SARAGOSSA_QWEN4_HC_BOUNDARY",
                "true",
                self.qwen4_hc_boundary,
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
            Row {
                key: "acceleration.qwen4_prefill_moe_seg_variant",
                env: Some("SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT"),
                default: MoeSegVariant::default().as_str(),
                value: self.qwen4_prefill_moe_seg_variant.clone(),
            },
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
