//! One startup snapshot of engine policies. Keep device/shape dispatch
//! decisions separate from the requested switches. Never dump raw environment.

use super::{draft_head::DraftHead, hc, kernels::FlashNextKernels, qsa_rows, session::prefill};
use crate::metal_backend::MetalExecutor;
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::runtime_flags::{self as flags, metal_flags as metal};
use serde_json::{json, Value};

pub(super) fn snapshot(
    executor: &MetalExecutor,
    kernels: &FlashNextKernels,
    ckpt: &Qwen4ExpCheckpoint,
    draft: Option<&DraftHead>,
    moe_available: bool,
) -> Value {
    let (nax, skinny) = executor.trace_matmul_settings();
    let mut args = settings(skinny, moe_available);
    if ckpt.config.mtp_layers == 0 {
        args["mtp_depth"] = json!({"value":0,"source":"default"});
    }
    args["device"] = json!(executor.device().name());
    args["nax_available"] = json!(nax);
    args["nax_selected"] = json!(false);
    args["native_nax"] = json!(executor.native_nax);
    if !executor.native_nax && args[flags::DN_U8_GEMM]["value"] != "off" {
        args[flags::DN_U8_GEMM] = json!({"value":"off","source":"no native NAX"});
    }
    if kernels.index_scores_batch.is_none() && args["SARAGOSSA_QWEN4_QSA_BATCH"]["value"] == true {
        args["SARAGOSSA_QWEN4_QSA_SCORE_TILE"] = json!({"value":"off","source":"declined build"});
    }
    args["model_sha256"] = json!(ckpt.trace_config_digest);
    args["model_layers"] = json!(ckpt.config.layer_kinds.len());
    args["model_mtp_layers"] = json!(ckpt.config.mtp_layers);
    args["SARAGOSSA_QWEN4_DRAFT_VOCAB"]["value"] = json!(draft.map_or(0, |d| d.map.ids().len()));
    for (key, built) in [
        ("SARAGOSSA_QWEN4_HC_BOUNDARY", kernels.hc_boundary.is_some()),
        (
            "SARAGOSSA_QWEN4_QSA_BATCH",
            kernels.index_scores_batch.is_some(),
        ),
        ("SARAGOSSA_QWEN4_QSA_ONEPASS", args["native_nax"] == true),
        ("SARAGOSSA_QWEN4_QSA_BF16_KV", args["native_nax"] == true),
        ("SARAGOSSA_QWEN4_QSA_Q_HOIST", args["native_nax"] == true),
    ] {
        if !built && args[key]["value"] == true {
            args[key] = json!({"value":false,"source":"declined build"});
        }
    }
    args
}

// Also exercised without constructing a device. Defaults that depend on
// FAST, numerical scopes or the kernel preset must come from the readers.
fn settings(skinny: bool, moe_available: bool) -> Value {
    let mut args = json!({"mtp_depth":{"value":null,"source":"request"}});
    fn insert(args: &mut Value, key: &str, value: Value) {
        let source = flags::switch_source(key, value.is_boolean());
        args[key] = json!({"value":value,"source":source});
    }
    macro_rules! setting {
        ($name:literal, $value:expr) => {
            insert(&mut args, concat!("SARAGOSSA_", $name), json!($value))
        };
    }
    let fast = flags::qwen4_prefill_fast();
    let ops = flags::qwen4_ops();
    let [pipelined, prework] = flags::qwen4_dn_requested();
    setting!("QWEN4_PREFILL_FAST", fast);
    setting!(
        "QWEN4_NGRAM_PREFETCH",
        Qwen4ExpCheckpoint::ngram_prefetch_enabled()
    );
    setting!("QWEN4_PREFILL_COOP", prefill::prefill_coop_enabled(fast));
    setting!("QWEN4_PREFILL_ROWS", prefill::prefill_rows());
    setting!("QWEN4_PREFILL_DN_PIPELINED", fast && pipelined);
    setting!("QWEN4_PREFILL_DN_PREWORK", fast && prework);
    setting!("QWEN4_PREFILL_DN_BA_NAX", flags::qwen4_dn_ba_nax());
    setting!(
        "QWEN4_PREFILL_DN_U8_GEMM",
        match flags::qwen4_dn_u8_gemm() {
            Some(flags::DnU8Gemm::Simd2x2) => "2x2",
            Some(flags::DnU8Gemm::Simd4x1) => "4x1",
            None => "off",
        }
    );
    setting!("QWEN4_PREFILL_MOE_SEG", flags::qwen4_prefill_moe_seg());
    setting!(
        "QWEN4_PREFILL_MOE_SEG_VARIANT",
        flags::qwen4_moe_seg_variant().as_str()
    );
    setting!("QWEN4_QSA_ROWS", qsa_rows::qsa_rows_enabled());
    setting!("QWEN4_QSA_DENSE_STEEL", qsa_rows::qsa_dense_steel_enabled());
    setting!("QWEN4_QSA_ONEPASS", flags::qwen4_qsa_onepass_enabled());
    setting!("QWEN4_QSA_BF16_KV", flags::qwen4_qsa_bf16_kv_enabled());
    setting!("QWEN4_QSA_Q_HOIST", flags::qwen4_qsa_q_hoist_enabled());
    setting!("QWEN4_QSA_INDEXED_AR", flags::qwen4_qsa_indexed_ar());
    setting!("QWEN4_QSA_STAGE", flags::qwen4_qsa_stage_enabled());
    let score_tile = flags::qwen4_qsa_score_tile();
    setting!("QWEN4_QSA_BATCH", score_tile.is_some());
    setting!(
        "QWEN4_QSA_SCORE_TILE",
        match score_tile {
            Some(flags::QsaScoreTile::Simd4x4) => "4x4",
            Some(flags::QsaScoreTile::Simd4x8) => "4x8",
            None => "off",
        }
    );
    setting!("QWEN4_OPS_LINEAR", ops.linear);
    setting!("QWEN4_OPS_SCAN", ops.scan);
    setting!("QWEN4_DEC_TOPK_PAR", flags::qwen4_dec_topk_par());
    setting!("QWEN4_DEC_ROUTER_WIDE", flags::qwen4_dec_router_wide());
    setting!("QWEN4_DEC_COMBINE_FUSED", flags::qwen4_dec_combine_fused());
    setting!("QWEN4_HC_BOUNDARY", flags::qwen4_hc_boundary());
    setting!("QWEN4_HC_DECODE_FUSION", flags::qwen4_hc_decode_fusion());
    setting!("QWEN4_HC_BF16_MIRROR", flags::qwen4_hc_bf16_mirror());
    setting!("QWEN4_HC_DOWN_OB", hc::hc_down_ob_enabled());
    setting!("QWEN4_HC_DOWN_TILE", flags::qwen4_hc_down_tile());
    setting!("QWEN4_U8_NARROW", flags::qwen4_u8_narrow());
    setting!("QWEN4_U8_LOADER", flags::qwen4_u8_loader());
    setting!("QWEN4_U8_SPLIT_K", flags::qwen4_u8_split_k());
    setting!("QWEN4_U8_UNROLL", flags::qwen4_u8_unroll());
    setting!("QWEN4_SHARED_TILED", flags::qwen4_shared_tiled());
    setting!("QWEN4_MTP_SEED_BATCHED", flags::qwen4_mtp_seed_batched());
    setting!(
        "QWEN4_MTP_SEED_STATE_ONLY",
        flags::qwen4_mtp_seed_state_only()
    );
    setting!(
        "QWEN4_VERIFY_BATCHED",
        flags::qwen4_verify_batched_enabled()
    );
    setting!("QWEN4_DRAFT_VOCAB", flags::qwen4_draft_vocab().unwrap_or(0));
    setting!("QWEN4_DFLASH_ORACLE", flags::qwen4_dflash_oracle());
    setting!("QWEN4_DFLASH_WIDTH", super::dflash::trace_width());
    // The generation entry point fills these from the resolved request.
    setting!("RUST_MTP_DECODE", Value::Null);
    setting!("QWEN4_SUFFIX", Value::Null);
    setting!(
        "QWEN4_SUFFIX_PARAMS",
        flags::qwen4_suffix_params(flags::env_var)
            .ok()
            .flatten()
            .map(|p| json!({"min_match": p.min_match, "min_prob": p.min_prob}))
    );
    setting!("QWEN4_DFLASH_CALIBRATED", flags::qwen4_dflash_calibrated());

    setting!("QWEN4_MOE_DECODE", flags::qwen4_moe_decode(moe_available));
    setting!("QWEN4_ENCODE_AHEAD", flags::qwen4_encode_ahead());
    setting!(
        "RUST_MOE_VERIFY_SHARED_FUSED_MAX_ROWS",
        flags::moe_verify_shared_fused_max_rows()
    );
    setting!("RUST_MOE_GATHER_SLOTS", flags::moe_gather_slots());
    setting!("RUST_QMV_ROWS", crate::metal_backend::qmv_rows_enabled());
    setting!("RUST_QMM8", crate::metal_backend::qmm8_enabled());
    setting!(
        "RUST_QMM_NA_MIN_BATCH",
        crate::metal_backend::qmm_na_min_batch()
    );
    setting!(
        "RUST_QMM_NA_DEQUANT_MAX_BYTES",
        flags::qmm_na_dequant_max_bytes()
    );
    setting!(
        "RUST_DENSE_BF16_QMV_ROWS",
        flags::dense_bf16_qmv_rows_enabled()
    );
    setting!("RUST_PRIVATE_SCRATCH", metal::private_scratch_enabled());
    setting!("RUST_QMVT_PREP_REPEAT", metal::qmvt_prep_repeat());
    let (small, min, kernel) = crate::metal_backend::trace_skinny_settings();
    setting!("RUST_QMVT_SMALL", small);
    setting!("RUST_QMM_SKINNY_MIN_BATCH", min);
    setting!("RUST_QMM_SKINNY_KERNEL", kernel);
    #[cfg(feature = "devtools")]
    setting!(
        "RUST_DFLASH_SKINNY_BF16",
        crate::metal_backend::dflash_skinny_bf16()
    );

    let profile = crate::KernelProfile::for_legacy_executor();
    setting!(
        "RUST_OPT_PROFILE",
        flags::kernel_profile::legacy_profile_name()
    );
    setting!("RUST_METAL_FAST_MATH", metal::metal_fast_math_enabled());
    setting!("RUST_PREFILL_RESIDENT", flags::prefill_resident_enabled());
    setting!(
        "RUST_MTP_PREFILL_RESIDENT",
        flags::mtp_prefill_resident_enabled()
    );
    setting!("RUST_MTP_SAMPLED", flags::mtp_sampled_enabled());
    setting!("RUST_PREFILL_BATCH", flags::prefill_batched_enabled());
    setting!(
        "RUST_PREFILL_LINEAR_BATCH",
        flags::prefill_linear_batched_enabled()
    );
    setting!("RUST_PREFILL_MOE_ROWS", flags::prefill_moe_rows_enabled());
    setting!("RUST_KV_BF16", flags::kv_bf16_dense(false));
    setting!("RUST_LINEAR_SSM_BF16", profile.linear_ssm_bf16);
    setting!(
        "RUST_LINEAR_PAIR_BARRIER_COALESCE",
        profile.linear_pair_barrier_coalesce
    );
    setting!("RUST_LINEAR_INV_DELTA", profile.linear_inv_delta);
    setting!(
        "RUST_LINEAR_CONV_NORM_FUSED",
        profile.linear_conv_norm_fused
    );
    setting!(
        "RUST_LINEAR_DELTA_TG_ROWS",
        profile.linear_delta_tg_rows(profile.linear_ssm_bf16)
    );
    setting!("RUST_QMV_U8_TG128", profile.qmv_u8_tg128);
    setting!("RUST_QMV_U8_TG256", profile.qmv_u8_tg256);
    setting!("RUST_QMV_U8_DOT4", profile.qmv_u8_dot4);
    setting!("RUST_FUSED_GATE_UP_U8", profile.fused_gate_up_u8);
    setting!(
        "RUST_FUSED_SHARED_GATE_UP_U8",
        profile.fused_shared_gate_up_u8
    );
    setting!(
        "RUST_FUSED_SHARED_GATE_SCALAR_U8",
        profile.fused_shared_gate_scalar_u8
    );
    setting!(
        "RUST_FUSED_SHARED_GATE_QMV_U8",
        profile.fused_shared_gate_qmv_u8
    );
    setting!(
        "RUST_FUSED_MOE_DOWN_WEIGHTED_U8",
        profile.fused_moe_down_weighted_u8
    );
    setting!("RUST_FULL_QKV_SPLIT_RMS_U8", profile.full_qkv_split_rms_u8);
    setting!("RUST_FULL_O_PROJ_GATED_U8", profile.full_o_proj_gated_u8);
    setting!("RUST_MOE_SHARED_U8", metal::moe_shared_u8_enabled(true));
    setting!(
        "RUST_MOE_SHARED_ROUTE_OVERLAP",
        metal::moe_shared_route_overlap_enabled()
    );
    setting!("RUST_MOE_VERIFY_TAIL", flags::moe_verify_tail_level());
    setting!("RUST_MOE_SLOT_ORDER", flags::moe_slot_order_enabled());
    setting!(
        "RUST_RESIDENT_CONCURRENT",
        metal::resident_concurrent_enabled()
    );
    setting!(
        "RUST_LINEAR_DELTA_DK128",
        metal::linear_delta_dk128_enabled()
    );
    setting!(
        "RUST_LINEAR_CAPTURE_JOURNAL",
        metal::linear_capture_journal_enabled()
    );
    setting!(
        "RUST_LINEAR_ROWS_SEQ_DELTA",
        metal::linear_rows_seq_delta_enabled()
    );
    setting!(
        "RUST_LINEAR_ROWS_BATCHED",
        metal::linear_rows_batched_enabled()
    );
    setting!("RUST_LINEAR_RMS_DV128", metal::linear_rms_dv128_enabled());
    setting!("RUST_LINEAR_CONV_K4", metal::linear_conv_k4_enabled());
    setting!("RUST_LINEAR_NORM_DK128", metal::linear_norm_dk128_enabled());
    setting!(
        "RUST_LINEAR_FULL_CONCAT",
        metal::linear_full_concat_enabled()
    );
    setting!(
        "RUST_LINEAR_Z_BETA_GATE",
        metal::linear_z_beta_gate_enabled()
    );
    setting!("RUST_DENSE_QMV_FAST", metal::dense_qmv_fast_enabled());
    setting!(
        "RUST_QMV_FAST",
        match flags::qmv_fast_mode() {
            Some("0" | "false" | "off") => "off",
            Some(mode @ ("q" | "o" | "kv" | "qkv" | "wide" | "mid" | "small" | "large")) => mode,
            _ => "all",
        }
    );
    setting!(
        "RUST_GATHER_FAST",
        match flags::gather_fast_mode() {
            Some("0" | "false" | "off") => "off",
            Some(mode @ ("gateup" | "down")) => mode,
            _ => "all",
        }
    );
    setting!(
        "RUST_FUSED_ATTN_EPILOGUE",
        metal::fused_attn_epilogue_enabled()
    );
    setting!(
        "RUST_FUSED_RMS_PROLOGUE",
        metal::fused_rms_prologue_enabled()
    );
    setting!("RUST_PREFILL_FUSED_MLP", metal::prefill_fused_mlp_enabled());
    setting!("RUST_MICRO_QMV_ROWS4", metal::micro_qmv_rows4_enabled());
    setting!(
        "RUST_PREFILL_FUSED_MLP_MICRO",
        metal::prefill_fused_mlp_micro_enabled()
    );
    setting!("RUST_MOE_COOP_TILED", metal::flint_moe_coop_tiled_enabled());
    setting!("RUST_QMV_U5", flags::qmv_u5_enabled());
    setting!("RUST_QMV_U6", metal::qmv_u6_enabled());
    setting!("RUST_QMM_U6", metal::qmm_u6_enabled());
    setting!("RUST_QMV_ONE_U8", metal::qmv_one_u8_enabled());
    setting!("RUST_MOE_COOP", metal::moe_coop_enabled());
    setting!(
        "RUST_MOE_COOP_FUSED_SWIGLU",
        metal::moe_coop_fused_swiglu_enabled()
    );
    setting!("RUST_MOE_COOP_U4", metal::moe_coop_u4_enabled());
    setting!(
        "RUST_MOE_ROUTED_COOP_PREFILL",
        metal::moe_routed_coop_prefill_enabled()
    );
    setting!("RUST_QMM_NA", metal::qmm_na_enabled());
    setting!(
        "RUST_QMM_NA_FUSED_TILED",
        metal::qmm_na_fused_tiled_enabled()
    );
    setting!(
        "RUST_QMM_NA_FUSED_TILED_U4",
        metal::qmm_na_fused_tiled_u4_enabled()
    );
    setting!("RUST_QMM_NA_GS128", metal::qmm_na_gs128_enabled());
    setting!("RUST_QMM_SKINNY", skinny);
    setting!("RUST_NAX_KK_UNROLL", metal::nax_kk_unroll_enabled());
    setting!("RUST_FAST_ARGMAX_QMV", metal::fast_argmax_qmv_enabled());
    setting!("RUST_TOPK8_FAST", metal::topk8_fast_enabled());
    setting!("RUST_TOPK_PARALLEL", metal::topk_parallel_enabled());
    setting!("RUST_TOPK_WIDE", metal::topk_wide_enabled());
    setting!(
        "RUST_FUSED_SHARED_GATE_UP",
        metal::fused_shared_gate_up_enabled()
    );
    setting!("RUST_FUSED_GATE_UP", metal::fused_gate_up_enabled());
    setting!("RUST_DENSE_BF16_GEMM", flags::dense_bf16_gemm_enabled());
    setting!(
        "RUST_DENSE_BF16_GEMM_X1",
        flags::dense_bf16_gemm_x1_enabled()
    );
    setting!(
        "RUST_DENSE_BF16_LA_BA_GEMM",
        flags::dense_bf16_la_ba_gemm_enabled()
    );
    setting!("RUST_VERIFY_ROWS_NAX", flags::verify_rows_nax_enabled());
    setting!("RUST_VERIFY_STRICT", flags::verify_strict_enabled());
    setting!(
        "RUST_SMALL_NAX_GEMM",
        match flags::small_nax_gemm(flags::SmallNaxFamily::QwenMoe) {
            Some(flags::SmallNaxGemm::X3) => "x3",
            Some(flags::SmallNaxGemm::X4) => "x4",
            None => "off",
        }
    );
    let exact = metal::na_exact_override();
    setting!(
        "RUST_NA_EXACT",
        match exact {
            Some(Some(variant)) => variant.to_string(),
            Some(None) => "off".into(),
            None => "b in row-exact scope, off elsewhere".into(),
        }
    );

    // Preview the Olala policies without freezing its operation cache.
    let shared = flags::shared_ops_settings();
    #[cfg(test)]
    setting!("OPS_SHADOW", flags::ops_shadow());
    #[cfg(not(test))]
    {
        args["SARAGOSSA_OPS_SHADOW"] = json!({"value":false,"source":"declined build"});
    }
    setting!("OPS_ARENA_COMPILE", flags::arena_compile_enabled());
    setting!("OPS_EXPERT_COMPILE", shared.expert_compile);
    setting!("OPS_LINEAR", shared.linear);
    setting!("OPS_MOE_PRODUCTS", shared.moe_products);
    setting!("OPS_MOE_COMBINE", shared.moe_combine);
    setting!("OPS_MOE_PLAN", shared.moe_plan);
    setting!("OPS_SCAN", shared.scan);
    setting!("OPS_NORM", shared.norm);
    setting!("OPS_KV_RING", shared.kv_ring);
    setting!("OLALA_EXACT", flags::olala_exact_kernels());
    let olala = flags::olala_fast_switches();
    setting!("OLALA_FAST_ATTENTION", olala.attention);
    setting!("OLALA_FAST_GEODESIC", olala.geodesic);
    setting!("OLALA_FAST_EXPERTS", olala.experts);
    setting!("OLALA_FAST_ROUTER", olala.router);
    setting!("OLALA_FAST_SCAN", olala.scan);
    setting!("OLALA_FAST_LINEAR", flags::olala_fast_linear());
    setting!(
        "OLALA_FAST_ATTENTION_TILED",
        flags::olala_fast_attention_tiled()
    );
    setting!(
        "OLALA_FAST_GROUPED_EXPERTS",
        flags::olala_fast_grouped_experts()
    );
    // Flash-Next has no Olala checkpoint inventory. Report both policies.
    let policy = |packed| {
        let fast = flags::olala::OlalaFast::from_flags(packed);
        let mut value = json!(fast);
        value["moe_decode"] = json!(fast.moe_decode);
        value["mamba_decode"] = json!(fast.mamba_decode);
        value
    };
    setting!(
        "OLALA_FAST",
        json!({"bf16":policy(false), "packed":policy(true)})
    );
    args
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_snapshot_covers_profile_and_resolver_precedence(
    ) -> Result<(), Box<dyn std::error::Error>> {
        const CHILD: &str = "SARAGOSSA_TEST_ACCELERATION_SNAPSHOT";
        if std::env::var_os(CHILD).is_none() {
            use super::super::tests::{check_child, flag_child};
            let mut command = flag_child(
                module_path!(),
                "switch_snapshot_covers_profile_and_resolver_precedence",
            );
            command
                .env("SARAGOSSA_QWEN4_PREFILL_FAST", "1")
                .env("SARAGOSSA_QWEN4_QSA_SCORE_TILE", "4x8")
                .env("SARAGOSSA_QWEN4_QSA_Q_HOIST", "1")
                .env("SARAGOSSA_QWEN4_OPS_SCAN", "0")
                .env("SARAGOSSA_OPS_SCAN", "1")
                .env("SARAGOSSA_QWEN4_MOE_DECODE", "1")
                .env("SARAGOSSA_QWEN4_HC_DOWN_TILE", "32")
                .env("SARAGOSSA_QWEN4_HC_BOUNDARY", "invalid");
            check_child(&mut command, CHILD, "1");
            return Ok(());
        }
        let profile = flags::Resolved::resolve(Some("exact"), &[])?;
        assert!(profile.install());
        let args = settings(true, false);
        let selectors = [
            include_str!("../../runtime_flags/metal_flags.rs"),
            include_str!("../../metal_backend/eligibility.rs"),
        ];
        let metal_keys = selectors
            .iter()
            .flat_map(|source| source.split('"'))
            .filter(|key| {
                key.starts_with("SARAGOSSA_RUST_")
                    && key
                        .bytes()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
                    && !matches!(
                        *key,
                        "SARAGOSSA_RUST_FLINT_MOE_COOP"
                            | "SARAGOSSA_RUST_FLINT_MOE_COOP_TILED"
                            | "SARAGOSSA_RUST_LINEAR_CHUNKED"
                    )
                    && (cfg!(feature = "devtools") || *key != "SARAGOSSA_RUST_DFLASH_SKINNY_BF16")
            });
        for key in flags::acceleration_keys().chain(metal_keys).chain([
            "SARAGOSSA_RUST_MOE_VERIFY_SHARED_FUSED_MAX_ROWS",
            "SARAGOSSA_RUST_MOE_GATHER_SLOTS",
            "SARAGOSSA_QWEN4_NGRAM_PREFETCH",
            "SARAGOSSA_RUST_DENSE_BF16_QMV_ROWS",
        ]) {
            assert!(
                args[key].get("value").is_some() && args[key]["source"].is_string(),
                "{key}"
            );
        }
        assert_eq!(
            args["SARAGOSSA_QWEN4_PREFILL_FAST"],
            json!({"value":true,"source":"env"})
        );
        assert_eq!(
            args[flags::DN_U8_GEMM],
            json!({"value":"2x2","source":"default"})
        );
        assert_eq!(
            args["SARAGOSSA_QWEN4_QSA_SCORE_TILE"],
            json!({"value":"4x8","source":"env"})
        );
        assert_eq!(
            args["SARAGOSSA_QWEN4_QSA_ONEPASS"],
            json!({"value":false,"source":"profile"})
        );
        assert_eq!(args["SARAGOSSA_QWEN4_QSA_Q_HOIST"]["value"], false);
        flags::with_qwen4_qsa_onepass(true, || {
            flags::with_qwen4_qsa_bf16_kv(false, || assert!(!flags::qwen4_qsa_q_hoist_enabled()));
            flags::with_qwen4_qsa_bf16_kv(true, || {
                assert!(flags::qwen4_qsa_q_hoist_enabled());
                flags::with_qwen4_qsa_q_hoist(false, || {
                    assert!(!flags::qwen4_qsa_q_hoist_enabled())
                });
            });
        });
        assert_eq!(args["SARAGOSSA_QWEN4_HC_BOUNDARY"]["source"], "default");
        assert_eq!(
            args["SARAGOSSA_QWEN4_HC_DOWN_TILE"],
            json!({"value":32,"source":"env"})
        );
        assert_eq!(args["SARAGOSSA_QWEN4_OPS_SCAN"]["value"], false);
        assert_eq!(args["SARAGOSSA_OPS_SCAN"]["value"], true);
        let moe = &args["SARAGOSSA_QWEN4_MOE_DECODE"];
        assert_eq!(moe["source"], "env");
        assert_eq!(moe["value"], true);
        assert_eq!(args["SARAGOSSA_QWEN4_ENCODE_AHEAD"]["value"], false);
        Ok(())
    }
}
