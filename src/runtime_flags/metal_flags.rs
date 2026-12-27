//! Runtime flags of the Metal backend, re-exported by `metal_backend::flags`.

pub(crate) use crate::runtime_flags::qmv_u5_enabled;
use crate::runtime_flags::{env_flag, qmv_fast_mode};
use crate::{InferError, Result};
use metal::MTLResourceOptions;
#[cfg(test)]
use std::cell::Cell;
use std::sync::OnceLock;

/// Fast Metal compilation, on by default (`SARAGOSSA_RUST_METAL_FAST_MATH=1`).
/// `=0` turns fast-math off to diagnose numerical gaps. Read once
/// at first use: set it before creating the runtime, then restart the process.
/// Kernels that are already precise (KV quantization and FlashNext) stay so.
///
/// Limit: explicit `fast::` calls stay fast, even with `=0`.
/// In `src/kernels.metal`, all 22 calls are `fast::exp`:
/// - `weighted_sum_add_grouped_topk_f32` (1) ;
/// - `weighted_sum_add_shared_topk_f32` (1) ;
/// - `affine_gather_down_weighted_shared_fast_u8_gs64_f32` (1) ;
/// - `add_sigmoid_scaled_f32` (1) ;
/// - `add_sigmoid_scaled_rows_f32` (1) ;
/// - `whisper_attn_decode_vec64_f32` (3) ;
/// - `causal_attention_prefill_batch_long_d128_f32` (2) ;
/// - `attention_prefill_sink_body` (2) ;
/// - `causal_attention_prefill_batch_long_d256_f32` (2) ;
/// - `causal_attention_prefill_batch_gqa8x4_d256_f32` (8).
///
/// The embedded sources of the resident decode and of assets may also use
/// `fast::`: this flag therefore does not guarantee precise arithmetic everywhere.
pub(crate) fn metal_fast_math_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = METAL_FAST_MATH_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_METAL_FAST_MATH", true))
}

#[cfg(test)]
thread_local! {
    static METAL_FAST_MATH_TEST_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Forces the compilation options on this thread for the duration of `run`.
#[cfg(test)]
pub(crate) fn with_metal_fast_math_override<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            METAL_FAST_MATH_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(METAL_FAST_MATH_TEST_OVERRIDE.with(|cell| cell.replace(Some(enabled))));
    run()
}

pub(crate) fn resident_concurrent_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_RESIDENT_CONCURRENT", false))
}

/// Fused dense MLP gate+up+SwiGLU at prefill (kernel
/// `gemm_nax_coop_qb_tiled_u4_gate_up_swiglu`, bf16 output to the down_proj).
/// On by default since 2026-10-21, kill-switch
/// `SARAGOSSA_RUST_PREFILL_FUSED_MLP=0`.
pub(crate) fn prefill_fused_mlp_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_FUSED_MLP", true))
}

/// Full unrolling of the K steps of the tiled NAX GEMMs (`NAX_KK_UNROLL` of
/// `na_gemm.metal`), bit-identical. Kill-switch `SARAGOSSA_RUST_NAX_KK_UNROLL=0`.
pub(crate) fn nax_kk_unroll_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_NAX_KK_UNROLL", true))
}

/// Preamble of the NAX sources: empty by default, unroll macro empty
/// under the kill-switch.
pub(crate) fn nax_source_prelude() -> &'static str {
    if nax_kk_unroll_enabled() {
        ""
    } else {
        "#define NAX_KK_UNROLL\n"
    }
}

/// Micro QMV with four rows per simdgroup (`micro_qmv4_*`), bit-identical to the
/// one-row QMV. Opt-in `SARAGOSSA_RUST_MICRO_QMV_ROWS4=1`: the M=1 probe
/// gains 7 to 13% of bandwidth, but the mxfp4 decode of the 27B loses 13%
/// (31.2 → 27.2 tok/s, 16 Nov 2026), four times fewer simdgroups in flight.
pub(crate) fn micro_qmv_rows4_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = MICRO_QMV_ROWS4_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MICRO_QMV_ROWS4", false))
}

#[cfg(test)]
thread_local! {
    static MICRO_QMV_ROWS4_TEST_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Forces the four-row micro QMV on this thread for the duration of `run`.
#[cfg(test)]
pub(crate) fn with_micro_qmv_rows4_override<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            MICRO_QMV_ROWS4_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(MICRO_QMV_ROWS4_TEST_OVERRIDE.with(|cell| cell.replace(Some(enabled))));
    run()
}

/// Same fusion for weights with micro-scales (`micro_gemm_gate_up_swiglu_*`),
/// bit-identical to the separate passes. Kill-switch
/// `SARAGOSSA_RUST_PREFILL_FUSED_MLP_MICRO=0`.
pub(crate) fn prefill_fused_mlp_micro_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_FUSED_MLP_MICRO", true))
}

/// Retired legacy flag. A request for `SARAGOSSA_RUST_LINEAR_CHUNKED=1`
/// is rejected at backend construction: keep NAX or the default scan.
pub(crate) fn linear_chunked_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LINEAR_CHUNKED", false))
}

/// Rejects the retired path before any Metal access, regardless of the resident
/// or per-op mode and of their fallbacks on runtime error.
pub(crate) fn validate_linear_chunked_flag() -> Result<()> {
    if linear_chunked_enabled() {
        return Err(InferError::Config(
            "SARAGOSSA_RUST_LINEAR_CHUNKED: retired path (race, bounds and decay ratios); remove the flag to keep NAX or the sequential scan".into(),
        ));
    }
    Ok(())
}

/// Enables the prefill routed MoE through the ported `gather_qmm` kernel (grouped
/// quantized cooperative_tensor, ~7.6× the qmv). Sort+pad per expert (16-aligned, CPU, readback of the
/// indices), ONE dispatch per projection reading the stacked packed weight. Opt-in.
pub(crate) fn moe_coop_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = MOE_COOP_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MOE_COOP", true))
}

/// Enables F2: gate+up+SwiGLU fusion of the resident coop MoE. Byte-identical:
/// f32 accumulation unchanged then direct bf16 cast in the epilogue.
pub(crate) fn moe_coop_fused_swiglu_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MOE_COOP_FUSED_SWIGLU", true))
}

/// Enables the u4 gs64 routed coop MoE at prefill (kernels
/// `gemm_nax_coop_qb_grouped_*_u4`).
///
/// Default ON (product decision 2026-07-02): kernel proven bit-identical to the
/// u8 coop path at equal logical weights (tests `*_bit_identical_to_u8_*`);
/// the possible greedy deviation on some prompts = bf16 tensor-core near-ties,
/// the SAME class as the dense u4/u8 NA already default ON (prompt-dependent
/// byte identity, coherent output). Measured gain: voice prefill
/// 4bit @524 tokens 457 → 248 ms (×1.84). Kill-switch: `SARAGOSSA_RUST_MOE_COOP_U4=0`.
pub(crate) fn moe_coop_u4_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MOE_COOP_U4", true))
}

/// Enables the routed coop switch of the prefill (routed MoE of the resident tail: Qwen3-30B-A3B
/// without shared expert, and flint with its shared expert without gate, see
/// [`flint_moe_coop_enabled`]) to the grouped kernels `gemm_nax_coop_qb_grouped_*`.
///
/// Default ON (product decision 2026-07-04, near-tie policy). History:
/// the initial D-30B "divergence" was contaminated by the bug of the 256
/// prefill attention cap (output not written → deterministic garbage);
/// after this fix, the real-text C1b file (D-COOP-2) qualifies a CLEAN
/// near-tie class: byte-identical ids at ~1k AND ~9k tokens, a single flip at
/// ~4k (margin 0.0084), zero degeneration, zero accumulation drift;
/// multi-tile gather↔coop oracle at 30B dimensions: max_abs 1.8e-4
/// (the grouped tensor-core reduction order ≠ per-row qmv, byte identity
/// structurally out of reach). Measured gain (trunk with batched
/// attention): 30B prefill ×1.25-1.50 over the whole curve (@8k 345→517 tok/s,
/// @32k 138→179). Gate INDEPENDENT of `SARAGOSSA_RUST_MOE_COOP` (shared 35B).
/// Kill-switch: `SARAGOSSA_RUST_MOE_ROUTED_COOP_PREFILL=0`.
pub(crate) fn moe_routed_coop_prefill_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MOE_ROUTED_COOP_PREFILL", true))
}

/// Extends the routed coop switch of the prefill to the flint MoE (sigmoid router and
/// shared expert without gate). Also requires `SARAGOSSA_RUST_MOE_ROUTED_COOP_PREFILL`.
///
/// Profiling: this path publishes a single `moe_routed_coop` section, which covers
/// `router_topk` + `moe_gate_up` + `moe_down` + `moe_weighted_sum` of the qmv path.
///
/// Default ON (measured on 30 Oct 2026 on flint-int4): at 32k, routed MoE
/// 18.5 → 5.2 s and prefill 37.2 → 24.6 s; at 16k, coop logits against qmv
/// max 3.3 / mean 0.50, argmax 15/15 and 16 identical greedy tokens; 16
/// identical mlx greedy tokens. Only position 3 of the mlx oracle exceeds
/// the f32 thresholds (14.4 / 2.1), like mlx bf16 against mlx f32 (16.9 / 2.6):
/// routing near-tie sensitive to bf16 rounding. The 21 gaps in
/// coop vs qmv top-k traced on this prompt are all near-ties
/// (`flint_int4_metal_matches_mlx_oracle`).
/// Kill-switch: `SARAGOSSA_RUST_FLINT_MOE_COOP=0`.
pub(crate) fn flint_moe_coop_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = FLINT_MOE_COOP_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::runtime_flags::family_alias(
            "SARAGOSSA_RUST_FLINT_MOE_COOP",
            "SARAGOSSA_RUST_MOE_ROUTED_COOP_PREFILL",
        )
        .unwrap_or(true)
    })
}

/// TILED grouped kernels for the routed and shared coop MoE
/// (`gemm_nax_coop_qb_grouped_*_u4_bm*`): tiles of an expert of
/// `MOE_COOP_TILED_BM` rows × 64 columns instead of 16 × 32, weight
/// dequantized once per tile in threadgroup memory. Same arithmetic
/// as the 16 × 32 kernels (bit-for-bit oracle in the tests). The choice of the
/// router (softmax or sigmoid) does not change this arithmetic.
///
/// NOTE: Measured on 31 Oct 2026 on flint-int4 (prefill only, chunks of
/// 4096): routed MoE 4.49 → 3.17 s at 32k and 9.89 → 6.99 s at 64k, prefill
/// 10.6 → 9.4 s and 27.2 → 23.5 s. 16k prefill hidden bit-identical
/// to the 16 × 32 kernels and identical greedy
/// (`flint_int4_moe_coop_tiled_matches_16x32`).
/// Kill switch `SARAGOSSA_RUST_MOE_COOP_TILED=0`. It covers both routers, so
/// the old Flint-only name `SARAGOSSA_RUST_FLINT_MOE_COOP_TILED` is a plain
/// deprecated alias.
pub(crate) fn flint_moe_coop_tiled_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = FLINT_MOE_COOP_TILED_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::runtime_flags::env_flag_renamed(
            "SARAGOSSA_RUST_MOE_COOP_TILED",
            &["SARAGOSSA_RUST_FLINT_MOE_COOP_TILED"],
            true,
        )
    })
}

#[cfg(test)]
thread_local! {
    static FLINT_MOE_COOP_TILED_TEST_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn flint_moe_coop_tiled_override() -> Option<bool> {
    FLINT_MOE_COOP_TILED_TEST_OVERRIDE.with(Cell::get)
}

/// Forces the flint tiled coop kernels on this thread for the duration of `run`.
#[cfg(test)]
pub(crate) fn with_flint_moe_coop_tiled_override<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    /// Restores the previous setting, including on panic.
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FLINT_MOE_COOP_TILED_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore =
        Restore(FLINT_MOE_COOP_TILED_TEST_OVERRIDE.with(|cell| cell.replace(Some(enabled))));
    run()
}

#[cfg(test)]
thread_local! {
    static MOE_COOP_TEST_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Forces the prefill coop MoE on this thread for the duration of `run` (`false`:
/// per-row qmv, the only exact path against a float32 reference).
#[cfg(test)]
pub(crate) fn with_moe_coop_override<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            MOE_COOP_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(MOE_COOP_TEST_OVERRIDE.with(|cell| cell.replace(Some(enabled))));
    run()
}

#[cfg(test)]
thread_local! {
    // Per thread: parallel tests compare coop and qmv without interfering.
    static FLINT_MOE_COOP_TEST_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Forces the flint coop switch on this thread for the duration of `run`, for a
/// coop vs qmv oracle (`OnceLock` cannot be set in the test process).
#[cfg(test)]
pub(crate) fn with_flint_moe_coop_override<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    /// Restores the previous setting, including on panic.
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FLINT_MOE_COOP_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(FLINT_MOE_COOP_TEST_OVERRIDE.with(|cell| cell.replace(Some(enabled))));
    run()
}
#[cfg(test)]
thread_local! {
    // Per thread, like the coop switch: NA vs qmv greedy on the same
    // loaded model, without reloading 22 GB of weights.
    static QMM_NA_U4_MIN_DIM_TEST_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Floor of the NA u4 GEMM forced on this thread, taking priority over the executor.
#[cfg(test)]
pub(crate) fn qmm_na_u4_min_dim_test_override() -> Option<usize> {
    QMM_NA_U4_MIN_DIM_TEST_OVERRIDE.with(std::cell::Cell::get)
}

/// Forces the NA u4 GEMM floor on this thread for the duration of `run`.
#[cfg(test)]
pub(crate) fn with_qmm_na_u4_min_dim_override<R>(min_dim: usize, run: impl FnOnce() -> R) -> R {
    /// Restores the previous setting, including on panic.
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            QMM_NA_U4_MIN_DIM_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore =
        Restore(QMM_NA_U4_MIN_DIM_TEST_OVERRIDE.with(|cell| cell.replace(Some(min_dim))));
    run()
}

#[cfg(test)]
thread_local! {
    // Per thread like the forced floor: proves that a real greedy did
    // take the bf16×3 path, without counting the dispatches of other tests.
    static QMM_NA_U4_X3_DISPATCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Counts one dispatch of the NA u4 bf16×3 GEMM on this thread.
#[cfg(test)]
pub(crate) fn count_qmm_na_u4_x3_dispatch() {
    QMM_NA_U4_X3_DISPATCHES.with(|cell| cell.set(cell.get() + 1));
}

/// Number of NA u4 bf16×3 GEMM dispatches encoded on this thread.
#[cfg(test)]
pub(crate) fn qmm_na_u4_x3_dispatches_for_test() -> usize {
    QMM_NA_U4_X3_DISPATCHES.with(std::cell::Cell::get)
}

/// Zero-copy mmap weight views created by the process (tests).
#[cfg(test)]
pub(crate) static MMAP_WEIGHT_VIEWS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn qmm_na_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = QMM_NA_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_QMM_NA", true))
}

#[cfg(test)]
thread_local! {
    // Isolates the flag from the OnceLock and from other tests running in parallel.
    static QMM_NA_TEST_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_qmm_na_override<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            QMM_NA_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(QMM_NA_TEST_OVERRIDE.with(|cell| cell.replace(Some(enabled))));
    run()
}

pub(crate) fn qmm_na_gs128_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_QMM_NA_GS128", true))
}

/// Enables the fused-tiled NA GEMM as head of the prefill precedence.
///
/// Default ON (product decision 2026-07-02, C3): the qualified dense/u8 NA path
/// becomes the main router; kill-switch `SARAGOSSA_RUST_QMM_NA_FUSED_TILED=0`.
pub(crate) fn qmm_na_fused_tiled_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_QMM_NA_FUSED_TILED", true))
}

/// Enables the u4 sub-path of the fused-tiled NA GEMM.
///
/// Default ON (product decision 2026-07-02, C3) under
/// `SARAGOSSA_RUST_QMM_NA_FUSED_TILED`; kill-switch
/// `SARAGOSSA_RUST_QMM_NA_FUSED_TILED_U4=0`.
pub(crate) fn qmm_na_fused_tiled_u4_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_QMM_NA_FUSED_TILED_U4", true))
}

pub(crate) fn fast_argmax_qmv_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_FAST_ARGMAX_QMV", false))
}

pub(crate) fn qmv_one_u8_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_QMV_ONE_U8", true))
}

/// Exact-weight NA GEMM variant: `b` (2 f16 pieces with a power-of-two row
/// prescale), `a` (3 bf16 pieces) or `c` (2 bf16 pieces). Replaces the row
/// kernels and the bf16 NA GEMMs from `NA_EXACT_MIN_BATCH`
/// rows. `SARAGOSSA_RUST_NA_EXACT=b|1|a|c` forces a variant everywhere and
/// `=off|0` turns it off everywhere. Unset, `b` is the default inside the
/// row-exact scope only (the Flash-Next row prefill, which then passes the
/// frozen K2 criterion instead of matching the replay bit for bit) and off
/// elsewhere.
pub(crate) fn na_exact_variant() -> Option<char> {
    #[cfg(test)]
    if let Some(forced) = NA_EXACT_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return forced;
    }
    na_exact_override().unwrap_or_else(|| crate::metal_backend::row_exact_scope().then_some('b'))
}

pub(crate) fn na_exact_override() -> Option<Option<char>> {
    static FORCED: OnceLock<Option<Option<char>>> = OnceLock::new();
    *FORCED.get_or_init(|| {
        parse_na_exact(crate::runtime_flags::env_var("SARAGOSSA_RUST_NA_EXACT").as_deref())
    })
}

/// `Some(variant)` when the flag forces one (`None` = forced off), `None`
/// when it leaves the default.
pub(crate) fn parse_na_exact(value: Option<&str>) -> Option<Option<char>> {
    match value.map(str::trim)? {
        "b" | "1" => Some(Some('b')),
        "a" => Some(Some('a')),
        "c" => Some(Some('c')),
        "off" | "0" => Some(None),
        _ => None,
    }
}

#[cfg(test)]
thread_local! {
    // Per thread: the exact NA oracle forces a variant without the env flag.
    pub(crate) static NA_EXACT_TEST_OVERRIDE: std::cell::Cell<Option<Option<char>>> =
        const { std::cell::Cell::new(None) };
}

/// Runs `run` with the exact NA variant forced on this thread (`None` = off),
/// restored afterwards, unwinding included.
#[cfg(test)]
pub(crate) fn with_na_exact_variant<R>(variant: Option<char>, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<Option<char>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            NA_EXACT_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(NA_EXACT_TEST_OVERRIDE.with(|cell| cell.replace(Some(variant))));
    run()
}

/// Opt-in until the bit-for-bit equality carried over from reti is validated here.
/// `SARAGOSSA_RUST_QMM_U6=0` keeps the replicated qmv for the prefill.
pub(crate) fn qmm_u6_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = QMM_U6_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_QMM_U6", false))
}

#[cfg(test)]
thread_local! {
    // Isolates the flag from the OnceLock and from other tests running in parallel.
    static QMM_U6_TEST_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_qmm_u6_override<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            QMM_U6_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(QMM_U6_TEST_OVERRIDE.with(|cell| cell.replace(Some(enabled))));
    run()
}

pub(crate) fn qmv_u6_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_QMV_U6", true))
}

pub(crate) fn linear_z_beta_gate_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LINEAR_Z_BETA_GATE", true))
}

/// Concatenated linear-attn input projection (`weights.full`),
/// `SARAGOSSA_RUST_LINEAR_FULL_CONCAT`, default ON. NOTE: a single switch
/// for the single-row path AND the row verification (dense 27B included): `=0`
/// turns off both, there is no clean row-specific fallback.
pub(crate) fn linear_full_concat_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LINEAR_FULL_CONCAT", true))
}

pub(crate) fn fast_affine_qmv_enabled(out_dim: usize) -> bool {
    match qmv_fast_mode() {
        Some("0") | Some("false") | Some("off") => false,
        Some("1") | Some("true") | Some("all") => true,
        Some("q") => out_dim == 4096,
        Some("o") => out_dim == 2048,
        Some("kv") => out_dim == 512,
        Some("qkv") => out_dim == 4096 || out_dim == 512,
        Some("wide") => (2048..=4096).contains(&out_dim),
        Some("mid") => (512..=4096).contains(&out_dim),
        Some("small") => out_dim <= 4096,
        Some("large") => out_dim >= 65_536,
        _ => true,
    }
}

pub(crate) fn fused_attn_epilogue_enabled() -> bool {
    #[cfg(feature = "devtools")]
    if let Some(case) = crate::runtime_flags::pairwise::current() {
        return case.p1;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_FUSED_ATTN_EPILOGUE", true))
}

pub(crate) fn fused_rms_prologue_enabled() -> bool {
    #[cfg(feature = "devtools")]
    if let Some(case) = crate::runtime_flags::pairwise::current() {
        return case.p1;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_FUSED_RMS_PROLOGUE", true))
}

/// Fused u4 `down_proj` + residual of the resident dense tail (pairwise p2).
/// OFF outside the pairwise harness: no env, production default unchanged.
pub(crate) fn qmv_u4_residual_enabled() -> bool {
    #[cfg(feature = "devtools")]
    if let Some(case) = crate::runtime_flags::pairwise::current() {
        return case.p2;
    }
    false
}

pub(crate) fn dense_qmv_fast_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DENSE_QMV_FAST", true))
}

pub(crate) fn topk8_fast_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TOPK8_FAST", true))
}

pub(crate) fn linear_delta_dk128_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LINEAR_DELTA_DK128", true))
}

/// SSM captures of the row verification in journal mode: input state and
/// delta/k/decay journal instead of a full state per row, accepted state replayed at
/// rollback (bit-identical). `SARAGOSSA_RUST_LINEAR_CAPTURE_JOURNAL=1` (default OFF).
pub(crate) fn linear_capture_journal_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::runtime_flags::env_flag("SARAGOSSA_RUST_LINEAR_CAPTURE_JOURNAL", false)
    })
}

/// MTP verification: conv/norms/gates and rms-gate batched over the rows of the
/// draft (prefill kernels) instead of a per-row dispatch loop.
/// `SARAGOSSA_RUST_LINEAR_ROWS_BATCHED=0` restores the loop (A/B fallback).
/// Per-sequence delta with SSM captures in the row path (one dispatch
/// instead of `rows` deltas + copies). `SARAGOSSA_RUST_LINEAR_ROWS_SEQ_DELTA=0`: loop.
pub(crate) fn linear_rows_seq_delta_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::runtime_flags::env_flag("SARAGOSSA_RUST_LINEAR_ROWS_SEQ_DELTA", true)
    })
}

pub(crate) fn linear_rows_batched_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LINEAR_ROWS_BATCHED", true))
}

pub(crate) fn linear_rms_dv128_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LINEAR_RMS_DV128", true))
}

pub(crate) fn linear_conv_k4_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LINEAR_CONV_K4", true))
}

pub(crate) fn linear_norm_dk128_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LINEAR_NORM_DK128", true))
}

pub(crate) fn fused_gate_up_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_FUSED_GATE_UP", true))
}

/// Enables the gate+up+swiglu fusion of the **shared-expert** (slice 3).
pub(crate) fn fused_shared_gate_up_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_FUSED_SHARED_GATE_UP", true))
}

/// Only Flash-Next defaults to fusion. An explicit setting applies to every executor.
pub(crate) fn moe_shared_u8_enabled(flash_next: bool) -> bool {
    moe_shared_u8_override().unwrap_or(flash_next)
}

pub(crate) fn moe_shared_u8_override() -> Option<bool> {
    #[cfg(test)]
    if let Some(enabled) = MOE_SHARED_U8_OVERRIDE.with(Cell::get) {
        return Some(enabled);
    }
    static ENABLED: OnceLock<Option<bool>> = OnceLock::new();
    super::cached_flag("SARAGOSSA_RUST_MOE_SHARED_U8", &ENABLED)
}

#[cfg(test)]
thread_local! {
    static MOE_SHARED_U8_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Replay the same resident state with both paths without changing process flags.
#[cfg(test)]
pub(crate) fn with_moe_shared_u8<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            MOE_SHARED_U8_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(MOE_SHARED_U8_OVERRIDE.with(|cell| cell.replace(Some(enabled))));
    run()
}

pub(crate) fn moe_shared_route_overlap_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MOE_SHARED_ROUTE_OVERLAP", true))
}

/// Wide top-k (one thread per logit) beyond 256 experts; falls back to the
/// parallel kernel with `SARAGOSSA_RUST_TOPK_WIDE=0`. It takes precedence over
/// `SARAGOSSA_RUST_TOPK_PARALLEL=0`: same result, bit for bit, as the parallel kernel.
pub(crate) fn topk_wide_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TOPK_WIDE", true))
}

pub(crate) fn topk_parallel_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TOPK_PARALLEL", true))
}

pub(crate) fn scratch_resource_options() -> MTLResourceOptions {
    if private_scratch_enabled() {
        MTLResourceOptions::StorageModePrivate
    } else {
        MTLResourceOptions::StorageModeShared
    }
}

pub(crate) fn private_scratch_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = PRIVATE_SCRATCH_OVERRIDE.with(Cell::get) {
        return enabled;
    }
    static PRIVATE: OnceLock<bool> = OnceLock::new();
    *PRIVATE.get_or_init(|| env_flag("SARAGOSSA_RUST_PRIVATE_SCRATCH", false))
}

#[cfg(test)]
thread_local! {
    static PRIVATE_SCRATCH_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Isolates the storage mode of the test without changing the environment or its OnceLock.
#[cfg(test)]
pub(crate) fn with_private_scratch_override<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PRIVATE_SCRATCH_OVERRIDE.with(|value| value.set(self.0));
        }
    }
    let _restore = Restore(PRIVATE_SCRATCH_OVERRIDE.with(|value| value.replace(Some(enabled))));
    run()
}

/// Number of `xt`/`sum` preparations of the device qmv-T (default 1). Measurement only:
/// the preparation is idempotent, replaying it quantifies its cost with its barrier.
/// `SARAGOSSA_RUST_QMVT_PREP_REPEAT`, bounded to 1..=8.
pub(crate) fn qmvt_prep_repeat() -> usize {
    static REPEAT: OnceLock<usize> = OnceLock::new();
    *REPEAT.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_QMVT_PREP_REPEAT")
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(1)
            .clamp(1, 8)
    })
}
