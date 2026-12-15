//! Eligibility predicates of the Metal fast paths.

use super::*;

pub(super) fn ensure_biasless(linear: &Linear, label: &'static str) -> Result<()> {
    if linear.bias().is_some() {
        return Err(InferError::Config(format!(
            "Metal MoE does not support expert biases {label}"
        )));
    }
    Ok(())
}

pub(super) fn dense_vector<'a>(
    tensor: &'a Tensor,
    dim: usize,
    label: &'static str,
) -> Result<&'a [f32]> {
    match tensor.shape() {
        [n] if *n == dim => Ok(tensor.data()),
        [1, n] if *n == dim => Ok(tensor.data()),
        shape => Err(InferError::Dimension(format!(
            "{label} expected [{dim}] or [1,{dim}], got {shape:?}"
        ))),
    }
}

pub(super) fn linear_out_dim(weight: &LinearWeight) -> Result<usize> {
    match weight.shape() {
        [out_dim, _] => Ok(*out_dim),
        shape => Err(InferError::Dimension(format!(
            "Linear weight expected rank 2, got {shape:?}"
        ))),
    }
}

pub(super) fn linear_in_dim(weight: &LinearWeight) -> Result<usize> {
    match weight.shape() {
        [_, in_dim] => Ok(*in_dim),
        shape => Err(InferError::Dimension(format!(
            "Linear weight expected rank 2, got {shape:?}"
        ))),
    }
}

pub(super) fn expect_linear_shape(
    weight: &LinearWeight,
    expected_out: usize,
    expected_in: usize,
    label: &'static str,
) -> Result<()> {
    match weight.shape() {
        [out_dim, in_dim] if *out_dim == expected_out && *in_dim == expected_in => Ok(()),
        shape => Err(InferError::Dimension(format!(
            "{label}.weight expected [{expected_out},{expected_in}], got {shape:?}"
        ))),
    }
}

pub(super) fn expect_linear_in(
    weight: &LinearWeight,
    expected_in: usize,
    label: &'static str,
) -> Result<()> {
    match weight.shape() {
        [_, in_dim] if *in_dim == expected_in => Ok(()),
        shape => Err(InferError::Dimension(format!(
            "{label}.weight expected input {expected_in}, got {shape:?}"
        ))),
    }
}

pub(super) fn can_use_fast_affine_qmv(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    can_use_fast_affine_qmv_preferred(batch, in_dim, weight, false)
}

pub(super) fn can_use_fast_affine_qmv_preferred(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
    prefer_fast_affine: bool,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_fast_affine_qmv_buffers(
        batch,
        in_dim,
        out_dim,
        weight.group_size(),
        weight.bits(),
        prefer_fast_affine,
    ) && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

pub(super) fn can_use_fast_affine_qmv_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
    prefer_fast_affine: bool,
) -> bool {
    (fast_affine_qmv_enabled(out_dim) || prefer_fast_affine)
        && batch > 0
        && bits == FAST_QMV_BITS
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(512)
}

pub(super) fn can_use_fast_affine_qmv_u5(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_fast_affine_qmv_u5_buffers(batch, in_dim, out_dim, weight.group_size(), weight.bits())
        && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

pub(super) fn can_use_fast_affine_qmv_u6(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_fast_affine_qmv_u6_buffers(batch, in_dim, out_dim, weight.group_size(), weight.bits())
        && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

pub(super) fn can_use_fast_affine_qmv_u2(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_fast_affine_qmv_u2_buffers(batch, in_dim, out_dim, weight.group_size(), weight.bits())
        && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

pub(super) fn can_use_fast_affine_qmv_u3(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_fast_affine_qmv_u3_buffers(batch, in_dim, out_dim, weight.group_size(), weight.bits())
        && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

/// Eight-row u4 gs64 kernel (`affine_qmm8_fast_aligned_u4_gs64_f32`) for
/// widths 3 to `qmm_na_min_batch() - 1`: the weights of a block are read once
/// for eight rows instead of once per row (replicated qmv). **Opt-in**
/// (`SARAGOSSA_RUST_QMM8=1`), negative result measured on 2026-10-16
/// (`small_m_qmm_microbench`, M5 Max): equal to qmv within a few ULP but about
/// three times the cost of an M=1 qmv whatever the width (each thread
/// serializes eight rows of compute), while the replicated qmv is served by the
/// system cache; as a default it brought decode D2 (3 rows) from 50 down to 30 tok/s.
/// A profitable "skinny" kernel will go through the matrix units.
pub(super) fn can_use_fast_affine_qmm8_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    qmm8_enabled()
        && !row_exact_scope()
        && fast_affine_qmv_enabled(out_dim)
        && batch >= 3
        && batch < qmm_na_min_batch()
        && bits == FAST_QMV_BITS
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(512)
        && out_dim.is_multiple_of(8)
}

pub(super) fn can_use_fast_affine_qmm8(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_fast_affine_qmm8_buffers(batch, in_dim, out_dim, weight.group_size(), weight.bits())
        && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

/// "Skinny" u2/u3/u4 gs64 GEMM on matrix units (`gemm_nax_skinny_u4_x2`
/// and its u2/u3 variants in x2, `na_gemm.metal`) for widths from [`SkinnyPolicy::min_batch`] to
/// `qmm_na_min_batch() - 1` (wide speculative verification): the weights of a
/// tile are dequantized once for sixteen rows instead of one qmv per row.
/// Measured on 2026-10-16 (M5 Max, `small_m_qmm_microbench`): gate/up M=8 0.19 ms
/// against 0.30 in replicated qmv, lm_head 2.4 against 4.4; profitable from 5 rows
/// against the replicated qmv. In u4 the exact qmv-T beats it at 5-6 rows, so the u4
/// floor is 7 (see [`SkinnyPolicy::min_batch`]). The fused D2 default
/// (3 rows) is not concerned. Variants (`SARAGOSSA_RUST_QMM_SKINNY_KERNEL`,
/// see [`SkinnyKernel`]): `x2` by default (exact raw q × A hi+lo, two MMAs,
/// scale and bias per group in f32), `x3` (A and B split into bf16 hi+lo, three
/// MMAs) and `bf16` (a single MMA, gate/up 0.14 ms, lm_head 1.8, gap 5e-3). Against
/// an f64 reference (Qwen 27B shapes), x2 stays at 2-3e-6 of the scale and x3 at
/// 5-6e-6, including in the cancellation regime (`s·q + b ≈ 0`); identical greedy
/// outputs (DFlash and MTP+lookup, code and prose 4k prompts, 400 tokens, two
/// runs). Measured on 2026-10-31 (M5 Max, code 4k): 8-row verification from
/// 66-72 to 61-62 ms, 16-row from 94-96 to 89-90 ms.
/// `SARAGOSSA_RUST_QMM_SKINNY=0` restores the replicated qmv. Excluded in strict
/// greedy verification, where it is not exact.
pub(super) fn can_use_qmm_skinny_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    SkinnyPolicy::current().serves_skinny(
        batch,
        bits,
        qmm_na_min_batch,
        super::verify_strict_active(),
        row_exact_scope(),
    ) && fast_affine_qmv_enabled(out_dim)
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(512)
        && out_dim.is_multiple_of(32)
}

/// Maximum width served by qmv-T (instances `r3` to `r16` of
/// `kernels.metal`, `r16` as a device-only variant); beyond it, strict mode
/// excludes the skinny and NA GEMMs and keeps the replicated qmv, also exact.
pub(super) const QMVT_MAX_BATCH: usize = 16;

/// Exact u4 gs64 qmv-T (`affine_qmvt_*`): in strict greedy verification from 3
/// to [`QMVT_MAX_BATCH`] rows, and outside strict mode below the skinny threshold
/// ([`qmvt_small_enabled`]). It takes the place of the skinny,
/// qmm8 and replicated qmv; each row returns the bits of the single-row qmv.
/// Measured on 2026-11-05 (M5 Max, 27B shapes, R = 9): gate 0.251 ms, down
/// 0.284 ms, lm_head 3.9 ms, against 0.19 / 0.21 / 2.1 in skinny and 0.36 /
/// 0.38 / 5.7 in replicated qmv.
///
/// `prefer_fast_affine`: same rule as the single-row qmv (`FastQmvU4` under
/// `fast_affine_qmv_enabled(out_dim) || prefer_fast_affine`); when the single-row
/// leaves the fast qmv (`SARAGOSSA_RUST_QMV_FAST`), qmv-T does too.
pub(super) fn can_use_qmvt_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
    prefer_fast_affine: bool,
) -> bool {
    (3..=QMVT_MAX_BATCH).contains(&batch)
        && (fast_affine_qmv_enabled(out_dim) || prefer_fast_affine)
        && bits == FAST_QMV_BITS
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(512)
        && out_dim.is_multiple_of(32)
        && SkinnyPolicy::current().serves_qmvt_rows(batch, bits, super::verify_strict_active())
}

/// qmv-T outside strict mode for widths below the skinny (3-4 rows: the
/// MTP verification at depth 2): without it, these rows go through the
/// replicated qmv, which rereads the weight once per row. Same bits as the single-row qmv,
/// like the replicated qmv it replaces. Kill-switch `SARAGOSSA_RUST_QMVT_SMALL=0`.
pub(super) fn qmvt_small_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::runtime_flags::env_flag("SARAGOSSA_RUST_QMVT_SMALL", true))
}

/// u3/u5/u6 qmv in R rows (`affine_qmv_fast_rows_u*_gs64_f32_r*`) from 3 rows
/// served by the aligned qmv: MTP/DFlash verification (u5/u6 have no
/// skinny), strict mode and prefill fallbacks. Same bits as the single-row qmv.
/// Kill-switch `SARAGOSSA_RUST_QMV_ROWS=0` (replicated qmv).
pub(super) fn qmv_rows_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::runtime_flags::env_flag("SARAGOSSA_RUST_QMV_ROWS", true))
}

pub(super) fn can_use_qmvt(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
    prefer_fast_affine: bool,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_qmvt_buffers(
        batch,
        in_dim,
        out_dim,
        weight.group_size(),
        weight.bits(),
        prefer_fast_affine,
    ) && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

pub(super) fn can_use_qmm_skinny(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_qmm_skinny_buffers(batch, in_dim, out_dim, weight.group_size(), weight.bits())
        && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

pub(super) fn qmm_skinny_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::runtime_flags::env_flag("SARAGOSSA_RUST_QMM_SKINNY", true))
}

/// Variant of the u4 gs64 skinny GEMM (`na_gemm.metal`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SkinnyKernel {
    /// A single bf16 MMA: fast, but makes the trunk greedy diverge.
    Bf16,
    /// A and dequantized B split into hi+lo, three MMAs.
    X3,
    /// Exact raw q × A hi+lo, two MMAs, scale and bias per group in f32.
    X2,
}

/// Precise variant by default when neither the environment nor a scope sets it.
const SKINNY_PRECISE_DEFAULT: SkinnyKernel = SkinnyKernel::X2;

thread_local! {
    // Local override of the skinny variant (DFlash drafter in bf16: its outputs
    // are only proposals, verification guarantees parity; the trunk
    // keeps a precise variant because bf16 makes the greedy diverge).
    static SKINNY_OVERRIDE: Cell<Option<SkinnyKernel>> = const { Cell::new(None) };
}

/// RAII guard restoring the previous skinny kernel choice on scope exit.
#[cfg(any(feature = "devtools", test))]
pub(crate) struct SkinnyBf16ScopeGuard(Option<SkinnyKernel>);

#[cfg(any(feature = "devtools", test))]
impl Drop for SkinnyBf16ScopeGuard {
    fn drop(&mut self) {
        SKINNY_OVERRIDE.with(|slot| slot.set(self.0));
    }
}

/// Forces the bf16 skinny kernel (`enabled`) or the precise variant (`!enabled`:
/// `x2`/`x3` from `SARAGOSSA_RUST_QMM_SKINNY_KERNEL`, otherwise the default) for the
/// matmuls encoded on this thread while the guard lives.
#[cfg(any(feature = "devtools", test))]
pub(crate) fn install_qmm_skinny_bf16_scope(enabled: bool) -> SkinnyBf16ScopeGuard {
    let kernel = if enabled {
        SkinnyKernel::Bf16
    } else {
        precise_skinny_kernel()
    };
    install_qmm_skinny_kernel_scope(kernel)
}

/// Forces a skinny variant on this thread (cross-precision tests).
#[cfg(any(feature = "devtools", test))]
pub(super) fn install_qmm_skinny_kernel_scope(kernel: SkinnyKernel) -> SkinnyBf16ScopeGuard {
    SKINNY_OVERRIDE.with(|slot| SkinnyBf16ScopeGuard(slot.replace(Some(kernel))))
}

fn env_skinny_kernel() -> Option<SkinnyKernel> {
    static KERNEL: std::sync::OnceLock<Option<SkinnyKernel>> = std::sync::OnceLock::new();
    *KERNEL.get_or_init(|| {
        match crate::runtime_flags::env_var("SARAGOSSA_RUST_QMM_SKINNY_KERNEL")?.trim() {
            "bf16" => Some(SkinnyKernel::Bf16),
            "x3" => Some(SkinnyKernel::X3),
            "x2" => Some(SkinnyKernel::X2),
            _ => None,
        }
    })
}

#[cfg(any(feature = "devtools", test))]
fn precise_skinny_kernel() -> SkinnyKernel {
    SkinnyPolicy::current().precise_kernel()
}

pub(super) fn qmm_skinny_kernel() -> SkinnyKernel {
    SKINNY_OVERRIDE
        .with(Cell::get)
        .unwrap_or_else(|| SkinnyPolicy::current().kernel(None))
}

#[cfg(test)]
thread_local! {
    static QMM_SKINNY_MIN_BATCH_TEST_OVERRIDE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Forces the skinny threshold on this thread for the duration of `run` (oracles: same batch
/// in replicated qmv, compared in bits).
#[cfg(test)]
pub(crate) fn with_qmm_skinny_min_batch_override<R>(min: usize, run: impl FnOnce() -> R) -> R {
    /// Restores the previous setting, including on panic.
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            QMM_SKINNY_MIN_BATCH_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(QMM_SKINNY_MIN_BATCH_TEST_OVERRIDE.with(|cell| cell.replace(Some(min))));
    run()
}

/// First row count served by the skinny GEMM for `bits`-bit weights.
///
/// `SARAGOSSA_RUST_QMM_SKINNY_MIN_BATCH` overrides it for every width. The
/// default is 7 in u4 while the exact qmv-T serves the narrower batches
/// ([`qmvt_small_enabled`]), and 5 otherwise (u2/u3 have no qmv-T, and without
/// it 5-6 rows would fall back to the replicated qmv). Measured on 11 December
/// 2026 (M5 Max, worker, 256 greedy tokens, 3 ABBA blocks): moving u4 5-6 rows
/// to the qmv-T gives MTP depth 4 (5-row verify) +17.3 % decode on the 27B at
/// code/512 and +9.7 to +10.7 % on the other cells, +0.9 to +1.6 % on the
/// 35B-A3B, ids equal to AR. See `docs/perf/five-row-verify.md`.
#[cfg(test)]
pub(super) fn qmm_skinny_min_batch(bits: usize) -> usize {
    SkinnyPolicy::current().min_batch(bits)
}

/// `SARAGOSSA_RUST_QMM_SKINNY_MIN_BATCH`, or the test override; `None` keeps
/// the per-width default of [`SkinnyPolicy::min_batch`].
fn qmm_skinny_min_batch_override() -> Option<usize> {
    #[cfg(test)]
    if let Some(min) = QMM_SKINNY_MIN_BATCH_TEST_OVERRIDE.with(Cell::get) {
        return Some(min);
    }
    static MIN: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_QMM_SKINNY_MIN_BATCH")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|min| *min >= 2)
    })
}

/// DFlash drafter on the bf16 skinny kernel, default on: its rows are only
/// proposals and the verify keeps a precise variant. Kill switch
/// `SARAGOSSA_RUST_DFLASH_SKINNY_BF16=0`. Part of the skinny settings, kept
/// out of [`SkinnyPolicy`] because only the devtools drafter reads it.
#[cfg(feature = "devtools")]
pub(crate) fn dflash_skinny_bf16() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| crate::runtime_flags::env_flag("SARAGOSSA_RUST_DFLASH_SKINNY_BF16", true))
}

/// Single resolver of the skinny GEMM settings, frozen at first use.
///
/// It owns every routing rule of the skinny GEMM and of the qmv-T below it:
/// the kill switch (`SARAGOSSA_RUST_QMM_SKINNY`), the per-width floor
/// (`SARAGOSSA_RUST_QMM_SKINNY_MIN_BATCH`, else 7 in u4 while the qmv-T serves
/// the narrower batches and 5 otherwise), the kernel variant
/// (`SARAGOSSA_RUST_QMM_SKINNY_KERNEL`, a thread scope wins) and the vetoes of the
/// strict verify (`SARAGOSSA_RUST_VERIFY_STRICT`) and of a row-exact scope,
/// which the callers pass in because they are per-thread state. The shape
/// checks stay with the callers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SkinnyPolicy {
    /// `SARAGOSSA_RUST_QMM_SKINNY`.
    pub(super) enabled: bool,
    /// Explicit floor for every width, `None` for the per-width default.
    pub(super) min_batch: Option<usize>,
    /// `SARAGOSSA_RUST_QMVT_SMALL`: the qmv-T serves u4 batches under the floor.
    pub(super) qmvt_small: bool,
    /// `SARAGOSSA_RUST_QMM_SKINNY_KERNEL`.
    pub(super) kernel: Option<SkinnyKernel>,
}

impl SkinnyPolicy {
    /// Policy of this process (and of the test overrides of this thread).
    pub(super) fn current() -> Self {
        Self {
            enabled: qmm_skinny_enabled(),
            min_batch: qmm_skinny_min_batch_override(),
            qmvt_small: qmvt_small_enabled(),
            kernel: env_skinny_kernel(),
        }
    }

    /// First row count served by the skinny GEMM for `bits`-bit weights.
    pub(super) fn min_batch(&self, bits: usize) -> usize {
        self.min_batch
            .unwrap_or(if bits == FAST_QMV_BITS && self.qmvt_small {
                7
            } else {
                5
            })
    }

    /// Row and flag part of the skinny eligibility. `na_min` gives the first
    /// batch served by the NA GEMM; it is only called when the earlier checks
    /// pass, so its flag is frozen no earlier than before.
    pub(super) fn serves_skinny(
        &self,
        batch: usize,
        bits: usize,
        na_min: impl FnOnce() -> usize,
        strict: bool,
        row_exact: bool,
    ) -> bool {
        self.enabled
            && !strict
            && !row_exact
            && batch >= self.min_batch(bits)
            && batch < na_min()
            && matches!(bits, 2..=FAST_QMV_BITS)
    }

    /// Flag part of the qmv-T eligibility: always in strict verify, otherwise
    /// under the skinny floor when the small qmv-T is on.
    pub(super) fn serves_qmvt_rows(&self, batch: usize, bits: usize, strict: bool) -> bool {
        strict || (self.qmvt_small && batch < self.min_batch(bits))
    }

    /// Kernel variant: a thread scope wins, then the environment, then x2.
    pub(super) fn kernel(&self, scope: Option<SkinnyKernel>) -> SkinnyKernel {
        scope.or(self.kernel).unwrap_or(SKINNY_PRECISE_DEFAULT)
    }

    /// Precise variant for the trunk: `x2`/`x3` from the environment, else x2.
    #[cfg(any(feature = "devtools", test))]
    pub(super) fn precise_kernel(&self) -> SkinnyKernel {
        match self.kernel {
            Some(kernel @ (SkinnyKernel::X2 | SkinnyKernel::X3)) => kernel,
            _ => SKINNY_PRECISE_DEFAULT,
        }
    }
}

pub(super) fn qmm8_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::runtime_flags::env_flag("SARAGOSSA_RUST_QMM8", false))
}

pub(super) fn can_use_fast_affine_qmm2(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_fast_affine_qmm2_buffers(batch, in_dim, out_dim, weight.group_size(), weight.bits())
        && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

pub(super) fn can_use_fast_affine_qmm2_u3(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_fast_affine_qmm2_u3_buffers(batch, in_dim, out_dim, weight.group_size(), weight.bits())
        && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

pub(super) fn can_use_fast_affine_qmv_u8(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_fast_affine_qmv_u8_buffers(batch, in_dim, out_dim, weight.group_size(), weight.bits())
        && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

/// Checks the eligibility of a u8 gs64 weight for the 64-aligned qmv.
pub(super) fn can_use_fast_affine_qmv_u8_align64(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_fast_affine_qmv_u8_align64_buffers(
        batch,
        in_dim,
        out_dim,
        weight.group_size(),
        weight.bits(),
    ) && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

/// Checks the eligibility of a u4 gs64 weight for the 64-aligned qmv.
pub(super) fn can_use_fast_affine_qmv_u4_align64(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_fast_affine_qmv_u4_align64_buffers(
        batch,
        in_dim,
        out_dim,
        weight.group_size(),
        weight.bits(),
    ) && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

/// Predicate of the tiled NA GEMM with fused dequantization: bf16 A, u8 B staged in
/// bf16 threadgroup memory per BM=BN=BK=64 tile. Opt-in, because the gain depends on weight
/// traffic and the results follow the tiled accumulation order.
pub(super) fn can_use_qmm_na_fused_tiled_u8_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    qmm_na_fused_tiled_enabled()
        && batch >= qmm_na_min_batch()
        && out_dim.is_multiple_of(64)
        && bits == 8
        && matches!(group_size, FAST_QMV_GROUP_SIZE | QMM_NA_GS128_GROUP_SIZE)
        && in_dim.is_multiple_of(512)
}

pub(super) fn can_use_qmm_na_fused_tiled_u8(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_qmm_na_fused_tiled_u8_buffers(
        batch,
        in_dim,
        out_dim,
        weight.group_size(),
        weight.bits(),
    ) && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

/// Default floor of `in_dim` and `out_dim` for the u4 gs64 NA GEMM.
pub(super) const QMM_NA_U4_DEFAULT_MIN_DIM: usize = 2048;

/// Lowered floor for flint. The shapes between this floor and the default
/// go through bf16×3, more precise than the bf16 GEMM that serves beyond.
pub(super) const QMM_NA_U4_FLINT_MIN_DIM: usize = 512;

/// 4-bit gs64 variant of the tiled NA GEMM. The path stays bounded to large
/// dense projections (`min_dim` = [`QMM_NA_U4_DEFAULT_MIN_DIM`]): the small
/// Qwen shared-expert projections diverge in the greedy oracle with
/// bf16 tensor-core accumulation; they keep the f32 qmv, except on
/// Qwen MoE where bf16×4 serves them (corpus KL within noise). The floor is carried
/// by the executor because flint shares these shapes with Qwen: only
/// the model identity, validated by its own oracles, can lower it.
pub(super) fn can_use_qmm_na_fused_tiled_u4_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
    min_dim: usize,
) -> bool {
    qmm_na_fused_tiled_enabled()
        && qmm_na_fused_tiled_u4_enabled()
        && batch >= qmm_na_min_batch()
        && out_dim.is_multiple_of(64)
        && out_dim >= min_dim
        && in_dim >= min_dim
        && bits == 4
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(512)
}

/// Tiled u3/u5/u6 gs64 NA GEMM (`gemm_nax_coop_qb_tiled_u{3,5,6}`): same
/// shapes and same floor as the default u4, at both selectors. Below the
/// floor, the f32 qmv (in rows from 3) is still served. The resident u5/u6 prefill,
/// without bf16 dequantization, otherwise went through the qmv at M = 1024.
pub(super) fn can_use_qmm_na_fused_tiled_ub_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    qmm_na_fused_tiled_enabled()
        && batch >= qmm_na_min_batch()
        && out_dim.is_multiple_of(64)
        && in_dim.min(out_dim) >= QMM_NA_U4_DEFAULT_MIN_DIM
        // NOTE: u5/u6 keep the `QmmNaDequant` controls (docs/perf/qmv-u56.md):
        // bf16 prefill scope (TTS: default qmv), `SARAGOSSA_RUST_QMM_NA=0`
        // and priority of the `SARAGOSSA_RUST_QMM_U6=1` opt-in.
        && (bits == 3
            || (matches!(bits, 5 | 6)
                && crate::runtime_flags::qmm_na_dequant_allowed()
                && qmm_na_enabled()
                && !(bits == 6 && qmm_u6_enabled())))
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(512)
}

pub(super) fn can_use_qmm_na_fused_tiled_ub(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_qmm_na_fused_tiled_ub_buffers(
        batch,
        in_dim,
        out_dim,
        weight.group_size(),
        weight.bits(),
    ) && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

pub(super) fn can_use_qmm_na_fused_tiled_u4(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
    min_dim: usize,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_qmm_na_fused_tiled_u4_buffers(
        batch,
        in_dim,
        out_dim,
        weight.group_size(),
        weight.bits(),
        min_dim,
    ) && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

/// Checks the eligibility of the NA u4 GEMM for K aligned to 64 outside the Qwen path.
pub(super) fn can_use_qmm_na_fused_tiled_u4_align64_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    qmm_na_fused_tiled_enabled()
        && qmm_na_fused_tiled_u4_enabled()
        && batch >= qmm_na_min_batch()
        && out_dim.is_multiple_of(64)
        && out_dim >= 2048
        && in_dim >= 2048
        && bits == 4
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(64)
        && !in_dim.is_multiple_of(512)
}

/// Checks the owned eligibility of the 64-aligned NA u4 GEMM.
pub(super) fn can_use_qmm_na_fused_tiled_u4_align64(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_qmm_na_fused_tiled_u4_align64_buffers(
        batch,
        in_dim,
        out_dim,
        weight.group_size(),
        weight.bits(),
    ) && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

/// Predicate of the prefill GEMM on Neural Accelerators (bf16 matmul2d): transposed
/// u5/u6/u8→bf16 dequantization of the weight + bf16 activations + tensor cores. Large `batch`
/// (prefill). Enabled by default (`SARAGOSSA_RUST_QMM_NA`); the caller ALSO checks that the NA is
/// available (`na_gemm_bf16.is_some()`, macOS>=26). bf16 => not bit-identical.
pub(super) fn can_use_qmm_na_dequant(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    crate::runtime_flags::qmm_na_dequant_allowed()
        && qmm_na_enabled()
        && batch >= qmm_na_min_batch()
        && qmm_na_dequant_fits(
            in_dim,
            out_dim,
            crate::runtime_flags::qmm_na_dequant_max_bytes(),
        )
        && matches!(weight.bits(), 5 | 6 | 8)
        && !(weight.bits() == 6 && qmm_u6_enabled())
        && weight.group_size() == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(512)
        && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

/// Predicate of the dense gs128 fused NA GEMM: u8 dequantization directly in the kernel.
/// The kernel masks the M tail; N stays 32-aligned to avoid stores outside the weight.
pub(super) fn can_use_qmm_na_u8_gs128_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    qmm_na_gs128_enabled()
        && batch >= qmm_na_min_batch()
        && out_dim.is_multiple_of(32)
        && bits == 8
        && group_size == QMM_NA_GS128_GROUP_SIZE
        && in_dim.is_multiple_of(512)
}

pub(super) fn can_use_qmm_na_u8_gs128(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_qmm_na_u8_gs128_buffers(batch, in_dim, out_dim, weight.group_size(), weight.bits())
        && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

pub(super) fn can_use_fast_affine_qmv_one_u8(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_fast_affine_qmv_one_u8_buffers(
        batch,
        in_dim,
        out_dim,
        weight.group_size(),
        weight.bits(),
    ) && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

pub(super) fn can_use_fast_affine_qmm2_u8(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    can_use_fast_affine_qmm2_u8_buffers(batch, in_dim, out_dim, weight.group_size(), weight.bits())
        && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

pub(super) fn can_use_fast_affine_qmm2_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    fast_affine_qmv_enabled(out_dim)
        && batch == 2
        && bits == FAST_QMV_BITS
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(512)
        && out_dim.is_multiple_of(8)
}

/// Predicate of the u3 gs64 qmm2: same LSB-first MLX layout as the u3 qmv.
pub(super) fn can_use_fast_affine_qmm2_u3_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    batch == 2 && can_use_fast_affine_qmv_u3_buffers(batch, in_dim, out_dim, group_size, bits)
}

/// The MLX u5 stream crosses u32 words; gs64 guarantees ten words per group.
pub(super) fn can_use_fast_affine_qmv_u5_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    qmv_u5_enabled()
        && fast_affine_qmv_enabled(out_dim)
        && batch > 0
        && in_dim > 0
        && bits == FAST_QMV_U5_BITS
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(FAST_QMV_GROUP_SIZE)
}

/// Predicate of the 6-bit gs64 qmv for the TTS talker: same buffer contract as
/// the fast u4/u8 qmv, but 6-bit unpacking identical to the generic kernel.
pub(super) fn can_use_fast_affine_qmv_u6_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    qmv_u6_enabled()
        && fast_affine_qmv_enabled(out_dim)
        && batch > 0
        && bits == FAST_QMV_U6_BITS
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(FAST_QMV_GROUP_SIZE)
}

/// Checks the eligibility of the u2 gs64 qmv for the MLX packing of 16 values per `u32`.
pub(super) fn can_use_fast_affine_qmv_u2_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    fast_affine_qmv_enabled(out_dim)
        && batch > 0
        && bits == FAST_QMV_U2_BITS
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(256)
        && out_dim.is_multiple_of(8)
}

/// Checks the eligibility of the u3 gs64 qmv for the MLX layout of 8 values over 3 bytes.
pub(super) fn can_use_fast_affine_qmv_u3_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    fast_affine_qmv_enabled(out_dim)
        && batch > 0
        && bits == FAST_QMV_U3_BITS
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(256)
        && out_dim.is_multiple_of(8)
}

/// Predicate of the aligned 8-bit qmv: same geometry as the fast 4-bit qmv,
/// but oQ/DWQ weights in u8.
pub(super) fn can_use_fast_affine_qmv_u8_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    fast_affine_qmv_enabled(out_dim)
        && batch > 0
        && bits == 8
        && matches!(group_size, FAST_QMV_GROUP_SIZE | 128)
        && in_dim.is_multiple_of(512)
        && out_dim.is_multiple_of(8)
}

/// Checks the u8 gs64 qmv reserved for 64-aligned but not 512-aligned inputs.
pub(super) fn can_use_fast_affine_qmv_u8_align64_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    fast_affine_qmv_enabled(out_dim)
        && batch > 0
        && bits == 8
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(FAST_QMV_GROUP_SIZE)
        && !in_dim.is_multiple_of(512)
        && out_dim.is_multiple_of(8)
}

/// Checks the u4 gs64 qmv reserved for 64-aligned but not 512-aligned inputs.
pub(super) fn can_use_fast_affine_qmv_u4_align64_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    fast_affine_qmv_enabled(out_dim)
        && batch > 0
        && bits == FAST_QMV_BITS
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(FAST_QMV_GROUP_SIZE)
        && !in_dim.is_multiple_of(512)
        && out_dim.is_multiple_of(8)
}

/// Predicate of the 8-bit gs64 scalar qmv: targets the oQ `shared_expert_gate`
/// (out_dim=1), enabled by default after A/B and disableable by env.
pub(super) fn can_use_fast_affine_qmv_one_u8_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    qmv_one_u8_enabled()
        && batch > 0
        && out_dim == 1
        && bits == 8
        && group_size == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(512)
}

/// Predicate of the 8-bit qmm2 (light-batch duo on DWQ weights): same gates as the
/// aligned u8 qmv, at batch == 2.
pub(super) fn can_use_fast_affine_qmm2_u8_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    batch == 2 && can_use_fast_affine_qmv_u8_buffers(batch, in_dim, out_dim, group_size, bits)
}

pub(super) fn can_use_fast_affine_argmax_qmv(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    fast_argmax_qmv_enabled()
        && batch == 1
        && weight.bits() == FAST_QMV_BITS
        && weight.group_size() == FAST_QMV_GROUP_SIZE
        && in_dim.is_multiple_of(512)
        && matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
}

pub(super) fn fast_affine_qmv_out_dim(weight: &AffineQuantizedTensor) -> Option<usize> {
    match weight.shape() {
        [out_dim, _] => Some(*out_dim),
        _ => None,
    }
}

pub(super) fn can_use_dense_qmv_fast(batch: usize, in_dim: usize, out_dim: usize) -> bool {
    dense_qmv_fast_enabled() && batch > 0 && in_dim.is_multiple_of(512) && out_dim.is_multiple_of(8)
}

pub(super) fn can_use_fast_gather_qmv(lhs_rows: usize, weight: &StackedAffineBuffers) -> bool {
    fast_gather_qmv_enabled(weight)
        && lhs_rows > 0
        // u3: 256 = half a block (8 values × 32 lanes). The full kernel requires
        // in_dim % 512 (dispatch), the tail absorbs a remainder of exactly 256
        // -> %256 guarantees remainder ∈ {0, 256}, no orphan geometry.
        && ((weight.bits == FAST_QMV_U3_BITS
            && weight.group_size == FAST_QMV_GROUP_SIZE
            && weight.in_dim.is_multiple_of(256))
            || (weight.bits == FAST_QMV_BITS
                && weight.group_size == FAST_QMV_GROUP_SIZE
                && weight.in_dim.is_multiple_of(weight.group_size))
            || (weight.bits == 8
                && matches!(weight.group_size, FAST_QMV_GROUP_SIZE | 128)
                && weight.in_dim.is_multiple_of(512)
                && weight.out_dim.is_multiple_of(8)))
}

pub(super) fn valid_gather_lhs_rows(lhs_rows: usize, topk: usize) -> bool {
    lhs_rows > 0 && (lhs_rows == 1 || lhs_rows == topk || topk.is_multiple_of(lhs_rows))
}

impl MetalExecutor {
    pub(super) fn can_use_fast_gather_pair_qmv(
        &self,
        lhs_rows: usize,
        gate: &StackedAffineBuffers,
        up: &StackedAffineBuffers,
    ) -> bool {
        fused_gate_up_enabled()
            && (gate.bits != 8 || self.kernel_profile.fused_gate_up_u8)
            && can_use_fast_gather_qmv(lhs_rows, gate)
            && can_use_fast_gather_qmv(lhs_rows, up)
            && gate.experts == up.experts
            && gate.out_dim == up.out_dim
            && gate.in_dim == up.in_dim
            && gate.packed_cols == up.packed_cols
            && gate.group_size == up.group_size
            && gate.bits == up.bits
            && gate.groups == up.groups
    }

    pub(super) fn can_fuse_shared_gate_up_weights(&self, gate: &Linear, up: &Linear) -> bool {
        if !fused_shared_gate_up_enabled() {
            return false;
        }
        match (gate.weight(), up.weight()) {
            (LinearWeight::AffineQuantized(gate), LinearWeight::AffineQuantized(up))
                if gate.bits() == 8 || up.bits() == 8 =>
            {
                self.kernel_profile.fused_shared_gate_up_u8
            }
            _ => true,
        }
    }

    pub(super) fn can_fuse_shared_gate_up_buffers(
        &self,
        gate: &MetalLinearWeightBuffers,
        up: &MetalLinearWeightBuffers,
    ) -> bool {
        if !fused_shared_gate_up_enabled() {
            return false;
        }
        match (gate, up) {
            (
                MetalLinearWeightBuffers::AffineQuantized {
                    bits: gate_bits, ..
                },
                MetalLinearWeightBuffers::AffineQuantized { bits: up_bits, .. },
            ) if *gate_bits == 8 || *up_bits == 8 => self.kernel_profile.fused_shared_gate_up_u8,
            _ => true,
        }
    }
}

thread_local! {
    // Row-exact matmul scope (see `with_row_exact_matmuls`).
    static ROW_EXACT: Cell<bool> = const { Cell::new(false) };
    // Permission is explicit; ordinary decode outside ROW_EXACT is not FAST.
    static FAST_PREFILL: Cell<bool> = const { Cell::new(false) };
}

/// Runs `encode` with the affine matmul kernels that change a row's bits with
/// the batch kept out of the selection on this thread: the quantized NA GEMMs
/// (bf16 operands, from [`qmm_na_min_batch`] rows), skinny, qmm8 and the
/// batched u6 qmm. With the default kernels the remaining ones give each row
/// the bits of the one-row kernel; not covered: the dense bf16 GEMM
/// (`DenseBf16` weights) and the opt-in `SARAGOSSA_RUST_QMV_U8_DOT4` one-row
/// kernel, whose sum order differs from the two-row qmm2.
/// The Flash-Next row prefill runs in it to match the replay at any chunk size;
/// the exact NA GEMM (`b`, gated by K2) is its default inside the scope, and
/// `SARAGOSSA_RUST_NA_EXACT=off` restores the bit identity with the replay
/// when dense Steel is also disabled (`SARAGOSSA_QWEN4_QSA_DENSE_STEEL=0`).
pub(crate) fn with_row_exact_matmuls<R>(encode: impl FnOnce() -> R) -> R {
    with_row_exact_scope(true, encode)
}

/// Temporarily use ordinary matmul selection for opt-in prefill projections.
pub(crate) fn with_fast_matmuls<R>(enabled: bool, encode: impl FnOnce() -> R) -> R {
    if enabled {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                FAST_PREFILL.with(|on| on.set(self.0));
            }
        }
        let _restore = Restore(FAST_PREFILL.with(|on| on.replace(true)));
        with_row_exact_scope(false, encode)
    } else {
        encode()
    }
}

/// Only projections explicitly encoded inside target FAST prefill opt in.
pub(super) fn fast_prefill_matmuls_active() -> bool {
    FAST_PREFILL.with(Cell::get) && !row_exact_scope()
}

fn with_row_exact_scope<R>(exact: bool, encode: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ROW_EXACT.with(|on| on.set(self.0));
        }
    }
    let _restore = Restore(ROW_EXACT.with(|on| on.replace(exact)));
    encode()
}

/// True while row-exact matmul selection is active on this thread.
pub(crate) fn row_exact_scope() -> bool {
    ROW_EXACT.with(Cell::get)
}

/// Minimum width (rows) to route a quantized matmul to the tensor-core NA GEMM
/// rather than the replicated qmv. Override: `SARAGOSSA_RUST_QMM_NA_MIN_BATCH`.
///
/// MEASUREMENT (`small_m_qmm_microbench`, M5 Max, 27B u4 gs64 shapes, 2026-10-16): the
/// NA GEMM costs a constant time (gate/up 1.25 ms, down 2.0, qkv 0.77, o_proj 0.74)
/// that the replicated qmv only exceeds from 32 rows on gate/up and qkv, 48 on
/// down and o_proj; only lm_head (636 MB) prefers the NA from 16. At 16 rows, the old
/// threshold cost 2.6 ms more per layer on the MLP (M=16 verification: 366 ms).
pub(super) fn qmm_na_min_batch() -> usize {
    // A row-exact scope wins over SARAGOSSA_RUST_QMM_NA_MIN_BATCH.
    if row_exact_scope() {
        return usize::MAX;
    }
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_QMM_NA_MIN_BATCH")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|min| *min >= 2)
            .unwrap_or(32)
    })
}

/// Bounds the bf16 scratch without allocating the weight or letting N*K*2 overflow.
pub(super) fn qmm_na_dequant_fits(in_dim: usize, out_dim: usize, cap: usize) -> bool {
    in_dim > 0
        && out_dim > 0
        && in_dim
            .checked_mul(out_dim)
            .and_then(|cells| cells.checked_mul(std::mem::size_of::<u16>()))
            .is_some_and(|bytes| bytes <= cap)
}

#[test]
fn qmm_na_dequant_budget_bounds_and_overflow() {
    let cap = 512 * 1024 * 1024;
    assert!(qmm_na_dequant_fits(16384, 16384, cap));
    assert!(!qmm_na_dequant_fits(16384, 16385, cap));
    assert!(!qmm_na_dequant_fits(5120, 248320, cap));
    assert!(!qmm_na_dequant_fits(usize::MAX, 2, usize::MAX));
    assert!(!qmm_na_dequant_fits(usize::MAX / 2 + 1, 1, usize::MAX));
    assert!(!qmm_na_dequant_fits(0, 1, cap));
    assert!(!qmm_na_dequant_fits(1, 0, cap));
    assert!(!qmm_na_dequant_fits(1, 1, 0));
}

#[test]
fn row_exact_scope_drops_batch_dependent_kernels_and_restores() {
    // u4 gs64 shapes at 8 rows: skinny is eligible there by default outside the
    // scope (qmm8 only when opted in); inside, neither may be picked.
    let skinny = || can_use_qmm_skinny_buffers(8, 2048, 4096, FAST_QMV_GROUP_SIZE, FAST_QMV_BITS);
    let qmm8 =
        || can_use_fast_affine_qmm8_buffers(8, 2048, 4096, FAST_QMV_GROUP_SIZE, FAST_QMV_BITS);
    let outside = (qmm_na_min_batch(), skinny());
    with_row_exact_matmuls(|| {
        assert_eq!(qmm_na_min_batch(), usize::MAX);
        assert!(!skinny());
        assert!(!qmm8());
        assert!(!can_use_qmm_na_fused_tiled_u8_buffers(
            256, 2048, 4096, 64, 8
        ));
        with_row_exact_matmuls(|| assert!(row_exact_scope()));
        assert!(
            row_exact_scope(),
            "invariant: nesting keeps the outer scope"
        );
        assert_eq!(
            super::matmul_select::select_u6_matmul_kernel(256, true),
            super::matmul_select::AffineMatmulKernel::FastQmvU6
        );
    });
    assert!(!row_exact_scope());
    assert_eq!((qmm_na_min_batch(), skinny()), outside);
    // Restored on unwind too.
    let unwound = std::panic::catch_unwind(|| with_row_exact_matmuls(|| panic!("unwind")));
    assert!(unwound.is_err());
    assert!(!row_exact_scope());
}

#[test]
fn fast_matmul_scope_restores_row_exact_on_return_and_unwind() {
    assert!(!fast_prefill_matmuls_active());
    with_row_exact_matmuls(|| {
        with_fast_matmuls(false, || {
            assert!(row_exact_scope());
            assert!(!fast_prefill_matmuls_active());
        });
        with_fast_matmuls(true, || {
            assert!(!row_exact_scope());
            assert!(fast_prefill_matmuls_active());
            with_row_exact_matmuls(|| {
                assert!(row_exact_scope());
                assert!(!fast_prefill_matmuls_active());
            });
            assert!(!row_exact_scope());
            assert!(fast_prefill_matmuls_active());
        });
        assert!(row_exact_scope());
        assert!(!fast_prefill_matmuls_active());
        let unwound = std::panic::catch_unwind(|| with_fast_matmuls(true, || panic!("unwind")));
        assert!(unwound.is_err());
        assert!(row_exact_scope());
        assert!(!fast_prefill_matmuls_active());
    });
    assert!(!row_exact_scope());
    assert!(!fast_prefill_matmuls_active());
}

/// The policy is a pure refactor: over every width, batch and flag combination
/// it routes exactly like the expressions it replaced (transcribed below).
#[test]
fn skinny_policy_matches_the_previous_routing() {
    use SkinnyKernel::{Bf16, X2, X3};
    let old_min = |bits: usize, env: Option<usize>, qmvt_small: bool| {
        env.unwrap_or(if bits == FAST_QMV_BITS && qmvt_small {
            7
        } else {
            5
        })
    };
    let kernels = [None, Some(Bf16), Some(X3), Some(X2)];
    for bits in [1, 2, 3, 4, 5, 6, 8] {
        for min_batch in [
            None,
            Some(2),
            Some(3),
            Some(5),
            Some(7),
            Some(9),
            Some(usize::MAX),
        ] {
            for enabled in [false, true] {
                for qmvt_small in [false, true] {
                    let policy = SkinnyPolicy {
                        enabled,
                        min_batch,
                        qmvt_small,
                        kernel: None,
                    };
                    let min = old_min(bits, min_batch, qmvt_small);
                    assert_eq!(policy.min_batch(bits), min);
                    for batch in 0..=40 {
                        for strict in [false, true] {
                            assert_eq!(
                                policy.serves_qmvt_rows(batch, bits, strict),
                                strict || (qmvt_small && batch < min),
                            );
                            for row_exact in [false, true] {
                                for na_min in [16, 32, usize::MAX] {
                                    let old = enabled
                                        && !strict
                                        && !row_exact
                                        && batch >= min
                                        && batch < na_min
                                        && matches!(bits, 2..=FAST_QMV_BITS);
                                    assert_eq!(
                                        policy.serves_skinny(
                                            batch,
                                            bits,
                                            || na_min,
                                            strict,
                                            row_exact
                                        ),
                                        old,
                                        "bits={bits} batch={batch} min={min_batch:?} \
                                         enabled={enabled} qmvt_small={qmvt_small} \
                                         strict={strict} row_exact={row_exact} na_min={na_min}",
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for env in kernels {
        let policy = SkinnyPolicy {
            enabled: true,
            min_batch: None,
            qmvt_small: true,
            kernel: env,
        };
        for scope in kernels {
            assert_eq!(policy.kernel(scope), scope.or(env).unwrap_or(X2));
        }
        let precise = match env {
            Some(kernel @ (X2 | X3)) => kernel,
            _ => X2,
        };
        assert_eq!(policy.precise_kernel(), precise);
    }
}

/// The test floor override still wins for every width, like the env one.
#[test]
fn skinny_floor_override_wins_for_every_width() {
    with_qmm_skinny_min_batch_override(9, || {
        for bits in [2, 3, 4] {
            assert_eq!(qmm_skinny_min_batch(bits), 9);
        }
    });
}
