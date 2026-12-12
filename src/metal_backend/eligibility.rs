//! Prédicats d'éligibilité des chemins rapides Metal.

use super::*;

pub(super) fn ensure_biasless(linear: &Linear, label: &'static str) -> Result<()> {
    if linear.bias().is_some() {
        return Err(InferError::Config(format!(
            "MoE Metal ne supporte pas les biais expert {label}"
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
            "{label} attendu [{dim}] ou [1,{dim}], reçu {shape:?}"
        ))),
    }
}

pub(super) fn linear_out_dim(weight: &LinearWeight) -> Result<usize> {
    match weight.shape() {
        [out_dim, _] => Ok(*out_dim),
        shape => Err(InferError::Dimension(format!(
            "poids Linear attendu rang 2, reçu {shape:?}"
        ))),
    }
}

pub(super) fn linear_in_dim(weight: &LinearWeight) -> Result<usize> {
    match weight.shape() {
        [_, in_dim] => Ok(*in_dim),
        shape => Err(InferError::Dimension(format!(
            "poids Linear attendu rang 2, reçu {shape:?}"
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
            "{label}.weight attendu [{expected_out},{expected_in}], reçu {shape:?}"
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
            "{label}.weight entrée attendue {expected_in}, reçu {shape:?}"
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

/// Kernel u4 gs64 à huit lignes (`affine_qmm8_fast_aligned_u4_gs64_f32`) pour les
/// largeurs 3 à `qmm_na_min_batch() - 1` : les poids d'un bloc sont lus une fois
/// pour huit lignes au lieu d'une fois par ligne (qmv répliqué). **Opt-in**
/// (`SARAGOSSA_RUST_QMM8=1`), résultat négatif mesuré le 2026-10-16
/// (`small_m_qmm_microbench`, M5 Max) : égal au qmv à quelques ULP mais environ
/// trois fois le coût d'un qmv M=1 quelle que soit la largeur (chaque thread
/// sérialise huit lignes de calcul), alors que le qmv répliqué est servi par le
/// cache système ; en défaut il ramenait le decode D2 (3 lignes) de 50 à 30 tok/s.
/// Un kernel « skinny » rentable passera par les unités matricielles.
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

/// GEMM « skinny » u2/u3/u4 gs64 sur unités matricielles (`gemm_nax_skinny_u4_x2`
/// et ses variantes u2/u3 en x2, `na_gemm.metal`) pour les largeurs de [`SkinnyPolicy::min_batch`] à
/// `qmm_na_min_batch() - 1` (vérification spéculative large) : les poids d'une
/// tuile sont dé-quantifiés une fois pour seize lignes au lieu d'un qmv par ligne.
/// Mesuré le 2026-10-16 (M5 Max, `small_m_qmm_microbench`) : gate/up M=8 0,19 ms
/// contre 0,30 en qmv répliqué, lm_head 2,4 contre 4,4 ; rentable dès 5 lignes
/// contre le qmv répliqué. In u4 the exact qmv-T beats it at 5-6 rows, so the u4
/// floor is 7 (see [`SkinnyPolicy::min_batch`]). Le défaut D2 fusionné
/// (3 lignes) n'est pas concerné. Variantes (`SARAGOSSA_RUST_QMM_SKINNY_KERNEL`,
/// voir [`SkinnyKernel`]) : `x2` par défaut (q brut exact × A hi+lo, deux MMA,
/// échelle et biais par groupe en f32), `x3` (A et B scindés en bf16 hi+lo, trois
/// MMA) et `bf16` (un seul MMA, gate/up 0,14 ms, lm_head 1,8, écart 5e-3). Contre
/// une référence f64 (formes du Qwen 27B), x2 reste à 2-3e-6 de l'échelle et x3 à
/// 5-6e-6, y compris en régime d'annulation (`s·q + b ≈ 0`) ; sorties greedy
/// identiques (DFlash et MTP+lookup, prompts code et prose 4k, 400 tokens, deux
/// essais). Mesuré le 2026-10-31 (M5 Max, code 4k) : vérification à 8 lignes de
/// 66-72 à 61-62 ms, à 16 lignes de 94-96 à 89-90 ms.
/// `SARAGOSSA_RUST_QMM_SKINNY=0` rétablit le qmv répliqué. Exclu en vérification
/// greedy stricte, où il n'est pas exact.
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

/// Largeur maximale servie par le qmv-T (instances `r3` à `r16` de
/// `kernels.metal`, `r16` en variante device seule) ; au-delà, le mode strict
/// exclut le skinny et les GEMM NA et garde le qmv répliqué, exact aussi.
pub(super) const QMVT_MAX_BATCH: usize = 16;

/// qmv-T u4 gs64 exact (`affine_qmvt_*`) : en vérification greedy stricte de 3
/// à [`QMVT_MAX_BATCH`] lignes, et hors strict sous le seuil du skinny
/// ([`qmvt_small_enabled`]). Il prend la place du skinny,
/// du qmm8 et du qmv répliqué ; chaque ligne rend les bits du qmv mono.
/// Mesuré le 2026-11-05 (M5 Max, formes 27B, R = 9) : gate 0,251 ms, down
/// 0,284 ms, lm_head 3,9 ms, contre 0,19 / 0,21 / 2,1 en skinny et 0,36 /
/// 0,38 / 5,7 en qmv répliqué.
///
/// `prefer_fast_affine` : même règle que le qmv mono (`FastQmvU4` sous
/// `fast_affine_qmv_enabled(out_dim) || prefer_fast_affine`) ; quand le mono
/// quitte le qmv rapide (`SARAGOSSA_RUST_QMV_FAST`), le qmv-T aussi.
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

/// qmv-T hors mode strict pour les largeurs sous le skinny (3-4 lignes : la
/// vérification MTP à profondeur 2) : sans lui, ces lignes passent par le qmv
/// répliqué, qui relit le poids une fois par ligne. Mêmes bits que le qmv mono,
/// comme le qmv répliqué qu'il remplace. Kill-switch `SARAGOSSA_RUST_QMVT_SMALL=0`.
pub(super) fn qmvt_small_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::runtime_flags::env_flag("SARAGOSSA_RUST_QMVT_SMALL", true))
}

/// qmv u3/u5/u6 en R lignes (`affine_qmv_fast_rows_u*_gs64_f32_r*`) dès 3 lignes
/// servies par le qmv aligné : vérification MTP/DFlash (u5/u6 n'ont pas de
/// skinny), mode strict et replis du prefill. Mêmes bits que le qmv mono.
/// Kill-switch `SARAGOSSA_RUST_QMV_ROWS=0` (qmv répliqué).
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

/// Variante du GEMM skinny u4 gs64 (`na_gemm.metal`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SkinnyKernel {
    /// Un seul MMA bf16 : rapide, mais fait diverger le greedy du tronc.
    Bf16,
    /// A et B déquantifié scindés hi+lo, trois MMA.
    X3,
    /// q brut exact × A hi+lo, deux MMA, échelle et biais par groupe en f32.
    X2,
}

/// Variante précise par défaut quand ni l'environnement ni une portée ne la fixent.
const SKINNY_PRECISE_DEFAULT: SkinnyKernel = SkinnyKernel::X2;

thread_local! {
    // Forçage local de la variante skinny (drafter DFlash en bf16 : ses sorties ne
    // sont que des propositions, la vérification garantit la parité ; le tronc
    // garde une variante précise car bf16 fait diverger le greedy).
    static SKINNY_OVERRIDE: Cell<Option<SkinnyKernel>> = const { Cell::new(None) };
}

/// Garde RAII restaurant le choix précédent du kernel skinny à sa sortie de portée.
#[cfg(any(feature = "devtools", test))]
pub(crate) struct SkinnyBf16ScopeGuard(Option<SkinnyKernel>);

#[cfg(any(feature = "devtools", test))]
impl Drop for SkinnyBf16ScopeGuard {
    fn drop(&mut self) {
        SKINNY_OVERRIDE.with(|slot| slot.set(self.0));
    }
}

/// Force le kernel skinny bf16 (`enabled`) ou la variante précise (`!enabled` :
/// `x2`/`x3` de `SARAGOSSA_RUST_QMM_SKINNY_KERNEL`, sinon le défaut) pour les
/// matmuls encodés sur ce thread tant que la garde vit.
#[cfg(any(feature = "devtools", test))]
pub(crate) fn install_qmm_skinny_bf16_scope(enabled: bool) -> SkinnyBf16ScopeGuard {
    let kernel = if enabled {
        SkinnyKernel::Bf16
    } else {
        precise_skinny_kernel()
    };
    install_qmm_skinny_kernel_scope(kernel)
}

/// Force une variante skinny sur ce thread (tests de précision croisés).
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

/// Force le seuil du skinny sur ce thread le temps de `run` (oracles : même lot
/// en qmv répliqué, comparé en bits).
#[cfg(test)]
pub(crate) fn with_qmm_skinny_min_batch_override<R>(min: usize, run: impl FnOnce() -> R) -> R {
    /// Rétablit le réglage précédent, panique comprise.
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

/// Vérifie l'éligibilité d'un poids u8 gs64 au qmv aligné 64.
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

/// Vérifie l'éligibilité d'un poids u4 gs64 au qmv aligné 64.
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

/// Prédicat du GEMM NA tuilé à dé-quant fusionnée : A bf16, B u8 staged en
/// threadgroup bf16 par tuile BM=BN=BK=64. Opt-in, car le gain dépend du trafic
/// poids et les résultats suivent l'ordre d'accumulation tuilé.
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

/// Plancher par défaut de `in_dim` et `out_dim` pour le GEMM NA u4 gs64.
pub(super) const QMM_NA_U4_DEFAULT_MIN_DIM: usize = 2048;

/// Plancher abaissé pour flint. Les formes entre ce plancher et le défaut
/// passent par le bf16×3, plus précis que le GEMM bf16 qui sert au-delà.
pub(super) const QMM_NA_U4_FLINT_MIN_DIM: usize = 512;

/// Variante 4-bit gs64 du GEMM NA tuilé. Le chemin reste borné aux grandes
/// projections denses (`min_dim` = [`QMM_NA_U4_DEFAULT_MIN_DIM`]) : les petites
/// projections shared-expert de Qwen divergent en oracle greedy avec
/// l'accumulation bf16 tensor-core ; elles gardent le qmv f32, sauf sur les
/// Qwen MoE où le bf16×4 les sert (KL corpus dans le bruit). Le plancher est porté
/// par l'executor parce que flint partage ces formes avec Qwen : seule
/// l'identité du modèle, validée par ses propres oracles, peut l'abaisser.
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

/// GEMM NA tuilé u3/u5/u6 gs64 (`gemm_nax_coop_qb_tiled_u{3,5,6}`) : mêmes
/// formes et même plancher que le u4 par défaut, aux deux sélecteurs. Sous le
/// plancher, le qmv f32 (en lignes dès 3) reste servi. Le prefill résident
/// u5/u6, sans déquantification bf16, passait sinon par le qmv à M = 1024.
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
        // NOTE: u5/u6 gardent les contrôles de `QmmNaDequant` (docs/perf/qmv-u56.md) :
        // portée bf16 du prefill (TTS : qmv par défaut), `SARAGOSSA_RUST_QMM_NA=0`
        // et priorité de l'opt-in `SARAGOSSA_RUST_QMM_U6=1`.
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

/// Vérifie l'éligibilité du GEMM NA u4 pour K aligné sur 64 hors chemin Qwen.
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

/// Vérifie l'éligibilité owned du GEMM NA u4 aligné sur 64.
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

/// Prédicat du GEMM prefill sur Neural Accelerators (matmul2d bf16) : dé-quant
/// u5/u6/u8→bf16 transposée du poids + activations bf16 + tensor-cores. `batch` grand
/// (prefill). Activé par défaut (`SARAGOSSA_RUST_QMM_NA`) ; l'appelant vérifie EN PLUS que la NA est
/// dispo (`na_gemm_bf16.is_some()`, macOS≥26). bf16 ⇒ non bit-à-bit identique.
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

/// Prédicat du GEMM NA fusé dense gs128 : dé-quant u8 directement dans le kernel.
/// Le kernel masque la queue M ; N reste aligné 32 pour éviter les stores hors poids.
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

/// Prédicat du qmm2 u3 gs64 : même layout MLX LSB-first que le qmv u3.
pub(super) fn can_use_fast_affine_qmm2_u3_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    batch == 2 && can_use_fast_affine_qmv_u3_buffers(batch, in_dim, out_dim, group_size, bits)
}

/// Le flux MLX u5 traverse les mots u32 ; gs64 garantit dix mots par groupe.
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

/// Prédicat du qmv 6-bit gs64 pour le talker TTS : même contrat de buffers que
/// les qmv rapides u4/u8, mais dépaquetage 6-bit identique au kernel générique.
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

/// Vérifie l'éligibilité du qmv u2 gs64 au packing MLX de 16 valeurs par `u32`.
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

/// Vérifie l'éligibilité du qmv u3 gs64 au layout MLX de 8 valeurs sur 3 octets.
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

/// Prédicat du qmv 8-bit aligné : même géométrie que le qmv 4-bit rapide,
/// mais poids oQ/DWQ en u8.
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

/// Vérifie le qmv u8 gs64 réservé aux entrées alignées 64, mais pas 512.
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

/// Vérifie le qmv u4 gs64 réservé aux entrées alignées 64, mais pas 512.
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

/// Prédicat du qmv scalaire 8-bit gs64 : cible `shared_expert_gate` oQ
/// (out_dim=1), actif par défaut après A/B et désactivable par env.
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

/// Prédicat du qmm2 8-bit (duo light-batch sur poids DWQ) : mêmes gates que le
/// qmv u8 aligned, à batch == 2.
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
        // u3 : 256 = un demi-bloc (8 valeurs × 32 lanes). Le kernel plein exige
        // in_dim % 512 (dispatch), le tail absorbe un reliquat de 256 exactement
        // → %256 garantit reliquat ∈ {0, 256}, aucune géométrie orpheline.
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
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ROW_EXACT.with(|on| on.set(self.0));
        }
    }
    let _restore = Restore(ROW_EXACT.with(|on| on.replace(true)));
    encode()
}

/// True inside [`with_row_exact_matmuls`].
pub(crate) fn row_exact_scope() -> bool {
    ROW_EXACT.with(Cell::get)
}

/// Largeur minimale (lignes) pour router un matmul quantifié vers le GEMM NA
/// tensor-core plutôt que le qmv répliqué. Override : `SARAGOSSA_RUST_QMM_NA_MIN_BATCH`.
///
/// MESURE (`small_m_qmm_microbench`, M5 Max, formes du 27B u4 gs64, 2026-10-16) : le
/// GEMM NA coûte un temps constant (gate/up 1,25 ms, down 2,0, qkv 0,77, o_proj 0,74)
/// que le qmv répliqué ne dépasse qu'à partir de 32 lignes sur gate/up et qkv, 48 sur
/// down et o_proj ; seul le lm_head (636 Mo) préfère le NA dès 16. À 16 lignes, l'ancien
/// seuil coûtait 2,6 ms de plus par couche sur le MLP (vérification M=16 : 366 ms).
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

/// Borne le scratch bf16 sans allouer le poids ni laisser déborder N*K*2.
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
