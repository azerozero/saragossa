//! Flags runtime et instrumentation du décodeur.

pub(crate) mod kernel_profile;
#[cfg(gpu_metal)]
pub(crate) mod metal_flags;
#[cfg(all(gpu_metal, feature = "devtools"))]
pub(crate) mod pairwise;

mod profile;
pub use profile::{ModelEntry, Profile, ProfileError, Resolved, ServeSection, HOT_KEYS, PRESETS};

#[cfg(gpu_metal)]
use std::cell::Cell;
#[cfg(gpu_metal)]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering as AtomicOrdering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

// NOTE: posé par `serve` (multi-modèle) pour forcer le résident linear-attn
// indépendamment de l'env gelé par OnceLock — porté depuis decoder/flags.rs
// lors de l'extraction du module (rebase serve × tangle-quickwins).
#[cfg(gpu_metal)]
static FORCE_RESIDENT_FULL_LINEAR: AtomicBool = AtomicBool::new(false);

#[cfg(gpu_metal)]
pub(crate) fn force_resident_full_linear_decode() {
    FORCE_RESIDENT_FULL_LINEAR.store(true, Ordering::Relaxed);
}

#[cfg(not(gpu_metal))]
pub(crate) fn force_resident_full_linear_decode() {}

/// Préfixe canonique des variables d'environnement du moteur.
const ENV_PREFIX: &str = "SARAGOSSA_";

/// Kill-switch vision : `VISION=0` (défaut) maintient le chargement texte.
/// `VISION=1` demande la vision, refusée tant que le moteur ne l'implémente pas.
///
/// # Errors
/// Refuse les valeurs mal formées au lieu d'activer un chemin par accident.
pub fn vision_enabled() -> crate::Result<bool> {
    vision_flag_value(env_var_exact("VISION").as_deref())
}

fn vision_flag_value(value: Option<&str>) -> crate::Result<bool> {
    match value {
        None => Ok(false),
        Some(value) => env_flag_value(value)
            .ok_or_else(|| crate::InferError::Config("VISION : booléen invalide".into())),
    }
}

/// Diarisation : q, k, v en un seul matmul (`SARAGOSSA_DIAR_FUSED_QKV=1`, défaut 0).
#[cfg(feature = "diar")]
pub(crate) fn diar_fused_qkv() -> bool {
    env_flag("SARAGOSSA_DIAR_FUSED_QKV", false)
}

thread_local! {
    static DECISION_NONCAUSAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static DECISION_HEADLESS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Chargement d'un modèle de décision : la tête de vocabulaire n'est ni
/// chargée, ni liée aux embeddings ; le readout la remplace.
pub(crate) fn decision_headless() -> bool {
    DECISION_HEADLESS.with(std::cell::Cell::get)
}

#[cfg(any(feature = "decision", test))]
pub(crate) fn with_decision_headless<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DECISION_HEADLESS.with(|value| value.set(self.0));
        }
    }
    let _restore = Restore(DECISION_HEADLESS.with(|value| value.replace(true)));
    run()
}

/// Masque propre à un appel joint, sans modifier les autres threads de génération.
pub(crate) fn decision_noncausal() -> bool {
    DECISION_NONCAUSAL.with(std::cell::Cell::get)
}

#[cfg(gpu_metal)]
pub(crate) fn decision_nax_enabled() -> bool {
    env_flag("SARAGOSSA_DECISION_NAX", true)
}

/// GEMM matmul2d bf16 (activation arrondie en bf16) pendant une décision ;
/// `SARAGOSSA_DECISION_GEMM_BF16=0` rétablit le GEMM NAX hi + lo f32.
#[cfg(gpu_metal)]
pub(crate) fn decision_gemm_bf16_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    decision_noncausal() && *ENABLED.get_or_init(|| env_flag("SARAGOSSA_DECISION_GEMM_BF16", true))
}

/// Trace par tour du cycle MTP D2 (`SARAGOSSA_RUST_MTP_TOUR_TRACE`, devtools) ;
/// gelée au premier appel pour rester hors du chemin chaud.
#[cfg(all(gpu_metal, feature = "devtools"))]
pub(crate) fn mtp_tour_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_TOUR_TRACE", false))
}

/// Nombre de threads du débruitage (`SARAGOSSA_DENOISE_THREADS`, défaut 1 :
/// chemin trame par trame historique). Au-delà, encodeur et décodeurs tournent
/// en parallèle par blocs de 2,56 s, les GRU restant séquentiels : sortie
/// identique bit à bit, latence de flux d'un bloc (opt-in).
#[cfg(feature = "denoise")]
pub fn denoise_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        env_var("SARAGOSSA_DENOISE_THREADS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(1)
            .max(1)
    })
}

/// Variante mathématique commune (`exp`/`tanh`/sigmoïde `exact_math`) pour le
/// débruitage CPU (`SARAGOSSA_DENOISE_COMMON=1`, défaut 0 : libm). Sortie
/// identique au bit entre CPU 1 thread, multi-cœur et GPU, pour environ 4 % de
/// temps CPU en plus (mesuré).
#[cfg(feature = "denoise")]
pub fn denoise_common() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_DENOISE_COMMON", false))
}

/// Réseau DFN3 en lot sur GPU Metal pour `saragossa enhance`
/// (`SARAGOSSA_DENOISE_GPU`, défaut 0). Garde le fichier entier en mémoire ;
/// sortie identique au bit au CPU en variante `exp`/`tanh` communes, à quelques
/// ulp près du chemin CPU historique.
#[cfg(all(feature = "denoise", gpu_metal))]
pub fn denoise_gpu() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_DENOISE_GPU", false))
}

/// Tokens au plus par prefill empaqueté des lectures TTA d'une décision
/// (`SARAGOSSA_DECISION_PACK_TOKENS`, 0 : un prefill par lecture). Au-delà,
/// le GEMM est déjà saturé et l'empaquetage ne gagne plus rien (mesuré).
#[cfg(feature = "decision")]
pub(crate) fn decision_pack_tokens() -> usize {
    static TOKENS: OnceLock<usize> = OnceLock::new();
    *TOKENS.get_or_init(|| {
        env_var("SARAGOSSA_DECISION_PACK_TOKENS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(512)
    })
}

#[cfg(any(feature = "decision", test))]
pub(crate) fn with_decision_noncausal<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DECISION_NONCAUSAL.with(|value| value.set(self.0));
        }
    }
    let _restore = Restore(DECISION_NONCAUSAL.with(|value| value.replace(true)));
    run()
}

/// Préfixe historique, hérité de l'époque où le moteur vivait dans le binaire
/// `reti`. Conservé en repli pour ne casser ni les scripts de bench, ni les
/// presets machine, ni les canaries déjà déployés.
const LEGACY_ENV_PREFIX: &str = "RETI_";

/// Traduit un nom canonique `SARAGOSSA_*` vers son alias historique `RETI_*`.
///
/// Renvoie `None` pour les noms qui ne portent pas le préfixe canonique : ils
/// n'ont pas d'alias et sont lus tels quels.
fn legacy_alias(name: &str) -> Option<String> {
    name.strip_prefix(ENV_PREFIX)
        .map(|suffix| format!("{LEGACY_ENV_PREFIX}{suffix}"))
}

/// Avertit une seule fois par variable qu'un nom hérité a servi.
///
/// Le repli est silencieux par conception (il ne doit rien casser), mais sans
/// ce signal une configuration reposant sur l'ancien préfixe casserait sans
/// prévenir le jour de son retrait. L'avertissement part sur `stderr` une fois
/// par nom, pour ne pas polluer une boucle de decode.
fn warn_legacy_env_once(legacy: &str, canonical: &str) {
    if claim_legacy_warning(legacy) {
        eprintln!("saragossa: {legacy} est déprécié, utiliser {canonical} (le repli sera retiré)");
    }
}

/// Réserve l'avertissement pour `legacy` ; vrai la première fois seulement.
fn claim_legacy_warning(legacy: &str) -> bool {
    use std::collections::BTreeSet;
    use std::sync::Mutex;

    static SEEN: OnceLock<Mutex<BTreeSet<String>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(BTreeSet::new()));
    let Ok(mut seen) = seen.lock() else {
        return false;
    };
    seen.insert(legacy.to_string())
}

/// Lit une variable d'environnement du moteur, nom canonique d'abord.
///
/// `SARAGOSSA_FOO` gagne toujours ; à défaut on retombe sur `SARAGOSSA_FOO`. C'est
/// le point de passage unique pour que le contrat public du crate cesse de
/// dépendre du nom de son consommateur (cf. ADR 0011, dette « namespace »).
pub fn env_var(name: &str) -> Option<String> {
    environment_sha256();
    if let Some(value) = profile::forced(name) {
        return Some(value);
    }
    if let Ok(value) = std::env::var(name) {
        record_snapshot_ablation(name, &value);
        return Some(value);
    }
    let Some(legacy) = legacy_alias(name) else {
        return profile::lookup(name);
    };
    let Ok(value) = std::env::var(&legacy) else {
        return profile::lookup(name);
    };
    warn_legacy_env_once(&legacy, name);
    record_snapshot_ablation(name, &value);
    Some(value)
}

// Un état de préfixe peut survivre au retrait du diagnostic qui l'a produit.
// Mémoriser dès la lecture du flag, même sans demande d'instantané en cours.
static SNAPSHOT_ABLATION: OnceLock<&'static str> = OnceLock::new();

/// Les trois premiers flags agissent par présence, les suivants par booléen.
pub(crate) const SNAPSHOT_ABLATION_FLAGS: [&str; 5] = [
    "SARAGOSSA_RUST_MOE_COOP_SKIP_GEMM",
    "SARAGOSSA_RUST_MOE_COOP_SKIP_SHARED",
    "SARAGOSSA_RUST_VERIFY_SKIP",
    "SARAGOSSA_RUST_KV_BF16_SIM_KONLY",
    "SARAGOSSA_RUST_KV_BF16_SIM_VONLY",
];

fn record_snapshot_ablation(name: &str, value: &str) {
    if let Some(index) = SNAPSHOT_ABLATION_FLAGS
        .iter()
        .position(|&flag| flag == name)
    {
        if index < 3 || env_flag_value(value) == Some(true) {
            let _ = SNAPSHOT_ABLATION.set(SNAPSHOT_ABLATION_FLAGS[index]);
        }
    }
}

/// Lit uniquement le nom demandé, sans alias ni avertissement.
///
/// Préserve le contrat des réglages qui n'ont jamais accepté de préfixe hérité.
pub fn env_var_exact(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// `OsString` form of [`env_var_exact`]: the exact name only, no alias.
pub fn env_var_os_exact(name: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(name)
}

/// Variante `OsString` de [`env_var`], pour les flags qui portent un chemin.
pub fn env_var_os(name: &str) -> Option<std::ffi::OsString> {
    environment_sha256();
    if let Some(value) = std::env::var_os(name) {
        record_snapshot_ablation(name, value.to_str().unwrap_or_default());
        return Some(value);
    }
    let Some(legacy) = legacy_alias(name) else {
        return profile::lookup(name).map(Into::into);
    };
    let Some(value) = std::env::var_os(&legacy) else {
        return profile::lookup(name).map(Into::into);
    };
    warn_legacy_env_once(&legacy, name);
    record_snapshot_ablation(name, value.to_str().unwrap_or_default());
    Some(value)
}

/// Vrai si la variable est définie sous l'un ou l'autre des deux préfixes.
pub fn env_present(name: &str) -> bool {
    env_var_os(name).is_some()
}

pub fn env_flag(name: &str, default: bool) -> bool {
    env_var(name)
        .and_then(|value| env_flag_value(&value))
        .unwrap_or(default)
}

/// Reads `canonical`, then each renamed `old` name with a one-time deprecation
/// warning. The canonical name always wins.
pub fn env_var_renamed(canonical: &str, old: &[&str]) -> Option<String> {
    env_var(canonical).or_else(|| {
        old.iter().find_map(|name| {
            let value = env_var(name)?;
            warn_legacy_env_once(name, canonical);
            Some(value)
        })
    })
}

/// Boolean form of [`env_var_renamed`].
pub fn env_flag_renamed(canonical: &str, old: &[&str], default: bool) -> bool {
    env_var_renamed(canonical, old)
        .and_then(|value| env_flag_value(&value))
        .unwrap_or(default)
}

/// Old per-family switch `old`, merged into `canonical`. It is still honored,
/// for its own family only and with a one-time warning, so that existing
/// configurations keep their behavior. `None` when unset or not a boolean.
pub(crate) fn family_alias(old: &str, canonical: &str) -> Option<bool> {
    let value = env_var(old)?;
    warn_legacy_env_once(old, canonical);
    env_flag_value(&value)
}

/// Features STT relues par l'hôte au lieu de rester sur le GPU. Défaut OFF ;
/// `SARAGOSSA_STT_FEATURES_HOST=1` rétablit le readback.
#[cfg(all(feature = "stt", gpu_metal))]
pub(crate) fn stt_features_host() -> bool {
    env_flag("SARAGOSSA_STT_FEATURES_HOST", false)
}

/// Log-mel séquentiel. Défaut OFF ; `SARAGOSSA_STT_MEL_SERIAL=1` désactive rayon.
#[cfg(feature = "stt")]
pub(crate) fn stt_mel_serial() -> bool {
    env_flag("SARAGOSSA_STT_MEL_SERIAL", false)
}

/// Poids bf16 pour l'attention du decode Whisper. Défaut OFF ;
/// `SARAGOSSA_STT_DEC_ATTN_BF16=1` l'active.
#[cfg(any(feature = "stt", feature = "diar"))]
pub(crate) fn stt_dec_attn_bf16() -> bool {
    env_flag("SARAGOSSA_STT_DEC_ATTN_BF16", false)
}

pub(crate) fn env_flag_value(value: &str) -> Option<bool> {
    let value = value.trim();
    if value == "1" || value.eq_ignore_ascii_case("true") || value.eq_ignore_ascii_case("on") {
        Some(true)
    } else if value == "0"
        || value.eq_ignore_ascii_case("false")
        || value.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else {
        None
    }
}

/// Variable that selects, or disables, the DFlash drafter.
pub const DFLASH_DRAFT_DIR_ENV: &str = "SARAGOSSA_RUST_DFLASH_DRAFT_DIR";

/// True when a [`DFLASH_DRAFT_DIR_ENV`] value turns DFlash off (empty or `0`).
pub fn dflash_draft_dir_is_off(value: &std::ffi::OsStr) -> bool {
    value.is_empty() || value == "0"
}

/// Drafter directory forced by [`DFLASH_DRAFT_DIR_ENV`]; `None` when unset or off.
pub fn dflash_draft_dir() -> Option<std::path::PathBuf> {
    env_var_os(DFLASH_DRAFT_DIR_ENV)
        .filter(|value| !dflash_draft_dir_is_off(value))
        .map(std::path::PathBuf::from)
}

/// Active expérimentalement la libération CPU des poids MoE.
///
/// Défaut OFF : le chemin dense qualifié reste inchangé. L'activation demande
/// `SARAGOSSA_RUST_FREE_CPU_WEIGHTS_MOE=1` et reste soumise aux gates byte-id GPU.
#[cfg(gpu_metal)]
pub(crate) fn free_cpu_weights_moe_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_FREE_CPU_WEIGHTS_MOE", false))
}

/// Active le stockage single-copy des poids quantifiés et denses bf16 en mémoire unifiée.
///
/// **Défaut ON** : les MTLBuffer partagés stockent les codes `u32` et les
/// paramètres affines et matrices denses bf16 natifs. `SARAGOSSA_RUST_SINGLE_COPY_WEIGHTS=0` restaure
/// strictement le chemin historique f32 CPU puis copies Metal (kill-switch).
#[cfg(gpu_metal)]
pub(crate) fn single_copy_weights_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_SINGLE_COPY_WEIGHTS", true))
}

/// Partage les pages de poids quantifiés entre processus (opt-in).
///
/// `SARAGOSSA_RUST_MMAP_WEIGHTS=1` : un payload single-copy dont l'offset
/// fichier est aligné sur 16 octets devient un buffer Metal sans copie sur un
/// mmap lecture seule du shard. Les pages restent celles du cache de fichiers,
/// communes au parent et à l'enfant d'un relais. Les shards MLX ont un en-tête
/// non aligné : les réaligner d'abord (`tools/quant/safetensors_align.py`),
/// sinon le chargement retombe sur la copie. Un shard tronqué ou réécrit en
/// place pendant qu'il est mappé provoque un SIGBUS.
#[cfg(gpu_metal)]
pub(crate) fn mmap_weights_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MMAP_WEIGHTS", false))
}

/// Active la trace des résolutions de stacks MoE autour du drop CPU.
#[cfg(gpu_metal)]
pub(crate) fn moe_drop_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MOE_DROP_TRACE", false))
}

/// Active les traces d'allocation GPU autour des prefills et générations.
///
/// Défaut OFF (`SARAGOSSA_RUST_TRACE_GPU_ALLOC=1` pour l'activer). Le flag est gelé
/// au premier accès afin que le chemin désactivé ne fasse aucune lecture d'env,
/// aucun appel Metal et aucune prise du mutex du cache scratch après démarrage.
#[cfg(gpu_metal)]
pub(crate) fn trace_gpu_alloc_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TRACE_GPU_ALLOC", false))
}

// Le working set scratch 8k mesuré tient dans 3,44 Gio ; 4 Gio le conserve,
// tandis que 12 Gio laissait encore le premier decode 32k à 19,8 tok/s.
const DEFAULT_SCRATCH_CAP_GB: u64 = 4;
const GIB_BYTES: u64 = 1024 * 1024 * 1024;

fn scratch_cap_bytes_from_env(value: Option<&str>) -> u64 {
    value
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|gb| *gb > 0)
        .unwrap_or(DEFAULT_SCRATCH_CAP_GB)
        .saturating_mul(GIB_BYTES)
}

/// Renvoie le plafond logique du cache scratch Metal en octets.
///
/// `SARAGOSSA_RUST_SCRATCH_CAP_GB` accepte un nombre entier de Gio. Une valeur
/// absente, nulle ou invalide retombe sur 4 Gio.
#[cfg(gpu_metal)]
pub(crate) fn scratch_cap_bytes() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        let value = crate::runtime_flags::env_var("SARAGOSSA_RUST_SCRATCH_CAP_GB");
        scratch_cap_bytes_from_env(value.as_deref())
    })
}

/// Plafond du poids bf16 matérialisé par le GEMM NA avec déquantification.
/// `SARAGOSSA_RUST_QMM_NA_DEQUANT_MAX_BYTES` est exprimé en octets :
/// défaut 512 Mio, zéro désactive ce chemin. Une valeur invalide garde le défaut.
#[cfg(gpu_metal)]
pub(crate) fn qmm_na_dequant_max_bytes() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        qmm_na_dequant_cap_from_env(env_var("SARAGOSSA_RUST_QMM_NA_DEQUANT_MAX_BYTES").as_deref())
    })
}

#[cfg(gpu_metal)]
fn qmm_na_dequant_cap_from_env(value: Option<&str>) -> usize {
    value
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .unwrap_or(512 * 1024 * 1024)
}

#[cfg(all(test, gpu_metal))]
#[test]
fn qmm_na_dequant_budget_flag_parsing() {
    for raw in [None, Some(""), Some("-1"), Some("invalid")] {
        assert_eq!(qmm_na_dequant_cap_from_env(raw), 512 * 1024 * 1024);
    }
    assert_eq!(qmm_na_dequant_cap_from_env(Some("0")), 0);
    assert_eq!(qmm_na_dequant_cap_from_env(Some(" 65536 ")), 65536);
}

/// Active le recast bf16 de la sortie d'embedding Qwen. **Défaut ON** :
/// aligne la sortie d'embedding sur oMLX (accord teacher-forced 98,04 → 99,35 %),
/// l'arrondi se fait dans le gather résident sans dispatch ajouté (coût decode/prefill nul).
/// `SARAGOSSA_RUST_QWEN_EMBED_BF16=0` rétablit le contrat f32 historique (coupe-circuit).
pub(super) fn qwen_embed_bf16_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_QWEN_EMBED_BF16", true))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum MtpHistoryPolicy {
    Cycle,
    Committed,
}

pub(super) fn mtp_history_policy() -> MtpHistoryPolicy {
    static POLICY: OnceLock<MtpHistoryPolicy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_MTP_HISTORY")
            .map(|value| value.trim().to_ascii_lowercase())
            .and_then(|value| match value.as_str() {
                "committed" | "full" => Some(MtpHistoryPolicy::Committed),
                "cycle" | "reset" => Some(MtpHistoryPolicy::Cycle),
                // POURQUOI : une valeur inconnue retombait en silence sur le défaut.
                // Une simple coquille faisait donc tourner la configuration par
                // défaut en croyant mesurer l'autre — un A/B vide, sans aucun signal
                // pour l'opérateur. On prévient, sans paniquer : ce flag est lu au
                // démarrage d'un binaire de mesure, pas dans une boucle chaude.
                other => {
                    eprintln!(
                        "SARAGOSSA_RUST_MTP_HISTORY: valeur inconnue {other:?} \
                         (attendu committed|full|cycle|reset) — repli sur committed"
                    );
                    None
                }
            })
            .unwrap_or(MtpHistoryPolicy::Committed)
    })
}

/// Chemin MTP fused SANS historique committed ni pré-draft spéculatif (draft#2).
/// **Défaut ON depuis le 2026-10-15** (`SARAGOSSA_RUST_MTP_FRESH_CACHE=0` pour
/// revenir au D1 committed) : la campagne pairwise `models/pairwise` (PW04,
/// `docs/perf/mtp-pairwise.md`) a confirmé, avec l'adaptatif en profondeur 2,
/// +5,8 % T0 et +17,0 % T1 après Holm15, et la non-infériorité à -2 % sur T2
/// (n96, médiane +0,2 %). La mesure ci-dessous est antérieure (depth-1 seul).
///
/// En mode fresh : cache MTP vidé par pas (attention self-only, position 0,
/// comme `generate_mtp1` de MTPLX) et draft#2 supprimé → un forward de tête MTP
/// en moins par pas, sortie byte-identique (gate oracle greedy AR ≡ MTP).
///
/// MESURE (27B, greedy, 256 tok, gpu_lock) : draft#2 alimente l'historique MTP
/// committed qui AMÉLIORE l'acceptance (code α 0,94 committed vs 0,79 fresh),
/// et son coût par pas (~5 ms) est ~exactement compensé par le gain d'acceptance
/// → spec/AR quasi identique (code 1,015× committed vs 1,019× fresh ; prose
/// 0,920× vs 0,953×). draft#2 « se paie » : garder l'historique (défaut OFF).
#[cfg(gpu_metal)]
pub(super) fn mtp_fresh_cache_enabled() -> bool {
    #[cfg(feature = "devtools")]
    if let Some(case) = pairwise::current() {
        return case.fresh();
    }
    if let Some(fresh) = MTP_FRESH_FOR_PROMPT.get() {
        return fresh;
    }
    mtp_fresh_cache_env()
}

#[cfg(gpu_metal)]
fn mtp_fresh_cache_env() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_FRESH_CACHE", true))
}

/// Longueur de prompt (tokens) au-delà de laquelle le decode MTP garde
/// l'historique committed même avec le cache fresh activé. Défaut 128.
///
/// MESURE (phase 5 pairwise du 2026-10-15, `models/pairwise/length-plan.md`,
/// PW03 contre PW04 apparié, n48 par longueur, Holm6) : le cache fresh gagne sur
/// prompt court et l'historique committed sur prompt long, la bascule se situe
/// entre 33 et 204 tokens. Mécanisme : en fresh la tête MTP n'attend que sur
/// elle-même ; sur un long prompt, l'historique lui rend du contexte et relève
/// l'acceptance en position 2. `SARAGOSSA_RUST_MTP_FRESH_MAX_PROMPT=0` :
/// committed partout ; `SARAGOSSA_RUST_MTP_FRESH_CACHE=0` reste prioritaire.
#[cfg(gpu_metal)]
pub(super) fn mtp_fresh_max_prompt_tokens() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        env_var("SARAGOSSA_RUST_MTP_FRESH_MAX_PROMPT")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(128)
    })
}

#[cfg(gpu_metal)]
thread_local! {
    static MTP_FRESH_FOR_PROMPT: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Choix fresh/committed d'une génération : fresh seulement si activé par l'env
/// et si le prompt ne dépasse pas [`mtp_fresh_max_prompt_tokens`].
#[cfg(gpu_metal)]
fn fresh_for_prompt(env_fresh: bool, max_prompt_tokens: usize, prompt_tokens: usize) -> bool {
    env_fresh && prompt_tokens <= max_prompt_tokens
}

/// Fixe, pour la durée d'une génération MTP sur ce thread, le choix
/// fresh/committed selon la longueur du prompt. Le Drop restaure l'état précédent ;
/// un cas pairwise actif garde la priorité (le harnais mesure une configuration fixe).
#[cfg(gpu_metal)]
pub(crate) struct MtpHistoryForPrompt {
    previous: Option<bool>,
    _same_thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

#[cfg(gpu_metal)]
impl MtpHistoryForPrompt {
    pub(crate) fn enter(prompt_tokens: usize) -> Self {
        let fresh = fresh_for_prompt(
            mtp_fresh_cache_env(),
            mtp_fresh_max_prompt_tokens(),
            prompt_tokens,
        );
        Self {
            previous: MTP_FRESH_FOR_PROMPT.replace(Some(fresh)),
            _same_thread: std::marker::PhantomData,
        }
    }
}

#[cfg(gpu_metal)]
impl Drop for MtpHistoryForPrompt {
    fn drop(&mut self) {
        MTP_FRESH_FOR_PROMPT.set(self.previous);
    }
}

/// Sidecar MTP désigné explicitement (`SARAGOSSA_RUST_MTP_SIDECAR=<fichier>`,
/// opt-in) : remplace la détection dans le répertoire du modèle, qui peut être
/// en lecture seule. Aucun repli silencieux (cf. `assets::detect_mtp_weights`).
pub fn mtp_sidecar_override() -> Option<std::path::PathBuf> {
    env_var_os("SARAGOSSA_RUST_MTP_SIDECAR").map(std::path::PathBuf::from)
}

pub(crate) fn mtp_resident_hidden_enabled() -> bool {
    #[cfg(all(gpu_metal, feature = "devtools"))]
    if let Some(case) = pairwise::current() {
        return case.hidden;
    }
    false
}

pub(crate) fn mtp_gpu_embedding_enabled() -> bool {
    #[cfg(all(gpu_metal, feature = "devtools"))]
    if let Some(case) = pairwise::current() {
        return case.embedding;
    }
    false
}

pub(crate) fn mtp_overlap_stream_enabled() -> bool {
    #[cfg(all(gpu_metal, feature = "devtools"))]
    if let Some(case) = pairwise::current() {
        return case.overlap;
    }
    false
}

pub(crate) fn mtp_gpu_block_enabled() -> bool {
    #[cfg(all(gpu_metal, feature = "devtools"))]
    if let Some(case) = pairwise::current() {
        return case.mode == pairwise::Mode::Block2;
    }
    false
}

/// Drafts par pas du lookup n-grammes (`decoder::lookup`), 0 = désactivé.
/// `SARAGOSSA_RUST_MTP_LOOKUP_DRAFT=n` force la valeur, bornée à 15 (16 lignes de
/// vérification au plus). Sans variable : 8 quand l'historique MTP reste committed
/// (prompt long, cf. [`mtp_fresh_cache_enabled`]), 0 avec le cache fresh.
///
/// MESURE (phase 6 pairwise du 2026-10-16, `models/pairwise/lookup-plan.md`,
/// lookup 8 contre le défaut par longueur, n48 par cellule, Holm8) : T6 (424
/// tokens, code qui recopie) +21 %, T2 (732, prose) −0,2 % sans proposition ;
/// T0 (26) −0,1 %, T1 (33) −4,2 % : une proposition de deux tokens moins bonne
/// que la tête MTP au dernier pas coûte une vérification. D'où la coupure sur la
/// même longueur que le choix fresh/committed.
pub(super) fn mtp_lookup_draft_tokens() -> usize {
    #[cfg(all(test, gpu_metal))]
    if let Some(forced) = MTP_LOOKUP_DRAFT_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return forced.min(15);
    }
    #[cfg(all(gpu_metal, feature = "devtools"))]
    if let Some(case) = pairwise::current() {
        return case.lookup.min(15);
    }
    static DRAFT: OnceLock<Option<usize>> = OnceLock::new();
    if let Some(forced) = *DRAFT.get_or_init(|| {
        env_var("SARAGOSSA_RUST_MTP_LOOKUP_DRAFT")
            .and_then(|value| value.trim().parse::<usize>().ok())
    }) {
        return forced.min(15);
    }
    #[cfg(gpu_metal)]
    if !mtp_fresh_cache_enabled() {
        return 8;
    }
    0
}

/// Profondeur de draft MTP **adaptative** (GammaTune-style) : choisie PAR PAS
/// entre 1 et le plafond `SARAGOSSA_RUST_MTP_MAX_DRAFT` selon une EMA de la
/// deep-acceptance récente (cf. `decoder::mtp_adaptive`). La séquence générée
/// reste identique au bit : le vérifieur exact décide *lesquels* des tokens
/// proposés sont acceptés, pas *combien* on en propose.
///
/// Rend le choix explicite (pairwise, réglage de test, puis
/// `SARAGOSSA_RUST_MTP_ADAPTIVE_DEPTH=0|1`) ; `None` laisse le défaut à
/// `decoder::generation` : profondeur fixe en greedy dense avec historique
/// committed, adaptatif ailleurs (cache fresh, PW04 de la campagne pairwise du
/// 2026-10-15 ; échantillonné et MoE non remesurés).
///
/// MESURE (2026-11-21, ABBA 2×2, serve, Qwen3.8-27B, prompts 512/4096/16384,
/// 256 tokens greedy, historique committed) : profondeur fixe 2 contre
/// l'adaptatif plafonné à 2, qui reste presque toujours en D1 : +3,7/+4,8/+4,5 %
/// en 4 bits, sorties identiques au bit.
pub(super) fn mtp_adaptive_depth_override() -> Option<bool> {
    #[cfg(all(gpu_metal, feature = "devtools"))]
    if let Some(case) = pairwise::current() {
        return Some(matches!(
            case.mode,
            pairwise::Mode::Adaptive | pairwise::Mode::AdaptiveFresh
        ));
    }
    #[cfg(test)]
    if let Some(forced) = MTP_ADAPTIVE_DEPTH_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return Some(forced);
    }
    static ENABLED: OnceLock<Option<bool>> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        env_var("SARAGOSSA_RUST_MTP_ADAPTIVE_DEPTH").and_then(|value| env_flag_value(&value))
    })
}

#[cfg(test)]
thread_local! {
    static MTP_ADAPTIVE_DEPTH_TEST_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Profondeur MTP fixe sur ce thread le temps de `run` : adaptatif et lookup
/// coupés (oracles de profondeur).
#[cfg(all(test, gpu_metal))]
pub(crate) fn with_mtp_fixed_depth_override<R>(run: impl FnOnce() -> R) -> R {
    /// Rétablit les réglages précédents, panique comprise.
    struct Restore(Option<bool>, Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            MTP_ADAPTIVE_DEPTH_TEST_OVERRIDE.with(|cell| cell.set(self.0));
            MTP_LOOKUP_DRAFT_TEST_OVERRIDE.with(|cell| cell.set(self.1));
        }
    }
    let _restore = Restore(
        MTP_ADAPTIVE_DEPTH_TEST_OVERRIDE.with(|cell| cell.replace(Some(false))),
        MTP_LOOKUP_DRAFT_TEST_OVERRIDE.with(|cell| cell.replace(Some(0))),
    );
    run()
}

/// Tête de draft MTP u4 gs64 quantifiée au chargement depuis un lm_head bf16
/// (`decoder::mtp::quantize_draft_lm_head_u4`). Défaut ON ;
/// `SARAGOSSA_RUST_MTP_DRAFT_LM_HEAD_U4=0` garde le lm_head bf16 du tronc.
///
/// MESURE (2026-11-21, ABBA 2×2, serve, Qwen3.8-27B BF16, D2 fixe) : +6,9/+4,4/
/// +3,3 % à 512/4096/16384 tokens de prompt, sorties identiques au bit.
pub(crate) fn mtp_draft_lm_head_u4_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_DRAFT_LM_HEAD_U4", true))
}

/// Normes `1 + weight` pour une tête MTP dense à clés `mtp.*` (disposition
/// transformers, dont la tête embarquée du 27B BF16). Défaut ON ;
/// `SARAGOSSA_RUST_MTP_HF_NORM_OFFSET=0` rend l'heuristique de moyenne.
pub(crate) fn mtp_hf_norm_offset_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_HF_NORM_OFFSET", true))
}

/// Lissage EMA (`alpha`) de la deep-acceptance MTP adaptative. Défaut 0,3, borné
/// dans `]0,1]` par le contrôleur. Lu depuis `SARAGOSSA_RUST_MTP_ADAPTIVE_ALPHA`.
pub(super) fn mtp_adaptive_alpha() -> f32 {
    static ALPHA: OnceLock<f32> = OnceLock::new();
    *ALPHA.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_MTP_ADAPTIVE_ALPHA")
            .and_then(|value| value.trim().parse::<f32>().ok())
            .filter(|value| value.is_finite() && *value > 0.0 && *value <= 1.0)
            .unwrap_or(0.3)
    })
}

/// Seuil de deep-acceptance au-delà duquel drafter profond « paie ». Défaut 0,5
/// (la pos-2 globale mesurée ≈ 0,47 pour un D2 ≈ D1 → break-even ~0,5). Lu depuis
/// `SARAGOSSA_RUST_MTP_ADAPTIVE_THRESHOLD`.
pub(super) fn mtp_adaptive_threshold() -> f32 {
    static THRESHOLD: OnceLock<f32> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_MTP_ADAPTIVE_THRESHOLD")
            .and_then(|value| value.trim().parse::<f32>().ok())
            .filter(|value| value.is_finite() && *value >= 0.0 && *value <= 1.0)
            .unwrap_or(0.5)
    })
}

/// Période de sondage forcé d'un pas profond (rafraîchit l'EMA en régime court).
/// Défaut 8, min 1. Lu depuis `SARAGOSSA_RUST_MTP_ADAPTIVE_PROBE`.
pub(super) fn mtp_adaptive_probe_period() -> u32 {
    static PROBE: OnceLock<u32> = OnceLock::new();
    *PROBE.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_MTP_ADAPTIVE_PROBE")
            .and_then(|value| value.trim().parse::<u32>().ok())
            .filter(|value| *value >= 1)
            .unwrap_or(8)
    })
}

#[cfg(all(test, gpu_metal))]
thread_local! {
    static GPU_ARGMAX_TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static MTP_LOOKUP_DRAFT_TEST_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Force l'argmax GPU et les drafts lookup du MTP sur ce thread le temps de
/// `run` (oracle O2 du repli `Skip` : vérification sans argmax GPU d'une
/// proposition lookup multiligne).
#[cfg(all(test, gpu_metal, feature = "devtools"))]
pub(crate) fn with_mtp_skip_override<R>(lookup_drafts: usize, run: impl FnOnce() -> R) -> R {
    /// Rétablit les réglages précédents, panique comprise.
    struct Restore(Option<bool>, Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            GPU_ARGMAX_TEST_OVERRIDE.with(|cell| cell.set(self.0));
            MTP_LOOKUP_DRAFT_TEST_OVERRIDE.with(|cell| cell.set(self.1));
        }
    }
    let _restore = Restore(
        GPU_ARGMAX_TEST_OVERRIDE.with(|cell| cell.replace(Some(false))),
        MTP_LOOKUP_DRAFT_TEST_OVERRIDE.with(|cell| cell.replace(Some(lookup_drafts))),
    );
    run()
}

#[cfg(gpu_metal)]
pub(super) fn gpu_argmax_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = GPU_ARGMAX_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_GPU_ARGMAX", true))
}

#[cfg(gpu_metal)]
pub(super) fn gpu_sampler_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_GPU_SAMPLER", true))
}

// NOTE: Sans Metal, aucun chemin GPU n'existe : les flags retombent sur false
// pour que le decode reste sur l'argmax/sampler CPU.
#[cfg(not(gpu_metal))]
pub(super) fn gpu_argmax_enabled() -> bool {
    false
}

#[cfg(not(gpu_metal))]
pub(super) fn gpu_sampler_enabled() -> bool {
    false
}

const DECODE_INTERVAL_UNINITIALIZED_NS: u64 = u64::MAX;
const DECODE_INTERVAL_MAX_NS: u64 = u64::MAX / 2;
static DECODE_MIN_INTERVAL_NS: AtomicU64 = AtomicU64::new(DECODE_INTERVAL_UNINITIALIZED_NS);

/// Intervalle minimum entre deux tokens, dérivé de `SARAGOSSA_RUST_MAX_TOK_S` (cap
/// tok/s du mode eco/silencieux). `None` = pas de throttle (défaut, pleine
/// vitesse). Quand actif, le decode est rate-limité pour réduire la charge GPU
/// soutenue (moins de ventilo, moins de conso) — sans coût en latence ressentie
/// car la voice loop est TTS-bound. Le pipeline résident est désactivé dans ce
/// mode (le rate-limit sérialise de toute façon).
pub(super) fn decode_min_interval() -> Option<Duration> {
    decode_min_interval_ns().map(Duration::from_nanos)
}

/// Renvoie le plafond courant de decode, si le pacing est actif.
pub fn decode_max_tokens_per_s() -> Option<f64> {
    decode_min_interval_ns().map(|nanos| 1_000_000_000.0 / nanos as f64)
}

/// Configure à chaud le plafond de decode en tokens par seconde.
///
/// `None` désactive le pacing. Les valeurs non finies ou nulles/négatives sont
/// ignorées pour éviter qu'une configuration invalide désactive un réglage
/// actif par accident.
pub fn set_decode_max_tokens_per_s(rate: Option<f64>) {
    match rate {
        Some(rate) => {
            if let Some(nanos) = decode_interval_nanos_for_rate(rate) {
                DECODE_MIN_INTERVAL_NS.store(nanos, AtomicOrdering::Relaxed);
            }
        }
        None => {
            DECODE_MIN_INTERVAL_NS.store(0, AtomicOrdering::Relaxed);
        }
    }
}

/// Plancher du réglage : en dessous, le decode paraîtrait figé.
const MIN_GPU_SHARE: u8 = 10;
static GPU_SHARE: AtomicU8 = AtomicU8::new(100);
/// Incrémentée à chaque réglage de la part : le report de sommeil d'un
/// command buffer ne survit pas à un changement, même aller-retour.
static GPU_SHARE_GENERATION: AtomicU64 = AtomicU64::new(0);

/// Génération courante du réglage de la part (voir [`set_gpu_duty_share`]).
pub(crate) fn gpu_share_generation() -> u64 {
    GPU_SHARE_GENERATION.load(AtomicOrdering::Relaxed)
}

/// Part imposée par le mode silencieux (`--power quiet|auto`), 100 hors mode.
static POWER_SHARE: AtomicU8 = AtomicU8::new(100);

/// Part de GPU visée en pourcentage (100 = pas de bridage) : la plus basse de
/// `--gpu-share` (ou du cédage automatique) et du mode silencieux.
pub fn gpu_share() -> u8 {
    GPU_SHARE
        .load(AtomicOrdering::Relaxed)
        .min(POWER_SHARE.load(AtomicOrdering::Relaxed))
}

/// Règle la part du mode silencieux (10 à 100, borné), composée par minimum
/// avec [`set_gpu_duty_share`]. La génération n'avance que si la part change :
/// le régulateur publie chaque seconde et ne doit pas effacer le report de
/// sommeil à chaque tour. Renvoie la part retenue.
pub fn set_power_share(share: u8) -> u8 {
    let share = share.clamp(MIN_GPU_SHARE, 100);
    if POWER_SHARE.swap(share, AtomicOrdering::Relaxed) != share {
        GPU_SHARE_GENERATION.fetch_add(1, AtomicOrdering::Relaxed);
    }
    share
}

/// Kill-switch du mode silencieux. Défaut ON (le mode reste opt-in via
/// `--power`) ; `SARAGOSSA_RUST_POWER_QUIET=0` ignore `--power quiet|auto`.
pub fn power_quiet_enabled() -> bool {
    env_flag("SARAGOSSA_RUST_POWER_QUIET", true)
}

/// Règle à chaud la part de GPU visée (10 à 100, borné) : après chaque command
/// buffer, le thread dort `busy * (100 / share - 1)`. En dessous de 100, limite
/// aussi le pool rayon à `share` % des cœurs ; ce pool global se règle une seule
/// fois par processus, un rechargement ne le redimensionne pas.
pub fn set_gpu_share(share: u8) {
    let share = set_gpu_duty_share(share);
    if share < 100 {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        // NOTE: l'erreur « pool déjà construit » est attendue au rechargement.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads((cores * usize::from(share) / 100).max(1))
            .build_global();
    }
}

/// Règle seulement le rapport cyclique GPU (10 à 100, borné), sans toucher au
/// pool rayon : le cédage automatique de `serve` bascule souvent et ne doit pas
/// figer le pool global à sa part basse. Renvoie la part retenue.
pub fn set_gpu_duty_share(share: u8) -> u8 {
    let share = share.clamp(MIN_GPU_SHARE, 100);
    GPU_SHARE.store(share, AtomicOrdering::Relaxed);
    GPU_SHARE_GENERATION.fetch_add(1, AtomicOrdering::Relaxed);
    share
}

/// Part des threads de classe « fond » tant qu'une requête temps réel tourne.
static BACKGROUND_SHARE: AtomicU8 = AtomicU8::new(10);
/// Requêtes temps réel en cours (voir [`RealtimeGuard`]).
static REALTIME_ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    /// Le thread sert une requête de classe « fond » (voir [`BackgroundGuard`]).
    static BACKGROUND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Classes de priorité de `serve` (`SARAGOSSA_SERVE_PRIORITY`, défaut ON).
/// Coupé, les gardes ne changent plus aucune part : comportement d'avant.
pub fn serve_priority_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_SERVE_PRIORITY", true))
}

/// Règle la part des requêtes « fond » pendant le temps réel (10 à 100, borné).
pub fn set_background_share(share: u8) {
    BACKGROUND_SHARE.store(share.clamp(MIN_GPU_SHARE, 100), AtomicOrdering::Relaxed);
}

/// Part effective du thread courant : la part globale (`--gpu-share`,
/// cédage automatique), abaissée à la part « fond » si ce thread sert une
/// requête de fond pendant qu'une requête temps réel tourne. Le minimum des
/// deux : aucune classe ne relève une part déjà plus basse.
pub(crate) fn effective_gpu_share() -> u8 {
    effective_share(
        gpu_share(),
        BACKGROUND.get(),
        REALTIME_ACTIVE.load(AtomicOrdering::Relaxed),
        BACKGROUND_SHARE.load(AtomicOrdering::Relaxed),
    )
}

fn effective_share(global: u8, background: bool, realtime: usize, background_share: u8) -> u8 {
    if background && realtime > 0 {
        global.min(background_share)
    } else {
        global
    }
}

/// Requête temps réel en cours, comptée jusqu'à sa libération (panique et
/// erreur comprises). Le passage de 0 à 1 et le retour à 0 changent la
/// génération de la part : un thread de fond qui dort se réveille aussitôt
/// et son report de sommeil repart de zéro.
#[derive(Debug)]
pub struct RealtimeGuard(());

impl RealtimeGuard {
    /// Compte une requête temps réel ; `None` si le kill-switch est coupé.
    pub fn begin() -> Option<Self> {
        if !serve_priority_enabled() {
            return None;
        }
        if REALTIME_ACTIVE.fetch_add(1, AtomicOrdering::AcqRel) == 0 {
            GPU_SHARE_GENERATION.fetch_add(1, AtomicOrdering::Relaxed);
        }
        Some(Self(()))
    }
}

impl Drop for RealtimeGuard {
    fn drop(&mut self) {
        if REALTIME_ACTIVE.fetch_sub(1, AtomicOrdering::AcqRel) == 1 {
            GPU_SHARE_GENERATION.fetch_add(1, AtomicOrdering::Relaxed);
        }
    }
}

/// Marque le thread courant comme servant une requête « fond » jusqu'à la
/// libération, qui rétablit l'état précédent.
#[derive(Debug)]
pub struct BackgroundGuard(bool);

impl BackgroundGuard {
    /// Marque le thread ; `None` si le kill-switch est coupé.
    pub fn begin() -> Option<Self> {
        serve_priority_enabled().then(|| Self(BACKGROUND.replace(true)))
    }
}

impl Drop for BackgroundGuard {
    fn drop(&mut self) {
        BACKGROUND.set(self.0);
    }
}

/// Analyse `--gpu-share` (entier de 10 à 100).
pub fn parse_gpu_share(value: &str) -> Result<u8, String> {
    value
        .parse::<u8>()
        .ok()
        .filter(|v| (MIN_GPU_SHARE..=100).contains(v))
        .ok_or_else(|| format!("--gpu-share doit être un entier de 10 à 100, reçu {value}"))
}

/// Analyse `--max-tok-s` (flottant fini > 0).
pub fn parse_max_tok_s(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| format!("--max-tok-s doit être un flottant > 0, reçu {value}"))
}

/// Sommeil qui ramène un temps GPU occupé `busy_ns` à `share` % de rapport cyclique.
pub(crate) fn duty_sleep_ns(busy_ns: u64, share: u8) -> u64 {
    let share = u128::from(share.clamp(1, 100));
    u64::try_from(u128::from(busy_ns) * (100 - share) / share).unwrap_or(u64::MAX)
}

/// Bornes du sommeil reporté d'un command buffer au suivant : au plus 1 s
/// due (l'ancien plafond par command buffer), au plus 250 ms d'avance.
const DUTY_DEBT_MAX_NS: i64 = 1_000_000_000;
const DUTY_CREDIT_MAX_NS: i64 = 250_000_000;
/// Au-delà de ce délai depuis le dernier command buffer bridé (fin de requête,
/// inactivité), le report est oublié.
const DUTY_DEBT_TTL_NS: u64 = 1_000_000_000;

/// Report du sommeil `--gpu-share` d'un command buffer au suivant, pour un
/// thread : `debt_ns` > 0 reste dû, < 0 a déjà été dormi en trop. Sans ce
/// report, chaque dépassement du sommeil (granularité des timers, coalescence
/// en QoS background) s'ajoutait et la part réelle tombait sous la part visée.
/// Horloge (`now_ns`, monotone) et génération du réglage injectées.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DutyDebt {
    debt_ns: i64,
    generation: u64,
    last_ns: Option<u64>,
}

impl DutyDebt {
    /// Sommeil à faire après `busy_ns` de GPU à la part `share`. Le report
    /// repart de zéro si la génération a changé ou si le dernier command
    /// buffer bridé date de plus de [`DUTY_DEBT_TTL_NS`].
    pub(crate) fn plan(&mut self, now_ns: u64, generation: u64, busy_ns: u64, share: u8) -> u64 {
        let stale = self
            .last_ns
            .is_none_or(|last| now_ns.saturating_sub(last) > DUTY_DEBT_TTL_NS);
        if stale || generation != self.generation {
            self.debt_ns = 0;
            self.generation = generation;
        }
        let due = i64::try_from(duty_sleep_ns(busy_ns, share)).unwrap_or(i64::MAX);
        self.debt_ns = self
            .debt_ns
            .saturating_add(due)
            .clamp(-DUTY_CREDIT_MAX_NS, DUTY_DEBT_MAX_NS);
        self.debt_ns.max(0).unsigned_abs()
    }

    /// Enregistre le sommeil effectif `slept_ns` terminé à `now_ns`. Un
    /// sommeil interrompu par un changement de réglage efface le report.
    pub(crate) fn settle(&mut self, now_ns: u64, slept_ns: u64, interrupted: bool) {
        self.debt_ns = if interrupted {
            0
        } else {
            self.debt_ns
                .saturating_sub(i64::try_from(slept_ns).unwrap_or(i64::MAX))
                .clamp(-DUTY_CREDIT_MAX_NS, DUTY_DEBT_MAX_NS)
        };
        self.last_ns = Some(now_ns);
    }
}

fn decode_min_interval_ns() -> Option<u64> {
    let loaded = DECODE_MIN_INTERVAL_NS.load(AtomicOrdering::Relaxed);
    let nanos = if loaded == DECODE_INTERVAL_UNINITIALIZED_NS {
        let initial = crate::runtime_flags::env_var("SARAGOSSA_RUST_MAX_TOK_S")
            .and_then(|value| value.trim().parse::<f64>().ok())
            .and_then(decode_interval_nanos_for_rate)
            .unwrap_or(0);
        match DECODE_MIN_INTERVAL_NS.compare_exchange(
            DECODE_INTERVAL_UNINITIALIZED_NS,
            initial,
            AtomicOrdering::Relaxed,
            AtomicOrdering::Relaxed,
        ) {
            Ok(_) => initial,
            Err(current) => current,
        }
    } else {
        loaded
    };
    if nanos == 0 || nanos == DECODE_INTERVAL_UNINITIALIZED_NS {
        None
    } else {
        Some(nanos)
    }
}

fn decode_interval_nanos_for_rate(rate: f64) -> Option<u64> {
    if !rate.is_finite() || rate <= 0.0 {
        return None;
    }
    let nanos = 1_000_000_000.0 / rate;
    if !nanos.is_finite() || nanos <= 0.0 {
        return None;
    }
    Some(nanos.round().clamp(1.0, DECODE_INTERVAL_MAX_NS as f64) as u64)
}

/// Active le decode full-attn résident GPU (tranche 1b). **Défaut OFF** : opt-in
/// `SARAGOSSA_RUST_DECODE_RESIDENT=1` tant que non prouvé plus rapide ET correct.
/// Le flag n'est lu qu'au setup post-prefill ;
/// le chemin résident s'active ensuite via la présence de `LayerKvCache::full`.
/// Ce repli 1b reste vivant pour diagnostic et sera retiré avec le split de
/// `decoder/resident.rs`, pas dans le tri des flags DG.
#[cfg(gpu_metal)]
pub(super) fn decode_resident_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_RESIDENT", false))
}

/// Active le decode résident COMPLET (tranche 1c) : tout le forward d'un token
/// en UN command buffer. **Défaut ON**, kill-switch `SARAGOSSA_RUST_DECODE_RESIDENT_FULL=0`.
/// Distinct du flag 1b (`SARAGOSSA_RUST_DECODE_RESIDENT`, qui n'active que l'attention
/// full-attn) pour tester 1c indépendamment ; ils fusionneront à la fin de 1c.
///
/// Bascule justifiée par l'oracle 1c.4 sur le 27B `qwen3_5` (256 tokens greedy) :
/// sortie BYTE-IDENTIQUE vs le per-op, command buffers/token 273 → 1, decode
/// ~10 → ~25 tok/s (×2.3-2.6). Le chemin est tout-ou-rien
/// ([`crate::decoder::CausalDecoder::supports_resident_full_decode`]) :
/// `temperature > 0`,
/// lm_head biaisé ou modèle non supporté retombent automatiquement sur le per-op.
#[cfg(gpu_metal)]
pub(super) fn decode_resident_full_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_RESIDENT_FULL", true))
}

/// Autorise les couches linear-attn dans le decode résident complet. **Défaut
/// ON** après oracle greedy 35B-oQ8 byte-identique vs per-op ; kill-switch
/// `SARAGOSSA_RUST_DECODE_RESIDENT_FULL_LINEAR=0` pour replier sur le per-op.
#[cfg(gpu_metal)]
pub(super) fn decode_resident_full_linear_enabled() -> bool {
    if FORCE_RESIDENT_FULL_LINEAR.load(Ordering::Relaxed) {
        return true;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_RESIDENT_FULL_LINEAR", true))
}

/// Autorise la projection QKV concaténée dans les couches full-attn résidentes.
/// Défaut ON ; kill-switch de diagnostic/tuning pour comparer avec les trois
/// projections séparées sans recompiler.
#[cfg(gpu_metal)]
pub(super) fn decode_resident_full_qkv_concat_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = QKV_CONCAT_TEST_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_RESIDENT_FULL_QKV_CONCAT", true))
}

/// Fusionne rotation de K et append K/V du decode résident en un dispatch
/// (au lieu de trois), aux mêmes bits. Défaut ON ; kill-switch
/// `SARAGOSSA_RUST_DECODE_ROPE_APPEND_KV=0` pour l'A/B.
#[cfg(gpu_metal)]
pub(super) fn decode_resident_rope_append_kv_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = ROPE_APPEND_KV_TEST_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_ROPE_APPEND_KV", true))
}

#[cfg(all(test, gpu_metal))]
thread_local! {
    // Par thread : les tests comparent les chemins fusionné et historique en
    // parallèle (`OnceLock` non réglable dans le processus de test).
    static QKV_CONCAT_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static PREFILL_RESIDENT_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static ROPE_APPEND_KV_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static TTS_TALKER_FUSED_KERNELS_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Force la rotation de K fusionnée à l'append K/V sur ce thread le temps
/// de `run`.
#[cfg(all(test, gpu_metal))]
pub(crate) fn with_rope_append_kv_override<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&ROPE_APPEND_KV_TEST_OVERRIDE, enabled, run)
}

/// Exécute `run` avec `cell` forcé à `Some(enabled)` sur ce thread, puis
/// rétablit le réglage précédent, panique comprise.
#[cfg(all(test, gpu_metal))]
fn with_test_override<R>(
    cell: &'static std::thread::LocalKey<Cell<Option<bool>>>,
    enabled: bool,
    run: impl FnOnce() -> R,
) -> R {
    struct Restore(
        &'static std::thread::LocalKey<Cell<Option<bool>>>,
        Option<bool>,
    );
    impl Drop for Restore {
        fn drop(&mut self) {
            self.0.with(|value| value.set(self.1));
        }
    }
    let _restore = Restore(cell, cell.with(|value| value.replace(Some(enabled))));
    run()
}

/// Force le QKV concaténé résident sur ce thread le temps de `run`.
#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qkv_concat_override<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QKV_CONCAT_TEST_OVERRIDE, enabled, run)
}

#[cfg(gpu_metal)]
pub(super) fn decode_pipeline_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_PIPELINE", true))
}

/// Diagnostics MoE figés au premier accès, actifs par présence même pour "0".
#[cfg(gpu_metal)]
pub(crate) fn moe_coop_skip_gemm() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_var(SNAPSHOT_ABLATION_FLAGS[0]).is_some())
}

#[cfg(gpu_metal)]
pub(crate) fn moe_coop_skip_shared() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_var(SNAPSHOT_ABLATION_FLAGS[1]).is_some())
}

/// Diagnostic C1B (hors chemin prod) : `SARAGOSSA_RUST_ORACLE_DUMP_LOGITS=k` dump sur
/// stderr les `k` plus grands logits (`id:valeur_f32`) à chaque pas de decode
/// résident, pour classer les near-ties bf16 vs une vraie dégradation. Renvoie
/// `None` si l'env est absent, non entier ou nul. Quand actif, le decode résident
/// est forcé en non-pipeliné (une complétion GPU par token pour relire l'état).
#[cfg(gpu_metal)]
pub(super) fn oracle_dump_logits_topk() -> Option<usize> {
    static TOPK: OnceLock<Option<usize>> = OnceLock::new();
    *TOPK.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_ORACLE_DUMP_LOGITS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|k| *k > 0)
    })
}

/// Active le pas duo qmm2 du light-batch (E2.2) : 2 flux dans UN command
/// buffer, projections denses batchées. **Défaut ON** quand le modèle le
/// supporte (gate [`crate::decoder::CausalDecoder::supports_resident_duo`]),
/// kill-switch
/// `SARAGOSSA_RUST_LIGHTBATCH_QMM2=0` → retombe sur le time-slicing E2.1.
#[cfg(gpu_metal)]
pub(super) fn lightbatch_qmm2_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LIGHTBATCH_QMM2", true))
}

/// Active le pas multi-flux dense du light-batch (N flux dans UN command
/// buffer, projections batchées sur N lignes) pour les modèles denses hybrides
/// éligibles (gate [`crate::decoder::CausalDecoder::supports_resident_multi_dense`]).
/// **Défaut OFF** : les projections en lignes dérivent de ~1e-6 par rapport au
/// qmv du solo (near-ties possibles) ; `SARAGOSSA_RUST_LIGHTBATCH_MULTI=1`
/// l'active, sinon le time-slicing E2.1 reste servi.
#[cfg(gpu_metal)]
pub(super) fn lightbatch_multi_dense_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LIGHTBATCH_MULTI", false))
}

/// Active le tail MoE duo du light-batch (E2.3) : router + shared expert
/// batchés qmm2, topk/gathers routés par flux. **Défaut ON** quand les poids
/// MoE sont qmm2-éligibles, kill-switch `SARAGOSSA_RUST_LIGHTBATCH_MOE2=0` →
/// retombe sur le tail MoE par flux (composition solo).
#[cfg(gpu_metal)]
pub(crate) fn lightbatch_moe2_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LIGHTBATCH_MOE2", true))
}

/// Trace le mode effectif du light-batch (duo qmm2 vs time-slicing, MoE duo)
/// sur stderr — diagnostic du repli silencieux (`SARAGOSSA_RUST_TRACE_LIGHTBATCH=1`).
#[cfg(gpu_metal)]
pub(crate) fn trace_lightbatch_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TRACE_LIGHTBATCH", false))
}

/// Priorité du flux principal (light-batch E2.5) : le flux de fond (index > 0)
/// n'est décodé qu'un pas sur N (`SARAGOSSA_RUST_LIGHTBATCH_BG_STRIDE`, défaut 1 =
/// même cadence). N'altère pas la byte-identité par flux (la séquence d'un
/// flux ne dépend que de son propre état, pas de QUAND ses pas s'exécutent).
#[cfg(gpu_metal)]
pub(super) fn lightbatch_background_stride() -> u64 {
    static STRIDE: OnceLock<u64> = OnceLock::new();
    *STRIDE.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_LIGHTBATCH_BG_STRIDE")
            .and_then(|value| value.trim().parse::<u64>().ok())
            .filter(|stride| *stride >= 1)
            .unwrap_or(1)
    })
}

/// Mesure la disjonction d'experts réelle à M=2
/// (`SARAGOSSA_RUST_LIGHTBATCH_EXPERT_STATS=1`, **défaut OFF**) : readback des
/// indices top-k des 2 flux par couche MoE duo, synthèse n(2) en fin de run.
/// Diagnostic pur (readback après wait) — ne change AUCUN résultat ; coût
/// readback non nul → jamais actif en prod ni pendant un bench.
#[cfg(gpu_metal)]
pub(crate) fn lightbatch_expert_stats_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LIGHTBATCH_EXPERT_STATS", false))
}

pub(super) fn profile_layer_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PROFILE_LAYER", false))
}

pub(super) fn prefill_batched_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_BATCH", true))
}

// Défaut ON : routent le prefill des hybrides linéaire+full (qwen3_5_moe) vers le
// chemin batché GPU — couches linear via `linear_attention_cached_batch_resident`,
// couches full via `full_attention_prefill_tail_moe_shared_gated` (attention causale
// batchée GPU + MoE shared rows), MoE batché par lignes. Sans eux le prefill retombe
// tokenwise per-op (`causal_attention` CPU O(seq²)) → 16 tok/s @32k. Avec → ~322 tok/s
// (×20), byte-équivalent. No-op pour les modèles SANS couche linear (30B/27B : déjà
// batchés via les couches full ; le MoE rows n'affecte que les couches linear/le verify).
pub(super) fn prefill_linear_batched_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_LINEAR_BATCH", true))
}

pub(crate) fn prefill_moe_rows_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_MOE_ROWS", true))
}

/// Vérification résidente en lignes des couches full-attn MoE shared
/// (`FullMoe`, Qwen3.5/3.6 MoE) : `SARAGOSSA_RUST_MOE_VERIFY_ROWS=1`. Défaut OFF,
/// sauf tête MTP MoE chargée (`CausalDecoder::moe_verify_rows`) : `None` quand
/// la variable est absente.
/// Sur le 35B, ρ(2) = 1,26 et ρ(3) = 1,36 depuis la queue MoE calquée sur le
/// mono-ligne (1,83 et 1,85 avant, docs/perf/mtp-pairwise.md). Les couches
/// `LinearMoe` restent sous `SARAGOSSA_RUST_PREFILL_MOE_ROWS`, comme avant.
pub(crate) fn moe_verify_rows_override() -> Option<bool> {
    static VALUE: OnceLock<Option<bool>> = OnceLock::new();
    *VALUE.get_or_init(|| {
        env_var("SARAGOSSA_RUST_MOE_VERIFY_ROWS").and_then(|value| env_flag_value(&value))
    })
}

/// Queue MoE de la vérification en lignes (`SARAGOSSA_RUST_MOE_VERIFY_TAIL`) :
/// 0 = chemin batché générique du prefill (11 dispatches, top-k un thread par
/// ligne), 1 = top-k parallèle du mono par ligne seul, 2 (défaut) = structure
/// du mono en 8 dispatches (gate+up partagé fusionné, combine avec partagé).
/// Niveaux gardés comme référence et pour les ablations. NOTE: le niveau 2 est
/// actif par défaut sur les couches `LinearMoe` de toute vérification en lignes
/// (chemin sous `SARAGOSSA_RUST_PREFILL_MOE_ROWS`, défaut ON), pas seulement
/// sous `SARAGOSSA_RUST_MOE_VERIFY_ROWS=1` ; `=0` rend l'ancien chemin.
#[cfg(gpu_metal)]
pub(crate) fn moe_verify_tail_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        env_var("SARAGOSSA_RUST_MOE_VERIFY_TAIL")
            .and_then(|value| value.trim().parse::<u8>().ok())
            .map_or(2, |level| level.min(2))
    })
}

/// Routed u4 gather of the row verify MoE with the slots sorted by expert
/// (`SARAGOSSA_RUST_MOE_SLOT_ORDER`, default on; `=0` keeps the slot order).
/// Same bits either way: only the order of the threadgroups changes.
#[cfg(gpu_metal)]
pub(crate) fn moe_slot_order_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MOE_SLOT_ORDER", true))
}

/// Lignes maximales pour le gate+up+SwiGLU partagé fusionné de la vérification
/// (`SARAGOSSA_RUST_MOE_VERIFY_SHARED_FUSED_MAX_ROWS`) : un threadgroup par ligne
/// relit les poids partagés, au-delà le qmm2/skinny (lecture unique) reprend.
#[cfg(gpu_metal)]
pub(crate) fn moe_verify_shared_fused_max_rows() -> usize {
    static ROWS: OnceLock<usize> = OnceLock::new();
    *ROWS.get_or_init(|| {
        env_var("SARAGOSSA_RUST_MOE_VERIFY_SHARED_FUSED_MAX_ROWS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(16)
    })
}

/// Ablation de diagnostic du pas de vérification résidente
/// (`SARAGOSSA_RUST_VERIFY_SKIP=moe_full,moe_linear,linear_attn,full_layer,head`) :
/// la partie nommée est remplacée par une copie de son entrée (la tête ne rend
/// aucun token), pour attribuer le temps mural par poste. Compilée sous
/// `devtools` (feature par défaut), mais active seulement dans la portée
/// `VerifySkipScope` (tests seulement) que seul le bench de vérification
/// installe : le decode AR, `serve` et les oracles l'ignorent même si la
/// variable est posée.
#[cfg(all(gpu_metal, feature = "devtools"))]
pub(crate) fn verify_skip(part: &str) -> bool {
    static PARTS: OnceLock<Vec<String>> = OnceLock::new();
    VERIFY_SKIP_SCOPE.with(std::cell::Cell::get)
        && PARTS
            .get_or_init(|| {
                let parts: Vec<String> = env_var(SNAPSHOT_ABLATION_FLAGS[2])
                    .map(|list| {
                        list.split(',')
                            .map(|item| item.trim().to_string())
                            .collect()
                    })
                    .unwrap_or_default();
                if !parts.is_empty() {
                    eprintln!(
                        "SARAGOSSA_RUST_VERIFY_SKIP={parts:?} : ablation active, sorties fausses"
                    );
                }
                parts
            })
            .iter()
            .any(|item| item == part)
}

#[cfg(all(gpu_metal, feature = "devtools"))]
thread_local! {
    static VERIFY_SKIP_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Portée où [`verify_skip`] lit `SARAGOSSA_RUST_VERIFY_SKIP` (thread courant,
/// restaurée au drop). Réservée au bench de vérification : compilée pour les
/// tests seulement, aucun binaire ne peut l'installer.
#[cfg(all(gpu_metal, feature = "devtools", test))]
pub(crate) struct VerifySkipScope(bool);

#[cfg(all(gpu_metal, feature = "devtools", test))]
impl VerifySkipScope {
    /// Active l'ablation sur ce thread jusqu'au drop.
    pub(crate) fn install() -> Self {
        Self(VERIFY_SKIP_SCOPE.with(|scope| scope.replace(true)))
    }
}

#[cfg(all(gpu_metal, feature = "devtools", test))]
impl Drop for VerifySkipScope {
    fn drop(&mut self) {
        VERIFY_SKIP_SCOPE.with(|scope| scope.set(self.0));
    }
}

/// Sans devtools, aucune ablation : constante pour que l'appel disparaisse.
#[cfg(all(gpu_metal, not(feature = "devtools")))]
#[inline(always)]
pub(crate) const fn verify_skip(_part: &str) -> bool {
    false
}

/// Drafts par pas de la boucle greedy « lookup seul » (lookup n-grammes sans
/// tête MTP ni drafter, vérification résidente en lignes) :
/// `SARAGOSSA_RUST_LOOKUP_GREEDY=n`, borné à 8 (neuf lignes, limite des captures
/// linéaires en journal). Défaut 0 = désactivé. Exige la vérification en lignes
/// de tout le modèle (MoE : `SARAGOSSA_RUST_MOE_VERIFY_ROWS=1`). CLI seulement :
/// les entrées depuis un état pré-rempli (`serve`) n'ont pas le prompt et
/// gardent le decode habituel. Inactif sous plafond de débit
/// (`SARAGOSSA_RUST_MAX_TOK_S`, `set_decode_max_tokens_per_s`).
///
/// MESURE (2 nov. 2026, Qwen3.6-35B-A3B 4 bits, ABBA 3 paires contre le greedy
/// AR, 400 tokens, sorties identiques à l'AR partout) : T6 (code qui recopie)
/// +19,6 % à 2 drafts, +87 % à 8 ; T0, T1, T2, T7 entre −2,5 et +2,1 %.
pub(crate) fn lookup_greedy_draft_tokens() -> usize {
    #[cfg(test)]
    if let Some(forced) = LOOKUP_GREEDY_OVERRIDE.with(std::cell::Cell::get) {
        return forced.min(8);
    }
    static DRAFT: OnceLock<usize> = OnceLock::new();
    *DRAFT.get_or_init(|| {
        env_var("SARAGOSSA_RUST_LOOKUP_GREEDY")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(0)
            .min(8)
    })
}

/// Source suffixe (SuffixDecoding, `decoder::suffix`) à la place des n-grammes
/// pour les deux lookups (boucle greedy `SARAGOSSA_RUST_LOOKUP_GREEDY` et drafts
/// lookup du MTP `SARAGOSSA_RUST_MTP_LOOKUP_DRAFT`), opt-in :
/// `SARAGOSSA_RUST_SUFFIX_DRAFT=1` (correspondance 4, probabilité 0,1 du papier)
/// ou `=m:p` (correspondance `m`, probabilité cumulée minimale `p` ; `p = 1`
/// coupe le brouillon où les occurrences divergent). Défaut : n-grammes.
pub(crate) fn suffix_draft() -> Option<crate::decoder::SuffixParams> {
    static PARAMS: OnceLock<Option<crate::decoder::SuffixParams>> = OnceLock::new();
    *PARAMS
        .get_or_init(|| env_var("SARAGOSSA_RUST_SUFFIX_DRAFT").and_then(|v| parse_suffix_draft(&v)))
}

fn parse_suffix_draft(value: &str) -> Option<crate::decoder::SuffixParams> {
    let default = crate::decoder::SuffixParams {
        min_match: 4,
        min_prob: 0.1,
    };
    match value.trim().split_once(':') {
        Some((min_match, min_prob)) => Some(crate::decoder::SuffixParams {
            min_match: min_match.trim().parse().ok()?,
            min_prob: min_prob
                .trim()
                .parse::<f32>()
                .ok()
                .filter(|p| (0.0..=1.0).contains(p))?,
        }),
        None => env_flag_value(value)?.then_some(default),
    }
}

#[cfg(test)]
thread_local! {
    static LOOKUP_GREEDY_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Exécute `run` avec `n` drafts de lookup greedy sur ce thread (bench A/B dans
/// un même processus), puis rétablit la valeur précédente.
#[cfg(all(test, feature = "devtools"))]
pub(crate) fn with_lookup_greedy_override<R>(drafts: usize, run: impl FnOnce() -> R) -> R {
    let previous = LOOKUP_GREEDY_OVERRIDE.with(|cell| cell.replace(Some(drafts)));
    let result = run();
    LOOKUP_GREEDY_OVERRIDE.with(|cell| cell.set(previous));
    result
}

pub(super) fn prefill_chunk_size() -> usize {
    static CHUNK: OnceLock<usize> = OnceLock::new();
    *CHUNK.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_PREFILL_CHUNK")
            .or_else(|| crate::runtime_flags::env_var("SARAGOSSA_RUST_PREFILL_STEP_SIZE"))
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(0)
    })
}

/// Active l'attention causale longue batchée du prefill résident (27B/30B,
/// seq > 2048 uniquement ; le 35B garde son chemin propre).
///
/// Défaut ON (décision produit 2026-07-04, politique near-tie actée) : l'ordre
/// de réduction softmax diffère du fallback long → déviation possible de la
/// classe near-tie UNIQUEMENT (dossier C1b sur texte réel : 27B ids identiques
/// à 6,3k/8,8k tokens ; 30B un near-tie à ~4k — marge 0,0084 vs 0,46, texte
/// équivalent — ids identiques à 9,2k). Gain mesuré : 27B @8k 48→268 tok/s
/// (×5,6), 30B @9k réel 13→306 (×23) ; le régime 32k devient exploitable.
/// Kill-switch : `SARAGOSSA_RUST_PREFILL_ATTN_BATCH_LONG=0` (fallback long
/// byte-identique).
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_batch_long_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_ATTN_BATCH_LONG", true))
}

/// Active l'attention causale batchée du prefill résident 30B et 35B sur la
/// fenêtre `257..=2048`.
///
/// Défaut ON (décision produit 2026-07-05, D-NAPRE-2) : le profileur prouve que
/// `causal_attention` est le poste n°1 du 30B à 1k (~85 %) ; même dossier pour
/// le 35B (régression ×2,7 @2k tant qu'il restait sur le `mid` per-query, fix
/// 2026-07-06). Les kernels réutilisés sont les variantes online-softmax déjà
/// qualifiées pour le long (d128 pour le 30B, d256 pour le 35B) ; l'ordre de
/// réduction n'est pas byte-identique au `mid`, donc le flag reste un
/// kill-switch explicite.
/// Kill-switch : `SARAGOSSA_RUST_PREFILL_ATTN_BATCH_MID_30B=0`.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_batch_mid_30b_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_ATTN_BATCH_MID_30B", true))
}

/// Active le prefill causal Steel/NAX d128/d256 sans sinks, pour tout GQA
/// entier. Le nom historique du flag reste le kill-switch global.
///
/// Défaut ON : cette voie reprend le kernel Steel tuilé (Q/K/V en blocs,
/// softmax online par tuile KV, causalité par tuile diagonale) pour remplacer le
/// repli GQA8x4 quand la spécialisation d256 compile sur le GPU courant. Sur le
/// 27B elle remplace le `mid` per-query (257..=2048) et le `batch_long_d256` :
/// attention causale 491 → 20 ms à 732 tokens, 9,2 → 1,6 s à 8,3k (M5 Max),
/// prefill −16 % et −25 %, suites greedy identiques (oracle CPU à 2e-3).
/// Kill-switch dédié : `SARAGOSSA_RUST_PREFILL_ATTN_STEEL_D256=0`.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_steel_d256_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_ATTN_STEEL_D256", true))
}

/// Attention causale d128/d256 du prefill sans sinks, pour tout GQA entier, sur les
/// accélérateurs neuronaux : kernels NAX de MLX (plein d128, dsplit d256),
/// Q/K/V bf16, accumulation f32. Défaut d256 ON depuis le 2026-10-23
/// (M5 Max, 27B) : attention 26,6 → 6,7 s
/// à 32k, TTFT 83 → 63 s ; oracle CPU 2,05e-3. Textes greedy identiques sur 4
/// contextes sur 7 (4k-32k), les 3 autres divergent sur un near-tie (marges
/// 0,0001-0,011 contre 2,3 en médiane), même politique que le `batch_long`.
/// Kill-switch `SARAGOSSA_RUST_PREFILL_ATTN_NAX=0` (Steel f32 en d256, naïf
/// en d128). La variante d128 compile avec 302=false ; même tolérance oracle
/// de 1e-3 à entrées bf16 que le d256. Identité greedy d128 non qualifiée
/// faute de modèle local.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_nax_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_ATTN_NAX", true))
}

/// Attention des couches pleines flint (sinks, sans fenêtre, d128) sur les
/// accélérateurs neuronaux quand le K/V de prefill est stocké en bf16 (≥ 16k
/// par morceaux) : NAX de MLX avec sinks f32, Q converti en bf16, sortie f32.
/// Défaut ON pour le gain, pas pour la précision. Mesuré le 2026-10-30
/// (M5 Max, flint-int4) : attention pleine 9,2-10,1 → 2,1-2,4 s et prefill
/// 38,9-44,3 → 31,0-33,0 s à 29 201 tokens (ABBA) ; 41,3 → 10,3 s et
/// 109,1 → 76,6 s (−30 %) à 58 829 tokens. À entrées bf16 égales, écart de
/// 1,1e-4 au CPU et au Steel bf16 (`prefill_sink_nax_matches_steel_and_cpu`),
/// dû à P arrondi en bf16 et à Q converti. Dérive totale contre le K/V f32 à
/// 16 400 tokens (`flint_int4_prefill_kv_bf16_store_drift`) : NAX max 5,44
/// et pire moyenne 0,86 (ligne 3280), contre 2,02 et 0,34 pour le Steel
/// bf16 : le NAX l'augmente (×2,7 sur la pire ligne), sous l'écart propre de
/// mlx bf16 à mlx f32 (17 et 2,6), argmax 18/18 et greedy identique. Si le
/// pipeline ne compile pas (MPP absent avant macOS 26), repli sur le Steel
/// d128 bf16. Kill-switch `SARAGOSSA_RUST_PREFILL_ATTN_NAX_SINKS=0`.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_nax_sinks_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_ATTN_NAX_SINKS", true))
}

/// Attention des couches glissantes flint (sinks, fenêtre de 513, d128, K/V
/// bf16) par le NAX d128 avec fenêtre (constante 305) au lieu du naïf bf16
/// `attention_prefill_sink_bf16`. Un K/V f32 (prompt sous le seuil du
/// stockage bf16) garde le naïf f32. Indépendant de
/// [`prefill_attn_nax_sinks_enabled`]. Mesuré le 2026-10-31 (M5 Max,
/// flint-int4, sections de profil) : couches glissantes 2,40 → 0,38 s et
/// prefill 17,7 → 15,7 s à 29 201 tokens (deux passes de chaque),
/// 5,13 → 0,79 s et 41,5 → 37,3 s à 58 829 tokens. À entrées bf16 égales,
/// écart ≤ 1,1e-4 au CPU et au naïf bf16
/// (`prefill_sink_nax_window_matches_naive_and_cpu`). Dérive contre le naïf
/// bf16 à 16 400 tokens (`flint_int4_prefill_nax_window_drift`) : max 3,57
/// et pire moyenne 0,34 sur les logits, argmax 18/18, greedy identique.
/// Kill-switch
/// `SARAGOSSA_RUST_PREFILL_ATTN_NAX_WINDOW=0`.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_nax_window_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_ATTN_NAX_WINDOW", true))
}

/// Attention full en lignes de la vérification (MTP, lookup, DFlash) sur les
/// accélérateurs neuronaux (défaut ON depuis le 2026-11-02, mesures des 1er
/// et 2 nov., kill-switch `SARAGOSSA_RUST_VERIFY_ROWS_NAX=0`) : le préfixe
/// passe par le NAX du prefill en split-K (Q packé en bf16, une tuile par
/// tête KV), la diagonale et la fusion par un kernel scalaire. Périmètre :
/// d128/d256, KV bf16 dense, sans fenêtre ni sinks, longueur ≥ seuil du
/// 2-passes et ≥ [`verify_rows_nax_min_len`], au moins 2 lignes (à 1 ligne le 2-passes,
/// limité par la bande passante, reste plus rapide). Hors périmètre, ou si
/// le NAX ne compile pas, repli sur le 2-passes en lignes. Attention seule
/// (bench `bench_rows_attention_long_context`, 16 couches, M5 Max) à 32k :
/// 2 lignes 7,5 → 6,7 ms, 3 lignes 10,0 → 6,8, 8 lignes 24,6 → 7,4 ; à 64k,
/// 8 lignes 48,1 → 12,8 ms. De bout en bout (27B, 400 tokens greedy, même
/// binaire, 2026-11-01) : DFlash code 32k 37,7 → 46,2 tok/s (vérification
/// 86 → 68 ms par tour), prose 32k 34,9 → 44,2, code 64k 18,5 → 28,8
/// (117 → 73 ms) ; MTP 39,8 → 40,3, 37,1 → 38,1 et 28,4 → 30,5 tok/s.
/// Textes identiques dans les 6 cas. Écart à l'oracle CPU f64 à entrées
/// égales ≤ 2,3e-5 (`verify_rows_nax_matches_cpu_oracle`) ; flag actif, le
/// chemin en lignes n'est plus bit-identique à la boucle par ligne.
/// Matrice serve (MTP, 27B 4 bits, même binaire, flag 0 → 1) : intégrité
/// 4/4 dans les 12 runs 32k/64k/115k × 2 contextes, TTFT inchangé, decode
/// 32k 33,9 → 34,4 et 32,7 → 33,9, 64k 27,4 → 29,5 et 26,9 → 28,6, 115k
/// 21,6 → 24,0 et 22,9 → 25,1 tok/s ; textes identiques dans 4 cas, les deux
/// autres divergent après ~670 caractères sur un quasi-ex aequo.
/// Sous [`verify_rows_nax_min_len`] (16k), le 2-passes reste en place : le MTP
/// échantillonné à 4k y perdait jusqu'à 7 %. Lookup non mesuré à part.
#[cfg(gpu_metal)]
pub(crate) fn verify_rows_nax_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_VERIFY_ROWS_NAX", true))
}

/// Préfixe NAX en lignes pour les vérifications **greedy**
/// (`SARAGOSSA_RUST_VERIFY_ROWS_NAX_GREEDY`, défaut ON, comportement
/// inchangé). Coupé, une vérification greedy (tête argmax, cycles MTP
/// fusionnés) garde le 2-passes en lignes, bit-identique au pas mono-ligne,
/// tandis que l'échantillonné garde le NAX. La politique est posée par
/// requête (portée `install_verify_greedy_scope` à l'encodage), pas par
/// variable d'environnement. Coût attendu d'après les mesures du 1er nov.
/// ci-dessus : DFlash greedy −18 à −36 % à partir de 32k, MTP −1 à −7 %.
#[cfg(gpu_metal)]
pub(crate) fn verify_rows_nax_greedy_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_VERIFY_ROWS_NAX_GREEDY", true))
}

/// Vérification greedy stricte (`SARAGOSSA_RUST_VERIFY_STRICT=1`, défaut OFF) :
/// sous la portée greedy, chaque ligne vérifiée rend les bits du pas mono-ligne.
/// Le préfixe NAX en lignes est coupé et les matmuls u4 gs64 de 3 à 16 lignes
/// passent par le qmv-T exact au lieu du skinny (MMA bf16 hi+lo, non exact dès
/// 5 lignes). Sans `SARAGOSSA_RUST_DFLASH_TREE`, l'arbre DFlash greedy passe à B = 3
/// ([`DFLASH_TREE_STRICT_DEFAULT_BUDGET`]). Le défaut reste le chemin rapide, à
/// identité greedy approchée.
#[cfg(gpu_metal)]
pub(crate) fn verify_strict_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_VERIFY_STRICT", false))
}

/// Contexte minimal du préfixe NAX en lignes
/// (`SARAGOSSA_RUST_VERIFY_ROWS_NAX_MIN_LEN`, défaut 16384, le seuil greedy
/// bf16) : MTP échantillonné à 4k (KV bf16 dès le prompt court, même binaire,
/// 2026-11-02) code 47,4/45,0 → 44,1/41,7 tok/s, prose inchangée ; le gain
/// n'est mesuré qu'à partir de 32k. Le 2-passes reste en deçà.
#[cfg(gpu_metal)]
pub(crate) fn verify_rows_nax_min_len() -> usize {
    static TOKENS: OnceLock<usize> = OnceLock::new();
    *TOKENS.get_or_init(|| {
        env_var("SARAGOSSA_RUST_VERIFY_ROWS_NAX_MIN_LEN")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(16 * 1024)
    })
}

/// Nombre visé de blocs split-K du préfixe NAX en lignes
/// (`SARAGOSSA_RUST_VERIFY_ROWS_NAX_BLOCKS`, défaut 128) : assez de
/// threadgroups pour remplir le GPU, sans que les partiels f32 pèsent autant
/// que le K/V relu (25 Mo contre 128 Mo de K/V par couche à 32k, 8 lignes).
/// Mesuré le 2026-11-01 (M5 Max, 24/4 têtes d256, 16 couches, 8 lignes) :
/// 32 → 8,45 ms, 64 → 7,62, 128 → 7,43, 256 → 8,59 à 32k ; 128 aussi le
/// meilleur à 64k (12,8 ms).
#[cfg(gpu_metal)]
pub(crate) fn verify_rows_nax_blocks() -> usize {
    static BLOCKS: OnceLock<usize> = OnceLock::new();
    *BLOCKS.get_or_init(|| {
        env_var("SARAGOSSA_RUST_VERIFY_ROWS_NAX_BLOCKS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|blocks| *blocks > 0)
            .unwrap_or(128)
    })
}

/// Ordre de la grille du NAX d256 : `SARAGOSSA_RUST_PREFILL_ATTN_NAX_GRID` =
/// `head` (défaut, `(H, NQ)`, la tête la plus rapide : les têtes Q d'un groupe
/// KV partent côte à côte et partagent les tuiles K/V en cache) ou `seq`
/// (`(NQ, H)`, ancien ordre). Calcul par threadgroup identique, sortie
/// bit-identique (`nax_d256_head_major_grid_is_bit_identical`). Mesuré sur le
/// 27B : TTFT 256k 756,4 → 750,0 s, neutre à 64k, textes identiques.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_nax_head_major() -> bool {
    static HEAD: OnceLock<bool> = OnceLock::new();
    *HEAD.get_or_init(|| {
        !env_var("SARAGOSSA_RUST_PREFILL_ATTN_NAX_GRID")
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("seq"))
    })
}

/// Tuilage du NAX d256 : `SARAGOSSA_RUST_PREFILL_ATTN_NAX_VARIANT` = `bq64`
/// (défaut, BQ=64 BK=32), `bk64` (BK=64) ou `bq128` (BQ=128, WM=8) ; toute
/// autre valeur garde `bq64`. Écarts à l'oracle CPU et à `bq64` mesurés par
/// `nax_d256_variants_match_cpu_oracle`. Écartés au bench 64k du 27B : `bk64`
/// +27 % de TTFT et texte différent, `bq128` +1 %.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_nax_variant() -> Option<&'static str> {
    static VARIANT: OnceLock<Option<String>> = OnceLock::new();
    VARIANT
        .get_or_init(|| {
            env_var("SARAGOSSA_RUST_PREFILL_ATTN_NAX_VARIANT")
                .map(|value| value.trim().to_ascii_lowercase())
        })
        .as_deref()
}

/// Miroir bf16 persistant du K/V full-attention pendant le prefill résident
/// par morceaux : `SARAGOSSA_RUST_PREFILL_KV_BF16_MIRROR=1` ne convertit que
/// les lignes nouvelles au lieu de tout le préfixe à chaque morceau (~1,7 To
/// de trafic à 256k). Même conversion après RoPE : sorties et K/V
/// bit-identiques (`prefill_resident_chunked_matches_single_chunk`). Coûte
/// 1 Gio par couche full-attention à 256k sur le 27B (16 Gio) pour un gain
/// mesuré de 3,4 s sur 750 s à 256k, neutre à 64k : reste opt-in.
#[cfg(gpu_metal)]
pub(crate) fn prefill_kv_bf16_mirror_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_KV_BF16_MIRROR", false))
}

/// Stocke en bf16 le K/V full-attention du prefill résident par morceaux,
/// au lieu du f32. Seulement si le NAX causal (d256, ou d128 sans sinks) lit
/// déjà ce K/V en bf16 et que
/// l'arène de decode sera bf16 (prompt ≥ [`kv_bf16_greedy_min_tokens`], ni
/// `SARAGOSSA_RUST_KV_BF16=0` ni KV quantifié) : sorties du prefill et arène
/// bit-identiques, 2 octets au lieu de 4 par valeur. Défaut ON depuis le
/// 2026-10-29 (serve AR, M5 Max, 27B 4 bits, empreinte `footprint`) : pic
/// 32k 25 → 23 Go, 115k 41 → 34 Go, 256k 67 → 51 Go ; TTFT et decode
/// inchangés au bruit près, textes identiques. Les lecteurs f32 (attention
/// CPU de repli, arène f32 d'une queue de moins de
/// [`prefix_extend_resident_min_tokens`] tokens ou boucle DFlash CPU) voient alors le
/// préfixe arrondi ; l'attention CPU élargit alors tout le KV à chaque token.
/// Les couches à sinks (flint) n'y entrent qu'avec
/// [`flint_prefill_kv_bf16_store_enabled`].
/// Kill-switch `SARAGOSSA_RUST_PREFILL_KV_BF16_STORE=0`.
#[cfg(gpu_metal)]
pub(crate) fn prefill_kv_bf16_store_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_KV_BF16_STORE", true))
}

/// Étend le stockage bf16 du K/V de prefill
/// ([`prefill_kv_bf16_store_enabled`], qui reste un kill-switch global) aux
/// modèles à sinks (flint), lus par les jumeaux bf16 des kernels à sinks ;
/// l'arène de decode adopte alors ce K/V au lieu de le recopier. Contrairement
/// au NAX, qui lisait déjà ces octets en bf16, l'arrondi change les K/V lus,
/// le morceau courant compris : le greedy peut diverger sur des quasi-égalités
/// (5 prompts de 32k à 64k, divergences de formulation dans le raisonnement).
/// Mesuré le 2026-10-30 en serve sur flint-int4, 7 contextes de 32k à 115k :
/// intégrité 4/4 partout comme en f32, pic 31 → 26 Go à 32k, 39 → 30 Go à
/// 64k, 52 → 35 Go à 115k, TTFT −3 à −8 %, decode inchangé. Écarts de logits
/// cités par `flint_int4_prefill_kv_bf16_store_drift`.
///
/// One flag for every family: `SARAGOSSA_RUST_PREFILL_KV_BF16_STORE=0` turns
/// it off everywhere. The deprecated `SARAGOSSA_RUST_FLINT_PREFILL_KV_BF16_STORE`
/// still turns off the sinks models only.
#[cfg(gpu_metal)]
pub(crate) fn flint_prefill_kv_bf16_store_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        family_alias(
            "SARAGOSSA_RUST_FLINT_PREFILL_KV_BF16_STORE",
            "SARAGOSSA_RUST_PREFILL_KV_BF16_STORE",
        )
        .unwrap_or(true)
    })
}

/// GEMM NA u4 tuilé bf16×3 pour les petites projections de flint (expert
/// partagé 2048↔1024, k/v 2048→512) au prefill, au lieu du qmv f32. Le
/// plancher 2048 reste en place pour Qwen et Gemma.
///
/// Active par défaut (bf16×3).
/// NOTE: Mesuré le 31 oct. 2026 sur flint-int4 (M5 Max). Prefill seul : 32k
/// 15,6 → 10,7 s, 64k 38,4 → 28,7 s. Serve, même binaire, flag 0 puis 1 :
/// TTFT 32k 13,2 / 13,7 / 16,0 → 9,9 / 11,5 / 11,4 s, 64k 35,8 → 27,0 s,
/// 115k 77,9 → 62,1 s, intégrité 4/4 sur les six contextes, decode et pic
/// mémoire inchangés. Le bf16×3 colle à la référence f32 (écart relatif
/// ~5e-7) ; oracle mlx du prompt long 2,32 / 0,33 au pire contre 2,51 / 0,42
/// pour le qmv (11,8 / 1,92 avec l'ancien GEMM bf16). Le greedy de code 16k
/// change au premier token, une quasi-égalité (marge 0,40) que le qmv seul
/// tranche aussi autrement avec des morceaux de prefill de 2048 au lieu de
/// 4096.
///
/// Petites projections u4 sous le plancher (512 au lieu de 2048) servies par
/// le GEMM NA tuilé à lhs f32 scindé, pour les Qwen et Gemma
/// (`SARAGOSSA_RUST_QWEN_SMALL_NAX_GEMM`). Au prefill du 35B-A3B, l'expert
/// partagé (2048→512→2048) et k/v (2048→512) quittent le qmv ligne à ligne.
///
/// Défaut bf16×4 sur les Qwen MoE seuls (`qwen_moe`), désactivé ailleurs.
/// `=0` coupe, `=1` ou `=x4` force le bf16×4 (lo·lo compris), `=x3` le
/// bf16×3. Mesures 35B-A3B (M5 Max, 2026-11-20, docs/perf/qwen-small-nax-gemm.md) :
/// prefill 4096 1082 → 907 ms et 16384 5020 → 4223 ms (ABBA ×3), KL corpus
/// 0,01037 → 0,01003, Δ apparié −3,3 % d'IC95 [−0,0020 ; +0,0013], dans le
/// bruit des perturbations neutres (−6 % à +13 %).
///
/// One flag for every family, `SARAGOSSA_RUST_SMALL_NAX_GEMM=0|1|x3|x4`, with
/// a per-family default: bf16×3 on Flint, bf16×4 on Qwen MoE, off elsewhere.
/// `=1` picks the family variant (bf16×4 where the family has none). The
/// deprecated `SARAGOSSA_RUST_FLINT_SMALL_NAX_GEMM` (Flint) and
/// `SARAGOSSA_RUST_QWEN_SMALL_NAX_GEMM` (every other family) still apply to
/// their own families when the canonical name is unset.
#[cfg(gpu_metal)]
pub(crate) fn small_nax_gemm(family: SmallNaxFamily) -> Option<SmallNaxGemm> {
    const CANONICAL: &str = "SARAGOSSA_RUST_SMALL_NAX_GEMM";
    const FLINT: &str = "SARAGOSSA_RUST_FLINT_SMALL_NAX_GEMM";
    const QWEN: &str = "SARAGOSSA_RUST_QWEN_SMALL_NAX_GEMM";
    static CANONICAL_VALUE: OnceLock<Option<String>> = OnceLock::new();
    static FLINT_VALUE: OnceLock<Option<bool>> = OnceLock::new();
    static QWEN_VALUE: OnceLock<Option<String>> = OnceLock::new();
    let default = match family {
        SmallNaxFamily::Flint => Some(SmallNaxGemm::X3),
        SmallNaxFamily::QwenMoe => Some(SmallNaxGemm::X4),
        SmallNaxFamily::Other => None,
    };
    if let Some(value) = CANONICAL_VALUE.get_or_init(|| env_var(CANONICAL)) {
        return parse_small_nax_gemm(value, default);
    }
    if family == SmallNaxFamily::Flint {
        // The old Flint switch was a plain boolean: `x3`/`x4` meant the default.
        let enabled = FLINT_VALUE
            .get_or_init(|| family_alias(FLINT, CANONICAL))
            .unwrap_or(true);
        return enabled.then_some(SmallNaxGemm::X3);
    }
    let legacy = QWEN_VALUE.get_or_init(|| {
        let value = env_var(QWEN)?;
        warn_legacy_env_once(QWEN, CANONICAL);
        Some(value)
    });
    match legacy {
        Some(value) => parse_small_nax_gemm(value, default),
        None => default,
    }
}

/// `x3`/`x4` pick a variant, `1` the family one (bf16×4 if the family has
/// none), `0` turns it off, anything else keeps the family default.
#[cfg(gpu_metal)]
fn parse_small_nax_gemm(value: &str, default: Option<SmallNaxGemm>) -> Option<SmallNaxGemm> {
    let value = value.trim();
    if value.eq_ignore_ascii_case("x3") {
        Some(SmallNaxGemm::X3)
    } else if value.eq_ignore_ascii_case("x4") {
        Some(SmallNaxGemm::X4)
    } else {
        match env_flag_value(value) {
            Some(true) => Some(default.unwrap_or(SmallNaxGemm::X4)),
            Some(false) => None,
            None => default,
        }
    }
}

/// Model family that sets the default of [`small_nax_gemm`].
#[cfg(gpu_metal)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SmallNaxFamily {
    /// Learned sinks and an ungated shared expert.
    Flint,
    /// Qwen with routed experts.
    QwenMoe,
    /// Dense Qwen, Gemma and the rest.
    Other,
}

/// Variante du GEMM tuilé u4 à lhs f32 scindé hi + lo.
#[cfg(gpu_metal)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SmallNaxGemm {
    /// hi·hi + hi·lo + lo·hi (lo·lo abandonné, ~2⁻¹⁶).
    X3,
    /// Les quatre produits.
    X4,
}

/// GEMM NA u4 tuilé bf16×3, au lieu du qmv f32, pour les seules projections
/// k/v des couches full-attention du modèle cible quand c'est un Qwen dense
/// (sans experts ni sinks) à k/v 5120→1024 en u4 gs64, comme Qwen3.8 27B.
/// L'autorisation suit l'identité des poids k/v, pas leur forme : tête MTP,
/// drafter DFlash, beta/alpha et experts partagés de Qwen 30B et Qwen3-Next
/// gardent le qmv. Seul le chemin owned (prefill cible) la consulte.
///
/// Actif par défaut, kill-switch `SARAGOSSA_RUST_QWEN_KV_NAX_X3=0`.
/// NOTE: Mesuré le 31 oct. 2026 sur Qwen3.8-27B-4bit (M5 Max), prefill seul
/// 32k : section qkv 4,0 → 2,3-2,4 s ; prefill 53,6 → 51,5 s en moyenne sur
/// trois paires sans profil (bruit ±1,5 s). Le bf16×3 colle à la référence
/// f64 (écart relatif 1,7e-7). Greedy 128 tokens identiques à 4k et 16k ; à
/// 32k, divergence au pas 17 sur une quasi-égalité (marge qmv 0,013, dérive
/// du pas 0,09), dérive max 1,32 et argmax forcé 127/128. Le qmv seul est
/// bit-identique entre morceaux de 4096 et 2048 : ce bruit ne situe rien ici.
#[cfg(gpu_metal)]
pub(crate) fn qwen_kv_nax_x3_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_QWEN_KV_NAX_X3", true))
}

/// K/V des couches glissantes à sinks (flint) borné à leur fenêtre : le
/// prefill résident ne garde que les `window` dernières lignes de chaque
/// couche fenêtrée (buffer de `2 × window + morceau` lignes, queue recopiée
/// entre morceaux, base absolue tenue côté hôte), et le cache CPU, ses
/// snapshots et l'arène de decode n'en tiennent que la queue. Les kernels
/// lisent les mêmes lignes dans le même ordre : sortie bit-identique au K/V
/// plein, en f32 comme en bf16. Sur flint-int4 (35 couches glissantes), le
/// K/V bf16 retenu passe de ≈ 7,7 Gio à ≈ 0,3 Gio à 115k tokens.
/// Kill-switch `SARAGOSSA_RUST_FLINT_WINDOW_KV=0`.
#[cfg(gpu_metal)]
pub(crate) fn flint_window_kv_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_FLINT_WINDOW_KV", true))
}

/// Suffixe minimal (tokens) pour prolonger un préfixe en cache par le prefill
/// résident par morceaux plutôt que par l'extension en lignes. Mesuré le
/// 2026-10-25 (serve AR, 27B 4 bits, préfixe ~10k) : égalité jusqu'à 16 tokens
/// (recopie du KV du préfixe vers le GPU), puis 342 contre 372 ms à 32, 450
/// contre 591 ms à 128 et 5,7 contre 12,4 s à 3,5k.
/// `SARAGOSSA_RUST_PREFIX_EXTEND_RESIDENT_MIN`.
#[cfg(gpu_metal)]
pub(crate) fn prefix_extend_resident_min_tokens() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        env_var("SARAGOSSA_RUST_PREFIX_EXTEND_RESIDENT_MIN")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(32)
    })
}

/// Réglage `SARAGOSSA_RUST_PREFIX_ALIGN` des reprises du prefill résident.
/// `None` : alignement automatique, choisi par modèle
/// ([`prefix_align_for_model`]). `Some(None)` : coupé (`0`), reprises à la
/// longueur exacte du préfixe (écart au near-tie près). `Some(Some(n))` :
/// alignement explicite, multiple de 16. Une valeur invalide avertit une fois
/// sur stderr et garde le choix automatique.
fn prefix_align_setting() -> Option<Option<usize>> {
    #[cfg(test)]
    if let Some(align) = PREFIX_ALIGN_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return Some(align);
    }
    static SETTING: OnceLock<Option<Option<usize>>> = OnceLock::new();
    *SETTING.get_or_init(|| {
        match env_var("SARAGOSSA_RUST_PREFIX_ALIGN")
            .as_deref()
            .map(str::trim)
        {
            None | Some("" | "1" | "true" | "on" | "auto") => None,
            Some("0" | "false" | "off") => Some(None),
            Some(value) => match value
                .parse::<usize>()
                .ok()
                .filter(|rows| *rows >= 16 && rows % 16 == 0)
            {
                Some(rows) => Some(Some(rows)),
                None => {
                    // Lu une seule fois (OnceLock) : l'avertissement l'est aussi.
                    use std::io::Write as _;
                    let _ = writeln!(
                        std::io::stderr(),
                        "saragossa: SARAGOSSA_RUST_PREFIX_ALIGN={value:?} invalide \
                         (0, ou multiple de 16 d'au moins 16) : alignement automatique"
                    );
                    None
                }
            },
        }
    })
}

/// Alignement et queue minimale (tokens) des frontières de morceaux du
/// prefill résident : 64 et 64, sauf alignement coupé. Un multiple de 64 est
/// aussi aligné pour un modèle à 16.
#[must_use]
pub fn prefix_align() -> Option<(usize, usize)> {
    match prefix_align_setting() {
        Some(None) => None,
        _ => Some((PREFIX_ALIGN_ROWS, PREFIX_ALIGN_ROWS)),
    }
}

/// Alignement et queue minimale (tokens) des reprises du cache de préfixe et
/// des blocs de serve pour un modèle. Le gated delta NAX découpe la récurrence
/// en blocs de 16 depuis le début de chaque appel, et les GEMM changent de
/// noyau sous 32 (quantifié) ou 64 (dense bf16, `dense_bf16_gemm`) lignes :
/// une reprise alignée suivie d'au moins `tail` lignes calcule chaque position
/// avec les mêmes noyaux, dans le même ordre, que le prefill à froid. Auto :
/// (64, 64) si une projection dense bf16 prend le GEMM, (16, 32) sinon ; une
/// valeur explicite `n` donne (n, max(n, 32)).
#[must_use]
pub fn prefix_align_for_model(dense_bf16_gemm: bool) -> Option<(usize, usize)> {
    let align = match prefix_align_setting() {
        Some(explicit) => explicit?,
        None if dense_bf16_gemm => PREFIX_ALIGN_ROWS,
        None => 16,
    };
    Some((align, align.max(if dense_bf16_gemm { 64 } else { 32 })))
}

#[cfg(test)]
thread_local! {
    static PREFIX_ALIGN_TEST_OVERRIDE: std::cell::Cell<Option<Option<usize>>> =
        const { std::cell::Cell::new(None) };
}

/// Exécute `run` avec l'alignement `align` (`None` : reprises à la longueur
/// exacte, comme `SARAGOSSA_RUST_PREFIX_ALIGN=0`) sur le thread courant.
#[cfg(test)]
pub(crate) fn with_prefix_align_for_test<R>(align: Option<usize>, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<Option<usize>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PREFIX_ALIGN_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(PREFIX_ALIGN_TEST_OVERRIDE.with(|cell| cell.replace(Some(align))));
    run()
}

/// Alignement par défaut de [`prefix_align`].
pub const PREFIX_ALIGN_ROWS: usize = 64;

/// Récurrence gated delta du prefill linéaire (16/48 têtes, dk = dv =
/// 128, état f32) sur les accélérateurs neuronaux : noyau
/// `gated_delta_fused_nax` de MLX figé. Défaut ON depuis le 2026-10-25 (M5 Max,
/// 27B 4 bits) : prefill 32k 588-598 → 630-651 tok/s, TTFT serve 32k 55,8 →
/// 52,2 s ; oracle naïf 3,8e-4. Textes greedy AR identiques à 16k et 32k, celui
/// de 8k diverge au 1 775e caractère sur 1 783 (fin de phrase, near-tie
/// présumé). Kill-switch `SARAGOSSA_RUST_PREFILL_LINEAR_NAX=0` (retour au
/// séquentiel). Le cas 16/32 exige aussi `SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=1`.
#[cfg(gpu_metal)]
pub(crate) fn prefill_linear_nax_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_LINEAR_NAX", true))
}

/// Active le gated delta NAX expérimental hk16/hv32, dk = dv = 128, état f32.
/// Opt-in `SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=1`, défaut OFF : sur le 35B
/// à 4 709 tokens, KL forcée 2,3e-3 et accord top-1 98,4 % contre main,
/// avec divergence greedy malgré les oracles synthétiques. Le remède
/// d'identité reste à l'étude (docs/perf/moe-bm32-hv32.md).
/// Le kill-switch global `SARAGOSSA_RUST_PREFILL_LINEAR_NAX=0` reste prioritaire.
#[cfg(gpu_metal)]
pub(crate) fn gated_delta_nax_hv32_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    prefill_linear_nax_enabled()
        && *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_GATED_DELTA_NAX_HV32", false))
}

/// Émet le premier token MTP au retour du prefill, avant la mise en place des
/// arènes (`SARAGOSSA_RUST_MTP_EARLY_FIRST_TOKEN=0` pour l'émettre après le
/// premier cycle). Le semis intégré au prefill est déjà terminé ; sur le
/// chemin de repli, l'émission précède aussi le semis de l'historique.
pub(crate) fn mtp_early_first_token_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_EARLY_FIRST_TOKEN", true))
}

/// Sème l'historique MTP committed sur GPU, dans le prefill par morceaux ou
/// dans un command buffer par bloc sur le chemin de repli
/// (`SARAGOSSA_RUST_MTP_SEED_GPU=0` pour le chemin CPU, qui reste l'oracle).
#[cfg(gpu_metal)]
pub(crate) fn mtp_seed_gpu_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_SEED_GPU", true))
}

/// Garde le K/V d'un prefill résident complet dans ses buffers GPU partagés,
/// relus en place par le cache CPU et copiés sur GPU vers l'arène de decode
/// (`SARAGOSSA_RUST_PREFILL_KV_SHARED=0` pour la relecture vers des `Vec`).
#[cfg(gpu_metal)]
pub(crate) fn prefill_kv_shared_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_KV_SHARED", true))
}

/// QMV bf16 à lectures vectorisées et transposition threadgroup, identique au
/// bit au qmv par ligne. Actif par défaut ; `SARAGOSSA_RUST_DENSE_BF16_QMV_STAGE=0` rend l'ancien noyau.
#[cfg(gpu_metal)]
pub(crate) fn dense_bf16_qmv_stage_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DENSE_BF16_QMV_STAGE", true))
}

/// qmv bf16 en lignes : sous le plancher du GEMM (vérification MTP/DFlash),
/// chaque bloc de poids chargé sert 16 lignes d'activation au lieu d'être relu
/// par ligne. Même arithmétique par ligne que le qmv à blocs (égalité au bit,
/// test `dense_bf16_qmv_stage_rows_matches_stage_bitwise`). Actif par défaut ;
/// `SARAGOSSA_RUST_DENSE_BF16_QMV_ROWS=0` rend une relecture par ligne.
#[cfg(gpu_metal)]
pub(crate) fn dense_bf16_qmv_rows_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DENSE_BF16_QMV_ROWS", true))
}

#[cfg(gpu_metal)]
thread_local! {
    static DENSE_BF16_X1_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// GEMM matmul2d bf16 à un seul produit sur les poids bf16 denses :
/// l'activation est arrondie une fois en bf16 au lieu d'être scindée hi + lo,
/// deux fois moins de MMA (prefill 27B BF16 −36 à −44 %, KL moyen ≤ 3e-5,
/// docs/perf/prefill-bf16.md). Change l'arithmétique (voir
/// docs/perf/greedy-identity.md). Par défaut, seulement dans la portée
/// [`DenseBf16X1Scope`] : couches du prefill résident d'un LLM Qwen
/// dense entièrement bf16. `SARAGOSSA_RUST_DENSE_BF16_GEMM_X1=1` le force
/// partout (tête MTP, drafter, Gemma, tenseurs bf16 des modèles quantifiés,
/// decode et vérification si le plancher M descend sous 64) ; `=0` le coupe
/// partout (GEMM hi + lo).
#[cfg(gpu_metal)]
pub(crate) fn dense_bf16_gemm_x1_enabled() -> bool {
    static FORCED: OnceLock<Option<bool>> = OnceLock::new();
    FORCED
        .get_or_init(|| {
            env_var("SARAGOSSA_RUST_DENSE_BF16_GEMM_X1").and_then(|v| env_flag_value(&v))
        })
        .unwrap_or_else(|| DENSE_BF16_X1_SCOPE.with(std::cell::Cell::get))
}

/// Portée par défaut du GEMM bf16 à un produit, refermée au `drop`.
#[cfg(gpu_metal)]
pub(crate) struct DenseBf16X1Scope(bool);

#[cfg(gpu_metal)]
impl DenseBf16X1Scope {
    /// Ouvre (ou ferme, avec `false`) la portée sur ce thread.
    pub(crate) fn enter(enabled: bool) -> Self {
        Self(DENSE_BF16_X1_SCOPE.with(|value| value.replace(enabled)))
    }
}

#[cfg(gpu_metal)]
impl Drop for DenseBf16X1Scope {
    fn drop(&mut self) {
        DENSE_BF16_X1_SCOPE.with(|value| value.set(self.0));
    }
}

/// MLP bf16 dense fusionné au prefill : gate et up dans un seul dispatch
/// matmul2d, SwiGLU en épilogue et H écrit en bf16, sans les trois tampons
/// f32 intermédiaires. Même arithmétique que le chemin X1 (égalité au bit,
/// test `dense_bf16_fused_mlp_matches_x1`). Opt-in
/// `SARAGOSSA_RUST_DENSE_BF16_FUSED_MLP=1` ; exige le GEMM X1.
#[cfg(gpu_metal)]
pub(crate) fn dense_bf16_fused_mlp_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DENSE_BF16_FUSED_MLP", false))
}

/// Projections b/a de la linear attention bf16 dense au prefill : un seul
/// GEMM hi + lo sur `[b; a]` au lieu de deux qmv par ligne (N = 48).
/// Change l'ordre d'accumulation (KL dans docs/perf/prefill-bf16.md).
/// Opt-in `SARAGOSSA_RUST_DENSE_BF16_LA_BA_GEMM=1`.
#[cfg(gpu_metal)]
pub(crate) fn dense_bf16_la_ba_gemm_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DENSE_BF16_LA_BA_GEMM", false))
}

/// GEMM NA tuilé des poids bf16 denses au prefill (batch ≥ 64). Défaut ON ;
/// `SARAGOSSA_RUST_DENSE_BF16_GEMM=0` rétablit le qmv par ligne.
#[cfg(gpu_metal)]
pub(crate) fn dense_bf16_gemm_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DENSE_BF16_GEMM", true))
}

/// Taille cible, en tokens, d'un morceau du prefill résident. Les buffers
/// intermédiaires sont dimensionnés sur un morceau au lieu du prompt entier ;
/// le KV et l'état linéaire passent d'un morceau au suivant. Le prompt est
/// découpé en morceaux égaux (au plus cette taille, au moins 512). Les modèles
/// hors périmètre Steel/NAX d128/d256 (fenêtre glissante, GQA invalide ou
/// pipeline absent) restent en un seul morceau.
/// `SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK=0` désactive.
/// Avec l'état SSM bf16 (opt-in), l'état est arrondi à chaque frontière de
/// morceau au lieu d'une fois : dérive non mesurée.
#[cfg(gpu_metal)]
pub(crate) fn prefill_resident_chunk_tokens() -> usize {
    static CHUNK: OnceLock<usize> = OnceLock::new();
    *CHUNK.get_or_init(|| {
        env_var("SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .map_or(4096, |chunk| if chunk == 0 { 0 } else { chunk.max(512) })
    })
}

/// Kernels Olala exacts (`SARAGOSSA_OLALA_EXACT=1`) : poids f32, sommes
/// séquentielles et ordre f32 de la référence CPU, identiques au bit au token
/// par token ; oracle des kernels rapides (défaut), tenus à des tolérances
/// pré-enregistrées.
#[cfg(gpu_metal)]
pub(crate) fn olala_exact_kernels() -> bool {
    static EXACT: OnceLock<bool> = OnceLock::new();
    *EXACT.get_or_init(|| env_flag("SARAGOSSA_OLALA_EXACT", false))
}

/// Olala load-time quantization width (`SARAGOSSA_OLALA_QUANT`, `4` or
/// `8`; unset, empty or `0`: bf16 weights). Any other value is returned as is
/// and refused when the checkpoint is opened.
pub(crate) fn olala_quant_bits() -> Option<usize> {
    static BITS: OnceLock<Option<usize>> = OnceLock::new();
    *BITS.get_or_init(|| {
        env_var("SARAGOSSA_OLALA_QUANT")
            .filter(|v| !v.trim().is_empty())
            .map(|v| v.trim().parse::<usize>().unwrap_or(usize::MAX))
            .filter(|&bits| bits != 0)
    })
}

/// Leviers Olala imposés (`SARAGOSSA_OLALA_FAST`, liste séparée par des
/// virgules parmi `weights`, `attention`, `reductions`, `reorg` ; vide :
/// aucun levier) : `[weights, attention, reductions, reorg]`, `None` sans la
/// variable (défaut de la session). `SARAGOSSA_OLALA_EXACT=1` prime.
#[cfg(gpu_metal)]
pub(crate) fn olala_fast_levers() -> Option<[bool; 4]> {
    static LEVERS: OnceLock<Option<[bool; 4]>> = OnceLock::new();
    *LEVERS.get_or_init(|| {
        env_var("SARAGOSSA_OLALA_FAST").map(|value| {
            let has = |name: &str| value.split(',').any(|part| part.trim() == name);
            [
                has("weights"),
                has("attention"),
                has("reductions"),
                has("reorg"),
            ]
        })
    })
}

/// Tokens au plus par command buffer du prefill Olala
/// (`SARAGOSSA_OLALA_PREFILL_CHUNK`, défaut 256, borné à [1, 1024]). `1`
/// rejoue le prefill token par token, oracle du prefill par morceaux.
#[cfg(gpu_metal)]
pub(crate) fn olala_prefill_chunk_tokens() -> usize {
    static CHUNK: OnceLock<usize> = OnceLock::new();
    *CHUNK.get_or_init(|| {
        env_var("SARAGOSSA_OLALA_PREFILL_CHUNK")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .map_or(256, |chunk| chunk.clamp(1, 1024))
    })
}

/// Plafond imposé de longueur d'un prompt flint, prefill à froid ou préfixe
/// prolongé (`SARAGOSSA_RUST_FLINT_PREFILL_MAX_TOKENS`), prioritaire sur le
/// plafond dérivé de la mémoire.
///
/// Sans lui, le plafond vaut `(working set Metal recommandé − empreinte du
/// processus au premier prefill (poids) − 2 Gio de scratch d'un morceau) /
/// octets par token`, borné à [4096, 262 144] (`max_position_embeddings` de
/// flint). Octets par token : K/V f32 du prefill (4 octets) plus arène de
/// decode bf16 (2 octets), K et V, sur chaque couche d'attention, soit
/// 49 × 2 × 512 × 6 = 301 056 octets pour flint-int4 : ≈ 39 Go à 128k
/// (26 Go de K/V f32, 13 Go d'arène). Avec [`flint_window_kv_enabled`]
/// (défaut), les 35 couches glissantes bornées à leur fenêtre sortent du
/// compte : 14 × 2 × 512 × 6 = 86 016 octets par token. Le scratch, ≈ 0,25 Mo par token
/// (activations, Q/K/V, MoE top-6 en f32), est borné par le morceau de
/// [`prefill_resident_chunk_tokens`] : ≈ 1 Go à 4096. Mesuré le 2026-10-30
/// (M5 Max 128 Go) : working set 115,4 Go, poids 23,7 Go, soit ≈ 297k, borné
/// à 262 144 ; un Mac de 64 Go (≈ 48 Go de working set) tomberait vers 73k.
#[cfg(gpu_metal)]
pub(crate) fn flint_prefill_max_tokens_override() -> Option<usize> {
    static MAX: OnceLock<Option<usize>> = OnceLock::new();
    *MAX.get_or_init(|| {
        env_var("SARAGOSSA_RUST_FLINT_PREFILL_MAX_TOKENS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|max| *max > 0)
    })
}

/// Attention des couches pleines flint (sinks, sans fenêtre, d128) par le
/// template Steel tuilé de MLX (`has_sinks`, BQ32/BK16) au lieu du kernel F3
/// `attention_prefill_sink_f32`, une simdgroup par requête. Les couches
/// glissantes gardent le F3, déjà en O(n·513). Mesuré le 2026-10-30 (M5 Max,
/// flint-int4, sections de profil) : 14 couches pleines 965 → 195 ms à 4k,
/// 20,3 → 3,8 s à 16k (46 % du prefill avant). Sorties à 6e-8 près du F3 et
/// du CPU (`sink_tests`). Kill-switch `SARAGOSSA_RUST_FLINT_PREFILL_STEEL=0`.
/// Le NAX ([`prefill_attn_nax_sinks_enabled`]) passe avant le Steel sur un
/// K/V bf16 : pour le kernel naïf F3 avec K/V bf16, il faut aussi
/// `SARAGOSSA_RUST_PREFILL_ATTN_NAX_SINKS=0`.
#[cfg(gpu_metal)]
pub(crate) fn flint_prefill_steel_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_FLINT_PREFILL_STEEL", true))
}

#[cfg(gpu_metal)]
pub(super) fn prefill_resident_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = PREFILL_RESIDENT_TEST_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_RESIDENT", true))
}

#[cfg(all(test, gpu_metal, feature = "devtools"))]
pub(crate) fn with_prefill_resident_override<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&PREFILL_RESIDENT_TEST_OVERRIDE, enabled, run)
}

#[cfg(all(test, gpu_metal))]
thread_local! {
    static PREFILL_RESIDENT_GEMMA4_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Restaure la bascule Gemma 4 précédente à la fin d'un test.
#[cfg(all(test, gpu_metal))]
pub(crate) struct PrefillResidentGemma4TestOverride {
    previous: Option<bool>,
    // Une garde locale ne doit pas être restaurée par un autre thread.
    _thread: std::marker::PhantomData<*const ()>,
}

#[cfg(all(test, gpu_metal))]
impl Drop for PrefillResidentGemma4TestOverride {
    fn drop(&mut self) {
        PREFILL_RESIDENT_GEMMA4_TEST_OVERRIDE.with(|cell| cell.set(self.previous));
    }
}

/// Force temporairement la bascule Gemma 4 pour un oracle.
#[cfg(all(test, gpu_metal))]
pub(crate) fn override_prefill_resident_gemma4_for_test(
    enabled: bool,
) -> PrefillResidentGemma4TestOverride {
    let previous = PREFILL_RESIDENT_GEMMA4_TEST_OVERRIDE.with(|cell| cell.replace(Some(enabled)));
    PrefillResidentGemma4TestOverride {
        previous,
        _thread: std::marker::PhantomData,
    }
}

/// Active le prefill résident Gemma 4.
///
/// Défaut ON jusqu'à 4100 tokens : mêmes verdicts que le per-op à 1024,
/// 2048 et 4100 tokens. L'échec top-1 à 4100 est préexistant et commun aux
/// deux chemins ; il reste à traiter séparément, sans relâcher les seuils
/// ni régénérer les goldens (voir docs/perf/gemma4-prefill.md).
/// Kill switch: `SARAGOSSA_RUST_PREFILL_RESIDENT=0`, for every family. The
/// deprecated `SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4=0` still restores the
/// per-op path on Gemma 4 only.
/// Une erreur d'exécution résidente est propagée, sans repli silencieux.
#[cfg(gpu_metal)]
pub(super) fn prefill_resident_gemma4_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = PREFILL_RESIDENT_GEMMA4_TEST_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        family_alias(
            "SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4",
            "SARAGOSSA_RUST_PREFILL_RESIDENT",
        )
        .unwrap_or(true)
    })
}

/// Admission Gemma 4 avant embedding/allocation, sans initialiser Metal.
#[cfg(gpu_metal)]
pub(crate) fn prefill_resident_gemma4_eligible(tokens: usize) -> bool {
    prefill_resident_gemma4_enabled() && tokens <= prefill_resident_gemma4_max_tokens()
}

/// Longueur maximale du prefill résident Gemma 4, enveloppe chat comprise.
/// `SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4_MAX_TOKENS` vaut 4100 par défaut.
/// Ce plafond borne les allocations à la longueur mesurée, sans garantir
/// la qualification numérique de tous les prompts de cette plage : voir
/// `docs/perf/gemma4-prefill.md`. Zéro, valeur invalide ou absente gardent
/// cette borne ; une valeur positive la remplace explicitement.
/// Au-delà, le résident est inéligible AVANT embedding/allocation : `Ok(None)`
/// laisse l'appelant choisir le per-op. Les erreurs après admission remontent.
/// Le découpage résident ne couvre pas d512 :
/// `SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK` ne borne pas ces allocations.
#[cfg(gpu_metal)]
pub(crate) fn prefill_resident_gemma4_max_tokens() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        parse_gemma4_prefill_max_tokens(
            env_var("SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4_MAX_TOKENS").as_deref(),
        )
    })
}

#[cfg(gpu_metal)]
fn parse_gemma4_prefill_max_tokens(value: Option<&str>) -> usize {
    value
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&max| max > 0)
        .unwrap_or(4100)
}

/// Active le tail MLP dense du prefill résident (27B hybride `qwen3_5`).
///
/// Défaut ON (décision produit 2026-07-04) : BYTE-IDENTIQUE au chemin per-op
/// prouvé @312/524/1036 tokens (NA OFF, déterministe) après le fix du plafond
/// 256 de `causal_attention_prefill` — la divergence initiale venait de ce
/// kernel (sortie non écrite au-delà de seq 256), pas du tail dense. Gain
/// mesuré 27B : prefill @1k 29,7 → 192,4 tok/s (×6,5), @8k timeout 900 s →
/// 48,5 tok/s. Kill-switch : `SARAGOSSA_RUST_PREFILL_DENSE_RESIDENT=0`.
#[cfg(gpu_metal)]
pub(super) fn prefill_dense_resident_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_DENSE_RESIDENT", true))
}

#[cfg(gpu_metal)]
pub(crate) fn gpu_counters_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_GPU_COUNTERS", false))
}

#[cfg(gpu_metal)]
pub(crate) fn gpu_timestamps_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_GPU_TIMESTAMPS", false))
}

#[cfg(gpu_metal)]
pub(crate) fn moe_micro_split_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MOE_MICRO_SPLIT", false))
}

#[cfg(gpu_metal)]
pub(crate) fn linear_micro_split_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LINEAR_MICRO_SPLIT", false))
}

#[cfg(gpu_metal)]
pub(crate) fn trace_linear_attn_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TRACE_LINEAR_ATTN", false))
}

#[cfg(gpu_metal)]
pub(crate) fn trace_prefill_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TRACE_PREFILL", false))
}

#[cfg(gpu_metal)]
pub(crate) fn prefill_profile_sections_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_PROFILE_SECTIONS", false))
}

#[cfg(gpu_metal)]
pub(crate) fn trace_dispatch_path_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TRACE_DISPATCH_PATH", false))
}

#[cfg(gpu_metal)]
pub(crate) fn decode_profile_enabled() -> bool {
    #[cfg(all(gpu_metal, feature = "devtools"))]
    if let Some(trace) = pairwise::traced() {
        return trace;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_PROFILE", false))
}

#[cfg(gpu_metal)]
pub(crate) fn topk_bench_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TOPK_BENCH", false))
}

#[cfg(gpu_metal)]
pub(crate) fn trace_moe_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TRACE_MOE", false))
}

#[cfg(gpu_metal)]
pub(crate) fn trace_resident_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TRACE_RESIDENT", false))
}

/// Active le cache process-global des concaténations de poids linéaires résidents
/// (qkv, linear-attn). **Défaut ON** : le buffer concaténé est une fonction pure
/// des poids sources invariants → mémoïsé une fois au lieu d'être re-concaténé et
/// ré-uploadé à chaque génération (poste dominant du setup MTP, ~1,2 s → ~0). La
/// sortie est byte-identique (mêmes octets). `SARAGOSSA_RUST_RESIDENT_CONCAT_CACHE=0`
/// rétablit le rebuild par génération (coupe-circuit / preuve A/B).
#[cfg(gpu_metal)]
pub(crate) fn resident_concat_cache_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_RESIDENT_CONCAT_CACHE", true))
}

/// Route le prefill principal du decode MTP (historique committed) par le chemin
/// résident fusionné (celui de l'AR) au lieu de la boucle per-op `forward_prefill`
/// (≈ 2× plus lente). **Défaut ON**. À valider byte-identique : mêmes tokens ET
/// acceptance inchangée (le hidden résident sert aussi à semer l'historique MTP).
/// `SARAGOSSA_RUST_MTP_PREFILL_RESIDENT=0` rétablit le prefill per-op (coupe-circuit).
#[cfg(gpu_metal)]
pub(crate) fn mtp_prefill_resident_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_PREFILL_RESIDENT", true))
}

/// Trace chiffrée des sous-postes du setup decode MTP (prefill, résolution des
/// buffers de poids, compilation des kernels résidents, seed KV, arène MTP).
///
/// Diagnostic de la Phase 2 MTP (time-to-first-token) : distingue ce qui est
/// invariant (poolable entre générations) de ce qui dépend du prompt. Hors
/// chemin prod, aucun effet quand `SARAGOSSA_RUST_MTP_SETUP_TRACE=0` (défaut).
#[cfg(gpu_metal)]
pub(crate) fn mtp_setup_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_SETUP_TRACE", false))
}

pub(crate) fn attention_parallel_threshold() -> usize {
    static THRESHOLD: OnceLock<usize> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_ATTENTION_PAR_THRESHOLD")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(128)
    })
}

#[cfg(gpu_metal)]
/// Active les kernels QMV u5 gs64 alignés et tail. Défaut ON ;
/// `SARAGOSSA_RUST_QMV_U5=0` rétablit le QMV générique, comme le kill-switch u6.
/// Lu une fois au premier usage. Le prefill NA garde son flag `SARAGOSSA_RUST_QMM_NA`.
pub(crate) fn qmv_u5_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_QMV_U5", true))
}

#[cfg(gpu_metal)]
pub(crate) fn qmv_fast_mode() -> Option<&'static str> {
    static MODE: OnceLock<Option<String>> = OnceLock::new();
    MODE.get_or_init(|| crate::runtime_flags::env_var("SARAGOSSA_RUST_QMV_FAST"))
        .as_deref()
}

#[cfg(gpu_metal)]
pub(crate) fn gather_fast_mode() -> Option<&'static str> {
    static MODE: OnceLock<Option<String>> = OnceLock::new();
    MODE.get_or_init(|| crate::runtime_flags::env_var("SARAGOSSA_RUST_GATHER_FAST"))
        .as_deref()
}

pub(super) fn prefix_cache_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    !SHARED_MODEL_CACHES_OFF.load(AtomicOrdering::Relaxed)
        && *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFIX_CACHE", true))
}

/// Coupe pour tout le process les caches portés par les poids partagés.
static SHARED_MODEL_CACHES_OFF: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// `serve --engines N` (N > 1) : coupe le cache de préfixe interne du décodeur
/// (MTP, DFlash) et le mémo de prefill TTS. Ils vivent dans les poids
/// partagés : un moteur changerait les reprises, donc le chemin numérique, d'un
/// autre. Irréversible, à appeler avant la première requête.
pub fn disable_shared_model_caches() {
    SHARED_MODEL_CACHES_OFF.store(true, AtomicOrdering::Relaxed);
}

/// Un cache porté par les poids partagés (préfixe décodeur, mémo TTS) est-il
/// actif ?
#[must_use]
pub fn shared_model_caches_active() -> bool {
    #[cfg(feature = "tts")]
    let tts = tts_prefill_cache_enabled();
    #[cfg(not(feature = "tts"))]
    let tts = false;
    prefix_cache_enabled() || tts
}

/// Autorise `QmmNaDequant` dans le talker et le code_predictor TTS.
/// `SARAGOSSA_TTS_QMM_NA_DEQUANT=1`, défaut OFF : l'arrondi bf16 avant GEMM
/// fait diverger le golden clone cb0 u6. Lu une fois au premier usage.
/// Le LLM reste inchangé ; les conditions habituelles, dont
/// `SARAGOSSA_RUST_QMM_NA`, restent nécessaires même avec cet opt-in.
pub(crate) fn tts_qmm_na_dequant_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_QMM_NA_DEQUANT", false))
}

thread_local! {
    static QMM_NA_DEQUANT_ALLOWED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Restaure la politique de déquantification sur le thread d'origine, même sur erreur.
#[must_use]
pub(crate) struct QmmNaDequantScopeGuard {
    previous: bool,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl Drop for QmmNaDequantScopeGuard {
    fn drop(&mut self) {
        QMM_NA_DEQUANT_ALLOWED.set(self.previous);
    }
}

/// Limite `QmmNaDequant` aux appels encodés dans cette portée TTS.
/// Une portée imbriquée restaure la politique précédente à sa sortie.
pub(crate) fn install_tts_qmm_na_dequant_scope(enabled: bool) -> QmmNaDequantScopeGuard {
    QmmNaDequantScopeGuard {
        previous: QMM_NA_DEQUANT_ALLOWED.replace(enabled),
        _thread: std::marker::PhantomData,
    }
}

#[cfg(gpu_metal)]
pub(crate) fn qmm_na_dequant_allowed() -> bool {
    QMM_NA_DEQUANT_ALLOWED.get()
}

/// Mémoïsation du préfixe VoiceDesign. Opt-in jusqu'à validation de l'oracle
/// Metal ; `SARAGOSSA_TTS_PREFILL_CACHE=0` conserve le prefill complet.
#[cfg(feature = "tts")]
pub(crate) fn tts_prefill_cache_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = TTS_PREFILL_CACHE_OVERRIDE.with(std::cell::Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    !SHARED_MODEL_CACHES_OFF.load(AtomicOrdering::Relaxed)
        && *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_PREFILL_CACHE", false))
}

#[cfg(test)]
thread_local! {
    static TTS_PREFILL_CACHE_OVERRIDE: std::cell::Cell<Option<bool>> = const {
        std::cell::Cell::new(None)
    };
}

#[cfg(all(test, feature = "tts"))]
pub(crate) fn with_tts_prefill_cache_for_test<T>(enabled: bool, run: impl FnOnce() -> T) -> T {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TTS_PREFILL_CACHE_OVERRIDE.with(|flag| flag.set(self.0));
        }
    }
    let _reset = Reset(TTS_PREFILL_CACHE_OVERRIDE.with(|flag| flag.replace(Some(enabled))));
    run()
}

/// Extension d'un préfixe caché par le chemin résident en lignes (arène
/// temporaire seedée depuis le KV CPU) au lieu du forward per-op. Kill-switch
/// `SARAGOSSA_RUST_PREFIX_EXTEND_RESIDENT=0`.
pub(super) fn prefix_extend_resident_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFIX_EXTEND_RESIDENT", true))
}

/// Lignes par passage du forward résident d'extension (`SARAGOSSA_RUST_PREFIX_EXTEND_ROWS`,
/// défaut 256) : borne le scratch par couche, chaque passage relit les poids.
pub(super) fn prefix_extend_rows() -> usize {
    static ROWS: OnceLock<usize> = OnceLock::new();
    *ROWS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_PREFIX_EXTEND_ROWS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|rows| *rows > 0)
            .unwrap_or(256)
    })
}

/// Seuil de bascule DFlash → MTP (`SARAGOSSA_RUST_DFLASH_SWITCH_MIN`, tokens
/// acceptés par tour en moyenne) ; 0 = pas de bascule. Lu à chaque appel : le
/// harnais d'acceptance le fait varier entre deux runs d'un même processus.
#[cfg(feature = "devtools")]
pub(super) fn dflash_switch_min() -> f64 {
    crate::runtime_flags::env_var("SARAGOSSA_RUST_DFLASH_SWITCH_MIN")
        .and_then(|value| value.trim().parse::<f64>().ok())
        .unwrap_or(0.0)
}

/// Attention fenêtrée du drafter DFlash en lignes (défaut) ;
/// `SARAGOSSA_RUST_DFLASH_WINDOWED_ROWS=0` rétablit la boucle naïve ligne par
/// ligne, référence de dérive et de débit.
#[cfg(feature = "devtools")]
pub(crate) fn dflash_windowed_rows() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DFLASH_WINDOWED_ROWS", true))
}

/// KV du drafter DFlash à base fixe (défaut ON), seulement si toutes les couches
/// sont fenêtrées et leurs types complets. `SARAGOSSA_RUST_DFLASH_DRAFTER_BASE=0`
/// conserve la capacité pleine et `skip_context`. Lu à chaque génération pour
/// les comparaisons plein/base fixe dans les harnais d'identité.
#[cfg(feature = "devtools")]
pub(crate) fn dflash_drafter_base() -> bool {
    env_flag("SARAGOSSA_RUST_DFLASH_DRAFTER_BASE", true)
}

/// Vérification en arbre DFlash 2 (`SARAGOSSA_RUST_DFLASH_TREE=B`) : `B` nœuds
/// best-first sur le treillis du sélecteur au lieu de la chaîne gloutonne,
/// vérifiés en `B + 1` lignes ; `0` = chaîne historique. `None` (variable
/// absente) : défaut `DFLASH_TREE_DEFAULT_BUDGET` quand le modèle le supporte,
/// chaîne sinon. Lu à chaque génération ; une valeur explicite invalide ou hors
/// périmètre est refusée avant la boucle.
#[cfg(feature = "devtools")]
pub(crate) fn dflash_tree_budget() -> Option<Result<usize, String>> {
    let value = crate::runtime_flags::env_var("SARAGOSSA_RUST_DFLASH_TREE")?;
    // Une coquille ne doit pas faire mesurer la chaîne en croyant mesurer
    // l'arbre : la valeur invalide est rendue telle quelle et refusée.
    Some(parse_dflash_tree_budget(&value).ok_or(value))
}

/// Budget de l'arbre DFlash 2 sans `SARAGOSSA_RUST_DFLASH_TREE` en échantillonné :
/// B = 8 garde les 9 lignes de la chaîne (même coût de vérification) et gagnait
/// +12 à +35 % de decode en pairwise (`docs/perf/mtp-pairwise.md`).
#[cfg(feature = "devtools")]
pub(crate) const DFLASH_TREE_DEFAULT_BUDGET: usize = 8;

/// Budget de l'arbre DFlash 2 par défaut en vérification stricte
/// (`SARAGOSSA_RUST_VERIFY_STRICT=1`) : B = 3, le plus rapide des deux chemins
/// exacts. Mesuré le 5 nov. 2026 (27B, ABBA, M5 Max, tok/s) : B = 3 strict
/// 52,4-53,8 à 4k et 44,9-45,1 à 32k, contre 39,1-39,5 et 29,6-30,1 pour
/// B = 8 strict en qmv-T, et 55,1-56,5 et 50,3-51,3 pour le défaut rapide.
#[cfg(feature = "devtools")]
pub(crate) const DFLASH_TREE_STRICT_DEFAULT_BUDGET: usize = 3;

/// Budget de l'arbre DFlash 2 par défaut en greedy sur une cible quantifiée
/// (MLP dense ou MoE hors bf16) : B = 3. La vérification de 4 lignes reste au
/// qmv-T exact ; à 5 lignes et plus, le skinny coûte ~15 ms de plus par tour sur
/// le 27B 4 bits, que les nœuds supplémentaires ne rachètent pas. ABBA du
/// 21 nov. 2026 (M5 Max, serve, 256 tokens, tok/s B = 8 → B = 3, prompts
/// 512 / 4096 / 16384) : 27B 4 bits 49,1 → 52,6, 51,3 → 50,7, 40,5 → 46,1 ;
/// 35B-A3B 138,6 → 145,8, 136,1 → 151,2, 104,0 → 135,2. Sorties identiques en
/// md5. `SARAGOSSA_RUST_DFLASH_TREE=8` rétablit l'ancien défaut.
#[cfg(feature = "devtools")]
pub(crate) const DFLASH_TREE_QUANT_DEFAULT_BUDGET: usize = 3;

/// Budget de l'arbre DFlash 2 par défaut en greedy quand le MLP de la cible est
/// en bf16 dense : B = 4. La vérification lit les poids bf16 (~54 Go sur le
/// 27B) au débit mémoire jusqu'à 5-6 lignes, puis le coût croît vite (27B BF16,
/// ms par tour : 5 lignes ~105-110, 9 lignes ~220). `SARAGOSSA_RUST_DFLASH_TREE=8`
/// rétablit l'ancien défaut. Mesures : docs/perf/greedy-identity.md.
#[cfg(feature = "devtools")]
pub(crate) const DFLASH_TREE_BF16_DEFAULT_BUDGET: usize = 4;

/// Budget de l'arbre DFlash 2 sans `SARAGOSSA_RUST_DFLASH_TREE`, pour une requête
/// greedy (`greedy`, température nulle) : B = 3 en mode strict, B = 4 sur une
/// cible bf16 dense (`dense_bf16`), B = 3 sur une cible quantifiée ; B = 8 en
/// échantillonné.
#[cfg(feature = "devtools")]
pub(crate) fn dflash_tree_default_budget(greedy: bool, dense_bf16: bool) -> usize {
    #[cfg(gpu_metal)]
    let strict = verify_strict_enabled();
    #[cfg(not(gpu_metal))]
    let strict = false;
    select_dflash_tree_default_budget(greedy, strict, dense_bf16)
}

/// Règle de [`dflash_tree_default_budget`] sans lecture de l'environnement
/// (`strict` : `SARAGOSSA_RUST_VERIFY_STRICT=1`).
#[cfg(feature = "devtools")]
pub(crate) fn select_dflash_tree_default_budget(
    greedy: bool,
    strict: bool,
    dense_bf16: bool,
) -> usize {
    match (greedy, strict, dense_bf16) {
        (false, _, _) => DFLASH_TREE_DEFAULT_BUDGET,
        (true, true, _) => DFLASH_TREE_STRICT_DEFAULT_BUDGET,
        (true, false, true) => DFLASH_TREE_BF16_DEFAULT_BUDGET,
        (true, false, false) => DFLASH_TREE_QUANT_DEFAULT_BUDGET,
    }
}

/// Parse `SARAGOSSA_RUST_DFLASH_TREE` (entier, espaces ignorés) ; `None` si
/// invalide.
#[cfg(feature = "devtools")]
pub(crate) fn parse_dflash_tree_budget(value: &str) -> Option<usize> {
    value.trim().parse::<usize>().ok()
}

/// Diagnostic hors chemin prod : `SARAGOSSA_RUST_DFLASH_TREE_TRACE=<chemin>` écrit en
/// JSONL, à chaque tour DFlash 2 résident, les candidats et le treillis des scores du
/// sélecteur, puis la séquence générée ; sert à estimer hors ligne une vérification
/// en arbre. Chaque génération recrée le fichier (sous `serve`, la dernière requête
/// gagne). Absent (défaut) : aucune trace, aucun calcul supplémentaire.
#[cfg(feature = "devtools")]
pub(crate) fn dflash_tree_trace_path() -> Option<std::path::PathBuf> {
    crate::runtime_flags::env_var("SARAGOSSA_RUST_DFLASH_TREE_TRACE")
        .filter(|value| !value.trim().is_empty())
        .map(std::path::PathBuf::from)
}

pub(super) fn prefix_cache_capacity() -> usize {
    static CAPACITY: OnceLock<usize> = OnceLock::new();
    *CAPACITY.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_PREFIX_CACHE_CAP")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(4)
    })
}

/// Taille de prompt à partir de laquelle le decode greedy passe en KV résident
/// bf16 (`SARAGOSSA_RUST_KV_BF16_MIN_TOKENS`, 16k par défaut), cf.
/// `CausalDecoder::resident_kv_bf16`.
pub(crate) fn kv_bf16_greedy_min_tokens() -> usize {
    static TOKENS: OnceLock<usize> = OnceLock::new();
    *TOKENS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_KV_BF16_MIN_TOKENS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(16 * 1024)
    })
}

/// Format du KV résident full-attn là où le dtype résolu est bf16
/// (`SARAGOSSA_RUST_KV_QUANT`) : `bf16` (défaut), `8`, `k8v4` ou `4`. Les
/// arènes f32 (greedy court, extension, TTS, boucle DFlash CPU,
/// `SARAGOSSA_RUST_KV_BF16=0`) ne sont jamais quantifiées ; le DFlash résident
/// long suit la règle bf16 du greedy, donc ce réglage ; une couche sans attention quantifiée (fenêtre
/// glissante, head_dim ≠ 128/256, GQA 1, flash ou 2-passes coupés) reste bf16.
/// Une valeur inconnue garde bf16, avec un avertissement.
///
/// NOTE: bf16 reste le défaut. Mesuré sur M5 Max avec Qwen3.8 27B en AR, le
/// decode ne gagne que 2 à 3 % à 115k/256k et perd 1 % à 32k : le 2-passes
/// est borné par la latence de sa boucle ligne à ligne, pas par les octets
/// lus. Q8 change le texte à 32k (intégrité intacte) et ne réduit pas le pic
/// RSS à 256k.
#[cfg(gpu_metal)]
pub(crate) fn kv_quant_format() -> crate::decode_resident::KvFormat {
    static FORMAT: OnceLock<crate::decode_resident::KvFormat> = OnceLock::new();
    *FORMAT.get_or_init(|| {
        let Some(value) = env_var("SARAGOSSA_RUST_KV_QUANT") else {
            return crate::decode_resident::KvFormat::Bf16;
        };
        parse_kv_quant(&value).unwrap_or_else(|| {
            eprintln!(
                "saragossa: SARAGOSSA_RUST_KV_QUANT={value:?} inconnu (bf16|8|k8v4|4), KV bf16"
            );
            crate::decode_resident::KvFormat::Bf16
        })
    })
}

/// Parse `SARAGOSSA_RUST_KV_QUANT` (insensible à la casse, espaces ignorés).
#[cfg(gpu_metal)]
pub(crate) fn parse_kv_quant(value: &str) -> Option<crate::decode_resident::KvFormat> {
    use crate::decode_resident::KvFormat;
    match value.trim().to_ascii_lowercase().as_str() {
        "bf16" => Some(KvFormat::Bf16),
        "8" | "q8" => Some(KvFormat::Q8),
        "k8v4" => Some(KvFormat::K8V4),
        "4" | "q4" => Some(KvFormat::Q4),
        _ => None,
    }
}

/// Plafond en octets du prefix-cache du décodeur
/// (`SARAGOSSA_RUST_PREFIX_CACHE_BYTES`, 16 Gio par défaut). Les segments KV
/// partagés entre entrées comptent une fois ; sans ce plafond, 4 conversations
/// distinctes de 64k gardaient ~35 Gio de KV f32. Il s'ajoute à celui de serve
/// (`SARAGOSSA_SERVE_PREFIX_CACHE_BYTES`) : MTP remplit ce cache, l'AR celui de
/// serve, soit jusqu'à 32 Gio de KV CPU sur un serveur qui sert les deux.
pub(super) fn prefix_cache_max_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_PREFIX_CACHE_BYTES")
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(16 << 30)
    })
}

/// Route les requêtes échantillonnées (température > 0) vers le decode MTP
/// (drafts résidents avec distribution, accept/reject lossless) sur `serve`,
/// `run` et la CLI. Actif par défaut depuis le 2026-10-21 : 43,8 / 39,4 / 52,4
/// tok/s contre 32,2 / 32,5 / 31,5 en AR (T0 / T2 / T6, T = 0,7, 27B 4 bits),
/// oracle réel à T = 0,05 identique à l'AR échantillonné. Kill-switch
/// `SARAGOSSA_RUST_MTP_SAMPLED=0`.
pub fn mtp_sampled_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_SAMPLED", true))
}

/// Routage spéculatif par classe de prompt, actif par défaut : avec un drafter
/// DFlash chargé, le greedy dont la conversation ne montre aucun indice de code
/// passe par la tête MTP, le reste garde DFlash (`crate::spec_route`).
/// Campagne du 16 novembre : prose +5 à +29 % sur DFlash seul, code inchangé à
/// ±1 % (docs/perf/spec-route.md). Kill-switch `SARAGOSSA_RUST_SPEC_ROUTE=0`.
pub fn spec_route_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_SPEC_ROUTE", true))
}

/// Dossier local de `multilingual-e5-small` pour le routage par embeddings
/// (`SARAGOSSA_RUST_SPEC_ROUTE_EMBED_DIR`, opt-in, jamais téléchargé) : le
/// classifieur code/prose remplace la règle « écriture latine ».
pub fn spec_route_embed_dir() -> Option<std::path::PathBuf> {
    env_var_os("SARAGOSSA_RUST_SPEC_ROUTE_EMBED_DIR").map(std::path::PathBuf::from)
}

/// Route les requêtes échantillonnées (température > 0) vers le drafter DFlash
/// quand il est configuré (`SARAGOSSA_RUST_DFLASH_DRAFT_DIR`), au lieu de la tête
/// MTP : chaque ligne de vérification (chaîne ou arbre) est tirée sur le GPU par
/// le sampler de l'AR, à l'aléa du token qu'elle produirait, et le parcours
/// greedy descend vers l'enfant tiré. Actif par défaut, `SARAGOSSA_RUST_DFLASH_SAMPLED=0`
/// rend l'échantillonné à la tête MTP.
pub fn dflash_sampled_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DFLASH_SAMPLED", true))
}

/// Active le prefix-cache par blocs de `saragossa serve`.
///
/// Voir aussi le flag indépendant de journalisation de l'empreinte du prompt.
pub fn serve_prefix_cache_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_SERVE_PREFIX_CACHE", true))
}

/// Journalise l'empreinte des ids du prompt, uniquement sur activation explicite.
/// Cette empreinte permet d'identifier un prompt connu ; défaut désactivé.
pub fn serve_log_prompt_fingerprint_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_SERVE_LOG_PROMPT_FINGERPRINT", false))
}

/// Active le pool LRU de modèles de `saragossa serve`.
pub fn serve_lru_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_SERVE_LRU", true))
}

/// Plafond de connexions de `saragossa serve` en cours de lecture
/// (`SARAGOSSA_SERVE_MAX_CONNECTIONS`, 64 par défaut). Chaque connexion lit sa
/// requête dans son propre thread : le plafond borne les threads qu'un client
/// au goutte-à-goutte peut épingler ; au-delà, le serveur répond 503.
pub fn serve_max_connections() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        env_var("SARAGOSSA_SERVE_MAX_CONNECTIONS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|max| *max > 0)
            .unwrap_or(64)
    })
}

/// Listener QUIC DFN3 opt-in (`SARAGOSSA_ENHANCE_WEBTRANSPORT_ADDR`).
#[must_use]
pub fn enhance_webtransport_addr() -> Option<String> {
    env_var("SARAGOSSA_ENHANCE_WEBTRANSPORT_ADDR").filter(|s| !s.is_empty())
}

/// Listener h2c DFN3 opt-in (`SARAGOSSA_ENHANCE_H2_ADDR`, par exemple
/// `127.0.0.1:8082`). Aucune écoute supplémentaire sans cette variable.
#[must_use]
pub fn enhance_h2_addr() -> Option<String> {
    env_var("SARAGOSSA_ENHANCE_H2_ADDR").filter(|s| !s.is_empty())
}

/// Flux DFN3 simultanés (`SARAGOSSA_ENHANCE_MAX_STREAMS`, défaut 2).
/// Une admission refusée répond 503 sans lire le corps.
pub fn enhance_max_streams() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        env_var("SARAGOSSA_ENHANCE_MAX_STREAMS")
            .and_then(|v| v.trim().parse().ok())
            .filter(|n| *n > 0)
            .unwrap_or(2)
    })
}

/// Inactivité maximale par lecture ou écriture DFN3, en secondes
/// (`SARAGOSSA_ENHANCE_IDLE_TIMEOUT_SECS`, défaut 30). Aucun plafond de durée.
pub fn enhance_idle_timeout() -> Duration {
    static TIMEOUT: OnceLock<Duration> = OnceLock::new();
    *TIMEOUT.get_or_init(|| {
        Duration::from_secs(
            env_var("SARAGOSSA_ENHANCE_IDLE_TIMEOUT_SECS")
                .and_then(|v| v.trim().parse().ok())
                .filter(|n| *n > 0)
                .unwrap_or(30),
        )
    })
}

/// Profondeur de la file de requêtes en attente du thread moteur de
/// `saragossa serve` (`SARAGOSSA_SERVE_QUEUE`, 32 par défaut). L'inférence
/// reste sérielle : une file pleine répond 503 plutôt que d'accumuler des
/// sockets ouvertes sans borne.
pub fn serve_queue_depth() -> usize {
    static DEPTH: OnceLock<usize> = OnceLock::new();
    *DEPTH.get_or_init(|| {
        env_var("SARAGOSSA_SERVE_QUEUE")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|depth| *depth > 0)
            .unwrap_or(32)
    })
}

/// Active les lots multi-flux de `saragossa serve` (`SARAGOSSA_SERVE_BATCH=1`,
/// défaut OFF). Les requêtes chat streamées greedy déjà en file pour le même
/// modèle dense sont décodées ensemble par le light-batch ; exige aussi
/// `SARAGOSSA_RUST_LIGHTBATCH_MULTI=1`, sans quoi le lot n'apporterait rien.
pub fn serve_batch_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_SERVE_BATCH", false))
}

/// Voies STT et TTS dédiées de `saragossa serve` (défaut ON) :
/// `SARAGOSSA_SERVE_AUDIO_LANES=0` rétablit le moteur sériel historique, une
/// seule file et un seul `ServeState` pour toutes les modalités.
pub fn serve_audio_lanes_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_SERVE_AUDIO_LANES", true))
}

/// Plafond de flux d'un lot de `saragossa serve`
/// (`SARAGOSSA_SERVE_MAX_STREAMS`, 8 par défaut, au moins 1). Le gain mesuré
/// du pas multi-flux dense (×3,2 à 8 flux sur le 27B) plafonne au-delà.
pub fn serve_max_streams() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        env_var("SARAGOSSA_SERVE_MAX_STREAMS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|max| *max > 0)
            .unwrap_or(8)
    })
}

/// Budget global d'octets de corps de requête lus ou en attente du moteur de
/// `saragossa serve` (`SARAGOSSA_SERVE_MAX_INFLIGHT_BYTES`, 256 Mio par
/// défaut). Sans lui, 64 connexions × 16 Mio de corps retiendraient ~1 Gio ;
/// au-delà, 503 avant de lire le corps.
pub fn serve_max_inflight_bytes() -> usize {
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        env_var("SARAGOSSA_SERVE_MAX_INFLIGHT_BYTES")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(256 << 20)
    })
}

/// Active la garde OOM prédictive de `saragossa serve`.
pub fn serve_oom_guard_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| memory_guard_enabled() && env_flag("SARAGOSSA_SERVE_OOM_GUARD", true))
}

/// Active la garde mémoire partagée Saragossa.
pub fn memory_guard_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_MEMORY_GUARD", true))
}

/// Renvoie le plafond mémoire statique global, en octets.
pub fn memory_static_cap_bytes() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_MEMORY_CAP_BYTES")
            .and_then(|value| value.trim().parse::<u64>().ok())
            .filter(|bytes| *bytes > 0)
    })
}

/// Renvoie la marge mémoire globale conservée hors du process.
pub fn memory_headroom_bytes() -> u64 {
    static HEADROOM: OnceLock<u64> = OnceLock::new();
    *HEADROOM.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_MEMORY_HEADROOM_BYTES")
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(2 * 1024 * 1024 * 1024)
    })
}

/// Renvoie la taille des blocs du prefix-cache serveur.
pub fn serve_prefix_block_tokens() -> usize {
    static TOKENS: OnceLock<usize> = OnceLock::new();
    *TOKENS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_SERVE_PREFIX_BLOCK_TOKENS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|tokens| *tokens > 0)
            .unwrap_or(256)
    })
}

/// Renvoie le plafond en octets des snapshots du prefix-cache serveur
/// (`SARAGOSSA_SERVE_PREFIX_CACHE_BYTES`, 16 Gio par défaut). Une entrée porte
/// tout le KV f32 de son préfixe, ~4 Gio en 32k sur le 27B : le plafond en
/// blocs seul laissait le cache monter jusqu'à la garde OOM du process.
pub fn serve_prefix_cache_bytes() -> usize {
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_SERVE_PREFIX_CACHE_BYTES")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(16 << 30)
    })
}

/// Renvoie la capacité du prefix-cache serveur en blocs.
pub fn serve_prefix_cache_blocks() -> usize {
    static BLOCKS: OnceLock<usize> = OnceLock::new();
    *BLOCKS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_SERVE_PREFIX_CACHE_BLOCKS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(128)
    })
}

/// Renvoie le plafond de blocs du prefix-cache par session.
pub fn serve_prefix_blocks_per_session() -> usize {
    static BLOCKS: OnceLock<usize> = OnceLock::new();
    *BLOCKS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_SERVE_PREFIX_BLOCKS_PER_SESSION")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or_else(serve_prefix_cache_blocks)
    })
}

/// Renvoie le nombre cible de modèles résidents dans `serve`.
pub fn serve_model_pool_size() -> usize {
    static MODELS: OnceLock<usize> = OnceLock::new();
    *MODELS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_SERVE_MODEL_POOL")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|models| *models > 0)
            .unwrap_or(2)
    })
}

/// Renvoie le plafond mémoire statique explicite, en octets.
pub fn serve_memory_static_cap_bytes() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_SERVE_MEMORY_CAP_BYTES")
            .and_then(|value| value.trim().parse::<u64>().ok())
            .filter(|bytes| *bytes > 0)
    })
}

/// Renvoie la marge mémoire conservée hors du process.
pub fn serve_memory_headroom_bytes() -> u64 {
    static HEADROOM: OnceLock<u64> = OnceLock::new();
    *HEADROOM.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_SERVE_MEMORY_HEADROOM_BYTES")
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(2 * 1024 * 1024 * 1024)
    })
}

pub(super) fn print_layer_profile(
    total_started: Option<Instant>,
    norm: Option<Duration>,
    attention: Option<Duration>,
    tail: Option<Duration>,
) {
    let Some(total_started) = total_started else {
        return;
    };
    let Some(norm) = norm else {
        return;
    };
    let Some(attention) = attention else {
        return;
    };
    let Some(tail) = tail else {
        return;
    };
    eprintln!(
        "profile_layer norm_us={} attention_us={} tail_us={} total_us={}",
        norm.as_micros(),
        attention.as_micros(),
        tail.as_micros(),
        total_started.elapsed().as_micros()
    );
}

/// Diagnostic C1B (hors prod) : arrondit **seulement K** au seed prefill (V reste
/// f32 exact), pour isoler l'effet de la précision des clés (→ scores) sur la
/// divergence. `SARAGOSSA_RUST_KV_BF16_SIM_KONLY=1`, défaut OFF. À utiliser avec
/// `SARAGOSSA_RUST_KV_BF16=0` (buffers f32). N'arrondit que le seed, pas les lignes
/// appendées en decode (négligeables devant le prompt).
#[cfg(gpu_metal)]
pub(crate) fn kv_bf16_sim_konly() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag(SNAPSHOT_ABLATION_FLAGS[3], false))
}

/// Diagnostic C1B (hors prod) : arrondit **seulement V** au seed prefill (K reste
/// f32 exact), pour isoler l'effet de la précision des valeurs (→ sortie) sur la
/// divergence. `SARAGOSSA_RUST_KV_BF16_SIM_VONLY=1`, défaut OFF.
#[cfg(gpu_metal)]
pub(crate) fn kv_bf16_sim_vonly() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag(SNAPSHOT_ABLATION_FLAGS[4], false))
}

/// Refus conservateur des diagnostics qui retirent un calcul ou altèrent le seed.
/// Les flags MoE sont actifs par présence, y compris "0" ou une chaîne vide,
/// exactement comme dans moe_na. VERIFY_SKIP est refusé même hors de sa portée
/// de bench, pour ne jamais mêler cette expérience à un instantané complet.
pub(crate) fn state_snapshot_ablation() -> Option<&'static str> {
    if SNAPSHOT_ABLATION.get().is_none() {
        for flag in SNAPSHOT_ABLATION_FLAGS {
            env_var(flag);
        }
    }
    SNAPSHOT_ABLATION.get().copied()
}

thread_local! {
    static SNAPSHOT_WARMUP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Exclut les prompts de chauffe des instantanés sur le thread courant.
/// Les portées imbriquées restaurent l'état précédent, y compris sur erreur.
#[must_use]
pub struct StateSnapshotWarmup {
    previous: bool,
    // La restauration doit avoir lieu sur le thread qui a ouvert la portée.
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl StateSnapshotWarmup {
    /// Ouvre une portée de chauffe sans lecture ni écriture d'instantané.
    pub fn enter() -> Self {
        Self {
            previous: SNAPSHOT_WARMUP.replace(true),
            _thread: std::marker::PhantomData,
        }
    }
}

impl Drop for StateSnapshotWarmup {
    fn drop(&mut self) {
        SNAPSHOT_WARMUP.set(self.previous);
    }
}

pub(crate) fn state_snapshot_warmup() -> bool {
    SNAPSHOT_WARMUP.get()
}

/// Répertoire fixé au premier accès ; l'absence ne crée même pas l'alias historique.
pub(crate) fn state_snapshot_dir() -> Option<&'static std::path::Path> {
    environment_sha256();
    static ROOT: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    ROOT.get_or_init(|| {
        env_var_os("SARAGOSSA_RUST_STATE_SNAPSHOT")
            .filter(|value| !value.is_empty())
            .map(std::path::PathBuf::from)
    })
    .as_deref()
}

/// Surcharges hors environnement, relues uniquement à la demande d'instantané.
pub(crate) fn state_snapshot_overrides() -> String {
    #[cfg(gpu_metal)]
    let force_resident_full_linear = FORCE_RESIDENT_FULL_LINEAR.load(Ordering::Relaxed);
    #[cfg(not(gpu_metal))]
    let force_resident_full_linear = false;
    #[cfg(all(gpu_metal, feature = "devtools"))]
    let pairwise = pairwise::current();
    #[cfg(not(all(gpu_metal, feature = "devtools")))]
    let pairwise: Option<()> = None;
    format!("force_resident_full_linear={force_resident_full_linear};pairwise={pairwise:?}")
}

/// Empreinte de tout l'environnement moteur au premier accès runtime.
/// Les longueurs séparent les noms/valeurs sans ambiguïté ; le binaire couvre les défauts.
pub(crate) fn environment_sha256() -> &'static str {
    static HASH: OnceLock<String> = OnceLock::new();
    HASH.get_or_init(|| hash_environment(std::env::vars_os()))
}

/// Réglages serve purement opérationnels, sans effet sur le contenu des états.
/// Liste fermée (suffixes communs à SARAGOSSA_ et RETI_) ; les flags inconnus,
/// le batching et la géométrie des blocs restent dans l'empreinte par prudence.
const SNAPSHOT_OPERATIONAL_SERVE_FLAGS: &[&str] = &[
    "ENHANCE_WEBTRANSPORT_ADDR",
    "ENHANCE_H2_ADDR",
    "ENHANCE_MAX_STREAMS",
    "ENHANCE_IDLE_TIMEOUT_SECS",
    "SERVE_LOG_PROMPT_FINGERPRINT",
    "SERVE_LRU",
    "SERVE_MAX_CONNECTIONS",
    "SERVE_QUEUE",
    "SERVE_MAX_INFLIGHT_BYTES",
    "SERVE_OOM_GUARD",
    "SERVE_PREFIX_CACHE_BYTES",
    "SERVE_PREFIX_CACHE_BLOCKS",
    "SERVE_PREFIX_BLOCKS_PER_SESSION",
    "SERVE_MODEL_POOL",
    "SERVE_MEMORY_CAP_BYTES",
    "SERVE_MEMORY_HEADROOM_BYTES",
];

fn snapshot_environment_name(name: &[u8]) -> bool {
    if name == b"VISION" {
        return true;
    }
    let Some(suffix) = name
        .strip_prefix(ENV_PREFIX.as_bytes())
        .or_else(|| name.strip_prefix(LEGACY_ENV_PREFIX.as_bytes()))
    else {
        return false;
    };
    !suffix.starts_with(b"SERVE_PREFIX_SSD_")
        && !SNAPSHOT_OPERATIONAL_SERVE_FLAGS
            .iter()
            .any(|flag| suffix == flag.as_bytes())
}

fn hash_environment(
    variables: impl IntoIterator<Item = (std::ffi::OsString, std::ffi::OsString)>,
) -> String {
    use sha2::{Digest, Sha256};
    let mut variables: Vec<_> = variables
        .into_iter()
        .filter(|(name, _)| snapshot_environment_name(name.as_encoded_bytes()))
        .collect();
    variables.sort_unstable();
    let mut hash = Sha256::new();
    for (name, value) in variables {
        for field in [name, value] {
            // Encodage sans perte, stable sur la plateforme du binaire qui fait
            // aussi partie de la clé ; aucune conversion Unicode, même au filtre.
            let bytes = field.as_encoded_bytes();
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        }
    }
    crate::hex(hash.finalize())
}

#[cfg(test)]
mod tests {
    #[test]
    fn duty_sleep_matches_share() {
        use super::duty_sleep_ns as sleep;
        assert_eq!(sleep(10_000, 100), 0);
        assert_eq!(sleep(10_000, 50), 10_000);
        assert_eq!(sleep(10_000, 25), 30_000);
        assert_eq!(sleep(10_000, 10), 90_000);
        assert_eq!(sleep(u64::MAX, 1), u64::MAX);
    }

    /// Simule `n` command buffers de `busy` ns à la part `share` avec un
    /// sommeil qui dépasse de `over` % : renvoie (sommeil total, sommeil dû).
    fn simulate(
        duty: &mut super::DutyDebt,
        now: &mut u64,
        generation: u64,
        share: u8,
        n: usize,
        over: u64,
    ) -> (u64, u64) {
        let busy = 10_000_000;
        let (mut slept_total, mut owed) = (0, 0);
        for _ in 0..n {
            *now += busy;
            owed += super::duty_sleep_ns(busy, share);
            let sleep = duty.plan(*now, generation, busy, share);
            let slept = sleep * (100 + over) / 100;
            *now += slept;
            slept_total += slept;
            duty.settle(*now, slept, false);
        }
        (slept_total, owed)
    }

    #[test]
    fn background_share_is_the_min_while_realtime_runs() {
        use super::effective_share as share;
        // Sans temps réel, ou thread temps réel : la part globale reste.
        assert_eq!(share(100, true, 0, 10), 100);
        assert_eq!(share(100, false, 3, 10), 100);
        // Fond pendant le temps réel : la part basse.
        assert_eq!(share(100, true, 1, 10), 10);
        // Composition avec le cédage automatique : le minimum des deux.
        assert_eq!(share(25, true, 1, 40), 25);
        assert_eq!(share(25, true, 1, 10), 10);
        assert_eq!(share(25, true, 0, 10), 25);
    }

    #[test]
    fn priority_guards_count_and_restore_on_unwind() {
        use super::{
            effective_gpu_share, gpu_share_generation, BackgroundGuard, RealtimeGuard,
            REALTIME_ACTIVE,
        };
        use std::sync::atomic::Ordering::Relaxed;
        // NOTE: d'autres tests règlent la part globale ; ici seul le compte
        // et l'état du thread comptent, la part globale est relue.
        let base = REALTIME_ACTIVE.load(Relaxed);
        let background = BackgroundGuard::begin().expect("activé par défaut");
        let before = gpu_share_generation();
        let first = RealtimeGuard::begin().expect("activé par défaut");
        let second = RealtimeGuard::begin().expect("activé par défaut");
        assert_eq!(REALTIME_ACTIVE.load(Relaxed), base + 2);
        assert!(effective_gpu_share() <= 10, "fond bridé");
        if base == 0 {
            assert!(gpu_share_generation() > before, "réveil au passage 0 -> 1");
        }
        drop(second);
        assert!(effective_gpu_share() <= 10, "encore un temps réel");
        // Une requête qui panique rend son compte et l'état du thread.
        let unwound = std::panic::catch_unwind(|| {
            let _realtime = RealtimeGuard::begin();
            let _nested = BackgroundGuard::begin();
            panic!("requête en erreur");
        });
        assert!(unwound.is_err());
        assert_eq!(REALTIME_ACTIVE.load(Relaxed), base + 1);
        drop(first);
        assert_eq!(REALTIME_ACTIVE.load(Relaxed), base);
        drop(background);
        assert!(!super::BACKGROUND.get(), "état du thread rétabli");
        assert_eq!(effective_gpu_share(), super::gpu_share());
    }

    #[test]
    fn duty_debt_carries_oversleep_and_bounds_it() {
        let ms = 1_000_000_u64;
        let mut duty = super::DutyDebt::default();
        let mut now = 0;
        // Part 25 : 10 ms de GPU doivent 30 ms ; dormir 50 ms laisse 20 ms
        // d'avance, rendue au command buffer suivant (30 - 20 = 10 ms).
        assert_eq!(duty.plan(now, 1, 10 * ms, 25), 30 * ms);
        now += 50 * ms;
        duty.settle(now, 50 * ms, false);
        now += 10 * ms;
        assert_eq!(duty.plan(now, 1, 10 * ms, 25), 10 * ms);
        duty.settle(now + 10 * ms, 10 * ms, false);
        // Sur une longue suite, le sommeil total vaut le sommeil dû malgré
        // +70 % de dépassement, à la dernière avance près.
        let (slept, owed) = simulate(&mut duty, &mut now, 1, 25, 1000, 70);
        assert!(slept.abs_diff(owed) <= 250 * ms, "{slept} vs {owed}");
        // Une veille de 10 s n'offre que 250 ms d'avance, et pas au-delà de
        // l'expiration.
        let mut fresh = super::DutyDebt::default();
        fresh.plan(0, 1, 0, 25);
        fresh.settle(0, 10_000 * ms, false);
        assert_eq!(fresh.debt_ns, -250 * ms as i64);
        assert_eq!(fresh.plan(100 * ms, 1, 100 * ms, 25), 50 * ms);
        // La dette plafonne à 1 s.
        assert_eq!(
            super::DutyDebt::default().plan(0, 1, u64::MAX, 10),
            1_000 * ms
        );
    }

    #[test]
    fn duty_debt_resets_on_share_change_interruption_and_expiry() {
        let ms = 1_000_000_u64;
        let mut duty = super::DutyDebt::default();
        let mut now = 0;
        // Avance accumulée à la part 25 (génération 1).
        simulate(&mut duty, &mut now, 1, 25, 10, 70);
        duty.plan(now, 1, 10 * ms, 25);
        duty.settle(now + 60 * ms, 60 * ms, false);
        now += 60 * ms;
        assert!(duty.debt_ns < 0, "avance : {}", duty.debt_ns);
        // Nouvelle génération (part 50, ou aller-retour 25 -> 100 -> 25) :
        // pas d'avance héritée, le sommeil dû est intégral.
        assert_eq!(duty.plan(now + ms, 2, 10 * ms, 50), 10 * ms);
        duty.settle(now + 11 * ms, 10 * ms, false);
        now += 11 * ms;
        // Sommeil interrompu (réglage changé pendant le sommeil) : la dette
        // restante est effacée, pas repayée plus tard.
        assert_eq!(duty.plan(now, 2, 100 * ms, 10), 900 * ms);
        duty.settle(now + 20 * ms, 20 * ms, true);
        now += 20 * ms;
        assert_eq!(duty.debt_ns, 0);
        assert_eq!(duty.plan(now + ms, 2, 10 * ms, 50), 10 * ms);
        // Avance puis plus d'1 s sans command buffer bridé (nouvelle requête) :
        // expirée.
        duty.settle(now + 40 * ms, 39 * ms, false);
        now += 40 * ms;
        assert!(duty.debt_ns < 0);
        now += 1_001 * ms;
        assert_eq!(duty.plan(now, 2, 10 * ms, 50), 10 * ms);
        // Le même délai sans dépasser l'expiration garde le report.
        duty.settle(now + 30 * ms, 30 * ms, false);
        now += 30 * ms + 999 * ms;
        assert_eq!(duty.plan(now, 2, 10 * ms, 50), 0);
    }

    /// Valeurs littérales du budget d'arbre DFlash par défaut : une régression
    /// de constante (par exemple 8 au lieu de 3) doit échouer ici.
    #[test]
    #[cfg(feature = "devtools")]
    fn dflash_tree_default_budget_literals() {
        use super::select_dflash_tree_default_budget as select;
        assert_eq!(select(true, false, false), 3, "greedy, cible quantifiée");
        assert_eq!(select(true, false, true), 4, "greedy, cible bf16 dense");
        assert_eq!(select(false, false, false), 8, "échantillonné, quantifiée");
        assert_eq!(select(false, false, true), 8, "échantillonné, bf16");
        assert_eq!(select(false, true, true), 8, "échantillonné, strict");
        assert_eq!(select(true, true, false), 3, "greedy strict, quantifiée");
        assert_eq!(select(true, true, true), 3, "greedy strict, bf16");
        assert_eq!(super::parse_dflash_tree_budget(" 8 "), Some(8));
        assert_eq!(super::parse_dflash_tree_budget("huit"), None);
    }

    #[test]
    fn vision_kill_switch_is_fail_closed_and_fingerprinted() {
        assert_eq!(super::vision_flag_value(None).ok(), Some(false));
        assert_eq!(super::vision_flag_value(Some("0")).ok(), Some(false));
        assert_eq!(super::vision_flag_value(Some("1")).ok(), Some(true));
        assert!(super::vision_flag_value(Some("invalid")).is_err());
        assert!(super::snapshot_environment_name(b"VISION"));
    }

    #[test]
    #[cfg(gpu_metal)]
    fn gemma4_prefill_default_dispatch_and_kill_switch() {
        const CHILD: &str = "GEMMA4_PREFILL_DISPATCH_CHILD";
        if let Ok(expected) = std::env::var(CHILD) {
            let enabled = expected == "true";
            assert_eq!(super::prefill_resident_gemma4_enabled(), enabled);
            assert_eq!(super::prefill_resident_gemma4_max_tokens(), 4100);
            for tokens in [1, 1024, 2048, 4099, 4100] {
                assert_eq!(super::prefill_resident_gemma4_eligible(tokens), enabled);
            }
            for tokens in [4101, 8192, usize::MAX] {
                assert!(!super::prefill_resident_gemma4_eligible(tokens));
            }
            return;
        }
        // Chaque processus isole les OnceLock et l'environnement, sans GPU.
        for (value, enabled) in [(None, true), (Some("1"), true), (Some("0"), false)] {
            let mut command = std::process::Command::new(
                std::env::current_exe().expect("invariant: binaire de test"),
            );
            command
                .args([
                    "--exact",
                    "runtime_flags::tests::gemma4_prefill_default_dispatch_and_kill_switch",
                ])
                .env(CHILD, enabled.to_string());
            for flag in [
                "SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4",
                "SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4_MAX_TOKENS",
            ] {
                command
                    .env_remove(flag)
                    .env_remove(flag.replacen("SARAGOSSA_", "RETI_", 1));
            }
            if let Some(value) = value {
                command.env("SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4", value);
            }
            let output = command.output().expect("invariant: sous-processus de test");
            let stdout = String::from_utf8_lossy(&output.stdout);
            // Un filtre --exact périmé lancerait 0 test avec un code de sortie nul.
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    #[test]
    #[cfg(gpu_metal)]
    fn gemma4_prefill_max_tokens_defaults_and_override() {
        for value in [None, Some(""), Some("0"), Some("-1"), Some("invalid")] {
            assert_eq!(super::parse_gemma4_prefill_max_tokens(value), 4100);
        }
        assert_eq!(super::parse_gemma4_prefill_max_tokens(Some(" 4109 ")), 4109);
        assert_eq!(super::parse_gemma4_prefill_max_tokens(Some("256")), 256);
    }

    use super::*;

    #[test]
    fn snapshot_hash_excludes_only_documented_operational_flags() {
        let base = vec![("SARAGOSSA_RUST_KV_BF16".into(), "1".into())];
        let expected = hash_environment(base.clone());
        for prefix in [ENV_PREFIX, LEGACY_ENV_PREFIX] {
            for suffix in SNAPSHOT_OPERATIONAL_SERVE_FLAGS.iter().copied().chain([
                "SERVE_PREFIX_SSD_DIR",
                "SERVE_PREFIX_SSD_GIB",
                "SERVE_PREFIX_SSD_PRIORITY_TOKENS",
                "SERVE_PREFIX_SSD_STAGING_MIB",
            ]) {
                for value in ["first", "changed"] {
                    let mut variables = base.clone();
                    variables.push((format!("{prefix}{suffix}").into(), value.into()));
                    assert_eq!(hash_environment(variables), expected, "{prefix}{suffix}");
                }
            }
            for suffix in [
                "RUST_KV_BF16",
                "SERVE_BATCH",
                "SERVE_PREFIX_BLOCK_TOKENS",
                "SERVE_UNKNOWN",
            ] {
                let first = hash_environment([(format!("{prefix}{suffix}").into(), "1".into())]);
                let second = hash_environment([(format!("{prefix}{suffix}").into(), "2".into())]);
                assert_ne!(first, second, "{prefix}{suffix}");
            }
        }
    }

    #[test]
    fn tts_qmm_na_dequant_scope_restores_policy_and_is_thread_local() {
        assert!(QMM_NA_DEQUANT_ALLOWED.get());
        let result = std::panic::catch_unwind(|| {
            let _tts = install_tts_qmm_na_dequant_scope(false);
            assert!(!QMM_NA_DEQUANT_ALLOWED.get());
            assert!(std::thread::spawn(|| QMM_NA_DEQUANT_ALLOWED.get())
                .join()
                .unwrap());
            {
                let _opt_in = install_tts_qmm_na_dequant_scope(true);
                assert!(QMM_NA_DEQUANT_ALLOWED.get());
            }
            assert!(!QMM_NA_DEQUANT_ALLOWED.get());
            panic!("sortie anticipée de la portée TTS");
        });
        assert!(result.is_err());
        assert!(QMM_NA_DEQUANT_ALLOWED.get());
    }

    #[cfg(unix)]
    #[test]
    fn environment_hash_preserves_non_unicode_and_field_boundaries() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let entry = |name: &[u8], value: &[u8]| {
            (
                OsString::from_vec(name.to_vec()),
                OsString::from_vec(value.to_vec()),
            )
        };
        let initial = vec![
            entry(b"SARAGOSSA_SETTING", b"\xff"),
            entry(b"RETI_SETTING\xfe", b"legacy"),
        ];
        let expected = hash_environment(initial.clone());
        let mut reversed = initial.clone();
        reversed.reverse();
        reversed.push(entry(b"UNRELATED\xff", b"\xfe"));
        assert_eq!(expected, hash_environment(reversed));
        for (name, value) in [
            (b"SARAGOSSA_SETTING".as_slice(), b"\xfe".as_slice()),
            (b"SARAGOSSA_SETTING", "\u{fffd}".as_bytes()),
            (b"SARAGOSSA_SETTING\xff", b""),
        ] {
            let mut changed = initial.clone();
            changed[0] = entry(name, value);
            assert_ne!(expected, hash_environment(changed));
        }
        let mut changed = initial.clone();
        changed[1] = entry(b"RETI_SETTING\xff", b"legacy");
        assert_ne!(expected, hash_environment(changed));
    }

    #[cfg(unix)]
    #[test]
    fn first_runtime_access_accepts_non_unicode_environment_without_snapshots() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        const CHILD: &str = "SNAPSHOT_NON_UNICODE_CHILD";
        if std::env::var_os(CHILD).is_some() {
            assert_eq!(env_var("SARAGOSSA_TEST_UNICODE").as_deref(), Some("ok"));
            assert!(state_snapshot_dir().is_none());
            assert_eq!(environment_sha256(), &hash_environment(std::env::vars_os()));
            let before = environment_sha256().to_owned();
            std::env::set_var("SARAGOSSA_TEST_RAW", "changed");
            assert_eq!(environment_sha256(), before);
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "runtime_flags::tests::first_runtime_access_accepts_non_unicode_environment_without_snapshots",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env_remove("SARAGOSSA_RUST_STATE_SNAPSHOT")
            .env_remove("RETI_RUST_STATE_SNAPSHOT")
            .env("UNRELATED_RAW", OsString::from_vec(vec![0xff]))
            .env(OsString::from_vec(b"UNRELATED_\xff".to_vec()), "value")
            .env("SARAGOSSA_TEST_UNICODE", "ok")
            .env("SARAGOSSA_TEST_RAW", OsString::from_vec(vec![0xfe]))
            .env(OsString::from_vec(b"RETI_TEST_\xff".to_vec()), "value")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[cfg(gpu_metal)]
    #[test]
    fn moe_ablation_flags_cache_presence_and_legacy_aliases() {
        const CHILD: &str = "MOE_ABLATION_CACHE_CHILD";
        if let Ok(expected) = std::env::var(CHILD) {
            let expected = expected == "true";
            assert_eq!(moe_coop_skip_gemm(), expected);
            assert_eq!(moe_coop_skip_shared(), expected);
            for flag in &SNAPSHOT_ABLATION_FLAGS[..2] {
                std::env::set_var(flag, "changed");
            }
            assert_eq!(moe_coop_skip_gemm(), expected);
            assert_eq!(moe_coop_skip_shared(), expected);
            return;
        }
        for value in [None, Some(""), Some("0"), Some("1")] {
            for legacy in [false, true] {
                let mut command = std::process::Command::new(
                    std::env::current_exe().expect("invariant: binaire de test"),
                );
                command.args(["--exact", "runtime_flags::tests::moe_ablation_flags_cache_presence_and_legacy_aliases"])
                    .env(CHILD, value.is_some().to_string());
                for flag in &SNAPSHOT_ABLATION_FLAGS[..2] {
                    let alias = flag.replacen("SARAGOSSA_", "RETI_", 1);
                    command.env_remove(flag).env_remove(&alias);
                    if let Some(value) = value {
                        command.env(if legacy { alias.as_str() } else { *flag }, value);
                    }
                }
                let output = command.output().expect("invariant: sous-processus de test");
                assert!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stdout)
                );
            }
        }
    }

    #[cfg(gpu_metal)]
    #[test]
    fn small_nax_gemm_values_follow_the_family_default() {
        use SmallNaxGemm::{X3, X4};
        assert_eq!(parse_small_nax_gemm("x3", Some(X4)), Some(X3));
        assert_eq!(parse_small_nax_gemm(" X4 ", None), Some(X4));
        assert_eq!(parse_small_nax_gemm("1", Some(X3)), Some(X3));
        assert_eq!(parse_small_nax_gemm("on", None), Some(X4));
        assert_eq!(parse_small_nax_gemm("0", Some(X4)), None);
        assert_eq!(parse_small_nax_gemm("bad", Some(X3)), Some(X3));
        assert_eq!(parse_small_nax_gemm("bad", None), None);
    }

    /// Merged and renamed flags: defaults unchanged, every old name still
    /// resolves (for its own family), the new name wins everywhere.
    #[cfg(gpu_metal)]
    #[test]
    fn merged_flags_keep_defaults_and_old_names() {
        use super::metal_flags::{flint_moe_coop_enabled, flint_moe_coop_tiled_enabled};
        use SmallNaxFamily::{Flint, Other, QwenMoe};
        use SmallNaxGemm::{X3, X4};
        const CHILD: &str = "MERGED_FLAGS_CHILD";
        const OLD: [(&str, &str); 8] = [
            ("SARAGOSSA_RUST_FLINT_PREFILL_KV_BF16_STORE", "0"),
            ("SARAGOSSA_RUST_FLINT_SMALL_NAX_GEMM", "0"),
            ("SARAGOSSA_RUST_QWEN_SMALL_NAX_GEMM", "x3"),
            ("SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4", "0"),
            ("SARAGOSSA_RUST_FLINT_MOE_COOP", "0"),
            ("SARAGOSSA_RUST_FLINT_MOE_COOP_TILED", "0"),
            ("SARAGOSSA_SAMPLER_TOPK_SCAN", "0"),
            ("SARAGOSSA_SAMPLING_TOPK_SCAN", "0"),
        ];
        const NEW: [(&str, &str); 4] = [
            ("SARAGOSSA_RUST_SMALL_NAX_GEMM", "x4"),
            ("SARAGOSSA_RUST_MOE_COOP_TILED", "0"),
            ("SARAGOSSA_GPU_SAMPLER_TOPK_SCAN", "0"),
            ("SARAGOSSA_CPU_SAMPLER_TOPK_SCAN", "0"),
        ];
        match std::env::var(CHILD).as_deref() {
            Ok("default") => {
                assert!(flint_prefill_kv_bf16_store_enabled());
                assert_eq!(small_nax_gemm(Flint), Some(X3));
                assert_eq!(small_nax_gemm(QwenMoe), Some(X4));
                assert_eq!(small_nax_gemm(Other), None);
                assert!(prefill_resident_gemma4_enabled());
                assert!(flint_moe_coop_enabled());
                assert!(flint_moe_coop_tiled_enabled());
                assert!(sampler_topk_scan_enabled());
                assert!(sampling_topk_scan_enabled());
                return;
            }
            Ok("old") => {
                assert!(!flint_prefill_kv_bf16_store_enabled());
                assert_eq!(small_nax_gemm(Flint), None);
                assert_eq!(small_nax_gemm(QwenMoe), Some(X3));
                assert_eq!(small_nax_gemm(Other), Some(X3));
                assert!(!prefill_resident_gemma4_enabled());
                assert!(!flint_moe_coop_enabled());
                assert!(!flint_moe_coop_tiled_enabled());
                assert!(!sampler_topk_scan_enabled());
                assert!(!sampling_topk_scan_enabled());
                return;
            }
            Ok("new") => {
                for family in [Flint, QwenMoe, Other] {
                    assert_eq!(small_nax_gemm(family), Some(X4));
                }
                assert!(!flint_moe_coop_tiled_enabled());
                assert!(!sampler_topk_scan_enabled());
                assert!(!sampling_topk_scan_enabled());
                return;
            }
            _ => {}
        }
        for (mode, set) in [("default", &[][..]), ("old", &OLD[..]), ("new", &NEW[..])] {
            let mut command = std::process::Command::new(
                std::env::current_exe().expect("invariant: test binary"),
            );
            command
                .args([
                    "--exact",
                    "runtime_flags::tests::merged_flags_keep_defaults_and_old_names",
                ])
                .env(CHILD, mode);
            for (name, _) in OLD.iter().chain(&NEW) {
                command
                    .env_remove(name)
                    .env_remove(name.replacen("SARAGOSSA_", "RETI_", 1));
            }
            for (name, value) in set {
                command.env(name, value);
            }
            let output = command.output().expect("invariant: test subprocess");
            assert!(
                output.status.success(),
                "mode={mode}: {}",
                String::from_utf8_lossy(&output.stdout)
            );
        }
    }

    /// These flags were once read only under `RETI_`, so the canonical
    /// `SARAGOSSA_` name was ignored. Both spellings must flip every default.
    #[cfg(gpu_metal)]
    #[test]
    fn weight_flags_honor_canonical_and_legacy_names() {
        const CHILD: &str = "WEIGHT_FLAGS_NAME_CHILD";
        const FLAGS: [(&str, &str); 3] = [
            ("SARAGOSSA_RUST_FREE_CPU_WEIGHTS_MOE", "1"),
            ("SARAGOSSA_RUST_SINGLE_COPY_WEIGHTS", "0"),
            ("SARAGOSSA_RUST_MOE_DROP_TRACE", "1"),
        ];
        if std::env::var_os(CHILD).is_some() {
            assert!(free_cpu_weights_moe_enabled());
            assert!(!single_copy_weights_enabled());
            assert!(moe_drop_trace_enabled());
            return;
        }
        for legacy in [false, true] {
            let mut command = std::process::Command::new(
                std::env::current_exe().expect("invariant: test binary"),
            );
            command
                .args([
                    "--exact",
                    "runtime_flags::tests::weight_flags_honor_canonical_and_legacy_names",
                ])
                .env(CHILD, "1");
            for (flag, value) in FLAGS {
                let alias = flag.replacen("SARAGOSSA_", "RETI_", 1);
                command.env_remove(flag).env_remove(&alias);
                command.env(if legacy { alias.as_str() } else { flag }, value);
            }
            let output = command.output().expect("invariant: test subprocess");
            assert!(
                output.status.success(),
                "legacy={legacy}: {}",
                String::from_utf8_lossy(&output.stdout)
            );
        }
    }

    #[test]
    fn decode_interval_nanos_for_rate_converts_tok_s_to_interval() {
        assert_eq!(decode_interval_nanos_for_rate(25.0), Some(40_000_000));
    }

    #[test]
    fn decode_interval_nanos_for_rate_rejects_invalid_rates() {
        assert_eq!(decode_interval_nanos_for_rate(0.0), None);
        assert_eq!(decode_interval_nanos_for_rate(-1.0), None);
        assert_eq!(decode_interval_nanos_for_rate(f64::NAN), None);
    }

    #[test]
    fn scratch_cap_uses_gib_and_rejects_invalid_values() {
        assert_eq!(scratch_cap_bytes_from_env(Some("13")), 13 * GIB_BYTES);
        assert_eq!(
            scratch_cap_bytes_from_env(Some("0")),
            DEFAULT_SCRATCH_CAP_GB * GIB_BYTES
        );
        assert_eq!(
            scratch_cap_bytes_from_env(Some("invalide")),
            DEFAULT_SCRATCH_CAP_GB * GIB_BYTES
        );
    }

    #[test]
    fn legacy_alias_maps_canonical_prefix_only() {
        assert_eq!(
            legacy_alias("SARAGOSSA_RUST_TRUC").as_deref(),
            Some("RETI_RUST_TRUC")
        );
        // Un nom hors préfixe canonique n'a pas d'alias : il est lu tel quel.
        assert_eq!(legacy_alias("HF_HOME"), None);
        assert_eq!(legacy_alias("RETI_RUST_TRUC"), None);
    }

    #[cfg(gpu_metal)]
    #[test]
    fn gated_delta_nax_hv32_requires_opt_in() -> std::io::Result<()> {
        const CHILD: &str = "SARAGOSSA_TEST_NAX_FLAGS_CHILD";
        if let Ok(expected) = std::env::var(CHILD) {
            assert_eq!(gated_delta_nax_hv32_enabled(), expected == "hv32");
            assert_eq!(prefill_linear_nax_enabled(), expected != "off");
            return Ok(());
        }
        // Un processus neuf par cas évite de partager les OnceLock ou de
        // modifier l'environnement global des autres oracles GPU.
        for (hv32, global, expected) in [
            (None, None, "hv48"),
            (Some("0"), None, "hv48"),
            (Some("1"), None, "hv32"),
            (Some("1"), Some("0"), "off"),
        ] {
            let mut command = std::process::Command::new(std::env::current_exe()?);
            command
                .args([
                    "--exact",
                    "runtime_flags::tests::gated_delta_nax_hv32_requires_opt_in",
                    "--nocapture",
                ])
                .env(CHILD, expected);
            for flag in ["GATED_DELTA_NAX_HV32", "PREFILL_LINEAR_NAX"] {
                command.env_remove(format!("SARAGOSSA_RUST_{flag}"));
                command.env_remove(format!("RETI_RUST_{flag}"));
            }
            if let Some(value) = hv32 {
                command.env("SARAGOSSA_RUST_GATED_DELTA_NAX_HV32", value);
            }
            if let Some(value) = global {
                command.env("SARAGOSSA_RUST_PREFILL_LINEAR_NAX", value);
            }
            let output = command.output()?;
            assert!(
                output.status.success(),
                "hv32={hv32:?}, global={global:?}:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        Ok(())
    }

    // Les tests d'env passent par `test_support::env_guard` : verrou unique,
    // restauration à la sortie.

    #[test]
    fn env_var_exact_preserves_values_without_legacy_fallback() {
        let mut env = crate::test_support::env_guard();
        let name = "SARAGOSSA_TEST_EXACT";
        let legacy = "RETI_TEST_EXACT";
        env.remove(name);
        env.set(legacy, "herite");
        assert_eq!(env_var_exact(name), None);
        for value in ["", "  canonique  "] {
            env.set(name, value);
            assert_eq!(env_var_exact(name).as_deref(), Some(value));
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            env.set(name, std::ffi::OsStr::from_bytes(&[0xff]));
            assert_eq!(env_var_exact(name), None);
        }
        env.remove(name);
        env.remove(legacy);
    }

    #[test]
    fn env_var_prefers_canonical_over_legacy() {
        let mut env = crate::test_support::env_guard();
        env.set("SARAGOSSA_TEST_PRIORITE", "canonique");
        env.set("RETI_TEST_PRIORITE", "herite");
        assert_eq!(
            env_var("SARAGOSSA_TEST_PRIORITE").as_deref(),
            Some("canonique")
        );
        env.remove("SARAGOSSA_TEST_PRIORITE");
        env.remove("RETI_TEST_PRIORITE");
    }

    #[cfg(feature = "stt")]
    #[test]
    fn stt_kill_switches_honour_zero_and_one() {
        let mut env = crate::test_support::env_guard();
        for (name, read) in [
            ("SARAGOSSA_STT_MEL_SERIAL", stt_mel_serial as fn() -> bool),
            (
                "SARAGOSSA_STT_DEC_ATTN_BF16",
                stt_dec_attn_bf16 as fn() -> bool,
            ),
        ] {
            env.remove(name);
            assert!(!read(), "{name} absent");
            env.set(name, "0");
            assert!(!read(), "{name}=0");
            env.set(name, "1");
            assert!(read(), "{name}=1");
            env.remove(name);
        }
    }

    #[test]
    fn env_var_falls_back_to_legacy_prefix() {
        let mut env = crate::test_support::env_guard();
        env.remove("SARAGOSSA_TEST_REPLI");
        env.set("RETI_TEST_REPLI", "herite");
        assert_eq!(env_var("SARAGOSSA_TEST_REPLI").as_deref(), Some("herite"));
        assert!(env_present("SARAGOSSA_TEST_REPLI"));
        env.remove("RETI_TEST_REPLI");
    }

    #[test]
    fn suffix_draft_parses_flag_and_params() {
        use crate::decoder::SuffixParams;
        assert_eq!(super::parse_suffix_draft("0"), None);
        assert_eq!(
            super::parse_suffix_draft("1"),
            Some(SuffixParams {
                min_match: 4,
                min_prob: 0.1
            })
        );
        assert_eq!(
            super::parse_suffix_draft("6:1"),
            Some(SuffixParams {
                min_match: 6,
                min_prob: 1.0
            })
        );
        assert_eq!(super::parse_suffix_draft("6:1.5"), None);
        assert_eq!(super::parse_suffix_draft("x:0.1"), None);
    }

    #[test]
    fn env_flag_honours_legacy_prefix() {
        let mut env = crate::test_support::env_guard();
        env.remove("SARAGOSSA_TEST_DRAPEAU");
        env.set("RETI_TEST_DRAPEAU", "1");
        assert!(env_flag("SARAGOSSA_TEST_DRAPEAU", false));
        env.remove("RETI_TEST_DRAPEAU");
        assert!(!env_flag("SARAGOSSA_TEST_DRAPEAU", false));
    }

    #[cfg(gpu_metal)]
    #[test]
    fn fresh_history_follows_prompt_length() {
        assert!(fresh_for_prompt(true, 128, 26));
        assert!(fresh_for_prompt(true, 128, 128));
        assert!(!fresh_for_prompt(true, 128, 128 + 1));
        assert!(!fresh_for_prompt(true, 128, 732));
        assert!(!fresh_for_prompt(false, 128, 26));
        assert!(!fresh_for_prompt(true, 0, 1));
        assert_eq!(MTP_FRESH_FOR_PROMPT.get(), None);
        {
            let _long = MtpHistoryForPrompt::enter(usize::MAX);
            assert_eq!(MTP_FRESH_FOR_PROMPT.get(), Some(false));
            {
                let _nested = MtpHistoryForPrompt::enter(0);
                assert_eq!(MTP_FRESH_FOR_PROMPT.get(), Some(mtp_fresh_cache_env()));
            }
            assert_eq!(MTP_FRESH_FOR_PROMPT.get(), Some(false));
        }
        assert_eq!(MTP_FRESH_FOR_PROMPT.get(), None);
    }

    #[test]
    fn legacy_warning_fires_once_per_variable() {
        // L'avertissement doit rester un signal de dépréciation, pas un bruit
        // répété à chaque lecture : une boucle de decode lit ces flags souvent.
        assert!(claim_legacy_warning("RETI_TEST_UNIQUE"));
        assert!(!claim_legacy_warning("RETI_TEST_UNIQUE"));
        assert!(claim_legacy_warning("RETI_TEST_AUTRE"));
    }
}

/// Options du second niveau SSD de `serve`, désactivé sans répertoire explicite.
/// `SARAGOSSA_SERVE_PREFIX_SSD_DIR` désigne un répertoire privé dédié ;
/// `SARAGOSSA_SERVE_PREFIX_SSD_GIB` borne les octets persistants (32 Gio par défaut).
/// Le staging RAM a son propre plafond, voir [`serve_prefix_ssd_staging_bytes`]. Les préfixes courts, jusqu'à
/// `SARAGOSSA_SERVE_PREFIX_SSD_PRIORITY_TOKENS` (4096), sont évincés après les
/// autres ; chaque classe suit un LRU. Aucune priorité n'est reçue du réseau.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServePrefixSsdOptions {
    /// Répertoire privé sous contrôle de l'opérateur.
    pub directory: Option<std::path::PathBuf>,
    /// Budget disque en Gio entiers, strictement positif.
    pub gib: u64,
    /// Longueur maximale des préfixes prioritaires ; zéro désactive la priorité.
    pub priority_tokens: usize,
}
impl ServePrefixSsdOptions {
    /// Lit les options ; une valeur mal formée est refusée, jamais ignorée.
    ///
    /// # Errors
    /// Renvoie une erreur pour un entier invalide, nul ou trop grand.
    pub fn from_env() -> crate::Result<Self> {
        let number = |name: &str, default: u64| -> crate::Result<u64> {
            env_var(name).map_or(Ok(default), |value| {
                value
                    .parse()
                    .map_err(|_| crate::InferError::Config(format!("{name}: entier invalide")))
            })
        };
        let options = Self {
            directory: env_var_os("SARAGOSSA_SERVE_PREFIX_SSD_DIR")
                .filter(|value| !value.is_empty())
                .map(std::path::PathBuf::from),
            gib: number("SARAGOSSA_SERVE_PREFIX_SSD_GIB", 32)?,
            priority_tokens: usize::try_from(number(
                "SARAGOSSA_SERVE_PREFIX_SSD_PRIORITY_TOKENS",
                4096,
            )?)
            .map_err(|_| crate::InferError::Config("priorité SSD trop grande".into()))?,
        };
        options.bytes()?;
        Ok(options)
    }
    /// Convertit le budget en octets sans débordement.
    ///
    /// # Errors
    /// Refuse zéro et les dépassements de capacité.
    pub fn bytes(&self) -> crate::Result<u64> {
        self.gib
            .checked_mul(1024 * 1024 * 1024)
            .filter(|&bytes| bytes > 0)
            .ok_or_else(|| crate::InferError::Config("budget SSD invalide".into()))
    }
}

/// Plafond RAM de préparation SSD, indépendant du disque : un quart du minimum
/// entre RAM physique et budget mémoire explicite de `serve` (512 Mio si tous
/// deux sont inconnus). `SARAGOSSA_SERVE_PREFIX_SSD_STAGING_MIB` le remplace en Mio.
/// La garde mémoire vérifie séparément l'empreinte courante avant toute copie.
///
/// # Errors
/// Refuse une valeur nulle, mal formée ou dépassant la capacité en octets.
pub fn serve_prefix_ssd_staging_bytes() -> crate::Result<u64> {
    let value = env_var("SARAGOSSA_SERVE_PREFIX_SSD_STAGING_MIB");
    prefix_ssd_staging_bytes(
        value.as_deref(),
        crate::memory_guard::host_memory_bytes(),
        serve_memory_static_cap_bytes(),
    )
}

/// Résout le plafond sans accéder à l'environnement ni sonder la machine.
pub(crate) fn prefix_ssd_staging_bytes(
    explicit_mib: Option<&str>,
    host_bytes: Option<u64>,
    serve_cap_bytes: Option<u64>,
) -> crate::Result<u64> {
    let Some(value) = explicit_mib else {
        // Une seule copie en vol : réserver au plus un quart du budget de base
        // laisse la majorité aux poids, au cache actif et au décodage.
        return Ok(host_bytes
            .into_iter()
            .chain(serve_cap_bytes)
            .min()
            .map_or(512 << 20, |bytes| (bytes / 4).max(1)));
    };
    let mib = value
        .parse::<u64>()
        .map_err(|_| crate::InferError::Config("staging SSD : entier invalide".into()))?;
    mib.checked_mul(1 << 20)
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| crate::InferError::Config("staging SSD : plafond invalide".into()))
}

/// Trame échantillonnée du code predictor TTS en un command buffer : projection,
/// 15 têtes, tirage top-k/top-p et gather d'embedding sur GPU, un seul
/// readback par trame. Défaut ON ; `SARAGOSSA_TTS_CP_FUSED=0` rétablit le
/// chemin pas à pas (projection et tirage CPU). Sans effet sur le glouton.
#[cfg(feature = "tts")]
pub(crate) fn tts_cp_fused_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_CP_FUSED", true))
}

/// Couches du code predictor en 8 dispatches dans la trame fusionnée (QKV
/// concaténé, norm+RoPE de Q et K avec append K/V, gate+up+SwiGLU et
/// down+résiduel u6). Sorties identiques au bit au chemin général. Défaut ON ;
/// `SARAGOSSA_TTS_CP_FUSED_KERNELS=0` rétablit les 16 dispatches par couche.
#[cfg(feature = "tts")]
pub(crate) fn tts_cp_fused_kernels_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_CP_FUSED_KERNELS", true))
}

/// Dispatches fusionnés de la trame TTS, identiques au bit : q, k et v non
/// concaténés en un seul qmv u6 (trois dispatches → un, talker compris) et
/// biais de la projection du code predictor dans son qmv. Défaut ON ;
/// `SARAGOSSA_TTS_MERGED_DISPATCHES=0` rétablit les dispatches séparés.
#[cfg(feature = "tts")]
pub(crate) fn tts_merged_dispatches_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_MERGED_DISPATCHES", true))
}

/// Couches du talker TTS dans la même couche fusionnée à 8 dispatches que le
/// code predictor (QKV concaténé copié une fois, ~190 Mo en u6 sur le 1.7B).
/// Sorties identiques au bit au chemin général. Défaut ON ;
/// `SARAGOSSA_TTS_TALKER_FUSED_KERNELS=0` rétablit les 16 dispatches par couche.
#[cfg(feature = "tts")]
pub(crate) fn tts_talker_fused_kernels_enabled() -> bool {
    #[cfg(all(test, gpu_metal))]
    if let Some(forced) = TTS_TALKER_FUSED_KERNELS_TEST_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_TALKER_FUSED_KERNELS", true))
}

#[cfg(all(test, gpu_metal, feature = "tts"))]
thread_local! {
    /// Couches encodées par la voie TTS fusionnée sur ce thread, pour prouver
    /// qu'un test compare bien deux chemins distincts.
    pub(crate) static TTS_FUSED_LAYER_ENCODES: Cell<usize> = const { Cell::new(0) };
}

/// Force les couches du talker sur ce thread, puis rétablit le réglage précédent.
#[cfg(all(test, gpu_metal, feature = "tts"))]
pub(crate) fn with_tts_talker_fused_kernels_override<R>(
    enabled: bool,
    run: impl FnOnce() -> R,
) -> R {
    with_test_override(&TTS_TALKER_FUSED_KERNELS_TEST_OVERRIDE, enabled, run)
}

/// Codec TTS streaming sur un thread dédié, en recouvrement de la génération
/// des trames suivantes ; les lots en attente sont fusionnés quand le codec
/// prend du retard. Défaut ON ; `SARAGOSSA_TTS_CODEC_OVERLAP=0` rétablit le
/// décodage synchrone dans le callback de trame. PCM identique par causalité.
#[cfg(feature = "tts")]
pub(crate) fn tts_codec_overlap_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_CODEC_OVERLAP", true))
}

/// Préfixe du codec TTS (projections RVQ, `pre_conv`, `pre_transformer`,
/// upsampling) sur GPU, dans le command buffer de la section `decoder.decoder`.
/// Le CPU ne garde que la somme des embeddings RVQ. Écart au préfixe CPU mesuré
/// par `codec_gpu_prefix_matches_cpu_prefix`. Défaut ON ;
/// `SARAGOSSA_TTS_CODEC_GPU_PREFIX=0` rétablit le préfixe CPU (oracle).
#[cfg(feature = "tts")]
pub(crate) fn tts_codec_gpu_prefix_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_CODEC_GPU_PREFIX", true))
}

/// Convolutions du codec TTS GPU en tuiles (im2col implicite en mémoire
/// threadgroup, conv2 + raccord résiduel fusionnés) au lieu du kernel gather
/// un thread par sortie. Même ordre d'accumulation par sortie : PCM identique
/// au bit (`codec_gpu_tiled_conv_matches_gather`). Défaut ON ;
/// `SARAGOSSA_TTS_CODEC_CONV_TILED=0` rétablit le kernel gather.
#[cfg(feature = "tts")]
pub(crate) fn tts_codec_conv_tiled_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_CODEC_CONV_TILED", true))
}

/// Tirage TTS GPU : sélection partielle exacte des 64 premiers rangs (tri
/// par blocs de 64 puis fusions) au lieu du tri bitonique complet, quand
/// `top_k <= 64`. Mêmes rangs au bit près. Défaut ON ;
/// `SARAGOSSA_TTS_SAMPLER_TOPK=0` rétablit le tri complet.
#[cfg(feature = "tts")]
pub(crate) fn tts_sampler_partial_topk_enabled() -> bool {
    if let Some(enabled) = TTS_SAMPLER_TOPK_OVERRIDE.with(std::cell::Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_SAMPLER_TOPK", true))
}

thread_local! {
    static TTS_SAMPLER_TOPK_OVERRIDE: std::cell::Cell<Option<bool>> = const {
        std::cell::Cell::new(None)
    };
}

/// Force la sélection partielle du tirage TTS pendant `work` (oracles).
#[cfg(all(test, feature = "tts"))]
pub(crate) fn with_tts_sampler_partial_topk<T>(enabled: bool, work: impl FnOnce() -> T) -> T {
    let previous = TTS_SAMPLER_TOPK_OVERRIDE.with(|flag| flag.replace(Some(enabled)));
    let out = work();
    TTS_SAMPLER_TOPK_OVERRIDE.with(|flag| flag.set(previous));
    out
}

/// Sampler GPU top-k/top-p : balayage simdgroup (`sample_topk_scan_*`, 8192
/// logits par threadgroup, fusion en une simdgroup) au lieu des 20 réductions
/// par bloc de 256 et de la fusion sérielle. Même top-k trié, donc même
/// token ; un logit NaN, infini ou égal à -FLT_MAX rend la main aux kernels
/// historiques sur le GPU. Défaut ON ; `SARAGOSSA_GPU_SAMPLER_TOPK_SCAN=0`
/// rétablit le chemin historique (old name `SARAGOSSA_SAMPLER_TOPK_SCAN`).
///
/// Contrat : la régularité est jugée sur la valeur classée, donc APRÈS le
/// softcap (`cap * tanh(x / cap)`), comme le chemin historique qui classe
/// les logits plafonnés. Un ±inf brut devient ±cap, fini, et reste sur le
/// balayage ; un NaN reste NaN et part en repli. Sans softcap, la valeur
/// classée est le logit brut.
pub(crate) fn sampler_topk_scan_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = SAMPLER_TOPK_SCAN_OVERRIDE.with(std::cell::Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        env_flag_renamed(
            "SARAGOSSA_GPU_SAMPLER_TOPK_SCAN",
            &["SARAGOSSA_SAMPLER_TOPK_SCAN"],
            true,
        )
    })
}

#[cfg(test)]
thread_local! {
    static SAMPLER_TOPK_SCAN_OVERRIDE: std::cell::Cell<Option<bool>> = const {
        std::cell::Cell::new(None)
    };
}

/// Force le balayage du sampler GPU top-k pendant `work` (oracles).
#[cfg(test)]
pub(crate) fn with_sampler_topk_scan<T>(enabled: bool, work: impl FnOnce() -> T) -> T {
    let previous = SAMPLER_TOPK_SCAN_OVERRIDE.with(|flag| flag.replace(Some(enabled)));
    let out = work();
    SAMPLER_TOPK_SCAN_OVERRIDE.with(|flag| flag.set(previous));
    out
}

/// Tirage CPU top-k : sélection des `k` premiers rangs en un balayage des
/// probabilités (seuil sur la clé `total_cmp` du k-ième) au lieu de
/// `select_nth_unstable` sur 248k couples. `by_rank` est un ordre total strict :
/// mêmes rangs, même ordre, au bit près. Défaut ON ;
/// `SARAGOSSA_CPU_SAMPLER_TOPK_SCAN=0` rétablit la sélection historique (old
/// name `SARAGOSSA_SAMPLING_TOPK_SCAN`).
pub(crate) fn sampling_topk_scan_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = SAMPLING_TOPK_SCAN_OVERRIDE.with(std::cell::Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        env_flag_renamed(
            "SARAGOSSA_CPU_SAMPLER_TOPK_SCAN",
            &["SARAGOSSA_SAMPLING_TOPK_SCAN"],
            true,
        )
    })
}

#[cfg(test)]
thread_local! {
    static SAMPLING_TOPK_SCAN_OVERRIDE: std::cell::Cell<Option<bool>> = const {
        std::cell::Cell::new(None)
    };
}

/// Force la sélection top-k par balayage pendant `work` (oracles).
#[cfg(test)]
pub(crate) fn with_sampling_topk_scan<T>(enabled: bool, work: impl FnOnce() -> T) -> T {
    let previous = SAMPLING_TOPK_SCAN_OVERRIDE.with(|flag| flag.replace(Some(enabled)));
    let out = work();
    SAMPLING_TOPK_SCAN_OVERRIDE.with(|flag| flag.set(previous));
    out
}

/// Active les mesures mémoire TTS, séparées des mesures de latence.
#[cfg(feature = "tts")]
pub(crate) fn tts_memory_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_MEMORY_PROFILE", false))
}

/// Lance la sonde externe `footprint` à chaque nouvelle phase du profil mémoire.
#[cfg(feature = "tts")]
pub(crate) fn tts_memory_probe_enabled() -> bool {
    env_flag("SARAGOSSA_TTS_MEMORY_PROBE", false)
}

/// Évite la copie CPU et l'upload de la table texte inutilisée par le talker.
#[cfg(feature = "tts")]
pub(crate) fn tts_compact_talker_embedding_enabled() -> bool {
    env_flag("SARAGOSSA_TTS_COMPACT_TALKER_EMBEDDING", true)
}

/// Ne charge pas les poids d'encodage audio dans le décodeur de synthèse.
#[cfg(feature = "tts")]
pub(crate) fn tts_codec_decoder_only_enabled() -> bool {
    env_flag("SARAGOSSA_TTS_CODEC_DECODER_ONLY", true)
}

/// Relit les poids CPU du codec à leur premier usage après l'upload Metal.
#[cfg(feature = "tts")]
pub(crate) fn tts_codec_lazy_cpu_enabled() -> bool {
    env_flag("SARAGOSSA_TTS_CODEC_LAZY_CPU", true)
}

/// Force le décodage glouton TTS historique pour les oracles.
#[must_use]
pub fn tts_greedy_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = TTS_GREEDY_OVERRIDE.with(std::cell::Cell::get) {
        return enabled;
    }
    env_flag("SARAGOSSA_TTS_GREEDY", false)
}

#[cfg(test)]
thread_local! {
    static TTS_GREEDY_OVERRIDE: std::cell::Cell<Option<bool>> = const {
        std::cell::Cell::new(None)
    };
}

#[cfg(all(test, feature = "tts"))]
pub(crate) fn with_tts_greedy_for_test<T>(enabled: bool, run: impl FnOnce() -> T) -> T {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TTS_GREEDY_OVERRIDE.with(|flag| flag.set(self.0));
        }
    }
    let _reset = Reset(TTS_GREEDY_OVERRIDE.with(|flag| flag.replace(Some(enabled))));
    run()
}
