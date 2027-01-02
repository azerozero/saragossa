//! Runtime flags and instrumentation of the decoder.

pub(crate) mod kernel_profile;
#[cfg(gpu_metal)]
mod kv;
#[cfg(all(test, gpu_metal))]
pub(crate) use kv::with_kv_format_override;
#[cfg(gpu_metal)]
pub(crate) use kv::{kv_bf16_dense, kv_format_for, kv_quant_format, KvFormat};
#[cfg(gpu_metal)]
pub(crate) mod metal_flags;
pub(crate) mod olala;
#[cfg(any(gpu_metal, feature = "tts"))]
mod ops;
#[cfg(all(gpu_metal, feature = "devtools"))]
pub(crate) mod pairwise;

mod profile;
#[cfg(all(test, gpu_metal))]
pub(crate) use profile::acceleration_keys;
#[cfg(gpu_metal)]
pub(crate) use profile::switch_source;
pub use profile::{
    AccelerationSection, ModelEntry, Profile, ProfileError, Resolved, ServeSection,
    SpeculationSection, HOT_KEYS, PRESETS,
};

mod diagnostics;
pub use diagnostics::{diagnostic_settings, DiagnosticSettings, MetalSettings};

#[cfg(any(gpu_metal, all(test, feature = "devtools")))]
use std::cell::Cell;
#[cfg(gpu_metal)]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering as AtomicOrdering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[cfg(feature = "devtools")]
pub(crate) const DEV_LAYER_LIMIT: &str = "SARAGOSSA_DEV_LAYER_LIMIT";

#[cfg(all(feature = "devtools", feature = "serve"))]
static SERVE_FULL_DEPTH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Keep all server engines and reloads at native depth, even in a developer shell.
#[cfg(all(feature = "devtools", feature = "serve"))]
pub fn disable_dev_layer_limit() {
    SERVE_FULL_DEPTH.store(true, AtomicOrdering::Relaxed);
}

/// Read once per load. Fixture tests use thread-local overrides only.
#[cfg(feature = "devtools")]
pub(crate) fn dev_layer_limit(native: usize) -> crate::Result<Option<usize>> {
    #[cfg(feature = "serve")]
    if SERVE_FULL_DEPTH.load(AtomicOrdering::Relaxed) {
        return Ok(None);
    }
    #[cfg(test)]
    match DEV_LAYER_LIMIT_OVERRIDE.with(Cell::get) {
        None => return Ok(None),
        Some(TestLayerLimit::Value(value)) => {
            return parse_dev_layer_limit(Some(value.as_ref()), native);
        }
        Some(TestLayerLimit::Environment) => {}
    }
    parse_dev_layer_limit(env_var_os_exact(DEV_LAYER_LIMIT).as_deref(), native)
}

#[cfg(feature = "devtools")]
pub(crate) fn report_dev_layer_limit(n: usize, native: usize) {
    use std::io::Write as _;
    let _ = writeln!(
        std::io::stderr(),
        "saragossa: {DEV_LAYER_LIMIT}={n}, running {n} of {native} layers (development only)"
    );
}

#[cfg(feature = "devtools")]
fn parse_dev_layer_limit(
    value: Option<&std::ffi::OsStr>,
    native: usize,
) -> crate::Result<Option<usize>> {
    let Some(value) = value else {
        return Ok(None);
    };
    value
        .to_str()
        .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| (1..native).contains(n))
        .map(Some)
        .ok_or_else(|| {
            crate::InferError::Config(format!(
                "{DEV_LAYER_LIMIT} must be a decimal integer 1 <= N < {native} (native layers)"
            ))
        })
}

#[cfg(all(test, feature = "devtools"))]
#[derive(Clone, Copy)]
enum TestLayerLimit {
    Value(&'static str),
    Environment,
}

#[cfg(all(test, feature = "devtools"))]
thread_local! {
    static DEV_LAYER_LIMIT_OVERRIDE: Cell<Option<TestLayerLimit>> = const { Cell::new(None) };
}

#[cfg(all(test, feature = "devtools"))]
pub(crate) fn with_dev_layer_limit<R>(value: &'static str, run: impl FnOnce() -> R) -> R {
    with_test_override(&DEV_LAYER_LIMIT_OVERRIDE, TestLayerLimit::Value(value), run)
}

/// Real decoder goldens opt into the same environment as CLI evaluations.
#[cfg(all(test, feature = "devtools"))]
pub(crate) fn with_env_dev_layer_limit<R>(run: impl FnOnce() -> R) -> R {
    with_test_override(&DEV_LAYER_LIMIT_OVERRIDE, TestLayerLimit::Environment, run)
}

#[cfg(feature = "devtools")]
#[test]
fn fixtures_and_serve_ignore_dev_layer_limit() -> std::result::Result<(), Box<dyn std::error::Error>>
{
    // The server switch is process-wide and permanent, including on reload.
    const CHILD: &str = "SARAGOSSA_TEST_SERVE_FULL_DEPTH";
    if std::env::var_os(CHILD).is_some() {
        assert_eq!(dev_layer_limit(4)?, None);
        assert_eq!(with_env_dev_layer_limit(|| dev_layer_limit(4))?, Some(3));
        assert_eq!(dev_layer_limit(4)?, None);
        #[cfg(feature = "serve")]
        {
            let read = |value| with_dev_layer_limit(value, || dev_layer_limit(4));
            assert_eq!(read("2")?, Some(2));
            disable_dev_layer_limit();
            assert_eq!(read("2")?, None);
            assert_eq!(read("invalid")?, None);
            assert_eq!(with_env_dev_layer_limit(|| dev_layer_limit(4))?, None);
        }
        return Ok(());
    }

    let output = std::process::Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            "runtime_flags::fixtures_and_serve_ignore_dev_layer_limit",
        ])
        .env(CHILD, "1")
        .env(DEV_LAYER_LIMIT, "3")
        .output()?;
    assert!(
        output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "{output:?}"
    );
    Ok(())
}

#[cfg(feature = "devtools")]
#[test]
fn dev_layer_limit_requires_a_strict_nonempty_prefix() -> crate::Result<()> {
    let parse = |s: &str| parse_dev_layer_limit(Some(s.as_ref()), 40);
    assert_eq!(parse_dev_layer_limit(None, 40)?, None);
    assert_eq!(parse("1")?, Some(1));
    assert_eq!(parse("4")?, Some(4));
    assert_eq!(parse("39")?, Some(39));
    for bad in [
        "",
        "0",
        "-1",
        "+1",
        " 4",
        "4 ",
        "4.5",
        "x",
        "40",
        "41",
        "18446744073709551616",
    ] {
        assert!(
            matches!(parse(bad), Err(crate::InferError::Config(message))
            if message.contains(DEV_LAYER_LIMIT)),
            "{bad:?}"
        );
    }
    assert!(parse_dev_layer_limit(Some("1".as_ref()), 1).is_err());
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        assert!(parse_dev_layer_limit(Some(std::ffi::OsStr::from_bytes(&[0xff])), 40).is_err());
    }
    Ok(())
}

/// Independent single-row MoE switches with a legacy dispatch fallback.
/// The resident caller also checks checkpoint shapes.
#[cfg(gpu_metal)]
fn qwen4_dec_flag(
    index: usize,
    name: &str,
    cached: &'static OnceLock<bool>,
    default: bool,
) -> bool {
    #[cfg(test)]
    if let Some(flags) = QWEN4_DEC_TEST_OVERRIDE.with(Cell::get) {
        return flags[index];
    }
    #[cfg(not(test))]
    let _ = index;
    *cached.get_or_init(|| env_flag(name, default))
}

/// Only explicit requests enter folded validation and decline diagnostics
/// when the executor or checkpoint cannot use three-launch MoE.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_moe_decode(available: bool) -> bool {
    qwen4_moe_decode_override().unwrap_or(available)
}

// NOTE: Other cached flags retain their existing invalid-value policy.
// For MoE decode, a typo must not override the exact preset or turn the
// implicit default into an explicit request to build the pipelines.
fn parse_qwen4_moe_decode(value: &str) -> Option<bool> {
    let setting = env_flag_value(value);
    if setting.is_none() {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            stderrln!(
                "saragossa: invalid SARAGOSSA_QWEN4_MOE_DECODE, expected 0/false/off or 1/true/on. \
                 Using the profile or default"
            );
        });
    }
    setting
}

#[cfg(any(test, gpu_metal))]
pub(crate) fn qwen4_moe_decode_override() -> Option<bool> {
    #[cfg(all(test, gpu_metal))]
    if let Some(enabled) = QWEN4_MOE_DECODE_OVERRIDE.with(Cell::get) {
        return Some(enabled);
    }
    const NAME: &str = "SARAGOSSA_QWEN4_MOE_DECODE";
    static ENABLED: OnceLock<Option<bool>> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let value = env_var(NAME)?;
        parse_qwen4_moe_decode(&value)
            .or_else(|| profile::lookup(NAME).as_deref().and_then(env_flag_value))
    })
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_moe_decode<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_MOE_DECODE_OVERRIDE, enabled, run)
}

/// Parallel selection for the single-row 256-expert top-8 softmax.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_dec_topk_par() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    qwen4_dec_flag(0, "SARAGOSSA_QWEN4_DEC_TOPK_PAR", &ENABLED, true)
}

/// Combine routed and shared outputs in one dispatch when there is no residual.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_dec_combine_fused() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    qwen4_dec_flag(1, "SARAGOSSA_QWEN4_DEC_COMBINE_FUSED", &ENABLED, true)
}

/// One output per threadgroup for the resident f32 router.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_dec_router_wide() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    qwen4_dec_flag(2, "SARAGOSSA_QWEN4_DEC_ROUTER_WIDE", &ENABLED, true)
}

/// Two dispatches per eligible AR or verification HC site, independent of the
/// earlier combine/norm and down/injection switch.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_hc_boundary() -> bool {
    qwen4_hc_boundary_override().unwrap_or(true)
}

#[cfg(gpu_metal)]
pub(crate) fn qwen4_hc_boundary_override() -> Option<bool> {
    #[cfg(test)]
    if let Some(enabled) = QWEN4_HC_BOUNDARY_TEST_OVERRIDE.with(Cell::get) {
        return Some(enabled);
    }
    static ENABLED: OnceLock<Option<bool>> = OnceLock::new();
    cached_flag("SARAGOSSA_QWEN4_HC_BOUNDARY", &ENABLED)
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_hc_boundary<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_HC_BOUNDARY_TEST_OVERRIDE, enabled, run)
}

/// Record a resident decode command during the preceding submission.
/// Set `SARAGOSSA_QWEN4_ENCODE_AHEAD=0` to restore serial recording.
#[cfg(any(test, gpu_metal))]
pub(crate) fn qwen4_encode_ahead() -> bool {
    #[cfg(all(test, gpu_metal))]
    if let Some(enabled) = QWEN4_ENCODE_AHEAD_OVERRIDE.with(Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        const NAME: &str = "SARAGOSSA_QWEN4_ENCODE_AHEAD";
        // An invalid override must not turn recording back on under exact.
        qwen4_encode_ahead_value(env_var(NAME).as_deref(), || profile::lookup(NAME))
    })
}

#[cfg(any(test, gpu_metal))]
fn qwen4_encode_ahead_value(
    value: Option<&str>,
    fallback: impl FnOnce() -> Option<String>,
) -> bool {
    let setting = value.and_then(|value| {
        let setting = env_flag_value(value);
        if setting.is_none() {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                stderrln!(
                    "saragossa: invalid SARAGOSSA_QWEN4_ENCODE_AHEAD, expected 0/false/off or \
                     1/true/on. Using the profile or default"
                );
            });
        }
        setting
    });
    setting
        .or_else(|| fallback().as_deref().and_then(env_flag_value))
        .unwrap_or(true)
}

#[test]
fn qwen4_encode_ahead_defaults_on_and_respects_serial_overrides() {
    for value in [None, Some("1"), Some("true"), Some("on"), Some("invalid")] {
        assert!(qwen4_encode_ahead_value(value, || None));
    }
    for value in ["0", "false", "off"] {
        assert!(!qwen4_encode_ahead_value(Some(value), || None));
    }
    #[cfg(all(gpu_metal, feature = "devtools"))]
    with_qwen4_encode_ahead(false, || {
        with_qwen4_encode_ahead(true, || assert!(qwen4_encode_ahead()));
        assert!(!qwen4_encode_ahead());
    });
}

#[cfg(all(test, gpu_metal, feature = "devtools"))]
pub(crate) fn with_qwen4_encode_ahead<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_ENCODE_AHEAD_OVERRIDE, enabled, run)
}

/// Host times without splitting encoders or enabling GPU counter sampling.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_decode_trace() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    cfg!(feature = "devtools")
        && *ENABLED.get_or_init(|| env_flag("SARAGOSSA_QWEN4_DECODE_TRACE", false))
}

/// Fuse hyper-connections only on resident, single-token trunk steps.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_hc_decode_fusion() -> bool {
    #[cfg(test)]
    if let Some(enabled) = QWEN4_HC_DECODE_TEST_OVERRIDE.with(Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        qwen4_hc_decode_fusion_value(env_var("SARAGOSSA_QWEN4_HC_DECODE_FUSION").as_deref())
    })
}

#[cfg(any(test, gpu_metal))]
fn qwen4_hc_decode_fusion_value(value: Option<&str>) -> bool {
    value.and_then(env_flag_value).unwrap_or(false)
}

#[test]
fn qwen4_hc_decode_fusion_requires_opt_in() {
    for value in [None, Some("0"), Some("invalid")] {
        assert!(!qwen4_hc_decode_fusion_value(value));
    }
    assert!(qwen4_hc_decode_fusion_value(Some("1")));
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_hc_decode_fusion<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_HC_DECODE_TEST_OVERRIDE, enabled, run)
}

#[cfg(all(test, gpu_metal))]
thread_local! {
    static QWEN4_DEC_TEST_OVERRIDE: Cell<Option<[bool; 3]>> = const { Cell::new(None) };
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_dec_flags<R>(flags: [bool; 3], run: impl FnOnce() -> R) -> R {
    struct Restore(Option<[bool; 3]>);
    impl Drop for Restore {
        fn drop(&mut self) {
            QWEN4_DEC_TEST_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let _restore = Restore(QWEN4_DEC_TEST_OVERRIDE.with(|slot| slot.replace(Some(flags))));
    run()
}

/// Only resident u6 proposal heads support a compact vocabulary. Keep 16k
/// confined to the acceptance oracle.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_draft_vocab() -> Option<usize> {
    draft_vocab_rows(env_var("SARAGOSSA_QWEN4_DRAFT_VOCAB").as_deref()).unwrap_or_else(|reason| {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            stderrln!("SARAGOSSA_QWEN4_DRAFT_VOCAB {reason}, using the full head");
        });
        None
    })
}

#[cfg(any(test, gpu_metal))]
fn draft_vocab_rows(value: Option<&str>) -> Result<Option<usize>, &'static str> {
    match value.map(str::trim) {
        None | Some("0") => Ok(None),
        Some("64000" | "64k") => Ok(Some(64_000)),
        Some("32000" | "32k") => Ok(Some(32_000)),
        Some(_) => Err("expects 0, 32000 (32k) or 64000 (64k)"),
    }
}

#[test]
fn qwen4_draft_vocab_requires_a_supported_size() {
    for value in [None, Some("0")] {
        assert_eq!(draft_vocab_rows(value), Ok(None));
    }
    for value in ["", "1", "16k", "65536"] {
        assert!(draft_vocab_rows(Some(value)).is_err());
    }
    for (value, rows) in [
        ("64000", 64_000),
        ("64k", 64_000),
        ("32000", 32_000),
        ("32k", 32_000),
    ] {
        assert_eq!(draft_vocab_rows(Some(value)), Ok(Some(rows)));
    }
}

/// Flash-Next verification shares the exact row prefill trunk by default.
/// `0` keeps the single-row replay and its full per-row captures.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_verify_batched_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_QWEN4_VERIFY_BATCHED", true))
}

/// Resolve the exact path once at checkpoint load. This read does not
/// initialize environment_sha256(), which separately hashes engine variables.
#[cfg(any(test, gpu_metal))]
pub(crate) fn chrome_trace_path() -> Option<&'static std::path::Path> {
    static PATH: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        env_var_os_exact("SARAGOSSA_TRACE_CHROME")
            .filter(|path| !path.is_empty())
            .map(std::path::PathBuf::from)
    })
    .as_deref()
}

/// Sections share the Chrome writer. A switch without a path enables nothing.
#[cfg(any(test, gpu_metal))]
pub(crate) fn trace_gpu_sections() -> bool {
    trace_gpu_mode().is_some()
}

#[cfg(any(test, gpu_metal))]
pub(crate) fn trace_gpu_dispatch() -> bool {
    trace_gpu_mode() == Some("dispatch")
}

#[cfg(any(test, gpu_metal))]
fn trace_gpu_mode() -> Option<&'static str> {
    static MODE: OnceLock<Option<&'static str>> = OnceLock::new();
    *MODE.get_or_init(|| {
        chrome_trace_path()?;
        match env_var_exact("SARAGOSSA_TRACE_GPU_SECTIONS").as_deref() {
            Some("1") => Some("sections"),
            Some("dispatch") => Some("dispatch"),
            _ => None,
        }
    })
}

#[cfg(any(test, gpu_metal))]
pub(crate) fn trace_gpu_sections_debug() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        trace_gpu_sections()
            && env_var_exact("SARAGOSSA_TRACE_GPU_SECTIONS_DEBUG").as_deref() == Some("1")
    })
}

/// Report one wall, wait and GPU breakdown per Qwen4 AR or FAST MTP prefill.
#[cfg(any(test, gpu_metal))]
pub(crate) fn qwen4_prefill_profile() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_QWEN4_PREFILL_PROFILE", false))
}

/// Non-exact projections and cooperative experts in Flash-Next row prefill.
#[cfg(any(test, gpu_metal))]
pub(crate) fn qwen4_prefill_fast() -> bool {
    #[cfg(all(test, gpu_metal))]
    if let Some(enabled) = QWEN4_PREFILL_FAST_TEST_OVERRIDE.with(Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        qwen4_prefill_fast_value(env_var("SARAGOSSA_QWEN4_PREFILL_FAST").as_deref())
    })
}

fn qwen4_prefill_fast_value(value: Option<&str>) -> bool {
    // NOTE: FAST is the default since card 46 (criterion v4 PASS on the fresh set G46,
    // R 0.511, UB 0.564). The exact preset also disables Steel and NA GEMM.
    value.and_then(env_flag_value).unwrap_or(true)
}

#[test]
fn qwen4_prefill_fast_defaults_on() {
    assert!(qwen4_prefill_fast_value(None));
    assert!(!qwen4_prefill_fast_value(Some("0")));
    assert!(qwen4_prefill_fast_value(Some("invalid")));
    assert!(qwen4_prefill_fast_value(Some("1")));
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_prefill_fast<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_PREFILL_FAST_TEST_OVERRIDE, enabled, run)
}

/// Only FAST Flash-Next prefill may request producer-side bf16 outputs.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_prefill_no_cast() -> bool {
    #[cfg(test)]
    if let Some(enabled) = QWEN4_PREFILL_NO_CAST_TEST_OVERRIDE.get() {
        return enabled && qwen4_prefill_fast();
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    qwen4_prefill_fast()
        && *ENABLED.get_or_init(|| {
            qwen4_prefill_no_cast_value(env_var("SARAGOSSA_QWEN4_PREFILL_NO_CAST").as_deref())
        })
}

#[cfg(any(test, gpu_metal))]
fn qwen4_prefill_no_cast_value(value: Option<&str>) -> bool {
    value.and_then(env_flag_value) == Some(true)
}

#[test]
fn qwen4_prefill_no_cast_is_opt_in() {
    for value in [
        None,
        Some(""),
        Some("invalid"),
        Some("0"),
        Some("off"),
        Some("false"),
    ] {
        assert!(!qwen4_prefill_no_cast_value(value), "{value:?}");
    }
    for value in ["1", "on", " TRUE "] {
        assert!(qwen4_prefill_no_cast_value(Some(value)), "{value}");
    }
    #[cfg(gpu_metal)]
    with_qwen4_prefill_no_cast(true, || {
        with_qwen4_prefill_fast(false, || assert!(!qwen4_prefill_no_cast()));
        with_qwen4_prefill_fast(true, || assert!(qwen4_prefill_no_cast()));
    });
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_prefill_no_cast<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_PREFILL_NO_CAST_TEST_OVERRIDE, enabled, run)
}

/// Suppress both candidate kernels for the reference arm on this test thread.
#[cfg(all(test, gpu_metal, feature = "devtools"))]
pub(crate) fn with_dn_baseline<R>(baseline: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&DN_BASELINE, baseline, run)
}

// Cache the override, not the current FAST scope. An explicit request stays
// visible to the dispatcher even when FAST is off.
#[cfg(gpu_metal)]
fn cached_flag(name: &str, cached: &OnceLock<Option<bool>>) -> Option<bool> {
    *cached.get_or_init(|| env_var(name).as_deref().and_then(env_flag_value))
}

/// Only an implicit default may decline a failed build. Keep dispatch and
/// buffer validation outside this decision so their errors always propagate.
#[cfg(any(test, gpu_metal))]
pub(crate) fn build_default_kernel<T>(
    switch: &str,
    setting: Option<bool>,
    warned: &std::sync::Once,
    build: impl FnOnce() -> crate::Result<T>,
) -> crate::Result<Option<T>> {
    if setting == Some(false) {
        return Ok(None);
    }
    match build() {
        Err(crate::InferError::Metal(error)) if setting.is_none() => {
            #[cfg(gpu_metal)]
            crate::chrome_trace::declined(switch);
            warned.call_once(|| {
                stderrln!("saragossa: {error}. Falling back to {switch}=0");
            });
            Ok(None)
        }
        result => result.map(Some),
    }
}

#[test]
fn default_kernel_build_policy() -> crate::Result<()> {
    let switch = "SARAGOSSA_QWEN4_HC_BOUNDARY";
    let warned = std::sync::Once::new();
    for setting in [None, Some(true)] {
        let pipeline = build_default_kernel(switch, setting, &warned, || Ok(42))?;
        assert_eq!(pipeline, Some(42));
    }
    let invalid = build_default_kernel(switch, None, &warned, || {
        Err::<(), _>(crate::InferError::Config("invalid setting".into()))
    });
    assert!(matches!(invalid, Err(crate::InferError::Config(_))));

    let mut attempts = 0;
    let mut unavailable = |setting| {
        build_default_kernel(switch, setting, &warned, || {
            attempts += 1;
            Err::<(), _>(crate::InferError::Metal("unsupported pipeline".into()))
        })
    };
    assert!(unavailable(Some(false))?.is_none());
    assert!(matches!(
        unavailable(Some(true)),
        Err(crate::InferError::Metal(message)) if message == "unsupported pipeline"
    ));
    assert!(!warned.is_completed());
    assert!(unavailable(None)?.is_none());
    assert!(warned.is_completed());
    assert_eq!(attempts, 2);
    Ok(())
}

#[cfg(gpu_metal)]
pub(crate) fn qwen4_dn_pipelined_override() -> Option<bool> {
    static SCAN: OnceLock<Option<bool>> = OnceLock::new();
    cached_flag("SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED", &SCAN)
}

#[cfg(gpu_metal)]
pub(crate) fn qwen4_dn_requested() -> [bool; 2] {
    #[cfg(all(test, feature = "devtools"))]
    if DN_BASELINE.with(Cell::get) == Some(true) {
        return [false; 2];
    }
    static PREWORK: OnceLock<bool> = OnceLock::new();
    [
        qwen4_dn_pipelined_override().unwrap_or_else(qwen4_prefill_fast),
        *PREWORK.get_or_init(|| env_flag("SARAGOSSA_QWEN4_PREFILL_DN_PREWORK", false)),
    ]
}

/// NOTE: Rounding both DeltaNet B+A operands to bf16 changes logits.
/// Enabling this by default requires passing the held-out KL gate.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_dn_ba_nax() -> bool {
    if !qwen4_dn_ba_nax_requested() {
        return false;
    }
    if !qwen4_prefill_fast() {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| stderrln!("saragossa: DN_BA_NAX ignored because FAST is off"));
        return false;
    }
    true
}

#[cfg(gpu_metal)]
pub(crate) fn qwen4_dn_ba_nax_requested() -> bool {
    #[cfg(test)]
    if let Some(enabled) = DN_BA_NAX_TEST_OVERRIDE.with(Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let Some(value) = env_var("SARAGOSSA_QWEN4_PREFILL_DN_BA_NAX") else {
            return false;
        };
        env_flag_value(&value).unwrap_or_else(|| {
            stderrln!("saragossa: invalid DN_BA_NAX setting, expected 0 or 1. Leaving it off");
            false
        })
    })
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_dn_ba_nax<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&DN_BA_NAX_TEST_OVERRIDE, enabled, run)
}

/// SIMD groups along M and N in one 64 × 64 DeltaNet projection tile.
#[cfg(any(test, gpu_metal))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DnU8Gemm {
    Simd4x1,
    Simd2x2,
}

#[cfg(any(test, gpu_metal))]
fn dn_u8_gemm_value(value: Option<&str>) -> Option<DnU8Gemm> {
    // Keep the original 4x1 meaning of boolean opt-ins.
    let value = value.unwrap_or("2x2").trim();
    if value.eq_ignore_ascii_case("2x2") {
        return Some(DnU8Gemm::Simd2x2);
    }
    match env_flag_value(value) {
        Some(false) => None,
        Some(true) => Some(DnU8Gemm::Simd4x1),
        None if value.eq_ignore_ascii_case("4x1") => Some(DnU8Gemm::Simd4x1),
        None => {
            stderrln!(
                "saragossa: invalid DN_U8_GEMM setting, expected 0/off, 1/on, 4x1 or 2x2. Leaving it off"
            );
            None
        }
    }
}

#[cfg(gpu_metal)]
pub(crate) const DN_U8_GEMM: &str = "SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM";

/// Cache the setting and whether it was explicit, independently of FAST.
#[cfg(gpu_metal)]
fn dn_u8_gemm_setting() -> (Option<DnU8Gemm>, bool) {
    #[cfg(test)]
    if let Some(mode) = DN_U8_TEST_OVERRIDE.with(Cell::get) {
        return (mode, true);
    }
    static MODE: OnceLock<(Option<DnU8Gemm>, bool)> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = env_var(DN_U8_GEMM);
        (dn_u8_gemm_value(value.as_deref()), value.is_some())
    })
}

#[cfg(gpu_metal)]
pub(crate) fn qwen4_dn_u8_gemm_override() -> Option<bool> {
    let (mode, explicit) = dn_u8_gemm_setting();
    explicit.then_some(mode.is_some())
}

#[cfg(gpu_metal)]
pub(crate) fn qwen4_dn_u8_gemm() -> Option<DnU8Gemm> {
    let (mode, explicit) = dn_u8_gemm_setting();
    if qwen4_prefill_fast() {
        return mode;
    }
    if explicit && mode.is_some() {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| stderrln!("saragossa: DN_U8_GEMM ignored because FAST is off"));
    }
    None
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_dn_u8_gemm<R>(mode: Option<DnU8Gemm>, run: impl FnOnce() -> R) -> R {
    with_test_override(&DN_U8_TEST_OVERRIDE, mode, run)
}

#[test]
fn dn_u8_gemm_defaults_to_2x2_and_preserves_boolean_aliases() {
    assert_eq!(dn_u8_gemm_value(None), Some(DnU8Gemm::Simd2x2));
    for value in ["0", "off", " OFF ", "false", "", "4x2"] {
        assert_eq!(dn_u8_gemm_value(Some(value)), None);
    }
    for value in ["1", "on", "true", "4x1", " 4X1 "] {
        assert_eq!(dn_u8_gemm_value(Some(value)), Some(DnU8Gemm::Simd4x1));
    }
    for value in ["2x2", " 2X2 "] {
        assert_eq!(dn_u8_gemm_value(Some(value)), Some(DnU8Gemm::Simd2x2));
    }
}

/// Compact single-expert tiles for Qwen4 FAST prefill only.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_prefill_moe_seg() -> bool {
    qwen4_prefill_fast() && qwen4_moe_seg_requested()
}

/// Keep an explicit request visible even when the FAST policy declines it.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_moe_seg_requested() -> bool {
    qwen4_moe_seg_override().unwrap_or_else(qwen4_prefill_fast)
}

#[cfg(gpu_metal)]
pub(crate) fn qwen4_moe_seg_override() -> Option<bool> {
    #[cfg(test)]
    if let Some(enabled) = QWEN4_MOE_SEG_TEST_OVERRIDE.with(Cell::get) {
        return Some(enabled);
    }
    static ENABLED: OnceLock<Option<bool>> = OnceLock::new();
    cached_flag("SARAGOSSA_QWEN4_PREFILL_MOE_SEG", &ENABLED)
}

/// One schedule per executor. The parent switch still controls eligibility.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum MoeSegVariant {
    Base,
    Single,
    #[default]
    Bm32,
    Staged,
}

impl MoeSegVariant {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "base" => Some(Self::Base),
            "single" => Some(Self::Single),
            "bm32" => Some(Self::Bm32),
            "staged" => Some(Self::Staged),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Single => "single",
            Self::Bm32 => "bm32",
            Self::Staged => "staged",
        }
    }
}

fn qwen4_moe_seg_variant_value(value: Option<&str>) -> MoeSegVariant {
    match value {
        None => MoeSegVariant::default(),
        // Keep the original fallback for explicit, unrecognized schedules.
        Some(value) => MoeSegVariant::parse(value).unwrap_or(MoeSegVariant::Base),
    }
}

#[cfg(gpu_metal)]
pub(crate) fn qwen4_moe_seg_variant() -> MoeSegVariant {
    static VARIANT: OnceLock<MoeSegVariant> = OnceLock::new();
    *VARIANT.get_or_init(|| {
        qwen4_moe_seg_variant_value(env_var("SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT").as_deref())
    })
}

#[test]
fn qwen4_moe_seg_defaults_to_bm32_and_keeps_explicit_schedules() {
    for (value, expected) in [
        (None, MoeSegVariant::Bm32),
        (Some("bm32"), MoeSegVariant::Bm32),
        (Some("base"), MoeSegVariant::Base),
        (Some("single"), MoeSegVariant::Single),
        (Some("staged"), MoeSegVariant::Staged),
        (Some("invalid"), MoeSegVariant::Base),
    ] {
        assert_eq!(qwen4_moe_seg_variant_value(value), expected);
    }
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_moe_seg<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_MOE_SEG_TEST_OVERRIDE, enabled, run)
}

/// Skip unused MTP outputs inside a prefill chunk. The last row still
/// produces its residual. Set to 0 to evaluate the full layer on every row.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_mtp_seed_state_only() -> bool {
    #[cfg(test)]
    if let Some(enabled) = QWEN4_MTP_SEED_STATE_ONLY_TEST_OVERRIDE.with(Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_QWEN4_MTP_SEED_STATE_ONLY", true))
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_mtp_seed_state_only<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_MTP_SEED_STATE_ONLY_TEST_OVERRIDE, enabled, run)
}

/// Batch independent state-only seed rows. Set to 0 for the per-row seed.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_mtp_seed_batched() -> bool {
    #[cfg(test)]
    if let Some(enabled) = QWEN4_MTP_SEED_BATCHED_TEST_OVERRIDE.with(Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_QWEN4_MTP_SEED_BATCHED", true))
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_mtp_seed_batched<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_MTP_SEED_BATCHED_TEST_OVERRIDE, enabled, run)
}

/// Read selected K/V blocks in place during sparse AR and target verification.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_qsa_indexed_ar() -> bool {
    #[cfg(test)]
    if let Some(enabled) = QWEN4_QSA_INDEXED_AR_TEST_OVERRIDE.with(Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        qwen4_qsa_indexed_ar_value(env_var("SARAGOSSA_QWEN4_QSA_INDEXED_AR").as_deref())
    })
}

#[cfg(any(test, gpu_metal))]
fn qwen4_qsa_indexed_ar_value(value: Option<&str>) -> bool {
    value.and_then(env_flag_value).unwrap_or(true)
}

#[test]
fn qwen4_qsa_indexed_ar_defaults_on() {
    for value in [None, Some(""), Some("invalid"), Some("1")] {
        assert!(qwen4_qsa_indexed_ar_value(value));
    }
    for value in [Some("0"), Some("false"), Some("off")] {
        assert!(!qwen4_qsa_indexed_ar_value(value));
    }
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_qsa_indexed_ar<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_QSA_INDEXED_AR_TEST_OVERRIDE, enabled, run)
}

/// Queries by pooled blocks per SIMD group in sparse d128 prefill.
#[cfg(any(test, gpu_metal))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QsaScoreTile {
    Simd4x4,
    Simd4x8,
}

#[cfg(any(test, gpu_metal))]
fn qsa_score_tile_value(batched: bool, value: Option<&str>) -> Option<QsaScoreTile> {
    if !batched {
        return None;
    }
    let value = value.unwrap_or("4x4").trim();
    if value.eq_ignore_ascii_case("4x8") {
        return Some(QsaScoreTile::Simd4x8);
    }
    if !value.eq_ignore_ascii_case("4x4") {
        stderrln!("saragossa: invalid QSA_SCORE_TILE setting, expected 4x4 or 4x8. Using 4x4");
    }
    Some(QsaScoreTile::Simd4x4)
}

/// The batch kill switch takes precedence over the experimental tile.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_qsa_score_tile() -> Option<QsaScoreTile> {
    #[cfg(test)]
    if let Some(tile) = QWEN4_QSA_TILE_TEST_OVERRIDE.with(Cell::get) {
        return Some(tile);
    }
    static TILE: OnceLock<Option<QsaScoreTile>> = OnceLock::new();
    *TILE.get_or_init(|| {
        qsa_score_tile_value(
            env_flag("SARAGOSSA_QWEN4_QSA_BATCH", true),
            env_var("SARAGOSSA_QWEN4_QSA_SCORE_TILE").as_deref(),
        )
    })
}

#[test]
fn qsa_score_tile_4x8_requires_opt_in_and_batching() -> std::io::Result<()> {
    const CHILD: &str = "SARAGOSSA_TEST_QSA_SCORE_TILE_CHILD";
    const INVALID: [&str; 3] = ["", "1", "8x4"];
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "runtime_flags::qsa_score_tile_4x8_requires_opt_in_and_batching",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        let warning = "invalid QSA_SCORE_TILE setting, expected 4x4 or 4x8. Using 4x4";
        assert_eq!(stderr.matches(warning).count(), INVALID.len(), "{stderr}");
        return Ok(());
    }

    for value in [None, Some("4x4"), Some(" 4X4 ")] {
        assert_eq!(
            qsa_score_tile_value(true, value),
            Some(QsaScoreTile::Simd4x4),
            "{value:?}"
        );
    }
    for value in ["4x8", " 4X8 "] {
        assert_eq!(
            qsa_score_tile_value(true, Some(value)),
            Some(QsaScoreTile::Simd4x8)
        );
        assert_eq!(qsa_score_tile_value(false, Some(value)), None);
    }
    for value in INVALID {
        assert_eq!(
            qsa_score_tile_value(true, Some(value)),
            Some(QsaScoreTile::Simd4x4),
            "{value:?}"
        );
        assert_eq!(qsa_score_tile_value(false, Some(value)), None);
    }
    Ok(())
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_qsa_score_tile<R>(tile: QsaScoreTile, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_QSA_TILE_TEST_OVERRIDE, tile, run)
}

/// Use BF16 tensor attention for eligible sparse FAST prefill by default.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_qsa_onepass_enabled() -> bool {
    qwen4_prefill_fast() && qwen4_qsa_onepass_requested()
}

#[cfg(gpu_metal)]
pub(crate) fn qwen4_qsa_onepass_requested() -> bool {
    qwen4_qsa_onepass_override().unwrap_or_else(qwen4_prefill_fast)
}

#[cfg(gpu_metal)]
pub(crate) fn qwen4_qsa_onepass_override() -> Option<bool> {
    #[cfg(test)]
    if let Some(enabled) = QWEN4_QSA_ONEPASS_TEST_OVERRIDE.with(Cell::get) {
        return Some(enabled);
    }
    static ENABLED: OnceLock<Option<bool>> = OnceLock::new();
    cached_flag("SARAGOSSA_QWEN4_QSA_ONEPASS", &ENABLED)
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_qsa_onepass<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_QSA_ONEPASS_TEST_OVERRIDE, enabled, run)
}

/// Keep a temporary bf16 copy of K/V for one-pass sparse FAST prefill only.
/// On by default; `SARAGOSSA_QWEN4_QSA_BF16_KV=0` restores the f32 reader.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_qsa_bf16_kv_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = QWEN4_QSA_BF16_KV_TEST_OVERRIDE.with(Cell::get) {
        return enabled && qwen4_qsa_onepass_enabled();
    }
    qwen4_qsa_bf16_kv_override().unwrap_or(true) && qwen4_qsa_onepass_enabled()
}

/// Explicit `SARAGOSSA_QWEN4_QSA_BF16_KV` setting; `None` is the default.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_qsa_bf16_kv_override() -> Option<bool> {
    #[cfg(test)]
    if let Some(enabled) = QWEN4_QSA_BF16_KV_TEST_OVERRIDE.with(Cell::get) {
        return Some(enabled);
    }
    static SETTING: OnceLock<Option<bool>> = OnceLock::new();
    cached_flag("SARAGOSSA_QWEN4_QSA_BF16_KV", &SETTING)
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_qsa_bf16_kv<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_QSA_BF16_KV_TEST_OVERRIDE, enabled, run)
}

/// Share f32 K/V stages across the eight GQA heads in sparse QSA row prefill.
/// Default ON in both exact and FAST prefill; `0` restores the indexed kernel.
/// Staging preserves the split, token order and per-head arithmetic.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_qsa_stage_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = QWEN4_QSA_STAGE_TEST_OVERRIDE.with(Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_QWEN4_QSA_STAGE", true))
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_qsa_stage<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_QSA_STAGE_TEST_OVERRIDE, enabled, run)
}

/// FAST u8 switches are subordinate to FAST; callers also require a target
/// prefill scope. Exact prefill, decode and verification retain their kernels.
#[cfg(gpu_metal)]
fn qwen4_u8_flag(index: usize, name: &str, cached: &'static OnceLock<bool>) -> bool {
    #[cfg(test)]
    if let Some(flags) = QWEN4_U8_TEST_OVERRIDE.with(Cell::get) {
        return qwen4_prefill_fast() && flags[index];
    }
    #[cfg(not(test))]
    let _ = index;
    qwen4_prefill_fast() && *cached.get_or_init(|| env_flag(name, true))
}

/// A: narrow-N u8 tiles, including HC input_mix down.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_u8_narrow() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    qwen4_u8_flag(0, "SARAGOSSA_QWEN4_U8_NARROW", &ENABLED)
}

/// B: gs128 shared-expert projections with one bf16 input conversion.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_shared_tiled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    qwen4_u8_flag(1, "SARAGOSSA_QWEN4_SHARED_TILED", &ENABLED)
}

/// C: aligned uint4 weight loads and padded threadgroup tiles. Disable
/// independently of A/B to retain scalar loads in the new tile geometries.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_u8_loader() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    qwen4_u8_flag(2, "SARAGOSSA_QWEN4_U8_LOADER", &ENABLED)
}

/// Set to 0 for the no-split microbenchmark. The initial schedule uses two
/// partitions at M <= 1024 on narrow tiles and one above that threshold.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_u8_split_k() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    qwen4_u8_flag(3, "SARAGOSSA_QWEN4_U8_SPLIT_K", &ENABLED)
}

/// Card 39: unroll K16 steps and use unmasked A loads on full 64x64 u8 tiles.
/// Defaults on in FAST; 0 retains the current vector kernel for A/B comparisons.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_u8_unroll() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    qwen4_u8_flag(4, "SARAGOSSA_QWEN4_U8_UNROLL", &ENABLED)
}

#[cfg(all(test, gpu_metal))]
thread_local! {
    static QWEN4_U8_TEST_OVERRIDE: Cell<Option<[bool; 5]>> = const { Cell::new(None) };
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_u8_flags<R>(flags: [bool; 5], run: impl FnOnce() -> R) -> R {
    struct Restore(Option<[bool; 5]>);
    impl Drop for Restore {
        fn drop(&mut self) {
            QWEN4_U8_TEST_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let _restore = Restore(QWEN4_U8_TEST_OVERRIDE.with(|slot| slot.replace(Some(flags))));
    run()
}

/// HC row-prefill switches default on only inside FAST. The encoding site
/// additionally excludes decode, verification and unsupported shapes.
#[cfg(gpu_metal)]
fn qwen4_hc_flag(index: usize, name: &str, cached: &'static OnceLock<bool>) -> bool {
    #[cfg(test)]
    if let Some(flags) = QWEN4_HC_TEST_OVERRIDE.with(Cell::get) {
        return qwen4_prefill_fast() && flags[index];
    }
    #[cfg(not(test))]
    let _ = index;
    qwen4_prefill_fast() && *cached.get_or_init(|| env_flag(name, true))
}

/// FAST prefill shares dequantized HC down weights across two SIMD groups
/// by default. Set SARAGOSSA_QWEN4_HC_DOWN_TILE=32 for the single-group tile.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_hc_down_tile() -> usize {
    if !qwen4_prefill_fast() {
        return 32;
    }
    #[cfg(test)]
    if let Some(tile) = QWEN4_HC_DOWN_TILE_TEST_OVERRIDE.get() {
        return tile;
    }
    static TILE: OnceLock<usize> = OnceLock::new();
    *TILE.get_or_init(|| {
        qwen4_hc_down_tile_value(env_var("SARAGOSSA_QWEN4_HC_DOWN_TILE").as_deref())
    })
}

#[cfg(any(test, gpu_metal))]
fn qwen4_hc_down_tile_value(value: Option<&str>) -> usize {
    match value.map(str::trim) {
        None | Some("64") => 64,
        Some("32") => 32,
        Some(_) => {
            stderrln!("saragossa: invalid HC_DOWN_TILE setting, expected 32 or 64. Using 32");
            32
        }
    }
}

#[test]
fn qwen4_hc_down_tile_defaults_to_64() {
    assert_eq!(qwen4_hc_down_tile_value(None), 64);
    for value in ["64", " 64 "] {
        assert_eq!(qwen4_hc_down_tile_value(Some(value)), 64);
    }
    for value in ["32", " 32 ", "", "1", "on", "128"] {
        assert_eq!(qwen4_hc_down_tile_value(Some(value)), 32, "{value:?}");
    }
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_hc_down_tile<R>(tile: usize, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_HC_DOWN_TILE_TEST_OVERRIDE, tile, run)
}

#[cfg(gpu_metal)]
#[test]
fn qwen4_hc_down_tile_requires_fast_prefill() {
    with_qwen4_hc_down_tile(64, || {
        with_qwen4_prefill_fast(false, || assert_eq!(qwen4_hc_down_tile(), 32));
        with_qwen4_prefill_fast(true, || assert_eq!(qwen4_hc_down_tile(), 64));
    });
}

/// Fuse four-stream HC up and mix by default in FAST row prefill only.
/// Set to 0 to keep the separate projection and mix.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_hc_up_mix() -> bool {
    qwen4_prefill_fast() && qwen4_hc_up_mix_override().unwrap_or(true)
}

/// Only an explicit opt-in makes the extra weight allocation mandatory.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_hc_up_mix_override() -> Option<bool> {
    #[cfg(test)]
    if let Some(enabled) = QWEN4_HC_UP_MIX_TEST_OVERRIDE.get() {
        return Some(enabled);
    }
    static SETTING: OnceLock<Option<bool>> = OnceLock::new();
    *SETTING.get_or_init(|| qwen4_hc_up_mix_value(env_var("SARAGOSSA_QWEN4_HC_UP_MIX").as_deref()))
}

#[cfg(any(test, gpu_metal))]
fn qwen4_hc_up_mix_value(value: Option<&str>) -> Option<bool> {
    let setting = env_flag_value(value?);
    if setting.is_none() {
        stderrln!(
            "saragossa: invalid HC_UP_MIX setting, expected 0/off or 1/on. Using the default (on)"
        );
    }
    setting
}

#[test]
fn qwen4_hc_up_mix_distinguishes_defaults_from_explicit_settings() {
    for value in [None, Some(""), Some("  "), Some("invalid")] {
        assert_eq!(qwen4_hc_up_mix_value(value), None, "{value:?}");
    }
    for value in ["1", "on", "true", " ON "] {
        assert_eq!(qwen4_hc_up_mix_value(Some(value)), Some(true), "{value:?}");
    }
    for value in ["0", "off", "false", " OFF "] {
        assert_eq!(qwen4_hc_up_mix_value(Some(value)), Some(false), "{value:?}");
    }
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_hc_up_mix<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_HC_UP_MIX_TEST_OVERRIDE, enabled, run)
}

/// Emit the shared bf16 input in the HC normalization epilogue.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_hc_bf16_mirror() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    qwen4_hc_flag(0, "SARAGOSSA_QWEN4_HC_BF16_MIRROR", &ENABLED)
}

#[cfg(all(test, gpu_metal))]
thread_local! {
    static QWEN4_HC_DOWN_TILE_TEST_OVERRIDE: Cell<Option<usize>> = const { Cell::new(None) };
    static QWEN4_HC_UP_MIX_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static QWEN4_HC_TEST_OVERRIDE: Cell<Option<[bool; 1]>> = const { Cell::new(None) };
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_hc_flags<R>(flags: [bool; 1], run: impl FnOnce() -> R) -> R {
    struct Restore(Option<[bool; 1]>);
    impl Drop for Restore {
        fn drop(&mut self) {
            QWEN4_HC_TEST_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let _restore = Restore(QWEN4_HC_TEST_OVERRIDE.with(|slot| slot.replace(Some(flags))));
    run()
}

// NOTE: set by `serve` (multi-model) to force resident linear-attn
// regardless of the env frozen by OnceLock; ported from decoder/flags.rs
// during the module extraction (rebase serve × tangle-quickwins).
#[cfg(gpu_metal)]
static FORCE_RESIDENT_FULL_LINEAR: AtomicBool = AtomicBool::new(false);

#[cfg(gpu_metal)]
pub(crate) fn force_resident_full_linear_decode() {
    FORCE_RESIDENT_FULL_LINEAR.store(true, Ordering::Relaxed);
}

#[cfg(not(gpu_metal))]
pub(crate) fn force_resident_full_linear_decode() {}

/// Canonical prefix of the engine environment variables.
const ENV_PREFIX: &str = "SARAGOSSA_";

/// Vision kill-switch: `VISION=0` (default) keeps text-only loading.
/// `VISION=1` requests vision, rejected until the engine implements it.
///
/// # Errors
/// Rejects malformed values instead of enabling a path by accident.
pub fn vision_enabled() -> crate::Result<bool> {
    vision_flag_value(env_var_exact("VISION").as_deref())
}

fn vision_flag_value(value: Option<&str>) -> crate::Result<bool> {
    match value {
        None => Ok(false),
        Some(value) => env_flag_value(value)
            .ok_or_else(|| crate::InferError::Config("VISION: invalid boolean".into())),
    }
}

/// Diarization: q, k, v in a single matmul (`SARAGOSSA_DIAR_FUSED_QKV=1`, default 0).
#[cfg(feature = "diar")]
pub(crate) fn diar_fused_qkv() -> bool {
    env_flag("SARAGOSSA_DIAR_FUSED_QKV", false)
}

thread_local! {
    static DECISION_NONCAUSAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static DECISION_HEADLESS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Loading of a decision model: the vocabulary head is neither
/// loaded nor tied to the embeddings; the readout replaces it.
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

/// Mask specific to a joint call, without changing the other generation threads.
pub(crate) fn decision_noncausal() -> bool {
    DECISION_NONCAUSAL.with(std::cell::Cell::get)
}

#[cfg(gpu_metal)]
pub(crate) fn decision_nax_enabled() -> bool {
    env_flag("SARAGOSSA_DECISION_NAX", true)
}

/// bf16 matmul2d GEMM (activation rounded to bf16) during a decision;
/// `SARAGOSSA_DECISION_GEMM_BF16=0` restores the NAX hi + lo f32 GEMM.
#[cfg(gpu_metal)]
pub(crate) fn decision_gemm_bf16_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    decision_noncausal() && *ENABLED.get_or_init(|| env_flag("SARAGOSSA_DECISION_GEMM_BF16", true))
}

/// Per-turn trace of the MTP D2 cycle (`SARAGOSSA_RUST_MTP_TOUR_TRACE`, devtools);
/// frozen at first call to stay out of the hot path.
#[cfg(all(gpu_metal, feature = "devtools"))]
pub(crate) fn mtp_tour_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_TOUR_TRACE", false))
}

/// Number of denoising threads (`SARAGOSSA_DENOISE_THREADS`, default 1:
/// historical frame-by-frame path). Above 1, encoder and decoders run
/// in parallel over blocks of 2.56 s, the GRUs staying sequential: bit-identical
/// output, stream latency of one block (opt-in).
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

/// Common math variant (`exp`/`tanh`/sigmoid `exact_math`) for the
/// CPU denoising (`SARAGOSSA_DENOISE_COMMON=1`, default 0: libm). Output
/// bit-identical between 1-thread CPU, multi-core and GPU, for about 4% more
/// CPU time (measured).
#[cfg(feature = "denoise")]
pub fn denoise_common() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_DENOISE_COMMON", false))
}

/// Batched DFN3 network on Metal GPU for `saragossa enhance`
/// (`SARAGOSSA_DENOISE_GPU`, default 0). Keeps the whole file in memory;
/// output bit-identical to the CPU in the common `exp`/`tanh` variant, within a few
/// ulp of the historical CPU path.
#[cfg(all(feature = "denoise", gpu_metal))]
pub fn denoise_gpu() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_DENOISE_GPU", false))
}

/// At most this many tokens per packed prefill of the TTA reads of a decision
/// (`SARAGOSSA_DECISION_PACK_TOKENS`, 0: one prefill per read). Beyond this,
/// the GEMM is already saturated and packing gains nothing more (measured).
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

/// Legacy prefix, inherited from when the engine lived in the `reti`
/// binary. Kept as a fallback so as not to break the bench scripts, the
/// machine presets or the canaries already deployed.
const LEGACY_ENV_PREFIX: &str = "RETI_";

/// Translates a canonical `SARAGOSSA_*` name to its historical `RETI_*` alias.
///
/// Returns `None` for names that do not carry the canonical prefix: they have no
/// alias and are read as is.
fn legacy_alias(name: &str) -> Option<String> {
    name.strip_prefix(ENV_PREFIX)
        .map(|suffix| format!("{LEGACY_ENV_PREFIX}{suffix}"))
}

/// Warns once per variable that a legacy name was used.
///
/// The fallback is silent by design (it must not break anything), but without
/// this signal a configuration relying on the old prefix would break
/// without warning the day it is removed. The warning goes to `stderr` once
/// per name, to avoid polluting a decode loop.
fn warn_legacy_env_once(legacy: &str, canonical: &str) {
    if claim_legacy_warning(legacy) {
        stderrln!(
            "saragossa: {legacy} is deprecated, use {canonical} (the fallback will be removed)"
        );
    }
}

/// Reserves the warning for `legacy`; true the first time only.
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

/// Reads an engine environment variable, canonical name first.
///
/// `SARAGOSSA_FOO` always wins; otherwise it falls back to `SARAGOSSA_FOO`. This is
/// the single point of passage so that the crate's public contract stops
/// depending on the name of its consumer (see ADR 0011, "namespace" debt).
pub fn env_var(name: &str) -> Option<String> {
    if name == "speculation.mode" {
        return profile::forced(name).or_else(|| profile::lookup(name));
    }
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

// A prefix state can outlive the removal of the diagnostic that produced it.
// Memoize as soon as the flag is read, even with no snapshot request in progress.
static SNAPSHOT_ABLATION: OnceLock<&'static str> = OnceLock::new();

/// Only VERIFY_SKIP takes a selector string. The other ablations are booleans.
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
        if name == "SARAGOSSA_RUST_VERIFY_SKIP" || env_flag_value(value) == Some(true) {
            let _ = SNAPSHOT_ABLATION.set(SNAPSHOT_ABLATION_FLAGS[index]);
        }
    }
}

/// Reads only the requested name, with no alias or warning.
///
/// Preserves the contract of settings that never accepted a legacy prefix.
pub fn env_var_exact(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// `OsString` form of [`env_var_exact`]: the exact name only, no alias.
pub fn env_var_os_exact(name: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(name)
}

/// `OsString` variant of [`env_var`], for flags that carry a path.
pub fn env_var_os(name: &str) -> Option<std::ffi::OsString> {
    environment_sha256();
    env_var_os_with(
        name,
        profile::forced(name),
        |name| std::env::var_os(name),
        profile::lookup,
    )
}

fn env_var_os_with(
    name: &str,
    forced: Option<String>,
    read: impl Fn(&str) -> Option<std::ffi::OsString>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Option<std::ffi::OsString> {
    if let Some(value) = forced {
        return Some(value.into());
    }
    if let Some(value) = read(name) {
        record_snapshot_ablation(name, value.to_str().unwrap_or_default());
        return Some(value);
    }
    let Some(legacy) = legacy_alias(name) else {
        return lookup(name).map(Into::into);
    };
    let Some(value) = read(&legacy) else {
        return lookup(name).map(Into::into);
    };
    warn_legacy_env_once(&legacy, name);
    record_snapshot_ablation(name, value.to_str().unwrap_or_default());
    Some(value)
}

/// True if the variable is defined under either of the two prefixes.
pub fn env_present(name: &str) -> bool {
    env_var_os(name).is_some()
}

pub fn env_flag(name: &str, default: bool) -> bool {
    env_bool(name).unwrap_or(default)
}

fn env_bool(name: &str) -> Option<bool> {
    env_var(name).and_then(|value| env_flag_value(&value))
}

#[cfg(any(gpu_metal, feature = "tts"))]
fn ops_flag(name: &str) -> bool {
    ops::enabled(name, env_bool)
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

/// STT features read back by the host instead of staying on the GPU. Default OFF;
/// `SARAGOSSA_STT_FEATURES_HOST=1` restores the readback.
#[cfg(all(feature = "stt", gpu_metal))]
pub(crate) fn stt_features_host() -> bool {
    env_flag("SARAGOSSA_STT_FEATURES_HOST", false)
}

/// Sequential log-mel. Default OFF; `SARAGOSSA_STT_MEL_SERIAL=1` disables rayon.
#[cfg(feature = "stt")]
pub(crate) fn stt_mel_serial() -> bool {
    env_flag("SARAGOSSA_STT_MEL_SERIAL", false)
}

/// bf16 weights for the Whisper decode attention. Default OFF;
/// `SARAGOSSA_STT_DEC_ATTN_BF16=1` enables it.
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

/// Explicit DFlash policy must fail at load instead of falling back to MTP/AR.
pub fn dflash_required() -> bool {
    env_var("speculation.mode").as_deref() == Some("dflash")
}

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

/// Diagnostic stage-1 oracle: CPU proposals, sequential prefill and target checks.
/// Read per generation so callers can compare paths in separate runs.
pub fn qwen4_dflash_oracle() -> bool {
    env_flag("SARAGOSSA_QWEN4_DFLASH_ORACLE", false)
}

/// Qwen4 verification rows, including the anchor. Parsed once per generation.
#[cfg(gpu_metal)]
pub(crate) const QWEN4_DFLASH_WIDTH_ENV: &str = "SARAGOSSA_QWEN4_DFLASH_WIDTH";

/// Set to 0 to restore the DF04 adaptive four/eight-row selector.
#[cfg(any(test, gpu_metal))]
pub(crate) fn qwen4_dflash_calibrated() -> bool {
    env_flag("SARAGOSSA_QWEN4_DFLASH_CALIBRATED", true)
}

/// Append selector margins and target acceptance for offline calibration.
#[cfg(gpu_metal)]
pub(crate) fn qwen4_dflash_calib_path() -> Option<std::path::PathBuf> {
    env_var_os("SARAGOSSA_QWEN4_DFLASH_CALIB")
        .filter(|value| !value.is_empty())
        .map(std::path::PathBuf::from)
}

/// Opt-in resident BF16 DFlash2 drafter for `qwen4-greedy` only; unset, empty or `0` is off.
pub fn qwen4_dflash_dir() -> Option<std::path::PathBuf> {
    env_var_os("SARAGOSSA_QWEN4_DFLASH_DIR")
        .filter(|value| !dflash_draft_dir_is_off(value))
        .map(std::path::PathBuf::from)
}

/// Experimental release of the MoE weights on the CPU.
///
/// Default OFF: the qualified dense path stays unchanged. Enabling it requires
/// `SARAGOSSA_RUST_FREE_CPU_WEIGHTS_MOE=1` and remains subject to the GPU byte-id gates.
#[cfg(gpu_metal)]
pub(crate) fn free_cpu_weights_moe_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_FREE_CPU_WEIGHTS_MOE", false))
}

/// Enables single-copy storage of quantized and dense bf16 weights in unified memory.
///
/// **Default ON**: the shared MTLBuffers store the `u32` codes and the native bf16
/// affine parameters and dense matrices. `SARAGOSSA_RUST_SINGLE_COPY_WEIGHTS=0` strictly
/// restores the historical f32 CPU path followed by Metal copies (kill-switch).
#[cfg(gpu_metal)]
pub(crate) fn single_copy_weights_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_SINGLE_COPY_WEIGHTS", true))
}

/// Shares the quantized weight pages across processes (opt-in).
///
/// `SARAGOSSA_RUST_MMAP_WEIGHTS=1`: a single-copy payload whose file
/// offset is aligned on 16 bytes becomes a zero-copy Metal buffer over a
/// read-only mmap of the shard. The pages stay those of the file cache,
/// shared by the parent and the child of a relay. MLX shards have an
/// unaligned header: realign them first (`tools/quant/safetensors_align.py`),
/// otherwise loading falls back to the copy. A shard truncated or rewritten in
/// place while mapped causes a SIGBUS.
#[cfg(gpu_metal)]
pub(crate) fn mmap_weights_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MMAP_WEIGHTS", false))
}

/// Enables the trace of MoE stack resolutions around the CPU drop.
#[cfg(gpu_metal)]
pub(crate) fn moe_drop_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MOE_DROP_TRACE", false))
}

/// Enables GPU allocation traces around prefills and generations.
///
/// Default OFF (`SARAGOSSA_RUST_TRACE_GPU_ALLOC=1` to enable it). The flag is frozen
/// at first access so that the disabled path does no env read,
/// no Metal call and no lock of the scratch cache mutex after startup.
#[cfg(gpu_metal)]
pub(crate) fn trace_gpu_alloc_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TRACE_GPU_ALLOC", false))
}

// The measured 8k scratch working set fits in 3.44 GiB; 4 GiB keeps it,
// whereas 12 GiB still left the first 32k decode at 19.8 tok/s.
const DEFAULT_SCRATCH_CAP_GB: u64 = 4;
const GIB_BYTES: u64 = 1024 * 1024 * 1024;

fn scratch_cap_bytes_from_env(value: Option<&str>) -> u64 {
    value
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|gb| *gb > 0)
        .unwrap_or(DEFAULT_SCRATCH_CAP_GB)
        .saturating_mul(GIB_BYTES)
}

/// Returns the logical cap of the Metal scratch cache in bytes.
///
/// `SARAGOSSA_RUST_SCRATCH_CAP_GB` accepts an integer number of GiB. A missing,
/// zero or invalid value falls back to 4 GiB.
#[cfg(gpu_metal)]
pub(crate) fn scratch_cap_bytes() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        let value = crate::runtime_flags::env_var("SARAGOSSA_RUST_SCRATCH_CAP_GB");
        scratch_cap_bytes_from_env(value.as_deref())
    })
}

/// Cap on the bf16 weight materialized by the NA GEMM with dequantization.
/// `SARAGOSSA_RUST_QMM_NA_DEQUANT_MAX_BYTES` is expressed in bytes:
/// default 512 MiB, zero disables this path. An invalid value keeps the default.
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

/// Enables the bf16 recast of the Qwen embedding output. **Default ON**:
/// aligns the embedding output with oMLX (teacher-forced agreement 98.04 → 99.35%),
/// the rounding happens in the resident gather with no added dispatch (zero decode/prefill cost).
/// `SARAGOSSA_RUST_QWEN_EMBED_BF16=0` restores the historical f32 contract (circuit breaker).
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
                // WHY: an unknown value used to fall back silently on the default.
                // A simple typo therefore ran the default configuration while
                // believing to measure the other one: an empty A/B, with no signal
                // for the operator. We warn, without panicking: this flag is read at
                // startup of a measurement binary, not in a hot loop.
                other => {
                    stderrln!(
                        "SARAGOSSA_RUST_MTP_HISTORY: valeur inconnue {other:?} \
                         (attendu committed|full|cycle|reset) — repli sur committed"
                    );
                    None
                }
            })
            .unwrap_or(MtpHistoryPolicy::Committed)
    })
}

/// Fused MTP path WITHOUT committed history or speculative pre-draft (draft#2).
/// **Default ON since 2026-10-15** (`SARAGOSSA_RUST_MTP_FRESH_CACHE=0` to
/// go back to the committed D1): the `models/pairwise` pairwise campaign (PW04,
/// `docs/perf/mtp-pairwise.md`) confirmed, with adaptive depth 2,
/// +5.8% T0 and +17.0% T1 after Holm15, and non-inferiority at -2% on T2
/// (n96, median +0.2%). The measurement below predates it (depth-1 only).
///
/// In fresh mode: MTP cache cleared per step (self-only attention, position 0,
/// like MTPLX `generate_mtp1`) and draft#2 removed → one fewer MTP head forward
/// per step, byte-identical output (greedy AR ≡ MTP oracle gate).
///
/// MEASUREMENT (27B, greedy, 256 tok, gpu_lock): draft#2 feeds the committed
/// MTP history, which IMPROVES acceptance (code α 0.94 committed vs 0.79 fresh),
/// and its per-step cost (~5 ms) is ~exactly offset by the acceptance gain
/// → spec/AR almost identical (code 1.015× committed vs 1.019× fresh; prose
/// 0.920× vs 0.953×). draft#2 "pays for itself": keep the history (default OFF).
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

/// Prompt length (tokens) beyond which the MTP decode keeps
/// the committed history even with the fresh cache enabled. Default 128.
///
/// MEASUREMENT (pairwise phase 5 of 2026-10-15, `models/pairwise/length-plan.md`,
/// PW03 against paired PW04, n48 per length, Holm6): the fresh cache wins on
/// short prompts and the committed history on long prompts, the switch lies
/// between 33 and 204 tokens. Mechanism: in fresh mode the MTP head only waits on
/// itself; on a long prompt, the history gives it context back and raises
/// acceptance at position 2. `SARAGOSSA_RUST_MTP_FRESH_MAX_PROMPT=0`:
/// committed everywhere; `SARAGOSSA_RUST_MTP_FRESH_CACHE=0` still takes priority.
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

/// Fresh/committed choice of a generation: fresh only if enabled by the env
/// and if the prompt does not exceed [`mtp_fresh_max_prompt_tokens`].
#[cfg(gpu_metal)]
fn fresh_for_prompt(env_fresh: bool, max_prompt_tokens: usize, prompt_tokens: usize) -> bool {
    env_fresh && prompt_tokens <= max_prompt_tokens
}

/// Fixes, for the duration of an MTP generation on this thread, the
/// fresh/committed choice according to the prompt length. The Drop restores the previous state;
/// an active pairwise case keeps priority (the harness measures a fixed configuration).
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

/// Explicitly designated MTP sidecar (`SARAGOSSA_RUST_MTP_SIDECAR=<file>`,
/// opt-in): replaces detection in the model directory, which may be
/// read-only. No silent fallback (see `assets::detect_mtp_weights`).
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

/// Drafts per step of the n-gram lookup (`decoder::lookup`), 0 = disabled.
/// `SARAGOSSA_RUST_MTP_LOOKUP_DRAFT=n` forces the value, capped at 15 (16 rows of
/// verification at most). Without the variable: 8 when the MTP history stays committed
/// (long prompt, see [`mtp_fresh_cache_enabled`]), 0 with the fresh cache.
///
/// MEASUREMENT (pairwise phase 6 of 2026-10-16, `models/pairwise/lookup-plan.md`,
/// lookup 8 against the length default, n48 per cell, Holm8): T6 (424
/// tokens, copying code) +21%, T2 (732, prose) −0.2% with no proposal;
/// T0 (26) −0.1%, T1 (33) −4.2%: a two-token proposal worse
/// than the MTP head at the last step costs a verification. Hence the cut at the
/// same length as the fresh/committed choice.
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

/// **Adaptive** MTP draft depth (GammaTune-style): chosen PER STEP
/// between 1 and the cap `SARAGOSSA_RUST_MTP_MAX_DRAFT` according to an EMA of the
/// recent deep-acceptance (see `decoder::mtp_adaptive`). The generated sequence
/// stays bit-identical: the exact verifier decides *which* of the proposed
/// tokens are accepted, not *how many* are proposed.
///
/// Makes the choice explicit (pairwise, test setting, then
/// `SARAGOSSA_RUST_MTP_ADAPTIVE_DEPTH=0|1`); `None` leaves the default to
/// `decoder::generation`: fixed depth in dense greedy with committed
/// history, adaptive elsewhere (fresh cache, PW04 of the pairwise campaign of
/// 2026-10-15; sampled and MoE not remeasured).
///
/// MEASUREMENT (2026-11-21, ABBA 2×2, serve, Qwen3.8-27B, prompts 512/4096/16384,
/// 256 greedy tokens, committed history): fixed depth 2 against
/// adaptive capped at 2, which almost always stays at D1: +3.7/+4.8/+4.5%
/// in 4 bits, bit-identical outputs.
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

/// Fixed MTP depth on this thread for the duration of `run`: adaptive and lookup
/// off (depth oracles).
#[cfg(all(test, gpu_metal))]
pub(crate) fn with_mtp_fixed_depth_override<R>(run: impl FnOnce() -> R) -> R {
    /// Restores the previous settings, including on panic.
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

/// MTP u4 gs64 draft head quantized at load from a bf16 lm_head
/// (`decoder::mtp::quantize_draft_lm_head_u4`). Default ON;
/// `SARAGOSSA_RUST_MTP_DRAFT_LM_HEAD_U4=0` keeps the bf16 lm_head of the trunk.
///
/// MEASUREMENT (2026-11-21, ABBA 2×2, serve, Qwen3.8-27B BF16, fixed D2): +6.9/+4.4/
/// +3.3% at 512/4096/16384 prompt tokens, bit-identical outputs.
pub(crate) fn mtp_draft_lm_head_u4_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_DRAFT_LM_HEAD_U4", true))
}

/// `1 + weight` norms for a dense MTP head with `mtp.*` keys (transformers
/// layout, including the embedded head of the 27B BF16). Default ON;
/// `SARAGOSSA_RUST_MTP_HF_NORM_OFFSET=0` restores the mean heuristic.
pub(crate) fn mtp_hf_norm_offset_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_HF_NORM_OFFSET", true))
}

/// EMA smoothing (`alpha`) of the adaptive MTP deep-acceptance. Default 0.3, bounded
/// to `]0,1]` by the controller. Read from `SARAGOSSA_RUST_MTP_ADAPTIVE_ALPHA`.
pub(super) fn mtp_adaptive_alpha() -> f32 {
    static ALPHA: OnceLock<f32> = OnceLock::new();
    *ALPHA.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_MTP_ADAPTIVE_ALPHA")
            .and_then(|value| value.trim().parse::<f32>().ok())
            .filter(|value| value.is_finite() && *value > 0.0 && *value <= 1.0)
            .unwrap_or(0.3)
    })
}

/// Deep-acceptance threshold above which drafting deeper "pays". Default 0.5
/// (the measured global pos-2 ≈ 0.47 for a D2 ≈ D1 → break-even ~0.5). Read from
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

/// Forced probe period of a deep step (refreshes the EMA in short regime).
/// Default 8, min 1. Read from `SARAGOSSA_RUST_MTP_ADAPTIVE_PROBE`.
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

/// Forces the GPU argmax and the MTP lookup drafts on this thread for the duration of
/// `run` (O2 oracle of the `Skip` fallback: verification without GPU argmax of a
/// multi-row lookup proposal).
#[cfg(all(test, gpu_metal, feature = "devtools"))]
pub(crate) fn with_mtp_skip_override<R>(lookup_drafts: usize, run: impl FnOnce() -> R) -> R {
    /// Restores the previous settings, including on panic.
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

// NOTE: Without Metal, no GPU path exists: the flags fall back to false
// so that the decode stays on the CPU argmax/sampler.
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

/// Minimum interval between two tokens, derived from `SARAGOSSA_RUST_MAX_TOK_S` (cap
/// tok/s of the eco/quiet mode). `None` = no throttle (default, full
/// speed). When active, the decode is rate-limited to reduce the sustained
/// GPU load (less fan, less power) without perceived latency cost
/// since the voice loop is TTS-bound. The resident pipeline is disabled in this
/// mode (the rate limit serializes anyway).
pub(super) fn decode_min_interval() -> Option<Duration> {
    decode_min_interval_ns().map(Duration::from_nanos)
}

/// Returns the current decode cap, if pacing is active.
pub fn decode_max_tokens_per_s() -> Option<f64> {
    decode_min_interval_ns().map(|nanos| 1_000_000_000.0 / nanos as f64)
}

/// Live-configures the decode cap in tokens per second.
///
/// `None` disables pacing. Non-finite or zero/negative values are
/// ignored so that an invalid configuration does not disable an
/// active setting by accident.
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

/// Floor of the setting: below it, the decode would look frozen.
const MIN_GPU_SHARE: u8 = 10;
static GPU_SHARE: AtomicU8 = AtomicU8::new(100);
/// Incremented on every share setting: the sleep debt of a
/// command buffer does not survive a change, even a round trip.
static GPU_SHARE_GENERATION: AtomicU64 = AtomicU64::new(0);

/// Current generation of the share setting (see [`set_gpu_duty_share`]).
pub(crate) fn gpu_share_generation() -> u64 {
    GPU_SHARE_GENERATION.load(AtomicOrdering::Relaxed)
}

static DUTY_WAKE_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Interrupts all GPU duty sleeps for the SIGUSR2 relay drain.
/// Request cancellation and disconnect checks belong in [`DutyInterruptGuard`].
pub fn duty_wake() {
    DUTY_WAKE_EPOCH.fetch_add(1, AtomicOrdering::Relaxed);
}

/// Snapshot before a duty sleep; a different epoch discards the remaining debt.
#[doc(hidden)]
pub fn duty_wake_epoch() -> u64 {
    DUTY_WAKE_EPOCH.load(AtomicOrdering::Relaxed)
}

type DutyInterruptCheck = Box<dyn Fn() -> bool>;

thread_local! {
    static DUTY_INTERRUPT: std::cell::RefCell<Option<DutyInterruptCheck>> =
        const { std::cell::RefCell::new(None) };
}

/// Request-local check for cancellation or disconnect during GPU duty sleeps.
/// The guard must stay on the engine thread and restores any enclosing check.
#[doc(hidden)]
pub struct DutyInterruptGuard {
    previous: Option<DutyInterruptCheck>,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl DutyInterruptGuard {
    /// Installs a nonblocking check polled between sleep slices of at most 20 ms.
    pub fn new(check: impl Fn() -> bool + 'static) -> Self {
        Self {
            previous: DUTY_INTERRUPT.replace(Some(Box::new(check))),
            _thread: std::marker::PhantomData,
        }
    }
}

impl Drop for DutyInterruptGuard {
    fn drop(&mut self) {
        DUTY_INTERRUPT.set(self.previous.take());
    }
}

/// Checks the current request without waiting for the next decode callback.
#[doc(hidden)]
pub fn duty_request_interrupted() -> bool {
    DUTY_INTERRUPT.with_borrow(|check| check.as_ref().is_some_and(|check| check()))
}

/// Sleeps in bounded slices, returning whether the remaining debt must be cleared.
/// Injected sleep and interrupt checks let CPU-only tests exercise the real loop.
#[doc(hidden)]
pub fn duty_sleep_with(
    mut left_ns: u64,
    mut sleep: impl FnMut(Duration),
    mut interrupted: impl FnMut() -> bool,
) -> bool {
    while left_ns > 0 {
        if interrupted() {
            return true;
        }
        let slice = left_ns.min(20_000_000);
        sleep(Duration::from_nanos(slice));
        left_ns -= slice;
    }
    // A change during the final slice must also discard debt or oversleep credit.
    interrupted()
}

/// Share imposed by quiet mode (`--power quiet|auto`), 100 outside the mode.
static POWER_SHARE: AtomicU8 = AtomicU8::new(100);

/// Target GPU share in percent (100 = no throttling): the lowest of
/// `--gpu-share` (or of the automatic yielding) and of quiet mode.
pub fn gpu_share() -> u8 {
    GPU_SHARE
        .load(AtomicOrdering::Relaxed)
        .min(POWER_SHARE.load(AtomicOrdering::Relaxed))
}

/// Sets the quiet-mode share (10 to 100, clamped), combined by minimum
/// with [`set_gpu_duty_share`]. The generation only advances if the share changes:
/// the regulator publishes every second and must not erase the sleep
/// debt at every turn. Returns the share kept.
pub fn set_power_share(share: u8) -> u8 {
    let share = share.clamp(MIN_GPU_SHARE, 100);
    if POWER_SHARE.swap(share, AtomicOrdering::Relaxed) != share {
        GPU_SHARE_GENERATION.fetch_add(1, AtomicOrdering::Relaxed);
    }
    share
}

/// Quiet-mode kill-switch. Default ON (the mode stays opt-in via
/// `--power`); `SARAGOSSA_RUST_POWER_QUIET=0` ignores `--power quiet|auto`.
pub fn power_quiet_enabled() -> bool {
    env_flag("SARAGOSSA_RUST_POWER_QUIET", true)
}

/// Live-sets the target GPU share (10 to 100, clamped): after each command
/// buffer, the thread sleeps `busy * (100 / share - 1)`. Below 100, it also
/// limits the rayon pool to `share` % of the cores; this global pool is set only once
/// per process, a reload does not resize it.
pub fn set_gpu_share(share: u8) {
    let share = set_gpu_duty_share(share);
    if share < 100 {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        // NOTE: the "pool already built" error is expected on reload.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads((cores * usize::from(share) / 100).max(1))
            .build_global();
    }
}

/// Sets only the GPU duty cycle (10 to 100, clamped), without touching the
/// rayon pool: the automatic yielding of `serve` toggles often and must not
/// freeze the global pool at its low share. Returns the share kept.
pub fn set_gpu_duty_share(share: u8) -> u8 {
    let share = share.clamp(MIN_GPU_SHARE, 100);
    GPU_SHARE.store(share, AtomicOrdering::Relaxed);
    GPU_SHARE_GENERATION.fetch_add(1, AtomicOrdering::Relaxed);
    share
}

/// Share of "background" class threads while a realtime request runs.
static BACKGROUND_SHARE: AtomicU8 = AtomicU8::new(10);
/// Realtime requests in progress (see [`RealtimeGuard`]).
static REALTIME_ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    /// The thread serves a "background" class request (see [`BackgroundGuard`]).
    static BACKGROUND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `serve` priority classes (`SARAGOSSA_SERVE_PRIORITY`, default ON).
/// When off, the guards no longer change any share: previous behavior.
pub fn serve_priority_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_SERVE_PRIORITY", true))
}

/// Sets the share of "background" requests during realtime (10 to 100, clamped).
pub fn set_background_share(share: u8) {
    BACKGROUND_SHARE.store(share.clamp(MIN_GPU_SHARE, 100), AtomicOrdering::Relaxed);
}

/// Effective share of the current thread: the global share (`--gpu-share`,
/// automatic yielding), lowered to the "background" share if this thread serves a
/// background request while a realtime request runs. The minimum of the
/// two: no class raises a share that is already lower.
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

/// Realtime request in progress, counted until its release (panic and
/// error included). The 0 to 1 transition and the return to 0 change the
/// share generation: a sleeping background thread wakes up at once
/// and its sleep debt restarts from zero.
#[derive(Debug)]
pub struct RealtimeGuard(());

impl RealtimeGuard {
    /// Counts a realtime request; `None` if the kill-switch is off.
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

/// Marks the current thread as serving a "background" request until
/// release, which restores the previous state.
#[derive(Debug)]
pub struct BackgroundGuard(bool);

impl BackgroundGuard {
    /// Marks the thread; `None` if the kill-switch is off.
    pub fn begin() -> Option<Self> {
        serve_priority_enabled().then(|| Self(BACKGROUND.replace(true)))
    }
}

impl Drop for BackgroundGuard {
    fn drop(&mut self) {
        BACKGROUND.set(self.0);
    }
}

/// Parses `--gpu-share` (integer from 10 to 100).
pub fn parse_gpu_share(value: &str) -> Result<u8, String> {
    value
        .parse::<u8>()
        .ok()
        .filter(|v| (MIN_GPU_SHARE..=100).contains(v))
        .ok_or_else(|| format!("--gpu-share must be an integer from 10 to 100, got {value}"))
}

/// Parses `--max-tok-s` (finite float > 0).
pub fn parse_max_tok_s(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| format!("--max-tok-s must be a float > 0, got {value}"))
}

/// Sleep that brings a busy GPU time `busy_ns` down to a duty cycle of `share` %.
pub(crate) fn duty_sleep_ns(busy_ns: u64, share: u8) -> u64 {
    let share = u128::from(share.clamp(1, 100));
    u64::try_from(u128::from(busy_ns) * (100 - share) / share).unwrap_or(u64::MAX)
}

/// A long prefill can owe many seconds (4 s at share 25 owes 12 s). Keep a
/// 60 s sanity bound for extreme timings without truncating normal prefill debt.
const DUTY_DEBT_MAX_NS: i64 = 60_000_000_000;
/// Timer overshoot can still credit at most 250 ms to the next command buffer.
const DUTY_CREDIT_MAX_NS: i64 = 250_000_000;
/// Beyond this delay since the end of the last duty sleep, the debt is forgotten.
/// `settle` timestamps the end, so a long sleep itself never counts as idleness.
const DUTY_DEBT_TTL_NS: u64 = 1_000_000_000;

/// Carry-over of the `--gpu-share` sleep from one command buffer to the next, for a
/// thread: `debt_ns` > 0 is still owed, < 0 was already idle too long. Without this
/// carry-over, every sleep overshoot (timer granularity, coalescing
/// under background QoS) accumulated and the real share fell below the target.
/// Clock (`now_ns`, monotonic) and setting generation injected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DutyDebt {
    debt_ns: i64,
    generation: u64,
    last_ns: Option<u64>,
}

impl DutyDebt {
    /// Sleep after `busy_ns` of GPU at share `share`, crediting wall time since
    /// the last settle (GPU busy plus CPU idle). Without a recent settle in the
    /// same generation, restart the debt with the busy-only sleep.
    pub(crate) fn plan(&mut self, now_ns: u64, generation: u64, busy_ns: u64, share: u8) -> u64 {
        let elapsed = self
            .last_ns
            .filter(|_| generation == self.generation)
            .map(|last| now_ns.saturating_sub(last))
            .filter(|elapsed| *elapsed <= DUTY_DEBT_TTL_NS);
        let due = if let Some(elapsed) = elapsed {
            // Signed, wide arithmetic keeps CPU idle as credit without overflow.
            i128::from(busy_ns) * 100 / i128::from(share.clamp(1, 100)) - i128::from(elapsed)
        } else {
            self.debt_ns = 0;
            self.generation = generation;
            i128::from(duty_sleep_ns(busy_ns, share))
        };
        let due = i64::try_from(due).unwrap_or(i64::MAX);
        self.debt_ns = self
            .debt_ns
            .saturating_add(due)
            .clamp(-DUTY_CREDIT_MAX_NS, DUTY_DEBT_MAX_NS);
        self.debt_ns.max(0).unsigned_abs()
    }

    /// Records the effective sleep `slept_ns` ended at `now_ns`. A
    /// sleep interrupted by a setting change or serve wake clears the debt.
    pub(crate) fn settle(&mut self, now_ns: u64, slept_ns: u64, interrupted: bool) {
        self.debt_ns = if interrupted {
            0
        } else {
            self.debt_ns
                .saturating_sub(i64::try_from(slept_ns).unwrap_or(i64::MAX))
                .clamp(-DUTY_CREDIT_MAX_NS, DUTY_DEBT_MAX_NS)
        };
        // NOTE: use the end of sleep, not its start: even a 12 s pause must
        // leave its remaining debt or credit fresh for the next command buffer.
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

/// Enables the GPU resident full-attn decode (slice 1b). **Default OFF**: opt-in
/// `SARAGOSSA_RUST_DECODE_RESIDENT=1` until proven faster AND correct.
/// The flag is only read at the post-prefill setup;
/// the resident path then activates through the presence of `LayerKvCache::full`.
/// This 1b fallback stays alive for diagnostics and will be removed with the split of
/// `decoder/resident.rs`, not in the DG flag triage.
#[cfg(gpu_metal)]
pub(super) fn decode_resident_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_RESIDENT", false))
}

/// Enables the FULL resident decode (slice 1c): the whole forward of a token
/// in ONE command buffer. **Default ON**, kill-switch `SARAGOSSA_RUST_DECODE_RESIDENT_FULL=0`.
/// Distinct from the 1b flag (`SARAGOSSA_RUST_DECODE_RESIDENT`, which only enables full-attn
/// attention) to test 1c independently; they will merge at the end of 1c.
///
/// Switch justified by the 1c.4 oracle on the 27B `qwen3_5` (256 greedy tokens):
/// BYTE-IDENTICAL output vs per-op, command buffers/token 273 → 1, decode
/// ~10 → ~25 tok/s (×2.3-2.6). The path is all-or-nothing
/// ([`crate::decoder::CausalDecoder::supports_resident_full_decode`]):
/// `temperature > 0`,
/// biased lm_head or unsupported model automatically fall back to per-op.
#[cfg(gpu_metal)]
pub(super) fn decode_resident_full_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_RESIDENT_FULL", true))
}

/// Allows linear-attn layers in the full resident decode. **Default
/// ON** after a byte-identical 35B-oQ8 greedy oracle vs per-op; kill-switch
/// `SARAGOSSA_RUST_DECODE_RESIDENT_FULL_LINEAR=0` to fall back to per-op.
#[cfg(gpu_metal)]
pub(super) fn decode_resident_full_linear_enabled() -> bool {
    if FORCE_RESIDENT_FULL_LINEAR.load(Ordering::Relaxed) {
        return true;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_RESIDENT_FULL_LINEAR", true))
}

/// Allows the concatenated QKV projection in the resident full-attn layers.
/// Default ON; diagnostic/tuning kill-switch to compare with the three
/// separate projections without recompiling.
#[cfg(gpu_metal)]
pub(super) fn decode_resident_full_qkv_concat_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = QKV_CONCAT_TEST_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_RESIDENT_FULL_QKV_CONCAT", true))
}

/// Fuses the K rotation and the K/V append of the resident decode into one dispatch
/// (instead of three), with the same bits. Default ON; kill-switch
/// `SARAGOSSA_RUST_DECODE_ROPE_APPEND_KV=0` for A/B.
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
    // Per thread: the tests compare the fused and historical paths in
    // parallel (`OnceLock` cannot be set in the test process).
    static QKV_CONCAT_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    #[cfg(feature = "devtools")]
    static DN_BASELINE: Cell<Option<bool>> = const { Cell::new(None) };
    static DN_BA_NAX_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static DN_U8_TEST_OVERRIDE: Cell<Option<Option<DnU8Gemm>>> = const { Cell::new(None) };
    static QWEN4_MOE_SEG_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static QWEN4_PREFILL_NO_CAST_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static QWEN4_PREFILL_FAST_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static QWEN4_MTP_SEED_STATE_ONLY_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static QWEN4_MTP_SEED_BATCHED_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static QWEN4_QSA_TILE_TEST_OVERRIDE: Cell<Option<QsaScoreTile>> = const { Cell::new(None) };
    static QWEN4_QSA_INDEXED_AR_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static QWEN4_QSA_ONEPASS_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static QWEN4_QSA_BF16_KV_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static QWEN4_QSA_STAGE_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static MOE_VERIFY_OVERRIDES: Cell<Option<(u8, usize)>> = const { Cell::new(None) };
    static QWEN4_MOE_DECODE_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static QWEN4_HC_BOUNDARY_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static QWEN4_ENCODE_AHEAD_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static QWEN4_HC_DECODE_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static PREFILL_RESIDENT_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static ROPE_APPEND_KV_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static TTS_TALKER_FUSED_KERNELS_TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Forces the K rotation fused with the K/V append on this thread for the duration
/// of `run`.
#[cfg(all(test, gpu_metal))]
pub(crate) fn with_rope_append_kv_override<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&ROPE_APPEND_KV_TEST_OVERRIDE, enabled, run)
}

/// Runs `run` with `cell` forced to `Some(value)` on this thread, then
/// restores the previous setting, including on panic.
#[cfg(all(test, any(gpu_metal, feature = "devtools")))]
fn with_test_override<T: Copy + 'static, R>(
    cell: &'static std::thread::LocalKey<Cell<Option<T>>>,
    value: T,
    run: impl FnOnce() -> R,
) -> R {
    struct Restore<T: Copy + 'static>(&'static std::thread::LocalKey<Cell<Option<T>>>, Option<T>);
    impl<T: Copy> Drop for Restore<T> {
        fn drop(&mut self) {
            self.0.with(|value| value.set(self.1));
        }
    }
    let _restore = Restore(cell, cell.with(|slot| slot.replace(Some(value))));
    run()
}

/// Forces the resident concatenated QKV on this thread for the duration of `run`.
#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qkv_concat_override<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    with_test_override(&QKV_CONCAT_TEST_OVERRIDE, enabled, run)
}

#[cfg(gpu_metal)]
pub(super) fn decode_pipeline_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_PIPELINE", true))
}

/// MoE diagnostic switches default off and freeze at first access.
#[cfg(gpu_metal)]
pub(crate) fn moe_coop_skip_gemm() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag(SNAPSHOT_ABLATION_FLAGS[0], false))
}

#[cfg(gpu_metal)]
pub(crate) fn moe_coop_skip_shared() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag(SNAPSHOT_ABLATION_FLAGS[1], false))
}

/// C1B diagnostic (off the prod path): `SARAGOSSA_RUST_ORACLE_DUMP_LOGITS=k` dumps to
/// stderr the `k` largest logits (`id:f32_value`) at each resident decode
/// step, to sort bf16 near-ties from a real degradation. Returns
/// `None` if the env is absent, non-integer or zero. When active, the resident decode
/// is forced to non-pipelined (one GPU completion per token to reread the state).
#[cfg(gpu_metal)]
pub(super) fn oracle_dump_logits_topk() -> Option<usize> {
    static TOPK: OnceLock<Option<usize>> = OnceLock::new();
    *TOPK.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_ORACLE_DUMP_LOGITS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|k| *k > 0)
    })
}

/// Enables the qmm2 duo step of the light-batch (E2.2): 2 streams in ONE command
/// buffer, batched dense projections. **Default ON** when the model
/// supports it (gate [`crate::decoder::CausalDecoder::supports_resident_duo`]),
/// kill-switch
/// `SARAGOSSA_RUST_LIGHTBATCH_QMM2=0` → falls back to the E2.1 time-slicing.
#[cfg(gpu_metal)]
pub(super) fn lightbatch_qmm2_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LIGHTBATCH_QMM2", true))
}

/// Enables the dense multi-stream step of the light-batch (N streams in ONE command
/// buffer, projections batched over N rows) for eligible hybrid dense models
/// (gate [`crate::decoder::CausalDecoder::supports_resident_multi_dense`]).
/// **Default OFF**: the row projections drift by ~1e-6 from the solo
/// qmv (near-ties possible); `SARAGOSSA_RUST_LIGHTBATCH_MULTI=1`
/// enables it, otherwise the E2.1 time-slicing keeps being served.
#[cfg(gpu_metal)]
pub(super) fn lightbatch_multi_dense_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LIGHTBATCH_MULTI", false))
}

/// Enables the duo MoE tail of the light-batch (E2.3): router + shared expert
/// batched qmm2, topk/gathers routed per stream. **Default ON** when the MoE
/// weights are qmm2-eligible, kill-switch `SARAGOSSA_RUST_LIGHTBATCH_MOE2=0` →
/// falls back to the per-stream MoE tail (solo composition).
#[cfg(gpu_metal)]
pub(crate) fn lightbatch_moe2_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_LIGHTBATCH_MOE2", true))
}

/// Traces the effective light-batch mode (qmm2 duo vs time-slicing, MoE duo)
/// on stderr — diagnostic of the silent fallback (`SARAGOSSA_RUST_TRACE_LIGHTBATCH=1`).
#[cfg(gpu_metal)]
pub(crate) fn trace_lightbatch_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TRACE_LIGHTBATCH", false))
}

/// Priority of the main stream (light-batch E2.5): the background stream (index > 0)
/// is decoded only one step in N (`SARAGOSSA_RUST_LIGHTBATCH_BG_STRIDE`, default 1 =
/// same cadence). Does not alter per-stream byte identity (the sequence of a
/// stream depends only on its own state, not on WHEN its steps run).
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

/// Measures the real expert disjunction at M=2
/// (`SARAGOSSA_RUST_LIGHTBATCH_EXPERT_STATS=1`, **default OFF**): readback of the
/// top-k indices of the 2 streams per duo MoE layer, n(2) summary at the end of the run.
/// Pure diagnostic (readback after wait) — changes NO result; the nonzero
/// readback cost → never active in prod nor during a bench.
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

// Default ON: route the prefill of linear+full hybrids (qwen3_5_moe) to the
// GPU batched path — linear layers via `linear_attention_cached_batch_resident`,
// full layers via `full_attention_prefill_tail_moe_shared_gated` (GPU batched causal
// attention + MoE shared rows), MoE batched by rows. Without them the prefill falls back to
// tokenwise per-op (`causal_attention` CPU O(seq²)) → 16 tok/s @32k. With them → ~322 tok/s
// (×20), byte-equivalent. No-op for models WITHOUT a linear layer (30B/27B: already
// batched via the full layers; rows MoE only affects the linear layers/the verify).
pub(super) fn prefill_linear_batched_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_LINEAR_BATCH", true))
}

pub(crate) fn prefill_moe_rows_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_MOE_ROWS", true))
}

/// Resident row verification of the MoE shared full-attn layers
/// (`FullMoe`, Qwen3.5/3.6 MoE): `SARAGOSSA_RUST_MOE_VERIFY_ROWS=1`. Default OFF,
/// except when an MoE MTP head is loaded (`CausalDecoder::moe_verify_rows`): `None` when
/// the variable is absent.
/// On the 35B, ρ(2) = 1.26 and ρ(3) = 1.36 since the MoE tail modeled on the
/// single-row path (1.83 and 1.85 before, docs/perf/mtp-pairwise.md). The
/// `LinearMoe` layers stay under `SARAGOSSA_RUST_PREFILL_MOE_ROWS`, as before.
pub(crate) fn moe_verify_rows_override() -> Option<bool> {
    static VALUE: OnceLock<Option<bool>> = OnceLock::new();
    *VALUE.get_or_init(|| {
        env_var("SARAGOSSA_RUST_MOE_VERIFY_ROWS").and_then(|value| env_flag_value(&value))
    })
}

/// MoE tail of the row verification (`SARAGOSSA_RUST_MOE_VERIFY_TAIL`):
/// 0 = generic batched prefill path (11 dispatches, top-k one thread per
/// row), 1 = single-row parallel top-k per row only, 2 (default) = single-row
/// structure in 8 dispatches (fused shared gate+up, combine with shared).
/// Levels kept as a reference and for ablations. NOTE: level 2 is
/// on by default on the `LinearMoe` layers of any row verification
/// (path under `SARAGOSSA_RUST_PREFILL_MOE_ROWS`, default ON), not only
/// under `SARAGOSSA_RUST_MOE_VERIFY_ROWS=1`; `=0` restores the old path.
#[cfg(gpu_metal)]
pub(crate) fn moe_verify_tail_level() -> u8 {
    #[cfg(test)]
    if let Some((level, _)) = MOE_VERIFY_OVERRIDES.get() {
        return level;
    }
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

/// Slots of one expert per threadgroup in the expert-ordered routed gather
/// (`SARAGOSSA_RUST_MOE_GATHER_SLOTS`, 1 or 2; default 2). Setting 1 restores
/// the one-slot gather. An invalid value warns once on stderr and keeps 2.
/// NOTE: S = 2 is bit-identical to the one-slot gather because each slot keeps
/// its lanes and operation order. S = 4 and 8 exceed the register budget and
/// spill, so only S = 2 is retained for weight reuse.
#[cfg(gpu_metal)]
pub(crate) fn moe_gather_slots() -> usize {
    static SLOTS: OnceLock<usize> = OnceLock::new();
    *SLOTS.get_or_init(|| {
        match env_var("SARAGOSSA_RUST_MOE_GATHER_SLOTS")
            .as_deref()
            .map(str::trim)
        {
            None | Some("2") => 2,
            Some("1") => 1,
            Some(value) => {
                // Read only once (OnceLock): the warning is too.
                use std::io::Write as _;
                let _ = writeln!(
                    std::io::stderr(),
                    "saragossa: SARAGOSSA_RUST_MOE_GATHER_SLOTS={value:?} invalid \
                     (1 or 2): using default 2"
                );
                2
            }
        }
    })
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_moe_verify_limits<R>(level: u8, rows: usize, run: impl FnOnce() -> R) -> R {
    with_test_override(&MOE_VERIFY_OVERRIDES, (level, rows), run)
}

/// Maximum rows for the fused shared gate+up+SwiGLU of the verification
/// (`SARAGOSSA_RUST_MOE_VERIFY_SHARED_FUSED_MAX_ROWS`): one threadgroup per row
/// rereads the shared weights, beyond that the qmm2/skinny (single read) takes over.
#[cfg(gpu_metal)]
pub(crate) fn moe_verify_shared_fused_max_rows() -> usize {
    #[cfg(test)]
    if let Some((_, rows)) = MOE_VERIFY_OVERRIDES.get() {
        return rows;
    }
    static ROWS: OnceLock<usize> = OnceLock::new();
    *ROWS.get_or_init(|| {
        env_var("SARAGOSSA_RUST_MOE_VERIFY_SHARED_FUSED_MAX_ROWS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(16)
    })
}

/// Diagnostic ablation of the resident verification step
/// (`SARAGOSSA_RUST_VERIFY_SKIP=moe_full,moe_linear,linear_attn,full_layer,head`):
/// the named part is replaced by a copy of its input (the head returns
/// no token), to attribute wall time per stage. Compiled under
/// `devtools` (default feature), but active only within the
/// `VerifySkipScope` (tests only) that only the verification bench
/// installs: the AR decode, `serve` and the oracles ignore it even if the
/// variable is set.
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
                    stderrln!(
                        "SARAGOSSA_RUST_VERIFY_SKIP={parts:?}: ablation active, outputs are wrong"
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

/// Scope where [`verify_skip`] reads `SARAGOSSA_RUST_VERIFY_SKIP` (current thread,
/// restored at drop). Reserved for the verification bench: compiled for
/// tests only, no binary can install it.
#[cfg(all(gpu_metal, feature = "devtools", test))]
pub(crate) struct VerifySkipScope(bool);

#[cfg(all(gpu_metal, feature = "devtools", test))]
impl VerifySkipScope {
    /// Enables the ablation on this thread until drop.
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

/// Without devtools, no ablation: constant so that the call disappears.
#[cfg(all(gpu_metal, not(feature = "devtools")))]
#[inline(always)]
pub(crate) const fn verify_skip(_part: &str) -> bool {
    false
}

/// Drafts per step of the "lookup only" greedy loop (n-gram lookup without
/// MTP head or drafter, resident row verification):
/// `SARAGOSSA_RUST_LOOKUP_GREEDY=n`, capped at 8 (nine rows, limit of the
/// linear captures in journal). Default 0 = disabled. Requires row verification
/// of the whole model (MoE: `SARAGOSSA_RUST_MOE_VERIFY_ROWS=1`). CLI only:
/// entries from a prefilled state (`serve`) do not have the prompt and
/// keep the usual decode. Inactive under a throughput cap
/// (`SARAGOSSA_RUST_MAX_TOK_S`, `set_decode_max_tokens_per_s`).
///
/// MEASUREMENT (2 Nov 2026, Qwen3.6-35B-A3B 4 bits, ABBA 3 pairs against the AR
/// greedy, 400 tokens, outputs identical to AR everywhere): T6 (copying code)
/// +19.6% at 2 drafts, +87% at 8; T0, T1, T2, T7 between −2.5 and +2.1%.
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

/// Flash-Next greedy drafting: off by default, `only` for a trunk-only
/// session or `hybrid` to fall back to the configured MTP depth.
pub(crate) const QWEN4_SUFFIX_ENV: &str = "SARAGOSSA_QWEN4_SUFFIX";
pub(crate) const QWEN4_SUFFIX_PARAMS_ENV: &str = "SARAGOSSA_QWEN4_SUFFIX_PARAMS";
pub(crate) const SUFFIX_DRAFT_ENV: &str = "SARAGOSSA_RUST_SUFFIX_DRAFT";

pub(crate) const DEFAULT_SUFFIX_PARAMS: crate::decoder::SuffixParams =
    crate::decoder::SuffixParams {
        min_match: 4,
        min_prob: 0.1,
    };

/// Qwen4 shares the parser but never enables or reads classic Qwen lookups.
pub(crate) fn qwen4_suffix_params(
    lookup: impl Fn(&str) -> Option<String>,
) -> crate::Result<Option<crate::decoder::SuffixParams>> {
    match lookup(QWEN4_SUFFIX_PARAMS_ENV) {
        None => Ok(Some(DEFAULT_SUFFIX_PARAMS)),
        Some(value) if env_flag_value(&value) == Some(false) => Ok(None),
        Some(value) => parse_suffix_draft(&value).map(Some).ok_or_else(|| {
            crate::InferError::Config(format!(
                "{QWEN4_SUFFIX_PARAMS_ENV} must be 0, 1 or match:probability (probability in 0..=1)"
            ))
        }),
    }
}

/// Suffix source (SuffixDecoding, `decoder::suffix`) in place of the n-grams
/// for both lookups (greedy loop `SARAGOSSA_RUST_LOOKUP_GREEDY` and MTP
/// lookup drafts `SARAGOSSA_RUST_MTP_LOOKUP_DRAFT`), opt-in:
/// `SARAGOSSA_RUST_SUFFIX_DRAFT=1` (match 4, probability 0.1 of the paper)
/// or `=m:p` (match `m`, minimum cumulative probability `p`; `p = 1`
/// cuts the draft where occurrences diverge). Default: n-grams.
pub(crate) fn suffix_draft() -> Option<crate::decoder::SuffixParams> {
    static PARAMS: OnceLock<Option<crate::decoder::SuffixParams>> = OnceLock::new();
    *PARAMS.get_or_init(|| env_var(SUFFIX_DRAFT_ENV).and_then(|v| parse_suffix_draft(&v)))
}

pub(crate) fn parse_suffix_draft(value: &str) -> Option<crate::decoder::SuffixParams> {
    match value.trim().split_once(':') {
        Some((min_match, min_prob)) => Some(crate::decoder::SuffixParams {
            min_match: min_match.trim().parse().ok()?,
            min_prob: min_prob
                .trim()
                .parse::<f32>()
                .ok()
                .filter(|p| (0.0..=1.0).contains(p))?,
        }),
        None => env_flag_value(value)?.then_some(DEFAULT_SUFFIX_PARAMS),
    }
}

#[cfg(test)]
thread_local! {
    static LOOKUP_GREEDY_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Runs `run` with `n` greedy lookup drafts on this thread (A/B bench in
/// a single process), then restores the previous value.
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

/// Enables the batched long causal attention of the resident prefill (27B/30B,
/// seq > 2048 only; the 35B keeps its own path).
///
/// Default ON (product decision 2026-07-04, near-tie policy settled): the
/// softmax reduction order differs from the long fallback → possible deviation of the
/// near-tie class ONLY (C1b file on real text: 27B identical ids
/// at 6.3k/8.8k tokens; 30B one near-tie at ~4k — margin 0.0084 vs 0.46, equivalent
/// text — identical ids at 9.2k). Measured gain: 27B @8k 48→268 tok/s
/// (×5.6), 30B @9k real 13→306 (×23); the 32k regime becomes usable.
/// With `SARAGOSSA_RUST_PREFILL_ATTN_BATCH_LONG=0`, the three-pass long
/// fallback matched short and mid bit for bit on the tested rows in both
/// fast and precise math modes.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_batch_long_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_ATTN_BATCH_LONG", true))
}

/// Enables the batched causal attention of the 30B and 35B resident prefill over the
/// window `257..=2048`.
///
/// Default ON (product decision 2026-07-05, D-NAPRE-2): the profiler proves that
/// `causal_attention` is the #1 cost of the 30B at 1k (~85%); same file for
/// the 35B (×2.7 regression @2k while it stayed on the per-query `mid`, fixed
/// 2026-07-06). The reused kernels are the online-softmax variants already
/// qualified for the long path (d128 for the 30B, d256 for the 35B); the
/// reduction order is not byte-identical to `mid`, so the flag stays an
/// explicit kill-switch.
/// Kill-switch: `SARAGOSSA_RUST_PREFILL_ATTN_BATCH_MID_30B=0`.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_batch_mid_30b_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_ATTN_BATCH_MID_30B", true))
}

/// Enables the Steel/NAX d128/d256 causal prefill without sinks, for any integer
/// GQA. The historical flag name stays the global kill-switch.
///
/// Default ON: this path takes the tiled Steel kernel (Q/K/V in blocks,
/// online softmax per KV tile, causality per diagonal tile) to replace the
/// GQA8x4 fallback when the d256 specialization compiles on the current GPU. On the
/// 27B it replaces the per-query `mid` (257..=2048) and the `batch_long_d256`:
/// causal attention 491 → 20 ms at 732 tokens, 9.2 → 1.6 s at 8.3k (M5 Max),
/// prefill −16% and −25%, identical greedy sequences (CPU oracle at 2e-3).
/// Dedicated kill-switch: `SARAGOSSA_RUST_PREFILL_ATTN_STEEL_D256=0`.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_steel_d256_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_ATTN_STEEL_D256", true))
}

/// Causal d128/d256 attention of the prefill without sinks, for any integer GQA, on
/// neural accelerators: MLX NAX kernels (full d128, dsplit d256),
/// bf16 Q/K/V, f32 accumulation. d256 ON by default since 2026-10-23
/// (M5 Max, 27B): attention 26.6 → 6.7 s
/// at 32k, TTFT 83 → 63 s; CPU oracle 2.05e-3. Identical greedy texts on 4
/// contexts out of 7 (4k-32k), the other 3 diverge on a near-tie (margins
/// 0.0001-0.011 against 2.3 median), same policy as `batch_long`.
/// Kill-switch `SARAGOSSA_RUST_PREFILL_ATTN_NAX=0` (Steel f32 at d256, naive
/// at d128). The d128 variant compiles with 302=false; same oracle tolerance
/// of 1e-3 at bf16 inputs as d256. d128 greedy identity not qualified
/// for lack of a local model.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_nax_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_ATTN_NAX", true))
}

/// Attention of the flint full layers (sinks, no window, d128) on
/// neural accelerators when the prefill K/V is stored in bf16 (≥ 16k
/// in chunks): MLX NAX with f32 sinks, Q converted to bf16, f32 output.
/// Default ON for the gain, not for precision. Measured on 2026-10-30
/// (M5 Max, flint-int4): full attention 9.2-10.1 → 2.1-2.4 s and prefill
/// 38.9-44.3 → 31.0-33.0 s at 29,201 tokens (ABBA); 41.3 → 10.3 s and
/// 109.1 → 76.6 s (−30%) at 58,829 tokens. At equal bf16 inputs, a gap of
/// 1.1e-4 to the CPU and to the bf16 Steel (`prefill_sink_nax_matches_steel_and_cpu`),
/// due to P rounded to bf16 and to Q converted. Total drift against the f32 K/V at
/// 16,400 tokens (`flint_int4_prefill_kv_bf16_store_drift`): NAX max 5.44
/// and worst mean 0.86 (row 3280), against 2.02 and 0.34 for the bf16
/// Steel: the NAX increases it (×2.7 on the worst row), under the own gap of
/// mlx bf16 to mlx f32 (17 and 2.6), argmax 18/18 and identical greedy. If the
/// pipeline does not compile (MPP absent before macOS 26), falls back to the bf16
/// d128 Steel. Kill-switch `SARAGOSSA_RUST_PREFILL_ATTN_NAX_SINKS=0`.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_nax_sinks_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_ATTN_NAX_SINKS", true))
}

/// Attention of the flint sliding layers (sinks, window of 513, d128, bf16
/// K/V) through the d128 NAX with window (constant 305) instead of the bf16 naive
/// `attention_prefill_sink_bf16`. An f32 K/V (prompt under the bf16
/// storage threshold) keeps the f32 naive. Independent of
/// [`prefill_attn_nax_sinks_enabled`]. Measured on 2026-10-31 (M5 Max,
/// flint-int4, profile sections): sliding layers 2.40 → 0.38 s and
/// prefill 17.7 → 15.7 s at 29,201 tokens (two passes of each),
/// 5.13 → 0.79 s and 41.5 → 37.3 s at 58,829 tokens. At equal bf16 inputs,
/// gap ≤ 1.1e-4 to the CPU and to the bf16 naive
/// (`prefill_sink_nax_window_matches_naive_and_cpu`). Drift against the bf16
/// naive at 16,400 tokens (`flint_int4_prefill_nax_window_drift`): max 3.57
/// and worst mean 0.34 on the logits, argmax 18/18, identical greedy.
/// Kill-switch
/// `SARAGOSSA_RUST_PREFILL_ATTN_NAX_WINDOW=0`.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_nax_window_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_ATTN_NAX_WINDOW", true))
}

/// Row full attention of the verification (MTP, lookup, DFlash) on
/// neural accelerators (default ON since 2026-11-02, measurements of 1 and
/// 2 Nov, kill-switch `SARAGOSSA_RUST_VERIFY_ROWS_NAX=0`): the prefix
/// goes through the prefill NAX in split-K (Q packed in bf16, one tile per
/// KV head), the diagonal and the merge through a scalar kernel. Scope:
/// d128/d256, dense bf16 KV, no window or sinks, length ≥ the
/// 2-pass threshold and ≥ [`verify_rows_nax_min_len`], at least 2 rows (at 1 row the 2-pass,
/// bandwidth-bound, stays faster). Outside the scope, or if
/// the NAX does not compile, falls back to the row 2-pass. Attention alone
/// (bench `bench_rows_attention_long_context`, 16 layers, M5 Max) at 32k:
/// 2 rows 7.5 → 6.7 ms, 3 rows 10.0 → 6.8, 8 rows 24.6 → 7.4; at 64k,
/// 8 rows 48.1 → 12.8 ms. End to end (27B, 400 greedy tokens, same
/// binary, 2026-11-01): DFlash code 32k 37.7 → 46.2 tok/s (verification
/// 86 → 68 ms per turn), prose 32k 34.9 → 44.2, code 64k 18.5 → 28.8
/// (117 → 73 ms); MTP 39.8 → 40.3, 37.1 → 38.1 and 28.4 → 30.5 tok/s.
/// Identical texts in all 6 cases. Gap to the f64 CPU oracle at equal inputs
/// ≤ 2.3e-5 (`verify_rows_nax_matches_cpu_oracle`); with the flag on, the
/// row path is no longer bit-identical to the per-row loop.
/// Serve matrix (MTP, 27B 4 bits, same binary, flag 0 → 1): integrity
/// 4/4 in the 12 runs 32k/64k/115k × 2 contexts, TTFT unchanged, decode
/// 32k 33.9 → 34.4 and 32.7 → 33.9, 64k 27.4 → 29.5 and 26.9 → 28.6, 115k
/// 21.6 → 24.0 and 22.9 → 25.1 tok/s; identical texts in 4 cases, the other
/// two diverge after ~670 characters on a near-tie.
/// Under [`verify_rows_nax_min_len`] (16k), the 2-pass stays in place: the sampled
/// MTP at 4k lost up to 7% there. Lookup not measured separately.
#[cfg(gpu_metal)]
pub(crate) fn verify_rows_nax_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_VERIFY_ROWS_NAX", true))
}

/// NAX row prefix for **greedy** verifications
/// (`SARAGOSSA_RUST_VERIFY_ROWS_NAX_GREEDY`, default ON, behavior
/// unchanged). When off, a greedy verification (argmax head, merged
/// MTP cycles) keeps the row 2-pass, bit-identical to the single-row step,
/// while the sampled one keeps the NAX. The policy is set per
/// request (scope `install_verify_greedy_scope` at encoding), not by
/// environment variable. Expected cost from the measurements of 1 Nov
/// above: DFlash greedy −18 to −36% from 32k, MTP −1 to −7%.
#[cfg(gpu_metal)]
pub(crate) fn verify_rows_nax_greedy_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_VERIFY_ROWS_NAX_GREEDY", true))
}

/// Strict greedy verification (`SARAGOSSA_RUST_VERIFY_STRICT=1`, default OFF):
/// under the greedy scope, each verified row returns the bits of the single-row step.
/// The NAX row prefix is off and the u4 gs64 matmuls of 3 to 16 rows
/// go through the exact qmv-T instead of the skinny (bf16 hi+lo MMA, not exact from
/// 5 rows). Without `SARAGOSSA_RUST_DFLASH_TREE`, the greedy DFlash tree goes to B = 3
/// ([`DFLASH_TREE_STRICT_DEFAULT_BUDGET`]). The default stays the fast path, with
/// approximate greedy identity.
#[cfg(gpu_metal)]
pub(crate) fn verify_strict_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_VERIFY_STRICT", false))
}

/// Minimum context of the NAX row prefix
/// (`SARAGOSSA_RUST_VERIFY_ROWS_NAX_MIN_LEN`, default 16384, the greedy
/// bf16 threshold): sampled MTP at 4k (bf16 KV from the short prompt, same binary,
/// 2026-11-02) code 47.4/45.0 → 44.1/41.7 tok/s, prose unchanged; the gain
/// is only measured from 32k. The 2-pass stays below.
#[cfg(gpu_metal)]
pub(crate) fn verify_rows_nax_min_len() -> usize {
    static TOKENS: OnceLock<usize> = OnceLock::new();
    *TOKENS.get_or_init(|| {
        env_var("SARAGOSSA_RUST_VERIFY_ROWS_NAX_MIN_LEN")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(16 * 1024)
    })
}

/// Target number of split-K blocks of the NAX row prefix
/// (`SARAGOSSA_RUST_VERIFY_ROWS_NAX_BLOCKS`, default 128): enough
/// threadgroups to fill the GPU, without the f32 partials weighing as much
/// as the reread K/V (25 MB against 128 MB of K/V per layer at 32k, 8 rows).
/// Measured on 2026-11-01 (M5 Max, 24/4 d256 heads, 16 layers, 8 rows):
/// 32 → 8.45 ms, 64 → 7.62, 128 → 7.43, 256 → 8.59 at 32k; 128 also the
/// best at 64k (12.8 ms).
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

/// Grid order of the d256 NAX: `SARAGOSSA_RUST_PREFILL_ATTN_NAX_GRID` =
/// `head` (default, `(H, NQ)`, the fastest head: the Q heads of a KV
/// group start side by side and share the K/V tiles in cache) or `seq`
/// (`(NQ, H)`, old order). Same per-threadgroup computation, bit-identical
/// output (`nax_d256_head_major_grid_is_bit_identical`). Measured on the
/// 27B: TTFT 256k 756.4 → 750.0 s, neutral at 64k, identical texts.
#[cfg(gpu_metal)]
pub(crate) fn prefill_attn_nax_head_major() -> bool {
    static HEAD: OnceLock<bool> = OnceLock::new();
    *HEAD.get_or_init(|| {
        !env_var("SARAGOSSA_RUST_PREFILL_ATTN_NAX_GRID")
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("seq"))
    })
}

/// Tiling of the d256 NAX: `SARAGOSSA_RUST_PREFILL_ATTN_NAX_VARIANT` = `bq64`
/// (default, BQ=64 BK=32), `bk64` (BK=64) or `bq128` (BQ=128, WM=8); any
/// other value keeps `bq64`. Gaps to the CPU oracle and to `bq64` measured by
/// `nax_d256_variants_match_cpu_oracle`. Discarded in the 27B 64k bench: `bk64`
/// +27% TTFT and different text, `bq128` +1%.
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

/// Persistent bf16 mirror of the full-attention K/V during the chunked
/// resident prefill: `SARAGOSSA_RUST_PREFILL_KV_BF16_MIRROR=1` converts only
/// the new rows instead of the whole prefix at each chunk (~1.7 TB
/// of traffic at 256k). Same conversion after RoPE: outputs and K/V
/// bit-identical (`prefill_resident_chunked_matches_single_chunk`). Costs
/// 1 GiB per full-attention layer at 256k on the 27B (16 GiB) for a
/// measured gain of 3.4 s out of 750 s at 256k, neutral at 64k: stays opt-in.
#[cfg(gpu_metal)]
pub(crate) fn prefill_kv_bf16_mirror_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_KV_BF16_MIRROR", false))
}

/// Stores the full-attention K/V of the chunked resident prefill in bf16,
/// instead of f32. Only if the causal NAX (d256, or d128 without sinks) already
/// reads this K/V in bf16 and
/// the decode arena will be bf16 (prompt ≥ [`kv_bf16_greedy_min_tokens`], neither
/// `SARAGOSSA_RUST_KV_BF16=0` nor quantized KV): prefill outputs and arena
/// bit-identical, 2 bytes instead of 4 per value. Default ON since
/// 2026-10-29 (serve AR, M5 Max, 27B 4 bits, `footprint` footprint): peak
/// 32k 25 → 23 GB, 115k 41 → 34 GB, 256k 67 → 51 GB; TTFT and decode
/// unchanged within noise, identical texts. The f32 readers (fallback CPU
/// attention, f32 arena of a tail shorter than
/// [`prefix_extend_resident_min_tokens`] tokens or CPU DFlash loop) then see the
/// rounded prefix; the CPU attention then widens the whole KV at every token.
/// The sink layers (flint) only enter with
/// [`flint_prefill_kv_bf16_store_enabled`].
/// Kill-switch `SARAGOSSA_RUST_PREFILL_KV_BF16_STORE=0`.
#[cfg(gpu_metal)]
pub(crate) fn prefill_kv_bf16_store_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_KV_BF16_STORE", true))
}

/// Extends the bf16 storage of the prefill K/V
/// ([`prefill_kv_bf16_store_enabled`], which stays a global kill-switch) to
/// sink models (flint), read by the bf16 twins of the sink kernels;
/// the decode arena then adopts this K/V instead of copying it. Unlike
/// the NAX, which already read these bytes in bf16, the rounding changes the K/V read,
/// the current chunk included: greedy can diverge on near-ties
/// (5 prompts from 32k to 64k, phrasing divergences in the reasoning).
/// Measured on 2026-10-30 in serve on flint-int4, 7 contexts from 32k to 115k:
/// integrity 4/4 everywhere as in f32, peak 31 → 26 GB at 32k, 39 → 30 GB at
/// 64k, 52 → 35 GB at 115k, TTFT −3 to −8%, decode unchanged. Logit gaps
/// cited by `flint_int4_prefill_kv_bf16_store_drift`.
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

/// Tiled bf16×3 NA u4 GEMM for the small flint projections (shared
/// expert 2048↔1024, k/v 2048→512) at prefill, instead of the f32 qmv. The
/// 2048 floor stays in place for Qwen and Gemma.
///
/// On by default (bf16×3).
/// NOTE: Measured on 31 Oct 2026 on flint-int4 (M5 Max). Prefill only: 32k
/// 15.6 → 10.7 s, 64k 38.4 → 28.7 s. Serve, same binary, flag 0 then 1:
/// TTFT 32k 13.2 / 13.7 / 16.0 → 9.9 / 11.5 / 11.4 s, 64k 35.8 → 27.0 s,
/// 115k 77.9 → 62.1 s, integrity 4/4 on the six contexts, decode and peak
/// memory unchanged. The bf16×3 sticks to the f32 reference (relative gap
/// ~5e-7); long-prompt mlx oracle 2.32 / 0.33 at worst against 2.51 / 0.42
/// for the qmv (11.8 / 1.92 with the old bf16 GEMM). The 16k code greedy
/// changes at the first token, a near-tie (margin 0.40) that the qmv alone
/// also settles differently with prefill chunks of 2048 instead of
/// 4096.
///
/// Small u4 projections under the floor (512 instead of 2048) served by
/// the tiled NA GEMM with split f32 lhs, for Qwen and Gemma
/// (`SARAGOSSA_RUST_QWEN_SMALL_NAX_GEMM`). At the 35B-A3B prefill, the shared
/// expert (2048→512→2048) and k/v (2048→512) leave the row-by-row qmv.
///
/// Default bf16×4 on Qwen MoE only (`qwen_moe`), off elsewhere.
/// `=0` turns it off, `=1` or `=x4` forces bf16×4 (lo·lo included), `=x3`
/// bf16×3. 35B-A3B measurements (M5 Max, 2026-11-20, docs/perf/qwen-small-nax-gemm.md):
/// prefill 4096 1082 → 907 ms and 16384 5020 → 4223 ms (ABBA ×3), corpus KL
/// 0.01037 → 0.01003, paired Δ −3.3% with 95% CI [−0.0020; +0.0013], within the
/// noise of neutral perturbations (−6% to +13%).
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

/// Variant of the tiled u4 GEMM with split hi + lo f32 lhs.
#[cfg(gpu_metal)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SmallNaxGemm {
    /// hi·hi + hi·lo + lo·hi (lo·lo dropped, ~2⁻¹⁶).
    X3,
    /// The four products.
    X4,
}

/// Tiled bf16×3 NA u4 GEMM, instead of the f32 qmv, for only the k/v
/// projections of the full-attention layers of the target model when it is a dense Qwen
/// (no experts or sinks) with k/v 5120→1024 in u4 gs64, like Qwen3.8 27B.
/// The authorization follows the identity of the k/v weights, not their shape: MTP head,
/// DFlash drafter, beta/alpha and shared experts of Qwen 30B and Qwen3-Next
/// keep the qmv. Only the owned path (target prefill) consults it.
///
/// On by default, kill-switch `SARAGOSSA_RUST_QWEN_KV_NAX_X3=0`.
/// NOTE: Measured on 31 Oct 2026 on Qwen3.8-27B-4bit (M5 Max), prefill only
/// 32k: qkv section 4.0 → 2.3-2.4 s; prefill 53.6 → 51.5 s on average over
/// three pairs without profile (noise ±1.5 s). The bf16×3 sticks to the
/// f64 reference (relative gap 1.7e-7). 128 identical greedy tokens at 4k and 16k; at
/// 32k, divergence at step 17 on a near-tie (qmv margin 0.013, step
/// drift 0.09), max drift 1.32 and forced argmax 127/128. The qmv alone is
/// bit-identical between chunks of 4096 and 2048: this noise locates nothing here.
#[cfg(gpu_metal)]
pub(crate) fn qwen_kv_nax_x3_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_QWEN_KV_NAX_X3", true))
}

/// K/V of the sliding sink layers (flint) bounded to their window: the
/// resident prefill keeps only the last `window` rows of each
/// windowed layer (buffer of `2 × window + chunk` rows, tail copied
/// between chunks, absolute base held on the host side), and the CPU cache, its
/// snapshots and the decode arena only hold the tail. The kernels
/// read the same rows in the same order: output bit-identical to the full
/// K/V, in f32 as in bf16. On flint-int4 (35 sliding layers), the retained
/// bf16 K/V goes from ≈ 7.7 GiB to ≈ 0.3 GiB at 115k tokens.
/// Kill-switch `SARAGOSSA_RUST_FLINT_WINDOW_KV=0`.
#[cfg(gpu_metal)]
pub(crate) fn flint_window_kv_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_FLINT_WINDOW_KV", true))
}

/// Minimum suffix (tokens) to extend a cached prefix through the chunked
/// resident prefill rather than the row extension. Measured on
/// 2026-10-25 (serve AR, 27B 4 bits, prefix ~10k): equal up to 16 tokens
/// (copy of the prefix KV to the GPU), then 342 against 372 ms at 32, 450
/// against 591 ms at 128 and 5.7 against 12.4 s at 3.5k.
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

/// Setting `SARAGOSSA_RUST_PREFIX_ALIGN` of the resident prefill resumes.
/// `None`: automatic alignment, chosen per model
/// ([`prefix_align_for_model`]). `Some(None)`: off (`0`), resumes at the
/// exact prefix length (gap down to the near-tie). `Some(Some(n))`:
/// explicit alignment, multiple of 16. An invalid value warns once
/// on stderr and keeps the automatic choice.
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
                    // Read only once (OnceLock): the warning is too.
                    use std::io::Write as _;
                    let _ = writeln!(
                        std::io::stderr(),
                        "saragossa: SARAGOSSA_RUST_PREFIX_ALIGN={value:?} invalid \
                         (0, or a multiple of 16 that is at least 16): automatic alignment"
                    );
                    None
                }
            },
        }
    })
}

/// Alignment and minimum tail (tokens) of the chunk boundaries of the
/// resident prefill: 64 and 64, unless alignment is off. A multiple of 64 is
/// also aligned for a model at 16.
#[must_use]
pub fn prefix_align() -> Option<(usize, usize)> {
    match prefix_align_setting() {
        Some(None) => None,
        _ => Some((PREFIX_ALIGN_ROWS, PREFIX_ALIGN_ROWS)),
    }
}

/// Alignment and minimum tail (tokens) of the prefix cache resumes and
/// of the serve blocks for a model. The NAX gated delta splits the recurrence
/// into blocks of 16 from the start of each call, and the GEMMs change
/// kernel under 32 (quantized) or 64 (dense bf16, `dense_bf16_gemm`) rows:
/// an aligned resume followed by at least `tail` rows computes each position
/// with the same kernels, in the same order, as the cold prefill. Auto:
/// (64, 64) if a dense bf16 projection takes the GEMM, (16, 32) otherwise; an explicit
/// value `n` gives (n, max(n, 32)).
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

/// Runs `run` with alignment `align` (`None`: resumes at the exact
/// length, like `SARAGOSSA_RUST_PREFIX_ALIGN=0`) on the current thread.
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

/// Default alignment of [`prefix_align`].
pub const PREFIX_ALIGN_ROWS: usize = 64;

/// Gated delta recurrence of the linear prefill (16/48 heads, dk = dv =
/// 128, f32 state) on neural accelerators: frozen MLX kernel
/// `gated_delta_fused_nax`. Default ON since 2026-10-25 (M5 Max,
/// 27B 4 bits): prefill 32k 588-598 → 630-651 tok/s, serve TTFT 32k 55.8 →
/// 52.2 s; naive oracle 3.8e-4. Identical AR greedy texts at 16k and 32k, the
/// 8k one diverges at character 1,775 of 1,783 (end of sentence, presumed
/// near-tie). Kill-switch `SARAGOSSA_RUST_PREFILL_LINEAR_NAX=0` (back to
/// sequential). The 16/32 case also requires `SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=1`.
#[cfg(gpu_metal)]
pub(crate) fn prefill_linear_nax_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_LINEAR_NAX", true))
}

/// Enables the experimental hk16/hv32 NAX gated delta, dk = dv = 128, f32 state.
/// Opt-in `SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=1`, default OFF: on the 35B
/// at 4,709 tokens, forced KL 2.3e-3 and top-1 agreement 98.4% against main,
/// with greedy divergence despite the synthetic oracles. The identity
/// remedy is still under study (docs/perf/moe-bm32-hv32.md).
/// The global kill-switch `SARAGOSSA_RUST_PREFILL_LINEAR_NAX=0` still takes priority.
#[cfg(gpu_metal)]
pub(crate) fn gated_delta_nax_hv32_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    prefill_linear_nax_enabled()
        && *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_GATED_DELTA_NAX_HV32", false))
}

/// Emits the first MTP token on return from the prefill, before the arenas are set
/// up (`SARAGOSSA_RUST_MTP_EARLY_FIRST_TOKEN=0` to emit it after the
/// first cycle). The seeding integrated in the prefill is already done; on the
/// fallback path, emission also precedes the history seeding.
pub(crate) fn mtp_early_first_token_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_EARLY_FIRST_TOKEN", true))
}

/// Seeds the committed MTP history on the GPU, in the chunked prefill or
/// in one command buffer per block on the fallback path
/// (`SARAGOSSA_RUST_MTP_SEED_GPU=0` for the CPU path, which stays the oracle).
#[cfg(gpu_metal)]
pub(crate) fn mtp_seed_gpu_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_SEED_GPU", true))
}

/// Keeps the K/V of a complete resident prefill in its shared GPU buffers,
/// reread in place by the CPU cache and copied on the GPU to the decode arena
/// (`SARAGOSSA_RUST_PREFILL_KV_SHARED=0` for the readback into `Vec`s).
#[cfg(gpu_metal)]
pub(crate) fn prefill_kv_shared_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFILL_KV_SHARED", true))
}

/// bf16 QMV with vectorized reads and threadgroup transposition, bit-identical to the
/// per-row qmv. On by default; `SARAGOSSA_RUST_DENSE_BF16_QMV_STAGE=0` restores the old kernel.
#[cfg(gpu_metal)]
pub(crate) fn dense_bf16_qmv_stage_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DENSE_BF16_QMV_STAGE", true))
}

/// Row bf16 qmv: under the GEMM floor (MTP/DFlash verification),
/// each loaded weight block serves 16 activation rows instead of being reread
/// per row. Same per-row arithmetic as the block qmv (bit equality,
/// test `dense_bf16_qmv_stage_rows_matches_stage_bitwise`). On by default;
/// `SARAGOSSA_RUST_DENSE_BF16_QMV_ROWS=0` restores one reread per row.
#[cfg(gpu_metal)]
pub(crate) fn dense_bf16_qmv_rows_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DENSE_BF16_QMV_ROWS", true))
}

#[cfg(gpu_metal)]
thread_local! {
    static DENSE_BF16_X1_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Single-product bf16 matmul2d GEMM on dense bf16 weights:
/// the activation is rounded once to bf16 instead of being split hi + lo,
/// half as many MMAs (27B BF16 prefill −36 to −44%, mean KL ≤ 3e-5,
/// docs/perf/prefill-bf16.md). Changes the arithmetic (see
/// docs/perf/greedy-identity.md). By default, only within the scope
/// [`DenseBf16X1Scope`]: layers of the resident prefill of an all-bf16
/// dense Qwen LLM. `SARAGOSSA_RUST_DENSE_BF16_GEMM_X1=1` forces it
/// everywhere (MTP head, drafter, Gemma, bf16 tensors of quantized models,
/// decode and verification if the M floor drops under 64); `=0` turns it off
/// everywhere (hi + lo GEMM).
#[cfg(gpu_metal)]
pub(crate) fn dense_bf16_gemm_x1_enabled() -> bool {
    static FORCED: OnceLock<Option<bool>> = OnceLock::new();
    FORCED
        .get_or_init(|| {
            env_var("SARAGOSSA_RUST_DENSE_BF16_GEMM_X1").and_then(|v| env_flag_value(&v))
        })
        .unwrap_or_else(|| DENSE_BF16_X1_SCOPE.with(std::cell::Cell::get))
}

/// Default scope of the single-product bf16 GEMM, closed at `drop`.
#[cfg(gpu_metal)]
pub(crate) struct DenseBf16X1Scope(bool);

#[cfg(gpu_metal)]
impl DenseBf16X1Scope {
    /// Opens (or closes, with `false`) the scope on this thread.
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

/// Fused dense bf16 MLP at prefill: gate and up in a single matmul2d
/// dispatch, SwiGLU in the epilogue and H written in bf16, without the three
/// intermediate f32 buffers. Same arithmetic as the X1 path (bit equality,
/// test `dense_bf16_fused_mlp_matches_x1`). Opt-in
/// `SARAGOSSA_RUST_DENSE_BF16_FUSED_MLP=1`; requires the X1 GEMM.
#[cfg(gpu_metal)]
pub(crate) fn dense_bf16_fused_mlp_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DENSE_BF16_FUSED_MLP", false))
}

/// b/a projections of the dense bf16 linear attention at prefill: a single
/// hi + lo GEMM on `[b; a]` instead of two per-row qmv (N = 48).
/// Changes the accumulation order (KL in docs/perf/prefill-bf16.md).
/// Opt-in `SARAGOSSA_RUST_DENSE_BF16_LA_BA_GEMM=1`.
#[cfg(gpu_metal)]
pub(crate) fn dense_bf16_la_ba_gemm_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DENSE_BF16_LA_BA_GEMM", false))
}

/// Tiled NA GEMM of the dense bf16 weights at prefill (batch ≥ 64). Default ON;
/// `SARAGOSSA_RUST_DENSE_BF16_GEMM=0` restores the per-row qmv.
#[cfg(gpu_metal)]
pub(crate) fn dense_bf16_gemm_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DENSE_BF16_GEMM", true))
}

/// Target size, in tokens, of a resident prefill chunk. The intermediate
/// buffers are sized on a chunk instead of the whole prompt;
/// the KV and the linear state pass from one chunk to the next. The prompt is
/// split into equal chunks (at most this size, at least 512). Models
/// outside the Steel/NAX d128/d256 scope (sliding window, invalid GQA or
/// missing pipeline) stay in a single chunk.
/// `SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK=0` disables it.
/// With the bf16 SSM state (opt-in), the state is rounded at each chunk
/// boundary instead of once: drift not measured.
#[cfg(gpu_metal)]
pub(crate) fn prefill_resident_chunk_tokens() -> usize {
    static CHUNK: OnceLock<usize> = OnceLock::new();
    *CHUNK.get_or_init(|| {
        env_var("SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .map_or(4096, |chunk| if chunk == 0 { 0 } else { chunk.max(512) })
    })
}

/// Flash-Next rollout is independent of Olala, including under the exact preset.
#[cfg(gpu_metal)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Qwen4Ops {
    pub(crate) linear: bool,
    pub(crate) scan: bool,
}

#[cfg(all(test, gpu_metal))]
thread_local! {
    static QWEN4_OPS_OVERRIDE: Cell<Option<Qwen4Ops>> = const { Cell::new(None) };
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_qwen4_ops<R>(ops: Qwen4Ops, run: impl FnOnce() -> R) -> R {
    with_test_override(&QWEN4_OPS_OVERRIDE, ops, run)
}

#[cfg(gpu_metal)]
pub(crate) fn qwen4_ops() -> Qwen4Ops {
    #[cfg(test)]
    if let Some(ops) = QWEN4_OPS_OVERRIDE.get() {
        return ops;
    }
    static OPS: OnceLock<Qwen4Ops> = OnceLock::new();
    *OPS.get_or_init(|| Qwen4Ops {
        linear: ops_flag("SARAGOSSA_QWEN4_OPS_LINEAR"),
        scan: ops_flag("SARAGOSSA_QWEN4_OPS_SCAN"),
    })
}

#[cfg(gpu_metal)]
#[test]
fn qwen4_ops_are_process_local_and_independent() -> std::io::Result<()> {
    const CHILD: &str = "OPS6_FLAGS_CHILD";
    if let Ok(arm) = std::env::var(CHILD) {
        let expected = Qwen4Ops {
            linear: matches!(arm.as_str(), "linear" | "both"),
            scan: matches!(arm.as_str(), "scan" | "both"),
        };
        let olala = shared_ops();
        let enabled = std::env::var("SARAGOSSA_OPS_LINEAR").as_deref() == Ok("1");
        assert_eq!((olala.linear, olala.scan), (enabled, enabled));
        let other = Qwen4Ops {
            linear: !expected.linear,
            scan: !expected.scan,
        };
        assert_eq!(qwen4_ops(), expected);
        with_qwen4_ops(other, || {
            assert_eq!(qwen4_ops(), other);
            assert_eq!(shared_ops(), olala);
            with_shared_ops(SharedOps::default(), || assert_eq!(qwen4_ops(), other));
        });
        assert_eq!(qwen4_ops(), expected);
        return Ok(());
    }
    for olala in ["0", "1"] {
        for arm in ["unset", "zero", "linear", "scan", "both"] {
            let mut child = std::process::Command::new(std::env::current_exe()?);
            child
                .args([
                    "--exact",
                    "runtime_flags::qwen4_ops_are_process_local_and_independent",
                ])
                .env(CHILD, arm);
            for name in ["LINEAR", "SCAN"] {
                child.env(format!("SARAGOSSA_OPS_{name}"), olala);
                let key = format!("SARAGOSSA_QWEN4_OPS_{name}");
                child
                    .env_remove(format!("RETI_QWEN4_OPS_{name}"))
                    .env_remove(&key);
                if arm == "zero" {
                    child.env(key, "0");
                } else if arm == "both" || name.eq_ignore_ascii_case(arm) {
                    child.env(key, "1");
                }
            }
            let output = child.output()?;
            assert!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "{arm} Olala={olala}: {output:?}"
            );
        }
    }
    Ok(())
}

/// The arena spans model families. Creating it must not resolve or freeze
/// Olala's operation switches in a Flash-Next process.
#[cfg(gpu_metal)]
pub(crate) fn arena_compile_enabled() -> bool {
    #[cfg(test)]
    if let Some(ops) = OPS_OVERRIDE.get() {
        return ops.arena_compile;
    }
    static GROUPED: OnceLock<bool> = OnceLock::new();
    *GROUPED.get_or_init(|| ops_flag("SARAGOSSA_OPS_ARENA_COMPILE"))
}

/// Bound to the decoder's executor. Generic and Flash-Next executors keep
/// their own policies even if the process also loads a Qwen checkpoint.
#[cfg(gpu_metal)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct QwenOps {
    pub(crate) linear: bool,
    pub(crate) norm: bool,
    pub(crate) scan: bool,
    pub(crate) moe: bool,
    pub(crate) encode_ahead: bool,
}

#[cfg(gpu_metal)]
impl QwenOps {
    pub(crate) fn resolve() -> Self {
        Self::read(ops_flag)
    }

    fn read(enabled: impl Fn(&str) -> bool) -> Self {
        Self {
            linear: enabled("SARAGOSSA_OPS_QWEN_LINEAR"),
            norm: enabled("SARAGOSSA_OPS_QWEN_NORM"),
            scan: enabled("SARAGOSSA_OPS_QWEN_SCAN"),
            moe: enabled("SARAGOSSA_OPS_QWEN_MOE"),
            encode_ahead: enabled("SARAGOSSA_OPS_QWEN_ENCODE_AHEAD"),
        }
    }
}

#[cfg(gpu_metal)]
#[test]
fn qwen_ops_are_independent_and_off_by_default() {
    assert_eq!(QwenOps::read(|_| false), QwenOps::default());
    for name in ["LINEAR", "NORM", "SCAN", "MOE", "ENCODE_AHEAD"] {
        let ops = QwenOps::read(|key| key == format!("SARAGOSSA_OPS_QWEN_{name}"));
        assert_eq!(
            [ops.linear, ops.norm, ops.scan, ops.moe, ops.encode_ahead]
                .into_iter()
                .filter(|v| *v)
                .count(),
            1
        );
    }
}

/// Resolved only when attaching a Gemma decoder to an executor.
#[cfg(gpu_metal)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GemmaOps {
    pub(crate) linear: bool,
    pub(crate) norm: bool,
    pub(crate) window: bool,
}

#[cfg(gpu_metal)]
impl GemmaOps {
    pub(crate) fn resolve() -> Self {
        Self::read(ops_flag)
    }

    fn read(enabled: impl Fn(&str) -> bool) -> Self {
        Self {
            linear: enabled("SARAGOSSA_OPS_GEMMA_LINEAR"),
            norm: enabled("SARAGOSSA_OPS_GEMMA_NORM"),
            window: enabled("SARAGOSSA_OPS_GEMMA_WINDOW"),
        }
    }
}

#[cfg(gpu_metal)]
#[test]
fn gemma_ops_are_independent_and_off_by_default() {
    assert_eq!(GemmaOps::read(|_| false), GemmaOps::default());
    for (index, name) in ["LINEAR", "NORM", "WINDOW"].into_iter().enumerate() {
        let enabled = |key: &str| key == format!("SARAGOSSA_OPS_GEMMA_{name}");
        let ops = GemmaOps::read(enabled);
        assert_eq!(
            [ops.linear, ops.norm, ops.window],
            [index == 0, index == 1, index == 2]
        );
        assert_eq!(QwenOps::read(enabled), QwenOps::default());
    }
    assert_eq!(
        GemmaOps::read(|key| key.starts_with("SARAGOSSA_OPS_QWEN_")),
        GemmaOps::default()
    );
}

/// Independent migration switches for the three audio consumers.
#[cfg(any(
    feature = "tts",
    all(gpu_metal, any(feature = "stt", feature = "diar"))
))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AudioOps {
    pub(crate) whisper: bool,
    pub(crate) predictor: bool,
    pub(crate) cpu: bool,
}

#[cfg(any(
    feature = "tts",
    all(gpu_metal, any(feature = "stt", feature = "diar"))
))]
impl AudioOps {
    fn read(enabled: impl Fn(&str) -> bool) -> Self {
        Self {
            whisper: enabled("SARAGOSSA_OPS_WHISPER_LINEAR"),
            predictor: enabled("SARAGOSSA_OPS_TTS_PREDICTOR"),
            cpu: enabled("SARAGOSSA_OPS_AUDIO_CPU"),
        }
    }

    pub(crate) fn resolve() -> Self {
        #[cfg(all(test, gpu_metal, any(feature = "stt", feature = "tts")))]
        if let Some(ops) = AUDIO_OVERRIDE.with(Cell::get) {
            return ops;
        }
        static OPS: OnceLock<AudioOps> = OnceLock::new();
        *OPS.get_or_init(|| Self::read(ops_flag))
    }
}

#[cfg(all(test, gpu_metal, any(feature = "stt", feature = "tts")))]
thread_local! {
    static AUDIO_OVERRIDE: Cell<Option<AudioOps>> = const { Cell::new(None) };
}

#[cfg(all(test, gpu_metal, any(feature = "stt", feature = "tts")))]
pub(crate) fn with_audio_ops<T>(ops: AudioOps, run: impl FnOnce() -> T) -> T {
    with_test_override(&AUDIO_OVERRIDE, ops, run)
}

#[cfg(any(feature = "tts", all(gpu_metal, feature = "stt")))]
#[test]
fn audio_ops_are_independent_and_off_by_default() {
    assert_eq!(AudioOps::read(|_| false), AudioOps::default());
    for (i, key) in ["WHISPER_LINEAR", "TTS_PREDICTOR", "AUDIO_CPU"]
        .iter()
        .enumerate()
    {
        let ops = AudioOps::read(|k| k == format!("SARAGOSSA_OPS_{key}"));
        assert_eq!(
            [ops.whisper, ops.predictor, ops.cpu],
            [i == 0, i == 1, i == 2]
        );
    }
    assert_eq!(
        AudioOps::read(|k| k.contains("GEMMA") || k.contains("QWEN")),
        AudioOps::default()
    );
}

/// Olala migration switches. Resolve once per process, with isolated
/// thread-local overrides for comparisons of two sessions in the same test.
#[cfg(gpu_metal)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SharedOps {
    pub(crate) arena_compile: bool,
    pub(crate) expert_compile: bool,
    pub(crate) linear: bool,
    pub(crate) moe_products: bool,
    pub(crate) moe_combine: bool,
    pub(crate) moe_plan: bool,
    pub(crate) scan: bool,
    pub(crate) norm: bool,
    pub(crate) kv_ring: bool,
}

#[cfg(all(test, gpu_metal))]
thread_local! {
    static OPS_OVERRIDE: Cell<Option<SharedOps>> = const { Cell::new(None) };
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn with_shared_ops<R>(ops: SharedOps, run: impl FnOnce() -> R) -> R {
    with_test_override(&OPS_OVERRIDE, ops, run)
}

/// Test-only replay against a separate legacy session. Never double-encode
/// a stateful layer or read back scratch in a serving process.
#[cfg(all(test, gpu_metal))]
pub(crate) fn ops_shadow() -> bool {
    ops_flag("SARAGOSSA_OPS_SHADOW")
}

#[cfg(gpu_metal)]
pub(crate) fn shared_ops() -> SharedOps {
    #[cfg(test)]
    if let Some(ops) = OPS_OVERRIDE.with(Cell::get) {
        return ops;
    }
    static OPS: OnceLock<SharedOps> = OnceLock::new();
    // NOTE: The eight Olala-only switches default to on after bitwise identity
    // on M5; the arena switch also changes other resident models, so it stays off.
    *OPS.get_or_init(shared_ops_settings)
}

#[cfg(gpu_metal)]
pub(crate) fn shared_ops_settings() -> SharedOps {
    read_shared_ops(ops_flag)
}

#[cfg(gpu_metal)]
fn read_shared_ops(enabled: impl Fn(&str) -> bool) -> SharedOps {
    SharedOps {
        arena_compile: enabled("SARAGOSSA_OPS_ARENA_COMPILE"),
        expert_compile: enabled("SARAGOSSA_OPS_EXPERT_COMPILE"),
        linear: enabled("SARAGOSSA_OPS_LINEAR"),
        moe_products: enabled("SARAGOSSA_OPS_MOE_PRODUCTS"),
        moe_combine: enabled("SARAGOSSA_OPS_MOE_COMBINE"),
        moe_plan: enabled("SARAGOSSA_OPS_MOE_PLAN"),
        scan: enabled("SARAGOSSA_OPS_SCAN"),
        norm: enabled("SARAGOSSA_OPS_NORM"),
        kv_ring: enabled("SARAGOSSA_OPS_KV_RING"),
    }
}

#[cfg(gpu_metal)]
#[test]
fn shared_ops_switches_are_independent_and_scoped() {
    let off = SharedOps::default();
    assert_eq!(read_shared_ops(|_| false), off);
    let switches = [
        (
            "ARENA_COMPILE",
            SharedOps {
                arena_compile: true,
                ..off
            },
        ),
        (
            "EXPERT_COMPILE",
            SharedOps {
                expert_compile: true,
                ..off
            },
        ),
        (
            "LINEAR",
            SharedOps {
                linear: true,
                ..off
            },
        ),
        ("NORM", SharedOps { norm: true, ..off }),
        (
            "KV_RING",
            SharedOps {
                kv_ring: true,
                ..off
            },
        ),
        ("SCAN", SharedOps { scan: true, ..off }),
        (
            "MOE_PLAN",
            SharedOps {
                moe_plan: true,
                ..off
            },
        ),
        (
            "MOE_PRODUCTS",
            SharedOps {
                moe_products: true,
                ..off
            },
        ),
        (
            "MOE_COMBINE",
            SharedOps {
                moe_combine: true,
                ..off
            },
        ),
    ];
    with_shared_ops(off, || {
        for (suffix, expected) in switches {
            let key = format!("SARAGOSSA_OPS_{suffix}");
            let enabled = read_shared_ops(|name| name == key);
            assert_eq!(enabled, expected);
            assert_eq!(with_shared_ops(enabled, shared_ops), expected);
            assert_eq!(
                with_shared_ops(enabled, arena_compile_enabled),
                expected.arena_compile
            );
            assert_eq!(shared_ops(), off);
        }
    });
}

/// Exact Olala kernels (`SARAGOSSA_OLALA_EXACT=1`): f32 weights, sequential
/// sums and f32 order of the CPU reference, bit-identical token
/// by token. The exact profile sets this flag. It overrides every Olala
/// lever, including both fused decode kernels.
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
    *BITS.get_or_init(|| parse_olala_quant_bits(env_var("SARAGOSSA_OLALA_QUANT").as_deref()))
}

fn parse_olala_quant_bits(value: Option<&str>) -> Option<usize> {
    value
        .filter(|v| !v.trim().is_empty())
        .map(|v| v.trim().parse::<usize>().unwrap_or(usize::MAX))
        .filter(|&bits| bits != 0)
}

/// Forced Olala levers (`weights,reorg,linear,attention,geodesic,router,experts,moe_decode,mamba_decode,scan,grouped_experts,attention_tiled`)
/// and the legacy `reductions` bundle.
/// Unset selects Xp for bf16 and `weights,reorg` for packed checkpoints.
/// A list of only `-moe_decode` and/or `-mamba_decode` removes those fusions
/// from the checkpoint default. Positive entries replace the default list.
/// An empty list starts from exact. Individual switches can still add levers.
#[cfg(gpu_metal)]
pub(crate) fn olala_fast_levers() -> Option<&'static str> {
    static LEVERS: OnceLock<Option<String>> = OnceLock::new();
    LEVERS
        .get_or_init(|| env_var("SARAGOSSA_OLALA_FAST"))
        .as_deref()
}

/// Add NAX prefill projections to the selected Olala levers, unless exact.
#[cfg(gpu_metal)]
pub(crate) fn olala_fast_linear() -> Option<TiledPrecision> {
    static LINEAR: OnceLock<Option<TiledPrecision>> = OnceLock::new();
    *LINEAR.get_or_init(|| TiledPrecision::read("SARAGOSSA_OLALA_FAST_LINEAR"))
}

/// Precision of the left operand in a tiled NAX product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(gpu_metal, test),
    derive(serde::Serialize),
    serde(rename_all = "lowercase")
)]
pub(crate) enum TiledPrecision {
    Fast,
    Precise,
}

impl TiledPrecision {
    /// Precise costs 1.2x fast on V.2 at 4096 rows (50 vs 42 ms) and keeps
    /// the KL smoke mean at or below 3.8e-4, against 1.0e-2 for fast.
    /// Xp uses precise tiled attention and both precise GEMMs. Splitting
    /// both projection and grouped expert inputs costs about
    /// 9% at 4096 prefill tokens (3030 to 2748 tok/s). Explicit fast keeps
    /// the single-plane variant available for pilot comparisons.
    pub(crate) const DEFAULT: Self = Self::Precise;

    // Each flag reads its value and emits any warning once, inside its OnceLock.
    #[cfg(gpu_metal)]
    fn read(name: &str) -> Option<Self> {
        let value = env_var(name)?;
        Self::parse(&value).unwrap_or_else(|()| {
            stderrln!(
                "saragossa: {name}={value:?} unknown (fast|precise|1|true|on|0|false|off), ignoring override"
            );
            None
        })
    }

    #[cfg(any(test, gpu_metal))]
    fn parse(value: &str) -> Result<Option<Self>, ()> {
        let value = value.trim();
        if value.eq_ignore_ascii_case("precise") {
            Ok(Some(Self::Precise))
        } else if value.eq_ignore_ascii_case("fast") {
            Ok(Some(Self::Fast))
        } else if value.is_empty() {
            Ok(None)
        } else {
            env_flag_value(value)
                .map(|enabled| enabled.then_some(Self::DEFAULT))
                .ok_or(())
        }
    }
}

/// Tile multi-row attention independently of the online decode lever.
/// `fast` and `precise` also select the variant for a forced `attention_tiled`.
#[cfg(gpu_metal)]
pub(crate) fn olala_fast_attention_tiled() -> Option<TiledPrecision> {
    static TILED: OnceLock<Option<TiledPrecision>> = OnceLock::new();
    *TILED.get_or_init(|| TiledPrecision::read("SARAGOSSA_OLALA_FAST_ATTENTION_TILED"))
}

#[test]
fn olala_tiled_precision_preserves_boolean_switch() {
    use TiledPrecision as P;
    for value in ["1", " ON ", "true"] {
        assert_eq!(P::parse(value), Ok(Some(P::Precise)));
    }
    for value in ["0", "false", "off", "", "  "] {
        assert_eq!(P::parse(value), Ok(None));
    }
    for value in ["invalid", "precsie", "2"] {
        assert_eq!(P::parse(value), Err(()));
    }
    assert_eq!(P::parse("fast"), Ok(Some(P::Fast)));
    assert_eq!(P::parse(" Precise "), Ok(Some(P::Precise)));
}

#[cfg(gpu_metal)]
#[test]
fn olala_tiled_precision_warns_once_per_flag() -> std::io::Result<()> {
    const CHILD: &str = "SARAGOSSA_TEST_OLALA_PRECISION_CHILD";
    if std::env::var_os(CHILD).is_some() {
        for _ in 0..2 {
            assert_eq!(olala_fast_linear(), None);
            assert_eq!(olala_fast_attention_tiled(), None);
            assert_eq!(olala_fast_grouped_experts(), None);
        }
        return Ok(());
    }

    // Isolate both the environment and the cached values from concurrent tests.
    let output = std::process::Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            "runtime_flags::olala_tiled_precision_warns_once_per_flag",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .env("SARAGOSSA_OLALA_FAST_LINEAR", "precsie")
        .env("SARAGOSSA_OLALA_FAST_ATTENTION_TILED", "off")
        .env("SARAGOSSA_OLALA_FAST_GROUPED_EXPERTS", "invalid")
        .output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert_eq!(
        stderr.matches("SARAGOSSA_OLALA_FAST_LINEAR=").count(),
        1,
        "{stderr}"
    );
    assert_eq!(
        stderr
            .matches("SARAGOSSA_OLALA_FAST_GROUPED_EXPERTS=")
            .count(),
        1,
        "{stderr}"
    );
    assert!(
        !stderr.contains("SARAGOSSA_OLALA_FAST_ATTENTION_TILED="),
        "{stderr}"
    );
    Ok(())
}

/// Additive boolean switches, all overridden by exact mode.
#[cfg(gpu_metal)]
pub(crate) struct OlalaSwitches {
    pub(crate) attention: bool,
    pub(crate) scan: bool,
    pub(crate) geodesic: bool,
    pub(crate) router: bool,
    pub(crate) experts: bool,
}

#[cfg(gpu_metal)]
pub(crate) fn olala_fast_switches() -> &'static OlalaSwitches {
    static SWITCHES: OnceLock<OlalaSwitches> = OnceLock::new();
    SWITCHES.get_or_init(|| OlalaSwitches {
        attention: env_flag("SARAGOSSA_OLALA_FAST_ATTENTION", false),
        scan: env_flag("SARAGOSSA_OLALA_FAST_SCAN", false),
        geodesic: env_flag("SARAGOSSA_OLALA_FAST_GEODESIC", false),
        router: env_flag("SARAGOSSA_OLALA_FAST_ROUTER", false),
        experts: env_flag("SARAGOSSA_OLALA_FAST_EXPERTS", false),
    })
}

/// Grouped NAX products for bf16 routed experts during prefill, unless exact.
#[cfg(gpu_metal)]
pub(crate) fn olala_fast_grouped_experts() -> Option<TiledPrecision> {
    static GROUPED_EXPERTS: OnceLock<Option<TiledPrecision>> = OnceLock::new();
    *GROUPED_EXPERTS.get_or_init(|| TiledPrecision::read("SARAGOSSA_OLALA_FAST_GROUPED_EXPERTS"))
}

/// Embedding IDs (u32) and query log positions (f32) each occupy a
/// separate Metal inline binding of at most 4 KiB. Admission budgets this cap.
pub(crate) const OLALA_PREFILL_MAX_ROWS: usize = 4096 / size_of::<u32>();

#[cfg(any(test, gpu_metal))]
pub(crate) const OLALA_PREFILL_DEFAULT: usize = 1024;

#[cfg(any(test, gpu_metal))]
fn olala_prefill_chunk_value(value: Option<&str>) -> usize {
    value
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(OLALA_PREFILL_DEFAULT)
        .clamp(1, OLALA_PREFILL_MAX_ROWS)
}

/// Tokens per Olala prefill command buffer (`SARAGOSSA_OLALA_PREFILL_CHUNK`,
/// default 1024, clamped to [1, 1024]). Use 1 for token-by-token replay.
#[cfg(gpu_metal)]
pub(crate) fn olala_prefill_chunk_tokens() -> usize {
    static CHUNK: OnceLock<usize> = OnceLock::new();
    *CHUNK.get_or_init(|| {
        olala_prefill_chunk_value(env_var("SARAGOSSA_OLALA_PREFILL_CHUNK").as_deref())
    })
}

#[test]
fn olala_prefill_chunk_defaults_and_bounds() {
    for (value, rows) in [
        (None, 1024),
        (Some("invalid"), 1024),
        (Some("0"), 1),
        (Some("1"), 1),
        (Some(" 256 "), 256),
        (Some("1024"), 1024),
        (Some("2048"), 1024),
        (Some("4096"), 1024),
    ] {
        assert_eq!(olala_prefill_chunk_value(value), rows, "{value:?}");
    }
}

/// Forced cap on the length of a flint prompt, cold prefill or extended
/// prefix (`SARAGOSSA_RUST_FLINT_PREFILL_MAX_TOKENS`), taking priority over the
/// cap derived from memory.
///
/// Without it, the cap is `(recommended Metal working set − process footprint
/// at the first prefill (weights) − 2 GiB of scratch for a chunk) /
/// bytes per token`, clamped to [4096, 262,144] (`max_position_embeddings` of
/// flint). Bytes per token: prefill f32 K/V (4 bytes) plus bf16 decode
/// arena (2 bytes), K and V, on each attention layer, i.e.
/// 49 × 2 × 512 × 6 = 301,056 bytes for flint-int4: ≈ 39 GB at 128k
/// (26 GB of f32 K/V, 13 GB of arena). With [`flint_window_kv_enabled`]
/// (default), the 35 sliding layers bounded to their window drop out of the
/// count: 14 × 2 × 512 × 6 = 86,016 bytes per token. The scratch, ≈ 0.25 MB per token
/// (activations, Q/K/V, MoE top-6 in f32), is bounded by the chunk of
/// [`prefill_resident_chunk_tokens`]: ≈ 1 GB at 4096. Measured on 2026-10-30
/// (M5 Max 128 GB): working set 115.4 GB, weights 23.7 GB, i.e. ≈ 297k, clamped
/// to 262,144; a 64 GB Mac (≈ 48 GB of working set) would land around 73k.
#[cfg(gpu_metal)]
pub(crate) fn flint_prefill_max_tokens_override() -> Option<usize> {
    static MAX: OnceLock<Option<usize>> = OnceLock::new();
    *MAX.get_or_init(|| {
        env_var("SARAGOSSA_RUST_FLINT_PREFILL_MAX_TOKENS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|max| *max > 0)
    })
}

/// Attention of the flint full layers (sinks, no window, d128) through the
/// MLX tiled Steel template (`has_sinks`, BQ32/BK16) instead of the F3 kernel
/// `attention_prefill_sink_f32`, one simdgroup per query. The sliding
/// layers keep the F3, already O(n·513). Measured on 2026-10-30 (M5 Max,
/// flint-int4, profile sections): 14 full layers 965 → 195 ms at 4k,
/// 20.3 → 3.8 s at 16k (46% of the prefill before). Outputs within 6e-8 of the F3 and
/// of the CPU (`sink_tests`). Kill-switch `SARAGOSSA_RUST_FLINT_PREFILL_STEEL=0`.
/// The NAX ([`prefill_attn_nax_sinks_enabled`]) comes before the Steel on a
/// bf16 K/V: for the naive F3 kernel with bf16 K/V, you also need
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

/// Restores the previous Gemma 4 switch at the end of a test.
#[cfg(all(test, gpu_metal))]
pub(crate) struct PrefillResidentGemma4TestOverride {
    previous: Option<bool>,
    // A local guard must not be restored by another thread.
    _thread: std::marker::PhantomData<*const ()>,
}

#[cfg(all(test, gpu_metal))]
impl Drop for PrefillResidentGemma4TestOverride {
    fn drop(&mut self) {
        PREFILL_RESIDENT_GEMMA4_TEST_OVERRIDE.with(|cell| cell.set(self.previous));
    }
}

/// Temporarily forces the Gemma 4 switch for an oracle.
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

/// Enables the Gemma 4 resident prefill.
///
/// Default ON up to 4100 tokens: same verdicts as the per-op at 1024,
/// 2048 and 4100 tokens. The top-1 failure at 4100 is pre-existing and common to
/// both paths; it remains to be handled separately, without loosening the thresholds
/// or regenerating the goldens (see docs/perf/gemma4-prefill.md).
/// Kill switch: `SARAGOSSA_RUST_PREFILL_RESIDENT=0`, for every family. The
/// deprecated `SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4=0` still restores the
/// per-op path on Gemma 4 only.
/// A resident runtime error is propagated, with no silent fallback.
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

/// Gemma 4 admission before embedding/allocation, without initializing Metal.
#[cfg(gpu_metal)]
pub(crate) fn prefill_resident_gemma4_eligible(tokens: usize) -> bool {
    prefill_resident_gemma4_enabled() && tokens <= prefill_resident_gemma4_max_tokens()
}

/// Maximum length of the Gemma 4 resident prefill, chat envelope included.
/// `SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4_MAX_TOKENS` is 4100 by default.
/// This cap bounds the allocations to the measured length, without guaranteeing
/// the numerical qualification of every prompt in this range: see
/// `docs/perf/gemma4-prefill.md`. Zero, an invalid or absent value keep
/// this bound; a positive value explicitly replaces it.
/// Beyond it, the resident path is ineligible BEFORE embedding/allocation: `Ok(None)`
/// lets the caller choose the per-op. Errors after admission propagate.
/// The resident chunking does not cover d512:
/// `SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK` does not bound these allocations.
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

/// Enables the dense MLP tail of the resident prefill (hybrid 27B `qwen3_5`).
///
/// Default ON (product decision 2026-07-04): BYTE-IDENTICAL to the per-op path
/// proven @312/524/1036 tokens (NA OFF, deterministic) after the fix of the 256
/// cap of `causal_attention_prefill` — the initial divergence came from this
/// kernel (output not written beyond seq 256), not from the dense tail. Measured
/// gain 27B: prefill @1k 29.7 → 192.4 tok/s (×6.5), @8k timeout 900 s →
/// 48.5 tok/s. Kill-switch: `SARAGOSSA_RUST_PREFILL_DENSE_RESIDENT=0`.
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
    #[cfg(all(test, gpu_metal))]
    crate::metal_backend::observer::note_read();
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_TRACE_DISPATCH_PATH", false))
}

#[cfg(any(test, gpu_metal))]
pub(crate) fn decode_profile_enabled() -> bool {
    #[cfg(all(test, gpu_metal))]
    crate::metal_backend::observer::note_read();
    #[cfg(all(gpu_metal, feature = "devtools"))]
    if let Some(trace) = pairwise::traced() {
        return trace;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DECODE_PROFILE", false))
}

#[cfg(any(test, gpu_metal))]
pub(crate) fn commit_components_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let trace = env_flag("SARAGOSSA_RUST_TRACE_COMPONENTS", false);
        if trace && decode_profile_enabled() {
            stderrln!(
                "warning: SARAGOSSA_RUST_TRACE_COMPONENTS makes SARAGOSSA_RUST_DECODE_PROFILE command buffer, wait and GPU time counters incomplete"
            );
        }
        trace
    })
}

#[test]
fn component_trace_warns_once_only_with_decode_profiling() -> std::io::Result<()> {
    const CHILD: &str = "SARAGOSSA_TEST_COMPONENT_TRACE_CHILD";
    if std::env::var_os(CHILD).is_some() {
        for _ in 0..2 {
            assert_eq!(
                commit_components_enabled(),
                env_flag("SARAGOSSA_RUST_TRACE_COMPONENTS", false)
            );
            assert_eq!(
                decode_profile_enabled(),
                env_flag("SARAGOSSA_RUST_DECODE_PROFILE", false)
            );
        }
        return Ok(());
    }
    // Each process gets fresh flag caches without mutating the test runner's environment.
    for (trace, decode, warnings) in [("0", "0", 0), ("1", "0", 0), ("0", "1", 0), ("1", "1", 1)] {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "runtime_flags::component_trace_warns_once_only_with_decode_profiling",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("SARAGOSSA_RUST_TRACE_COMPONENTS", trace)
            .env("SARAGOSSA_RUST_DECODE_PROFILE", decode)
            .output()?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        assert_eq!(
            stderr.matches("counters incomplete").count(),
            warnings,
            "{stderr}"
        );
    }
    Ok(())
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

/// Enables the process-global cache of the concatenations of resident linear weights
/// (qkv, linear-attn). **Default ON**: the concatenated buffer is a pure function
/// of the invariant source weights → memoized once instead of being re-concatenated and
/// re-uploaded at each generation (dominant cost of the MTP setup, ~1.2 s → ~0). The
/// output is byte-identical (same bytes). `SARAGOSSA_RUST_RESIDENT_CONCAT_CACHE=0`
/// restores the per-generation rebuild (circuit breaker / A/B proof).
#[cfg(gpu_metal)]
pub(crate) fn resident_concat_cache_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_RESIDENT_CONCAT_CACHE", true))
}

/// Routes the main prefill of the MTP decode (committed history) through the fused
/// resident path (the AR one) instead of the per-op `forward_prefill` loop
/// (≈ 2× slower). **Default ON**. To validate byte-identical: same tokens AND
/// unchanged acceptance (the resident hidden also serves to seed the MTP history).
/// `SARAGOSSA_RUST_MTP_PREFILL_RESIDENT=0` restores the per-op prefill (circuit breaker).
#[cfg(gpu_metal)]
pub(crate) fn mtp_prefill_resident_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_PREFILL_RESIDENT", true))
}

/// Quantified trace of the sub-stages of the MTP decode setup (prefill, resolution of the
/// weight buffers, compilation of the resident kernels, KV seed, MTP arena).
///
/// MTP Phase 2 diagnostic (time-to-first-token): separates what is
/// invariant (poolable across generations) from what depends on the prompt. Off the
/// prod path, no effect when `SARAGOSSA_RUST_MTP_SETUP_TRACE=0` (default).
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
/// Enables the aligned and tail u5 gs64 QMV kernels. Default ON;
/// `SARAGOSSA_RUST_QMV_U5=0` restores the generic QMV, like the u6 kill-switch.
/// Read once at first use. The NA prefill keeps its flag `SARAGOSSA_RUST_QMM_NA`.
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

/// Turns off for the whole process the caches carried by the shared weights.
static SHARED_MODEL_CACHES_OFF: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// `serve --engines N` (N > 1): turns off the decoder's internal prefix cache
/// (MTP, DFlash) and the TTS prefill memo. They live in the shared
/// weights: one engine would change the resumes, hence the numerical path, of
/// another. Irreversible, call before the first request.
pub fn disable_shared_model_caches() {
    SHARED_MODEL_CACHES_OFF.store(true, AtomicOrdering::Relaxed);
}

/// Is a cache carried by the shared weights (decoder prefix, TTS memo)
/// active?
#[must_use]
pub fn shared_model_caches_active() -> bool {
    #[cfg(feature = "tts")]
    let tts = tts_prefill_cache_enabled();
    #[cfg(not(feature = "tts"))]
    let tts = false;
    prefix_cache_enabled() || tts
}

/// Allows `QmmNaDequant` in the TTS talker and code_predictor.
/// `SARAGOSSA_TTS_QMM_NA_DEQUANT=1`, default OFF: bf16 rounding before GEMM
/// makes the cb0 u6 clone golden diverge. Read once at first use.
/// The LLM stays unchanged; the usual conditions, including
/// `SARAGOSSA_RUST_QMM_NA`, are still required even with this opt-in.
pub(crate) fn tts_qmm_na_dequant_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_QMM_NA_DEQUANT", false))
}

thread_local! {
    static QMM_NA_DEQUANT_ALLOWED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Restores the dequantization policy on the original thread, even on error.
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

/// Limits `QmmNaDequant` to calls encoded within this TTS scope.
/// A nested scope restores the previous policy on exit.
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

/// Memoization of the VoiceDesign prefix. Opt-in until the Metal
/// oracle is validated; `SARAGOSSA_TTS_PREFILL_CACHE=0` keeps the full prefill.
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

/// Extension of a cached prefix through the resident row path (temporary
/// arena seeded from the CPU KV) instead of the per-op forward. Kill-switch
/// `SARAGOSSA_RUST_PREFIX_EXTEND_RESIDENT=0`.
pub(super) fn prefix_extend_resident_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_PREFIX_EXTEND_RESIDENT", true))
}

/// Rows per pass of the resident extension forward (`SARAGOSSA_RUST_PREFIX_EXTEND_ROWS`,
/// default 256): bounds the scratch per layer, each pass rereads the weights.
pub(super) fn prefix_extend_rows() -> usize {
    static ROWS: OnceLock<usize> = OnceLock::new();
    *ROWS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_PREFIX_EXTEND_ROWS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|rows| *rows > 0)
            .unwrap_or(256)
    })
}

/// DFlash → MTP switch threshold (`SARAGOSSA_RUST_DFLASH_SWITCH_MIN`, tokens
/// accepted per turn on average); 0 = no switch. Read at each call: the
/// acceptance harness varies it between two runs of the same process.
#[cfg(feature = "devtools")]
pub(super) fn dflash_switch_min() -> f64 {
    crate::runtime_flags::env_var("SARAGOSSA_RUST_DFLASH_SWITCH_MIN")
        .and_then(|value| value.trim().parse::<f64>().ok())
        .unwrap_or(0.0)
}

/// Windowed attention of the DFlash drafter in rows (default);
/// `SARAGOSSA_RUST_DFLASH_WINDOWED_ROWS=0` restores the naive row-by-row
/// loop, reference for drift and throughput.
#[cfg(any(gpu_metal, feature = "devtools"))]
pub(crate) fn dflash_windowed_rows() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DFLASH_WINDOWED_ROWS", true))
}

/// DFlash drafter KV with fixed base (default ON), only if all layers
/// are windowed and their types complete. `SARAGOSSA_RUST_DFLASH_DRAFTER_BASE=0`
/// keeps the full capacity and `skip_context`. Read at each generation for
/// the full/fixed-base comparisons in the identity harnesses.
#[cfg(feature = "devtools")]
pub(crate) fn dflash_drafter_base() -> bool {
    env_flag("SARAGOSSA_RUST_DFLASH_DRAFTER_BASE", true)
}

/// DFlash 2 tree verification (`SARAGOSSA_RUST_DFLASH_TREE=B`): `B` best-first
/// nodes on the selector lattice instead of the greedy chain,
/// verified in `B + 1` rows; `0` = historical chain. `None` (variable
/// absent): default `DFLASH_TREE_DEFAULT_BUDGET` when the model supports it,
/// chain otherwise. Read at each generation; an explicit value that is invalid or outside
/// the scope is rejected before the loop.
#[cfg(feature = "devtools")]
pub(crate) fn dflash_tree_budget() -> Option<Result<usize, String>> {
    let value = crate::runtime_flags::env_var("SARAGOSSA_RUST_DFLASH_TREE")?;
    // A typo must not make us measure the chain while believing we measure
    // the tree: the invalid value is returned as is and rejected.
    Some(parse_dflash_tree_budget(&value).ok_or(value))
}

/// DFlash 2 tree budget without `SARAGOSSA_RUST_DFLASH_TREE` when sampled:
/// B = 8 keeps the 9 rows of the chain (same verification cost) and gained
/// +12 to +35% decode in pairwise (`docs/perf/mtp-pairwise.md`).
#[cfg(feature = "devtools")]
pub(crate) const DFLASH_TREE_DEFAULT_BUDGET: usize = 8;

/// Default DFlash 2 tree budget under strict verification
/// (`SARAGOSSA_RUST_VERIFY_STRICT=1`): B = 3, the fastest of the two exact
/// paths. Measured on 5 Nov 2026 (27B, ABBA, M5 Max, tok/s): B = 3 strict
/// 52.4-53.8 at 4k and 44.9-45.1 at 32k, against 39.1-39.5 and 29.6-30.1 for
/// B = 8 strict in qmv-T, and 55.1-56.5 and 50.3-51.3 for the fast default.
#[cfg(feature = "devtools")]
pub(crate) const DFLASH_TREE_STRICT_DEFAULT_BUDGET: usize = 3;

/// Default DFlash 2 tree budget in greedy on a quantized target
/// (dense MLP or MoE, non-bf16): B = 3. The 4-row verification stays on the exact
/// qmv-T; at 5 rows and more, the skinny costs ~15 ms more per turn on
/// the 27B 4 bits, which the extra nodes do not make up for. ABBA of
/// 21 Nov 2026 (M5 Max, serve, 256 tokens, tok/s B = 8 → B = 3, prompts
/// 512 / 4096 / 16384): 27B 4 bits 49.1 → 52.6, 51.3 → 50.7, 40.5 → 46.1;
/// 35B-A3B 138.6 → 145.8, 136.1 → 151.2, 104.0 → 135.2. Identical outputs in
/// md5. `SARAGOSSA_RUST_DFLASH_TREE=8` restores the old default.
#[cfg(feature = "devtools")]
pub(crate) const DFLASH_TREE_QUANT_DEFAULT_BUDGET: usize = 3;

/// Default DFlash 2 tree budget in greedy when the target MLP is
/// dense bf16: B = 4. The verification reads the bf16 weights (~54 GB on the
/// 27B) at memory throughput up to 5-6 rows, then the cost grows fast (27B BF16,
/// ms per turn: 5 rows ~105-110, 9 rows ~220). `SARAGOSSA_RUST_DFLASH_TREE=8`
/// restores the old default. Measurements: docs/perf/greedy-identity.md.
#[cfg(feature = "devtools")]
pub(crate) const DFLASH_TREE_BF16_DEFAULT_BUDGET: usize = 4;

/// DFlash 2 tree budget without `SARAGOSSA_RUST_DFLASH_TREE`, for a
/// greedy request (`greedy`, zero temperature): B = 3 in strict mode, B = 4 on a
/// dense bf16 target (`dense_bf16`), B = 3 on a quantized target; B = 8 when
/// sampled.
#[cfg(feature = "devtools")]
pub(crate) fn dflash_tree_default_budget(greedy: bool, dense_bf16: bool) -> usize {
    #[cfg(gpu_metal)]
    let strict = verify_strict_enabled();
    #[cfg(not(gpu_metal))]
    let strict = false;
    select_dflash_tree_default_budget(greedy, strict, dense_bf16)
}

/// Rule of [`dflash_tree_default_budget`] without reading the environment
/// (`strict`: `SARAGOSSA_RUST_VERIFY_STRICT=1`).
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

/// Parses `SARAGOSSA_RUST_DFLASH_TREE` (integer, whitespace ignored); `None` if
/// invalid.
#[cfg(feature = "devtools")]
pub(crate) fn parse_dflash_tree_budget(value: &str) -> Option<usize> {
    value.trim().parse::<usize>().ok()
}

/// Diagnostic off the prod path: `SARAGOSSA_RUST_DFLASH_TREE_TRACE=<path>` writes in
/// JSONL, at each resident DFlash 2 turn, the candidates and the lattice of selector
/// scores, then the generated sequence; used to estimate a tree verification
/// offline. Each generation recreates the file (under `serve`, the last request
/// wins). Absent (default): no trace, no extra computation.
#[cfg(feature = "devtools")]
pub(crate) fn dflash_tree_trace_path() -> Option<std::path::PathBuf> {
    crate::runtime_flags::env_var("SARAGOSSA_RUST_DFLASH_TREE_TRACE")
        .filter(|value| !value.trim().is_empty())
        .map(std::path::PathBuf::from)
}

/// Read a prefix cache limit before applying the caller's default. Blank
/// environment values leave lower-priority settings in effect.
///
/// # Errors
/// Rejects non-Unicode, malformed and out-of-range values.
pub fn prefix_cache_limit(name: &str) -> crate::Result<Option<usize>> {
    environment_sha256();
    // Validate the environment even when --set supplies the effective limit.
    let value = env_var_os_with(
        name,
        None,
        |key| env_var_os_exact(key).filter(|v| v.to_str().is_none_or(|s| !s.trim().is_empty())),
        profile::lookup,
    );
    let parse = |v: std::ffi::OsString| {
        v.to_str()
            .and_then(|s| s.trim().parse().ok())
            .ok_or_else(|| {
                crate::InferError::Config(format!("{name}: expected a non-negative integer"))
            })
    };
    let limit = value.map(parse).transpose()?;
    match profile::forced(name) {
        Some(forced) => parse(forced.into()).map(Some),
        None => Ok(limit),
    }
}

fn cached_prefix_limit(slot: &OnceLock<usize>, name: &str, default: usize) -> crate::Result<usize> {
    if let Some(&limit) = slot.get() {
        return Ok(limit);
    }
    let limit = prefix_cache_limit(name)?.unwrap_or(default);
    Ok(*slot.get_or_init(|| limit))
}

/// Validate and freeze all prefix cache limits before loading a model.
///
/// # Errors
/// Returns a configuration error if any limit is malformed or out of range.
pub fn validate_prefix_cache_limits() -> crate::Result<()> {
    prefix_cache_capacity()?;
    prefix_cache_max_bytes()?;
    serve_prefix_cache_bytes()?;
    Ok(())
}

pub(super) fn prefix_cache_capacity() -> crate::Result<usize> {
    static CAPACITY: OnceLock<usize> = OnceLock::new();
    cached_prefix_limit(&CAPACITY, "SARAGOSSA_RUST_PREFIX_CACHE_CAP", 4)
}

/// Prompt size from which the greedy decode switches to a resident bf16 KV
/// (`SARAGOSSA_RUST_KV_BF16_MIN_TOKENS`, 16k by default), see
/// `CausalDecoder::resident_kv_bf16`.
pub(crate) fn kv_bf16_greedy_min_tokens() -> usize {
    static TOKENS: OnceLock<usize> = OnceLock::new();
    *TOKENS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_KV_BF16_MIN_TOKENS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(16 * 1024)
    })
}

/// Does an arena whose default is bf16 (long prompt) stay dense bf16, neither
/// forced to f32 nor quantized? Condition for the prefill K/V stored as bf16.
#[cfg(gpu_metal)]
pub(crate) fn kv_bf16_dense_by_default() -> bool {
    kv_bf16_dense(true)
}

/// Default byte budget for each of the decoder and server prefix caches.
pub const DEFAULT_PREFIX_CACHE_BYTES: usize = 16 << 30;

/// Byte cap of the decoder prefix cache
/// (`SARAGOSSA_RUST_PREFIX_CACHE_BYTES`, 16 GiB by default). KV segments
/// shared between entries count once; without this cap, 4 distinct
/// 64k conversations kept ~35 GiB of f32 KV. It adds to the serve one
/// (`SARAGOSSA_SERVE_PREFIX_CACHE_BYTES`): MTP fills this cache, AR the serve
/// one, i.e. up to 32 GiB of CPU KV on a server that serves both.
pub(super) fn prefix_cache_max_bytes() -> crate::Result<u64> {
    static BYTES: OnceLock<usize> = OnceLock::new();
    Ok(cached_prefix_limit(
        &BYTES,
        "SARAGOSSA_RUST_PREFIX_CACHE_BYTES",
        DEFAULT_PREFIX_CACHE_BYTES,
    )? as u64)
}

/// Routes sampled requests (temperature > 0) to the MTP decode
/// (resident drafts with distribution, lossless accept/reject) on `serve`,
/// `run` and the CLI. On by default since 2026-10-21: 43.8 / 39.4 / 52.4
/// tok/s against 32.2 / 32.5 / 31.5 in AR (T0 / T2 / T6, T = 0.7, 27B 4 bits),
/// real oracle at T = 0.05 identical to the sampled AR. Kill-switch
/// `SARAGOSSA_RUST_MTP_SAMPLED=0`.
pub fn mtp_sampled_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_MTP_SAMPLED", true))
}

/// Speculative routing by prompt class, on by default: with a DFlash drafter
/// loaded, a greedy request whose conversation shows no sign of code
/// goes through the MTP head, the rest keeps DFlash (`crate::spec_route`).
/// Campaign of 16 November: prose +5 to +29% over DFlash alone, code unchanged within
/// ±1% (docs/perf/spec-route.md). Kill-switch `SARAGOSSA_RUST_SPEC_ROUTE=0`.
pub fn spec_route_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_SPEC_ROUTE", true))
}

/// Local directory of `multilingual-e5-small` for embedding routing
/// (`SARAGOSSA_RUST_SPEC_ROUTE_EMBED_DIR`, opt-in, never downloaded): the
/// code/prose classifier replaces the "Latin script" rule.
pub fn spec_route_embed_dir() -> Option<std::path::PathBuf> {
    env_var_os("SARAGOSSA_RUST_SPEC_ROUTE_EMBED_DIR").map(std::path::PathBuf::from)
}

/// Routes sampled requests (temperature > 0) to the DFlash drafter
/// when it is configured (`SARAGOSSA_RUST_DFLASH_DRAFT_DIR`), instead of the
/// MTP head: each verification row (chain or tree) is drawn on the GPU by
/// the AR sampler, with the randomness of the token it would produce, and the greedy
/// walk descends to the drawn child. On by default, `SARAGOSSA_RUST_DFLASH_SAMPLED=0`
/// gives sampled requests back to the MTP head.
pub fn dflash_sampled_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_DFLASH_SAMPLED", true))
}

/// Enables the block prefix cache of `saragossa serve`.
///
/// See also the independent flag for logging the prompt fingerprint.
pub fn serve_prefix_cache_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_SERVE_PREFIX_CACHE", true))
}

/// Logs the fingerprint of the prompt ids, only on explicit activation.
/// This fingerprint makes it possible to identify a known prompt; default off.
pub fn serve_log_prompt_fingerprint_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_SERVE_LOG_PROMPT_FINGERPRINT", false))
}

/// Enables the LRU model pool of `saragossa serve`.
pub fn serve_lru_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_SERVE_LRU", true))
}

/// Cap on `saragossa serve` connections being read
/// (`SARAGOSSA_SERVE_MAX_CONNECTIONS`, 64 by default). Each connection reads its
/// request in its own thread: the cap bounds the threads that a drip-feeding
/// client can pin; beyond it, the server answers 503.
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

/// Opt-in DFN3 h2c listener (`SARAGOSSA_ENHANCE_H2_ADDR`, for example
/// `127.0.0.1:8082`). No additional listening without this variable.
#[must_use]
pub fn enhance_h2_addr() -> Option<String> {
    env_var("SARAGOSSA_ENHANCE_H2_ADDR").filter(|s| !s.is_empty())
}

/// Simultaneous DFN3 streams (`SARAGOSSA_ENHANCE_MAX_STREAMS`, default 2).
/// A refused admission answers 503 without reading the body.
pub fn enhance_max_streams() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        env_var("SARAGOSSA_ENHANCE_MAX_STREAMS")
            .and_then(|v| v.trim().parse().ok())
            .filter(|n| *n > 0)
            .unwrap_or(2)
    })
}

/// Maximum inactivity per DFN3 read or write, in seconds
/// (`SARAGOSSA_ENHANCE_IDLE_TIMEOUT_SECS`, default 30). No cap on duration.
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

/// Depth of the queue of pending requests of the `saragossa serve` engine
/// thread (`SARAGOSSA_SERVE_QUEUE`, 32 by default). Inference
/// stays serial: a full queue answers 503 rather than accumulating
/// unbounded open sockets.
pub fn serve_queue_depth() -> usize {
    static DEPTH: OnceLock<usize> = OnceLock::new();
    *DEPTH.get_or_init(|| {
        env_var("SARAGOSSA_SERVE_QUEUE")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|depth| *depth > 0)
            .unwrap_or(32)
    })
}

/// Enables the multi-stream batches of `saragossa serve` (`SARAGOSSA_SERVE_BATCH=1`,
/// default OFF). Greedy streamed chat requests already queued for the same
/// dense model are decoded together by the light-batch; also requires
/// `SARAGOSSA_RUST_LIGHTBATCH_MULTI=1`, otherwise the batch would bring nothing.
pub fn serve_batch_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_SERVE_BATCH", false))
}

/// Dedicated STT and TTS lanes of `saragossa serve` (default ON):
/// `SARAGOSSA_SERVE_AUDIO_LANES=0` restores the historical serial engine, a
/// single queue and a single `ServeState` for all modalities.
pub fn serve_audio_lanes_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_SERVE_AUDIO_LANES", true))
}

/// Cap on streams of a `saragossa serve` batch
/// (`SARAGOSSA_SERVE_MAX_STREAMS`, 8 by default, at least 1). The measured gain
/// of the dense multi-stream step (×3.2 at 8 streams on the 27B) levels off beyond.
pub fn serve_max_streams() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        env_var("SARAGOSSA_SERVE_MAX_STREAMS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|max| *max > 0)
            .unwrap_or(8)
    })
}

/// Global budget of request body bytes read or waiting for the
/// `saragossa serve` engine (`SARAGOSSA_SERVE_MAX_INFLIGHT_BYTES`, 256 MiB by
/// default). Without it, 64 connections × 16 MiB of body would hold ~1 GiB;
/// beyond it, 503 before reading the body.
pub fn serve_max_inflight_bytes() -> usize {
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        env_var("SARAGOSSA_SERVE_MAX_INFLIGHT_BYTES")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(256 << 20)
    })
}

/// Enables the predictive OOM guard of `saragossa serve`.
pub fn serve_oom_guard_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| memory_guard_enabled() && env_flag("SARAGOSSA_SERVE_OOM_GUARD", true))
}

/// Enables the shared Saragossa memory guard.
pub fn memory_guard_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_MEMORY_GUARD", true))
}

/// Returns the global static memory cap, in bytes.
pub fn memory_static_cap_bytes() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_MEMORY_CAP_BYTES")
            .and_then(|value| value.trim().parse::<u64>().ok())
            .filter(|bytes| *bytes > 0)
    })
}

/// Returns the global memory margin kept outside the process.
pub fn memory_headroom_bytes() -> u64 {
    static HEADROOM: OnceLock<u64> = OnceLock::new();
    *HEADROOM.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_MEMORY_HEADROOM_BYTES")
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(2 * 1024 * 1024 * 1024)
    })
}

/// Returns the block size of the server prefix cache.
pub fn serve_prefix_block_tokens() -> usize {
    static TOKENS: OnceLock<usize> = OnceLock::new();
    *TOKENS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_SERVE_PREFIX_BLOCK_TOKENS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|tokens| *tokens > 0)
            .unwrap_or(256)
    })
}

/// Returns the byte cap of the server prefix-cache snapshots
/// (`SARAGOSSA_SERVE_PREFIX_CACHE_BYTES`, 16 GiB by default). An entry carries
/// the whole f32 KV of its prefix, ~4 GiB at 32k on the 27B: the cap in
/// blocks alone let the cache grow up to the process OOM guard.
///
/// # Errors
/// Returns a configuration error for an invalid byte cap.
pub fn serve_prefix_cache_bytes() -> crate::Result<usize> {
    static BYTES: OnceLock<usize> = OnceLock::new();
    cached_prefix_limit(
        &BYTES,
        "SARAGOSSA_SERVE_PREFIX_CACHE_BYTES",
        DEFAULT_PREFIX_CACHE_BYTES,
    )
}

/// Returns the capacity of the server prefix cache in blocks.
pub fn serve_prefix_cache_blocks() -> usize {
    static BLOCKS: OnceLock<usize> = OnceLock::new();
    *BLOCKS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_SERVE_PREFIX_CACHE_BLOCKS")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(128)
    })
}

/// Returns the per-session block cap of the prefix cache.
pub fn serve_prefix_blocks_per_session() -> usize {
    static BLOCKS: OnceLock<usize> = OnceLock::new();
    *BLOCKS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_SERVE_PREFIX_BLOCKS_PER_SESSION")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or_else(serve_prefix_cache_blocks)
    })
}

/// Returns the target number of resident models in `serve`.
pub fn serve_model_pool_size() -> usize {
    static MODELS: OnceLock<usize> = OnceLock::new();
    *MODELS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_SERVE_MODEL_POOL")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|models| *models > 0)
            .unwrap_or(2)
    })
}

/// Returns the explicit static memory cap, in bytes.
pub fn serve_memory_static_cap_bytes() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_SERVE_MEMORY_CAP_BYTES")
            .and_then(|value| value.trim().parse::<u64>().ok())
            .filter(|bytes| *bytes > 0)
    })
}

/// Returns the memory margin kept outside the process.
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
    stderrln!(
        "profile_layer norm_us={} attention_us={} tail_us={} total_us={}",
        norm.as_micros(),
        attention.as_micros(),
        tail.as_micros(),
        total_started.elapsed().as_micros()
    );
}

/// C1B diagnostic (off prod): rounds **only K** at the prefill seed (V stays
/// exact f32), to isolate the effect of key precision (→ scores) on the
/// divergence. `SARAGOSSA_RUST_KV_BF16_SIM_KONLY=1`, default OFF. To be used with
/// `SARAGOSSA_RUST_KV_BF16=0` (f32 buffers). Only rounds the seed, not the rows
/// appended in decode (negligible next to the prompt).
#[cfg(gpu_metal)]
pub(crate) fn kv_bf16_sim_konly() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag(SNAPSHOT_ABLATION_FLAGS[3], false))
}

/// C1B diagnostic (off prod): rounds **only V** at the prefill seed (K stays
/// exact f32), to isolate the effect of value precision (→ output) on the
/// divergence. `SARAGOSSA_RUST_KV_BF16_SIM_VONLY=1`, default OFF.
#[cfg(gpu_metal)]
pub(crate) fn kv_bf16_sim_vonly() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag(SNAPSHOT_ABLATION_FLAGS[4], false))
}

/// Conservative refusal of diagnostics that remove a computation or alter the seed.
/// VERIFY_SKIP is refused by presence even outside its bench scope.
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

/// Excludes warm-up prompts from snapshots on the current thread.
/// Nested scopes restore the previous state, including on error.
#[must_use]
pub struct StateSnapshotWarmup {
    previous: bool,
    // Restoration must happen on the thread that opened the scope.
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl StateSnapshotWarmup {
    /// Opens a warm-up scope with no snapshot read or write.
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

/// Directory fixed at first access; its absence does not even create the legacy alias.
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

/// Overrides outside the environment, reread only on snapshot request.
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

/// Fingerprint of the whole engine environment at first runtime access.
/// Lengths separate names/values unambiguously; the binary covers the defaults.
pub(crate) fn environment_sha256() -> &'static str {
    static HASH: OnceLock<String> = OnceLock::new();
    HASH.get_or_init(|| hash_environment(std::env::vars_os()))
}

/// Purely operational serve settings, with no effect on the content of the states.
/// Closed list (suffixes common to SARAGOSSA_ and RETI_); unknown flags,
/// batching and block geometry stay in the fingerprint out of caution.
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
            // Lossless encoding, stable on the platform of the binary, which is
            // also part of the key; no Unicode conversion, even in the filter.
            let bytes = field.as_encoded_bytes();
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        }
    }
    crate::hex(hash.finalize())
}

#[cfg(test)]
mod tests {
    static PRIORITY_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn duty_sleep_matches_share() {
        use super::duty_sleep_ns as sleep;
        assert_eq!(sleep(10_000, 100), 0);
        assert_eq!(sleep(10_000, 50), 10_000);
        assert_eq!(sleep(10_000, 25), 30_000);
        assert_eq!(sleep(10_000, 10), 90_000);
        assert_eq!(sleep(u64::MAX, 1), u64::MAX);
    }

    /// Simulates `n` command buffers of `busy` ns at share `share` with a
    /// sleep that overshoots by `over` %: returns (total sleep, owed sleep).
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
        // Without realtime, or realtime thread: the global share stays.
        assert_eq!(share(100, true, 0, 10), 100);
        assert_eq!(share(100, false, 3, 10), 100);
        // Background during realtime: the low share.
        assert_eq!(share(100, true, 1, 10), 10);
        // Composition with the automatic yielding: the minimum of the two.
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
        let _serial = PRIORITY_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        // NOTE: other tests set the global share; here only the count
        // and the thread state matter, the global share is reread.
        let base = REALTIME_ACTIVE.load(Relaxed);
        let background = BackgroundGuard::begin().expect("enabled by default");
        let before = gpu_share_generation();
        let first = RealtimeGuard::begin().expect("enabled by default");
        let second = RealtimeGuard::begin().expect("enabled by default");
        assert_eq!(REALTIME_ACTIVE.load(Relaxed), base + 2);
        assert!(effective_gpu_share() <= 10, "background throttled");
        if base == 0 {
            assert!(
                gpu_share_generation() > before,
                "wake-up on the 0 -> 1 transition"
            );
        }
        drop(second);
        assert!(effective_gpu_share() <= 10, "still a realtime request");
        // A request that panics returns its count and the thread state.
        let unwound = std::panic::catch_unwind(|| {
            let _realtime = RealtimeGuard::begin();
            let _nested = BackgroundGuard::begin();
            panic!("request failed");
        });
        assert!(unwound.is_err());
        assert_eq!(REALTIME_ACTIVE.load(Relaxed), base + 1);
        drop(first);
        assert_eq!(REALTIME_ACTIVE.load(Relaxed), base);
        drop(background);
        assert!(!super::BACKGROUND.get(), "thread state restored");
        assert_eq!(effective_gpu_share(), super::gpu_share());
    }

    #[test]
    fn duty_debt_carries_oversleep_and_bounds_it() {
        let ms = 1_000_000_u64;
        let mut duty = super::DutyDebt::default();
        let mut now = 0;
        // Share 25: 10 ms of GPU owe 30 ms; sleeping 50 ms leaves 20 ms
        // of advance, returned to the next command buffer (30 - 20 = 10 ms).
        assert_eq!(duty.plan(now, 1, 10 * ms, 25), 30 * ms);
        now += 50 * ms;
        duty.settle(now, 50 * ms, false);
        now += 10 * ms;
        assert_eq!(duty.plan(now, 1, 10 * ms, 25), 10 * ms);
        now += 10 * ms;
        duty.settle(now, 10 * ms, false);
        // Over a long sequence, the total sleep equals the owed sleep despite
        // +70% overshoot, within the last advance.
        let (slept, owed) = simulate(&mut duty, &mut now, 1, 25, 1000, 70);
        assert!(slept.abs_diff(owed) <= 250 * ms, "{slept} vs {owed}");
        // A 10 s idle only offers 250 ms of advance, and none beyond
        // expiry.
        let mut fresh = super::DutyDebt::default();
        fresh.plan(0, 1, 0, 25);
        fresh.settle(0, 10_000 * ms, false);
        assert_eq!(fresh.debt_ns, -250 * ms as i64);
        assert_eq!(fresh.plan(100 * ms, 1, 100 * ms, 25), 50 * ms);
        // Extreme timings remain bounded at 60 s.
        assert_eq!(
            super::DutyDebt::default().plan(0, 1, u64::MAX, 10),
            60_000 * ms
        );
    }

    #[test]
    fn duty_debt_pays_long_prefill_and_keeps_the_credit_bound() {
        let second = 1_000_000_000;
        let mut duty = super::DutyDebt::default();
        assert_eq!(duty.plan(4 * second, 1, 4 * second, 25), 12 * second);
        duty.settle(16 * second, 12 * second, false);
        assert_eq!(duty.debt_ns, 0);
        assert_eq!(duty.last_ns, Some(16 * second));
        assert_eq!(duty.plan(17 * second, 1, 30 * second, 25), 60 * second);
        duty.settle(78 * second, 61 * second, false);
        assert_eq!(duty.debt_ns, -250_000_000);
        // 100 ms of GPU owes 400 ms of wall at share 25; the 100 ms elapsed
        // since the settle (that command buffer) are credited, then the
        // 250 ms credit: 400 - 100 - 250 = 50 ms.
        assert_eq!(
            duty.plan(78 * second + 100_000_000, 1, 100_000_000, 25),
            50_000_000
        );
    }

    #[test]
    fn duty_debt_ttl_starts_at_the_end_of_a_long_sleep() {
        let second = 1_000_000_000;
        let mut duty = super::DutyDebt::default();
        assert_eq!(duty.plan(5 * second, 1, 5 * second, 25), 15 * second);
        duty.settle(17 * second, 12 * second, false);
        let after_sleep = duty;
        // A nonzero remainder proves the next plan did not silently expire
        // it; the 1 s of idle wall since the end of the sleep counts as
        // off-time, so 3 s owed become 2 s.
        assert_eq!(duty.plan(18 * second, 1, 0, 25), 2 * second);
        // One nanosecond past the TTL, measured from the end of the sleep,
        // the debt expires.
        let mut expired = after_sleep;
        assert_eq!(expired.plan(18 * second + 1, 1, 0, 25), 0);
    }

    #[test]
    fn duty_sleep_interrupts_on_generation_change_within_one_slice() {
        use std::cell::Cell;
        use std::time::Duration;
        let generation = Cell::new(1);
        let slept = Cell::new(Duration::ZERO);
        let mut duty = super::DutyDebt::default();
        let due = duty.plan(0, generation.get(), 4_000_000_000, 25);
        let interrupted = super::duty_sleep_with(
            due,
            |slice| {
                slept.set(slept.get() + slice);
                generation.set(2);
            },
            || generation.get() != 1,
        );
        assert!(interrupted);
        assert_eq!(slept.get(), Duration::from_millis(20));
        duty.settle(20_000_000, 20_000_000, interrupted);
        assert_eq!(duty.debt_ns, 0);
    }

    #[test]
    fn realtime_hold_interrupts_duty_sleep_within_one_slice() {
        use super::{gpu_share_generation, RealtimeGuard, REALTIME_ACTIVE};
        use std::cell::Cell;
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Duration;

        let _serial = PRIORITY_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        assert_eq!(REALTIME_ACTIVE.load(Relaxed), 0);
        let generation = Cell::new(gpu_share_generation());
        let started = Cell::new(false);
        let slept = Cell::new(Duration::ZERO);
        let mut hold = None;
        let mut duty = super::DutyDebt::default();
        let due = duty.plan(0, generation.get(), 4_000_000_000, 25);
        let interrupted = super::duty_sleep_with(
            due,
            |slice| {
                slept.set(slept.get() + slice);
                if hold.is_none() {
                    // This is the guard acquired by priority::hold_realtime.
                    // Snapshot here to ignore unrelated setting changes before the slice.
                    generation.set(gpu_share_generation());
                    hold = Some(RealtimeGuard::begin().expect("invariant: priority enabled"));
                    started.set(true);
                }
            },
            || started.get() && gpu_share_generation() != generation.get(),
        );
        assert!(
            interrupted,
            "realtime priority must change the share generation"
        );
        assert_eq!(REALTIME_ACTIVE.load(Relaxed), 1, "hold is still active");
        assert_eq!(slept.get(), Duration::from_millis(20));
        duty.settle(20_000_000, 20_000_000, interrupted);
        assert_eq!(duty.debt_ns, 0);
    }

    #[test]
    fn duty_sleep_preserves_slices_and_checks_the_final_slice() {
        use std::time::Duration;
        let mut slices = Vec::new();
        assert!(!super::duty_sleep_with(
            45_000_000,
            |slice| slices.push(slice),
            || false
        ));
        assert_eq!(slices, [20, 20, 5].map(Duration::from_millis));
        let changed = std::cell::Cell::new(false);
        assert!(super::duty_sleep_with(
            1,
            |_| changed.set(true),
            || changed.get()
        ));
        assert!(super::duty_sleep_with(
            12_000_000_000,
            |_| unreachable!("already interrupted"),
            || true
        ));
    }

    #[test]
    fn duty_request_check_is_scoped_to_the_engine_job() {
        assert!(!super::duty_request_interrupted());
        {
            let _outer = super::DutyInterruptGuard::new(|| true);
            assert!(super::duty_request_interrupted());
            {
                let _inner = super::DutyInterruptGuard::new(|| false);
                assert!(!super::duty_request_interrupted());
            }
            assert!(super::duty_request_interrupted());
        }
        assert!(!super::duty_request_interrupted());
    }

    #[test]
    fn duty_debt_credits_cpu_gaps() {
        let ms = 1_000_000_u64;
        let (busy, cpu_gap, cycles) = (10 * ms, 20 * ms, 400);
        let mut duty = super::DutyDebt::default();
        let mut now = 0;
        let mut slept_total = 0;
        for step in 0..cycles {
            now += cpu_gap + busy;
            let sleep = duty.plan(now, 1, busy, 25);
            // The first buffer has no settle reference; later buffers credit
            // their 20 ms CPU gap against the 30 ms of required off-time.
            assert_eq!(sleep, if step == 0 { 30 * ms } else { 10 * ms });
            slept_total += sleep;
            now += sleep;
            duty.settle(now, sleep, false);
        }
        assert_eq!(slept_total, (cycles + 2) * 10 * ms);
        let achieved = (cycles * busy) as f64 / now as f64;
        assert!((achieved - 0.25).abs() <= 0.01, "duty {achieved:.3}");
    }

    #[test]
    fn duty_debt_bounds_cpu_idle_credit() {
        let ms = 1_000_000_u64;
        let mut duty = super::DutyDebt::default();
        assert_eq!(duty.plan(10 * ms, 1, 10 * ms, 25), 30 * ms);
        duty.settle(40 * ms, 30 * ms, false);
        // A recent 500 ms interval owes -460 ms: keep only 250 ms of credit,
        // even after another long CPU gap without a sleep.
        for now in [540 * ms, 1040 * ms] {
            assert_eq!(duty.plan(now, 1, 10 * ms, 25), 0);
            assert_eq!(duty.debt_ns, -super::DUTY_CREDIT_MAX_NS);
            duty.settle(now, 0, false);
        }
        assert_eq!(duty.plan(1140 * ms, 1, 100 * ms, 25), 50 * ms);
    }

    #[test]
    fn duty_debt_resets_on_share_change_interruption_and_expiry() {
        let ms = 1_000_000_u64;
        let mut duty = super::DutyDebt::default();
        let mut now = 0;
        // Advance accumulated at share 25 (generation 1).
        simulate(&mut duty, &mut now, 1, 25, 10, 70);
        now += 10 * ms;
        duty.plan(now, 1, 10 * ms, 25);
        duty.settle(now + 60 * ms, 60 * ms, false);
        now += 60 * ms;
        assert!(duty.debt_ns < 0, "advance: {}", duty.debt_ns);
        // New generation (share 50, or round trip 25 -> 100 -> 25):
        // no inherited advance, the owed sleep is complete.
        assert_eq!(duty.plan(now + ms, 2, 10 * ms, 50), 10 * ms);
        duty.settle(now + 11 * ms, 10 * ms, false);
        now += 11 * ms;
        // Interrupted sleep (setting changed during the sleep): the remaining
        // debt is erased, not repaid later.
        // Advance through GPU execution before planning: elapsed time now
        // contributes to the cycle budget, rather than only testing expiry.
        now += 100 * ms;
        assert_eq!(duty.plan(now, 2, 100 * ms, 10), 900 * ms);
        duty.settle(now + 20 * ms, 20 * ms, true);
        now += 20 * ms;
        assert_eq!(duty.debt_ns, 0);
        assert_eq!(duty.plan(now + 10 * ms, 2, 10 * ms, 50), 10 * ms);
        // Advance, then more than 1 s with no throttled command buffer (new request):
        // expired.
        duty.settle(now + 40 * ms, 30 * ms, false);
        now += 40 * ms;
        assert!(duty.debt_ns < 0);
        now += 1_001 * ms;
        assert_eq!(duty.plan(now, 2, 10 * ms, 50), 10 * ms);
        // The same delay without exceeding expiry keeps the debt.
        duty.settle(now + 30 * ms, 30 * ms, false);
        now += 30 * ms + 999 * ms;
        assert_eq!(duty.plan(now, 2, 10 * ms, 50), 0);
    }

    /// Literal values of the default DFlash tree budget: a constant regression
    /// (for example 8 instead of 3) must fail here.
    #[test]
    #[cfg(feature = "devtools")]
    fn dflash_tree_default_budget_literals() {
        use super::select_dflash_tree_default_budget as select;
        assert_eq!(select(true, false, false), 3, "greedy, quantized target");
        assert_eq!(select(true, false, true), 4, "greedy, dense bf16 target");
        assert_eq!(select(false, false, false), 8, "sampled, quantized");
        assert_eq!(select(false, false, true), 8, "sampled, bf16");
        assert_eq!(select(false, true, true), 8, "sampled, strict");
        assert_eq!(select(true, true, false), 3, "greedy strict, quantized");
        assert_eq!(select(true, true, true), 3, "greedy strict, bf16");
        assert_eq!(super::parse_dflash_tree_budget(" 8 "), Some(8));
        assert_eq!(super::parse_dflash_tree_budget("huit"), None);
    }

    #[test]
    fn prefix_cache_caps_share_strict_parsing() -> std::io::Result<()> {
        const CHILD: &str = "PREFIX_CACHE_CAPS_CHILD";
        const NAMES: [&str; 3] = [
            "SARAGOSSA_RUST_PREFIX_CACHE_CAP",
            "SARAGOSSA_RUST_PREFIX_CACHE_BYTES",
            "SARAGOSSA_SERVE_PREFIX_CACHE_BYTES",
        ];
        if let Ok(value) = std::env::var(CHILD) {
            let caps = [
                super::prefix_cache_capacity().map(|n| n as u64),
                super::prefix_cache_max_bytes(),
                super::serve_prefix_cache_bytes().map(|n| n as u64),
            ];
            for ((name, cap), default) in NAMES.into_iter().zip(caps).zip([4, 16 << 30, 16 << 30]) {
                match value.trim() {
                    "" => assert_eq!(cap.unwrap(), default),
                    "0" => assert_eq!(cap.unwrap(), 0),
                    _ => assert!(matches!(
                        cap,
                        Err(crate::InferError::Config(message)) if message.contains(name)
                    )),
                }
            }
            return Ok(());
        }
        // Each case needs fresh OnceLocks and an isolated environment.
        for value in ["", " \t", " 0 ", "bad", "-1", "18446744073709551616"] {
            let mut child = std::process::Command::new(std::env::current_exe()?);
            child.args([
                "--exact",
                "runtime_flags::tests::prefix_cache_caps_share_strict_parsing",
            ]);
            for name in NAMES {
                child
                    .env(name, value)
                    .env_remove(super::legacy_alias(name).unwrap());
            }
            let output = child.env(CHILD, value).output()?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        Ok(())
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
        // Each process isolates the OnceLocks and the environment, without a GPU.
        for (value, enabled) in [(None, true), (Some("1"), true), (Some("0"), false)] {
            let mut command = std::process::Command::new(
                std::env::current_exe().expect("invariant: test binary"),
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
            let output = command.output().expect("invariant: test subprocess");
            let stdout = String::from_utf8_lossy(&output.stdout);
            // A stale --exact filter would run 0 tests with a zero exit code.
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
            panic!("early exit from the TTS scope");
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
    fn moe_ablation_flags_cache_booleans_and_legacy_aliases() -> std::io::Result<()> {
        const CHILD: &str = "MOE_ABLATION_CACHE_CHILD";
        if let Ok(expected) = std::env::var(CHILD) {
            let expected = expected == "true";
            assert_eq!(moe_coop_skip_gemm(), expected);
            assert_eq!(moe_coop_skip_shared(), expected);
            assert_eq!(
                state_snapshot_ablation(),
                expected.then_some(SNAPSHOT_ABLATION_FLAGS[0])
            );
            for flag in &SNAPSHOT_ABLATION_FLAGS[..2] {
                std::env::set_var(flag, if expected { "0" } else { "1" });
            }
            assert_eq!(moe_coop_skip_gemm(), expected);
            assert_eq!(moe_coop_skip_shared(), expected);
            return Ok(());
        }
        let binary = std::env::current_exe()?;
        for (value, expected) in [
            (None, false),
            (Some(""), false),
            (Some("0"), false),
            (Some("false"), false),
            (Some("1"), true),
            (Some("on"), true),
        ] {
            for legacy in [false, true] {
                let mut command = std::process::Command::new(&binary);
                command
                    .args([
                        "--exact",
                        "runtime_flags::tests::moe_ablation_flags_cache_booleans_and_legacy_aliases",
                    ])
                    .env(CHILD, expected.to_string());
                for flag in SNAPSHOT_ABLATION_FLAGS {
                    command
                        .env_remove(flag)
                        .env_remove(flag.replacen("SARAGOSSA_", "RETI_", 1));
                }
                for flag in &SNAPSHOT_ABLATION_FLAGS[..2] {
                    let alias = flag.replacen("SARAGOSSA_", "RETI_", 1);
                    if let Some(value) = value {
                        command.env(if legacy { alias.as_str() } else { *flag }, value);
                    }
                }
                let output = command.output()?;
                assert!(
                    output.status.success(),
                    "value={value:?}, legacy={legacy}\n{}\n{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
        }
        Ok(())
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
        // A name outside the canonical prefix has no alias: it is read as is.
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
        // A fresh process per case avoids sharing the OnceLocks or
        // modifying the global environment of the other GPU oracles.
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

    // Env tests go through `test_support::env_guard`: single lock,
    // restored on exit.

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
        // The warning must stay a deprecation signal, not noise
        // repeated on every read: a decode loop reads these flags often.
        assert!(claim_legacy_warning("RETI_TEST_UNIQUE"));
        assert!(!claim_legacy_warning("RETI_TEST_UNIQUE"));
        assert!(claim_legacy_warning("RETI_TEST_AUTRE"));
    }
}

/// Options of the second SSD level of `serve`, disabled without an explicit directory.
/// `SARAGOSSA_SERVE_PREFIX_SSD_DIR` designates a dedicated private directory;
/// `SARAGOSSA_SERVE_PREFIX_SSD_GIB` bounds the persistent bytes (32 GiB by default).
/// The RAM staging has its own cap, see [`serve_prefix_ssd_staging_bytes`]. Short prefixes, up to
/// `SARAGOSSA_SERVE_PREFIX_SSD_PRIORITY_TOKENS` (4096), are evicted after the
/// others; each class follows an LRU. No priority is received from the network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServePrefixSsdOptions {
    /// Private directory under operator control.
    pub directory: Option<std::path::PathBuf>,
    /// Disk budget in whole GiB, strictly positive.
    pub gib: u64,
    /// Maximum length of priority prefixes; zero disables the priority.
    pub priority_tokens: usize,
}
impl ServePrefixSsdOptions {
    /// Reads the options; a malformed value is rejected, never ignored.
    ///
    /// # Errors
    /// Returns an error for an invalid, zero or too large integer.
    pub fn from_env() -> crate::Result<Self> {
        let number = |name: &str, default: u64| -> crate::Result<u64> {
            env_var(name).map_or(Ok(default), |value| {
                value
                    .parse()
                    .map_err(|_| crate::InferError::Config(format!("{name}: invalid integer")))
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
            .map_err(|_| crate::InferError::Config("SSD priority too large".into()))?,
        };
        options.bytes()?;
        Ok(options)
    }
    /// Converts the budget to bytes without overflow.
    ///
    /// # Errors
    /// Rejects zero and capacity overflows.
    pub fn bytes(&self) -> crate::Result<u64> {
        self.gib
            .checked_mul(1024 * 1024 * 1024)
            .filter(|&bytes| bytes > 0)
            .ok_or_else(|| crate::InferError::Config("invalid SSD budget".into()))
    }
}

/// RAM cap for SSD staging, independent of the disk: a quarter of the minimum
/// of physical RAM and the explicit `serve` memory budget (512 MiB if both
/// are unknown). `SARAGOSSA_SERVE_PREFIX_SSD_STAGING_MIB` replaces it, in MiB.
/// The memory guard separately checks the current footprint before any copy.
///
/// # Errors
/// Rejects a zero, malformed value or one exceeding the capacity in bytes.
pub fn serve_prefix_ssd_staging_bytes() -> crate::Result<u64> {
    let value = env_var("SARAGOSSA_SERVE_PREFIX_SSD_STAGING_MIB");
    prefix_ssd_staging_bytes(
        value.as_deref(),
        crate::memory_guard::host_memory_bytes(),
        serve_memory_static_cap_bytes(),
    )
}

/// Resolves the cap without accessing the environment or probing the machine.
pub(crate) fn prefix_ssd_staging_bytes(
    explicit_mib: Option<&str>,
    host_bytes: Option<u64>,
    serve_cap_bytes: Option<u64>,
) -> crate::Result<u64> {
    let Some(value) = explicit_mib else {
        // A single copy in flight: reserving at most a quarter of the base budget
        // leaves the majority to the weights, the active cache and the decoding.
        return Ok(host_bytes
            .into_iter()
            .chain(serve_cap_bytes)
            .min()
            .map_or(512 << 20, |bytes| (bytes / 4).max(1)));
    };
    let mib = value
        .parse::<u64>()
        .map_err(|_| crate::InferError::Config("SSD staging: invalid integer".into()))?;
    mib.checked_mul(1 << 20)
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| crate::InferError::Config("SSD staging: invalid cap".into()))
}

/// Sampled frame of the TTS code predictor in one command buffer: projection,
/// 15 heads, top-k/top-p draw and embedding gather on the GPU, a single
/// readback per frame. Default ON; `SARAGOSSA_TTS_CP_FUSED=0` restores the
/// step-by-step path (CPU projection and draw). No effect on greedy.
#[cfg(feature = "tts")]
pub(crate) fn tts_cp_fused_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_CP_FUSED", true))
}

/// Code predictor layers in 8 dispatches in the fused frame (concatenated
/// QKV, norm+RoPE of Q and K with K/V append, gate+up+SwiGLU and
/// down+residual u6). Outputs bit-identical to the general path. Default ON;
/// `SARAGOSSA_TTS_CP_FUSED_KERNELS=0` restores the 16 dispatches per layer.
#[cfg(feature = "tts")]
pub(crate) fn tts_cp_fused_kernels_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_CP_FUSED_KERNELS", true))
}

/// Fused dispatches of the TTS frame, bit-identical: q, k and v not
/// concatenated into a single u6 qmv (three dispatches → one, talker included) and
/// bias of the code predictor projection in its qmv. Default ON;
/// `SARAGOSSA_TTS_MERGED_DISPATCHES=0` restores the separate dispatches.
#[cfg(feature = "tts")]
pub(crate) fn tts_merged_dispatches_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_MERGED_DISPATCHES", true))
}

/// TTS talker layers in the same fused 8-dispatch layer as the
/// code predictor (concatenated QKV copied once, ~190 MB in u6 on the 1.7B).
/// Outputs bit-identical to the general path. Default ON;
/// `SARAGOSSA_TTS_TALKER_FUSED_KERNELS=0` restores the 16 dispatches per layer.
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
    /// Layers encoded by the fused TTS path on this thread, to prove
    /// that a test really compares two distinct paths.
    pub(crate) static TTS_FUSED_LAYER_ENCODES: Cell<usize> = const { Cell::new(0) };
}

/// Forces the talker layers on this thread, then restores the previous setting.
#[cfg(all(test, gpu_metal, feature = "tts"))]
pub(crate) fn with_tts_talker_fused_kernels_override<R>(
    enabled: bool,
    run: impl FnOnce() -> R,
) -> R {
    with_test_override(&TTS_TALKER_FUSED_KERNELS_TEST_OVERRIDE, enabled, run)
}

/// Streaming TTS codec on a dedicated thread, overlapping the generation
/// of the following frames; pending batches are merged when the codec
/// falls behind. Default ON; `SARAGOSSA_TTS_CODEC_OVERLAP=0` restores
/// synchronous decoding in the frame callback. PCM identical by causality.
#[cfg(feature = "tts")]
pub(crate) fn tts_codec_overlap_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_CODEC_OVERLAP", true))
}

/// Prefix of the TTS codec (RVQ projections, `pre_conv`, `pre_transformer`,
/// upsampling) on GPU, in the command buffer of the `decoder.decoder` section.
/// The CPU only keeps the sum of the RVQ embeddings. Gap to the CPU prefix measured
/// by `codec_gpu_prefix_matches_cpu_prefix`. Default ON;
/// `SARAGOSSA_TTS_CODEC_GPU_PREFIX=0` restores the CPU prefix (oracle).
#[cfg(feature = "tts")]
pub(crate) fn tts_codec_gpu_prefix_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_CODEC_GPU_PREFIX", true))
}

/// GPU TTS codec convolutions in tiles (implicit im2col in threadgroup
/// memory, conv2 + residual join fused) instead of the one-thread-per-output
/// gather kernel. Same accumulation order per output: PCM bit-identical
/// (`codec_gpu_tiled_conv_matches_gather`). Default ON;
/// `SARAGOSSA_TTS_CODEC_CONV_TILED=0` restores the gather kernel.
#[cfg(feature = "tts")]
pub(crate) fn tts_codec_conv_tiled_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_CODEC_CONV_TILED", true))
}

/// GPU TTS draw: exact partial selection of the first 64 ranks (sort
/// by blocks of 64 then merges) instead of the full bitonic sort, when
/// `top_k <= 64`. Same ranks bit for bit. Default ON;
/// `SARAGOSSA_TTS_SAMPLER_TOPK=0` restores the full sort.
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

/// Forces the partial selection of the TTS draw during `work` (oracles).
#[cfg(all(test, feature = "tts"))]
pub(crate) fn with_tts_sampler_partial_topk<T>(enabled: bool, work: impl FnOnce() -> T) -> T {
    let previous = TTS_SAMPLER_TOPK_OVERRIDE.with(|flag| flag.replace(Some(enabled)));
    let out = work();
    TTS_SAMPLER_TOPK_OVERRIDE.with(|flag| flag.set(previous));
    out
}

/// GPU top-k/top-p sampler: simdgroup sweep (`sample_topk_scan_*`, 8192
/// logits per threadgroup, merge in one simdgroup) instead of the 20 reductions
/// per block of 256 and the serial merge. Same sorted top-k, hence same
/// token; a NaN, infinite or -FLT_MAX logit hands control back to the historical
/// kernels on the GPU. Default ON; `SARAGOSSA_GPU_SAMPLER_TOPK_SCAN=0`
/// restores the historical path (old name `SARAGOSSA_SAMPLER_TOPK_SCAN`).
///
/// Contract: regularity is judged on the ranked value, hence AFTER the
/// softcap (`cap * tanh(x / cap)`), like the historical path that ranks
/// the capped logits. A raw ±inf becomes ±cap, finite, and stays on the
/// sweep; a NaN stays NaN and falls back. Without softcap, the ranked value
/// is the raw logit.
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

/// Forces the sweep of the GPU top-k sampler during `work` (oracles).
#[cfg(test)]
pub(crate) fn with_sampler_topk_scan<T>(enabled: bool, work: impl FnOnce() -> T) -> T {
    let previous = SAMPLER_TOPK_SCAN_OVERRIDE.with(|flag| flag.replace(Some(enabled)));
    let out = work();
    SAMPLER_TOPK_SCAN_OVERRIDE.with(|flag| flag.set(previous));
    out
}

/// CPU top-k draw: selection of the first `k` ranks in one sweep of the
/// probabilities (threshold on the `total_cmp` key of the k-th) instead of
/// `select_nth_unstable` over 248k pairs. `by_rank` is a strict total order:
/// same ranks, same order, bit for bit. Default ON;
/// `SARAGOSSA_CPU_SAMPLER_TOPK_SCAN=0` restores the historical selection (old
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

/// Forces the top-k selection by sweep during `work` (oracles).
#[cfg(test)]
pub(crate) fn with_sampling_topk_scan<T>(enabled: bool, work: impl FnOnce() -> T) -> T {
    let previous = SAMPLING_TOPK_SCAN_OVERRIDE.with(|flag| flag.replace(Some(enabled)));
    let out = work();
    SAMPLING_TOPK_SCAN_OVERRIDE.with(|flag| flag.set(previous));
    out
}

/// Enables the TTS memory measurements, separate from the latency measurements.
#[cfg(feature = "tts")]
pub(crate) fn tts_memory_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_TTS_MEMORY_PROFILE", false))
}

/// Launches the external `footprint` probe at each new phase of the memory profile.
#[cfg(feature = "tts")]
pub(crate) fn tts_memory_probe_enabled() -> bool {
    env_flag("SARAGOSSA_TTS_MEMORY_PROBE", false)
}

/// Avoids the CPU copy and the upload of the text table unused by the talker.
#[cfg(feature = "tts")]
pub(crate) fn tts_compact_talker_embedding_enabled() -> bool {
    env_flag("SARAGOSSA_TTS_COMPACT_TALKER_EMBEDDING", true)
}

/// Does not load the audio encoding weights in the synthesis decoder.
#[cfg(feature = "tts")]
pub(crate) fn tts_codec_decoder_only_enabled() -> bool {
    env_flag("SARAGOSSA_TTS_CODEC_DECODER_ONLY", true)
}

/// Rereads the CPU weights of the codec at first use after the Metal upload.
#[cfg(feature = "tts")]
pub(crate) fn tts_codec_lazy_cpu_enabled() -> bool {
    env_flag("SARAGOSSA_TTS_CODEC_LAZY_CPU", true)
}

/// Forces the historical TTS greedy decoding for the oracles.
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
