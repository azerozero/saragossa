//! Journal d'observation local pour corréler capteurs et générations.
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use super::state::ServedCompletion;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Écrit une ligne complète par événement, même avec plusieurs moteurs.
fn emit(mut row: Value) {
    row["unix_ms"] = json!(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|d| d.as_millis()));
    row["pid"] = json!(std::process::id());
    let _ = writeln!(io::stderr().lock(), "saragossa monitor {row}");
}

#[cfg(unix)]
#[allow(
    unsafe_code,
    reason = "lecture POSIX de la charge moyenne sur une minute"
)]
fn load_1m() -> Option<f64> {
    let mut load = 0.0;
    // SAFETY: un emplacement f64 aligné, initialisé et accessible en écriture pour cet appel.
    let count = unsafe { libc::getloadavg(&mut load, 1) };
    (count == 1 && load.is_finite() && load >= 0.0).then_some(load)
}

#[cfg(not(unix))]
fn load_1m() -> Option<f64> {
    None
}

pub(super) fn start() -> io::Result<()> {
    std::thread::Builder::new()
        .name("saragossa-monitor".into())
        .spawn(|| {
            #[cfg(gpu_metal)]
            let host = crate::power_mode::host_sampler();
            #[cfg(target_os = "macos")]
            let mut gpu = super::auto_yield::Sampler::new();
            loop {
                #[cfg(gpu_metal)]
                let (reading, on_ac, thermal_state) = metal::objc::rc::autoreleasepool(&host);
                #[cfg(not(gpu_metal))]
                let (reading, on_ac, thermal_state) = (
                    crate::power_mode::Reading::default(),
                    None::<bool>,
                    None::<&str>,
                );
                #[cfg(target_os = "macos")]
                let external_gpu_pct = gpu.external();
                #[cfg(not(target_os = "macos"))]
                let external_gpu_pct: Option<f64> = None;
                emit(json!({
                    "event": "host",
                    "load_1m": load_1m(),
                    "gpu_temp_c": reading.temp_c,
                    "system_w": reading.watts,
                    "on_ac": on_ac,
                    "thermal_state": thermal_state,
                    "external_gpu_pct": external_gpu_pct,
                    "process_memory_bytes": saragossa::memory_guard::process_footprint_bytes(),
                }));
                std::thread::sleep(Duration::from_secs(1));
            }
        })?;
    ENABLED.store(true, Ordering::Relaxed);
    Ok(())
}

fn rate(tokens: usize, duration: Duration) -> Option<f64> {
    (!duration.is_zero()).then(|| tokens as f64 / duration.as_secs_f64())
}

pub(super) fn generation(result: &ServedCompletion) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let timing = result.timings;
    emit(json!({
        "event": "generation",
        "model": result.model,
        "prompt_tokens": result.prompt_tokens,
        "reused_prefix_tokens": result.reused_prefix_tokens,
        "output_tokens": result.usage.completion_tokens(),
        "prefill_ms": timing.prefill.as_secs_f64() * 1000.0,
        "decode_tokens": timing.decode_tokens,
        "decode_ms": timing.decode.as_secs_f64() * 1000.0,
        "total_ms": result.total.as_secs_f64() * 1000.0,
        "decode_tok_s": rate(timing.decode_tokens, timing.decode),
        "generation_tok_s": rate(result.usage.completion_tokens(), result.total),
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::args::ServeArgs;

    #[test]
    fn monitor_is_opt_in() {
        let args = ["--model", "demo=/demo"].map(String::from);
        assert!(!ServeArgs::parse(args.clone()).expect("arguments").monitor);
        let monitored = args.into_iter().chain(["--monitor".into()]);
        assert!(ServeArgs::parse(monitored).expect("arguments").monitor);
    }

    #[test]
    fn rate_uses_the_measured_interval() {
        assert_eq!(rate(3, Duration::from_millis(250)), Some(12.0));
        assert_eq!(rate(0, Duration::from_secs(1)), Some(0.0));
        assert_eq!(rate(3, Duration::ZERO), None);
    }
}
