//! Opt-in memory probes, kept separate from latency measurements.

use std::collections::HashSet;
use std::io::Write as _;
use std::sync::{Mutex, OnceLock};

pub(crate) use crate::runtime_flags::tts_memory_profile_enabled as enabled;

/// One capture per phase and per process: `footprint` disturbs timings.
/// Fields are retained bytes unless their name says otherwise.
pub(crate) fn checkpoint(phase: &'static str, fields: &[(&str, usize)]) {
    if !enabled() {
        return;
    }
    static SEEN: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let Ok(mut seen) = SEEN.get_or_init(Mutex::default).lock() else {
        return;
    };
    if !seen.insert(phase) {
        return;
    }
    drop(seen);
    let mut line = format!("tts_memory phase={phase} pid={}", std::process::id());
    #[cfg(gpu_metal)]
    if let Some(device) = metal::Device::system_default() {
        line.push_str(&format!(
            " metal_allocated={}",
            device.current_allocated_size()
        ));
    }
    for (name, bytes) in fields {
        line.push_str(&format!(" {name}={bytes}"));
    }
    stderrln!("{line}");
    if crate::runtime_flags::tts_memory_probe_enabled() {
        match std::process::Command::new("/usr/bin/footprint")
            .args(["-p", &std::process::id().to_string(), "-f", "bytes"])
            .output()
        {
            Ok(output) => {
                stderrln!("tts_memory probe={phase} status={}", output.status);
                let _ = write!(
                    std::io::stderr().lock(),
                    "{}{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            Err(error) => stderrln!("tts_memory probe={phase} error={error}"),
        }
    }
}
