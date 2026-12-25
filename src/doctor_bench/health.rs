//! Lightweight host probes and pure doctor check construction.

use std::io;
use std::path::{Path, PathBuf};

use saragossa::runtime_flags::DiagnosticSettings;
use serde_json::{json, Value};

use super::{command_stdout, flag_text, format_bytes, host_memory_bytes, macos_version};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Status {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug)]
pub(super) struct Check {
    pub status: Status,
    pub name: String,
    pub detail: String,
}

impl Check {
    pub fn new(status: Status, name: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            status,
            name: name.into(),
            detail: detail.into(),
        }
    }

    pub fn symbol(&self) -> &'static str {
        match self.status {
            Status::Pass => "✓",
            Status::Warn => "⚠",
            Status::Fail => "✗",
        }
    }

    pub fn json(&self) -> Value {
        let result = match self.status {
            Status::Pass => "pass",
            Status::Warn => "warn",
            Status::Fail => "fail",
        };
        json!({
            "status": self.symbol(),
            "result": result,
            "name": self.name,
            "detail": self.detail,
        })
    }
}

pub(super) struct MachineInfo {
    pub metal: Result<String, String>,
    pub os: Option<String>,
    pub chip: Option<String>,
    pub memory: Option<u64>,
    pub cache_dir: Result<PathBuf, String>,
    pub disk_space: Result<u64, String>,
    pub token_present: bool,
}

impl MachineInfo {
    pub fn collect() -> Self {
        let cache_dir =
            crate::hf_resolve::hf_cache_dir_from_env().map_err(|error| error.to_string());
        let disk_space = match &cache_dir {
            Ok(path) => cache_disk_space(path).map_err(|error| error.to_string()),
            Err(error) => Err(error.clone()),
        };
        let token_present =
            crate::hf_resolve::hf_token_present(cache_dir.as_ref().ok().map(PathBuf::as_path));
        Self {
            metal: metal_device(),
            os: macos_version(),
            chip: command_stdout("sysctl", &["-n", "machdep.cpu.brand_string"])
                .map(|name| name.trim().to_string()),
            memory: host_memory_bytes().filter(|bytes| *bytes > 0),
            cache_dir,
            disk_space,
            token_present,
        }
    }

    pub fn checks(&self) -> Vec<Check> {
        let mut checks = vec![match &self.metal {
            Ok(name) => Check::new(
                Status::Pass,
                "backend rust-metal",
                format!("Metal device: {name}; shader compilation and GPU execution not tested"),
            ),
            Err(error) => Check::new(Status::Fail, "backend rust-metal", error),
        }];
        checks.push(match &self.os {
            Some(version) if !version.is_empty() => {
                Check::new(Status::Pass, "OS", format!("macOS {version}"))
            }
            _ => Check::new(
                Status::Fail,
                "OS",
                "Cannot read macOS version; run sw_vers -productVersion on macOS.",
            ),
        });
        checks.push(match &self.chip {
            Some(chip) if chip.starts_with("Apple") => Check::new(Status::Pass, "chip", chip),
            chip => Check::new(
                Status::Fail,
                "chip",
                format!(
                    "{}; use an Apple Silicon Mac for the Metal backend.",
                    chip.as_deref().unwrap_or("Chip unavailable")
                ),
            ),
        });
        checks.push(match self.memory.filter(|bytes| *bytes > 0) {
            Some(bytes) => Check::new(
                Status::Pass,
                "memory",
                format!("Unified memory: {}", format_bytes(bytes)),
            ),
            None => Check::new(
                Status::Fail,
                "memory",
                "Cannot read memory size; check sysctl -n hw.memsize.",
            ),
        });
        checks.push(match &self.cache_dir {
            Ok(path) => Check::new(Status::Pass, "HF cache", path.display().to_string()),
            Err(error) => Check::new(
                Status::Fail,
                "HF cache",
                format!("{error}; set HF_HUB_CACHE or HF_HOME."),
            ),
        });
        checks.push(match &self.disk_space {
            Ok(bytes) if *bytes > 0 => Check::new(
                Status::Pass,
                "HF cache disk space",
                format!(
                    "{} available on the cache filesystem; download size not checked",
                    format_bytes(*bytes)
                ),
            ),
            Ok(_) => Check::new(
                Status::Fail,
                "HF cache disk space",
                "No space available; free disk space or set HF_HUB_CACHE to another volume.",
            ),
            Err(error) => Check::new(
                Status::Fail,
                "HF cache disk space",
                format!("{error}; check cache directory access or set HF_HUB_CACHE."),
            ),
        });
        checks.push(if self.token_present {
            Check::new(Status::Pass, "HF token", "Present; authentication not tested")
        } else {
            Check::new(Status::Warn, "HF token", "Absent; optional for public/local models. Set HF_TOKEN for gated or private repositories.")
        });
        checks
    }
}

fn metal_device() -> Result<String, String> {
    #[cfg(gpu_metal)]
    {
        metal::Device::system_default()
            .map(|device| device.name().to_string())
            .ok_or_else(|| {
                "No Metal device found; use a Metal-capable Apple Silicon Mac.".to_string()
            })
    }
    #[cfg(not(gpu_metal))]
    {
        Err(
            "Metal backend not compiled in; install a build with the metal feature on macOS."
                .to_string(),
        )
    }
}

/// A fresh installation need not have created its cache directory yet.
fn cache_disk_space(path: &Path) -> io::Result<u64> {
    let mut ancestor = path;
    loop {
        let probe = if ancestor.as_os_str().is_empty() {
            Path::new(".")
        } else {
            ancestor
        };
        match std::fs::metadata(probe) {
            Ok(metadata) if metadata.is_dir() => {
                // Reading the directory also detects inaccessible existing caches.
                let _entries = std::fs::read_dir(probe)?;
                return fs2::available_space(probe);
            }
            Ok(_) => {
                return Err(io::Error::other(format!(
                    "{} is not a directory",
                    probe.display()
                )))
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                ancestor = ancestor.parent().ok_or(error)?;
            }
            Err(error) => return Err(error),
        }
    }
}

pub(super) fn runtime_checks(
    settings: &saragossa::Result<DiagnosticSettings>,
    macos: Option<&str>,
) -> Vec<Check> {
    let mut checks = Vec::new();
    if let Some(metal) = super::metal_settings(settings) {
        let na_os = macos
            .and_then(|version| version.split('.').next()?.parse::<u64>().ok())
            .is_some_and(|major| major >= 26);
        checks.push(Check::new(
            Status::Warn,
            "NA matmul2d",
            format!(
                "SARAGOSSA_RUST_QMM_NA={}; macOS 26+={na_os}; device/model eligibility not tested",
                flag_text(metal.qmm_na)
            ),
        ));
        for (name, detail) in [
            (
                "resident full decode",
                format!(
                    "full={}, linear={}",
                    flag_text(metal.resident_full),
                    flag_text(metal.resident_linear)
                ),
            ),
            (
                "resident prefill",
                format!(
                    "SARAGOSSA_RUST_PREFILL_RESIDENT={}",
                    flag_text(metal.resident_prefill)
                ),
            ),
            (
                "sampler GPU",
                format!(
                    "SARAGOSSA_RUST_GPU_SAMPLER={}",
                    flag_text(metal.gpu_sampler)
                ),
            ),
            (
                "light-batch",
                format!(
                    "qmm2={}, moe2={}",
                    flag_text(metal.lightbatch_qmm2),
                    flag_text(metal.lightbatch_moe2)
                ),
            ),
        ] {
            checks.push(Check::new(
                Status::Pass,
                name,
                format!("{detail} (runtime setting; model eligibility not tested)"),
            ));
        }
        checks.push(Check::new(
            Status::Warn,
            "bf16 Metal",
            "Device and kernel support not tested; no shaders compiled.",
        ));
    }
    checks.push(match settings {
        Ok(settings) => Check::new(
            Status::Pass,
            "prefix-cache",
            format!(
                "enabled={}, cap={} (runtime setting)",
                flag_text(settings.prefix_cache),
                settings.prefix_cache_capacity
            ),
        ),
        Err(error) => Check::new(Status::Fail, "prefix-cache", error.to_string()),
    });
    checks.push(Check::new(
        Status::Warn,
        "ANE",
        "not wired: Metal GPU/NA only for saragossa",
    ));
    checks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine() -> MachineInfo {
        MachineInfo {
            metal: Ok("Apple test GPU".to_string()),
            os: Some("26.0".to_string()),
            chip: Some("Apple test chip".to_string()),
            memory: Some(16 * 1024 * 1024 * 1024),
            cache_dir: Ok(PathBuf::from("cache/hub")),
            disk_space: Ok(1024 * 1024),
            token_present: false,
        }
    }

    #[test]
    fn missing_token_is_optional_and_no_secret_enters_the_report() {
        let mut machine = machine();
        let checks = machine.checks();
        assert!(checks.iter().all(|check| check.status != Status::Fail));
        let token = checks
            .iter()
            .find(|check| check.name == "HF token")
            .expect("invariant: token check");
        assert_eq!(token.status, Status::Warn);
        machine.token_present = true;
        let checks = machine.checks();
        let token = checks
            .iter()
            .find(|check| check.name == "HF token")
            .expect("invariant: token check");
        assert_eq!(token.json()["result"], "pass");
        assert_eq!(token.detail, "Present; authentication not tested");
    }

    #[test]
    fn machine_probe_failures_are_reported_together() {
        let mut machine = machine();
        machine.metal = Err("device missing".to_string());
        machine.os = None;
        machine.chip = None;
        machine.memory = Some(0);
        machine.cache_dir = Err("cache unavailable".to_string());
        machine.disk_space = Ok(0);
        assert_eq!(
            machine
                .checks()
                .iter()
                .filter(|check| check.status == Status::Fail)
                .count(),
            6
        );
        machine.disk_space = Err("permission denied".to_string());
        assert!(machine.checks().iter().any(
            |check| check.status == Status::Fail && check.detail.contains("permission denied")
        ));
    }

    #[test]
    fn fresh_cache_uses_existing_parent_without_creating_directories() -> io::Result<()> {
        let temp = tempfile::tempdir()?;
        let cache = temp.path().join("new/hub");
        assert!(cache_disk_space(&cache).is_ok());
        assert!(!cache.exists());
        let file = temp.path().join("file");
        std::fs::write(&file, b"")?;
        assert!(cache_disk_space(&file).is_err());
        Ok(())
    }
}
