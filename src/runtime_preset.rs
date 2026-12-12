//! Runtime presets derived from the loaded model.

use std::path::Path;
use std::sync::OnceLock;

pub use crate::runtime_flags::kernel_profile::{initialize_kernel_environment, KernelProfile};

/// Known runtime preset for a local checkpoint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuntimePreset {
    /// Stable preset name.
    pub name: &'static str,
    /// Recommended value of `SARAGOSSA_RUST_OPT_PROFILE`.
    pub opt_profile: &'static str,
    /// Recommended sampling top-p for chat paths.
    pub sampling_top_p: f32,
    /// Recommended sampling top-k for chat paths.
    pub sampling_top_k: usize,
}

const QWEN36_OQ8: RuntimePreset = RuntimePreset {
    name: "qwen36-oq8",
    opt_profile: "qwen36-oq8",
    sampling_top_p: 0.95,
    sampling_top_k: 20,
};

// The first recognized preset stays the default of legacy consumers.
// Per-model resolved profiles never read this state.
pub(crate) static LEGACY_PRESET: OnceLock<RuntimePreset> = OnceLock::new();

/// Detects the runtime preset from the model path.
#[must_use]
pub fn runtime_preset_for_model_dir(model_dir: &Path) -> Option<RuntimePreset> {
    let key = model_dir.to_string_lossy().to_ascii_lowercase();
    if key.contains("qwen3.6-35b-a3b-oq8") || key.contains("qwen3_6-35b-a3b-oq8") {
        return Some(QWEN36_OQ8);
    }
    None
}

/// Applies the first recognized preset to future `MetalExecutor::new` calls.
///
/// The compatibility state is shared across threads, without changing the environment
/// or existing executors. Explicit overrides keep priority.
/// Profiles from [`KernelProfile::for_model_dir`] stay independent of
/// this state: prefer them to load several models in the same process.
#[deprecated(
    note = "use KernelProfile::for_model_dir with MetalExecutor::new_with_kernel_profile to isolate models"
)]
#[must_use]
pub fn apply_runtime_preset_for_model_dir(model_dir: &Path) -> Option<RuntimePreset> {
    if crate::runtime_flags::env_present("SARAGOSSA_RUST_OPT_PROFILE") {
        return None;
    }
    let preset = runtime_preset_for_model_dir(model_dir)?;
    let _ = LEGACY_PRESET.get_or_init(|| preset);
    Some(preset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_qwen36_oq8_local_model_dir() {
        let preset = runtime_preset_for_model_dir(Path::new("models/Qwen3.6-35B-A3B-oQ8"))
            .expect("invariant: preset qwen36 oQ8 detecte");

        assert_eq!(preset.name, "qwen36-oq8");
        assert_eq!(preset.opt_profile, "qwen36-oq8");
        assert!((preset.sampling_top_p - 0.95).abs() < f32::EPSILON);
        assert_eq!(preset.sampling_top_k, 20);
    }

    #[test]
    fn ignores_other_qwen_models() {
        assert!(runtime_preset_for_model_dir(Path::new("models/Qwen3.6-35B-A3B-4bit")).is_none());
    }
}
