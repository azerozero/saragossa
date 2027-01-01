//! Shared with the standalone menu, which does not link the engine.

/// Reads only the requested name, with no alias or warning.
///
/// Preserves the contract of settings that never accepted a legacy prefix.
pub fn env_var_exact(name: &str) -> Option<String> {
    std::env::var(name).ok()
}
