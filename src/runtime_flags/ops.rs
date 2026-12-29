//! Resolve migration switches independently of model and device availability.

/// Only the eight Olala-specific paths have been promoted. The arena also
/// serves other resident models, so it keeps the opt-in default.
pub(super) fn enabled(key: &str, read: impl FnOnce(&str) -> Option<bool>) -> bool {
    let default = matches!(
        key,
        "SARAGOSSA_OPS_EXPERT_COMPILE"
            | "SARAGOSSA_OPS_LINEAR"
            | "SARAGOSSA_OPS_MOE_PRODUCTS"
            | "SARAGOSSA_OPS_MOE_COMBINE"
            | "SARAGOSSA_OPS_MOE_PLAN"
            | "SARAGOSSA_OPS_SCAN"
            | "SARAGOSSA_OPS_NORM"
            | "SARAGOSSA_OPS_KV_RING"
    );
    read(key).unwrap_or(default)
}
