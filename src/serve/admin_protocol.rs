//! Wire types shared by the server and the standalone menu client.

use serde::{Deserialize, Serialize};

/// Whole HTTP exchanges, including the response headers.
pub const MAX_REPLY: usize = 16 * 1024;
pub const MAX_METRICS: usize = 256 * 1024;
#[cfg(all(feature = "mcp", target_os = "macos"))]
pub const MAX_MENU: usize = 64 * 1024;

/// Built-in names shared with the standalone menu. The server tests these against PRESETS.
pub const PROFILES: [&str; 4] = ["exact", "fast", "low-mem", "throughput"];

#[derive(Debug, Deserialize, Serialize)]
pub struct Status {
    pub pid: u32,
    pub profile: String,
    pub active: bool,
    pub gpu_share: GpuShare,
    #[serde(default)]
    pub listen: String,
    #[serde(default)]
    pub models: Vec<Model>,
    #[serde(default)]
    pub reload_failed: bool,
    pub loaded_model: Option<String>,
    pub last_generation: Option<Generation>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Model {
    pub name: String,
    pub loaded: bool,
    pub tok_s: Option<f64>,
    pub badge: Option<String>,
    pub memory_bytes: u64,
    pub kv_bytes: u64,
    pub active_requests: usize,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct GpuShare {
    pub requested: u8,
    pub effective: u8,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Generation {
    pub model: String,
    pub tok_s: Option<f64>,
    pub badge: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SetShare {
    pub value: u8,
}
