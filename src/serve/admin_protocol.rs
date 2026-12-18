//! Wire types shared by the server and the standalone menu client.

use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, Serialize)]
pub struct Status {
    pub pid: u32,
    pub profile: String,
    pub active: bool,
    pub gpu_share: GpuShare,
    pub loaded_model: Option<String>,
    pub last_generation: Option<Generation>,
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
