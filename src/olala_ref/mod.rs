//! f32 CPU reference of the `olala` family (OVH Olala-v1.0-mini-7A1B).
//!
//! Transcription of `modeling_olala.py` (HF revision `94836be2`, pure PyTorch
//! paths `OLALA_TORCH_MAMBA3=1`, `OLALA_TORCH_MOE=1`, eager attention), with
//! or without cache (`OlalaCache`: prefill then incremental decode). The Metal
//! paths come later; this reference serves as the oracle.

mod attention;
mod forward;
mod mamba;
mod moe;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(all(test, gpu_metal))]
pub(crate) use forward::{geodesic, MixerHook};
pub use forward::{OlalaCache, OlalaCacheMode, OlalaLayerOutput, OlalaReference};
