//! Référence CPU f32 de la famille `olala` (OVH Olala-v1.0-mini-7A1B).
//!
//! Transcription de `modeling_olala.py` (révision HF `94836be2`, chemins
//! PyTorch purs `OLALA_TORCH_MAMBA3=1`, `OLALA_TORCH_MOE=1`, attention eager),
//! avec ou sans cache (`OlalaCache` : prefill puis decode incrémental). Les
//! chemins Metal viendront ensuite ; cette référence sert d'oracle.

mod attention;
mod forward;
mod mamba;
mod moe;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(all(test, gpu_metal))]
pub(crate) use forward::{geodesic, MixerHook};
pub use forward::{OlalaCache, OlalaLayerOutput, OlalaReference};
