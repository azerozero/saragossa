//! Référence CPU f32 de la famille `olala` (OVH Olala-v1.0-mini-7A1B).
//!
//! Transcription de `modeling_olala.py` (révision HF `94836be2`, chemins
//! PyTorch purs `OLALA_TORCH_MAMBA3=1`, `OLALA_TORCH_MOE=1`, attention eager),
//! sans cache : passage unique sur toute la séquence. Le decode incrémental et
//! les chemins Metal viendront ensuite ; cette référence sert d'oracle.

mod attention;
mod forward;
mod mamba;
mod moe;

#[cfg(test)]
mod tests;

pub use forward::{OlalaLayerOutput, OlalaReference};
