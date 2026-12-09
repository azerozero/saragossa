//! Référence CPU f32 sans cache pour le tronc Flash-Next et Qwen4-MoE.
//!
//! Chaque forward traite toute la séquence. La mini-fixture Flash-Next a un
//! oracle Transformers ; le parcours Qwen4-MoE sert à comparer les mêmes
//! identifiants et poids quantifiés entre moteurs.

pub(crate) mod attention;
mod forward;
pub(crate) mod math;
mod moe;
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "tête MTP : oracle des tests, chemin résident à l'étape 6 B"
    )
)]
mod mtp;
pub(crate) mod ngram;
pub(crate) mod ple;
pub(crate) mod residual;

#[cfg(test)]
mod tests;

pub use forward::{LayerOutput, QsaTrace, Qwen4ExpReference};
