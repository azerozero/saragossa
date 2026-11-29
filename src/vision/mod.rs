//! Prétraitement et encodeur ViT CPU Qwen, entrée interne pour les embeddings exportés.

#[cfg(feature = "vision")]
pub mod encoder;
#[cfg(feature = "vision")]
pub mod preprocess;
pub(crate) mod prompt;
