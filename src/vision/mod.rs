//! Qwen preprocessing and CPU ViT encoder, internal input for the exported embeddings.

#[cfg(feature = "vision")]
pub mod encoder;
#[cfg(feature = "vision")]
pub mod preprocess;
pub(crate) mod prompt;
