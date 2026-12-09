//! Multilingual **text** semantic embedder (`intfloat/multilingual-e5-small`,
//! BERT 384-dim, **MIT**) in **pure Rust f32 CPU**, for reti's memory.
//!
//! Distinct from [`crate::embedding`] (the LLM's token embeddings): here we
//! produce one semantic vector per **sentence** (masked mean-pooling +
//! L2-normalize), through [`TextEmbedder::embed_query`] /
//! [`TextEmbedder::embed_passage`] → `[f32; TEXT_EMBED_DIM]`. The forward pass
//! runs on the **CPU** (rayon per token row): no Metal queue, no C/C++
//! dependency. Resolving the HF snapshot is left to the caller (same idiom as
//! [`crate::WhisperModel::from_model_dir`] /
//! [`crate::TtsModel::load_local`]), hence [`TextEmbedder::load_local`].
//!
//! ## Concurrency
//!
//! Everything is CPU and `&self`: [`TextEmbedder`] is `Send + Sync`, so the
//! caller takes no lock. Internal parallelism goes through the global rayon
//! pool, shared with the rest of `saragossa`.

mod config;
mod error;
mod math;
mod model;
mod weights;

pub use error::TextEmbedError;
pub use model::{TextEmbedder, DEFAULT_TEXT_EMBED_REPO, TEXT_EMBED_DIM};

#[cfg(test)]
mod tests {
    use super::*;

    /// [`TextEmbedder`] must stay shareable across tasks without a lock (boundary
    /// contract of the CPU port).
    #[test]
    fn embedder_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TextEmbedder>();
    }
}
