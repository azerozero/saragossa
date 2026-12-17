//! Uncached f32 CPU reference for the Flash-Next trunk and Qwen4-MoE.
//!
//! Each forward processes the whole sequence. The Flash-Next mini-fixture has a
//! Transformers oracle; the Qwen4-MoE path compares the same token ids and
//! quantized weights across engines.

pub(crate) mod attention;
mod forward;
pub(crate) mod math;
mod moe;
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "MTP head: test oracle, resident path at step 6 B")
)]
mod mtp;
pub(crate) mod ngram;
pub(crate) mod ple;
pub(crate) mod residual;

#[cfg(test)]
mod tests;

#[cfg(all(gpu_metal, feature = "devtools"))]
pub(crate) use forward::dflash_capture_layers;
pub use forward::{LayerOutput, QsaTrace, Qwen4ExpReference, DFLASH_TAP_LAYER_OFFSET};
#[cfg(all(test, gpu_metal, feature = "devtools"))]
pub(crate) use moe::topk_boundary;
