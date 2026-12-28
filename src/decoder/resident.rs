//! Full resident Metal decode and arena preparation.

mod decode;
#[cfg(all(gpu_metal, feature = "devtools"))]
pub(in crate::decoder) mod dflash;
#[cfg(all(gpu_metal, feature = "devtools"))]
mod dflash_tree;
mod encode;
#[cfg(gpu_metal)]
mod lookup_greedy;
#[cfg(gpu_metal)]
mod qwen_ahead;
#[cfg(all(test, gpu_metal, feature = "devtools"))]
pub(in crate::decoder) use lookup_greedy::take_lookup_greedy_trace;
mod mtp;
#[cfg(gpu_metal)]
mod mtp_block;
mod setup;
#[cfg(gpu_metal)]
#[cfg(feature = "tts")]
pub(crate) mod tts_codebooks;
mod types;
mod verify;

#[cfg(gpu_metal)]
pub(in crate::decoder) use decode::{
    resident_sample_spec, resident_sampling_on_device, resident_sampling_supported,
};
#[cfg(all(test, gpu_metal))]
pub(in crate::decoder) use decode::{PIPELINE_SHARE_DROP, RESIDENT_DECODE_STEPS};
#[cfg(gpu_metal)]
pub(in crate::decoder) use types::{
    ResidentEmbeddingHead, ResidentEmbeddingOut, ResidentSampleSpec,
};
#[cfg(all(test, gpu_metal, feature = "devtools"))]
pub(in crate::decoder) use verify::{VerifyRecord, VERIFY_RECORDER};
