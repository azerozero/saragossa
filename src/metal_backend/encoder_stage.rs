//! Optional encoder boundaries for driver-level GPU sub-step profiling.
//!
//! This module is compiled only with `devtools`. It has no dependency on a
//! model driver; the caller owns the sampled encoders and supplies their labels.

use metal::ComputeCommandEncoderRef;

use crate::Result;

/// A driver-owned boundary hook returning an encoder retained by its command
/// buffer. The hook borrow can be shorter than the encoder's lifetime.
pub(crate) type EncoderStageHook<'encoder, 'hook> =
    dyn FnMut(&'static str) -> Result<&'encoder ComputeCommandEncoderRef> + 'hook;

/// Opens a labelled stage through `hook`, or keeps the supplied encoder.
/// Call only between complete dispatch groups: the next group must bind all
/// its pipeline state and buffers again on the returned encoder.
///
/// # Errors
///
/// Propagates sample-buffer exhaustion from the caller's hook.
pub(crate) fn at_encoder_stage<'a>(
    encoder: &'a ComputeCommandEncoderRef,
    hook: &mut Option<&mut EncoderStageHook<'a, '_>>,
    label: &'static str,
) -> Result<&'a ComputeCommandEncoderRef> {
    match hook {
        Some(hook) => hook(label),
        None => Ok(encoder),
    }
}
