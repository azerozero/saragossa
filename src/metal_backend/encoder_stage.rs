//! Optional encoder boundaries for driver-level GPU sub-step profiling.
//!
//! The driver supplies the labels.

use metal::ComputeCommandEncoderRef;

use super::observer::{Observer, StageEncoder};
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
/// Propagates errors from the caller's hook.
#[inline]
pub(crate) fn at_encoder_stage<'a, E: StageEncoder<'a>>(
    encoder: E,
    hook: &mut Option<&mut EncoderStageHook<'a, '_>>,
    label: &'static str,
) -> Result<E> {
    if !E::Observation::ENABLED {
        return Ok(encoder);
    }
    match hook {
        Some(hook) => hook(label).map(|next| encoder.replace(next)),
        None => Ok(encoder),
    }
}

/// Capture the resident selector's kernel and dimensions in encoding order.
#[cfg(test)]
pub(crate) fn capture_dispatch_paths(encode: impl FnOnce() -> Result<()>) -> Result<Vec<String>> {
    super::profiling::OFFSET_TEST_DISPATCHES.with(|slot| {
        let previous = slot.replace(Some(Vec::new()));
        let result = encode();
        let paths = slot.replace(previous);
        result.map(|()| paths.unwrap_or_default())
    })
}

/// Time one pass of a stateful encoder, submitting each stage exactly once.
#[cfg(test)]
pub(crate) fn time_encoder_stages<'a>(
    queue: &'a metal::CommandQueueRef,
    first: &'static str,
    mut record: impl FnMut(&'static str, u64),
    encode: impl FnOnce(&'a ComputeCommandEncoderRef, &mut EncoderStageHook<'a, '_>) -> Result<()>,
) -> Result<()> {
    use super::{command_buffer_gpu_ns, commit_and_wait, EncoderEndGuard};

    let open = |label| {
        let cb = queue.new_command_buffer();
        (
            label,
            cb,
            EncoderEndGuard::new(cb.new_compute_command_encoder()),
        )
    };
    let mut finish = |(label, cb, guard): (_, _, EncoderEndGuard<'_>)| {
        guard.end();
        commit_and_wait(cb)?;
        record(label, command_buffer_gpu_ns(cb));
        Ok(())
    };
    let mut active = open(first);
    encode(active.2.encoder(), &mut |label| {
        finish(std::mem::replace(&mut active, open(label)))?;
        Ok(active.2.encoder())
    })?;
    finish(active)
}
