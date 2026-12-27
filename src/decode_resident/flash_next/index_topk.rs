//! Decode-only exact radix selection; prefill keeps the independent rows kernel.

use crate::metal_backend::observer::DispatchEncoder;
use metal::{Buffer, BufferRef, Device, MTLResourceOptions, MTLSize};

use super::kernels::FlashNextKernels;
use super::set_value;
use crate::metal_backend::{install_dispatch_barrier_scope, post_dispatch_barrier};

// Match the Metal slice and row stride. Three 11/11/10-bit digits need only
// 2048 counters per group; 16-bit digits would inflate scratch and clear traffic.
const SLICE: usize = 1024;
const BINS: usize = 2048;

#[derive(Clone, Copy, Debug)]
pub(super) enum DecodeTopk {
    #[cfg(test)]
    Oracle,
    B,
}

/// Shared across layers, just like the scores and selection. Every used row is
/// overwritten on each digit; the first digit ignores the previous state.
/// After the final merge, `partials` is reused as `[groups][2]` gt/eq counts.
/// Dispatch barriers separate histogram readers from the count/write passes.
pub(super) struct TopkScratch {
    pub(super) partials: Buffer,
    pub(super) state: Buffer,
}

impl TopkScratch {
    /// u32 words, also used by the session's pre-allocation memory budget.
    /// Slice counts reuse histogram storage; 262144 scores need 2097160 bytes.
    pub(super) fn words(capacity: usize) -> usize {
        capacity.div_ceil(SLICE).max(1) * BINS + 2
    }

    pub(super) fn new(device: &Device, capacity: usize) -> Self {
        Self {
            partials: device.new_buffer(
                ((Self::words(capacity) - 2) * std::mem::size_of::<u32>()) as u64,
                MTLResourceOptions::StorageModePrivate,
            ),
            state: device.new_buffer(8, MTLResourceOptions::StorageModePrivate),
        }
    }
}

/// Requires `0 < keep <= count`, score/selection buffers of those lengths, and
/// scratch sized for at least `count`. Session capacity establishes these bounds.
/// Oracle: one dispatch and barrier. B: three histogram/merge pairs, then
/// per-slice count/write passes, each followed by a buffer barrier (eight).
/// Two 16-bit digits would reach six dispatches but multiply histogram scratch
/// and clearing/merge traffic, so retain the smaller 11/11/10-bit rows.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit Metal buffers allow identical dispatches in decode and the profile"
)]
pub(super) fn encode_topk(
    kernels: &FlashNextKernels,
    encoder: impl DispatchEncoder,
    scores: &BufferRef,
    selected: &BufferRef,
    scratch: &TopkScratch,
    count: usize,
    keep: usize,
    variant: DecodeTopk,
) -> crate::Result<()> {
    // B's device histogram/state dependencies must also hold when the caller
    // has not installed a barrier scope, as in isolated kernel measurements.
    let _barriers = install_dispatch_barrier_scope();
    match variant {
        #[cfg(test)]
        DecodeTopk::Oracle => {
            encoder.choice(crate::chrome_trace::paths::Choice::Single);
            encoder.bind_pipeline(&kernels.index_topk)?;
            encoder.set_buffer(0, Some(scores), 0);
            encoder.set_buffer(1, Some(selected), 0);
            set_value(&encoder, 2, &[count as u32, keep as u32]);
            dispatch(encoder, 1, 1024);
        }
        DecodeTopk::B => {
            encoder.choice(crate::chrome_trace::paths::Choice::Grouped);
            let groups = count.div_ceil(SLICE);
            // The serial encoder retains bindings across all eight launches.
            // A new pass must receive its own copy, including the radix digit.
            let bind = |shift| {
                encoder.set_buffer(0, Some(scores), 0);
                encoder.set_buffer(1, Some(selected), 0);
                encoder.set_buffer(2, Some(&scratch.partials), 0);
                encoder.set_buffer(3, Some(&scratch.state), 0);
                set_value(
                    &encoder,
                    4,
                    &[count as u32, keep as u32, groups as u32, shift],
                );
            };
            for shift in [21_u32, 10, 0] {
                encoder.bind_pipeline(&kernels.index_topk_decode_hist)?;
                if shift == 21 || encoder.split_dispatches() {
                    bind(shift);
                } else {
                    set_value(
                        &encoder,
                        4,
                        &[count as u32, keep as u32, groups as u32, shift],
                    );
                }
                dispatch(encoder, groups, 256);
                encoder.bind_pipeline(&kernels.index_topk_decode_merge)?;
                if encoder.split_dispatches() {
                    bind(shift);
                }
                dispatch(encoder, 1, 1024);
            }
            // T/r is fixed in state. Count and write retain their distinct
            // threadgroup sizes even when each gets its own encoder.
            encoder.bind_pipeline(&kernels.index_topk_decode_count)?;
            if encoder.split_dispatches() {
                bind(0);
            }
            dispatch(encoder, groups, 256);
            encoder.bind_pipeline(&kernels.index_topk_decode_write)?;
            if encoder.split_dispatches() {
                bind(0);
            }
            dispatch(encoder, groups, 1024);
        }
    }
    Ok(())
}

fn dispatch(encoder: impl DispatchEncoder, groups: usize, threads: u64) {
    encoder.profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(groups as u64, 1, 1),
        MTLSize::new(threads, 1, 1),
    );
    post_dispatch_barrier(&encoder);
}
