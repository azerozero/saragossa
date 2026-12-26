//! Two command buffers, at most one submitted. Recording may bind resources
//! still in use by the GPU. It must not read or write their contents on the
//! host, recycle their leases, enqueue work or publish speculative state.
//! Keep the arena and any scratch leases until the last consumer completes.
//! Fill late-bound shared inputs only after the previous submission returns.
//! Dropping an unsubmitted recording (stop, cancellation or error) is inert.

use std::time::{Duration, Instant};

use metal::{CommandBuffer, CommandBufferRef, CommandQueueRef};

use crate::metal_backend::{commit_and_wait_measured, commit_and_wait_with_measured};
use crate::Result;

/// Own the retained-reference command across autorelease pools. The model
/// closes its encoders before returning and owns the logical buffer leases.
pub(crate) struct Recording {
    command: CommandBuffer,
    pub(crate) encode: Duration,
}

impl Recording {
    pub(crate) fn new(
        queue: &CommandQueueRef,
        encode: impl FnOnce(&CommandBufferRef) -> Result<()>,
    ) -> Result<Self> {
        let start = Instant::now();
        // NOTE: Bound autoreleased encoder lifetimes even when a server
        // thread cancels many recordings without draining an outer pool.
        let command = metal::objc::rc::autoreleasepool(|| -> Result<_> {
            let command = queue.new_command_buffer().to_owned();
            encode(&command)?;
            Ok(command)
        })?;
        Ok(Self {
            command,
            encode: start.elapsed(),
        })
    }

    /// Consume the recording exactly once, after staging its inputs.
    pub(crate) fn submit(
        self,
        next: Option<&mut dyn FnMut() -> Result<Self>>,
    ) -> Result<Completion> {
        submit(&self.command, next)
    }
}

/// A recording failure belongs to the next step. Deliver the current output
/// first, then surface that failure only if the caller actually continues.
pub(crate) struct Completion {
    pub(crate) wait: Duration,
    pub(crate) next: Option<Result<Recording>>,
}

/// Also accepts a model's ordinary first command (e.g. a draft). The backend
/// guards admission, drains on unwind and checks GPU status before returning
/// the next recording. A submission failure discards any speculative result.
pub(crate) fn submit(
    current: &CommandBufferRef,
    next: Option<&mut dyn FnMut() -> Result<Recording>>,
) -> Result<Completion> {
    let mut recorded = None;
    let wait = if let Some(record) = next {
        let (_, wait) = commit_and_wait_with_measured::<true>(current, &mut || {
            recorded = Some(record());
            true
        })?;
        wait
    } else {
        commit_and_wait_measured::<true>(current)?
    };
    Ok(Completion {
        wait,
        next: recorded,
    })
}
