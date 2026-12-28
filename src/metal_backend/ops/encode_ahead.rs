//! Two command buffers, at most one submitted. Recording may bind resources
//! still in use by the GPU. It must not read or write their contents on the
//! host, recycle their leases, enqueue work or publish speculative state.
//! Keep the arena and any scratch leases until the last consumer completes.
//! Fill late-bound shared inputs only after the previous submission returns.
//! Dropping an unsubmitted recording (stop, cancellation or error) is inert.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use metal::foreign_types::ForeignTypeRef;
use metal::objc::{runtime::Sel, Message};
use metal::{
    CommandBuffer, CommandBufferRef, CommandQueueRef, ComputeCommandEncoderRef,
    ComputePassDescriptorRef,
};

use crate::chrome_trace::flash::Stage;
use crate::metal_backend::{observer::Observer, EncoderEndGuard, KernelTiming};
use crate::{InferError, Result};

// NOTE: metal-rs exposes both nullable selectors as unconditional references.
// Check the raw +0 results before borrowing and retain them inside the pool.
#[expect(unsafe_code, reason = "nullable Metal commandBuffer result")]
pub(crate) fn checked_command(queue: &CommandQueueRef) -> Result<CommandBuffer> {
    // SAFETY: The live queue accepts commandBuffer with no arguments and
    // returns an autoreleased id<MTLCommandBuffer> or nil.
    let raw = unsafe {
        queue.send_message::<_, *mut metal::MTLCommandBuffer>(Sel::register("commandBuffer"), ())
    }
    .map_err(|error| InferError::Metal(format!("commandBuffer: {error:?}")))?;
    if raw.is_null() {
        return Err(InferError::Metal("Metal refused commandBuffer".into()));
    }
    // SAFETY: The non-null command is alive until the enclosing pool drains.
    // to_owned retains it once so the recording can outlive that pool.
    Ok(unsafe { CommandBufferRef::from_ptr(raw) }.to_owned())
}

#[expect(unsafe_code, reason = "nullable Metal computeCommandEncoder result")]
pub(crate) fn checked_encoder<'a>(
    command: &'a CommandBufferRef,
    descriptor: Option<&ComputePassDescriptorRef>,
) -> Result<&'a ComputeCommandEncoderRef> {
    // SAFETY: Both selectors return an autoreleased compute encoder or nil.
    // The optional compute pass descriptor stays live throughout the call.
    let raw: *mut metal::MTLComputeCommandEncoder = unsafe {
        match descriptor {
            Some(pass) => command.send_message(
                Sel::register("computeCommandEncoderWithDescriptor:"),
                (pass.as_ptr(),),
            ),
            None => command.send_message(Sel::register("computeCommandEncoder"), ()),
        }
    }
    .map_err(|error| InferError::Metal(format!("computeCommandEncoder: {error:?}")))?;
    if raw.is_null() {
        return Err(InferError::Metal(
            "Metal refused computeCommandEncoder".into(),
        ));
    }
    // SAFETY: The command and its +0 encoder are used within the same
    // autorelease pool. All guards end encoding before that pool drains.
    Ok(unsafe { ComputeCommandEncoderRef::from_ptr(raw) })
}

/// Keep at most the current and successor timers. An abandoned verifier
/// can outlive its session, so return its timer only to the original pool.
#[derive(Clone, Default)]
pub(crate) struct SectionPool(Arc<Mutex<[Option<Box<KernelTiming>>; 2]>>);

#[derive(Default)]
pub(crate) struct SectionLease {
    timer: Option<Box<KernelTiming>>,
    pool: Option<SectionPool>,
}

impl SectionPool {
    #[cfg(test)]
    pub(crate) fn idle(&self) -> usize {
        self.0.lock().unwrap().iter().flatten().count()
    }

    pub(crate) fn acquire(
        &self,
        new: impl FnOnce() -> Result<Option<Box<KernelTiming>>>,
    ) -> Result<SectionLease> {
        let spare = self
            .0
            .lock()
            .ok()
            .and_then(|mut slots| slots.iter_mut().find_map(Option::take));
        Ok(SectionLease {
            timer: match spare {
                Some(timer) => Some(timer),
                None => new()?,
            },
            pool: Some(self.clone()),
        })
    }
}

impl Drop for SectionLease {
    fn drop(&mut self) {
        let (Some(pool), Some(timer)) = (&self.pool, self.timer.take()) else {
            return;
        };
        if let Ok(mut slots) = pool.0.lock() {
            if let Some(slot) = slots.iter_mut().find(|slot| slot.is_none()) {
                *slot = Some(timer);
            }
        }
    }
}

/// Own the retained-reference command across autorelease pools. The model
/// owns its buffer leases. The guard ends the compute pass on every exit.
pub(crate) struct Recording {
    command: CommandBuffer,
    start: Instant,
    pub(crate) encode: Duration,
    sections: SectionLease,
    trace: Stage,
}

impl Recording {
    pub(crate) fn new<O: Observer>(
        queue: &CommandQueueRef,
        trace: Stage,
        mut sections: SectionLease,
        encode: impl FnOnce(
            &CommandBufferRef,
            Option<EncoderEndGuard<'_>>,
            &mut Option<Box<KernelTiming>>,
        ) -> Result<()>,
    ) -> Result<Self> {
        let start = Instant::now();
        // NOTE: Bound autoreleased encoder lifetimes even when a server
        // thread cancels many recordings without draining an outer pool.
        let command = metal::objc::rc::autoreleasepool(|| -> Result<_> {
            let command = checked_command(queue)?;
            let encoder = if O::ENABLED && sections.timer.is_some() {
                None
            } else {
                Some(checked_encoder(&command, None)?.to_owned())
            };
            encode(
                &command,
                encoder.as_deref().map(EncoderEndGuard::new),
                &mut sections.timer,
            )?;
            Ok(command)
        })?;
        let encode = start.elapsed();
        Ok(Self {
            command,
            start,
            trace,
            sections,
            encode,
        })
    }

    /// Let a model's existing submission profiler own the final wait.
    pub(crate) fn submit_with<O: Observer>(
        self,
        submit: impl FnOnce(&CommandBufferRef) -> Result<()>,
    ) -> Result<()> {
        submit(&self.command)?;
        if !O::ENABLED {
            return Ok(());
        }
        self.trace.host("encode", self.start, self.encode);
        self.trace
            .emit_sections(&self.command, self.sections.timer.as_deref());
        Ok(())
    }

    /// Consume the recording exactly once, after staging its inputs.
    pub(crate) fn submit<O: Observer>(
        self,
        next: Option<&mut dyn FnMut() -> Result<Self>>,
    ) -> Result<Completion> {
        let done = submit::<O>(&self.command, next, self.trace)?;
        if !O::ENABLED {
            return Ok(done);
        }
        self.trace.host("encode", self.start, self.encode);
        self.trace
            .emit_sections(&self.command, self.sections.timer.as_deref());
        Ok(done)
    }
}

/// A recording failure belongs to the next step. Deliver the current output
/// first, then surface that failure only if the caller actually continues.
pub(crate) struct Completion {
    pub(crate) wait: Duration,
    pub(crate) next: Option<Result<Recording>>,
}

/// Record a model-owned successor while exactly one command is in flight.
/// Its error belongs to the next token, and is irrelevant on stop. The
/// submission guard always drains the current command first, even on unwind.
pub(crate) fn submit_one<T>(current: &CommandBufferRef, record: impl FnOnce() -> T) -> Result<T> {
    let mut next = None;
    crate::metal_backend::submit_unobserved(current, || {
        next = Some(record());
    })?;
    next.ok_or_else(|| InferError::Metal("missing encode-ahead callback".into()))
}

/// Also accepts a model's ordinary first command (e.g. a draft). The backend
/// guards admission, drains on unwind and checks GPU status before returning
/// the next recording. A submission failure discards any speculative result.
pub(crate) fn submit<O: Observer>(
    current: &CommandBufferRef,
    next: Option<&mut dyn FnMut() -> Result<Recording>>,
    trace: Stage,
) -> Result<Completion> {
    let mut recorded = None;
    let wait = if !O::ENABLED {
        recorded = submit_one(current, || next.map(|record| record()))?;
        Duration::ZERO
    } else if let Some(record) = next {
        trace.blocking_wait_with(
            current,
            Some(&mut || {
                recorded = Some(record());
                true
            }),
        )?
    } else {
        trace.blocking_wait(current)?
    };
    Ok(Completion {
        wait,
        next: recorded,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal_backend::{read_u32_buffer, write_u32_buffer, MetalExecutor};

    #[test]
    #[ignore = "Metal command lifetimes and late inputs on synthetic buffers"]
    fn encode_ahead_late_input_and_cancellation() -> Result<()> {
        let executor = MetalExecutor::new()?;
        let device = executor.device();
        let queue = device.new_command_queue();
        let input = device.new_buffer(4, metal::MTLResourceOptions::StorageModeShared);
        let output = device.new_buffer(4, metal::MTLResourceOptions::StorageModeShared);
        let copy = |src: &metal::BufferRef, dst: &metal::BufferRef| {
            Recording::new::<()>(
                &queue,
                Stage::default(),
                SectionLease::default(),
                |_, guard, _| {
                    let guard = guard.expect("invariant: unsampled recording");
                    executor.encode_copy_u16(guard.encoder(), src, dst, 2)
                },
            )
        };
        let mut record = || copy(&input, &output);
        let marker = device.new_buffer(4, metal::MTLResourceOptions::StorageModeShared);
        let observed = device.new_buffer(4, metal::MTLResourceOptions::StorageModeShared);
        write_u32_buffer(&marker, &[47])?;
        write_u32_buffer(&input, &[17])?;
        let first = record()?.submit::<()>(Some(&mut record))?;
        assert_eq!(read_u32_buffer(&output, 1)?, [17]);
        write_u32_buffer(&input, &[23])?;
        let second = first
            .next
            .expect("invariant: requested recording")?
            .submit::<()>(Some(&mut record))?;
        assert!(matches!(second.next, Some(Ok(_))));
        assert_eq!(read_u32_buffer(&output, 1)?, [23]);
        write_u32_buffer(&input, &[31])?;
        drop(second);
        // NOTE: A mistaken commit on drop would copy 31 before this queue
        // marker completes. Keep both host buffers untouched until then.
        copy(&marker, &observed)?.submit::<()>(None)?;
        assert_eq!(read_u32_buffer(&observed, 1)?, [47]);
        assert_eq!(read_u32_buffer(&output, 1)?, [23]);
        let failed =
            record()?.submit::<()>(Some(&mut || Err(InferError::Metal("injected".into()))))?;
        assert!(matches!(failed.next, Some(Err(_))));
        assert_eq!(read_u32_buffer(&output, 1)?, [31]);
        Ok(())
    }
}
