//! A compute pass per launch. The stack slot outlives every copy of the
//! observed encoder, including copies passed through driver stage hooks.

use super::{decode_profile_thread_dispatches, stage_encoder, EncoderEndGuard, KernelTiming};
use crate::{InferError, Result};
use metal::{CommandBufferRef, ComputeCommandEncoderRef, CounterSampleBuffer};
use std::cell::{Cell, OnceCell, RefCell};

pub(crate) trait DispatchSlot {
    fn open(&self, timing: &KernelTiming) -> Result<&dyn DispatchPass>;
    fn finish(&self, timing: &mut KernelTiming) -> Result<()>;
}

pub(crate) trait DispatchPass {
    fn encoder(&self) -> &ComputeCommandEncoderRef;
    fn bind(&self, label: &str) -> Result<()>;
}

pub(crate) struct Passes<'a> {
    command: &'a CommandBufferRef,
    pass: OnceCell<Box<Pass<'a>>>,
}

impl<'a> Passes<'a> {
    #[inline]
    pub(crate) fn new(command: &'a CommandBufferRef) -> Self {
        Self {
            command,
            pass: OnceCell::new(),
        }
    }
}

struct Pass<'a> {
    command: &'a CommandBufferRef,
    buffer: Option<CounterSampleBuffer>,
    capacity: usize,
    first_launch: u64,
    live: Cell<&'a ComputeCommandEncoderRef>,
    guard: Cell<Option<EncoderEndGuard<'a>>>,
    labels: RefCell<Vec<String>>,
}

fn next_pair(index: usize, launches: u64, capacity: usize) -> Result<usize> {
    if launches != index as u64 {
        return Err(InferError::Metal(format!(
            "dispatch timing requires one pipeline binding per launch, got {index} bindings for {launches} launches"
        )));
    }
    if index >= capacity / 2 {
        return Err(InferError::Metal(format!(
            "dispatch timing exceeds {capacity} samples per command buffer at dispatch {index}"
        )));
    }
    Ok(2 * index)
}

impl DispatchSlot for Passes<'_> {
    fn open(&self, timing: &KernelTiming) -> Result<&dyn DispatchPass> {
        if let Some(pass) = self.pass.get() {
            return Ok(pass.as_ref());
        }
        let command = self.command;
        let encoder = stage_encoder(command, timing.sample_buffer.as_ref(), 0, 1)?;
        let pass = Box::new(Pass {
            command,
            buffer: timing.sample_buffer.clone(),
            capacity: timing.sample_count,
            first_launch: decode_profile_thread_dispatches(),
            live: Cell::new(encoder),
            guard: Cell::new(Some(EncoderEndGuard::new(encoder))),
            labels: RefCell::new(Vec::new()),
        });
        Ok(self.pass.get_or_init(|| pass).as_ref())
    }

    fn finish(&self, timer: &mut KernelTiming) -> Result<()> {
        timer.dispatches = Some(finish_pass(
            self.pass.get().map(Box::as_ref),
            timer.pairs.len(),
        )?);
        Ok(())
    }
}

fn finish_pass(pass: Option<&Pass<'_>>, pairs: usize) -> Result<Vec<String>> {
    let (labels, launches) = match pass {
        Some(pass) => {
            drop(pass.guard.take());
            (pass.labels.take(), pass.launches())
        }
        None => (Vec::new(), 0),
    };
    if labels.len() != pairs || labels.len() as u64 != launches {
        return Err(InferError::Metal(format!(
            "dispatch timing: {} bindings, {launches} launches, {pairs} attributed pairs",
            labels.len()
        )));
    }
    Ok(labels)
}

impl Pass<'_> {
    fn launches(&self) -> u64 {
        decode_profile_thread_dispatches().wrapping_sub(self.first_launch)
    }
}

impl DispatchPass for Pass<'_> {
    fn encoder(&self) -> &ComputeCommandEncoderRef {
        self.live.get()
    }

    // Rotate before binding any arguments. Barriers after a dispatch still
    // target the pass that performed it. The first pass is already open for
    // drivers that issue a leading barrier.
    fn bind(&self, label: &str) -> Result<()> {
        let mut labels = self.labels.borrow_mut();
        let start = next_pair(labels.len(), self.launches(), self.capacity)?;
        if start != 0 {
            drop(self.guard.take());
            let encoder = stage_encoder(self.command, self.buffer.as_ref(), start, start + 1)?;
            self.live.set(encoder);
            self.guard.set(Some(EncoderEndGuard::new(encoder)));
        }
        self.encoder().set_label(label);
        labels.push(label.to_owned());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unopened_pass_requires_zero_pairs() -> Result<()> {
        assert!(finish_pass(None, 0)?.is_empty());
        assert!(matches!(finish_pass(None, 1), Err(InferError::Metal(_))));
        Ok(())
    }

    #[test]
    fn dispatch_cap_and_binding_mismatch_are_errors() {
        assert_eq!(next_pair(744, 744, 4096).unwrap(), 1488);
        assert_eq!(next_pair(2047, 2047, 4096).unwrap(), 4094);
        assert!(next_pair(2048, 2048, 4096)
            .unwrap_err()
            .to_string()
            .contains("4096"));
        assert!(next_pair(2, 1, 4096).is_err());
        assert!(next_pair(1, 2, 4096).is_err());
    }
}
