//! Flash-Next chooses an observer before encoding a step. Keep that choice
//! in the encoder type, including across staged encoder replacements.
//! A raw Metal reference preserves the legacy behaviour for other models.

use super::kernel_timing::DispatchPass;
use metal::{ComputeCommandEncoderRef, ComputePipelineStateRef};
use std::ops::Deref;

pub(crate) trait Observer: Sized {
    type Encoder<'a>: StageEncoder<'a, Observation = Self>;
    const ENABLED: bool;

    /// Keep diagnostic inputs inside the closure. The quiet path returns
    /// only an empty value (unit, no timer or a disabled trace stage).
    fn observe<T: Default>(record: impl FnOnce() -> T) -> T;

    #[track_caller]
    fn dispatch();

    #[inline]
    fn submit(
        command: &metal::CommandBufferRef,
        trace: crate::chrome_trace::flash::Stage,
    ) -> crate::Result<()> {
        if Self::ENABLED {
            trace.submit(command, None)
        } else {
            super::submit_unobserved(command, || {})
        }
    }
}

pub(crate) struct Active;

impl Observer for Active {
    type Encoder<'a> = Observed<'a>;
    const ENABLED: bool = true;

    #[inline]
    fn observe<T: Default>(record: impl FnOnce() -> T) -> T {
        record()
    }

    #[inline]
    #[track_caller]
    fn dispatch() {
        super::profile_dispatch();
    }
}

impl Observer for () {
    type Encoder<'a> = Quiet<'a>;
    const ENABLED: bool = false;

    #[inline]
    fn observe<T: Default>(_record: impl FnOnce() -> T) -> T {
        T::default()
    }

    #[inline]
    fn dispatch() {}
}

/// The only payload is the original borrow. Do not coerce it back to a
/// raw encoder until binding arguments, issuing Metal calls or barriers.
#[derive(Clone, Copy)]
pub(crate) struct Quiet<'a>(&'a ComputeCommandEncoderRef);

impl<'a> From<&'a ComputeCommandEncoderRef> for Quiet<'a> {
    #[inline]
    fn from(encoder: &'a ComputeCommandEncoderRef) -> Self {
        Self(encoder)
    }
}

impl Deref for Quiet<'_> {
    type Target = ComputeCommandEncoderRef;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.0
    }
}

#[cfg(test)]
thread_local! {
    // Count reads on the encoding thread. Other tests may enable trace
    // output or take snapshots concurrently.
    static READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn note_read() {
    READS.set(READS.get() + 1);
}

#[cfg(test)]
pub(crate) fn take_reads() -> usize {
    READS.take()
}

pub(crate) trait DispatchEncoder: Copy + Deref<Target = ComputeCommandEncoderRef> {
    type Observation: Observer;

    /// Bind before setting any arguments. A sampled pass starts here.
    #[inline]
    fn bind_pipeline(self, pipeline: &ComputePipelineStateRef) -> crate::Result<()> {
        self.set_compute_pipeline_state(pipeline);
        Ok(())
    }

    #[inline]
    fn split_dispatches(self) -> bool {
        false
    }

    #[inline]
    fn launch_groups(self, grid: metal::MTLSize, threads: metal::MTLSize) {
        self.dispatch_thread_groups(grid, threads);
    }

    #[inline]
    fn choice(self, choice: crate::chrome_trace::paths::Choice) {
        self.observe(|| choice.record());
    }

    #[inline]
    fn observe<T: Default>(self, record: impl FnOnce() -> T) -> T {
        Self::Observation::observe(record)
    }

    #[inline]
    #[track_caller]
    fn profile_dispatch(self) {
        Self::Observation::dispatch();
    }
}

impl DispatchEncoder for &ComputeCommandEncoderRef {
    type Observation = Active;
}

impl DispatchEncoder for Quiet<'_> {
    type Observation = ();
}

pub(crate) trait StageEncoder<'a>:
    DispatchEncoder + From<&'a ComputeCommandEncoderRef>
{
    fn raw(self) -> &'a ComputeCommandEncoderRef;

    #[inline]
    fn with_pass(pass: &'a dyn DispatchPass) -> Self {
        Self::from(pass.encoder())
    }

    #[inline]
    fn replace(self, encoder: &'a ComputeCommandEncoderRef) -> Self {
        Self::from(encoder)
    }
}

impl<'a> StageEncoder<'a> for &'a ComputeCommandEncoderRef {
    #[inline]
    fn raw(self) -> &'a ComputeCommandEncoderRef {
        self
    }
}

impl<'a> StageEncoder<'a> for Quiet<'a> {
    #[inline]
    fn raw(self) -> &'a ComputeCommandEncoderRef {
        self.0
    }
}

/// Every copy resolves the current pass before binding, dispatching or
/// issuing a barrier. A stage hook must preserve the pass owner.
#[derive(Clone, Copy)]
pub(crate) enum Observed<'a> {
    Plain(&'a ComputeCommandEncoderRef),
    Split(&'a dyn DispatchPass),
}

impl<'a> From<&'a ComputeCommandEncoderRef> for Observed<'a> {
    fn from(encoder: &'a ComputeCommandEncoderRef) -> Self {
        Self::Plain(encoder)
    }
}

impl Deref for Observed<'_> {
    type Target = ComputeCommandEncoderRef;
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.raw()
    }
}

impl DispatchEncoder for Observed<'_> {
    type Observation = Active;

    #[inline]
    fn bind_pipeline(self, pipeline: &ComputePipelineStateRef) -> crate::Result<()> {
        if let Self::Split(pass) = self {
            pass.bind(pipeline.label())?;
        }
        self.set_compute_pipeline_state(pipeline);
        Ok(())
    }

    fn split_dispatches(self) -> bool {
        matches!(self, Self::Split(_))
    }
}

impl<'a> StageEncoder<'a> for Observed<'a> {
    #[inline]
    fn raw(self) -> &'a ComputeCommandEncoderRef {
        match self {
            Self::Plain(encoder) => encoder,
            Self::Split(pass) => pass.encoder(),
        }
    }

    fn with_pass(pass: &'a dyn DispatchPass) -> Self {
        Self::Split(pass)
    }

    fn replace(self, encoder: &'a ComputeCommandEncoderRef) -> Self {
        match self {
            Self::Plain(_) => Self::Plain(encoder),
            Self::Split(_) => self,
        }
    }
}
