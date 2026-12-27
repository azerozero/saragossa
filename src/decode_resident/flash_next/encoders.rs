//! Flash-Next uses one encoder unless profiling splits a step. With the
//! `devtools` profile, one encoder per brick (mode 1) or sub-step (mode 2),
//! sampled at stage boundaries (the only counter mode on Apple GPUs).
//! Mode 2 names stages for row prefill, resident decode and verification.

use metal::{CommandBufferRef, ComputeCommandEncoderRef};

use crate::chrome_trace::{flash::Stage, paths::Encoding};
use crate::metal_backend::observer::{Active, Observer, StageEncoder};
use crate::metal_backend::{DispatchSlot, EncoderEndGuard, KernelTiming};
use crate::Result;

/// One brick of a step, the unit the profile attributes time to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Brick {
    Ple,
    Hc,
    DeltaNet,
    Qsa,
    Moe,
    Mixer,
    LmHead,
    #[cfg(feature = "devtools")]
    Sampling,
}

impl Brick {
    fn section(self) -> &'static str {
        match self {
            Self::Ple => "PLE",
            Self::Hc => "HC",
            Self::DeltaNet => "DeltaNet",
            Self::Qsa => "QSA",
            Self::Moe => "MoE",
            Self::Mixer => "final norm/mixer",
            Self::LmHead => "lm_head/argmax",
            #[cfg(feature = "devtools")]
            Self::Sampling => "lm_head/argmax",
        }
    }

    #[cfg(feature = "devtools")]
    pub(crate) const ALL: [Brick; 8] = [
        Brick::Ple,
        Brick::Hc,
        Brick::DeltaNet,
        Brick::Qsa,
        Brick::Moe,
        Brick::Mixer,
        Brick::LmHead,
        Brick::Sampling,
    ];

    #[cfg_attr(
        not(all(test, feature = "devtools")),
        expect(dead_code, reason = "read by the profile test (devtools)")
    )]
    pub(crate) fn label(self) -> &'static str {
        match self {
            Brick::Ple => "PLE",
            Brick::Hc => "hyper-connections",
            Brick::DeltaNet => "DeltaNet",
            Brick::Qsa => "QSA",
            Brick::Moe => "MoE (router included)",
            Brick::Mixer => "final mixer",
            Brick::LmHead => "lm_head",
            #[cfg(feature = "devtools")]
            Brick::Sampling => "sampling (greedy argmax)",
        }
    }
}

/// Provides the encoder of each brick of a step.
pub(crate) struct Encoders<'a, O = Active> {
    observer: std::marker::PhantomData<O>,
    command_buffer: &'a CommandBufferRef,
    guard: Option<EncoderEndGuard<'a>>,
    sections: Option<Box<KernelTiming>>,
    dispatch: Option<&'a dyn DispatchSlot>,
    layer: Option<usize>,
    #[cfg(feature = "devtools")]
    current: Option<Brick>,
    #[cfg(feature = "devtools")]
    profiler: Option<&'a mut super::profile::StepProfiler>,
    #[cfg(feature = "devtools")]
    stage: Option<&'static str>,
}

impl<'a, O: Observer> Encoders<'a, O> {
    fn empty(command_buffer: &'a CommandBufferRef) -> Self {
        Self {
            observer: std::marker::PhantomData,
            command_buffer,
            guard: None,
            sections: None,
            dispatch: None,
            layer: None,
            #[cfg(feature = "devtools")]
            current: None,
            #[cfg(feature = "devtools")]
            profiler: None,
            #[cfg(feature = "devtools")]
            stage: None,
        }
    }

    /// A single encoder for the whole step.
    pub(crate) fn single(command_buffer: &'a CommandBufferRef) -> Self {
        Self {
            guard: Some(EncoderEndGuard::new(
                command_buffer.new_compute_command_encoder(),
            )),
            ..Self::empty(command_buffer)
        }
    }

    pub(crate) fn for_step(
        command: &'a CommandBufferRef,
        trace: Stage,
        slot: &mut Option<Box<KernelTiming>>,
        dispatch: &'a dyn DispatchSlot,
    ) -> Self {
        if !O::ENABLED {
            return Self::single(command);
        }
        let Some(mut timer) = slot.take_if(|_| trace.sections_enabled()) else {
            return Self::single(command);
        };
        timer.reset(Encoding::Serial);
        Self {
            dispatch: timer.per_dispatch().then_some(dispatch),
            sections: Some(timer),
            ..Self::empty(command)
        }
    }

    pub(super) fn recorded(
        command: &'a CommandBufferRef,
        guard: Option<EncoderEndGuard<'a>>,
        slot: &mut Option<Box<KernelTiming>>,
        dispatch: &'a dyn DispatchSlot,
        mode: Encoding,
    ) -> Self {
        let mut sections = if O::ENABLED { slot.take() } else { None };
        if let Some(timer) = &mut sections {
            timer.reset(mode);
        }
        Self {
            guard,
            dispatch: sections
                .as_ref()
                .filter(|t| t.per_dispatch())
                .map(|_| dispatch),
            sections,
            ..Self::empty(command)
        }
    }

    pub(crate) fn clear_layer(&mut self) {
        if O::ENABLED {
            self.layer = None;
        }
    }

    pub(crate) fn layer(&mut self, index: usize) {
        if O::ENABLED {
            self.layer = Some(index);
        }
    }

    /// Sampled encoders, split by brick or by named stage as requested.
    #[cfg(feature = "devtools")]
    pub(crate) fn profiled(
        command_buffer: &'a CommandBufferRef,
        profiler: &'a mut super::profile::StepProfiler,
    ) -> Self {
        Self {
            profiler: Some(profiler),
            ..Self::empty(command_buffer)
        }
    }

    /// Encoder for `brick`: the single encoder, or in profile mode the one
    /// for that brick (a new encoder at each brick change).
    ///
    /// # Errors
    ///
    /// Returns an error if the profile sample buffer is full.
    #[inline]
    pub(crate) fn at(&mut self, brick: Brick) -> Result<O::Encoder<'a>> {
        if !O::ENABLED {
            return self.encoder();
        }
        #[cfg(feature = "devtools")]
        if self.profiler.is_some() && (self.current != Some(brick) || self.guard.is_none()) {
            self.open(brick, "whole brick")?;
        }
        if let Some(timing) = &mut self.sections {
            let layer = match brick {
                Brick::Mixer | Brick::LmHead => None,
                #[cfg(feature = "devtools")]
                Brick::Sampling => None,
                _ => self.layer,
            };
            timing.section(self.command_buffer, &mut self.guard, brick.section(), layer)?;
        }
        self.encoder()
    }

    /// Reuse the MoE driver's existing group boundaries. Routed and shared
    /// phases can alternate several times within a single layer.
    pub(crate) fn moe_hook(
        &mut self,
    ) -> Option<impl FnMut(&'static str) -> Result<&'a ComputeCommandEncoderRef> + '_> {
        let enabled = O::ENABLED && self.sections.is_some();
        #[cfg(feature = "devtools")]
        let enabled =
            enabled || O::ENABLED && self.profiler.as_ref().is_some_and(|p| p.stages_enabled());
        enabled.then_some(move |stage| {
            if let Some(timing) = &mut self.sections {
                let name = if stage == "shared expert" {
                    stage
                } else {
                    "MoE"
                };
                timing.section(self.command_buffer, &mut self.guard, name, self.layer)?;
                return self.encoder().map(StageEncoder::raw);
            }
            #[cfg(feature = "devtools")]
            return self.at_stage(Brick::Moe, stage).map(StageEncoder::raw);
            #[cfg(not(feature = "devtools"))]
            self.encoder().map(StageEncoder::raw)
        })
    }

    /// Encoder for a named sub-step; modes 0 and 1 retain `at`'s boundaries.
    /// Repeated requests for the current label keep the current encoder.
    ///
    /// # Errors
    ///
    /// Returns an error if the profile sample buffer is full.
    #[cfg(feature = "devtools")]
    pub(crate) fn at_stage(&mut self, brick: Brick, stage: &'static str) -> Result<O::Encoder<'a>> {
        if !O::ENABLED || !self.profiler.as_ref().is_some_and(|p| p.stages_enabled()) {
            return self.at(brick);
        }
        if self.current != Some(brick) || self.stage != Some(stage) || self.guard.is_none() {
            self.open(brick, stage)?;
        }
        self.encoder()
    }

    /// Narrow hook for backend drivers that otherwise accept one encoder.
    /// Only mode 2 supplies a hook, so other modes keep their dispatch order
    /// and encoder boundaries. Callers must reacquire the encoder after a hook.
    #[cfg(feature = "devtools")]
    pub(crate) fn stage_hook(
        &mut self,
        brick: Brick,
    ) -> Option<impl FnMut(&'static str) -> Result<&'a ComputeCommandEncoderRef> + '_> {
        let enabled = O::ENABLED && self.profiler.as_ref().is_some_and(|p| p.stages_enabled());
        enabled.then_some(move |stage| self.at_stage(brick, stage).map(StageEncoder::raw))
    }

    /// Separates projection from greedy sampling in both profile modes.
    /// A fused projection/partial argmax remains attributed to the head.
    #[cfg(feature = "devtools")]
    pub(crate) fn head_hook(
        &mut self,
    ) -> Option<impl FnMut(&'static str) -> Result<&'a ComputeCommandEncoderRef> + '_> {
        let enabled = O::ENABLED && self.profiler.is_some();
        enabled.then_some(move |stage| {
            let brick = if stage == "argmax" {
                Brick::Sampling
            } else {
                Brick::LmHead
            };
            self.at_stage(brick, stage).map(StageEncoder::raw)
        })
    }

    /// Ends the previous pass before attaching the next timestamp pair.
    #[cfg(feature = "devtools")]
    fn open(&mut self, brick: Brick, stage: &'static str) -> Result<()> {
        if let Some(guard) = self.guard.take() {
            guard.end();
        }
        let profiler = self
            .profiler
            .as_deref_mut()
            .ok_or_else(|| crate::InferError::Metal("Flash-Next profiler missing".to_string()))?;
        let descriptor = profiler.pass_descriptor(brick, stage)?;
        self.guard = Some(EncoderEndGuard::new(
            self.command_buffer
                .compute_command_encoder_with_descriptor(&descriptor),
        ));
        self.current = Some(brick);
        self.stage = Some(stage);
        Ok(())
    }

    /// Borrows the live encoder without changing its stage.
    #[inline]
    fn encoder(&self) -> Result<O::Encoder<'a>> {
        if O::ENABLED {
            if let (Some(slot), Some(timing)) = (self.dispatch, &self.sections) {
                return slot.open(timing).map(O::Encoder::with_pass);
            }
        }
        self.guard
            .as_ref()
            .map(|guard| O::Encoder::from(guard.encoder()))
            .ok_or_else(|| crate::InferError::Metal("Flash-Next encoder missing".to_string()))
    }

    /// Ends the current encoder.
    pub(crate) fn end(mut self) {
        if let Some(guard) = self.guard.take() {
            guard.end();
        }
    }

    /// Return the reusable counters even when encoding was rolled back.
    pub(crate) fn end_step(mut self, slot: &mut Option<Box<KernelTiming>>) -> Result<()> {
        if !O::ENABLED {
            self.end();
            return Ok(());
        }
        if let Some(mut timer) = self.sections.take() {
            timer.close_section(&mut self.guard);
            let result = self.dispatch.map_or(Ok(()), |slot| slot.finish(&mut timer));
            *slot = Some(timer);
            result?;
        }
        self.end();
        Ok(())
    }
}
