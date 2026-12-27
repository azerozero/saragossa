//! Encoders for one Flash-Next step: a single encoder in production. With the
//! `devtools` profile, one encoder per brick (mode 1) or sub-step (mode 2),
//! sampled at stage boundaries (the only counter mode on Apple GPUs).
//! Mode 2 names stages for row prefill, resident decode and verification.

use metal::{CommandBufferRef, ComputeCommandEncoderRef};

use crate::metal_backend::EncoderEndGuard;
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
#[cfg_attr(
    not(feature = "devtools"),
    allow(dead_code, reason = "devtools profiling uses the encoder boundaries")
)]
pub(crate) struct Encoders<'a> {
    command_buffer: &'a CommandBufferRef,
    guard: Option<EncoderEndGuard<'a>>,
    current: Option<Brick>,
    #[cfg(feature = "devtools")]
    profiler: Option<&'a mut super::profile::StepProfiler>,
    #[cfg(feature = "devtools")]
    stage: Option<&'static str>,
}

impl<'a> Encoders<'a> {
    /// A single encoder for the whole step.
    pub(crate) fn single(command_buffer: &'a CommandBufferRef) -> Self {
        Self::with_guard(
            command_buffer,
            EncoderEndGuard::new(command_buffer.new_compute_command_encoder()),
        )
    }

    pub(super) fn with_guard(
        command_buffer: &'a CommandBufferRef,
        guard: EncoderEndGuard<'a>,
    ) -> Self {
        Self {
            command_buffer,
            guard: Some(guard),
            current: None,
            #[cfg(feature = "devtools")]
            profiler: None,
            #[cfg(feature = "devtools")]
            stage: None,
        }
    }

    /// Sampled encoders, split by brick or by named stage as requested.
    #[cfg(feature = "devtools")]
    pub(crate) fn profiled(
        command_buffer: &'a CommandBufferRef,
        profiler: &'a mut super::profile::StepProfiler,
    ) -> Self {
        Self {
            command_buffer,
            guard: None,
            current: None,
            profiler: Some(profiler),
            stage: None,
        }
    }

    /// Encoder for `brick`: the single encoder, or in profile mode the one
    /// for that brick (a new encoder at each brick change).
    ///
    /// # Errors
    ///
    /// Returns an error if the profile sample buffer is full.
    #[inline]
    pub(crate) fn at(&mut self, brick: Brick) -> Result<&'a ComputeCommandEncoderRef> {
        #[cfg(feature = "devtools")]
        if self.profiler.is_some() && (self.current != Some(brick) || self.guard.is_none()) {
            self.open(brick, "whole brick")?;
        }
        let _ = brick;
        self.encoder()
    }

    /// Encoder for a named sub-step; modes 0 and 1 retain `at`'s boundaries.
    /// Repeated requests for the current label keep the current encoder.
    ///
    /// # Errors
    ///
    /// Returns an error if the profile sample buffer is full.
    #[cfg(feature = "devtools")]
    pub(crate) fn at_stage(
        &mut self,
        brick: Brick,
        stage: &'static str,
    ) -> Result<&'a ComputeCommandEncoderRef> {
        if !self.profiler.as_ref().is_some_and(|p| p.stages_enabled()) {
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
        let enabled = self.profiler.as_ref().is_some_and(|p| p.stages_enabled());
        enabled.then_some(move |stage| self.at_stage(brick, stage))
    }

    /// Separates projection from greedy sampling in both profile modes.
    /// A fused projection/partial argmax remains attributed to the head.
    #[cfg(feature = "devtools")]
    pub(crate) fn head_hook(
        &mut self,
    ) -> Option<impl FnMut(&'static str) -> Result<&'a ComputeCommandEncoderRef> + '_> {
        let enabled = self.profiler.is_some();
        enabled.then_some(move |stage| {
            let brick = if stage == "argmax" {
                Brick::Sampling
            } else {
                Brick::LmHead
            };
            self.at_stage(brick, stage)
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
    fn encoder(&self) -> Result<&'a ComputeCommandEncoderRef> {
        self.guard
            .as_ref()
            .map(EncoderEndGuard::encoder)
            .ok_or_else(|| crate::InferError::Metal("Flash-Next encoder missing".to_string()))
    }

    /// Ends the current encoder.
    pub(crate) fn end(mut self) {
        if let Some(guard) = self.guard.take() {
            guard.end();
        }
    }
}
