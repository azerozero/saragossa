//! Encoders for one Flash-Next step: a single encoder in production. With the
//! `devtools` profile, one encoder per brick, sampled at stage boundaries
//! (the only counter mode on Apple GPUs), to attribute GPU time.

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
}

impl Brick {
    #[cfg(feature = "devtools")]
    pub(crate) const ALL: [Brick; 7] = [
        Brick::Ple,
        Brick::Hc,
        Brick::DeltaNet,
        Brick::Qsa,
        Brick::Moe,
        Brick::Mixer,
        Brick::LmHead,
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
}

impl<'a> Encoders<'a> {
    /// A single encoder for the whole step.
    pub(crate) fn single(command_buffer: &'a CommandBufferRef) -> Self {
        Self {
            command_buffer,
            guard: Some(EncoderEndGuard::new(
                command_buffer.new_compute_command_encoder(),
            )),
            current: None,
            #[cfg(feature = "devtools")]
            profiler: None,
        }
    }

    /// One encoder per brick, sampled by `profiler`.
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
        }
    }

    /// Encoder for `brick`: the single encoder, or in profile mode the one
    /// for that brick (a new encoder at each brick change).
    ///
    /// # Errors
    ///
    /// Returns an error if the profile sample buffer is full.
    pub(crate) fn at(&mut self, brick: Brick) -> Result<&'a ComputeCommandEncoderRef> {
        #[cfg(feature = "devtools")]
        if let Some(profiler) = self.profiler.as_deref_mut() {
            if self.current != Some(brick) || self.guard.is_none() {
                if let Some(guard) = self.guard.take() {
                    guard.end();
                }
                let descriptor = profiler.pass_descriptor(brick)?;
                self.guard = Some(EncoderEndGuard::new(
                    self.command_buffer
                        .compute_command_encoder_with_descriptor(&descriptor),
                ));
                self.current = Some(brick);
            }
        }
        let _ = brick;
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
