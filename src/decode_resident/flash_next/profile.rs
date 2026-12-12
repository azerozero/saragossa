//! GPU profile of the Flash-Next decode (`devtools`, `SARAGOSSA_FLASH_NEXT_PROFILE=1`).
//!
//! Each brick has its own encoder, sampled at the start and end of the
//! step: GPU time per brick, accumulated over the steps. Encoder boundaries
//! add overhead: the profiled total exceeds the time of a normal step, and
//! the split between bricks stays the useful information.

use metal::{
    Buffer, CommandBufferRef, ComputePassDescriptor, CounterSampleBuffer,
    CounterSampleBufferDescriptor, Device, MTLResourceOptions, MTLStorageMode, NSRange,
};

use super::encoders::Brick;
use crate::metal_backend::read_u32_buffer;
use crate::{InferError, Result};

/// Samples per step: 2 per encoder, ~8 encoders per layer.
const SAMPLES: usize = 2048;

/// True if profiling is requested (`SARAGOSSA_FLASH_NEXT_PROFILE=1`).
pub(crate) fn profile_requested() -> bool {
    crate::runtime_flags::env_var("SARAGOSSA_FLASH_NEXT_PROFILE").as_deref() == Some("1")
}

/// Accumulated GPU time per brick.
pub(crate) struct StepProfiler {
    samples: CounterSampleBuffer,
    resolved: Buffer,
    next: usize,
    pairs: Vec<(Brick, usize)>,
    total_ns: [u128; 7],
    encoders: [u64; 7],
    steps: u64,
    dispatches: u64,
    step_dispatch_start: u64,
    /// Dispatches accumulated per brick over the finished steps.
    brick_dispatches: [u64; 7],
    /// Dispatches of the current step, attributed at each encoder change:
    /// carried over at `end_step`, dropped by `abort_step`.
    step_brick_dispatches: [u64; 7],
    open_brick: Option<(usize, u64)>,
}

/// Report row: brick, ms per step, encoders per step.
#[cfg_attr(
    not(all(test, feature = "devtools")),
    expect(dead_code, reason = "read by the profile test (devtools)")
)]
pub(crate) struct ProfileRow {
    pub(crate) brick: Brick,
    pub(crate) ms_per_step: f64,
    pub(crate) encoders_per_step: f64,
    pub(crate) dispatches_per_step: f64,
}

impl StepProfiler {
    /// Allocates the timestamp counter buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the device exposes no timestamp counters.
    pub(crate) fn new(device: &Device) -> Result<Self> {
        let set = device
            .counter_sets()
            .into_iter()
            .find(|set| set.name().to_ascii_lowercase().contains("timestamp"))
            .ok_or_else(|| InferError::Metal("no GPU timestamp counter".to_string()))?;
        let descriptor = CounterSampleBufferDescriptor::new();
        descriptor.set_counter_set(&set);
        descriptor.set_sample_count(SAMPLES as u64);
        descriptor.set_storage_mode(MTLStorageMode::Shared);
        let samples = device
            .new_counter_sample_buffer_with_descriptor(&descriptor)
            .map_err(|e| InferError::Metal(format!("MTLCounterSampleBuffer : {e}")))?;
        let resolved = device.new_buffer(
            (SAMPLES * std::mem::size_of::<u64>()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        Ok(Self {
            samples,
            resolved,
            next: 0,
            pairs: Vec::new(),
            total_ns: [0; 7],
            encoders: [0; 7],
            steps: 0,
            dispatches: 0,
            step_dispatch_start: 0,
            brick_dispatches: [0; 7],
            step_brick_dispatches: [0; 7],
            open_brick: None,
        })
    }

    /// Descriptor of an encoder of `brick`, sampled at start and end.
    ///
    /// # Errors
    ///
    /// Returns an error if the step sample buffer is full.
    pub(crate) fn pass_descriptor(&mut self, brick: Brick) -> Result<ComputePassDescriptor> {
        if self.next + 2 > SAMPLES {
            return Err(InferError::Metal(
                "Flash-Next profile: buffer full".to_string(),
            ));
        }
        let attachment = metal::ComputePassSampleBufferAttachmentDescriptor::new();
        attachment.set_sample_buffer(&self.samples);
        attachment.set_start_of_encoder_sample_index(self.next as u64);
        attachment.set_end_of_encoder_sample_index(self.next as u64 + 1);
        let descriptor = ComputePassDescriptor::new().to_owned();
        descriptor
            .sample_buffer_attachments()
            .set_object_at(0, Some(&attachment));
        self.pairs.push((brick, self.next));
        self.next += 2;
        self.close_brick();
        let slot = Brick::ALL.iter().position(|b| *b == brick).unwrap_or(0);
        self.open_brick = Some((slot, crate::metal_backend::decode_profile_snapshot().3));
        Ok(descriptor)
    }

    /// Attributes to the open brick the dispatches encoded since it was opened.
    fn close_brick(&mut self) {
        if let Some((slot, since)) = self.open_brick.take() {
            self.step_brick_dispatches[slot] += crate::metal_backend::decode_profile_snapshot()
                .3
                .saturating_sub(since);
        }
    }

    /// Start of a step: reads the dispatch counter.
    pub(crate) fn begin_step(&mut self) {
        self.step_dispatch_start = crate::metal_backend::decode_profile_snapshot().3;
    }

    /// Abandons an unsubmitted step.
    pub(crate) fn abort_step(&mut self) {
        self.open_brick = None;
        self.step_brick_dispatches = [0; 7];
        self.pairs.clear();
        self.next = 0;
    }

    /// Encodes the counter resolution after the compute encoders.
    pub(crate) fn encode_resolve(&self, command_buffer: &CommandBufferRef) {
        let blit = command_buffer.new_blit_command_encoder();
        blit.resolve_counters(
            &self.samples,
            NSRange::new(0, self.next as u64),
            &self.resolved,
            0,
        );
        blit.end_encoding();
    }

    /// Accumulates the finished step (after waiting for the command buffer).
    ///
    /// # Errors
    ///
    /// Returns an error if reading back the resolved buffer fails.
    pub(crate) fn end_step(&mut self) -> Result<()> {
        self.close_brick();
        let words = read_u32_buffer(&self.resolved, 2 * self.next)?;
        for (total, step) in self
            .brick_dispatches
            .iter_mut()
            .zip(std::mem::take(&mut self.step_brick_dispatches))
        {
            *total += step;
        }
        let at = |i: usize| u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32);
        for &(brick, start) in &self.pairs {
            let (begin, end) = (at(start), at(start + 1));
            if begin != u64::MAX && end != u64::MAX && end > begin {
                let slot = Brick::ALL.iter().position(|b| *b == brick).unwrap_or(0);
                self.total_ns[slot] += u128::from(end - begin);
                self.encoders[slot] += 1;
            }
        }
        self.dispatches += crate::metal_backend::decode_profile_snapshot()
            .3
            .saturating_sub(self.step_dispatch_start);
        self.pairs.clear();
        self.next = 0;
        self.steps += 1;
        Ok(())
    }

    /// Report per brick (ms per step) and dispatches per step (0 without
    /// `SARAGOSSA_RUST_DECODE_PROFILE=1`).
    #[cfg_attr(
        not(all(test, feature = "devtools")),
        expect(dead_code, reason = "read by the profile test (devtools)")
    )]
    pub(crate) fn report(&self) -> (Vec<ProfileRow>, f64) {
        let steps = self.steps.max(1) as f64;
        let rows = Brick::ALL
            .iter()
            .enumerate()
            .map(|(i, &brick)| ProfileRow {
                brick,
                ms_per_step: self.total_ns[i] as f64 / 1e6 / steps,
                encoders_per_step: self.encoders[i] as f64 / steps,
                dispatches_per_step: self.brick_dispatches[i] as f64 / steps,
            })
            .collect();
        (rows, self.dispatches as f64 / steps)
    }

    /// Resets the accumulators (e.g. after the context).
    #[cfg_attr(
        not(all(test, feature = "devtools")),
        expect(dead_code, reason = "read by the profile test (devtools)")
    )]
    pub(crate) fn clear(&mut self) {
        self.total_ns = [0; 7];
        self.encoders = [0; 7];
        self.brick_dispatches = [0; 7];
        self.steps = 0;
        self.dispatches = 0;
    }
}
