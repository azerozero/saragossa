//! Resident Metal arena.

use super::kernels::{
    compile_kernels, ATTENTION_DECODE_KERNEL, GATE_KERNELS, ROPE_DECODE_COPY_KERNELS,
};
use super::utils::{write_f32_at, write_u32_at};
use super::*;
pub(super) use crate::metal_backend::resident_buffers::alloc_tensor;

thread_local! {
    static PIPELINE_SCRATCH_SLOT: Cell<Option<usize>> = const { Cell::new(None) };
}

pub(crate) struct PipelineScratchGuard(Option<usize>);

impl Drop for PipelineScratchGuard {
    fn drop(&mut self) {
        PIPELINE_SCRATCH_SLOT.with(|current| current.set(self.0));
    }
}

pub(crate) fn install_pipeline_scratch_slot(slot: usize) -> PipelineScratchGuard {
    PIPELINE_SCRATCH_SLOT.with(|current| PipelineScratchGuard(current.replace(Some(slot))))
}

/// **Single-query decode** GPU attention kernel (replaces `cached_attention_one`).
///
/// One threadgroup per query head (`q_heads` groups, 256 threads each).
/// Three phases (direct port of the CPU version, correct for any `len`,
impl DecodeResidentState {
    #[cfg(feature = "tts")]
    pub(crate) fn tts_memory_stats(&self) -> Vec<(&'static str, usize)> {
        let persistent = self
            .persistent
            .iter()
            .map(|b| b.allocated_size() as usize)
            .sum();
        let scratch = std::iter::once(&self.scratch)
            .chain(&self.pipeline_scratch)
            .map(ScratchPool::allocated_bytes)
            .sum();
        vec![("arena_persistent", persistent), ("arena_scratch", scratch)]
    }
    /// Creates a resident state on the given device (buffers in `StorageModeShared`)
    /// and compiles the kernels of the resident path.
    ///
    /// # Errors
    ///
    /// Returns an error if compiling a Metal kernel fails.
    pub(crate) fn new(device: Device) -> Result<Self> {
        let options = MTLResourceOptions::StorageModeShared;
        let queue = device.new_command_queue();
        let scratch = ScratchPool::new(device.clone(), options);
        use crate::metal_backend::compile_batches;
        let grouped = crate::runtime_flags::shared_ops().arena_compile;
        let attention = compile_batches(
            [
                "attention_decode_naive_f32",
                "attention_decode_flash_f32",
                "attention_decode_flash_d256_f32",
                "attention_decode_2pass_1_d256_f32",
                "attention_decode_2pass_1_d128_f32",
                "attention_decode_naive_bf16",
                "attention_decode_flash_bf16",
                "attention_decode_flash_d256_bf16",
                "attention_decode_2pass_1_d256_bf16",
                "attention_decode_2pass_1_d128_bf16",
                "attention_decode_2pass_2_d256_f32",
                "attention_decode_2pass_2_d128_f32",
            ],
            &[1; 12],
            grouped,
            |names| compile_kernels(&device, ATTENTION_DECODE_KERNEL, names, true),
        )?;
        let [naive, flash, d256, p1, p128, b_naive, b_flash, b256, bp1, bp128, p2, p2_128] =
            attention;
        let [split_q_gate_kernel, attn_gate_kernel] = compile_batches(
            ["split_q_gate_f32", "attn_gate_f32"],
            &[1; 2],
            grouped,
            |names| compile_kernels(&device, GATE_KERNELS, names, true),
        )?;
        let rope_and_copy = compile_batches(
            [
                "rms_norm_rope_heads_decode_f32",
                "copy_at_f32",
                "copy_at_f32_to_bf16",
                "copy_at_bf16",
                "copy_at_bf16_to_f32",
                "rms_norm_rope_append_kv_f32",
                "rms_norm_rope_append_kv_bf16",
                "rms_norm_rope_qk_append_kv_f32",
                "rms_norm_rope_qk_append_kv_bf16",
            ],
            &[1, 1, 1, 1, 1, 4],
            grouped,
            |names| compile_kernels(&device, ROPE_DECODE_COPY_KERNELS, names, true),
        )?;
        let [rope, copy, to_bf16, copy_bf16, to_f32, a0, a1, a2, a3] = rope_and_copy;
        let rope_append_kv_kernels = [a0, a1, a2, a3];
        let timer = GpuSectionTimer::try_new();
        Ok(Self {
            device,
            queue,
            options,
            persistent: Vec::new(),
            scratch,
            pipeline_scratch: Vec::new(),
            attention_decode_naive: naive,
            attention_decode_flash: flash,
            attention_decode_flash_d256: d256,
            attention_decode_2pass_1: p1,
            attention_decode_2pass_1_d128: p128,
            attention_decode_naive_bf16: b_naive,
            attention_decode_flash_bf16: b_flash,
            attention_decode_flash_d256_bf16: b256,
            attention_decode_2pass_1_bf16: bp1,
            attention_decode_2pass_1_d128_bf16: bp128,
            attention_decode_2pass_2: p2,
            attention_decode_2pass_2_d128: p2_128,
            split_q_gate_kernel,
            attn_gate_kernel,
            rope_decode_kernel: rope,
            copy_at_kernel: copy,
            copy_at_f32_to_bf16_kernel: to_bf16,
            copy_at_bf16_kernel: copy_bf16,
            copy_at_bf16_to_f32_kernel: to_f32,
            rope_append_kv_kernels,
            gpu_position_kernels: OnceLock::new(),
            rows_kernels: OnceLock::new(),
            kv_quant_kernels: OnceLock::new(),
            sink_kernels: OnceLock::new(),
            #[cfg(feature = "tts")]
            tts_sampler_kernel: OnceLock::new(),
            timer,
            scratch_namespace: 0,
        })
    }

    /// Returns the per-section GPU timer if active (`SARAGOSSA_RUST_GPU_COUNTERS`).
    pub(crate) fn gpu_timer(&self) -> Option<&GpuSectionTimer> {
        self.timer.as_ref()
    }

    /// Sets the stream slot (light-batch): namespace of the label-keyed scratch
    /// of the shared executor. `0` (default) = historical single-stream behavior.
    pub(crate) fn set_scratch_namespace(&mut self, namespace: u64) {
        self.scratch_namespace = namespace;
    }

    /// Returns the scratch namespace of this decode (light-batch stream slot).
    pub(crate) fn scratch_namespace(&self) -> u64 {
        self.scratch_namespace
    }

    /// Allocates a distinct **persistent** buffer, kept alive until the state
    /// is dropped (KV cache, conv/ssm, ping-pong). Never reused by label →
    /// no aliasing possible (unlike the `metal_backend` scratch).
    ///
    /// # Errors
    ///
    /// Returns an error if `len == 0` or if the size in bytes overflows.
    pub(crate) fn persistent(&mut self, len: usize, element: GpuElement) -> Result<GpuTensor> {
        let tensor = alloc_tensor(&self.device, self.options, len, element)?;
        self.persistent.push(tensor.buffer().clone());
        Ok(tensor)
    }

    /// Returns the leased scratch pool of the transient intermediates.
    pub(crate) fn scratch(&self) -> &ScratchPool {
        let slot = PIPELINE_SCRATCH_SLOT.with(Cell::get);
        slot.and_then(|slot| self.pipeline_scratch.get(slot))
            .unwrap_or(&self.scratch)
    }

    /// Prepares an independent scratch pool for each in-flight command buffer.
    pub(crate) fn prepare_pipeline_scratch(&mut self, slots: usize) {
        if self.pipeline_scratch.len() >= slots {
            return;
        }
        self.pipeline_scratch
            .reserve(slots - self.pipeline_scratch.len());
        while self.pipeline_scratch.len() < slots {
            self.pipeline_scratch
                .push(ScratchPool::new(self.device.clone(), self.options));
        }
    }

    /// Returns the Metal device (for creating the command buffer / kernels).
    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// Returns the arena command queue (creation of the single command buffer 1c).
    pub(crate) fn queue(&self) -> &CommandQueue {
        &self.queue
    }

    /// Uploads `data` into the resident buffer `dst` (`StorageModeShared`), before
    /// commit. Used by the embedding gather of the current token into the hidden ping-pong
    /// (input upload, NOT a readback). Bounded by `dst.len()`.
    ///
    /// # Errors
    ///
    /// Returns an error if `dst` is not f32 or if `data` exceeds its length.
    pub(crate) fn upload(&self, dst: &GpuTensor, data: &[f32]) -> Result<()> {
        write_f32_at(dst, 0, data)
    }

    /// Uploads `data` into the resident u32 buffer `dst`.
    ///
    /// # Errors
    ///
    /// Returns an error if `dst` is not u32 or if `data` exceeds its length.
    pub(crate) fn upload_u32(&self, dst: &GpuTensor, data: &[u32]) -> Result<()> {
        write_u32_at(dst, 0, data)
    }
}
