//! Resident Metal arena and leased scratch pool.

use super::kernels::{
    compile_kernel, compile_kernels, ATTENTION_DECODE_KERNEL, GATE_KERNELS,
    ROPE_DECODE_COPY_KERNELS,
};
use super::utils::{write_f32_at, write_u32_at};
use super::*;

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

/// Element type of a resident buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GpuElement {
    Bf16,
    F32,
    U32,
    /// Raw byte: payload of the quantized KV (Q8, or two Q4 codes per byte).
    U8,
}

impl GpuElement {
    /// Returns the size of one element in bytes.
    pub(crate) const fn byte_size(self) -> usize {
        match self {
            GpuElement::U8 => 1,
            GpuElement::Bf16 => 2,
            GpuElement::F32 | GpuElement::U32 => 4,
        }
    }
}

/// Handle to a resident GPU buffer: carries the logical length and the type.
///
/// The clone is cheap (`metal::Buffer` is reference counted on the
/// Objective-C side) **and shares the same `MTLBuffer`**. This sharing is
/// exactly what imposes the liveness discipline of this module: a scratch is only exposed
/// through a borrow of the live [`ScratchLease`] (see reserve B).
#[derive(Clone, Debug)]
pub(crate) struct GpuTensor {
    buffer: Buffer,
    len: usize,
    element: GpuElement,
}

impl GpuTensor {
    /// Returns the underlying `MTLBuffer` (for kernel encoding).
    pub(crate) fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Returns the logical length in elements.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Returns the element type.
    pub(crate) fn element(&self) -> GpuElement {
        self.element
    }

    /// Wraps an existing buffer (K/V of a prefill adopted by the arena).
    pub(crate) fn adopt(buffer: Buffer, len: usize, element: GpuElement) -> Result<Self> {
        if checked_bytes(len, element, "adopted tensor")? > buffer.length() {
            return Err(InferError::Metal(format!(
                "adopted tensor of {len} elements exceeds a buffer of {} bytes",
                buffer.length()
            )));
        }
        Ok(Self {
            buffer,
            len,
            element,
        })
    }

    /// Returns the logical size in bytes.
    #[cfg(test)]
    pub(crate) fn byte_len(&self) -> usize {
        self.len * self.element.byte_size()
    }
}

/// Converts a length to bytes, reporting any overflow.
fn checked_bytes(len: usize, element: GpuElement, label: &'static str) -> Result<u64> {
    if len == 0 {
        return Err(InferError::Metal(format!(
            "resident buffer {label} has zero length"
        )));
    }
    let bytes = len
        .checked_mul(element.byte_size())
        .ok_or_else(|| InferError::Metal(format!("resident buffer size overflow {label}")))?;
    u64::try_from(bytes)
        .map_err(|_| InferError::Metal(format!("resident buffer size {label} exceeds u64")))
}

/// Allocates a Metal buffer and wraps it in a [`GpuTensor`] (without tracking it).
pub(super) fn alloc_tensor(
    device: &Device,
    options: MTLResourceOptions,
    len: usize,
    element: GpuElement,
) -> Result<GpuTensor> {
    let bytes = checked_bytes(len, element, "resident tensor")?;
    Ok(GpuTensor {
        buffer: crate::metal_backend::checked_buffer(device, bytes, options)?,
        len,
        element,
    })
}

/// Reusable slot of the scratch pool.
#[derive(Debug)]
struct ScratchSlot {
    buffer: Buffer,
    bytes: usize,
    element: GpuElement,
    busy: bool,
}

/// Internal state of the pool, protected by a `Mutex` (repo idiom: Send+Sync, and
/// since decode is single-threaded the lock is never contended).
#[derive(Debug)]
struct ScratchPoolInner {
    device: Device,
    options: MTLResourceOptions,
    slots: Vec<ScratchSlot>,
}

/// **Leased** scratch buffer pool (reserve B).
///
/// Forbids aliasing of two simultaneously live scratch buffers (each lease
/// takes a distinct slot), while reusing buffers between uses whose
/// liveness is disjoint. Clonable (shared handle) and Send+Sync.
#[derive(Clone, Debug)]
pub(crate) struct ScratchPool {
    inner: Arc<Mutex<ScratchPoolInner>>,
}

impl ScratchPool {
    fn new(device: Device, options: MTLResourceOptions) -> Self {
        Self {
            inner: Arc::new(Mutex::new(ScratchPoolInner {
                device,
                options,
                slots: Vec::new(),
            })),
        }
    }

    /// Reserves a scratch buffer of `len` elements of the given type.
    ///
    /// While the returned [`ScratchLease`] is live, this buffer is assigned
    /// to no other lease (anti-aliasing). When it is released, the slot becomes
    /// reusable again. Reuse requires an **exact** match of the
    /// size in bytes and of the type, for predictable reuse semantics
    /// on the fixed sizes of decode.
    ///
    /// # Errors
    ///
    /// Returns an error if `len == 0` (an empty scratch has no CPU pointer)
    /// or if the size in bytes overflows.
    pub(crate) fn lease(&self, len: usize, element: GpuElement) -> Result<ScratchLease> {
        let bytes = usize::try_from(checked_bytes(len, element, "scratch")?)
            .map_err(|_| InferError::Metal("scratch size exceeds usize".to_string()))?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| InferError::Metal("resident scratch pool poisoned".to_string()))?;
        let free = inner
            .slots
            .iter()
            .position(|slot| !slot.busy && slot.element == element && slot.bytes == bytes);
        let index = match free {
            Some(index) => index,
            None => {
                let buffer = crate::metal_backend::checked_buffer(
                    &inner.device,
                    bytes as u64,
                    inner.options,
                )?;
                inner.slots.push(ScratchSlot {
                    buffer,
                    bytes,
                    element,
                    busy: false,
                });
                inner.slots.len() - 1
            }
        };
        inner.slots[index].busy = true;
        let buffer = inner.slots[index].buffer.clone();
        drop(inner);
        Ok(ScratchLease {
            pool: Arc::clone(&self.inner),
            index,
            tensor: GpuTensor {
                buffer,
                len,
                element,
            },
        })
    }

    /// Returns the number of physical slots allocated (tests: proves reuse).
    #[cfg(test)]
    pub(super) fn slot_count(&self) -> usize {
        self.inner
            .lock()
            .map(|inner| inner.slots.len())
            .unwrap_or(0)
    }
}

/// RAII lease on a scratch buffer.
///
/// `tensor()` only returns a borrowed reference: it is impossible to encode an op
/// on the scratch after the lease is dropped (the buffer could be reassigned to
/// another lease while the GPU still references it, reserve B). Dropping returns the
/// slot to the pool.
#[derive(Debug)]
pub(crate) struct ScratchLease {
    pool: Arc<Mutex<ScratchPoolInner>>,
    index: usize,
    tensor: GpuTensor,
}

impl ScratchLease {
    /// Returns the scratch tensor, borrowed for the duration of the lease.
    pub(crate) fn tensor(&self) -> &GpuTensor {
        &self.tensor
    }
}

impl Drop for ScratchLease {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.pool.lock() {
            if let Some(slot) = inner.slots.get_mut(self.index) {
                slot.busy = false;
            }
        }
    }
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
            .map(|pool| {
                pool.inner
                    .lock()
                    .map(|inner| {
                        inner
                            .slots
                            .iter()
                            .map(|s| s.buffer.allocated_size() as usize)
                            .sum::<usize>()
                    })
                    .unwrap_or(0)
            })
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
        let attention_decode_naive = compile_kernel(
            &device,
            ATTENTION_DECODE_KERNEL,
            "attention_decode_naive_f32",
        )?;
        let attention_decode_flash = compile_kernel(
            &device,
            ATTENTION_DECODE_KERNEL,
            "attention_decode_flash_f32",
        )?;
        let attention_decode_flash_d256 = compile_kernel(
            &device,
            ATTENTION_DECODE_KERNEL,
            "attention_decode_flash_d256_f32",
        )?;
        let attention_decode_2pass_1 = compile_kernel(
            &device,
            ATTENTION_DECODE_KERNEL,
            "attention_decode_2pass_1_d256_f32",
        )?;
        let attention_decode_2pass_1_d128 = compile_kernel(
            &device,
            ATTENTION_DECODE_KERNEL,
            "attention_decode_2pass_1_d128_f32",
        )?;
        let attention_decode_naive_bf16 = compile_kernel(
            &device,
            ATTENTION_DECODE_KERNEL,
            "attention_decode_naive_bf16",
        )?;
        let attention_decode_flash_bf16 = compile_kernel(
            &device,
            ATTENTION_DECODE_KERNEL,
            "attention_decode_flash_bf16",
        )?;
        let attention_decode_flash_d256_bf16 = compile_kernel(
            &device,
            ATTENTION_DECODE_KERNEL,
            "attention_decode_flash_d256_bf16",
        )?;
        let attention_decode_2pass_1_bf16 = compile_kernel(
            &device,
            ATTENTION_DECODE_KERNEL,
            "attention_decode_2pass_1_d256_bf16",
        )?;
        let attention_decode_2pass_1_d128_bf16 = compile_kernel(
            &device,
            ATTENTION_DECODE_KERNEL,
            "attention_decode_2pass_1_d128_bf16",
        )?;
        let attention_decode_2pass_2 = compile_kernel(
            &device,
            ATTENTION_DECODE_KERNEL,
            "attention_decode_2pass_2_d256_f32",
        )?;
        let attention_decode_2pass_2_d128 = compile_kernel(
            &device,
            ATTENTION_DECODE_KERNEL,
            "attention_decode_2pass_2_d128_f32",
        )?;
        let split_q_gate_kernel = compile_kernel(&device, GATE_KERNELS, "split_q_gate_f32")?;
        let attn_gate_kernel = compile_kernel(&device, GATE_KERNELS, "attn_gate_f32")?;
        let rope_decode_kernel = compile_kernel(
            &device,
            ROPE_DECODE_COPY_KERNELS,
            "rms_norm_rope_heads_decode_f32",
        )?;
        let copy_at_kernel = compile_kernel(&device, ROPE_DECODE_COPY_KERNELS, "copy_at_f32")?;
        let copy_at_f32_to_bf16_kernel =
            compile_kernel(&device, ROPE_DECODE_COPY_KERNELS, "copy_at_f32_to_bf16")?;
        let copy_at_bf16_kernel =
            compile_kernel(&device, ROPE_DECODE_COPY_KERNELS, "copy_at_bf16")?;
        let copy_at_bf16_to_f32_kernel =
            compile_kernel(&device, ROPE_DECODE_COPY_KERNELS, "copy_at_bf16_to_f32")?;
        let rope_append_kv_kernels: [ComputePipelineState; 4] = compile_kernels(
            &device,
            ROPE_DECODE_COPY_KERNELS,
            &[
                "rms_norm_rope_append_kv_f32",
                "rms_norm_rope_append_kv_bf16",
                "rms_norm_rope_qk_append_kv_f32",
                "rms_norm_rope_qk_append_kv_bf16",
            ],
            true,
        )?
        .try_into()
        .map_err(|_| InferError::Metal("pipelines rope + append KV absents".to_string()))?;
        let timer = GpuSectionTimer::try_new();
        Ok(Self {
            device,
            queue,
            options,
            persistent: Vec::new(),
            scratch,
            pipeline_scratch: Vec::new(),
            attention_decode_naive,
            attention_decode_flash,
            attention_decode_flash_d256,
            attention_decode_2pass_1,
            attention_decode_2pass_1_d128,
            attention_decode_naive_bf16,
            attention_decode_flash_bf16,
            attention_decode_flash_d256_bf16,
            attention_decode_2pass_1_bf16,
            attention_decode_2pass_1_d128_bf16,
            attention_decode_2pass_2,
            attention_decode_2pass_2_d128,
            split_q_gate_kernel,
            attn_gate_kernel,
            rope_decode_kernel,
            copy_at_kernel,
            copy_at_f32_to_bf16_kernel,
            copy_at_bf16_kernel,
            copy_at_bf16_to_f32_kernel,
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
