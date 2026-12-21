//! GPU-resident full-attn attention and RoPE/gating helpers.

use super::arena::alloc_tensor;
use super::gpu_position::{
    check_gpu_position_rows, rope_dims_param, to_u32, GpuPositionRows, U32x4Param,
};
use super::kv_quant::{KvEncoding, KvQuant};
use super::utils::{
    bf16_round_f32, byte_offset, flash_sdpa_enabled, kv_bf16_sim_konly, kv_bf16_sim_vonly,
    kv_format_for, kv_quant_refusal, read_f32_at, sdpa_2pass_blocks, sdpa_2pass_enabled,
    sdpa_2pass_min_len, write_f32_as_bf16_at, write_f32_at,
};
use super::*;
use crate::metal_backend::EncoderEndGuard;

#[cfg(test)]
thread_local! {
    /// K/V appends that went through the fused rotation: proves to the tests that the
    /// path is taken.
    pub(crate) static ROPE_APPEND_KV_HITS: Cell<usize> = const { Cell::new(0) };
    // Keep the actual pass-1 leases alive through readback in the split-K oracle.
    pub(super) static CAPTURE_SPLIT_K: Cell<Option<Vec<[ScratchLease; 3]>>> = const { Cell::new(None) };
}

/// Addressing for pass 1. Both variants use the same split grid and pass 2.
enum SplitKv<'a> {
    Rows(usize),
    Indexed {
        pipeline: &'a ComputePipelineState,
        selected: &'a BufferRef,
        selection: [u32; 2],
    },
}

impl DecodeResidentState {
    /// Creates the resident full-attn KV cache of ONE layer (factory). The returned state
    /// is **self-sufficient**: it carries cheap clones of the tail, the
    /// scratch pool (shared across layers) and the attention pipeline, so the resident
    /// decode of the 10 layers no longer needs the arena afterwards.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension is zero, if `q_heads` is not a
    /// multiple of `kv_heads` (GQA, reservation R4), or if the size overflows.
    ///
    /// `kv_bf16` = default KV dtype chosen by the caller (bf16 if true),
    /// unless explicitly overridden by `SARAGOSSA_RUST_KV_BF16` (see [`kv_format_for`]).
    pub(crate) fn full_attention(
        &self,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        kv_bf16: bool,
    ) -> Result<FullAttentionMetalState> {
        let requested = kv_format_for(kv_bf16);
        // bf16 fallback decided BEFORE allocation for a layer without quantized
        // attention (sliding windows go through `full_attention_dense`).
        let refusal = requested
            .is_quantized()
            .then(|| {
                kv_quant_refusal(
                    q_heads,
                    kv_heads,
                    head_dim,
                    flash_sdpa_enabled(),
                    sdpa_2pass_enabled(),
                )
            })
            .flatten();
        let format = if refusal.is_some() {
            KvFormat::Bf16
        } else {
            requested
        };
        if let Some(reason) = refusal {
            // Reported once: a requested but ignored KV_QUANT would otherwise
            // go unnoticed outside the trace.
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                stderrln!("SARAGOSSA_RUST_KV_QUANT ignored ({reason}): resident KV in bf16");
            });
        }
        if crate::runtime_flags::trace_resident_enabled() {
            stderrln!(
                "resident full-attn kv format={format:?} (kv_bf16={kv_bf16}, requested {requested:?}{})",
                refusal.map_or(String::new(), |reason| format!(", fallback: {reason}"))
            );
        }
        self.full_attention_with_format(capacity, q_heads, kv_heads, head_dim, format, None)
    }

    /// Like [`Self::full_attention`], but never quantized: f32 or bf16
    /// only. Used by arenas whose attention has no quantized variant
    /// (sliding window, MTP head, DFlash) or whose bytes are
    /// compared as is (oracles).
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::full_attention`].
    pub(crate) fn full_attention_dense(
        &self,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        kv_bf16: bool,
    ) -> Result<FullAttentionMetalState> {
        let format = match kv_format_for(kv_bf16) {
            KvFormat::F32 => KvFormat::F32,
            KvFormat::Bf16 | KvFormat::Q8 | KvFormat::K8V4 | KvFormat::Q4 => KvFormat::Bf16,
        };
        self.full_attention_with_format(capacity, q_heads, kv_heads, head_dim, format, None)
    }

    #[cfg(test)]
    pub(crate) fn full_attention_bf16_for_test(
        &self,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<FullAttentionMetalState> {
        self.full_attention_with_format(capacity, q_heads, kv_heads, head_dim, KvFormat::Bf16, None)
    }

    #[cfg(test)]
    pub(crate) fn full_attention_format_for_test(
        &self,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        format: KvFormat,
    ) -> Result<FullAttentionMetalState> {
        self.full_attention_with_format(capacity, q_heads, kv_heads, head_dim, format, None)
    }

    #[cfg(test)]
    pub(crate) fn full_attention_f32_for_test(
        &self,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<FullAttentionMetalState> {
        self.full_attention_with_format(capacity, q_heads, kv_heads, head_dim, KvFormat::F32, None)
    }

    /// Like [`Self::full_attention`], on the bf16 K/V buffers of a prefill
    /// instead of a fresh allocation: the `prefix` rows (K and V views
    /// of the prefix, from their start) are already in place and the arena writes
    /// after them. Returns `None` (the caller allocates and seeds) if the resolved
    /// format is not dense bf16, if the views do not have the same length
    /// in whole rows, if the buffers lack room for `capacity`
    /// rows, if another writer already holds their reservation or if, once
    /// the reservation is taken, a live view covers it
    /// ([`crate::metal_backend::InPlaceClaim::try_after`]).
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::full_attention`].
    pub(crate) fn full_attention_adopting(
        &self,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        kv_bf16: bool,
        prefix: [&crate::metal_backend::SharedBf16Rows; 2],
    ) -> Result<Option<FullAttentionMetalState>> {
        self.full_attention_adopting_bf16(
            capacity,
            q_heads,
            kv_heads,
            head_dim,
            kv_bf16_dense(kv_bf16),
            prefix,
        )
    }

    /// Adoption of the dense variant (MTP/sinks), which ignores quantization
    /// like `full_attention_dense`, while honoring the forced f32.
    pub(crate) fn full_attention_dense_adopting(
        &self,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        kv_bf16: bool,
        prefix: [&crate::metal_backend::SharedBf16Rows; 2],
    ) -> Result<Option<FullAttentionMetalState>> {
        self.full_attention_adopting_bf16(
            capacity,
            q_heads,
            kv_heads,
            head_dim,
            super::kv_element_bytes(kv_bf16) == GpuElement::Bf16.byte_size(),
            prefix,
        )
    }

    fn full_attention_adopting_bf16(
        &self,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        bf16: bool,
        prefix: [&crate::metal_backend::SharedBf16Rows; 2],
    ) -> Result<Option<FullAttentionMetalState>> {
        let kv_dim = kv_heads * head_dim;
        let [key_len, value_len] = prefix.map(crate::metal_backend::SharedBf16Rows::len);
        if key_len != value_len || kv_dim == 0 || key_len % kv_dim != 0 {
            return Ok(None);
        }
        let floor = key_len / kv_dim;
        if !bf16 || floor > capacity {
            return Ok(None);
        }
        let buffers = prefix.map(|view| view.buffer().to_owned());
        let bytes = kv_heads
            .checked_mul(head_dim)
            .and_then(|kv_dim| kv_dim.checked_mul(capacity))
            .and_then(|cells| cells.checked_mul(GpuElement::Bf16.byte_size()))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| InferError::Config("adopted KV capacity overflows".to_string()))?;
        if buffers.iter().any(|buffer| buffer.length() < bytes) {
            return Ok(None);
        }
        // Claim taken then revalidated: no live view (longer snapshot,
        // published in-place extension) covers the rows that the arena
        // will write.
        let Some(claim) = crate::metal_backend::InPlaceClaim::try_after(prefix) else {
            return Ok(None);
        };
        let mut state = self.full_attention_with_format(
            capacity,
            q_heads,
            kv_heads,
            head_dim,
            KvFormat::Bf16,
            Some(buffers),
        )?;
        state.len = floor;
        state.floor = floor;
        state.adopted = Some(AdoptedKv {
            queue: self.queue.clone(),
            _claim: claim,
        });
        Ok(Some(state))
    }

    pub(super) fn full_attention_with_format(
        &self,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        format: KvFormat,
        existing: Option<[Buffer; 2]>,
    ) -> Result<FullAttentionMetalState> {
        if capacity == 0 || q_heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(InferError::Config(
                "FullAttentionMetalState: zero dimension".to_string(),
            ));
        }
        // R4: GQA requires q_heads to be a multiple of kv_heads (kv_group = q_heads/kv_heads).
        if !q_heads.is_multiple_of(kv_heads) {
            return Err(InferError::Config(format!(
                "invalid GQA: q_heads={q_heads} not a multiple of kv_heads={kv_heads}"
            )));
        }
        let kv_dim = kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| InferError::Config("kv_dim overflows".to_string()))?;
        let cells = capacity
            .checked_mul(kv_dim)
            .ok_or_else(|| InferError::Config("KV capacity overflows".to_string()))?;
        // Only the d128/d256 2-pass attention reads the quantized KV.
        let quant = if format.is_quantized() {
            Some(self.kv_quant(format, head_dim, cells)?)
        } else {
            None
        };
        let payload = |encoding: KvEncoding| {
            let len = encoding.payload_len(cells).ok_or_else(|| {
                InferError::Config(format!("KV {format:?}: {cells} cells not grouped"))
            })?;
            alloc_tensor(&self.device, self.options, len, encoding.element())
        };
        let (keys, values) = match existing {
            Some([keys, values]) if format == KvFormat::Bf16 => (
                GpuTensor::adopt(keys, cells, GpuElement::Bf16)?,
                GpuTensor::adopt(values, cells, GpuElement::Bf16)?,
            ),
            Some(_) => {
                return Err(InferError::Config(format!(
                    "KV adopted as {format:?}: only dense bf16 can be"
                )))
            }
            None => (payload(format.keys())?, payload(format.values())?),
        };
        Ok(FullAttentionMetalState {
            keys,
            values,
            format,
            quant,
            adopted: None,
            floor: 0,
            base: 0,
            capacity,
            len: 0,
            q_heads,
            kv_heads,
            head_dim,
            queue: self.queue.clone(),
            scratch: self.scratch.clone(),
            attention_naive: self.attention_decode_naive.clone(),
            attention_flash: self.attention_decode_flash.clone(),
            attention_flash_d256: self.attention_decode_flash_d256.clone(),
            attention_2pass_1: self.attention_decode_2pass_1.clone(),
            attention_2pass_1_d128: self.attention_decode_2pass_1_d128.clone(),
            attention_naive_bf16: self.attention_decode_naive_bf16.clone(),
            attention_flash_bf16: self.attention_decode_flash_bf16.clone(),
            attention_flash_d256_bf16: self.attention_decode_flash_d256_bf16.clone(),
            attention_2pass_1_bf16: self.attention_decode_2pass_1_bf16.clone(),
            attention_2pass_1_d128_bf16: self.attention_decode_2pass_1_d128_bf16.clone(),
            attention_2pass_2: self.attention_decode_2pass_2.clone(),
            attention_2pass_2_d128: self.attention_decode_2pass_2_d128.clone(),
            copy_at: self.copy_at_kernel.clone(),
            copy_at_f32_to_bf16: self.copy_at_f32_to_bf16_kernel.clone(),
            copy_at_bf16: self.copy_at_bf16_kernel.clone(),
            copy_at_bf16_to_f32: self.copy_at_bf16_to_f32_kernel.clone(),
            rope_append_kv: self.rope_append_kv_kernels.clone(),
            sinks: None,
        })
    }

    /// Compiles (once) the attention kernels with sinks.
    fn sink_kernels(&self) -> Result<&SinkKernels> {
        if let Some(kernels) = self.sink_kernels.get() {
            return Ok(kernels);
        }
        let mut pipelines = super::kernels::compile_kernels(
            &self.device,
            super::kernels::ATTENTION_SINK_KERNELS,
            &[
                "attention_decode_naive_sink_f32",
                "attention_decode_naive_sink_bf16",
                "attention_decode_2pass_2_d128_sink_f32",
            ],
            true,
        )?
        .into_iter();
        let mut next = || {
            pipelines
                .next()
                .ok_or_else(|| InferError::Metal("sink pipeline missing".to_string()))
        };
        let kernels = SinkKernels {
            naive_f32: next()?,
            naive_bf16: next()?,
            two_pass_2_d128: next()?,
        };
        Ok(self.sink_kernels.get_or_init(|| kernels))
    }

    /// Encodes the q/gate de-interleaving in a SHARED encoder: resident `proj [2·q_dim]`
    /// → resident `q_out [q_dim]` + `gate_out [q_dim]`, with no commit/readback.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows.
    pub(crate) fn encode_split_q_gate(
        &self,
        encoder: &ComputeCommandEncoderRef,
        proj: &BufferRef,
        q_out: &BufferRef,
        gate_out: &BufferRef,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        self.encode_split_q_gate_with_offset(encoder, proj, 0, q_out, gate_out, num_heads, head_dim)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + offset + dimensions"
    )]
    pub(super) fn encode_split_q_gate_with_offset(
        &self,
        encoder: &ComputeCommandEncoderRef,
        proj: &BufferRef,
        proj_offset: u64,
        q_out: &BufferRef,
        gate_out: &BufferRef,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let q_dim = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| InferError::Dimension("split q/gate q_dim overflows".to_string()))?;
        let dims: [u32; 2] = [
            u32::try_from(num_heads)
                .map_err(|_| InferError::Dimension("num_heads outside u32".to_string()))?,
            u32::try_from(head_dim)
                .map_err(|_| InferError::Dimension("head_dim outside u32".to_string()))?,
        ];
        encoder.set_compute_pipeline_state(&self.split_q_gate_kernel);
        encoder.set_buffer(0, Some(proj), proj_offset);
        encoder.set_buffer(1, Some(q_out), 0);
        encoder.set_buffer(2, Some(gate_out), 0);
        encoder.set_bytes(
            3,
            std::mem::size_of::<[u32; 2]>() as u64,
            dims.as_ptr().cast::<c_void>(),
        );
        let width = self.split_q_gate_kernel.thread_execution_width().max(1);
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_threads(MTLSize::new(q_dim as u64, 1, 1), MTLSize::new(width, 1, 1));
        crate::metal_backend::post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Encodes the output gate `out = ctx · σ(gate)` in a SHARED encoder
    /// (resident buffers `[n]`), with no commit/readback.
    ///
    /// # Errors
    ///
    /// Returns an error if `n` overflows `u32`.
    pub(crate) fn encode_attn_gate(
        &self,
        encoder: &ComputeCommandEncoderRef,
        ctx: &BufferRef,
        gate: &BufferRef,
        out: &BufferRef,
        n: usize,
    ) -> Result<()> {
        let len = u32::try_from(n)
            .map_err(|_| InferError::Dimension("attn_gate n outside u32".to_string()))?;
        encoder.set_compute_pipeline_state(&self.attn_gate_kernel);
        encoder.set_buffer(0, Some(ctx), 0);
        encoder.set_buffer(1, Some(gate), 0);
        encoder.set_buffer(2, Some(out), 0);
        encoder.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            std::ptr::from_ref(&len).cast::<c_void>(),
        );
        let width = self.attn_gate_kernel.thread_execution_width().max(1);
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_threads(MTLSize::new(n as u64, 1, 1), MTLSize::new(width, 1, 1));
        crate::metal_backend::post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Encodes per-head rms_norm + RoPE at the `position` of the current token (single-query)
    /// in a SHARED encoder: `input [heads·head_dim]` → `output [heads·head_dim]`.
    /// `weight` = per-head norm `[head_dim]`, `None` without QK-norm (Llama,
    /// Mistral: rotation only). Reproduces `rms_norm_rope_heads_at`
    /// (decoder.rs): rotates at `position`, NOT at the row index.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows `u32`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror of the rms_norm+RoPE parameters (dims + position + frequencies)"
    )]
    pub(crate) fn encode_rms_norm_rope_decode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        weight: Option<&BufferRef>,
        output: &BufferRef,
        num_heads: usize,
        head_dim: usize,
        rope_dims: usize,
        frequencies: &BufferRef,
        position: usize,
        eps: f32,
    ) -> Result<()> {
        self.encode_rms_norm_rope_decode_with_offset(
            encoder,
            input,
            0,
            weight,
            output,
            num_heads,
            head_dim,
            rope_dims,
            frequencies,
            position,
            eps,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirror of the rms_norm+RoPE parameters (dims + position + frequencies)"
    )]
    pub(super) fn encode_rms_norm_rope_decode_with_offset(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        input_offset: u64,
        weight: Option<&BufferRef>,
        output: &BufferRef,
        num_heads: usize,
        head_dim: usize,
        rope_dims: usize,
        frequencies: &BufferRef,
        position: usize,
        eps: f32,
    ) -> Result<()> {
        let dims = rope_dims_param(num_heads, head_dim, rope_dims, position)?;
        self.encode_rms_norm_rope_decode_param(
            encoder,
            input,
            input_offset,
            weight,
            output,
            num_heads,
            dims,
            frequencies,
            eps,
        )
    }

    /// RoPE core of decode: `dims = [heads, head_dim, rope_dims, position]` bound by
    /// host bytes (historical path) or by GPU buffer (GPU position).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror of the rms_norm+RoPE parameters (bound dims + frequencies)"
    )]
    pub(super) fn encode_rms_norm_rope_decode_param(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        input_offset: u64,
        weight: Option<&BufferRef>,
        output: &BufferRef,
        num_heads: usize,
        dims: U32x4Param<'_>,
        frequencies: &BufferRef,
        eps: f32,
    ) -> Result<()> {
        let params = rope_params(eps, frequencies, weight.is_none());
        encoder.set_compute_pipeline_state(&self.rope_decode_kernel);
        encoder.set_buffer(0, Some(input), input_offset);
        // Without a norm, the kernel reads no gain: the input serves as a valid binding.
        encoder.set_buffer(1, Some(weight.unwrap_or(input)), 0);
        encoder.set_buffer(2, Some(output), 0);
        dims.bind(encoder, 3);
        encoder.set_bytes(
            4,
            std::mem::size_of_val(&params) as u64,
            params.as_ptr().cast::<c_void>(),
        );
        encoder.set_buffer(5, Some(frequencies), 0);
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(u64::from(to_u32(num_heads, "rope num_heads")?), 1, 1),
            MTLSize::new(256, 1, 1),
        );
        crate::metal_backend::post_dispatch_barrier(encoder);
        Ok(())
    }
}

/// Block of K or V rows (arena seed, prefix of an extension):
/// CPU slice, or view of a shared GPU buffer copied on the GPU, in f32 or in
/// bits bf16.
#[derive(Clone, Copy, Debug)]
pub(crate) enum KvSegment<'a> {
    Cpu(&'a [f32]),
    CpuBf16(&'a [u16]),
    Shared(&'a crate::metal_backend::SharedF32Rows),
    SharedBf16(&'a crate::metal_backend::SharedBf16Rows),
}

impl<'a> KvSegment<'a> {
    /// Values in f32: borrowed, or widened (exact) from bf16.
    pub(crate) fn as_f32(&self) -> std::borrow::Cow<'a, [f32]> {
        let bf16 = match *self {
            Self::Cpu(data) => return std::borrow::Cow::Borrowed(data),
            Self::Shared(rows) => return std::borrow::Cow::Borrowed(rows.as_slice()),
            Self::CpuBf16(data) => data,
            Self::SharedBf16(rows) => rows.as_slice(),
        };
        std::borrow::Cow::Owned(
            bf16.iter()
                .map(|&bits| f32::from_bits(u32::from(bits) << 16))
                .collect(),
        )
    }

    /// Number of elements, without reading the data.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Cpu(data) => data.len(),
            Self::CpuBf16(data) => data.len(),
            Self::Shared(rows) => rows.len(),
            Self::SharedBf16(rows) => rows.len(),
        }
    }

    /// Source shared buffer, start byte and element, for a GPU copy.
    pub(crate) fn shared(&self) -> Option<(&'a metal::BufferRef, u64, GpuElement)> {
        match *self {
            Self::Shared(rows) => Some((rows.buffer(), rows.byte_offset(), GpuElement::F32)),
            Self::SharedBf16(rows) => Some((rows.buffer(), rows.byte_offset(), GpuElement::Bf16)),
            Self::Cpu(_) | Self::CpuBf16(_) => None,
        }
    }
}

/// Reservation of a prefill buffer adopted by an arena. The drop waits for the
/// end of the commands already submitted on the decode queue (executed in
/// submission order) before giving back the right to write: an exit on
/// error can leave decode steps in flight.
#[derive(Debug)]
struct AdoptedKv {
    queue: CommandQueue,
    _claim: crate::metal_backend::InPlaceClaim,
}

impl Drop for AdoptedKv {
    fn drop(&mut self) {
        let command_buffer = self.queue.new_command_buffer();
        // Empty drain: must stay possible under a thermal pause to release
        // the leases after already committed work, without any compute.
        command_buffer.commit();
        command_buffer.wait_until_completed();
    }
}

/// **GPU-resident** full-attn KV cache of ONE layer (10 layers on Qwen3.6).
///
/// Replaces, behind the resident decode flag, the append-only CPU `Vec<f32>`
/// (`decoder.rs` `LayerKvCache.keys/values`) and the CPU attention
/// (`cached_attention_one`). The `keys`/`values` buffers are **persistent**
/// (allocated once via [`DecodeResidentState::persistent`], capacity bounded by
/// `prefill_len + max_new_tokens`) and stay GPU-resident between tokens.
///
/// **Not cloneable** (Codex reservation D): a resident GPU state is bound to a
/// session; the `Clone` of the enclosing cache must reset it to `None` (drop of the
/// buffers), never share it. Wired in 1b.3.
#[derive(Debug)]
pub(crate) struct FullAttentionMetalState {
    /// Payload: f32, bf16, or u8 codes of a quantized format.
    keys: GpuTensor,
    values: GpuTensor,
    format: KvFormat,
    /// Scales and write kernels, present if and only if `format`
    /// is quantized.
    quant: Option<KvQuant>,
    /// K/V buffers of an adopted prefill: exclusive right on their reservation,
    /// given back after the end of the queue's commands.
    adopted: Option<AdoptedKv>,
    /// Rows of the adopted prefix, seen by the CPU cache: never rewritten,
    /// `len` does not go below them.
    floor: usize,
    /// Absolute rows absent before row 0 of the buffer (sliding
    /// layer bounded to its window, see [`Self::rebase`]). `capacity`,
    /// `len` and `floor` count the buffer's rows; the public API
    /// (`len()`, `truncate`, `read_rows`, `seed_segments`, window) speaks in
    /// absolute rows.
    base: usize,
    capacity: usize,
    len: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    // Shared resources (cheap clones of the arena) → self-sufficient state.
    queue: CommandQueue,
    scratch: ScratchPool,
    attention_naive: ComputePipelineState,
    attention_flash: ComputePipelineState,
    attention_flash_d256: ComputePipelineState,
    attention_2pass_1: ComputePipelineState,
    attention_2pass_1_d128: ComputePipelineState,
    attention_naive_bf16: ComputePipelineState,
    attention_flash_bf16: ComputePipelineState,
    attention_flash_d256_bf16: ComputePipelineState,
    attention_2pass_1_bf16: ComputePipelineState,
    attention_2pass_1_d128_bf16: ComputePipelineState,
    attention_2pass_2: ComputePipelineState,
    attention_2pass_2_d128: ComputePipelineState,
    copy_at: ComputePipelineState,
    copy_at_f32_to_bf16: ComputePipelineState,
    copy_at_bf16: ComputePipelineState,
    copy_at_bf16_to_f32: ComputePipelineState,
    /// Fused K rotation and K/V append, f32 then bf16 KV; then the same
    /// preceded by the Q rotation (TTS frame).
    rope_append_kv: [ComputePipelineState; 4],
    /// Learned sinks per head (flint) and their kernels; `None` = historical
    /// attention, no-sink kernels unchanged.
    sinks: Option<AttentionSinks>,
}

/// Pipelines of the decode attention with sinks (distinct source, see
/// `ATTENTION_SINK_KERNELS`).
#[derive(Clone, Debug)]
pub(crate) struct SinkKernels {
    naive_f32: ComputePipelineState,
    naive_bf16: ComputePipelineState,
    two_pass_2_d128: ComputePipelineState,
}

/// `[q_heads]` f32 buffer of the sinks of a layer and associated kernels.
#[derive(Clone, Debug)]
struct AttentionSinks {
    buffer: Buffer,
    kernels: SinkKernels,
}

impl FullAttentionMetalState {
    /// Physical bytes of the K/V payloads (excluding quantized scales).
    #[cfg(feature = "tts")]
    pub(crate) fn payload_allocated_bytes(&self) -> usize {
        (self.keys.buffer().allocated_size() + self.values.buffer().allocated_size()) as usize
    }
    /// Attaches the learned sinks `[q_heads]` (f32) of the layer: decode
    /// attention then goes through the sink kernels (windowed naive or d128
    /// 2-pass), never through flash. Rejected on a quantized KV, whose 2-pass
    /// has no sink variant.
    ///
    /// # Errors
    ///
    /// Returns an error if the KV is quantized, if the buffer is too short or
    /// if kernel compilation fails.
    pub(crate) fn set_sinks(&mut self, arena: &DecodeResidentState, buffer: Buffer) -> Result<()> {
        if self.quant.is_some() {
            return Err(InferError::Config(format!(
                "attention sinks on KV {:?} unsupported",
                self.format
            )));
        }
        let needed = self
            .q_heads
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| InferError::Dimension("sinks: size overflows".to_string()))?;
        if buffer.length() < needed {
            return Err(InferError::Dimension(format!(
                "sinks: buffer of {} bytes, expected {needed}",
                buffer.length()
            )));
        }
        // The setup already folded this KV back to dense: reported once, like the
        // `KV_QUANT` fallback of layers without quantized attention.
        if crate::runtime_flags::kv_quant_format().is_quantized() {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                stderrln!("SARAGOSSA_RUST_KV_QUANT ignored (sink layers): resident KV dense");
            });
        }
        self.sinks = Some(AttentionSinks {
            buffer,
            kernels: arena.sink_kernels()?.clone(),
        });
        Ok(())
    }

    /// Tells whether the layer carries sinks (row-wise paths rejected).
    pub(super) fn has_sinks(&self) -> bool {
        self.sinks.is_some()
    }

    /// Tells whether fused norm+RoPE+append K/V accept this cache (f32 or
    /// bf16): otherwise [`Self::encode_rope_qk_append_kv`] returns `false`.
    #[cfg(feature = "tts")]
    pub(super) fn supports_fused_rope_append(&self) -> bool {
        !self.format.is_quantized()
    }

    /// Returns the dimension of a KV row (`kv_heads * head_dim`).
    pub(crate) fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Returns the number of valid rows (= current position), including
    /// the rows absent before the buffer.
    pub(crate) fn len(&self) -> usize {
        self.base + self.len
    }

    /// Rows written in the buffer, from its row 0.
    pub(super) fn stored_len(&self) -> usize {
        self.len
    }

    /// Dense scope specific to the drafter, with no shared prefix or sinks.
    pub(super) fn dflash_dense_unadopted(&self) -> bool {
        self.quant.is_none() && self.sinks.is_none() && self.adopted.is_none() && self.floor == 0
    }

    /// The next proposal must still see its whole committed window.
    pub(super) fn check_dflash_window(&self, context: usize, window: Option<usize>) -> Result<()> {
        let earliest = window.map_or(0, |w| context.saturating_sub(w));
        if self.base > earliest {
            return Err(InferError::Dimension(format!(
                "DFlash base {} > window start {earliest} (context {context})",
                self.base
            )));
        }
        Ok(())
    }

    /// Declares `base` absolute rows absent before row 0 of a still
    /// empty arena: the next seed carries the rows `[base, n)` (sliding
    /// layer bounded to its window). The kernels read the buffer as
    /// before; only the translation of absolute positions changes.
    ///
    /// # Errors
    ///
    /// Returns an error if the arena already holds rows or an adopted prefix.
    pub(crate) fn rebase(&mut self, base: usize) -> Result<()> {
        if self.len != 0 || self.floor != 0 || self.adopted.is_some() {
            return Err(InferError::Dimension(format!(
                "KV base {base} on an arena of {} rows (floor {})",
                self.len, self.floor
            )));
        }
        self.base = base;
        Ok(())
    }

    /// Buffer row of the absolute row `row`.
    fn stored_row(&self, row: usize, label: &str) -> Result<usize> {
        row.checked_sub(self.base).ok_or_else(|| {
            InferError::Dimension(format!(
                "{label}: row {row} outside the bounded K/V (base {})",
                self.base
            ))
        })
    }

    /// Truncates the number of valid K/V rows without copying the buffers.
    ///
    /// # Errors
    ///
    /// Returns an error if `len` exceeds the allocated capacity or goes below
    /// the adopted prefix or the base.
    /// Dense f32 K/V buffers without base (gather of the sparse Flash-Next QSA):
    /// row `r` starts at element `r · kv_heads · head_dim`.
    ///
    /// # Errors
    ///
    /// Returns an error if the KV is not f32, has a base, or is segmented.
    pub(super) fn dense_f32_buffers(&self) -> Result<(&BufferRef, &BufferRef)> {
        if self.format != KvFormat::F32 || self.base != 0 || self.adopted.is_some() {
            return Err(InferError::Config(
                "f32 dense KV without base expected for the gather".to_string(),
            ));
        }
        Ok((self.keys.buffer(), self.values.buffer()))
    }

    /// Sets the valid length of an f32 KV filled outside `append` (rows copied
    /// by a gather in the same command buffer).
    ///
    /// # Errors
    ///
    /// Returns an error if `len` exceeds the capacity or if the KV is not f32.
    pub(super) fn set_gathered_len(&mut self, len: usize) -> Result<()> {
        if self.format != KvFormat::F32 || self.base != 0 || len > self.capacity {
            return Err(InferError::Dimension(format!(
                "gather KV: length {len} on {} rows",
                self.capacity
            )));
        }
        self.len = len;
        Ok(())
    }

    pub(crate) fn truncate(&mut self, len: usize) -> Result<()> {
        let stored = self.stored_row(len, "truncate KV")?;
        if stored > self.capacity || stored < self.floor {
            return Err(InferError::Dimension(format!(
                "truncate KV {len} outside [{}, {}] (base, adopted prefix, capacity)",
                self.base + self.floor,
                self.base + self.capacity
            )));
        }
        self.len = stored;
        Ok(())
    }

    /// After a tree verification appended from absolute row
    /// `first`, brings the rows of the accepted path back to the end of the prefix: row
    /// `first + path[j]` moves to `first + j`, then the KV is truncated to
    /// `first + path.len()`. Copies in increasing `j` order: `path` being
    /// strictly increasing from 0, each source is read before a
    /// destination overwrites it (`[0, 2, 3]`: 2 → 1 then 3 → 2). CPU copy of the
    /// shared buffers: no command buffer may be in flight.
    ///
    /// # Errors
    ///
    /// Returns an error on a quantized KV, an invalid path or rows
    /// outside the valid rows or below the adopted prefix.
    #[expect(
        unsafe_code,
        reason = "CPU copy of rows of a StorageModeShared MTLBuffer outside a command buffer"
    )]
    #[cfg(any(feature = "devtools", test))]
    pub(crate) fn compact_tree_rows(&mut self, first: usize, path: &[usize]) -> Result<()> {
        let valid = path.first() == Some(&0) && path.windows(2).all(|pair| pair[0] < pair[1]);
        let stored = self.stored_row(first, "tree KV compaction")?;
        let last = path.last().map_or(stored, |&row| stored + row);
        if self.quant.is_some() || !valid || stored < self.floor || last >= self.len {
            return Err(InferError::Dimension(format!(
                "tree KV compaction: path {path:?} from {first} outside the {} rows \
                 (floor {}, quantized={})",
                self.len(),
                self.base + self.floor,
                self.quant.is_some()
            )));
        }
        let kv_dim = self.kv_dim();
        for tensor in [&self.keys, &self.values] {
            let element_bytes = match tensor.element() {
                GpuElement::F32 => std::mem::size_of::<f32>(),
                GpuElement::Bf16 => std::mem::size_of::<u16>(),
                element => {
                    return Err(InferError::Metal(format!(
                        "tree KV compaction on a {element:?} buffer"
                    )));
                }
            };
            let row_bytes = kv_dim * element_bytes;
            if (last + 1) * kv_dim > tensor.len() {
                return Err(InferError::Dimension(
                    "tree KV compaction outside the buffer".to_string(),
                ));
            }
            let contents = tensor.buffer().contents().cast::<u8>();
            if contents.is_null() {
                return Err(InferError::Metal(
                    "StorageModeShared MTLBuffer without CPU pointer".to_string(),
                ));
            }
            for (j, &row) in path.iter().enumerate().filter(|&(j, &row)| j != row) {
                // SAFETY: StorageModeShared buffer with no command buffer in flight;
                // rows `stored + row` and `stored + j` (j < row) within the
                // `last + 1 ≤ len` verified rows; source and destination
                // are distinct whole rows, `copy` tolerates any overlap.
                unsafe {
                    std::ptr::copy(
                        contents.add((stored + row) * row_bytes),
                        contents.add((stored + j) * row_bytes),
                        row_bytes,
                    );
                }
            }
        }
        self.len = stored + path.len();
        Ok(())
    }

    /// Simulates an adopted prefix of `floor` rows (immutable) for the tests.
    #[cfg(test)]
    pub(super) fn set_floor_for_test(&mut self, floor: usize) {
        self.floor = floor;
    }

    /// Returns the capacity in rows.
    pub(super) fn scratch(&self) -> &ScratchPool {
        &self.scratch
    }

    pub(super) fn attention_2pass_2_d128(&self) -> &ComputePipelineState {
        &self.attention_2pass_2_d128
    }

    pub(super) fn attention_2pass_2(&self) -> &ComputePipelineState {
        &self.attention_2pass_2
    }

    /// Advances `len` by `rows` rows appended by a row-wise kernel.
    ///
    /// # Errors
    ///
    /// Returns an error if the capacity would be exceeded.
    pub(super) fn advance_len(&mut self, rows: usize) -> Result<()> {
        let next = self
            .len
            .checked_add(rows)
            .filter(|next| *next <= self.capacity);
        match next {
            Some(next) => {
                self.len = next;
                Ok(())
            }
            None => Err(InferError::Dimension(format!(
                "resident KV append: {} + {rows} rows exceeds the capacity {}",
                self.len, self.capacity
            ))),
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Reads back `rows` K/V rows (rope'd, f32) from row `from`, to
    /// bring back to the CPU cache the rows added by a row-wise kernel.
    /// A quantized KV returns its dequantized values; a re-seed
    /// requantizes them with the same codes, the scale possibly varying by one ulp.
    ///
    /// # Errors
    ///
    /// Returns an error if `from + rows` exceeds the valid rows.
    pub(crate) fn read_rows(&self, from: usize, rows: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let from = self.stored_row(from, "read KV rows")?;
        let end = from
            .checked_add(rows)
            .filter(|end| *end <= self.len)
            .ok_or_else(|| {
                InferError::Dimension(format!(
                    "read KV rows: {from} + {rows} outside the {} valid rows",
                    self.len
                ))
            })?;
        let kv_dim = self.kv_dim();
        let offset = from
            .checked_mul(kv_dim)
            .ok_or_else(|| InferError::Dimension("read KV rows: offset overflows".to_string()))?;
        let count = (end - from)
            .checked_mul(kv_dim)
            .ok_or_else(|| InferError::Dimension("read KV rows: length overflows".to_string()))?;
        if let Some(quant) = &self.quant {
            return Ok((
                quant.keys.read_rows(&self.keys, from, end - from, kv_dim)?,
                quant
                    .values
                    .read_rows(&self.values, from, end - from, kv_dim)?,
            ));
        }
        Ok((
            read_f32_at(&self.keys, offset, count)?,
            read_f32_at(&self.values, offset, count)?,
        ))
    }

    /// Returns the KV format (dense or quantized): the only source for
    /// choosing a path according to the storage, `keys().element()` not telling
    /// Q8 from Q4.
    pub(crate) fn format(&self) -> KvFormat {
        self.format
    }

    /// Metadata of the quantized KV, `None` for a dense KV.
    pub(super) fn quant(&self) -> Option<&KvQuant> {
        self.quant.as_ref()
    }

    /// Returns the resident buffer of the keys (`capacity * kv_dim`).
    pub(crate) fn keys(&self) -> &GpuTensor {
        &self.keys
    }

    /// Returns the resident buffer of the values (`capacity * kv_dim`).
    pub(crate) fn values(&self) -> &GpuTensor {
        &self.values
    }

    /// Returns the number of query heads.
    pub(crate) fn q_heads(&self) -> usize {
        self.q_heads
    }

    /// Returns the number of key/value heads.
    pub(crate) fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    /// Returns the dimension of a head.
    pub(crate) fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Re-injects `n_rows` K/V rows (rope'd) from the prefill, at offset 0, and
    /// sets `len = n_rows`. `keys_rows`/`values_rows` are the prefill's CPU `Vec`s
    /// (`[n_rows, kv_dim]`, row-major).
    ///
    /// # Errors
    ///
    /// Returns an error if `n_rows > capacity` or if the lengths do not equal
    /// `n_rows * kv_dim`.
    #[cfg(test)]
    pub(crate) fn seed(
        &mut self,
        keys_rows: &[f32],
        values_rows: &[f32],
        n_rows: usize,
    ) -> Result<()> {
        self.seed_segments(
            &[KvSegment::Cpu(keys_rows)],
            &[KvSegment::Cpu(values_rows)],
            n_rows,
        )
    }

    /// Re-injects the K/V prefix from segments of contiguous rows laid end
    /// to end: no intermediate buffer of the size of the KV.
    ///
    /// # Errors
    ///
    /// Returns an error if `n_rows > capacity` or if the segments do not add up to
    /// `n_rows * kv_dim`.
    pub(crate) fn seed_segments(
        &mut self,
        keys_segments: &[KvSegment<'_>],
        values_segments: &[KvSegment<'_>],
        n_rows: usize,
    ) -> Result<()> {
        // Adopted arena: the segments follow the prefix already in place, starting
        // from the floor, never rewritten. Bounded arena: they start
        // at the base.
        let first = self.floor;
        let n_rows = self.stored_row(n_rows, "seed KV")?;
        if n_rows > self.capacity || first > n_rows {
            return Err(InferError::Dimension(format!(
                "seed KV {first}..{n_rows} outside [{}, {}]",
                self.floor, self.capacity
            )));
        }
        let kv_dim = self.kv_dim();
        let expected = (n_rows - first)
            .checked_mul(kv_dim)
            .ok_or_else(|| InferError::Dimension("seed KV overflows".to_string()))?;
        let keys_len: usize = keys_segments.iter().map(KvSegment::len).sum();
        let values_len: usize = values_segments.iter().map(KvSegment::len).sum();
        if keys_len != expected || values_len != expected {
            return Err(InferError::Dimension(format!(
                "seed KV: expected {expected} (={n_rows}×{kv_dim}), got keys={keys_len} values={values_len}"
            )));
        }
        if let Some(quant) = &self.quant {
            if first > 0 {
                return Err(InferError::Dimension(
                    "quantized seed KV after an adopted prefix".to_string(),
                ));
            }
            self.seed_quantized(quant, keys_segments, values_segments)?;
            self.len = n_rows;
            return Ok(());
        }
        // C1B diagnostic: bf16 rounding of the seed on K alone or V alone, f32 buffers.
        let (round_keys, round_values) = match self.keys.element() {
            GpuElement::F32 => (kv_bf16_sim_konly(), kv_bf16_sim_vonly()),
            _ => (false, false),
        };
        // GPU views are copied on the GPU: a CPU write into the fresh
        // arena paid a page fault per 16 KiB (2.2 s at 256k).
        let mut gpu_copies = Vec::new();
        for (tensor, segments, round) in [
            (&self.keys, keys_segments, round_keys),
            (&self.values, values_segments, round_values && !round_keys),
        ] {
            let mut offset = first * kv_dim;
            for segment in segments {
                // A bf16 segment seeds a bf16 arena identically; an f32
                // arena (short tail, short DFlash) receives it widened: rounded values.
                match (segment.shared(), tensor.element()) {
                    (Some((buffer, byte_offset, input)), GpuElement::F32 | GpuElement::Bf16)
                        if !round =>
                    {
                        gpu_copies.push((
                            buffer,
                            byte_offset,
                            input,
                            tensor,
                            offset,
                            segment.len(),
                        ));
                    }
                    (_, GpuElement::F32) if round => {
                        let rounded: Vec<f32> = segment
                            .as_f32()
                            .iter()
                            .copied()
                            .map(bf16_round_f32)
                            .collect();
                        write_f32_at(tensor, offset, &rounded)?;
                    }
                    (_, GpuElement::F32) => write_f32_at(tensor, offset, &segment.as_f32())?,
                    (_, GpuElement::Bf16) if matches!(segment, KvSegment::CpuBf16(_)) => {
                        if let KvSegment::CpuBf16(bits) = segment {
                            crate::metal_backend::write_u16_buffer_at(
                                tensor.buffer(),
                                offset,
                                bits,
                            )?;
                        }
                    }
                    (_, GpuElement::Bf16) => {
                        write_f32_as_bf16_at(tensor, offset, &segment.as_f32())?;
                    }
                    (_, element @ (GpuElement::U32 | GpuElement::U8)) => {
                        return Err(InferError::Metal(format!(
                            "seed KV on an invalid {element:?} buffer"
                        )));
                    }
                }
                offset += segment.len();
            }
        }
        // Command buffer created only if it will be committed (see `seed_quantized`):
        // segments all on CPU (tail of an adopted arena, fallback, rounding
        // diagnostic), nothing to submit.
        if !gpu_copies.is_empty() {
            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            let encoder_guard = EncoderEndGuard::new(encoder);
            for (buffer, byte_offset, input, tensor, offset, len) in gpu_copies {
                self.encode_copy_at(
                    encoder,
                    buffer,
                    byte_offset,
                    input,
                    tensor.buffer(),
                    tensor.element(),
                    offset,
                    len,
                )?;
            }
            encoder_guard.end();
            commit_and_wait(command_buffer)?;
        }
        self.len = n_rows;
        Ok(())
    }

    /// Seeding of a quantized KV: GPU segments quantized by the kernel,
    /// CPU segments by the CPU oracle (same bytes). Each segment must cover
    /// whole rows, the quantization grouping along a row.
    fn seed_quantized(
        &self,
        quant: &KvQuant,
        keys_segments: &[KvSegment<'_>],
        values_segments: &[KvSegment<'_>],
    ) -> Result<()> {
        let kv_dim = self.kv_dim();
        let mut gpu_segments = Vec::new();
        for (payload, tensor, segments) in [
            (&self.keys, &quant.keys, keys_segments),
            (&self.values, &quant.values, values_segments),
        ] {
            let mut row = 0;
            for segment in segments {
                if segment.len() % kv_dim != 0 {
                    return Err(InferError::Dimension(format!(
                        "quantized seed KV: segment of {} values outside rows of {kv_dim}",
                        segment.len()
                    )));
                }
                let rows = segment.len() / kv_dim;
                // The quantization kernel reads f32: a bf16 segment goes
                // through the CPU oracle, widened.
                match segment {
                    KvSegment::Shared(shared) if rows > 0 => {
                        gpu_segments.push((payload, tensor, *shared, row, rows));
                    }
                    KvSegment::Shared(_) => {}
                    KvSegment::Cpu(_) | KvSegment::CpuBf16(_) | KvSegment::SharedBf16(_) => {
                        tensor.write_rows(payload, row, kv_dim, &segment.as_f32())?;
                    }
                }
                row += rows;
            }
        }
        // Command buffer created only if it will be committed: a buffer never
        // committed stays counted by the queue (64 at most) for lack of an
        // autorelease pool, and blocks `new_command_buffer` after a few dozen
        // seedings.
        if gpu_segments.is_empty() {
            return Ok(());
        }
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        for (payload, tensor, shared, row, rows) in gpu_segments {
            tensor.encode_rows(
                encoder,
                payload,
                shared.buffer(),
                shared.byte_offset(),
                kv_dim,
                row,
                rows,
                kv_dim,
            )?;
        }
        encoder_guard.end();
        commit_and_wait(command_buffer)?;
        Ok(())
    }

    /// Appends the K/V (rope'd) of the current token at row `len`, with no readback
    /// (resident write). Increments `len`.
    ///
    /// # Errors
    ///
    /// Returns an error if `key`/`value` are not `kv_dim` long or if the
    /// capacity is reached (reservation R5: no silent corruption).
    pub(crate) fn append_row(&mut self, key: &[f32], value: &[f32]) -> Result<()> {
        let kv_dim = self.kv_dim();
        if key.len() != kv_dim || value.len() != kv_dim {
            return Err(InferError::Dimension(format!(
                "append KV: expected {kv_dim}, got key={} value={}",
                key.len(),
                value.len()
            )));
        }
        if self.len >= self.capacity {
            return Err(InferError::Dimension(format!(
                "append KV: capacity {} reached (overflow)",
                self.capacity
            )));
        }
        if let Some(quant) = &self.quant {
            quant.keys.write_rows(&self.keys, self.len, kv_dim, key)?;
            quant
                .values
                .write_rows(&self.values, self.len, kv_dim, value)?;
            self.len += 1;
            return Ok(());
        }
        let offset = self.len * kv_dim;
        match self.keys.element() {
            GpuElement::F32 => {
                write_f32_at(&self.keys, offset, key)?;
                write_f32_at(&self.values, offset, value)?;
            }
            GpuElement::Bf16 => {
                write_f32_as_bf16_at(&self.keys, offset, key)?;
                write_f32_as_bf16_at(&self.values, offset, value)?;
            }
            element @ (GpuElement::U32 | GpuElement::U8) => {
                return Err(InferError::Metal(format!(
                    "append KV on an invalid {element:?} buffer"
                )));
            }
        }
        self.len += 1;
        Ok(())
    }

    /// Single-query decode attention over the resident KV (rows `0..len`), in ONE
    /// command buffer. `q` is the rope'd CPU query of the current token (`[q_dim]`).
    /// Returns the **raw context** `[q_dim]` (the full-attn output gate stays
    /// applied by the caller, outside the kernel).
    ///
    /// Reservation **R1** (liveness) made structural: `q_buf`, `scores` and `out`
    /// are leases ([`ScratchLease`]) **local to this scope**, alive until AFTER
    /// the `wait`; the function only returns a `Vec<f32>`, never a `GpuTensor`
    /// or a lease, so no scratch buffer outlives its lease (no pool reuse
    /// while the GPU still references it).
    ///
    /// # Errors
    ///
    /// Returns an error if `q` does not have length `q_dim`, if the KV is empty, or
    /// if a dimension overflows / Metal execution fails.
    pub(crate) fn attention_decode(&self, q: &[f32]) -> Result<Vec<f32>> {
        self.attention_decode_windowed(q, 0)
    }

    /// Computes the decode attention over the KV rows `window_start..len`.
    ///
    /// # Errors
    ///
    /// Returns an error if the window is empty, a dimension overflows or
    /// Metal execution fails.
    pub(crate) fn attention_decode_windowed(
        &self,
        q: &[f32],
        window_start: usize,
    ) -> Result<Vec<f32>> {
        self.attention_decode_with(q, |encoder, q_buf, scores_buf, out_buf| {
            self.encode_attention_decode_windowed(encoder, q_buf, scores_buf, out_buf, window_start)
        })
    }

    /// GPU oracle of the windowed 2-pass with sink: forces the naive with sink on
    /// the rows `window_start..len`, whatever the production choice.
    #[cfg(test)]
    pub(crate) fn attention_decode_sink_naive(
        &self,
        q: &[f32],
        window_start: usize,
    ) -> Result<Vec<f32>> {
        let sinks = self
            .sinks
            .as_ref()
            .ok_or_else(|| InferError::Config("naive with sink without sinks".to_string()))?;
        let window_start = self.stored_row(window_start, "naive with sink")?;
        let dims = U32x4Param::Bytes([
            to_u32(self.q_heads, "q_heads")?,
            to_u32(self.kv_heads, "kv_heads")?,
            to_u32(self.head_dim, "head_dim")?,
            to_u32(self.len, "len")?,
        ]);
        self.attention_decode_with(q, |encoder, q_buf, scores_buf, out_buf| {
            self.encode_attention_decode_sink_naive(
                encoder,
                q_buf,
                scores_buf,
                out_buf,
                window_start,
                dims,
                sinks,
            )
        })
    }

    /// Forces the windowed 2-pass with sink, independently of the runtime flags
    /// (`SARAGOSSA_RUST_SDPA_2PASS=0` would make production fall back to the naive).
    #[cfg(test)]
    pub(crate) fn attention_decode_sink_two_pass(
        &self,
        q: &[f32],
        window_start: usize,
    ) -> Result<Vec<f32>> {
        let sinks = self
            .sinks
            .as_ref()
            .ok_or_else(|| InferError::Config("2-pass with sink without sinks".to_string()))?;
        let window_start = self.stored_row(window_start, "2-pass with sink")?;
        self.attention_decode_with(q, |encoder, q_buf, _scores, out_buf| {
            self.encode_attention_decode_sink_windowed_2pass(
                encoder,
                q_buf,
                out_buf,
                window_start,
                self.len,
                sinks,
            )
        })
    }

    /// Runs a decode attention encoding on the uploaded `q` and reads the output back.
    fn attention_decode_with(
        &self,
        q: &[f32],
        encode: impl FnOnce(&ComputeCommandEncoderRef, &BufferRef, &BufferRef, &BufferRef) -> Result<()>,
    ) -> Result<Vec<f32>> {
        if self.len == 0 {
            return Err(InferError::Dimension(
                "attention_decode on an empty KV".to_string(),
            ));
        }
        let q_dim = self
            .q_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| InferError::Dimension("attention_decode q_dim overflows".to_string()))?;
        if q.len() != q_dim {
            return Err(InferError::Dimension(format!(
                "attention_decode: q expected [{q_dim}], got {}",
                q.len()
            )));
        }
        // R1: LOCAL leases (uploaded q, scores, out), alive until after the wait;
        // nothing escapes. Scores sized to the CAPACITY (stride = len passed
        // to the kernel) → fixed-size buffer reused by the pool at each token.
        let score_cells = self
            .q_heads
            .checked_mul(self.capacity)
            .ok_or_else(|| InferError::Dimension("attention_decode scores overflow".to_string()))?;
        let q_buf = self.scratch.lease(q_dim, GpuElement::F32)?;
        write_f32_at(q_buf.tensor(), 0, q)?;
        let scores = self.scratch.lease(score_cells, GpuElement::F32)?;
        let out = self.scratch.lease(q_dim, GpuElement::F32)?;

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        encode(
            encoder,
            q_buf.tensor().buffer(),
            scores.tensor().buffer(),
            out.tensor().buffer(),
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;
        let context = read_f32_buffer(out.tensor().buffer(), q_dim)?;
        // `q_buf`, `scores`, `out` (leases) dropped HERE, after the readback.
        Ok(context)
    }

    /// Encodes the single-query decode attention in a SHARED encoder: reads resident `q_buf`
    /// and the resident KV (`0..len`), writes the raw context into `out_buf`
    /// (`scores_buf` = device scratch, size `q_heads·capacity`). No commit or
    /// readback → reused by the full-attn 1c orchestration. Core extracted from
    /// [`Self::attention_decode`] (now a wrapper).
    ///
    /// # Errors
    ///
    /// Returns an error if the KV is empty or if a dimension overflows.
    pub(crate) fn encode_attention_decode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buf: &BufferRef,
        scores_buf: &BufferRef,
        out_buf: &BufferRef,
    ) -> Result<()> {
        self.encode_attention_decode_windowed(encoder, q_buf, scores_buf, out_buf, 0)
    }

    pub(crate) fn encode_attention_decode_windowed(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buf: &BufferRef,
        scores_buf: &BufferRef,
        out_buf: &BufferRef,
        window_start: usize,
    ) -> Result<()> {
        if self.len == 0 {
            return Err(InferError::Dimension(
                "attention_decode on an empty KV".to_string(),
            ));
        }
        // Absolute window → buffer row: a bounded arena rereads the
        // same rows, in the same order, from an offset pointer.
        let window_start = self.stored_row(window_start, "attention_decode window")?;
        if window_start >= self.len {
            return Err(InferError::Dimension(format!(
                "attention_decode empty window: start={window_start}, len={}",
                self.len
            )));
        }
        let len = to_u32(self.len, "len")?;
        let sdpa_dims = U32x4Param::Bytes([
            to_u32(self.q_heads, "q_heads")?,
            to_u32(self.kv_heads, "kv_heads")?,
            to_u32(self.head_dim, "head_dim")?,
            len,
        ]);
        let two_pass_dims = U32x4Param::Bytes([
            to_u32(self.q_heads, "2pass q_heads")?,
            to_u32(self.kv_heads, "2pass kv_heads")?,
            len,
            to_u32(sdpa_2pass_blocks(self.len), "2pass blocks")?,
        ]);
        self.encode_attention_decode_dims(
            encoder,
            q_buf,
            scores_buf,
            out_buf,
            window_start,
            self.len,
            sdpa_dims,
            two_pass_dims,
        )
    }

    /// Decode attention whose length is read by the GPU in `ctrl`:
    /// row `row` over `ctrl[slot] + row + 1` rows. Same kernels and same
    /// flash/2-pass choice, fixed by the host bound `max_position + row + 1`.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows or if the 2-pass allocation fails.
    pub(crate) fn encode_attention_decode_gpu_position(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buf: &BufferRef,
        scores_buf: &BufferRef,
        out_buf: &BufferRef,
        rows: &GpuPositionRows<'_>,
        row: usize,
    ) -> Result<()> {
        // This path (MTP block) assumes a null window and has no sink
        // variant: explicit rejection rather than a wrong attention. The
        // GPU position is absolute: a bounded arena is rejected too.
        if self.sinks.is_some() || self.base != 0 {
            return Err(InferError::Config(
                "attention at GPU position with sinks or window unsupported".to_string(),
            ));
        }
        let len_bound = rows
            .position()
            .max_position
            .checked_add(row + 1)
            .ok_or_else(|| InferError::Dimension("GPU position len overflows".to_string()))?;
        self.encode_attention_decode_dims(
            encoder,
            q_buf,
            scores_buf,
            out_buf,
            0,
            len_bound,
            rows.sdpa(row),
            rows.sdpa_2pass(row),
        )
    }

    /// SDPA decode core. `len_bound` (= host len, or bound in GPU position) chooses
    /// the kernel and the 2-pass grid; `sdpa_dims`/`two_pass_dims` carry the
    /// effective length read by the kernel.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: buffers + window + bound + two sets of dims"
    )]
    fn encode_attention_decode_dims(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buf: &BufferRef,
        scores_buf: &BufferRef,
        out_buf: &BufferRef,
        window_start: usize,
        len_bound: usize,
        sdpa_dims: U32x4Param<'_>,
        two_pass_dims: U32x4Param<'_>,
    ) -> Result<()> {
        if let Some(sinks) = &self.sinks {
            return self.encode_attention_decode_sink(
                encoder,
                q_buf,
                scores_buf,
                out_buf,
                window_start,
                len_bound,
                (sdpa_dims, two_pass_dims),
                sinks,
            );
        }
        // Quantized KV: 2-pass whatever the length, the only kernel that
        // reads it (no flash or naive variant). Sliding windows are
        // excluded from construction (`full_attention_dense`).
        if self.quant.is_some() {
            if window_start != 0 {
                return Err(InferError::Config(format!(
                    "attention_decode KV {:?}: sliding window unsupported",
                    self.format
                )));
            }
            return self.encode_attention_decode_2pass(
                encoder,
                q_buf,
                out_buf,
                len_bound,
                two_pass_dims,
                None,
                SplitKv::Rows(0),
            );
        }
        // NOTE: outside DFlash, the prefill only produces a non-zero base
        // for windowed layers with sinks (`window_keep` in
        // metal_backend/prefill/resident.rs). `resident_full_attention_state`
        // takes over this base and the setup installs the sinks: these layers
        // exit earlier through encode_attention_decode_sink. Per-op decode
        // also excludes sinks from its resident path (attention_ops.rs).
        // No production path outside DFlash therefore reaches a rebased KV
        // without sinks here.
        // Split-K 2-pass switch for long KVs (GQA dedup + L1 tiles):
        // head_dim 128/256, real GQA (>1 q/kv), len ≥ threshold. See encode_attention_decode_2pass.
        if window_start == 0 && self.dense_2pass_enabled(len_bound) {
            return self.encode_attention_decode_2pass(
                encoder,
                q_buf,
                out_buf,
                len_bound,
                two_pass_dims,
                None,
                SplitKv::Rows(0),
            );
        }
        // The windowed path favors correctness first: the naive kernel
        // really excludes the earlier rows. The historical flash/2-pass
        // variants stay strictly unchanged for `window_start == 0`.
        // NOTE: a non-zero absolute start translated to a local zero must keep
        // the naive of the full-KV oracle, and hence its reduction order.
        let use_flash = window_start == 0
            && self.base == 0
            && flash_sdpa_enabled()
            && self.head_dim <= 256
            && self.head_dim.is_multiple_of(32);
        let pipeline = match (self.keys.element(), use_flash, self.head_dim == 256) {
            (GpuElement::F32, true, true) => &self.attention_flash_d256,
            (GpuElement::F32, true, false) => &self.attention_flash,
            (GpuElement::F32, false, _) => &self.attention_naive,
            (GpuElement::Bf16, true, true) => &self.attention_flash_d256_bf16,
            (GpuElement::Bf16, true, false) => &self.attention_flash_bf16,
            (GpuElement::Bf16, false, _) => &self.attention_naive_bf16,
            (element @ (GpuElement::U32 | GpuElement::U8), _, _) => {
                return Err(InferError::Metal(format!(
                    "attention_decode on an invalid {element:?} KV"
                )));
            }
        };
        let threads = if use_flash { 1024 } else { 256 };
        crate::metal_backend::check_threadgroup_size(pipeline, threads, "attention decode")?;
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(q_buf), 0);
        encoder.set_buffer(1, Some(self.keys.buffer()), 0);
        encoder.set_buffer(2, Some(self.values.buffer()), 0);
        if use_flash {
            encoder.set_buffer(3, Some(out_buf), 0);
            sdpa_dims.bind(encoder, 4);
        } else {
            encoder.set_buffer(3, Some(scores_buf), 0);
            encoder.set_buffer(4, Some(out_buf), 0);
            sdpa_dims.bind(encoder, 5);
            let window_start = u32::try_from(window_start)
                .map_err(|_| InferError::Dimension("window_start outside u32".to_string()))?;
            encoder.set_bytes(
                6,
                std::mem::size_of::<u32>() as u64,
                std::ptr::from_ref(&window_start).cast::<c_void>(),
            );
        }
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(u64::from(to_u32(self.q_heads, "q_heads")?), 1, 1),
            MTLSize::new(threads, 1, 1),
        );
        crate::metal_backend::post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Decode attention of a layer with sinks. d128 and real GQA: 2-pass with
    /// the sink in pass 2 (whatever the length, empty blocks being
    /// neutralized by pass 2). A sliding window becomes a view of the KV
    /// shifted by `window_start` rows. Otherwise windowed naive with sink.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: buffers + window + bound + dims + sinks"
    )]
    fn encode_attention_decode_sink(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buf: &BufferRef,
        scores_buf: &BufferRef,
        out_buf: &BufferRef,
        window_start: usize,
        len_bound: usize,
        (sdpa_dims, two_pass_dims): (U32x4Param<'_>, U32x4Param<'_>),
        sinks: &AttentionSinks,
    ) -> Result<()> {
        // Pass 1 launches `32 × gqa` threads per threadgroup: bounded by the
        // pipeline, otherwise naive (like a non-divisible GQA).
        let gqa = self.q_heads / self.kv_heads.max(1);
        let pass1_threads = match self.keys.element() {
            GpuElement::Bf16 => &self.attention_2pass_1_d128_bf16,
            _ => &self.attention_2pass_1_d128,
        }
        .max_total_threads_per_threadgroup();
        let two_pass = sdpa_2pass_enabled()
            && self.head_dim == 128
            && gqa > 1
            && self.q_heads.is_multiple_of(self.kv_heads)
            && u64::try_from(32 * gqa).is_ok_and(|threads| threads <= pass1_threads);
        if two_pass && window_start == 0 {
            return self.encode_attention_decode_2pass(
                encoder,
                q_buf,
                out_buf,
                len_bound,
                two_pass_dims,
                Some(sinks),
                SplitKv::Rows(0),
            );
        }
        if two_pass {
            return self.encode_attention_decode_sink_windowed_2pass(
                encoder,
                q_buf,
                out_buf,
                window_start,
                len_bound,
                sinks,
            );
        }
        self.encode_attention_decode_sink_naive(
            encoder,
            q_buf,
            scores_buf,
            out_buf,
            window_start,
            sdpa_dims,
            sinks,
        )
    }

    /// 2-pass with sink on the KV view starting at `window_start`, over the
    /// window length only. The blocks are sized on this
    /// length (32 for 513 rows): sizing them on the full context
    /// would waste empty partitions. A non-zero window only comes from
    /// `encode_attention_decode_windowed`, whose bound is the host length:
    /// the dims can be rebuilt here.
    fn encode_attention_decode_sink_windowed_2pass(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buf: &BufferRef,
        out_buf: &BufferRef,
        window_start: usize,
        len_bound: usize,
        sinks: &AttentionSinks,
    ) -> Result<()> {
        if len_bound != self.len {
            return Err(InferError::Config(format!(
                "attention_decode windowed 2pass: bound {len_bound} ≠ host len {}",
                self.len
            )));
        }
        let window_len = len_bound.checked_sub(window_start).ok_or_else(|| {
            InferError::Dimension(format!(
                "attention_decode empty window: start={window_start}, bound={len_bound}"
            ))
        })?;
        let window_dims = U32x4Param::Bytes([
            to_u32(self.q_heads, "2pass q_heads")?,
            to_u32(self.kv_heads, "2pass kv_heads")?,
            to_u32(window_len, "2pass window")?,
            to_u32(sdpa_2pass_blocks(window_len), "2pass blocks")?,
        ]);
        self.encode_attention_decode_2pass(
            encoder,
            q_buf,
            out_buf,
            window_len,
            window_dims,
            Some(sinks),
            SplitKv::Rows(window_start),
        )
    }

    /// Naive with sink on the rows `window_start..len`: one threadgroup per
    /// Q head, serial softmax. Fallback outside d128/GQA and oracle of the 2-pass.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: buffers + window + dims + sinks"
    )]
    fn encode_attention_decode_sink_naive(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buf: &BufferRef,
        scores_buf: &BufferRef,
        out_buf: &BufferRef,
        window_start: usize,
        sdpa_dims: U32x4Param<'_>,
        sinks: &AttentionSinks,
    ) -> Result<()> {
        let pipeline = match self.keys.element() {
            GpuElement::F32 => &sinks.kernels.naive_f32,
            GpuElement::Bf16 => &sinks.kernels.naive_bf16,
            element @ (GpuElement::U32 | GpuElement::U8) => {
                return Err(InferError::Metal(format!(
                    "attention_decode sink on an invalid {element:?} KV"
                )));
            }
        };
        let window_start = u32::try_from(window_start)
            .map_err(|_| InferError::Dimension("window_start outside u32".to_string()))?;
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(q_buf), 0);
        encoder.set_buffer(1, Some(self.keys.buffer()), 0);
        encoder.set_buffer(2, Some(self.values.buffer()), 0);
        encoder.set_buffer(3, Some(scores_buf), 0);
        encoder.set_buffer(4, Some(out_buf), 0);
        sdpa_dims.bind(encoder, 5);
        encoder.set_bytes(
            6,
            std::mem::size_of::<u32>() as u64,
            std::ptr::from_ref(&window_start).cast::<c_void>(),
        );
        encoder.set_buffer(7, Some(&sinks.buffer), 0);
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(u64::from(to_u32(self.q_heads, "q_heads")?), 1, 1),
            MTLSize::new(256, 1, 1),
        );
        crate::metal_backend::post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Full-window dense SDPA policy, evaluated on the number of keys attended.
    fn dense_2pass_enabled(&self, len: usize) -> bool {
        self.base == 0
            && sdpa_2pass_enabled()
            && flash_sdpa_enabled()
            && matches!(self.head_dim, 128 | 256)
            && self.q_heads / self.kv_heads.max(1) > 1
            && self.q_heads.is_multiple_of(self.kv_heads)
            && len >= sdpa_2pass_min_len()
    }

    /// Run the indexed d256 kernel only when the compact f32 KV would use
    /// split-K. The kernel needs the full visibility to find the tail, but
    /// the split count and scratch must match the compact attention.
    pub(super) fn try_encode_indexed_decode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        [q, out, selected]: [&BufferRef; 3],
        [keep, compress]: [usize; 2],
        count: usize,
    ) -> Result<bool> {
        if self.head_dim != 256
            || self.has_sinks()
            || self.dense_f32_buffers().is_err()
            || !self.dense_2pass_enabled(count)
            || pipeline.thread_execution_width() != 32
            || (self.q_heads / self.kv_heads) as u64 * 32
                > pipeline.max_total_threads_per_threadgroup()
        {
            return Ok(false);
        }
        let dims = U32x4Param::Bytes([
            to_u32(self.q_heads, "indexed q_heads")?,
            to_u32(self.kv_heads, "indexed kv_heads")?,
            to_u32(self.len, "indexed visibility")?,
            to_u32(sdpa_2pass_blocks(count), "indexed blocks")?,
        ]);
        let source = SplitKv::Indexed {
            pipeline,
            selected,
            selection: [
                to_u32(keep, "indexed keep")?,
                to_u32(compress, "indexed compress")?,
            ],
        };
        self.encode_attention_decode_2pass(encoder, q, out, count, dims, None, source)?;
        Ok(true)
    }

    /// Split-K 2-pass SDPA decode (head_dim 128/256) in the shared encoder. Pass 1:
    /// one threadgroup per `(kv_head, block)`, `gqa` simdgroups (one q_head each) → the
    /// redundant KV reads of the GQA group hit L1, not DRAM; the length
    /// is tiled into `blocks`. Pass 2: reduces the partial `blocks` per q_head into
    /// `out_buf`. Partials/sums/maxs = leased scratch (alive until the wait, hazard-ordered).
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows or if the scratch allocation fails.
    ///
    /// `sinks = Some` replaces the d128 pass 2 with its sink variant (pass 1
    /// unchanged: the sink touches no partition). `SplitKv::Rows` shifts the K/V
    /// view to the start of the sliding window (0 for a full window).
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: buffers + bound + dims + sinks + KV view start"
    )]
    fn encode_attention_decode_2pass(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buf: &BufferRef,
        out_buf: &BufferRef,
        len_bound: usize,
        dims: U32x4Param<'_>,
        sinks: Option<&AttentionSinks>,
        source: SplitKv<'_>,
    ) -> Result<()> {
        // Grid sized by the bound: at GPU position, the blocks beyond the
        // effective length stay empty (max=-inf, sum 0) and pass 2
        // neutralizes them (factor exp(-inf)=0), like the empty simdgroups of flash.
        let blocks = sdpa_2pass_blocks(len_bound);
        let gqa = self.q_heads / self.kv_heads;
        let reduce_cells = self
            .q_heads
            .checked_mul(blocks)
            .ok_or_else(|| InferError::Dimension("2pass reduce cells overflows".to_string()))?;
        let partial_cells = reduce_cells
            .checked_mul(self.head_dim)
            .ok_or_else(|| InferError::Dimension("2pass partials cells overflows".to_string()))?;
        let partials = self.scratch.lease(partial_cells, GpuElement::F32)?;
        let sums = self.scratch.lease(reduce_cells, GpuElement::F32)?;
        let maxs = self.scratch.lease(reduce_cells, GpuElement::F32)?;

        let kv_heads = to_u32(self.kv_heads, "2pass kv_heads")?;
        let blocks_u32 = to_u32(blocks, "2pass blocks")?;
        // Pass 1: partials per (kv_head, block).
        let pass1 = match &self.quant {
            Some(quant) => &quant.attention,
            None => match (self.keys.element(), self.head_dim) {
                (GpuElement::F32, 256) => &self.attention_2pass_1,
                (GpuElement::F32, 128) => &self.attention_2pass_1_d128,
                (GpuElement::Bf16, 256) => &self.attention_2pass_1_bf16,
                (GpuElement::Bf16, 128) => &self.attention_2pass_1_d128_bf16,
                (GpuElement::F32 | GpuElement::Bf16, other) => {
                    return Err(InferError::Metal(format!(
                        "attention_decode 2pass head_dim={other} unsupported"
                    )));
                }
                (element @ (GpuElement::U32 | GpuElement::U8), _) => {
                    return Err(InferError::Metal(format!(
                        "attention_decode 2pass on an invalid {element:?} KV"
                    )));
                }
            },
        };
        // NOTE: The quantized KV carries scales indexed by absolute row and
        // cannot be shifted. `first_row != 0` only comes from a layer with
        // sinks, which `set_sinks` rejects at construction on a quantized KV.
        let (pass1, first_row) = match &source {
            SplitKv::Rows(first) => (pass1, *first),
            SplitKv::Indexed { pipeline, .. } => (*pipeline, 0),
        };
        let kv_offset = first_row
            .checked_mul(self.kv_dim())
            .and_then(|cells| cells.checked_mul(self.keys.element().byte_size()))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| InferError::Dimension("2pass window offset overflows".to_string()))?;
        encoder.set_compute_pipeline_state(pass1);
        encoder.set_buffer(0, Some(q_buf), 0);
        encoder.set_buffer(1, Some(self.keys.buffer()), kv_offset);
        encoder.set_buffer(2, Some(self.values.buffer()), kv_offset);
        encoder.set_buffer(3, Some(partials.tensor().buffer()), 0);
        encoder.set_buffer(4, Some(sums.tensor().buffer()), 0);
        encoder.set_buffer(5, Some(maxs.tensor().buffer()), 0);
        dims.bind(encoder, 6);
        if let SplitKv::Indexed {
            selected,
            selection,
            ..
        } = source
        {
            encoder.set_buffer(7, Some(selected), 0);
            encoder.set_bytes(
                8,
                std::mem::size_of_val(&selection) as u64,
                selection.as_ptr().cast(),
            );
        } else if let Some(quant) = &self.quant {
            encoder.set_buffer(7, Some(quant.keys.scales().buffer()), 0);
            encoder.set_buffer(8, Some(quant.values.scales().buffer()), 0);
        }
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(u64::from(kv_heads), u64::from(blocks_u32), 1),
            MTLSize::new(32, u64::try_from(gqa).unwrap_or(1), 1),
        );
        crate::metal_backend::post_dispatch_barrier(encoder);

        // Pass 2: reduction of the blocks per q_head.
        let pass2 = match (self.head_dim, sinks) {
            (128, Some(sinks)) => &sinks.kernels.two_pass_2_d128,
            (other, Some(_)) => {
                return Err(InferError::Metal(format!(
                    "attention_decode 2pass with sink head_dim={other} unsupported"
                )));
            }
            (256, None) => &self.attention_2pass_2,
            (128, None) => &self.attention_2pass_2_d128,
            (other, None) => {
                return Err(InferError::Metal(format!(
                    "attention_decode 2pass pass2 head_dim={other} unsupported"
                )));
            }
        };
        encoder.set_compute_pipeline_state(pass2);
        encoder.set_buffer(0, Some(partials.tensor().buffer()), 0);
        encoder.set_buffer(1, Some(sums.tensor().buffer()), 0);
        encoder.set_buffer(2, Some(maxs.tensor().buffer()), 0);
        encoder.set_buffer(3, Some(out_buf), 0);
        encoder.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            std::ptr::from_ref(&blocks_u32).cast::<c_void>(),
        );
        if let Some(sinks) = sinks {
            encoder.set_buffer(5, Some(&sinks.buffer), 0);
        }
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(u64::from(to_u32(self.q_heads, "2pass q_heads")?), 1, 1),
            MTLSize::new(32, 32, 1),
        );
        crate::metal_backend::post_dispatch_barrier(encoder);
        #[cfg(test)]
        if let Some(mut captures) = CAPTURE_SPLIT_K.take() {
            captures.push([partials, sums, maxs]);
            CAPTURE_SPLIT_K.set(Some(captures));
        }
        Ok(())
    }

    /// Device-side append of the K/V (rope'd) of the current token: copies the resident `k_buf`/`v_buf`
    /// into `keys`/`values` at offset `len·kv_dim` (device write, read-after-write
    /// hazard proven in R3), then increments `len`. To be encoded BEFORE
    /// `encode_attention_decode` (which reads `0..len`). The lengths of `k_buf`/`v_buf`
    /// (= `kv_dim`) are guaranteed by the caller (resident buffers).
    ///
    /// # Errors
    ///
    /// Returns an error (overflow) if the KV capacity is reached.
    pub(crate) fn encode_append_kv(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        k_buf: &BufferRef,
        v_buf: &BufferRef,
    ) -> Result<()> {
        self.encode_append_kv_with_offsets(encoder, k_buf, 0, v_buf, 0)
    }

    pub(crate) fn encode_append_kv_with_offsets(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        k_buf: &BufferRef,
        k_offset: u64,
        v_buf: &BufferRef,
        v_offset: u64,
    ) -> Result<()> {
        if self.len >= self.capacity {
            return Err(InferError::Dimension(format!(
                "resident KV append: capacity {} reached (overflow)",
                self.capacity
            )));
        }
        let kv_dim = self.kv_dim();
        if let Some(quant) = &self.quant {
            for (tensor, payload, input, offset) in [
                (&quant.keys, &self.keys, k_buf, k_offset),
                (&quant.values, &self.values, v_buf, v_offset),
            ] {
                tensor.encode_rows(encoder, payload, input, offset, kv_dim, self.len, 1, kv_dim)?;
            }
            self.len += 1;
            return Ok(());
        }
        let offset = self.len * kv_dim;
        self.encode_copy_at(
            encoder,
            k_buf,
            k_offset,
            GpuElement::F32,
            self.keys.buffer(),
            self.keys.element(),
            offset,
            kv_dim,
        )?;
        self.encode_copy_at(
            encoder,
            v_buf,
            v_offset,
            GpuElement::F32,
            self.values.buffer(),
            self.values.element(),
            offset,
            kv_dim,
        )?;
        self.len += 1;
        Ok(())
    }

    /// Rotation of K (per-head rms_norm + RoPE at `position`) and K/V append of the
    /// current token in ONE dispatch, instead of rotation then two copies.
    /// Same bits as [`Self::encode_append_kv_with_offsets`] after the
    /// rotation alone (shared kernel body, same bf16 conversion), same
    /// capacity check, same stored row and same increment of `len`.
    ///
    /// Returns `Ok(false)` without encoding anything if the KV is quantized or if the
    /// kill-switch is active: the caller falls back to the three-dispatch
    /// path.
    ///
    /// # Errors
    ///
    /// Returns an error (overflow) if the KV capacity is reached.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: K/V sources + offsets + rms_norm+RoPE parameters"
    )]
    pub(crate) fn encode_rope_append_kv(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        k_raw: &BufferRef,
        k_offset: u64,
        k_norm: Option<&BufferRef>,
        v_buf: &BufferRef,
        v_offset: u64,
        rope: &FullAttnLayerDims,
        frequencies: &BufferRef,
    ) -> Result<bool> {
        if !crate::runtime_flags::decode_resident_rope_append_kv_enabled() {
            return Ok(false);
        }
        self.encode_rope_append_kv_inner(
            encoder,
            k_raw,
            k_offset,
            k_norm,
            v_buf,
            v_offset,
            rope,
            frequencies,
            None,
        )
    }

    /// Variant of [`Self::encode_rope_append_kv`] that also normalizes and rotates
    /// Q (`q_heads` heads from `q_in` to `q_out`) in the same dispatch:
    /// each head follows the body of `rms_norm_rope_heads_decode_f32`, bit
    /// for bit. Returns `Ok(false)` without encoding anything if the KV is quantized.
    ///
    /// # Errors
    ///
    /// Returns an error (overflow) if the KV capacity is reached.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: Q/K/V sources + offsets + rms_norm+RoPE parameters"
    )]
    #[cfg(feature = "tts")]
    pub(crate) fn encode_rope_qk_append_kv(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        qkv: &BufferRef,
        q_norm: &BufferRef,
        q_out: &BufferRef,
        k_offset: u64,
        k_norm: &BufferRef,
        v_offset: u64,
        rope: &FullAttnLayerDims,
        frequencies: &BufferRef,
    ) -> Result<bool> {
        self.encode_rope_append_kv_inner(
            encoder,
            qkv,
            k_offset,
            Some(k_norm),
            qkv,
            v_offset,
            rope,
            frequencies,
            Some((qkv, q_norm, q_out)),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: Q/K/V sources + offsets + rms_norm+RoPE parameters"
    )]
    fn encode_rope_append_kv_inner(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        k_raw: &BufferRef,
        k_offset: u64,
        k_norm: Option<&BufferRef>,
        v_buf: &BufferRef,
        v_offset: u64,
        rope: &FullAttnLayerDims,
        frequencies: &BufferRef,
        query: Option<(&BufferRef, &BufferRef, &BufferRef)>,
    ) -> Result<bool> {
        let fused_q = usize::from(query.is_some()) * 2;
        let pipeline = match self.format {
            KvFormat::F32 => &self.rope_append_kv[fused_q],
            KvFormat::Bf16 => &self.rope_append_kv[1 + fused_q],
            KvFormat::Q8 | KvFormat::K8V4 | KvFormat::Q4 => return Ok(false),
        };
        if self.len >= self.capacity {
            return Err(InferError::Dimension(format!(
                "resident KV append: capacity {} reached (overflow)",
                self.capacity
            )));
        }
        let element = self.keys.element();
        let offset = byte_offset(self.len * self.kv_dim(), element, "rope append KV offset")?;
        let dims = rope_dims_param(self.kv_heads, self.head_dim, rope.rope_dims, rope.position)?;
        // Fused Q (TTS) always keeps its norm: a single flag for Q and K.
        let params = rope_params(rope.eps, frequencies, k_norm.is_none());
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(k_raw), k_offset);
        encoder.set_buffer(1, Some(k_norm.unwrap_or(k_raw)), 0);
        encoder.set_buffer(2, Some(self.keys.buffer()), offset);
        dims.bind(encoder, 3);
        encoder.set_bytes(
            4,
            std::mem::size_of_val(&params) as u64,
            params.as_ptr().cast::<c_void>(),
        );
        encoder.set_buffer(5, Some(frequencies), 0);
        encoder.set_buffer(6, Some(v_buf), v_offset);
        encoder.set_buffer(7, Some(self.values.buffer()), offset);
        let mut heads = to_u32(self.kv_heads, "rope append kv_heads")?;
        if let Some((q_in, q_norm, q_out)) = query {
            let q_heads = to_u32(self.q_heads, "rope append q_heads")?;
            encoder.set_buffer(8, Some(q_in), 0);
            encoder.set_buffer(9, Some(q_norm), 0);
            encoder.set_buffer(10, Some(q_out), 0);
            encoder.set_bytes(
                11,
                std::mem::size_of::<u32>() as u64,
                std::ptr::from_ref(&q_heads).cast::<c_void>(),
            );
            heads = heads.checked_add(q_heads).ok_or_else(|| {
                InferError::Dimension("rope append q+kv heads overflows".to_string())
            })?;
        }
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(u64::from(heads), 1, 1),
            MTLSize::new(256, 1, 1),
        );
        crate::metal_backend::post_dispatch_barrier(encoder);
        self.len += 1;
        #[cfg(test)]
        ROPE_APPEND_KV_HITS.with(|hits| hits.set(hits.get() + 1));
        Ok(true)
    }

    /// Appends K/V at GPU position `min(ctrl[slot], max_position) + row`, without
    /// reading or modifying the host `len` (resynced by the caller after the block).
    ///
    /// # Errors
    ///
    /// Returns an error if the KV is not f32 or if `max_position + row`
    /// exceeds the capacity (checked before dispatch).
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: K/V buffers + offsets + GPU position + row"
    )]
    pub(crate) fn encode_append_kv_gpu_position(
        &self,
        encoder: &ComputeCommandEncoderRef,
        k_buf: &BufferRef,
        k_offset: u64,
        v_buf: &BufferRef,
        v_offset: u64,
        rows: &GpuPositionRows<'_>,
        row: usize,
    ) -> Result<()> {
        if self.base != 0 {
            return Err(InferError::Config(
                "KV append at GPU position on a bounded arena".to_string(),
            ));
        }
        let position = rows.position();
        let pipeline = rows.copy_at_position();
        check_gpu_position_rows(
            self.capacity,
            self.kv_dim(),
            self.format,
            0,
            position.max_position,
            row + 1,
        )?;
        let p = [
            to_u32(self.kv_dim(), "append position kv_dim")?,
            to_u32(position.slot, "append position slot")?,
            to_u32(row, "append position row")?,
            to_u32(position.max_position, "append position max")?,
        ];
        for (input, offset, output) in [
            (k_buf, k_offset, self.keys.buffer()),
            (v_buf, v_offset, self.values.buffer()),
        ] {
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(input), offset);
            encoder.set_buffer(1, Some(output), 0);
            encoder.set_bytes(
                2,
                std::mem::size_of::<[u32; 4]>() as u64,
                p.as_ptr().cast::<c_void>(),
            );
            encoder.set_buffer(3, Some(position.ctrl), 0);
            let width = pipeline.thread_execution_width().max(1);
            crate::metal_backend::profile_dispatch();
            encoder.dispatch_threads(
                MTLSize::new(u64::from(p[0]), 1, 1),
                MTLSize::new(width, 1, 1),
            );
            crate::metal_backend::post_dispatch_barrier(encoder);
        }
        Ok(())
    }

    /// Copies `input[0..n]` → `output[offset..offset+n]` (device, `output` bound to a
    /// byte offset). Building block of the resident KV append.
    #[allow(
        clippy::too_many_arguments,
        reason = "hot Metal primitive: buffers, formats and offsets mirror the kernel bindings"
    )]
    fn encode_copy_at(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        input_offset: u64,
        input_element: GpuElement,
        output: &BufferRef,
        output_element: GpuElement,
        output_offset: usize,
        n: usize,
    ) -> Result<()> {
        let len = u32::try_from(n)
            .map_err(|_| InferError::Dimension("copy_at n outside u32".to_string()))?;
        let offset_bytes = byte_offset(output_offset, output_element, "copy_at offset")?;
        let pipeline = match (input_element, output_element) {
            (GpuElement::F32, GpuElement::F32) => &self.copy_at,
            (GpuElement::F32, GpuElement::Bf16) => &self.copy_at_f32_to_bf16,
            (GpuElement::Bf16, GpuElement::Bf16) => &self.copy_at_bf16,
            (GpuElement::Bf16, GpuElement::F32) => &self.copy_at_bf16_to_f32,
            (input, output) => {
                return Err(InferError::Metal(format!(
                    "copy_at KV {input:?} to an invalid {output:?} buffer"
                )));
            }
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(input), input_offset);
        encoder.set_buffer(1, Some(output), offset_bytes);
        encoder.set_bytes(
            2,
            std::mem::size_of::<u32>() as u64,
            std::ptr::from_ref(&len).cast::<c_void>(),
        );
        let width = pipeline.thread_execution_width().max(1);
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_threads(MTLSize::new(n as u64, 1, 1), MTLSize::new(width, 1, 1));
        crate::metal_backend::post_dispatch_barrier(encoder);
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn flash_decode_rejects_insufficient_threadgroup_limit() -> Result<()> {
    let Some(state) = super::tests::try_state()? else {
        return Ok(());
    };
    let limited = crate::metal_backend::tests::limited_threadgroup_pipeline(state.device())?;
    for head_dim in [128, 256] {
        for format in [KvFormat::F32, KvFormat::Bf16] {
            let mut kv = state.full_attention_format_for_test(2, 1, 1, head_dim, format)?;
            kv.seed(&vec![0.0; head_dim], &vec![0.0; head_dim], 1)?;
            kv.attention_flash = limited.clone();
            kv.attention_flash_d256 = limited.clone();
            kv.attention_flash_bf16 = limited.clone();
            kv.attention_flash_d256_bf16 = limited.clone();
            let buffer = state.scratch().lease(head_dim, GpuElement::F32)?;
            let cb = state.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            let buf = buffer.tensor().buffer();
            let result = kv.encode_attention_decode(enc, buf, buf, buf);
            enc.end_encoding();
            assert!(
                matches!(result, Err(InferError::Metal(message)) if message.contains("1024") && message.contains("512"))
            );
        }
    }
    Ok(())
}

/// Parameters of the resident RoPE kernels: epsilon, rotate-half offset of the
/// partners, then `1` for a head without QK-norm (rotation only).
pub(super) fn rope_params(eps: f32, frequencies: &BufferRef, rope_only: bool) -> [f32; 4] {
    [
        eps,
        crate::metal_backend::rope::rope_half_offset(frequencies),
        f32::from(u8::from(rope_only)),
        0.0,
    ]
}
