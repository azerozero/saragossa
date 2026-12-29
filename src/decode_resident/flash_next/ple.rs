//! Resident Flash-Next PLE (n-gram embedding of layer index 1).
//!
//! Before the step is committed, the CPU hashes the token and stages its rows
//! in a shared buffer. Flash-Next decodes the E4M3 bytes on the GPU with a
//! LUT. For Qwen4-MoE, the CPU reads the requested affine rows and supplies
//! the f32 values directly. The buffer is reused after the step ends.
//!
//! Resident state: n-gram context (2 previous tokens, CPU) and a ring of the
//! last `span = (k−1)·dilation` `normed` columns (GPU), indexed by step.

use crate::metal_backend::observer::{DispatchEncoder, Observer};
use metal::{Buffer, BufferRef, ComputeCommandEncoderRef, MTLResourceOptions, MTLSize};

use super::hc::HcDims;
use super::kernels::FlashNextKernels;
use super::{dispatch_1d, dispatch_groups, set_value};
use crate::metal_backend::ops::linear::ProjectionRows;
use crate::metal_backend::{
    post_dispatch_barrier, write_step_buffer, MetalExecutor, MetalLinearWeightBuffers, SharedRows,
};
use crate::qwen4_exp::ngram::{flat_chunk_ids, NgramContext};
use crate::{InferError, Result};

/// GPU weights of the PLE.
pub(crate) struct PleWeights {
    /// `[hc·hidden, ple_dim]`.
    pub(crate) key_proj: MetalLinearWeightBuffers,
    /// `[hidden, ple_dim]`.
    pub(crate) value_proj: MetalLinearWeightBuffers,
    pub(crate) norm_key: Buffer,
    pub(crate) norm_query: Buffer,
    pub(crate) norm_conv: Buffer,
    /// `[hc·hidden, 1, kernel]` flattened.
    pub(crate) conv: Buffer,
    /// E4M3 × per-tensor scale, 256 values.
    pub(crate) lut: Option<Buffer>,
    pub(crate) kernel: usize,
    pub(crate) dilation: usize,
    pub(crate) ple_dim: usize,
}

/// PLE intermediates (width `hc·hidden` unless noted).
pub(crate) struct PleScratch {
    /// `[ple_dim]`.
    pub(crate) emb: Buffer,
    pub(crate) key: Buffer,
    pub(crate) key_normed: Buffer,
    /// `[hidden]`.
    pub(crate) value: Buffer,
    pub(crate) query: Buffer,
    pub(crate) gated: Buffer,
    pub(crate) normed: Buffer,
}

/// FAST prefill only: contiguous inputs in two host staging slots and one
/// chunk of intermediates. Decode and verification retain their row scratch.
pub(crate) struct PleRowsScratch {
    pub(crate) input: [Buffer; 2],
    pub(crate) work: PleScratch,
}

impl PleRowsScratch {
    pub(crate) fn bytes(rows: usize, dims: HcDims, ple_dim: usize, input_bytes: u64) -> u64 {
        rows as u64 * (2 * input_bytes + 4 * (ple_dim + 5 * dims.width() + dims.hidden) as u64)
    }

    pub(crate) fn new(
        executor: &MetalExecutor,
        rows: usize,
        dims: HcDims,
        ple_dim: usize,
        input_bytes: u64,
    ) -> Self {
        let alloc = |bytes| {
            executor
                .device()
                .new_buffer(bytes, MTLResourceOptions::StorageModeShared)
        };
        let floats = |cols| alloc((rows * cols * 4) as u64);
        Self {
            input: [(); 2].map(|()| alloc(rows as u64 * input_bytes)),
            work: PleScratch {
                emb: floats(ple_dim),
                key: floats(dims.width()),
                key_normed: floats(dims.width()),
                value: floats(dims.hidden),
                query: floats(dims.width()),
                gated: floats(dims.width()),
                normed: floats(dims.width()),
            },
        }
    }

    pub(crate) fn allocated_bytes(&self) -> u64 {
        let w = &self.work;
        self.input
            .iter()
            .chain([
                &w.emb,
                &w.key,
                &w.key_normed,
                &w.value,
                &w.query,
                &w.gated,
                &w.normed,
            ])
            .map(|buffer| buffer.length())
            .sum()
    }
}

/// PLE state of one sequence.
pub(crate) struct PleState {
    /// Shared input of the current token, E4M3 bytes or f32 values.
    pub(crate) bytes: Buffer,
    /// Ring `[span, hc·hidden]` of past `normed` columns.
    pub(crate) ring: Buffer,
    pub(crate) context: NgramContext,
    /// Position of the current token in the sequence.
    pub(crate) step: usize,
}

impl PleState {
    /// Resets the sequence: EOS context and empty conv history (the kernel
    /// ignores columns before step 0).
    pub(crate) fn reset(&mut self, ngram_size: usize, eos: u64) {
        self.context = NgramContext::new(ngram_size, eos);
        self.step = 0;
    }

    /// Copies the bytes read for the current token into the shared buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the length does not match the buffer.
    #[cfg(test)]
    pub(crate) fn stage_bytes(&mut self, rows: &[u8]) -> Result<()> {
        if rows.len() as u64 != self.bytes.length() {
            return Err(InferError::Dimension(format!(
                "PLE: {} bytes read, {} expected",
                rows.len(),
                self.bytes.length()
            )));
        }
        // NOTE: the GPU no longer reads `bytes`: the previous command buffer has
        // completed (see the module header).
        crate::metal_backend::write_u8_buffer(&self.bytes, rows)?;
        Ok(())
    }
}

/// The shared buffer belongs to the current step (or to the verification row).
pub(crate) fn stage_rows<O: Observer>(
    ckpt: &crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint,
    ids: &[u64],
    buffer: &BufferRef,
) -> Result<()> {
    if ckpt.has_affine_ngrams() {
        stage_affine::<O>(ckpt, ids, buffer)
    } else {
        let mut bytes = vec![0; ckpt.config.ple_dim];
        ckpt.ngram_rows_raw(ids, &mut bytes)?;
        write_step_buffer::<O, _>(buffer, &bytes)
    }
}

/// Write into the caller's slot directly, without a second expanded chunk.
#[expect(unsafe_code, reason = "exclusive shared PLE input until commit")]
fn stage_affine<O: Observer>(
    ckpt: &crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint,
    ids: &[u64],
    buffer: &BufferRef,
) -> Result<()> {
    let len = ids
        .len()
        .checked_mul(ckpt.ngram_width())
        .ok_or_else(|| InferError::Shape("PLE: affine input size overflow".into()))?;
    // NOTE: A mid-batch I/O error can leave the slot partly written. The
    // error propagates before commit, and the next stage rewrites the slot.
    // SAFETY: SharedRows checks bounds and f32 alignment. The initialized
    // step or ping-pong slot is exclusively ours until commit. All Rayon
    // writes to disjoint slices finish before the callback returns.
    unsafe {
        SharedRows::<f32>::with_mut_slice(buffer, 0, len, |out| {
            ckpt.affine_ngram_rows_into(ids, out)
        })??;
    }
    #[cfg(feature = "devtools")]
    O::observe(|| crate::runtime_flags::pairwise::record_io(true, len * size_of::<f32>()));
    Ok(())
}

/// Stages a whole chunk without per-row GPU copies. The caller owns this
/// ping-pong slot until its command buffer completes.
pub(crate) fn stage_rows_batch<O: Observer>(
    ckpt: &crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint,
    ids: &[Vec<u64>],
    buffer: &BufferRef,
) -> Result<()> {
    let heads = ckpt.config.ngram_heads();
    if ckpt.has_affine_ngrams() {
        stage_affine::<O>(ckpt, &flat_chunk_ids(ids, heads)?, buffer)
    } else {
        let bytes = raw_chunk_bytes(ids, heads, ckpt.config.ple_dim, |flat, out| {
            ckpt.ngram_rows_raw(flat, out)
        })?;
        write_step_buffer::<O, _>(buffer, &bytes)
    }
}

fn raw_chunk_bytes(
    ids: &[Vec<u64>],
    heads: usize,
    ple_dim: usize,
    read: impl FnOnce(&[u64], &mut [u8]) -> Result<()>,
) -> Result<Vec<u8>> {
    let flat = flat_chunk_ids(ids, heads)?;
    // The loader assigns each ID its own byte range before Rayon schedules
    // the reads, preserving token order and then head order within each token.
    let mut bytes = vec![0; ids.len() * ple_dim];
    read(&flat, &mut bytes)?;
    Ok(bytes)
}

/// Batched lookup, projections, norms and gates, followed by a causal scan
/// over the chunk per channel. `captures`, when supplied by an oracle, stores
/// the complete ring after every row, including the last one.
///
/// Projection selection belongs to the caller's matmul scope. FAST may use
/// bf16 GEMMs and therefore does not promise the old per-row projection bits.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: pipelines, weights, state, scratch and buffers are explicit"
)]
pub(crate) fn encode_ple_rows(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    weights: &PleWeights,
    state: &mut PleState,
    bytes: &BufferRef,
    scratch: &PleRowsScratch,
    dims: HcDims,
    rows: usize,
    h: &BufferRef,
    out: &BufferRef,
    captures: Option<&BufferRef>,
    projection: Option<ProjectionRows>,
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let fast = kernels.fast_prefill()?;
    let end = state
        .step
        .checked_add(rows)
        .ok_or_else(|| InferError::Dimension("PLE: chunk step overflow".into()))?;
    let end_u32 = u32::try_from(end)
        .map_err(|_| InferError::Dimension("PLE: chunk exceeds u32 steps".into()))?;
    let work = &scratch.work;
    let width = dims.width();
    let embedding = if let Some(lut) = &weights.lut {
        crate::chrome_trace::paths::Choice::Gather.record();
        encoder.set_compute_pipeline_state(&kernels.ple_gather);
        encoder.set_buffer(0, Some(bytes), 0);
        encoder.set_buffer(1, Some(lut), 0);
        encoder.set_buffer(2, Some(&work.emb), 0);
        set_value(encoder, 3, &((rows * weights.ple_dim) as u32));
        dispatch_1d(encoder, rows * weights.ple_dim);
        post_dispatch_barrier(encoder);
        &*work.emb
    } else {
        crate::chrome_trace::paths::Choice::Dequantized.record();
        bytes
    };
    let projections = [
        (&weights.key_proj, &*work.key),
        (&weights.value_proj, &*work.value),
    ]
    .into_iter();
    if let Some(plan) = projection {
        plan.encode_group(executor, encoder, embedding, weights.ple_dim, projections)?;
        #[cfg(test)]
        crate::metal_backend::ops::shadow::visit_rows("ple_group", rows);
    } else {
        executor.encode_shared_input_projections(
            encoder,
            embedding,
            rows,
            weights.ple_dim,
            projections,
        )?;
    }
    post_dispatch_barrier(encoder);
    #[cfg(test)]
    crate::metal_backend::ops::shadow::save(
        executor,
        encoder,
        &[
            ("PLE key", &work.key, rows * width),
            ("PLE value", &work.value, rows * dims.hidden),
        ],
    )?;
    for (input, norm, target) in [
        (&*work.key, &weights.norm_key, &work.key_normed),
        (h, &weights.norm_query, &work.query),
    ] {
        encode_rms_norm_1p_rows(kernels, encoder, input, norm, target, dims, rows);
    }
    post_dispatch_barrier(encoder);
    encoder.set_compute_pipeline_state(&fast.ple_gate_rows);
    encoder.set_buffer(0, Some(&work.key_normed), 0);
    encoder.set_buffer(1, Some(&work.query), 0);
    encoder.set_buffer(2, Some(&work.value), 0);
    encoder.set_buffer(3, Some(&work.gated), 0);
    set_value(encoder, 4, &[dims.hidden as u32, dims.hc as u32]);
    crate::metal_backend::profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(dims.hc as u64, rows as u64, 1),
        MTLSize::new(256, 1, 1),
    );
    post_dispatch_barrier(encoder);
    encode_rms_norm_1p_rows(
        kernels,
        encoder,
        &work.gated,
        &weights.norm_conv,
        &work.normed,
        dims,
        rows,
    );
    post_dispatch_barrier(encoder);
    encoder.set_compute_pipeline_state(&fast.ple_conv_add_rows);
    for (index, buffer) in [
        h,
        &work.gated,
        &work.normed,
        &state.ring,
        &weights.conv,
        out,
    ]
    .into_iter()
    .enumerate()
    {
        encoder.set_buffer(index as u64, Some(buffer), 0);
    }
    set_value(
        encoder,
        6,
        &[
            width as u32,
            weights.kernel as u32,
            weights.dilation as u32,
            end_u32 - rows as u32,
        ],
    );
    set_value(encoder, 7, &[rows as u32, u32::from(captures.is_some())]);
    encoder.set_buffer(8, Some(captures.unwrap_or(&state.ring)), 0);
    dispatch_1d(encoder, width);
    post_dispatch_barrier(encoder);
    state.step = end;
    Ok(())
}

/// Row twin of the grouped norm, preserving the scalar kernel's SIMD tree.
pub(super) fn encode_rms_norm_1p_rows(
    kernels: &FlashNextKernels,
    encoder: &ComputeCommandEncoderRef,
    input: &BufferRef,
    weight: &BufferRef,
    out: &BufferRef,
    dims: HcDims,
    rows: usize,
) {
    encoder.set_compute_pipeline_state(&kernels.rms_norm_1p_groups_rows);
    encoder.set_buffer(0, Some(input), 0);
    encoder.set_buffer(1, Some(weight), 0);
    encoder.set_buffer(2, Some(out), 0);
    set_value(encoder, 3, &(dims.hidden as u32));
    set_value(encoder, 4, &dims.eps);
    set_value(encoder, 5, &(dims.width() as u32));
    crate::metal_backend::profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(dims.hc as u64, rows as u64, 1),
        MTLSize::new(1024, 1, 1),
    );
}

/// Adds the PLE contribution of the current token: `out = h + PLE(h, rows)`.
/// `bytes` holds the rows staged by [`stage_rows`] for this token.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: pipelines, weights, state, scratch and buffers are explicit"
)]
pub(crate) fn encode_ple(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: impl DispatchEncoder,
    weights: &PleWeights,
    state: &mut PleState,
    bytes: &BufferRef,
    scratch: &PleScratch,
    dims: HcDims,
    h: &BufferRef,
    out: &BufferRef,
) -> Result<()> {
    encode_ple_at(
        kernels, executor, encoder, weights, state, bytes, scratch, dims, h, out, 0,
    )
}

/// [`encode_ple`] on the row of `h` and `out` at byte offset `offset`
/// (contiguous prefill rows).
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: pipelines, weights, state, scratch and buffers are explicit"
)]
pub(crate) fn encode_ple_at(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: impl DispatchEncoder,
    weights: &PleWeights,
    state: &mut PleState,
    bytes: &BufferRef,
    scratch: &PleScratch,
    dims: HcDims,
    h: &BufferRef,
    out: &BufferRef,
    offset: u64,
) -> Result<()> {
    let width = dims.width();
    let embedding = if let Some(lut) = &weights.lut {
        encoder.choice(crate::chrome_trace::paths::Choice::Gather);
        encoder.bind_pipeline(&kernels.ple_gather)?;
        encoder.set_buffer(0, Some(bytes), 0);
        encoder.set_buffer(1, Some(lut), 0);
        encoder.set_buffer(2, Some(&scratch.emb), 0);
        set_value(&encoder, 3, &(weights.ple_dim as u32));
        dispatch_1d(encoder, weights.ple_dim);
        post_dispatch_barrier(&encoder);
        &*scratch.emb
    } else {
        // The MLX affine rows are already dequantized in the shared buffer.
        encoder.choice(crate::chrome_trace::paths::Choice::Dequantized);
        bytes
    };

    for (weight, target) in [
        (&weights.key_proj, &scratch.key),
        (&weights.value_proj, &scratch.value),
    ] {
        executor.encode_matmul_weight_buffers(
            encoder,
            embedding,
            1,
            weights.ple_dim,
            weight,
            target,
            true,
        )?;
    }
    post_dispatch_barrier(&encoder);
    for (input, input_offset, norm, target) in [
        (&*scratch.key, 0, &weights.norm_key, &scratch.key_normed),
        (h, offset, &weights.norm_query, &scratch.query),
    ] {
        encode_rms_norm_1p_at(kernels, encoder, input, input_offset, norm, target, dims)?;
    }
    post_dispatch_barrier(&encoder);

    encoder.bind_pipeline(&kernels.ple_gate)?;
    encoder.set_buffer(0, Some(&scratch.key_normed), 0);
    encoder.set_buffer(1, Some(&scratch.query), 0);
    encoder.set_buffer(2, Some(&scratch.value), 0);
    encoder.set_buffer(3, Some(&scratch.gated), 0);
    set_value(&encoder, 4, &(dims.hidden as u32));
    dispatch_groups(encoder, dims.hc, 256);
    post_dispatch_barrier(&encoder);

    encode_rms_norm_1p(
        kernels,
        encoder,
        &scratch.gated,
        &weights.norm_conv,
        &scratch.normed,
        dims,
    )?;
    post_dispatch_barrier(&encoder);

    let step = u32::try_from(state.step)
        .map_err(|_| InferError::Dimension(format!("PLE: step {} out of u32 range", state.step)))?;
    encoder.bind_pipeline(&kernels.ple_conv_add)?;
    encoder.set_buffer(0, Some(h), offset);
    encoder.set_buffer(1, Some(&scratch.gated), 0);
    encoder.set_buffer(2, Some(&scratch.normed), 0);
    encoder.set_buffer(3, Some(&state.ring), 0);
    encoder.set_buffer(4, Some(&weights.conv), 0);
    encoder.set_buffer(5, Some(out), offset);
    set_value(
        &encoder,
        6,
        &[
            width as u32,
            weights.kernel as u32,
            weights.dilation as u32,
            step,
        ],
    );
    dispatch_1d(encoder, width);
    post_dispatch_barrier(&encoder);
    state.step += 1;
    Ok(())
}

/// RMS norm grouped by `hidden`, gain `1 + w` (width `hc·hidden`).
pub(crate) fn encode_rms_norm_1p(
    kernels: &FlashNextKernels,
    encoder: impl DispatchEncoder,
    input: &BufferRef,
    weight: &BufferRef,
    out: &BufferRef,
    dims: HcDims,
) -> crate::Result<()> {
    encode_rms_norm_1p_at(kernels, encoder, input, 0, weight, out, dims)?;
    Ok(())
}

/// [`encode_rms_norm_1p`] reading `input` from byte offset `input_offset`.
pub(crate) fn encode_rms_norm_1p_at(
    kernels: &FlashNextKernels,
    encoder: impl DispatchEncoder,
    input: &BufferRef,
    input_offset: u64,
    weight: &BufferRef,
    out: &BufferRef,
    dims: HcDims,
) -> crate::Result<()> {
    encoder.bind_pipeline(&kernels.rms_norm_1p_groups)?;
    encoder.set_buffer(0, Some(input), input_offset);
    encoder.set_buffer(1, Some(weight), 0);
    encoder.set_buffer(2, Some(out), 0);
    set_value(&encoder, 3, &(dims.hidden as u32));
    set_value(&encoder, 4, &dims.eps);
    dispatch_groups(encoder, dims.hc, 1024);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    #[test]
    fn raw_chunk_matches_serial_ngram_reads() -> Result<()> {
        for (heads, width) in [(1, 3), (4, 7), (16, 8)] {
            let ple_dim = heads * width;
            let table: Vec<u8> = (0..37 * width).map(|i| (i * 13 % 127) as u8).collect();
            let read = |ids: &[u64], out: &mut [u8]| -> Result<()> {
                assert_eq!(out.len(), ids.len() * width);
                out.par_chunks_mut(width)
                    .zip(ids.par_iter())
                    .for_each(|(slot, &id)| {
                        let start = id as usize * width;
                        slot.copy_from_slice(&table[start..start + width]);
                    });
                Ok(())
            };
            // Repeated, non-monotone IDs include both ends of the table.
            let ids: Vec<Vec<u64>> = (0..67)
                .map(|r| (0..heads).map(|h| ((r * 11 + h * 5) % 37) as u64).collect())
                .collect();
            for capacity in [1, 7, 32, 33] {
                for chunk in ids.chunks(capacity) {
                    let mut serial = vec![0; chunk.len() * ple_dim];
                    for (row, target) in chunk.iter().zip(serial.chunks_mut(ple_dim)) {
                        read(row, target)?;
                    }
                    let flat = raw_chunk_bytes(chunk, heads, ple_dim, read)?;
                    assert_eq!(flat, serial, "heads={heads}, rows={}", chunk.len());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn raw_chunk_rejects_mismatched_rows_even_when_the_total_fits() {
        let ids = [vec![0], vec![1, 2, 3]];
        assert!(raw_chunk_bytes(&ids, 2, 8, |_, _| Ok(())).is_err());
    }

    #[test]
    fn raw_chunk_propagates_read_errors_and_accepts_empty_chunks() -> Result<()> {
        let failed = raw_chunk_bytes(&[vec![0, 1]], 2, 8, |_, _| {
            Err(InferError::Config("pread".into()))
        });
        assert!(matches!(failed, Err(InferError::Config(_))));
        assert!(raw_chunk_bytes(&[], 2, 8, |_, _| Ok(()))?.is_empty());
        Ok(())
    }
}
