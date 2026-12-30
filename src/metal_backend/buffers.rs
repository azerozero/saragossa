//! Allocation, cache and resolution of Metal buffers.

use super::moe::MoeStackTraceContext;
use super::*;

impl MetalExecutor {
    /// Forces retention of the derived buffers needed after the CPU copy is freed.
    pub(crate) fn prepare_cpu_weight_release(&self) {
        self.preserve_weight_caches
            .store(true, std::sync::atomic::Ordering::Release);
    }

    pub(super) fn preserving_weight_caches(&self) -> bool {
        self.preserve_weight_caches
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn resolve_embedding_weight_buffers(
        &self,
        embedding: &EmbeddingWeight,
    ) -> Result<MetalEmbeddingWeightBuffers> {
        match embedding {
            EmbeddingWeight::MicroScaled(weight) => Ok(MetalEmbeddingWeightBuffers::MicroScaled(
                self.resolve_micro(weight)?,
            )),
            EmbeddingWeight::DenseBf16(table) => Ok(MetalEmbeddingWeightBuffers::DenseBf16 {
                table: table.buffer().clone(),
                vocab: table.shape()[0],
                dim: table.shape()[1],
            }),
            EmbeddingWeight::Dense(table) => {
                let (vocab, dim) = table.as_matrix()?;
                Ok(MetalEmbeddingWeightBuffers::Dense {
                    table: self.cached_buffer_from_f32(table.data(), "resident_embed_dense")?,
                    vocab,
                    dim,
                })
            }
            EmbeddingWeight::AffineQuantized(weight) => {
                let [vocab, dim] = weight.shape() else {
                    return Err(InferError::Dimension(format!(
                        "quantized embedding expected rank 2, got {:?}",
                        weight.shape()
                    )));
                };
                let [packed_rows, packed_cols] = weight.packed_shape() else {
                    return Err(InferError::Dimension(format!(
                        "embedding packed_shape expected rank 2, got {:?}",
                        weight.packed_shape()
                    )));
                };
                if *packed_rows != *vocab {
                    return Err(InferError::Dimension(format!(
                        "embedding packed_rows={packed_rows} incompatible with vocab={vocab}"
                    )));
                }
                let groups = dim.checked_div(weight.group_size()).ok_or_else(|| {
                    InferError::Metal("quantized embedding group_size is zero".to_string())
                })?;
                Ok(MetalEmbeddingWeightBuffers::AffineQuantized {
                    packed: self.cached_affine_packed(weight, "resident_embed_packed")?,
                    packed_offset: affine_packed_offset(weight)?,
                    scales: self.cached_affine_scales(weight, "resident_embed_scales")?,
                    scales_offset: affine_scales_offset(weight)?,
                    biases: self.cached_affine_biases(weight, "resident_embed_biases")?,
                    biases_offset: affine_biases_offset(weight)?,
                    vocab: *vocab,
                    dim: *dim,
                    packed_cols: *packed_cols,
                    group_size: weight.group_size(),
                    bits: weight.bits(),
                    groups,
                })
            }
        }
    }

    pub(crate) fn embed_weight_tokens(
        &self,
        embedding: &EmbeddingWeight,
        token_ids: &[usize],
        embedding_scale: f32,
        recast_bf16: bool,
    ) -> Result<Tensor> {
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let (output, dim) = self.encode_embed_weight_tokens(
            encoder,
            embedding,
            token_ids,
            embedding_scale,
            recast_bf16,
        )?;
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        Tensor::from_vec(
            vec![token_ids.len(), dim],
            read_f32_buffer(
                &output,
                checked_len(token_ids.len(), dim, "embedding Metal")?,
            )?,
        )
    }

    /// Encodes the `[tokens, dim]` gather of `embedding` (scaled, with an optional
    /// bf16 recast) and returns the output buffer with `dim`, without commit.
    pub(crate) fn encode_embed_weight_tokens(
        &self,
        encoder: &ComputeCommandEncoderRef,
        embedding: &EmbeddingWeight,
        token_ids: &[usize],
        embedding_scale: f32,
        recast_bf16: bool,
    ) -> Result<(metal::Buffer, usize)> {
        let Some(&dim) = embedding.shape().get(1) else {
            return Err(InferError::Dimension(format!(
                "embedding expected rank 2, got {:?}",
                embedding.shape()
            )));
        };
        if embedding.shape().len() != 2 || token_ids.is_empty() {
            return Err(InferError::Dimension(format!(
                "invalid embedding or tokens: shape={:?}, tokens={}",
                embedding.shape(),
                token_ids.len()
            )));
        }
        let indices = embedding_indices(embedding, token_ids)?;
        let weights = self.resolve_embedding_weight_buffers(embedding)?;
        let indices = self.upload_u32_buffer(&indices, "embedding_indices")?;
        let output_len = checked_len(token_ids.len(), dim, "embedding Metal")?;
        let output = self.uncached_f32_buffer(output_len, "embedding_output")?;
        self.encode_embeddings_from_indices_scaled(
            encoder,
            &weights,
            &indices,
            &output,
            dim,
            token_ids.len(),
            embedding_scale,
            recast_bf16,
        )?;
        Ok((output, dim))
    }

    pub(crate) fn resolve_linear_attn_resident_weights(
        &self,
        weights: LinearAttnResidentWeights<'_>,
    ) -> Result<MetalLinearAttnResidentWeights> {
        Ok(MetalLinearAttnResidentWeights {
            in_proj: self.resolve_concat_linear_weight_buffers(
                &[
                    weights.in_proj_qkv.weight(),
                    weights.in_proj_z.weight(),
                    weights.in_proj_b.weight(),
                    weights.in_proj_a.weight(),
                ],
                "resident_la_in_proj_concat",
            )?,
            out_proj: self
                .resolve_linear_weight_buffers(weights.out_proj.weight(), "resident_la_out")?,
            conv_weight: self
                .cached_buffer_from_f32(weights.conv_weight.data(), "resident_la_conv_weight")?,
            a_log: self.cached_buffer_from_f32(weights.a_log, "resident_la_a_log")?,
            dt_bias: self.cached_buffer_from_f32(weights.dt_bias, "resident_la_dt_bias")?,
            norm_weight: self.cached_buffer_from_f32(weights.norm_weight, "resident_la_norm")?,
        })
    }

    pub(crate) fn resolve_linear_attn_resident_dense_weights(
        &self,
        weights: LinearAttnResidentWeights<'_>,
    ) -> Result<MetalLinearAttnResidentDenseWeights> {
        let full_sources = [
            weights.in_proj_qkv.weight(),
            weights.in_proj_z.weight(),
            weights.in_proj_b.weight(),
            weights.in_proj_a.weight(),
        ];
        let full = if self.concat_duplication_worth_avoiding(&full_sources) {
            None
        } else {
            match self.resolve_linear_attn_resident_weights(weights) {
                Ok(weights) => Some(weights),
                Err(InferError::Dimension(error)) => {
                    if crate::runtime_flags::trace_resident_enabled() {
                        stderrln!("linear-attn resident full concat: fallback ({error})");
                    }
                    None
                }
                Err(error) => return Err(error),
            }
        };
        // The full path comes before all fallbacks; only the kill-switch
        // makes z+beta+gate useful when it could be built.
        let needs_z_beta_gate = full.is_none() || !linear_full_concat_enabled();
        Ok(MetalLinearAttnResidentDenseWeights {
            full,
            qkv_z: self.resolve_linear_attn_pair_weights(
                weights.in_proj_qkv,
                weights.in_proj_z,
                "resident_la_in_proj_qkv_z",
                "resident_la_in_proj_qkv",
                "resident_la_in_proj_z",
            )?,
            beta_gate: self.resolve_linear_attn_pair_weights(
                weights.in_proj_b,
                weights.in_proj_a,
                "resident_la_in_proj_beta_gate",
                "resident_la_in_proj_b",
                "resident_la_in_proj_a",
            )?,
            z_beta_gate: {
                let sources = [
                    weights.in_proj_z.weight(),
                    weights.in_proj_b.weight(),
                    weights.in_proj_a.weight(),
                ];
                if !needs_z_beta_gate || self.concat_duplication_worth_avoiding(&sources) {
                    None
                } else {
                    match self.resolve_concat_linear_weight_buffers(
                        &sources,
                        "resident_la_in_proj_z_beta_gate",
                    ) {
                        Ok(weights) => Some(weights),
                        Err(InferError::Dimension(_)) => None,
                        Err(error) => return Err(error),
                    }
                }
            },
            out_proj: self
                .resolve_linear_weight_buffers(weights.out_proj.weight(), "resident_la_out")?,
            conv_weight: self
                .cached_buffer_from_f32(weights.conv_weight.data(), "resident_la_conv_weight")?,
            a_log: self.cached_buffer_from_f32(weights.a_log, "resident_la_a_log")?,
            dt_bias: self.cached_buffer_from_f32(weights.dt_bias, "resident_la_dt_bias")?,
            norm_weight: self.cached_buffer_from_f32(weights.norm_weight, "resident_la_norm")?,
        })
    }

    pub(super) fn resolve_linear_attn_pair_weights(
        &self,
        first: &Linear,
        second: &Linear,
        concat_label: &'static str,
        first_label: &'static str,
        second_label: &'static str,
    ) -> Result<MetalLinearAttnResidentPairWeights> {
        let sources = [first.weight(), second.weight()];
        let resolved = if self.concat_would_duplicate_affine_storage(&sources) {
            MetalLinearAttnResidentPairWeights::Split {
                first: self.resolve_linear_weight_buffers(first.weight(), first_label)?,
                second: self.resolve_linear_weight_buffers(second.weight(), second_label)?,
            }
        } else {
            match self.resolve_concat_linear_weight_buffers(&sources, concat_label) {
                Ok(weights) => MetalLinearAttnResidentPairWeights::Concat(weights),
                Err(InferError::Dimension(_)) => MetalLinearAttnResidentPairWeights::Split {
                    first: self.resolve_linear_weight_buffers(first.weight(), first_label)?,
                    second: self.resolve_linear_weight_buffers(second.weight(), second_label)?,
                },
                Err(error) => return Err(error),
            }
        };
        if crate::runtime_flags::trace_resident_enabled() {
            trace_linear_attn_pair(concat_label, &resolved);
        }
        Ok(resolved)
    }

    pub(crate) fn resolve_moe_shared_weights(
        &self,
        router: &Linear,
        experts: &[GatedMlp],
        shared_expert: &GatedMlp,
        shared_gate: &Linear,
    ) -> Result<MetalMoeSharedWeights> {
        self.resolve_moe_shared_weights_with_context(
            router,
            experts,
            shared_expert,
            shared_gate,
            MoeStackTraceContext::runtime(),
        )
    }

    pub(crate) fn resolve_moe_shared_weights_for_cpu_release(
        &self,
        router: &Linear,
        experts: &[GatedMlp],
        shared_expert: &GatedMlp,
        shared_gate: &Linear,
        layer_index: Option<usize>,
    ) -> Result<MetalMoeSharedWeights> {
        self.resolve_moe_shared_weights_with_context(
            router,
            experts,
            shared_expert,
            shared_gate,
            MoeStackTraceContext::cpu_release(layer_index),
        )
    }

    pub(crate) fn resolve_moe_shared_weights_for_prefill(
        &self,
        router: &Linear,
        experts: &[GatedMlp],
        shared_expert: &GatedMlp,
        shared_gate: &Linear,
        layer_index: usize,
    ) -> Result<MetalMoeSharedWeights> {
        self.resolve_moe_shared_weights_with_context(
            router,
            experts,
            shared_expert,
            shared_gate,
            MoeStackTraceContext::prefill(layer_index),
        )
    }

    fn resolve_moe_shared_weights_with_context(
        &self,
        router: &Linear,
        experts: &[GatedMlp],
        shared_expert: &GatedMlp,
        shared_gate: &Linear,
        trace_context: MoeStackTraceContext,
    ) -> Result<MetalMoeSharedWeights> {
        ensure_biasless(router, "router")?;
        ensure_biasless(shared_gate, "shared_gate")?;
        let (shared_gate_proj, shared_up_proj, shared_down_proj) = shared_expert.projections();
        ensure_biasless(shared_gate_proj, "shared_gate_proj")?;
        ensure_biasless(shared_up_proj, "shared_up_proj")?;
        ensure_biasless(shared_down_proj, "shared_down_proj")?;
        let weights = MetalMoeSharedWeights {
            router: self.resolve_linear_weight_buffers(router.weight(), "resident_moe_router")?,
            stacked: self.stacked_moe_buffers_with_context(experts, trace_context)?,
            shared_gate: self
                .resolve_linear_weight_buffers(shared_gate.weight(), "resident_shared_gate")?,
            shared_gate_proj: self.resolve_linear_weight_buffers(
                shared_gate_proj.weight(),
                "resident_shared_gate_proj",
            )?,
            shared_up_proj: self.resolve_linear_weight_buffers(
                shared_up_proj.weight(),
                "resident_shared_up_proj",
            )?,
            shared_down_proj: self.resolve_linear_weight_buffers(
                shared_down_proj.weight(),
                "resident_shared_down_proj",
            )?,
        };
        if crate::runtime_flags::trace_moe_enabled()
            || crate::runtime_flags::trace_resident_enabled()
        {
            trace_moe_shared_weights(&weights);
        }
        Ok(weights)
    }

    pub(crate) fn resolve_moe_routed_weights(
        &self,
        router: &Linear,
        experts: &[GatedMlp],
    ) -> Result<MetalMoeRoutedWeights> {
        self.resolve_moe_routed_weights_with_context(
            router,
            experts,
            MoeStackTraceContext::runtime(),
        )
    }

    pub(crate) fn resolve_moe_routed_weights_for_cpu_release(
        &self,
        router: &Linear,
        experts: &[GatedMlp],
        layer_index: Option<usize>,
    ) -> Result<MetalMoeRoutedWeights> {
        self.resolve_moe_routed_weights_with_context(
            router,
            experts,
            MoeStackTraceContext::cpu_release(layer_index),
        )
    }

    fn resolve_moe_routed_weights_with_context(
        &self,
        router: &Linear,
        experts: &[GatedMlp],
        trace_context: MoeStackTraceContext,
    ) -> Result<MetalMoeRoutedWeights> {
        ensure_biasless(router, "router")?;
        Ok(MetalMoeRoutedWeights {
            router: self.resolve_linear_weight_buffers(router.weight(), "resident_moe_router")?,
            stacked: self.stacked_moe_buffers_with_context(experts, trace_context)?,
        })
    }

    pub(crate) fn linear_weight_out_dim(&self, weight: &MetalLinearWeightBuffers) -> usize {
        match weight {
            MetalLinearWeightBuffers::MicroScaled(weight) => weight.out_dim,
            MetalLinearWeightBuffers::DenseBf16 { out_dim, .. }
            | MetalLinearWeightBuffers::Dense { out_dim, .. }
            | MetalLinearWeightBuffers::AffineQuantized { out_dim, .. } => *out_dim,
        }
    }

    pub(crate) fn linear_weight_in_dim(&self, weight: &MetalLinearWeightBuffers) -> usize {
        match weight {
            MetalLinearWeightBuffers::MicroScaled(weight) => weight.in_dim,
            MetalLinearWeightBuffers::DenseBf16 { in_dim, .. }
            | MetalLinearWeightBuffers::Dense { in_dim, .. }
            | MetalLinearWeightBuffers::AffineQuantized { in_dim, .. } => *in_dim,
        }
    }

    pub(super) fn buffer_from_f32(
        &self,
        data: &[f32],
        label: &'static str,
    ) -> Result<metal::Buffer> {
        self.buffer_from_slice(data, label)
    }

    pub(super) fn buffer_from_u32(
        &self,
        data: &[u32],
        label: &'static str,
    ) -> Result<metal::Buffer> {
        self.buffer_from_slice(data, label)
    }

    /// Allocates the final shared storage of a quantized weight payload.
    pub(crate) fn weight_buffer_from_u32(&self, data: &[u32]) -> Result<metal::Buffer> {
        self.buffer_from_u32(data, "single_copy_weight_packed")
    }

    /// Allocates the final shared storage of compact U8 scales.
    pub(crate) fn weight_buffer_from_u8(&self, data: &[u8]) -> Result<metal::Buffer> {
        self.buffer_from_slice(data, "single_copy_weight_scales")
    }

    /// Reads raw bytes (U8 scales) into their final shared storage.
    pub(crate) fn weight_buffer_from_u8_file(
        &self,
        path: &std::path::Path,
        offset: u64,
        len_bytes: usize,
    ) -> Result<metal::Buffer> {
        self.weight_buffer_from_file(path, offset, len_bytes)
    }

    /// Allocates the final shared storage of a native bf16 payload.
    #[cfg(test)]
    pub(crate) fn weight_buffer_from_bf16_bytes(&self, data: &[u8]) -> Result<metal::Buffer> {
        if !data.len().is_multiple_of(std::mem::size_of::<u16>()) {
            return Err(InferError::Shape(format!(
                "single-copy bf16 payload of {} bytes",
                data.len()
            )));
        }
        self.buffer_from_slice(data, "single_copy_weight_affine")
    }

    /// Reads a bf16 payload directly into its final shared storage.
    pub(crate) fn weight_buffer_from_bf16_file(
        &self,
        path: &std::path::Path,
        offset: u64,
        len_bytes: usize,
    ) -> Result<metal::Buffer> {
        if !len_bytes.is_multiple_of(std::mem::size_of::<u16>()) {
            return Err(InferError::Shape(format!(
                "single-copy bf16 payload of {len_bytes} bytes"
            )));
        }
        self.weight_buffer_from_file(path, offset, len_bytes)
    }

    /// Reads little-endian `u32` codes directly into their final
    /// shared storage. Avoids the transient `Vec<u8>` then `Vec<u32>`
    /// that the system allocator keeps mapped (MALLOC_LARGE) after their `free`.
    pub(crate) fn weight_buffer_from_u32_file(
        &self,
        path: &std::path::Path,
        offset: u64,
        len_bytes: usize,
    ) -> Result<metal::Buffer> {
        // NOTE: the file stores little-endian u32; the raw copy equals
        // `u32::from_le_bytes` on Metal targets, all little-endian.
        const _: () = assert!(cfg!(target_endian = "little"));
        if !len_bytes.is_multiple_of(std::mem::size_of::<u32>()) {
            return Err(InferError::Shape(format!(
                "single-copy u32 payload of {len_bytes} bytes"
            )));
        }
        self.weight_buffer_from_file(path, offset, len_bytes)
    }

    /// View `(buffer, byte offset)` over a weight payload of `element`
    /// bytes per value.
    ///
    /// With [`crate::runtime_flags::mmap_weights_enabled`] and a file offset
    /// aligned to 16 bytes (a requirement of the tiled kernels), the buffer
    /// wraps the file pages without a copy: two processes then share
    /// the file cache. Otherwise, it copies into a fresh buffer at offset 0.
    ///
    /// NOTE: the shard must not be rewritten or truncated while it is
    /// mapped: a page that falls outside the file raises SIGBUS on first access, and
    /// an in-place rewrite changes the weights under the loaded model.
    pub(crate) fn weight_view_from_file(
        &self,
        path: &std::path::Path,
        offset: u64,
        len_bytes: usize,
        element: usize,
    ) -> Result<(metal::Buffer, usize)> {
        const _: () = assert!(cfg!(target_endian = "little"));
        if element == 0 || !len_bytes.is_multiple_of(element) {
            return Err(InferError::Shape(format!(
                "single-copy payload of {len_bytes} bytes for elements of {element}"
            )));
        }
        if crate::runtime_flags::mmap_weights_enabled() && offset.is_multiple_of(16) {
            return self.weight_view_mmap(path, offset, len_bytes);
        }
        Ok((self.weight_buffer_from_file(path, offset, len_bytes)?, 0))
    }

    #[expect(
        unsafe_code,
        reason = "read-only mmap of a shard wrapped by newBufferWithBytesNoCopy"
    )]
    pub(super) fn weight_view_mmap(
        &self,
        path: &std::path::Path,
        offset: u64,
        len_bytes: usize,
    ) -> Result<(metal::Buffer, usize)> {
        use metal::foreign_types::ForeignType;
        use metal::objc::runtime::{Object, Sel};
        use metal::objc::Message;
        use std::os::fd::AsRawFd;

        let io = |source| InferError::Io {
            path: path.to_path_buf(),
            source,
        };
        if len_bytes == 0 {
            return Err(InferError::Shape("empty single-copy payload".to_string()));
        }
        let file = std::fs::File::open(path).map_err(io)?;
        crate::safetensor::check_file_range(&file, offset, len_bytes, "poids Metal")?;
        // SAFETY: sysconf has no side effects.
        let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
            .ok()
            .filter(|page| page.is_power_of_two())
            .ok_or_else(|| InferError::Metal("invalid page size".to_string()))?;
        let start = offset - offset % page;
        let delta = usize::try_from(offset - start)
            .map_err(|_| InferError::Shape("mmap offset too large".to_string()))?;
        let map_len = delta
            .checked_add(len_bytes)
            .and_then(|len| len.checked_next_multiple_of(page as usize))
            .ok_or_else(|| InferError::Shape("mmap window too large".to_string()))?;
        let file_offset = libc::off_t::try_from(start)
            .map_err(|_| InferError::Shape("mmap offset too large".to_string()))?;
        let map_len_ns = checked_nsuint(map_len, "weight_mmap")?;
        // SAFETY: window bounded by check_file_range (the last partial
        // page is zero-filled), fd valid during the call; the
        // mapping survives closing the file.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                file_offset,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io(std::io::Error::last_os_error()));
        }
        // Metal copies the block and calls it when the buffer is released: the
        // mapping lives exactly as long as the MTLBuffer and its clones.
        let unmap = block::ConcreteBlock::new(|ptr: *const std::ffi::c_void, len: NSUInteger| {
            // SAFETY: (ptr, len) is the mapping created above, released only once
            // by Metal when no buffer references it anymore.
            unsafe { libc::munmap(ptr.cast_mut(), len as usize) };
        })
        .copy();
        let device = self.device.as_ptr().cast::<Object>();
        let options = MTLResourceOptions::StorageModeShared;
        let deallocator: *const block::Block<(*const std::ffi::c_void, NSUInteger), ()> = &*unmap;
        // SAFETY: live device; arguments and return value exactly those of
        // `newBufferWithBytesNoCopy:length:options:deallocator:`. The raw
        // return value is checked against nil before making a Buffer of it (non-null).
        let raw = unsafe {
            (*device).send_message::<_, *mut metal::MTLBuffer>(
                Sel::register("newBufferWithBytesNoCopy:length:options:deallocator:"),
                (ptr.cast_const(), map_len_ns, options, deallocator),
            )
        }
        .map_err(|error| InferError::Metal(format!("newBufferWithBytesNoCopy: {error:?}")));
        let raw = match raw {
            Ok(raw) => raw,
            Err(error) => {
                // SAFETY: the call failed, Metal does not hold the mapping.
                unsafe { libc::munmap(ptr, map_len) };
                return Err(error);
            }
        };
        if raw.is_null() {
            // SAFETY: Metal refused the pointer and will not call the block.
            unsafe { libc::munmap(ptr, map_len) };
            return Err(InferError::Metal(format!(
                "newBufferWithBytesNoCopy refused for {}",
                path.display()
            )));
        }
        // SAFETY: `raw` is a non-null MTLBuffer retained (+1) by `new…`.
        let buffer = unsafe { metal::Buffer::from_ptr(raw) };
        #[cfg(test)]
        super::flags::MMAP_WEIGHT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok((buffer, delta))
    }

    #[expect(
        unsafe_code,
        reason = "initial write of a StorageModeShared MTLBuffer from the weight file"
    )]
    fn weight_buffer_from_file(
        &self,
        path: &std::path::Path,
        offset: u64,
        len_bytes: usize,
    ) -> Result<metal::Buffer> {
        use std::os::unix::fs::FileExt;

        if len_bytes == 0 {
            return Err(InferError::Shape("empty single-copy payload".to_string()));
        }
        let file = std::fs::File::open(path).map_err(|source| InferError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        crate::safetensor::check_file_range(&file, offset, len_bytes, "poids Metal")?;
        let buffer = checked_buffer(
            &self.device,
            checked_nsuint(len_bytes, "single_copy_weight_affine_file")?,
            MTLResourceOptions::StorageModeShared,
        )?;
        // SAFETY: fresh shared buffer, initialized by Metal, exclusively
        // owned here and without a GPU command; SharedRows bounds the u8 Pod view.
        unsafe {
            SharedRows::<u8>::with_mut_slice(&buffer, 0, len_bytes, |destination| {
                file.read_exact_at(destination, offset)
            })?
        }
        .map_err(|source| InferError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(buffer)
    }

    /// Converts block by block into the final f32 storage without a full CPU mirror.
    pub(crate) fn weight_buffer_dense_f32_file(
        &self,
        file: &std::fs::File,
        offset: u64,
        len_bytes: usize,
        dtype: safetensors::Dtype,
        name: &str,
    ) -> Result<metal::Buffer> {
        if !crate::safetensor::is_dense_float_dtype(dtype) {
            return Err(InferError::UnsupportedDtype {
                name: name.to_string(),
                dtype,
            });
        }
        crate::safetensor::check_file_range(file, offset, len_bytes, name)?;
        let width = dtype.bitsize() / 8;
        if width == 0 || len_bytes == 0 || !len_bytes.is_multiple_of(width) {
            return Err(InferError::Shape(format!(
                "invalid dense payload for {name}"
            )));
        }
        let len = len_bytes / width;
        self.weight_buffer_f32_with(len, |destination| {
            for (chunk, out) in destination.chunks_mut(16 * 1024).enumerate() {
                let at = offset + (chunk * 16 * 1024 * width) as u64;
                let values =
                    crate::safetensor::read_dense_f32_at(file, at, out.len() * width, dtype, name)?;
                out.copy_from_slice(&values);
            }
            Ok(())
        })
    }

    /// Exclusively initializes the final f32 storage of a weight or a concat.
    #[expect(
        unsafe_code,
        reason = "exclusive initialization of the shared f32 buffer"
    )]
    pub(crate) fn weight_buffer_f32_with(
        &self,
        len: usize,
        fill: impl FnOnce(&mut [f32]) -> Result<()>,
    ) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Shape("empty shared f32 weight".into()));
        }
        let buffer = checked_buffer(
            &self.device,
            byte_len::<f32>(len)?,
            MTLResourceOptions::StorageModeShared,
        )?;
        // SAFETY: fresh shared buffer, without alias or GPU access; SharedRows
        // checks the size and f32 alignment before the exclusive initialization.
        unsafe {
            SharedRows::<f32>::with_mut_slice(&buffer, 0, len, fill)??;
        }
        Ok(buffer)
    }

    /// Allocates the final shared storage of an affine weight (`u32` codes,
    /// bf16 scales and minimums) and has `fill` fill it in place, without
    /// an intermediate CPU copy. Metal returns fresh buffers zeroed.
    #[expect(
        unsafe_code,
        reason = "initial write of fresh StorageModeShared MTLBuffers"
    )]
    pub(crate) fn weight_buffers_affine_with(
        &self,
        packed_len: usize,
        affine_len: usize,
        fill: impl FnOnce(&mut [u32], &mut [u16], &mut [u16]) -> Result<()>,
    ) -> Result<(metal::Buffer, metal::Buffer, metal::Buffer)> {
        if packed_len == 0 || affine_len == 0 {
            return Err(InferError::Metal(
                "empty single-copy affine weight".to_string(),
            ));
        }
        let new = |bytes: usize| -> Result<metal::Buffer> {
            let buffer = self.device.new_buffer(
                checked_nsuint(bytes, "single_copy_weight_affine")?,
                MTLResourceOptions::StorageModeShared,
            );
            if buffer.contents().is_null() {
                return Err(InferError::Metal(
                    "affine StorageModeShared MTLBuffer without a CPU pointer".to_string(),
                ));
            }
            Ok(buffer)
        };
        let packed = new(byte_len_usize::<u32>(packed_len)?)?;
        let scales = new(byte_len_usize::<u16>(affine_len)?)?;
        let biases = new(byte_len_usize::<u16>(affine_len)?)?;
        // SAFETY: three fresh shared buffers, initialized by Metal and
        // distinct, without GPU access or CPU alias. SharedRows checks the
        // Pod sizes and alignments; the views expire before the return.
        unsafe {
            SharedRows::<u32>::with_mut_slice(&packed, 0, packed_len, |packed_slice| {
                SharedRows::<u16>::with_mut_slice(&scales, 0, affine_len, |scales_slice| {
                    SharedRows::<u16>::with_mut_slice(&biases, 0, affine_len, |biases_slice| {
                        fill(packed_slice, scales_slice, biases_slice)
                    })?
                })?
            })??;
        }
        Ok((packed, scales, biases))
    }

    /// Allocates the final shared bf16 storage from a generic f32 source.
    pub(crate) fn weight_buffer_from_f32_as_bf16(&self, data: &[f32]) -> Result<metal::Buffer> {
        self.buffer_from_f32_as_bf16(data, "single_copy_weight_affine")
    }

    pub(super) fn upload_f32_buffer(
        &self,
        data: &[f32],
        label: &'static str,
    ) -> Result<metal::Buffer> {
        let buffer = self.scratch_buffer(data.len(), MetalBufferElement::F32, label)?;
        write_f32_buffer(&buffer, data)?;
        Ok(buffer)
    }

    pub(super) fn upload_u32_buffer(
        &self,
        data: &[u32],
        label: &'static str,
    ) -> Result<metal::Buffer> {
        let buffer = self.scratch_buffer(data.len(), MetalBufferElement::U32, label)?;
        write_u32_buffer(&buffer, data)?;
        Ok(buffer)
    }

    /// Returns a resident Metal buffer for `data`, memoized by pointer
    /// address (weights/norms have a stable address across tokens → a single
    /// upload). Exposed as `pub(crate)` to buffer the norm tensors of the
    /// resident decode (1c).
    pub(crate) fn cached_buffer_from_f32(
        &self,
        data: &[f32],
        label: &'static str,
    ) -> Result<metal::Buffer> {
        self.cached_buffer(
            MetalBufferSource::Pointer(data.as_ptr().addr()),
            data.len(),
            MetalBufferElement::F32,
            label,
            || self.buffer_from_f32(data, label),
        )
    }

    #[cfg(test)]
    pub(super) fn cached_buffer_from_u32(
        &self,
        data: &[u32],
        label: &'static str,
    ) -> Result<metal::Buffer> {
        self.cached_buffer(
            MetalBufferSource::Pointer(data.as_ptr().addr()),
            data.len(),
            MetalBufferElement::U32,
            label,
            || self.buffer_from_u32(data, label),
        )
    }

    /// Returns a resident bf16 Metal buffer (RNE rounding from f32), memoized by
    /// the address of the source f32 pointer → a single upload (at load, not per token).
    ///
    /// Used for the quantized scales/biases: the qmv/swiglu/gather/argmax kernels
    /// read them as `bfloat` (`float` accumulation unchanged), halving their
    /// memory traffic (about 8% of the decode weight traffic) and aligning the numerics with mlx.
    #[cfg(any(feature = "stt", feature = "tts", test))]
    pub(crate) fn cached_buffer_from_f32_as_bf16(
        &self,
        data: &[f32],
        label: &'static str,
    ) -> Result<metal::Buffer> {
        self.cached_buffer(
            MetalBufferSource::Pointer(data.as_ptr().addr()),
            data.len(),
            MetalBufferElement::Bf16,
            label,
            || self.buffer_from_f32_as_bf16(data, label),
        )
    }

    /// Non-memoized bf16 upload (RNE rounding), for concatenated buffers
    /// (qkv_split, stacked MoE experts) built on the fly.
    pub(super) fn buffer_from_f32_as_bf16(
        &self,
        data: &[f32],
        label: &'static str,
    ) -> Result<metal::Buffer> {
        self.buffer_from_slice(&f32_slice_to_bf16(data), label)
    }

    pub(super) fn cached_affine_packed(
        &self,
        weight: &AffineQuantizedTensor,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if let Some((buffer, _)) = weight.packed_metal_view() {
            return Ok(buffer.clone());
        }
        self.cached_buffer(
            MetalBufferSource::Affine {
                weight_id: weight.weight_id(),
                part: AffineWeightPart::Packed,
            },
            weight.packed_len(),
            MetalBufferElement::U32,
            label,
            || self.buffer_from_u32(weight.packed_data(), label),
        )
    }

    pub(super) fn cached_affine_scales(
        &self,
        weight: &AffineQuantizedTensor,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if let Some((buffer, _)) = weight.scales_metal_view() {
            return Ok(buffer.clone());
        }
        self.cached_buffer(
            MetalBufferSource::Affine {
                weight_id: weight.weight_id(),
                part: AffineWeightPart::Scales,
            },
            weight.scales_len(),
            MetalBufferElement::Bf16,
            label,
            || {
                let scales = weight.scales_f32();
                self.buffer_from_f32_as_bf16(scales.as_ref(), label)
            },
        )
    }

    pub(super) fn cached_affine_biases(
        &self,
        weight: &AffineQuantizedTensor,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if let Some((buffer, _)) = weight.biases_metal_view() {
            return Ok(buffer.clone());
        }
        self.cached_buffer(
            MetalBufferSource::Affine {
                weight_id: weight.weight_id(),
                part: AffineWeightPart::Biases,
            },
            weight.biases_len(),
            MetalBufferElement::Bf16,
            label,
            || {
                let biases = weight.biases_f32();
                self.buffer_from_f32_as_bf16(biases.as_ref(), label)
            },
        )
    }

    pub(super) fn cached_buffer(
        &self,
        source: MetalBufferSource,
        len: usize,
        element: MetalBufferElement,
        label: &'static str,
        create: impl FnOnce() -> Result<metal::Buffer>,
    ) -> Result<metal::Buffer> {
        let key = MetalBufferKey {
            source,
            len,
            element,
        };
        let mut buffers = self
            .weight_buffers
            .lock()
            .map_err(|_| InferError::Metal(format!("Metal buffer cache poisoned: {label}")))?;
        if let Some(buffer) = buffers.get(&key) {
            return Ok(buffer.clone());
        }
        let buffer = create()?;
        buffers.insert(key, buffer.clone());
        Ok(buffer)
    }

    pub(super) fn buffer_from_slice<T>(
        &self,
        data: &[T],
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if data.is_empty() {
            return Err(InferError::Metal(format!("buffer {label} is empty")));
        }
        let bytes = byte_len_usize::<T>(data.len())?;
        Ok(self.device.new_buffer_with_data(
            data.as_ptr().cast::<c_void>(),
            checked_nsuint(bytes, label)?,
            MTLResourceOptions::StorageModeShared,
        ))
    }

    pub(super) fn new_f32_buffer(&self, len: usize, label: &'static str) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} is empty")));
        }
        self.scratch_buffer(len, MetalBufferElement::F32, label)
    }

    pub(super) fn new_u32_buffer(&self, len: usize, label: &'static str) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} is empty")));
        }
        self.scratch_buffer(len, MetalBufferElement::U32, label)
    }

    pub(super) fn new_bf16_buffer(&self, len: usize, label: &'static str) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} is empty")));
        }
        self.scratch_buffer(len, MetalBufferElement::Bf16, label)
    }

    pub(super) fn uncached_f32_buffer(
        &self,
        len: usize,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} is empty")));
        }
        let buffer = checked_buffer(
            &self.device,
            byte_len::<f32>(len)?,
            MTLResourceOptions::StorageModeShared,
        )?;
        if crate::runtime_flags::trace_gpu_alloc_enabled() {
            stderrln!(
                "uncached_alloc label={label} len={len} element=f32 bytes={}",
                buffer.length()
            );
        }
        Ok(buffer)
    }

    /// Fresh NON-memoized bf16 buffer (StorageModeShared, CPU-readable): K/V
    /// of a prefill stored in bf16, then handed over to the CPU cache.
    pub(super) fn uncached_bf16_buffer(
        &self,
        len: usize,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} is empty")));
        }
        let buffer = checked_buffer(
            &self.device,
            byte_len::<u16>(len)?,
            MTLResourceOptions::StorageModeShared,
        )?;
        if crate::runtime_flags::trace_gpu_alloc_enabled() {
            stderrln!(
                "uncached_alloc label={label} len={len} element=bf16 bytes={}",
                buffer.length()
            );
        }
        Ok(buffer)
    }

    /// Fresh NON-memoized u32 buffer (StorageModeShared, CPU-readable), for
    /// diagnostic readbacks where memoization by label would alias the
    /// occurrences (expert indices per layer, light-batch stats).
    pub(super) fn uncached_u32_buffer(
        &self,
        len: usize,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} is empty")));
        }
        let buffer = checked_buffer(
            &self.device,
            byte_len::<u32>(len)?,
            MTLResourceOptions::StorageModeShared,
        )?;
        if crate::runtime_flags::trace_gpu_alloc_enabled() {
            stderrln!(
                "uncached_alloc label={label} len={len} element=u32 bytes={}",
                buffer.length()
            );
        }
        Ok(buffer)
    }

    pub(super) fn private_f32_buffer(
        &self,
        len: usize,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} is empty")));
        }
        #[cfg(test)]
        if let Some(result) = super::prefill::allocate_phase_scratch_for_test(self, len, label) {
            return result;
        }
        self.scratch_buffer_with_options(
            len,
            MetalBufferElement::F32,
            label,
            scratch_resource_options(),
        )
    }

    pub(super) fn private_u32_buffer(
        &self,
        len: usize,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} is empty")));
        }
        self.scratch_buffer_with_options(
            len,
            MetalBufferElement::U32,
            label,
            scratch_resource_options(),
        )
    }

    pub(super) fn private_bf16_buffer(
        &self,
        len: usize,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} is empty")));
        }
        self.scratch_buffer_with_options(
            len,
            MetalBufferElement::Bf16,
            label,
            scratch_resource_options(),
        )
    }

    pub(super) fn scratch_buffer(
        &self,
        len: usize,
        element: MetalBufferElement,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        self.scratch_buffer_with_options(len, element, label, MTLResourceOptions::StorageModeShared)
    }

    pub(super) fn scratch_buffer_with_options(
        &self,
        len: usize,
        element: MetalBufferElement,
        label: &'static str,
        options: MTLResourceOptions,
    ) -> Result<metal::Buffer> {
        #[cfg(test)]
        let _scratch = crate::chrome_trace::warm::Phase::new("scratch", "executor cache");
        let requested = ScratchBufferKey::current(label, len, element);
        let mut buffers = self
            .scratch_buffers
            .lock()
            .map_err(|_| InferError::Metal(format!("Metal scratch cache poisoned: {label}")))?;
        let key = buffers.resolved_key(requested);
        let len = key.len;
        let last_used = buffers.next_use();
        if let Some(entry) = buffers.entries.get_mut(&key) {
            entry.last_used = last_used;
            // A cache miss already yields a buffer with undefined contents: all
            // scratch callers overwrite it before reading. A previous `Empty`
            // state after memory pressure therefore honors the same contract.
            let _ = entry
                .buffer
                .set_purgeable_state(MTLPurgeableState::NonVolatile);
            return Ok(entry.buffer.clone());
        }
        let bytes = match element {
            MetalBufferElement::U8 => byte_len::<u8>(len)?,
            MetalBufferElement::F32 => byte_len::<f32>(len)?,
            MetalBufferElement::U32 => byte_len::<u32>(len)?,
            MetalBufferElement::Bf16 => byte_len::<u16>(len)?,
        };
        let buffer = checked_buffer(&self.device, bytes, options)?;
        buffers.total_bytes = buffers.total_bytes.saturating_add(buffer.length());
        if crate::runtime_flags::trace_gpu_alloc_enabled() {
            // One line per fresh allocation (never per hit): this is what
            // lets us break down the footprint of a long prefill per buffer.
            stderrln!(
                "scratch_alloc label={label} len={len} element={element:?} bytes={} total_bytes={} entries={}",
                buffer.length(),
                buffers.total_bytes,
                buffers.entries.len() + 1
            );
        }
        buffers.entries.insert(
            key,
            ScratchBufferEntry {
                buffer: buffer.clone(),
                last_used,
            },
        );
        Ok(buffer)
    }

    /// Bytes the allocator would add for these requests. A larger entry covers
    /// a request when the current row capacity allows reusing it.
    pub(crate) fn missing_scratch_bytes(
        &self,
        requests: &std::collections::HashSet<ScratchBufferKey>,
    ) -> Result<u64> {
        let buffers = self
            .scratch_buffers
            .lock()
            .map_err(|_| InferError::Metal("Metal scratch cache poisoned".to_string()))?;
        Ok(requests
            .iter()
            .copied()
            .filter(|&key| !buffers.entries.contains_key(&buffers.resolved_key(key)))
            .map(ScratchBufferKey::bytes)
            .fold(0, u64::saturating_add))
    }

    pub(crate) fn scratch_buffer_stats(&self) -> Result<(usize, u64)> {
        let buffers = self
            .scratch_buffers
            .lock()
            .map_err(|_| InferError::Metal("Metal scratch cache poisoned".to_string()))?;
        Ok((buffers.entries.len(), buffers.total_bytes))
    }

    /// Number of times the scratch purge scope ran (tests).
    #[cfg(test)]
    pub(crate) fn scratch_releases_for_test(&self) -> usize {
        self.scratch_releases
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn scratch_buffer_scope(&self) -> impl Drop + '_ {
        ScratchBufferScope {
            executor: self,
            namespace: current_scratch_namespace(),
            engine: current_scratch_engine(),
        }
    }

    fn release_scratch_namespace(&self, namespace: u64, engine: u32) -> Result<()> {
        let cap_bytes = crate::runtime_flags::scratch_cap_bytes();
        let mut buffers = self
            .scratch_buffers
            .lock()
            .map_err(|_| InferError::Metal("Metal scratch cache poisoned".to_string()))?;
        #[cfg(test)]
        self.scratch_releases
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let before_entries = buffers.entries.len();
        let before_bytes = buffers.total_bytes;
        let mut volatile_entries = 0_usize;
        for (key, entry) in &mut buffers.entries {
            if key.namespace == namespace && key.engine == engine {
                // The scope ends after the full prefill/decode. Marking earlier
                // would expose to the purge a buffer still referenced by an
                // in-flight Metal command buffer.
                let _ = entry
                    .buffer
                    .set_purgeable_state(MTLPurgeableState::Volatile);
                volatile_entries = volatile_entries.saturating_add(1);
            }
        }

        let mut evicted_entries = 0_usize;
        let mut evicted_bytes = 0_u64;
        while buffers.total_bytes > cap_bytes {
            // Only this engine's entries: another one may be in the middle of
            // generating on its own. With a single engine, all of them are its own.
            let Some(lru_key) = buffers
                .entries
                .iter()
                .filter(|(key, _)| key.engine == engine)
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| *key)
            else {
                break;
            };
            let Some(entry) = buffers.entries.remove(&lru_key) else {
                break;
            };
            let bytes = entry.buffer.length();
            buffers.total_bytes = buffers.total_bytes.saturating_sub(bytes);
            evicted_entries = evicted_entries.saturating_add(1);
            evicted_bytes = evicted_bytes.saturating_add(bytes);
        }

        if crate::runtime_flags::trace_gpu_alloc_enabled() {
            stderrln!(
                "scratch_cache_trim namespace={namespace} cap_bytes={cap_bytes} \
                 before_entries={before_entries} before_bytes={before_bytes} \
                 volatile_entries={volatile_entries} evicted_entries={evicted_entries} \
                 evicted_bytes={evicted_bytes} after_entries={} after_bytes={}",
                buffers.entries.len(),
                buffers.total_bytes,
            );
        }
        Ok(())
    }

    pub(super) fn qmv_thread_group_size(&self, pipeline: &ComputePipelineState) -> NSUInteger {
        pipeline
            .thread_execution_width()
            .min(pipeline.max_total_threads_per_threadgroup())
            .max(1)
    }

    /// Returns the Metal device (to build the resident arena of the full-attn decode).
    pub(crate) fn device(&self) -> &Device {
        &self.device
    }
}

struct ScratchBufferScope<'a> {
    executor: &'a MetalExecutor,
    namespace: u64,
    engine: u32,
}

impl Drop for ScratchBufferScope<'_> {
    fn drop(&mut self) {
        if let Err(error) = self
            .executor
            .release_scratch_namespace(self.namespace, self.engine)
        {
            stderrln!(
                "scratch_cache_trim namespace={} error={error}",
                self.namespace
            );
        }
    }
}

fn trace_linear_attn_pair(label: &str, pair: &MetalLinearAttnResidentPairWeights) {
    let message = match pair {
        MetalLinearAttnResidentPairWeights::Concat(weight) => {
            format!(
                "linear-attn resident pair {label}: concat {}",
                describe_linear_weight_buffers(weight)
            )
        }
        MetalLinearAttnResidentPairWeights::Split { first, second } => {
            format!(
                "linear-attn resident pair {label}: split first={} second={}",
                describe_linear_weight_buffers(first),
                describe_linear_weight_buffers(second)
            )
        }
    };
    static SEEN: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    if let Ok(mut seen) = seen.lock() {
        if !seen.insert(message.clone()) {
            return;
        }
    }
    stderrln!("{message}");
}

fn trace_moe_shared_weights(weights: &MetalMoeSharedWeights) {
    let message = format!(
        "moe shared resident weights: router={} routed_gate={} routed_up={} routed_down={} \
         shared_gate={} shared_gate_proj={} shared_up_proj={} shared_down_proj={}",
        describe_linear_weight_buffers(&weights.router),
        describe_stacked_affine_buffers(&weights.stacked.gate),
        describe_stacked_affine_buffers(&weights.stacked.up),
        describe_stacked_affine_buffers(&weights.stacked.down),
        describe_linear_weight_buffers(&weights.shared_gate),
        describe_linear_weight_buffers(&weights.shared_gate_proj),
        describe_linear_weight_buffers(&weights.shared_up_proj),
        describe_linear_weight_buffers(&weights.shared_down_proj),
    );
    static SEEN: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    if let Ok(mut seen) = seen.lock() {
        if !seen.insert(message.clone()) {
            return;
        }
    }
    stderrln!("{message}");
}

fn describe_stacked_affine_buffers(weight: &StackedAffineBuffers) -> String {
    format!(
        "affine bits={} gs={} groups={} experts={} out={} in={}",
        weight.bits,
        weight.group_size,
        weight.groups,
        weight.experts,
        weight.out_dim,
        weight.in_dim
    )
}

fn describe_linear_weight_buffers(weight: &MetalLinearWeightBuffers) -> String {
    match weight {
        MetalLinearWeightBuffers::MicroScaled(weight) => format!(
            "{} {}x{}",
            weight.mode.name(),
            weight.out_dim,
            weight.in_dim
        ),
        MetalLinearWeightBuffers::DenseBf16 {
            out_dim, in_dim, ..
        } => format!("dense bf16 out={out_dim} in={in_dim}"),
        MetalLinearWeightBuffers::Dense {
            out_dim, in_dim, ..
        } => format!("dense out={out_dim} in={in_dim}"),
        MetalLinearWeightBuffers::AffineQuantized {
            out_dim,
            in_dim,
            group_size,
            bits,
            groups,
            ..
        } => {
            format!("affine bits={bits} gs={group_size} groups={groups} out={out_dim} in={in_dim}")
        }
    }
}

/// Converts an f32 slice to bf16 (`u16`) with round-to-nearest-even (RNE),
/// identical to mlx's high-mantissa truncation for scales/biases.
pub(super) fn f32_slice_to_bf16(data: &[f32]) -> Vec<u16> {
    data.iter()
        .map(|&v| {
            let bits = v.to_bits();
            // RNE: add 0x7fff plus the kept low bit before truncating.
            let rounding = 0x7fff + ((bits >> 16) & 1);
            (bits.wrapping_add(rounding) >> 16) as u16
        })
        .collect()
}

/// `u32` indices of the embedding gather, each checked against the vocabulary.
pub(crate) fn embedding_indices(
    embedding: &EmbeddingWeight,
    token_ids: &[usize],
) -> Result<Vec<u32>> {
    let vocab = embedding.shape().first().copied().unwrap_or(0);
    token_ids
        .iter()
        .map(|token| {
            if *token >= vocab {
                return Err(InferError::Dimension(format!(
                    "token id {token} hors vocab {vocab}"
                )));
            }
            u32::try_from(*token).map_err(|_| {
                InferError::Dimension(format!("token embedding hors plage u32: {token}"))
            })
        })
        .collect()
}
