//! Allocation, cache et résolution des buffers Metal.

use super::moe::MoeStackTraceContext;
use super::*;

impl MetalExecutor {
    /// Force la conservation des buffers dérivés nécessaires après libération CPU.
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
                        "embedding quantifié attendu rang 2, reçu {:?}",
                        weight.shape()
                    )));
                };
                let [packed_rows, packed_cols] = weight.packed_shape() else {
                    return Err(InferError::Dimension(format!(
                        "embedding packed_shape attendu rang 2, reçu {:?}",
                        weight.packed_shape()
                    )));
                };
                if *packed_rows != *vocab {
                    return Err(InferError::Dimension(format!(
                        "embedding packed_rows={packed_rows} incompatible avec vocab={vocab}"
                    )));
                }
                let groups = dim.checked_div(weight.group_size()).ok_or_else(|| {
                    InferError::Metal("group_size embedding quantifié nul".to_string())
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

    /// Encode le gather `[tokens, dim]` de `embedding` (mis à l'échelle, recast
    /// bf16 éventuel) et rend le buffer de sortie avec `dim`, sans commit.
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
                "embedding attendu rang 2, reçu {:?}",
                embedding.shape()
            )));
        };
        if embedding.shape().len() != 2 || token_ids.is_empty() {
            return Err(InferError::Dimension(format!(
                "embedding ou tokens invalides: shape={:?}, tokens={}",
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
                        eprintln!("linear-attn resident full concat: fallback ({error})");
                    }
                    None
                }
                Err(error) => return Err(error),
            }
        };
        // Le chemin complet précède tous les replis ; seul le kill-switch
        // rend z+beta+gate utile lorsqu'il a pu être construit.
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

    /// Alloue le stockage partagé définitif d'un payload de poids quantifié.
    pub(crate) fn weight_buffer_from_u32(&self, data: &[u32]) -> Result<metal::Buffer> {
        self.buffer_from_u32(data, "single_copy_weight_packed")
    }

    /// Alloue le stockage partagé définitif d'échelles U8 compactes.
    pub(crate) fn weight_buffer_from_u8(&self, data: &[u8]) -> Result<metal::Buffer> {
        self.buffer_from_slice(data, "single_copy_weight_scales")
    }

    /// Lit des octets bruts (échelles U8) dans leur stockage partagé définitif.
    pub(crate) fn weight_buffer_from_u8_file(
        &self,
        path: &std::path::Path,
        offset: u64,
        len_bytes: usize,
    ) -> Result<metal::Buffer> {
        self.weight_buffer_from_file(path, offset, len_bytes)
    }

    /// Alloue le stockage partagé définitif d'un payload bf16 natif.
    #[cfg(test)]
    pub(crate) fn weight_buffer_from_bf16_bytes(&self, data: &[u8]) -> Result<metal::Buffer> {
        if !data.len().is_multiple_of(std::mem::size_of::<u16>()) {
            return Err(InferError::Shape(format!(
                "payload bf16 single-copy de {} octets",
                data.len()
            )));
        }
        self.buffer_from_slice(data, "single_copy_weight_affine")
    }

    /// Lit un payload bf16 directement dans son stockage partagé définitif.
    pub(crate) fn weight_buffer_from_bf16_file(
        &self,
        path: &std::path::Path,
        offset: u64,
        len_bytes: usize,
    ) -> Result<metal::Buffer> {
        if !len_bytes.is_multiple_of(std::mem::size_of::<u16>()) {
            return Err(InferError::Shape(format!(
                "payload bf16 single-copy de {len_bytes} octets"
            )));
        }
        self.weight_buffer_from_file(path, offset, len_bytes)
    }

    /// Lit des codes `u32` little-endian directement dans leur stockage
    /// partagé définitif. Évite le `Vec<u8>` puis le `Vec<u32>` transitoires
    /// que l'allocateur système garde mappés (MALLOC_LARGE) après leur `free`.
    pub(crate) fn weight_buffer_from_u32_file(
        &self,
        path: &std::path::Path,
        offset: u64,
        len_bytes: usize,
    ) -> Result<metal::Buffer> {
        // NOTE: le fichier stocke des u32 little-endian ; la copie brute vaut
        // `u32::from_le_bytes` sur les cibles Metal, toutes little-endian.
        const _: () = assert!(cfg!(target_endian = "little"));
        if !len_bytes.is_multiple_of(std::mem::size_of::<u32>()) {
            return Err(InferError::Shape(format!(
                "payload u32 single-copy de {len_bytes} octets"
            )));
        }
        self.weight_buffer_from_file(path, offset, len_bytes)
    }

    /// Vue `(buffer, offset en octets)` sur un payload de poids de `element`
    /// octets par valeur.
    ///
    /// Avec [`crate::runtime_flags::mmap_weights_enabled`] et un offset
    /// fichier aligné sur 16 octets (exigence des kernels tuilés), le buffer
    /// enveloppe sans copie les pages du fichier : deux processus partagent
    /// alors le cache de fichiers. Sinon, copie dans un buffer neuf, offset 0.
    ///
    /// NOTE: le shard ne doit pas être réécrit ni tronqué tant qu'il est
    /// mappé : une page devenue hors fichier lève SIGBUS au premier accès, et
    /// une réécriture en place change les poids sous le modèle chargé.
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
                "payload single-copy de {len_bytes} octets pour des éléments de {element}"
            )));
        }
        if crate::runtime_flags::mmap_weights_enabled() && offset.is_multiple_of(16) {
            return self.weight_view_mmap(path, offset, len_bytes);
        }
        Ok((self.weight_buffer_from_file(path, offset, len_bytes)?, 0))
    }

    #[expect(
        unsafe_code,
        reason = "mmap lecture seule d'un shard enveloppé par newBufferWithBytesNoCopy"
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
            return Err(InferError::Shape("payload single-copy vide".to_string()));
        }
        let file = std::fs::File::open(path).map_err(io)?;
        crate::safetensor::check_file_range(&file, offset, len_bytes, "poids Metal")?;
        // SAFETY: sysconf sans effet de bord.
        let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
            .ok()
            .filter(|page| page.is_power_of_two())
            .ok_or_else(|| InferError::Metal("taille de page invalide".to_string()))?;
        let start = offset - offset % page;
        let delta = usize::try_from(offset - start)
            .map_err(|_| InferError::Shape("offset mmap trop grand".to_string()))?;
        let map_len = delta
            .checked_add(len_bytes)
            .and_then(|len| len.checked_next_multiple_of(page as usize))
            .ok_or_else(|| InferError::Shape("fenêtre mmap trop grande".to_string()))?;
        let file_offset = libc::off_t::try_from(start)
            .map_err(|_| InferError::Shape("offset mmap trop grand".to_string()))?;
        let map_len_ns = checked_nsuint(map_len, "weight_mmap")?;
        // SAFETY: fenêtre bornée par check_file_range (la dernière page
        // partielle est complétée de zéros), fd valide pendant l'appel ; le
        // mapping survit à la fermeture du fichier.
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
        // Metal copie le bloc et l'appelle à la libération du buffer : le
        // mapping vit exactement autant que le MTLBuffer et ses clones.
        let unmap = block::ConcreteBlock::new(|ptr: *const std::ffi::c_void, len: NSUInteger| {
            // SAFETY: (ptr, len) est le mapping créé ci-dessus, rendu une seule
            // fois par Metal quand plus aucun buffer ne le référence.
            unsafe { libc::munmap(ptr.cast_mut(), len as usize) };
        })
        .copy();
        let device = self.device.as_ptr().cast::<Object>();
        let options = MTLResourceOptions::StorageModeShared;
        let deallocator: *const block::Block<(*const std::ffi::c_void, NSUInteger), ()> = &*unmap;
        // SAFETY: device vivant ; arguments et retour exactement ceux de
        // `newBufferWithBytesNoCopy:length:options:deallocator:`. Le retour
        // brut est testé contre nil avant d'en faire un Buffer (non nul).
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
                // SAFETY: l'envoi a échoué, Metal ne détient pas le mapping.
                unsafe { libc::munmap(ptr, map_len) };
                return Err(error);
            }
        };
        if raw.is_null() {
            // SAFETY: Metal a refusé le pointeur et n'appellera pas le bloc.
            unsafe { libc::munmap(ptr, map_len) };
            return Err(InferError::Metal(format!(
                "newBufferWithBytesNoCopy refusé pour {}",
                path.display()
            )));
        }
        // SAFETY: `raw` est un MTLBuffer non nul retenu (+1) par `new…`.
        let buffer = unsafe { metal::Buffer::from_ptr(raw) };
        #[cfg(test)]
        super::flags::MMAP_WEIGHT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok((buffer, delta))
    }

    #[expect(
        unsafe_code,
        reason = "écriture initiale d'un MTLBuffer StorageModeShared depuis le fichier de poids"
    )]
    fn weight_buffer_from_file(
        &self,
        path: &std::path::Path,
        offset: u64,
        len_bytes: usize,
    ) -> Result<metal::Buffer> {
        use std::os::unix::fs::FileExt;

        if len_bytes == 0 {
            return Err(InferError::Shape("payload single-copy vide".to_string()));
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
        // SAFETY: buffer partagé neuf, initialisé par Metal, exclusivement
        // détenu ici et sans commande GPU ; SharedRows borne la vue u8 Pod.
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

    /// Convertit par blocs vers le stockage f32 final sans miroir CPU complet.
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
                "payload dense invalide pour {name}"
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

    /// Initialise exclusivement le stockage f32 final d'un poids ou d'une concat.
    #[expect(unsafe_code, reason = "initialisation exclusive du buffer f32 partagé")]
    pub(crate) fn weight_buffer_f32_with(
        &self,
        len: usize,
        fill: impl FnOnce(&mut [f32]) -> Result<()>,
    ) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Shape("poids f32 partagé vide".into()));
        }
        let buffer = checked_buffer(
            &self.device,
            byte_len::<f32>(len)?,
            MTLResourceOptions::StorageModeShared,
        )?;
        // SAFETY: buffer neuf partagé, sans alias ni accès GPU ; SharedRows
        // vérifie la taille et l'alignement f32 avant l'initialisation exclusive.
        unsafe {
            SharedRows::<f32>::with_mut_slice(&buffer, 0, len, fill)??;
        }
        Ok(buffer)
    }

    /// Alloue le stockage partagé définitif d'un poids affine (codes `u32`,
    /// scales et minimums bf16) et le fait remplir par `fill` en place, sans
    /// copie CPU intermédiaire. Metal rend des buffers neufs à zéro.
    #[expect(
        unsafe_code,
        reason = "écriture initiale de MTLBuffer StorageModeShared neufs"
    )]
    pub(crate) fn weight_buffers_affine_with(
        &self,
        packed_len: usize,
        affine_len: usize,
        fill: impl FnOnce(&mut [u32], &mut [u16], &mut [u16]) -> Result<()>,
    ) -> Result<(metal::Buffer, metal::Buffer, metal::Buffer)> {
        if packed_len == 0 || affine_len == 0 {
            return Err(InferError::Metal(
                "poids affine single-copy vide".to_string(),
            ));
        }
        let new = |bytes: usize| -> Result<metal::Buffer> {
            let buffer = self.device.new_buffer(
                checked_nsuint(bytes, "single_copy_weight_affine")?,
                MTLResourceOptions::StorageModeShared,
            );
            if buffer.contents().is_null() {
                return Err(InferError::Metal(
                    "MTLBuffer affine StorageModeShared sans pointeur CPU".to_string(),
                ));
            }
            Ok(buffer)
        };
        let packed = new(byte_len_usize::<u32>(packed_len)?)?;
        let scales = new(byte_len_usize::<u16>(affine_len)?)?;
        let biases = new(byte_len_usize::<u16>(affine_len)?)?;
        // SAFETY: trois buffers partagés neufs, initialisés par Metal et
        // distincts, sans accès GPU ni alias CPU. SharedRows vérifie les
        // tailles et alignements Pod ; les vues expirent avant le retour.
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

    /// Alloue le stockage bf16 partagé définitif depuis une source f32 générique.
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

    /// Renvoie un buffer Metal résident pour `data`, mémoïsé par adresse du
    /// pointeur (les poids/normes ont une adresse stable entre tokens → un seul
    /// upload). Exposé `pub(crate)` pour bufferiser les tenseurs de norme du
    /// decode résident (1c).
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

    /// Renvoie un buffer Metal résident bf16 (arrondi RNE depuis f32), mémoïsé par
    /// l'adresse du pointeur f32 source → un seul upload (au chargement, pas par token).
    ///
    /// Utilisé pour les scales/biases quantifiés : les kernels qmv/swiglu/gather/argmax
    /// les lisent en `bfloat` (accumulation `float` inchangée), divisant par deux leur
    /// trafic mémoire (≈ 8 % du trafic poids decode) et alignant les numériques sur mlx.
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

    /// Upload bf16 (arrondi RNE) non mémoïsé — pour les buffers concaténés
    /// (qkv_split, experts MoE empilés) construits à la volée.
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
            .map_err(|_| InferError::Metal(format!("cache buffer Metal empoisonné: {label}")))?;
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
            return Err(InferError::Metal(format!("buffer {label} vide")));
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
            return Err(InferError::Metal(format!("buffer {label} vide")));
        }
        self.scratch_buffer(len, MetalBufferElement::F32, label)
    }

    pub(super) fn new_u32_buffer(&self, len: usize, label: &'static str) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} vide")));
        }
        self.scratch_buffer(len, MetalBufferElement::U32, label)
    }

    pub(super) fn new_bf16_buffer(&self, len: usize, label: &'static str) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} vide")));
        }
        self.scratch_buffer(len, MetalBufferElement::Bf16, label)
    }

    pub(super) fn uncached_f32_buffer(
        &self,
        len: usize,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} vide")));
        }
        let buffer = checked_buffer(
            &self.device,
            byte_len::<f32>(len)?,
            MTLResourceOptions::StorageModeShared,
        )?;
        if crate::runtime_flags::trace_gpu_alloc_enabled() {
            eprintln!(
                "uncached_alloc label={label} len={len} element=f32 bytes={}",
                buffer.length()
            );
        }
        Ok(buffer)
    }

    /// Buffer bf16 frais NON mémoïsé (StorageModeShared, lisible CPU) : K/V
    /// d'un prefill stocké en bf16, cédé ensuite au cache CPU.
    pub(super) fn uncached_bf16_buffer(
        &self,
        len: usize,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} vide")));
        }
        let buffer = checked_buffer(
            &self.device,
            byte_len::<u16>(len)?,
            MTLResourceOptions::StorageModeShared,
        )?;
        if crate::runtime_flags::trace_gpu_alloc_enabled() {
            eprintln!(
                "uncached_alloc label={label} len={len} element=bf16 bytes={}",
                buffer.length()
            );
        }
        Ok(buffer)
    }

    /// Buffer u32 frais NON mémoïsé (StorageModeShared, lisible CPU) — pour les
    /// readbacks diagnostiques où la mémoïsation par label aliaserait les
    /// occurrences (indices d'experts par couche, stats light-batch).
    pub(super) fn uncached_u32_buffer(
        &self,
        len: usize,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if len == 0 {
            return Err(InferError::Metal(format!("buffer {label} vide")));
        }
        let buffer = checked_buffer(
            &self.device,
            byte_len::<u32>(len)?,
            MTLResourceOptions::StorageModeShared,
        )?;
        if crate::runtime_flags::trace_gpu_alloc_enabled() {
            eprintln!(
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
            return Err(InferError::Metal(format!("buffer {label} vide")));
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
            return Err(InferError::Metal(format!("buffer {label} vide")));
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
            return Err(InferError::Metal(format!("buffer {label} vide")));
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
        let namespace = current_scratch_namespace();
        let engine = current_scratch_engine();
        let mut buffers = self
            .scratch_buffers
            .lock()
            .map_err(|_| InferError::Metal(format!("cache scratch Metal empoisonné: {label}")))?;
        let key_for = |len| ScratchBufferKey {
            label,
            len,
            element,
            namespace,
            engine,
        };
        let len = scratch_len_for_rows(len, |rounded| {
            buffers.entries.contains_key(&key_for(rounded))
        });
        let key = key_for(len);
        let last_used = buffers.next_use();
        if let Some(entry) = buffers.entries.get_mut(&key) {
            entry.last_used = last_used;
            // Un cache miss fournit déjà un buffer au contenu indéfini : tous
            // les appelants scratch l'écrasent avant lecture. Un état précédent
            // `Empty` après pression mémoire respecte donc le même contrat.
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
            // Une ligne par allocation neuve (jamais par hit) : c'est ce qui
            // permet de ventiler l'empreinte d'un prefill long par buffer.
            eprintln!(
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

    pub(crate) fn scratch_buffer_stats(&self) -> Result<(usize, u64)> {
        let buffers = self
            .scratch_buffers
            .lock()
            .map_err(|_| InferError::Metal("cache scratch Metal empoisonné".to_string()))?;
        Ok((buffers.entries.len(), buffers.total_bytes))
    }

    /// Nombre de passages du scope de purge du scratch (tests).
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
            .map_err(|_| InferError::Metal("cache scratch Metal empoisonné".to_string()))?;
        #[cfg(test)]
        self.scratch_releases
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let before_entries = buffers.entries.len();
        let before_bytes = buffers.total_bytes;
        let mut volatile_entries = 0_usize;
        for (key, entry) in &mut buffers.entries {
            if key.namespace == namespace && key.engine == engine {
                // Le scope tombe après le prefill/decode complet. Marquer plus
                // tôt exposerait au purge un buffer encore référencé par une
                // command buffer Metal en vol.
                let _ = entry
                    .buffer
                    .set_purgeable_state(MTLPurgeableState::Volatile);
                volatile_entries = volatile_entries.saturating_add(1);
            }
        }

        let mut evicted_entries = 0_usize;
        let mut evicted_bytes = 0_u64;
        while buffers.total_bytes > cap_bytes {
            // Seulement les entrées de ce moteur : un autre peut être en pleine
            // génération sur les siennes. À un seul moteur, toutes sont à lui.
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
            eprintln!(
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

    /// Renvoie le device Metal (pour bâtir l'arène résidente du decode full-attn).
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
            eprintln!(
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
    eprintln!("{message}");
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
    eprintln!("{message}");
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

/// Convertit un slice f32 en bf16 (`u16`) par arrondi au plus proche pair (RNE),
/// identique à la troncature-haute de mantisse de mlx pour les scales/biases.
pub(super) fn f32_slice_to_bf16(data: &[f32]) -> Vec<u16> {
    data.iter()
        .map(|&v| {
            let bits = v.to_bits();
            // RNE : ajoute 0x7fff + bit de poids faible conservé avant de tronquer.
            let rounding = 0x7fff + ((bits >> 16) & 1);
            (bits.wrapping_add(rounding) >> 16) as u16
        })
        .collect()
}

/// Indices `u32` du gather d'embedding, chacun vérifié contre le vocabulaire.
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
