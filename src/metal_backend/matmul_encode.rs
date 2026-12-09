//! Encodage bas niveau des matmuls Metal.

use super::matmul_select::AffineMatmulKernel;
use super::*;

const MATMUL_ROW_TG_WIDTH: u64 = 256;

#[cfg(test)]
thread_local! {
    // Dispatches skinny encodés sur ce thread : les tests de précision vérifient
    // qu'ils comparent bien le kernel skinny et non deux replis qmv identiques.
    pub(super) static SKINNY_DISPATCHES: Cell<usize> = const { Cell::new(0) };
    // Dispatches qmv-T encodés sur ce thread : l'oracle strict vérifie qu'il
    // compare bien le qmv-T et non le qmv répliqué.
    pub(crate) static QMVT_DISPATCHES: Cell<usize> = const { Cell::new(0) };
}

#[expect(
    clippy::too_many_arguments,
    reason = "wrappers d'encodage Metal: buffers, dimensions et offsets restent explicites"
)]
impl MetalExecutor {
    pub(super) fn qmm_na_fused_tiled_available(&self, group_size: usize) -> bool {
        match group_size {
            FAST_QMV_GROUP_SIZE => self.na_gemm_coop_qb_tiled.is_some(),
            QMM_NA_GS128_GROUP_SIZE => self.na_gemm_coop_qb_tiled_gs128.is_some(),
            _ => false,
        }
    }

    pub(super) fn qmm_na_fused_tiled_u4_available(&self, group_size: usize) -> bool {
        group_size == FAST_QMV_GROUP_SIZE && self.na_gemm_coop_qb_tiled_u4.is_some()
    }

    pub(super) fn qmm_na_fused_tiled_u4_align64_available(&self, group_size: usize) -> bool {
        group_size == FAST_QMV_GROUP_SIZE && self.na_gemm_coop_qb_tiled_u4_align64.is_some()
    }

    pub(super) fn qmm_skinny_available(&self, bits: usize) -> bool {
        self.qmm_skinny_pipeline(bits).is_some()
    }

    /// u2 et u3 n'ont que la variante x2 (q exact en bf16, A hi+lo) : la portée
    /// bf16 du drafter DFlash et le choix x3 ne concernent que le u4.
    fn qmm_skinny_pipeline(&self, bits: usize) -> Option<&ComputePipelineState> {
        match (bits, qmm_skinny_kernel()) {
            (2, _) => self.na_gemm_skinny_u2_x2.as_ref(),
            (3, _) => self.na_gemm_skinny_u3_x2.as_ref(),
            (4, SkinnyKernel::Bf16) => self.na_gemm_skinny_u4.as_ref(),
            (4, SkinnyKernel::X3) => self.na_gemm_skinny_u4_x3.as_ref(),
            (4, SkinnyKernel::X2) => self.na_gemm_skinny_u4_x2.as_ref(),
            _ => None,
        }
    }

    /// Pipeline qmv-T `name`, créé à la première demande : seul le mode strict
    /// les utilise, le démarrage n'en paie aucun.
    pub(super) fn qmvt_pipeline(&self, name: &str) -> Result<ComputePipelineState> {
        let mut cache = self
            .qmvt_pipelines
            .lock()
            .map_err(|_| InferError::Metal(format!("cache pipelines qmv-T empoisonné: {name}")))?;
        if let Some(pipeline) = cache.get(name) {
            return Ok(pipeline.clone());
        }
        let pipeline = super::pipelines::pipeline(&self.library, &self.device, name)?;
        cache.insert(name.to_string(), pipeline.clone());
        Ok(pipeline)
    }

    /// qmv-T u4 gs64 exact du mode strict (voir [`can_use_qmvt_buffers`]).
    /// `in_dim` court (gate, up, qkv à 5120) : `xt`/`sum` préparés une fois en
    /// mémoire device puis lus par toutes les tuiles (variante la plus rapide à
    /// 5120, 0,251 ms contre 0,279 en threadgroup sur gate R = 9). `in_dim` long
    /// (down à 17408) : préparation par threadgroup, S = 8 (0,284 ms contre
    /// 0,386 en device). Sorties d'au moins 65536 (lm_head 248320×5120) :
    /// threadgroup S = 16 (3,9 ms contre 4,2 en device). R = 16 : device seule.
    pub(super) fn encode_affine_qmvt_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed: &BufferRef,
        packed_offset: NSUInteger,
        scales: &BufferRef,
        scales_offset: NSUInteger,
        biases: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        /// Au-delà, `xt` déborde du cache et la préparation par threadgroup gagne.
        const QMVT_DEVICE_MAX_IN_DIM: usize = 8192;
        /// À partir de cette largeur de sortie (lm_head), S = 16 et threadgroup.
        const QMVT_WIDE_OUT_DIM: usize = 65536;
        /// Au-delà, `xt` en mémoire threadgroup (R × 2176 octets) dépasse 32 Ko :
        /// variante device seule.
        const QMVT_TG_MAX_BATCH: usize = 15;
        let dims = [
            checked_u32(out_dim, "qmvt out_dim")?,
            checked_u32(in_dim, "qmvt in_dim")?,
            checked_u32(packed_cols, "qmvt packed_cols")?,
            checked_u32(groups, "qmvt groups")?,
        ];
        let set_weights = |encoder: &ComputeCommandEncoderRef| -> Result<()> {
            encoder.set_buffer(1, Some(packed), packed_offset);
            encoder.set_buffer(2, Some(scales), scales_offset);
            encoder.set_buffer(3, Some(biases), biases_offset);
            encoder.set_buffer(4, Some(output_buffer), 0);
            set_u32_bytes(encoder, 5, &dims, "qmvt_dims")
        };
        trace_dispatch_path("qmvt_u4_gs64_f32", batch, out_dim, in_dim);
        #[cfg(test)]
        QMVT_DISPATCHES.with(|count| count.set(count.get() + 1));
        if batch > QMVT_TG_MAX_BATCH
            || (in_dim <= QMVT_DEVICE_MAX_IN_DIM && out_dim < QMVT_WIDE_OUT_DIM)
        {
            let lanes = batch * in_dim / 16;
            let xt = self.scratch_buffer_with_options(
                batch * in_dim,
                MetalBufferElement::F32,
                "qmvt_xt",
                scratch_resource_options(),
            )?;
            let sums = self.scratch_buffer_with_options(
                lanes,
                MetalBufferElement::F32,
                "qmvt_sums",
                scratch_resource_options(),
            )?;
            let prep = self.qmvt_pipeline("affine_qmvt_prep_u4_gs64_f32")?;
            // NOTE: `SARAGOSSA_RUST_QMVT_PREP_REPEAT` (mesure seulement) rejoue la
            // préparation, idempotente : son surcoût chiffre prep + barrière.
            for _ in 0..super::flags::qmvt_prep_repeat() {
                encoder.set_compute_pipeline_state(&prep);
                encoder.set_buffer(0, Some(lhs_buffer), 0);
                encoder.set_buffer(1, Some(&xt), 0);
                encoder.set_buffer(2, Some(&sums), 0);
                set_u32_bytes(
                    encoder,
                    3,
                    &[
                        checked_u32(in_dim, "qmvt in_dim")?,
                        checked_u32(batch, "qmvt batch")?,
                    ],
                    "qmvt_prep_shape",
                )?;
                profile_dispatch();
                encoder.dispatch_thread_groups(
                    MTLSize::new(
                        checked_nsuint(lanes.div_ceil(256), "qmvt prep groups")?,
                        1,
                        1,
                    ),
                    MTLSize::new(256, 1, 1),
                );
                post_dispatch_barrier(encoder);
            }
            let main = self.qmvt_pipeline(&format!("affine_qmvt_dev_u4_gs64_f32_r{batch}"))?;
            encoder.set_compute_pipeline_state(&main);
            encoder.set_buffer(0, Some(&xt), 0);
            set_weights(encoder)?;
            encoder.set_buffer(6, Some(&sums), 0);
            profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(1, checked_nsuint(out_dim / 4, "qmvt out tiles")?, 1),
                MTLSize::new(64, 1, 1),
            );
            // Barrière complète : le prep du matmul suivant réécrit `xt`.
            post_dispatch_barrier(encoder);
            return Ok(());
        }
        let simdgroups = if out_dim >= QMVT_WIDE_OUT_DIM { 16 } else { 8 };
        let main = self.qmvt_pipeline(&format!(
            "affine_qmvt_tg_u4_gs64_f32_r{batch}_s{simdgroups}"
        ))?;
        encoder.set_compute_pipeline_state(&main);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        set_weights(encoder)?;
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                1,
                checked_nsuint(out_dim / (2 * simdgroups), "qmvt out tiles")?,
                1,
            ),
            MTLSize::new(checked_nsuint(32 * simdgroups, "qmvt threads")?, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmm_skinny_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed: &BufferRef,
        packed_offset: NSUInteger,
        scales: &BufferRef,
        scales_offset: NSUInteger,
        biases: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(out_dim, "qmm skinny out_dim")?,
            checked_u32(in_dim, "qmm skinny in_dim")?,
            checked_u32(packed_cols, "qmm skinny packed_cols")?,
            checked_u32(groups, "qmm skinny groups")?,
        ];
        let batch_u32 = [checked_u32(batch, "qmm skinny batch")?];
        // Le sélecteur garantit K % 512 == 0 : packed_cols = K·bits/32 est exact.
        let bits = packed_cols * 32 / in_dim.max(1);
        let pso = self
            .qmm_skinny_pipeline(bits)
            .ok_or_else(|| InferError::Config("qmm skinny NA indisponible".into()))?;
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed), packed_offset);
        encoder.set_buffer(2, Some(scales), scales_offset);
        encoder.set_buffer(3, Some(biases), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(encoder, 5, &dims, "qmm_skinny_dims")?;
        set_u32_bytes(encoder, 6, &batch_u32, "qmm_skinny_batch")?;
        let (profile_name, kernel_name) = match bits {
            2 => ("qmm_skinny_u2_gs64", "qmm_skinny_u2_gs64_f32"),
            3 => ("qmm_skinny_u3_gs64", "qmm_skinny_u3_gs64_f32"),
            _ => ("qmm_skinny_u4_gs64", "qmm_skinny_u4_gs64_f32"),
        };
        profile_dispatch_shape(DispatchProfileShape::matmul(
            profile_name,
            batch,
            in_dim,
            out_dim,
            FAST_QMV_GROUP_SIZE,
            bits,
        ));
        trace_dispatch_path(kernel_name, batch, out_dim, in_dim);
        #[cfg(test)]
        SKINNY_DISPATCHES.with(|count| count.set(count.get() + 1));
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(out_dim / 32, "qmm skinny out tiles")?,
                checked_nsuint(batch.div_ceil(16), "qmm skinny row tiles")?,
                1,
            ),
            MTLSize::new(128, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "kernel NA fused-tiled: buffers, dimensions et group_size explicites"
    )]
    pub(super) fn encode_affine_qmm_na_fused_tiled_u8_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        group_size: usize,
    ) -> Result<()> {
        if !out_dim.is_multiple_of(64) {
            return Err(InferError::Dimension(format!(
                "qmm na fused-tiled attend out_dim%64=0, reçu batch={batch} out_dim={out_dim}"
            )));
        }
        let (pso, label, profile_label) = match group_size {
            FAST_QMV_GROUP_SIZE => (
                self.na_gemm_coop_qb_tiled.as_ref(),
                "gemm_nax_coop_qb_tiled",
                "qmm_na_fused_tiled_u8_gs64",
            ),
            QMM_NA_GS128_GROUP_SIZE => (
                self.na_gemm_coop_qb_tiled_gs128.as_ref(),
                "gemm_nax_coop_qb_tiled_gs128",
                "qmm_na_fused_tiled_u8_gs128",
            ),
            other => {
                return Err(InferError::Dimension(format!(
                    "qmm na fused-tiled group_size non supporté {other}"
                )));
            }
        };
        let pso = pso.ok_or_else(|| InferError::Config(format!("{label}: NA indisponible")))?;
        let lhs_len = checked_len(batch, in_dim, "qmm na fused-tiled lhs")?;
        let lhs_bf16 = self.private_bf16_buffer(lhs_len, "qmm_na_fused_tiled_lhs_bf16")?;
        self.encode_f32_to_bf16(encoder, lhs_buffer, &lhs_bf16, lhs_len)?;
        // `uint3` occupe 16 octets en MSL : la validation Metal refuse 12.
        let mnk = [
            checked_u32(batch, "qmm na fused-tiled batch")?,
            checked_u32(out_dim, "qmm na fused-tiled out_dim")?,
            checked_u32(in_dim, "qmm na fused-tiled in_dim")?,
            0,
        ];
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(&lhs_bf16), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        encoder.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        profile_dispatch_shape(DispatchProfileShape::matmul(
            profile_label,
            batch,
            in_dim,
            out_dim,
            group_size,
            8,
        ));
        trace_dispatch_path(label, batch, out_dim, in_dim);
        profile_dispatch();
        let width = pso.thread_execution_width().max(1);
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(64), "qmm na fused-tiled batch tiles")?,
                checked_nsuint(out_dim / 64, "qmm na fused-tiled out tiles")?,
                1,
            ),
            MTLSize::new(width * 4, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmm_na_fused_tiled_u4_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<()> {
        // Sous le plancher par défaut (formes que seuls flint, les Qwen MoE et
        // les poids k/v d'un Qwen dense ouvrent), le bf16×3/×4 lit le lhs f32 directement : pas
        // de conversion bf16 préalable.
        if in_dim.min(out_dim) < QMM_NA_U4_DEFAULT_MIN_DIM {
            if !out_dim.is_multiple_of(64) {
                return Err(InferError::Dimension(format!(
                    "qmm na tiled u4 x3 attend out_dim%64=0, reçu out_dim={out_dim}"
                )));
            }
            let (pso, name) = if self.qmm_na_u4_x4 {
                (
                    self.na_gemm_coop_qb_tiled_u4_x4.as_ref(),
                    "gemm_nax_coop_qb_tiled_u4_x4",
                )
            } else {
                (
                    self.na_gemm_coop_qb_tiled_u4_x3.as_ref(),
                    "gemm_nax_coop_qb_tiled_u4_x3",
                )
            };
            let pso = pso.ok_or_else(|| InferError::Config(format!("{name}: NA indisponible")))?;
            #[cfg(test)]
            super::flags::count_qmm_na_u4_x3_dispatch();
            return self.dispatch_affine_qmm_na_fused_tiled_u4(
                encoder,
                pso,
                lhs_buffer,
                packed_buffer,
                packed_offset,
                scales_buffer,
                scales_offset,
                biases_buffer,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                "gemm_nax_coop_qb_tiled_u4_x3",
                "qmm_na_fused_tiled_u4_x3_gs64",
                4,
            );
        }
        self.encode_affine_qmm_na_fused_tiled_u4_pipeline(
            encoder,
            lhs_buffer,
            packed_buffer,
            packed_offset,
            scales_buffer,
            scales_offset,
            biases_buffer,
            biases_offset,
            output_buffer,
            batch,
            in_dim,
            out_dim,
            self.na_gemm_coop_qb_tiled_u4.as_ref(),
            "gemm_nax_coop_qb_tiled_u4",
            "qmm_na_fused_tiled_u4_gs64",
            4,
        )
    }

    /// Pipeline du GEMM tuilé u3/u5/u6, `None` hors de ces largeurs ou sans NA.
    pub(super) fn qmm_na_fused_tiled_ub_pipeline(
        &self,
        bits: usize,
    ) -> Option<(&ComputePipelineState, &'static str, &'static str)> {
        let (pso, label, profile_label) = match bits {
            3 => (
                &self.na_gemm_coop_qb_tiled_u3,
                "gemm_nax_coop_qb_tiled_u3",
                "qmm_na_fused_tiled_u3_gs64",
            ),
            5 => (
                &self.na_gemm_coop_qb_tiled_u5,
                "gemm_nax_coop_qb_tiled_u5",
                "qmm_na_fused_tiled_u5_gs64",
            ),
            6 => (
                &self.na_gemm_coop_qb_tiled_u6,
                "gemm_nax_coop_qb_tiled_u6",
                "qmm_na_fused_tiled_u6_gs64",
            ),
            _ => return None,
        };
        pso.as_ref().map(|pso| (pso, label, profile_label))
    }

    pub(super) fn encode_affine_qmm_na_fused_tiled_ub_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        bits: usize,
    ) -> Result<()> {
        let (pso, label, profile_label) = self
            .qmm_na_fused_tiled_ub_pipeline(bits)
            .ok_or_else(|| InferError::Config(format!("GEMM tuilé u{bits} : NA indisponible")))?;
        self.encode_affine_qmm_na_fused_tiled_u4_pipeline(
            encoder,
            lhs_buffer,
            packed_buffer,
            packed_offset,
            scales_buffer,
            scales_offset,
            biases_buffer,
            biases_offset,
            output_buffer,
            batch,
            in_dim,
            out_dim,
            Some(pso),
            label,
            profile_label,
            bits,
        )
    }

    pub(super) fn encode_affine_qmm_na_fused_tiled_u4_align64_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<()> {
        self.encode_affine_qmm_na_fused_tiled_u4_pipeline(
            encoder,
            lhs_buffer,
            packed_buffer,
            packed_offset,
            scales_buffer,
            scales_offset,
            biases_buffer,
            biases_offset,
            output_buffer,
            batch,
            in_dim,
            out_dim,
            self.na_gemm_coop_qb_tiled_u4_align64.as_ref(),
            "gemm_nax_coop_qb_tiled_u4_align64",
            "qmm_na_fused_tiled_u4_align64_gs64",
            4,
        )
    }

    /// Vrai quand gate, up et down sont des poids u4 gs64 éligibles au GEMM
    /// tuilé NA (même prédicat que la sélection résidente) et que le kernel
    /// fusionné gate+up+SwiGLU est disponible et activé. Les formes sous le
    /// plancher par défaut en sont exclues : le kernel fusionné arrondit A et H
    /// en bf16, et ces formes passent par le bf16×3 non fusionné.
    pub(crate) fn fused_dense_mlp_supported(
        &self,
        batch: usize,
        in_dim: usize,
        gate: &MetalLinearWeightBuffers,
        up: &MetalLinearWeightBuffers,
        down: &MetalLinearWeightBuffers,
        inter_dim: usize,
    ) -> bool {
        if let (
            MetalLinearWeightBuffers::MicroScaled(g),
            MetalLinearWeightBuffers::MicroScaled(u),
            MetalLinearWeightBuffers::MicroScaled(d),
        ) = (gate, up, down)
        {
            return Self::fused_micro_mlp_supported(batch, in_dim, inter_dim, [g, u, d]);
        }
        if let (
            MetalLinearWeightBuffers::DenseBf16 {
                out_dim: gate_out,
                in_dim: gate_in,
                ..
            },
            MetalLinearWeightBuffers::DenseBf16 {
                out_dim: up_out,
                in_dim: up_in,
                ..
            },
            MetalLinearWeightBuffers::DenseBf16 {
                out_dim: down_out,
                in_dim: down_in,
                ..
            },
        ) = (gate, up, down)
        {
            // Mêmes GEMM X1 que les passes séparées : l'égalité au bit en dépend.
            return crate::runtime_flags::dense_bf16_fused_mlp_enabled()
                && self.na_gemm_bf16_nt_gate_up_swiglu.is_some()
                && self.na_gemm_bf16_nt_bn128.is_some()
                && (*gate_out, *gate_in) == (inter_dim, in_dim)
                && (*up_out, *up_in) == (inter_dim, in_dim)
                && (*down_out, *down_in) == (in_dim, inter_dim)
                && super::matmul::uses_dense_bf16_gemm_x1(batch, in_dim, inter_dim)
                && super::matmul::uses_dense_bf16_gemm_x1(batch, inter_dim, in_dim);
        }
        // Les vues décalées (poids mmap, sous-vues) passent si leurs offsets
        // respectent l'alignement des kernels tuilés ; les trois dispatches
        // lient chacun leurs offsets.
        let u4_gs64 = |weight: &MetalLinearWeightBuffers, expect_in: usize, expect_out: usize| {
            matches!(
                weight,
                MetalLinearWeightBuffers::AffineQuantized {
                    out_dim,
                    in_dim: weight_in,
                    group_size,
                    bits,
                    packed_offset,
                    scales_offset,
                    biases_offset,
                    ..
                } if *out_dim == expect_out
                    && *weight_in == expect_in
                    && *group_size == FAST_QMV_GROUP_SIZE
                    && *bits == FAST_QMV_BITS
                    && AffineMatmulKernel::QmmNaFusedTiledU4.supports_offsets(
                        *packed_offset,
                        *scales_offset,
                        *biases_offset,
                    )
            )
        };
        super::flags::prefill_fused_mlp_enabled()
            && in_dim.min(inter_dim) >= QMM_NA_U4_DEFAULT_MIN_DIM
            && self.na_gemm_coop_qb_tiled_u4_gate_up_swiglu.is_some()
            && self.qmm_na_fused_tiled_u4_available(FAST_QMV_GROUP_SIZE)
            && u4_gs64(gate, in_dim, inter_dim)
            && u4_gs64(up, in_dim, inter_dim)
            && u4_gs64(down, inter_dim, in_dim)
            && can_use_qmm_na_fused_tiled_u4_buffers(
                batch,
                in_dim,
                inter_dim,
                FAST_QMV_GROUP_SIZE,
                FAST_QMV_BITS,
                self.qmm_na_u4_min_dim(),
            )
            && can_use_qmm_na_fused_tiled_u4_buffers(
                batch,
                inter_dim,
                in_dim,
                FAST_QMV_GROUP_SIZE,
                FAST_QMV_BITS,
                self.qmm_na_u4_min_dim(),
            )
    }

    /// MLP dense fusionné : `out = down(swiglu(gate(x), up(x)))` en deux
    /// dispatchs NA, H en bf16 privé sans sortie f32 intermédiaire. L'appelant
    /// décide via [`Self::fused_dense_mlp_supported`] ; le prefill résident le
    /// fait à l'allocation du scratch, qui n'a alors pas de buffers gate/up/hidden.
    pub(crate) fn encode_fused_dense_mlp(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        gate: &MetalLinearWeightBuffers,
        up: &MetalLinearWeightBuffers,
        down: &MetalLinearWeightBuffers,
        inter_dim: usize,
        output_buffer: &BufferRef,
    ) -> Result<()> {
        type Quant<'a> = (&'a Buffer, u64, &'a Buffer, u64, &'a Buffer, u64);
        fn quant<'a>(weight: &'a MetalLinearWeightBuffers, name: &str) -> Result<Quant<'a>> {
            match weight {
                MetalLinearWeightBuffers::AffineQuantized {
                    packed,
                    packed_offset,
                    scales,
                    scales_offset,
                    biases,
                    biases_offset,
                    ..
                } => Ok((
                    packed,
                    *packed_offset,
                    scales,
                    *scales_offset,
                    biases,
                    *biases_offset,
                )),
                MetalLinearWeightBuffers::MicroScaled(_)
                | MetalLinearWeightBuffers::Dense { .. }
                | MetalLinearWeightBuffers::DenseBf16 { .. } => Err(InferError::Config(format!(
                    "MLP fusionné : {name} n'est pas quantifié"
                ))),
            }
        }
        if let (
            MetalLinearWeightBuffers::MicroScaled(g),
            MetalLinearWeightBuffers::MicroScaled(u),
            MetalLinearWeightBuffers::MicroScaled(d),
        ) = (gate, up, down)
        {
            if !Self::fused_micro_mlp_supported(batch, in_dim, inter_dim, [g, u, d]) {
                return Err(InferError::Config(
                    "MLP micro fusionné : poids ou dimensions hors prédicat".into(),
                ));
            }
            let lhs_bf16 = self.private_bf16_buffer(
                checked_len(batch, in_dim, "MLP micro lhs")?,
                "fused_mlp_lhs_bf16",
            )?;
            let hidden_bf16 = self.private_bf16_buffer(
                checked_len(batch, inter_dim, "MLP micro hidden")?,
                "fused_mlp_hidden_bf16",
            )?;
            self.encode_f32_to_bf16(encoder, lhs_buffer, &lhs_bf16, batch * in_dim)?;
            self.encode_micro_gate_up_swiglu(
                encoder,
                &lhs_bf16,
                g,
                u,
                &hidden_bf16,
                batch,
                in_dim,
            )?;
            self.encode_micro_gemm_bf16(encoder, &hidden_bf16, output_buffer, batch, inter_dim, d)?;
            return Ok(());
        }
        if let (
            MetalLinearWeightBuffers::DenseBf16 { rhs: g, .. },
            MetalLinearWeightBuffers::DenseBf16 { rhs: u, .. },
            MetalLinearWeightBuffers::DenseBf16 { rhs: d, .. },
        ) = (gate, up, down)
        {
            return self.encode_fused_dense_bf16_mlp(
                encoder,
                lhs_buffer,
                batch,
                in_dim,
                [gate, up, down],
                [g, u, d],
                inter_dim,
                output_buffer,
            );
        }
        let (gp, gpo, gs, gso, gb, gbo) = quant(gate, "gate_proj")?;
        let (up_p, upo, us, uso, ub, ubo) = quant(up, "up_proj")?;
        let (dp, dpo, ds, dso, db, dbo) = quant(down, "down_proj")?;
        // Le prédicat de décision est réévalué par l'encodeur lui-même, avant tout
        // dispatch : une grille tronquée (dimension non multiple de 64), un poids
        // poolé (offset non nul) ou un u8/gs32 lu comme du u4 gs64 donnerait un
        // résultat faux sans erreur. Mêmes arguments qu'à l'allocation du scratch.
        if !self.fused_dense_mlp_supported(batch, in_dim, gate, up, down, inter_dim) {
            return Err(InferError::Config(
                "MLP fusionné : poids ou dimensions hors du prédicat fused_dense_mlp_supported"
                    .into(),
            ));
        }
        let pso = self
            .na_gemm_coop_qb_tiled_u4_gate_up_swiglu
            .as_ref()
            .ok_or_else(|| InferError::Config("MLP fusionné : kernel NA indisponible".into()))?;
        let down_pso = self
            .na_gemm_coop_qb_tiled_u4
            .as_ref()
            .ok_or_else(|| InferError::Config("MLP fusionné : GEMM NA indisponible".into()))?;
        let lhs_len = checked_len(batch, in_dim, "MLP fusionné lhs")?;
        let hidden_len = checked_len(batch, inter_dim, "MLP fusionné hidden")?;
        let lhs_bf16 = self.private_bf16_buffer(lhs_len, "fused_mlp_lhs_bf16")?;
        let hidden_bf16 = self.private_bf16_buffer(hidden_len, "fused_mlp_hidden_bf16")?;
        self.encode_f32_to_bf16(encoder, lhs_buffer, &lhs_bf16, lhs_len)?;
        let mnk = [
            checked_u32(batch, "MLP fusionné batch")?,
            checked_u32(inter_dim, "MLP fusionné inter_dim")?,
            checked_u32(in_dim, "MLP fusionné in_dim")?,
            0,
        ];
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(&lhs_bf16), 0);
        encoder.set_buffer(1, Some(gp), gpo);
        encoder.set_buffer(2, Some(gs), gso);
        encoder.set_buffer(3, Some(gb), gbo);
        encoder.set_buffer(4, Some(up_p), upo);
        encoder.set_buffer(5, Some(us), uso);
        encoder.set_buffer(6, Some(ub), ubo);
        encoder.set_buffer(7, Some(&hidden_bf16), 0);
        encoder.set_bytes(8, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        profile_dispatch_shape(DispatchProfileShape::matmul(
            "qmm_na_fused_tiled_u4_gate_up_swiglu_gs64",
            batch,
            in_dim,
            inter_dim,
            FAST_QMV_GROUP_SIZE,
            4,
        ));
        trace_dispatch_path(
            "gemm_nax_coop_qb_tiled_u4_gate_up_swiglu",
            batch,
            inter_dim,
            in_dim,
        );
        profile_dispatch();
        let width = pso.thread_execution_width().max(1);
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(64), "MLP fusionné batch tiles")?,
                checked_nsuint(inter_dim / 64, "MLP fusionné inter tiles")?,
                1,
            ),
            MTLSize::new(width * 4, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, &hidden_bf16);
        self.dispatch_affine_qmm_na_fused_tiled_u4(
            encoder,
            down_pso,
            &hidden_bf16,
            dp,
            dpo,
            ds,
            dso,
            db,
            dbo,
            output_buffer,
            batch,
            inter_dim,
            in_dim,
            "gemm_nax_coop_qb_tiled_u4",
            "qmm_na_fused_tiled_u4_gs64",
            4,
        )
    }

    /// MLP bf16 dense fusionné : x arrondi une fois en bf16, gate+up+SwiGLU en
    /// un dispatch vers H bf16, puis le down X1 sur H. Mêmes arrondis que les
    /// passes X1 séparées, à `f32_to_bf16(swiglu_f32(g, u))` près, égal au bit.
    fn encode_fused_dense_bf16_mlp(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        [gate, up, down]: [&MetalLinearWeightBuffers; 3],
        [g, u, d]: [&Buffer; 3],
        inter_dim: usize,
        output_buffer: &BufferRef,
    ) -> Result<()> {
        if !self.fused_dense_mlp_supported(batch, in_dim, gate, up, down, inter_dim) {
            return Err(InferError::Config(
                "MLP bf16 fusionné : poids ou dimensions hors prédicat".into(),
            ));
        }
        let (Some(pso), Some(down_pso)) = (
            self.na_gemm_bf16_nt_gate_up_swiglu.as_ref(),
            self.na_gemm_bf16_nt_bn128.as_ref(),
        ) else {
            return Err(InferError::Config(
                "MLP bf16 fusionné : kernel NA indisponible".into(),
            ));
        };
        let lhs_len = checked_len(batch, in_dim, "MLP bf16 fusionné lhs")?;
        let hidden_len = checked_len(batch, inter_dim, "MLP bf16 fusionné hidden")?;
        let lhs_bf16 = self.private_bf16_buffer(lhs_len, "fused_mlp_lhs_bf16")?;
        let hidden_bf16 = self.private_bf16_buffer(hidden_len, "fused_mlp_hidden_bf16")?;
        self.encode_f32_to_bf16(encoder, lhs_buffer, &lhs_bf16, lhs_len)?;
        let mnk = [
            checked_u32(batch, "MLP bf16 fusionné batch")?,
            checked_u32(inter_dim, "MLP bf16 fusionné inter_dim")?,
            checked_u32(in_dim, "MLP bf16 fusionné in_dim")?,
            0,
        ];
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(&lhs_bf16), 0);
        encoder.set_buffer(1, Some(g), 0);
        encoder.set_buffer(2, Some(u), 0);
        encoder.set_buffer(3, Some(&hidden_bf16), 0);
        encoder.set_bytes(4, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        trace_dispatch_path("gemm_nax_bf16_nt_gate_up_swiglu", batch, inter_dim, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(inter_dim / 128, "MLP bf16 fusionné inter tiles")?,
                checked_nsuint(batch.div_ceil(64), "MLP bf16 fusionné batch tiles")?,
                1,
            ),
            MTLSize::new(pso.thread_execution_width().max(1) * 8, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, &hidden_bf16);
        self.dispatch_dense_bf16_gemm_x1(
            encoder,
            down_pso,
            &hidden_bf16,
            d,
            output_buffer,
            batch,
            in_dim,
            inter_dim,
        )
    }

    fn encode_affine_qmm_na_fused_tiled_u4_pipeline(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        pipeline: Option<&ComputePipelineState>,
        label: &'static str,
        profile_label: &'static str,
        bits: usize,
    ) -> Result<()> {
        if !out_dim.is_multiple_of(64) {
            return Err(InferError::Dimension(format!(
                "qmm na fused-tiled u4 attend out_dim%64=0, reçu batch={batch} out_dim={out_dim}"
            )));
        }
        let pso =
            pipeline.ok_or_else(|| InferError::Config(format!("{label}: NA indisponible")))?;
        let lhs_len = checked_len(batch, in_dim, "qmm na fused-tiled u4 lhs")?;
        let lhs_bf16 = self.private_bf16_buffer(lhs_len, "qmm_na_fused_tiled_u4_lhs_bf16")?;
        self.encode_f32_to_bf16(encoder, lhs_buffer, &lhs_bf16, lhs_len)?;
        self.dispatch_affine_qmm_na_fused_tiled_u4(
            encoder,
            pso,
            &lhs_bf16,
            packed_buffer,
            packed_offset,
            scales_buffer,
            scales_offset,
            biases_buffer,
            biases_offset,
            output_buffer,
            batch,
            in_dim,
            out_dim,
            label,
            profile_label,
            bits,
        )
    }

    /// Dispatch du GEMM tuilé u4 : lhs bf16, ou f32 pour la variante x3.
    pub(super) fn dispatch_affine_qmm_na_fused_tiled_u4(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pso: &ComputePipelineState,
        lhs_bf16: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        label: &'static str,
        profile_label: &'static str,
        bits: usize,
    ) -> Result<()> {
        let mnk = [
            checked_u32(batch, "qmm na fused-tiled u4 batch")?,
            checked_u32(out_dim, "qmm na fused-tiled u4 out_dim")?,
            checked_u32(in_dim, "qmm na fused-tiled u4 in_dim")?,
            0,
        ];
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(lhs_bf16), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        encoder.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        profile_dispatch_shape(DispatchProfileShape::matmul(
            profile_label,
            batch,
            in_dim,
            out_dim,
            FAST_QMV_GROUP_SIZE,
            bits,
        ));
        trace_dispatch_path(label, batch, out_dim, in_dim);
        profile_dispatch();
        let width = pso.thread_execution_width().max(1);
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(64), "qmm na fused-tiled u4 batch tiles")?,
                checked_nsuint(out_dim / 64, "qmm na fused-tiled u4 out tiles")?,
                1,
            ),
            MTLSize::new(width * 4, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "kernel NA quantifié: buffers, dimensions et group_size explicites"
    )]
    pub(super) fn encode_affine_qmm_na_qb_u8_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        group_size: usize,
    ) -> Result<()> {
        if !out_dim.is_multiple_of(32) {
            return Err(InferError::Dimension(format!(
                "qmm na qb attend out_dim%32=0, reçu batch={batch} out_dim={out_dim}"
            )));
        }
        let (pso, label) = match group_size {
            FAST_QMV_GROUP_SIZE => (self.na_gemm_coop_qb.as_ref(), "gemm_nax_coop_qb"),
            QMM_NA_GS128_GROUP_SIZE => (
                self.na_gemm_coop_qb_gs128.as_ref(),
                "gemm_nax_coop_qb_gs128",
            ),
            other => {
                return Err(InferError::Dimension(format!(
                    "qmm na qb group_size non supporté {other}"
                )));
            }
        };
        let pso = pso.ok_or_else(|| InferError::Config(format!("{label}: NA indisponible")))?;
        let lhs_len = checked_len(batch, in_dim, "qmm na qb lhs")?;
        let lhs_bf16 = self.private_bf16_buffer(lhs_len, "qmm_na_qb_lhs_bf16")?;
        self.encode_f32_to_bf16(encoder, lhs_buffer, &lhs_bf16, lhs_len)?;
        let mnk = [
            checked_u32(batch, "qmm na qb batch")?,
            checked_u32(out_dim, "qmm na qb out_dim")?,
            checked_u32(in_dim, "qmm na qb in_dim")?,
            0,
        ];
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(&lhs_bf16), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        encoder.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        profile_dispatch_shape(DispatchProfileShape::matmul(
            if group_size == QMM_NA_GS128_GROUP_SIZE {
                "qmm_na_qb_u8_gs128"
            } else {
                "qmm_na_qb_u8_gs64"
            },
            batch,
            in_dim,
            out_dim,
            group_size,
            8,
        ));
        trace_dispatch_path(label, batch, out_dim, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(16), "qmm na qb batch tiles")?,
                checked_nsuint(out_dim / 32, "qmm na qb out tiles")?,
                1,
            ),
            MTLSize::new(32, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmv_one_u8_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            1,
            checked_u32(in_dim, "qmv one u8 in_dim")?,
            checked_u32(packed_cols, "qmv one u8 packed_cols")?,
            checked_u32(groups, "qmv one u8 groups")?,
        ];
        encoder.set_compute_pipeline_state(&self.affine_qmv_one_fast_u8_gs64_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(encoder, 5, &dims, "qmv_one_u8_dims")?;
        profile_dispatch_shape(DispatchProfileShape::matmul(
            "affine_qmv_one_u8_gs64",
            batch,
            in_dim,
            1,
            FAST_QMV_GROUP_SIZE,
            8,
        ));
        trace_dispatch_path("affine_qmv_one_fast_u8_gs64_f32", batch, 1, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(batch, "qmv one u8 batch")?, 1, 1),
            MTLSize::new(32, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmv_u2_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(out_dim, "qmv u2 out_dim")?,
            checked_u32(in_dim, "qmv u2 in_dim")?,
            checked_u32(packed_cols, "qmv u2 packed_cols")?,
            checked_u32(groups, "qmv u2 groups")?,
        ];
        encoder.set_compute_pipeline_state(&self.affine_qmv_fast_aligned_u2_gs64_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(encoder, 5, &dims, "qmv_u2_dims")?;
        profile_dispatch_shape(DispatchProfileShape::matmul(
            "affine_qmv_u2_aligned_gs64",
            batch,
            in_dim,
            out_dim,
            FAST_QMV_GROUP_SIZE,
            FAST_QMV_U2_BITS,
        ));
        trace_dispatch_path(
            "affine_qmv_fast_aligned_u2_gs64_f32",
            batch,
            out_dim,
            in_dim,
        );
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch, "qmv u2 batch")?,
                checked_nsuint(out_dim / 8, "qmv u2 out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    /// qmv u3/u5/u6 gs64 aligné en R lignes (`affine_qmv_fast_rows_u*_gs64_f32_r*`) :
    /// les poids d'un pas sont lus une fois pour R lignes au lieu d'une fois par
    /// ligne (qmv répliqué), chaque ligne gardant les bits du qmv mono. Sert la
    /// vérification spéculative à M petit et les replis qmv à M quelconque.
    pub(super) fn encode_affine_qmv_rows_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        bits: usize,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        dims: &[u32; 4],
    ) -> Result<()> {
        let rows = if batch <= 4 { 4 } else { 8 };
        let name = match (bits, rows) {
            (3, 4) => "affine_qmv_fast_rows_u3_gs64_f32_r4",
            (3, _) => "affine_qmv_fast_rows_u3_gs64_f32_r8",
            (5, 4) => "affine_qmv_fast_rows_u5_gs64_f32_r4",
            (5, _) => "affine_qmv_fast_rows_u5_gs64_f32_r8",
            (6, 4) => "affine_qmv_fast_rows_u6_gs64_f32_r4",
            (6, _) => "affine_qmv_fast_rows_u6_gs64_f32_r8",
            _ => {
                return Err(InferError::Config(format!(
                    "qmv en lignes : bits={bits} non supporté"
                )))
            }
        };
        let pso = self.qmvt_pipeline(name)?;
        encoder.set_compute_pipeline_state(&pso);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(encoder, 5, dims, "qmv_rows_dims")?;
        set_u32_bytes(
            encoder,
            6,
            &[checked_u32(batch, "qmv rows batch")?],
            "qmv_rows_batch",
        )?;
        let (out_dim, in_dim) = (dims[0] as usize, dims[1] as usize);
        // Même étiquette de profil que le qmv mono de cette largeur.
        let profile_label = match bits {
            3 => "affine_qmv_u3_aligned_gs64",
            5 => "affine_qmv_u5_aligned_gs64",
            _ => "affine_qmv_u6_aligned_gs64",
        };
        profile_dispatch_shape(DispatchProfileShape::matmul(
            profile_label,
            batch,
            in_dim,
            out_dim,
            FAST_QMV_GROUP_SIZE,
            bits,
        ));
        trace_dispatch_path(name, batch, out_dim, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(rows), "qmv rows tiles")?,
                checked_nsuint(out_dim / 8, "qmv rows out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmv_u3_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(out_dim, "qmv u3 out_dim")?,
            checked_u32(in_dim, "qmv u3 in_dim")?,
            checked_u32(packed_cols, "qmv u3 packed_cols")?,
            checked_u32(groups, "qmv u3 groups")?,
        ];
        if qmv_rows_enabled() && batch >= 3 {
            return self.encode_affine_qmv_rows_buffers(
                encoder,
                FAST_QMV_U3_BITS,
                lhs_buffer,
                packed_buffer,
                packed_offset,
                scales_buffer,
                scales_offset,
                biases_buffer,
                biases_offset,
                output_buffer,
                batch,
                &dims,
            );
        }
        encoder.set_compute_pipeline_state(&self.affine_qmv_fast_aligned_u3_gs64_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(encoder, 5, &dims, "qmv_u3_dims")?;
        profile_dispatch_shape(DispatchProfileShape::matmul(
            "affine_qmv_u3_aligned_gs64",
            batch,
            in_dim,
            out_dim,
            FAST_QMV_GROUP_SIZE,
            FAST_QMV_U3_BITS,
        ));
        trace_dispatch_path(
            "affine_qmv_fast_aligned_u3_gs64_f32",
            batch,
            out_dim,
            in_dim,
        );
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch, "qmv u3 batch")?,
                checked_nsuint(out_dim / 8, "qmv u3 out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    /// Variante batchée du qmv u6 : un seul dispatch traite jusqu'à
    /// `U6_QMM_BATCH_TILE` lignes d'entrée, en déquantifiant chaque poids une
    /// fois pour toutes. Réservé au prefill (batch > 1) ; le qmv reste meilleur
    /// pour le decode, où il n'y a qu'une ligne.
    /// Offsets en octets : packed est lu en uint (alignement 4), scales et
    /// biases en bfloat scalaires (alignement 2), sans chargement vectoriel.
    pub(super) fn encode_affine_qmm_batched_u6_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(out_dim, "qmm u6 out_dim")?,
            checked_u32(in_dim, "qmm u6 in_dim")?,
            checked_u32(packed_cols, "qmm u6 packed_cols")?,
            checked_u32(groups, "qmm u6 groups")?,
        ];
        let batch_u32 = [checked_u32(batch, "qmm u6 batch")?];
        encoder.set_compute_pipeline_state(&self.affine_qmm_batched_u6_gs64_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(encoder, 5, &dims, "qmm_u6_dims")?;
        set_u32_bytes(encoder, 6, &batch_u32, "qmm_u6_batch")?;
        profile_dispatch_shape(DispatchProfileShape::matmul(
            "affine_qmm_batched_u6_gs64",
            batch,
            in_dim,
            out_dim,
            FAST_QMV_GROUP_SIZE,
            FAST_QMV_U6_BITS,
        ));
        trace_dispatch_path("affine_qmm_batched_u6_gs64_f32", batch, out_dim, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(U6_QMM_BATCH_TILE), "qmm u6 batch tiles")?,
                checked_nsuint(out_dim.div_ceil(2), "qmm u6 out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmv_u5_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(out_dim, "qmv u5 out_dim")?,
            checked_u32(in_dim, "qmv u5 in_dim")?,
            checked_u32(packed_cols, "qmv u5 packed_cols")?,
            checked_u32(groups, "qmv u5 groups")?,
        ];
        let aligned = out_dim.is_multiple_of(8) && in_dim.is_multiple_of(512);
        if aligned && qmv_rows_enabled() && batch >= 3 {
            return self.encode_affine_qmv_rows_buffers(
                encoder,
                FAST_QMV_U5_BITS,
                lhs_buffer,
                packed_buffer,
                packed_offset,
                scales_buffer,
                scales_offset,
                biases_buffer,
                biases_offset,
                output_buffer,
                batch,
                &dims,
            );
        }
        let (pipeline, profile_label, kernel_name) = if aligned {
            (
                &self.affine_qmv_fast_aligned_u5_gs64_f32,
                "affine_qmv_u5_aligned_gs64",
                "affine_qmv_fast_aligned_u5_gs64_f32",
            )
        } else {
            (
                &self.affine_qmv_fast_u5_gs64_f32,
                "affine_qmv_u5_tail_gs64",
                "affine_qmv_fast_u5_gs64_f32",
            )
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(encoder, 5, &dims, "qmv_u5_dims")?;
        profile_dispatch_shape(DispatchProfileShape::matmul(
            profile_label,
            batch,
            in_dim,
            out_dim,
            FAST_QMV_GROUP_SIZE,
            FAST_QMV_U5_BITS,
        ));
        trace_dispatch_path(kernel_name, batch, out_dim, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch, "qmv u5 batch")?,
                checked_nsuint(
                    out_dim.div_ceil(if aligned { 8 } else { 2 }),
                    "qmv u5 out groups",
                )?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmv_u6_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(out_dim, "qmv u6 out_dim")?,
            checked_u32(in_dim, "qmv u6 in_dim")?,
            checked_u32(packed_cols, "qmv u6 packed_cols")?,
            checked_u32(groups, "qmv u6 groups")?,
        ];
        let aligned = out_dim.is_multiple_of(8) && in_dim.is_multiple_of(512);
        if aligned && qmv_rows_enabled() && batch >= 3 {
            return self.encode_affine_qmv_rows_buffers(
                encoder,
                FAST_QMV_U6_BITS,
                lhs_buffer,
                packed_buffer,
                packed_offset,
                scales_buffer,
                scales_offset,
                biases_buffer,
                biases_offset,
                output_buffer,
                batch,
                &dims,
            );
        }
        let (pipeline, profile_label, kernel_name) = if aligned {
            (
                &self.affine_qmv_fast_aligned_u6_gs64_f32,
                "affine_qmv_u6_aligned_gs64",
                "affine_qmv_fast_aligned_u6_gs64_f32",
            )
        } else {
            (
                &self.affine_qmv_fast_u6_gs64_f32,
                "affine_qmv_u6_tail_gs64",
                "affine_qmv_fast_u6_gs64_f32",
            )
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(encoder, 5, &dims, "qmv_u6_dims")?;
        profile_dispatch_shape(DispatchProfileShape::matmul(
            profile_label,
            batch,
            in_dim,
            out_dim,
            FAST_QMV_GROUP_SIZE,
            FAST_QMV_U6_BITS,
        ));
        trace_dispatch_path(kernel_name, batch, out_dim, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch, "qmv u6 batch")?,
                checked_nsuint(
                    out_dim.div_ceil(if aligned { 8 } else { 2 }),
                    "qmv u6 out groups",
                )?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    /// Encode le gather d'une ligne d'embedding depuis un token `u32` produit GPU.
    pub(crate) fn encode_embedding_from_index_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        embedding: &MetalEmbeddingWeightBuffers,
        index_buffer: &BufferRef,
        output_buffer: &BufferRef,
        expected_dim: usize,
    ) -> Result<()> {
        self.encode_embedding_from_index_buffers_scaled(
            encoder,
            embedding,
            index_buffer,
            output_buffer,
            expected_dim,
            1.0,
            false,
        )
    }

    pub(crate) fn encode_embedding_from_index_buffers_scaled(
        &self,
        encoder: &ComputeCommandEncoderRef,
        embedding: &MetalEmbeddingWeightBuffers,
        index_buffer: &BufferRef,
        output_buffer: &BufferRef,
        expected_dim: usize,
        embedding_scale: f32,
        recast_bf16: bool,
    ) -> Result<()> {
        self.encode_embedding_from_index_buffers_with_offset_scaled(
            encoder,
            embedding,
            index_buffer,
            0,
            output_buffer,
            expected_dim,
            1,
            embedding_scale,
            recast_bf16,
        )
    }

    pub(crate) fn encode_embedding_from_index_buffers_with_offset(
        &self,
        encoder: &ComputeCommandEncoderRef,
        embedding: &MetalEmbeddingWeightBuffers,
        index_buffer: &BufferRef,
        index_offset: u64,
        output_buffer: &BufferRef,
        expected_dim: usize,
    ) -> Result<()> {
        self.encode_embedding_from_index_buffers_with_offset_scaled(
            encoder,
            embedding,
            index_buffer,
            index_offset,
            output_buffer,
            expected_dim,
            1,
            1.0,
            false,
        )
    }

    pub(crate) fn encode_embeddings_from_indices_scaled(
        &self,
        encoder: &ComputeCommandEncoderRef,
        embedding: &MetalEmbeddingWeightBuffers,
        indices: &BufferRef,
        output: &BufferRef,
        expected_dim: usize,
        token_count: usize,
        embedding_scale: f32,
        recast_bf16: bool,
    ) -> Result<()> {
        self.encode_embedding_from_index_buffers_with_offset_scaled(
            encoder,
            embedding,
            indices,
            0,
            output,
            expected_dim,
            token_count,
            embedding_scale,
            recast_bf16,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "gather quantifié: buffers, offset, dimension et échelle explicites"
    )]
    pub(crate) fn encode_embedding_from_index_buffers_with_offset_scaled(
        &self,
        encoder: &ComputeCommandEncoderRef,
        embedding: &MetalEmbeddingWeightBuffers,
        index_buffer: &BufferRef,
        index_offset: u64,
        output_buffer: &BufferRef,
        expected_dim: usize,
        token_count: usize,
        embedding_scale: f32,
        recast_bf16: bool,
    ) -> Result<()> {
        if token_count == 0 {
            return Err(InferError::Dimension(
                "gather embedding sans token".to_string(),
            ));
        }
        match embedding {
            MetalEmbeddingWeightBuffers::MicroScaled(weight) => {
                return self.encode_micro_embedding(
                    encoder,
                    weight,
                    index_buffer,
                    index_offset,
                    output_buffer,
                    expected_dim,
                    token_count,
                    embedding_scale,
                    recast_bf16,
                );
            }
            MetalEmbeddingWeightBuffers::Dense { table, vocab, dim }
            | MetalEmbeddingWeightBuffers::DenseBf16 { table, vocab, dim } => {
                if *dim != expected_dim {
                    return Err(InferError::Dimension(format!(
                        "embedding dense dim={dim}, attendu {expected_dim}"
                    )));
                }
                let dims = [
                    checked_u32(*vocab, "embedding vocab")?,
                    checked_u32(*dim, "embedding dim")?,
                ];
                let pipeline = if matches!(embedding, MetalEmbeddingWeightBuffers::DenseBf16 { .. })
                {
                    &self.embed_gather_bf16_from_u32_f32
                } else {
                    &self.embed_gather_dense_from_u32_f32
                };
                encoder.set_compute_pipeline_state(pipeline);
                encoder.set_buffer(0, Some(table), 0);
                encoder.set_buffer(1, Some(index_buffer), index_offset);
                encoder.set_buffer(2, Some(output_buffer), 0);
                set_u32_bytes(encoder, 3, &dims, "embedding_dense_dims")?;
                set_f32_bytes(encoder, 4, &[embedding_scale], "embedding_dense_scale")?;
                set_u32_bytes(
                    encoder,
                    5,
                    &[u32::from(recast_bf16)],
                    "embedding_dense_recast_bf16",
                )?;
            }
            MetalEmbeddingWeightBuffers::AffineQuantized {
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                vocab,
                dim,
                packed_cols,
                group_size,
                bits,
                groups,
            } => {
                if *dim != expected_dim {
                    return Err(InferError::Dimension(format!(
                        "embedding quantifié dim={dim}, attendu {expected_dim}"
                    )));
                }
                let dims = [
                    checked_u32(*vocab, "embedding vocab")?,
                    checked_u32(*dim, "embedding dim")?,
                    checked_u32(*packed_cols, "embedding packed_cols")?,
                    checked_u32(*groups, "embedding groups")?,
                ];
                let quant = [
                    checked_u32(*group_size, "embedding group_size")?,
                    checked_u32(*bits, "embedding bits")?,
                    0,
                    0,
                ];
                encoder.set_compute_pipeline_state(&self.embed_gather_affine_from_u32_f32);
                encoder.set_buffer(0, Some(packed), *packed_offset);
                encoder.set_buffer(1, Some(scales), *scales_offset);
                encoder.set_buffer(2, Some(biases), *biases_offset);
                encoder.set_buffer(3, Some(index_buffer), index_offset);
                encoder.set_buffer(4, Some(output_buffer), 0);
                set_u32_bytes(encoder, 5, &dims, "embedding_affine_dims")?;
                set_u32_bytes(encoder, 6, &quant, "embedding_affine_quant")?;
                set_f32_bytes(encoder, 7, &[embedding_scale], "embedding_affine_scale")?;
                set_u32_bytes(
                    encoder,
                    8,
                    &[u32::from(recast_bf16)],
                    "embedding_affine_recast_bf16",
                )?;
            }
        }
        profile_dispatch();
        encoder.dispatch_threads(
            MTLSize::new(
                checked_nsuint(expected_dim, "embedding dim")?,
                checked_nsuint(token_count, "embedding tokens")?,
                1,
            ),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "kernel spécialisé: rms_norm prologue + QMV fast"
    )]
    pub(crate) fn encode_matmul_weight_buffers_rms_prologue(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        rms_weight_buffer: &BufferRef,
        rms_eps: f32,
        in_dim: usize,
        weight: &MetalLinearWeightBuffers,
        output_buffer: &BufferRef,
    ) -> Result<Option<usize>> {
        if !fused_rms_prologue_enabled() {
            return Ok(None);
        }
        let MetalLinearWeightBuffers::AffineQuantized {
            packed,
            packed_offset,
            scales,
            scales_offset,
            biases,
            biases_offset,
            out_dim,
            in_dim: weight_in_dim,
            packed_cols,
            group_size,
            bits,
            groups,
        } = weight
        else {
            return Ok(None);
        };
        if in_dim != *weight_in_dim {
            return Err(InferError::Dimension(format!(
                "matmul rms prologue x=[1,{in_dim}] rhs=[{out_dim},{weight_in_dim}]"
            )));
        }
        let can_use_u4 = fast_affine_qmv_enabled(*out_dim)
            && *bits == FAST_QMV_BITS
            && *group_size == FAST_QMV_GROUP_SIZE
            && in_dim.is_multiple_of(512);
        let can_use_u8 =
            can_use_fast_affine_qmv_u8_buffers(1, in_dim, *out_dim, *group_size, *bits);
        if !can_use_u4 && !can_use_u8 {
            return Ok(None);
        }
        let fast_dims = [
            checked_u32(*out_dim, "rms qmv out_dim")?,
            checked_u32(in_dim, "rms qmv in_dim")?,
            checked_u32(*packed_cols, "rms qmv packed_cols")?,
            checked_u32(*groups, "rms qmv groups")?,
        ];
        let (pipeline, kernel_name) = if can_use_u4 {
            (
                &self.affine_qmv_rms_fast_u4_gs64_f32,
                "affine_qmv_rms_fast_u4_gs64_f32",
            )
        } else if *group_size == FAST_QMV_GROUP_SIZE {
            (
                &self.affine_qmv_rms_fast_u8_gs64_f32,
                "affine_qmv_rms_fast_u8_gs64_f32",
            )
        } else {
            (
                &self.affine_qmv_rms_fast_u8_gs128_f32,
                "affine_qmv_rms_fast_u8_gs128_f32",
            )
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(rms_weight_buffer), 0);
        encoder.set_buffer(2, Some(packed), *packed_offset);
        encoder.set_buffer(3, Some(scales), *scales_offset);
        encoder.set_buffer(4, Some(biases), *biases_offset);
        encoder.set_buffer(5, Some(output_buffer), 0);
        set_u32_bytes(encoder, 6, &fast_dims, "rms_qmv_dims")?;
        set_f32_bytes(encoder, 7, &[rms_eps], "rms_qmv_eps")?;
        trace_dispatch_path(kernel_name, 1, *out_dim, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                1,
                checked_nsuint(out_dim.div_ceil(8), "rms qmv out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(Some(*out_dim))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "helper interne partagé par deux variantes d'encodage Metal"
    )]
    /// Dé-quantifie un poids u5/u6/u8 gs64 `[out_dim,in_dim]` en bf16 dense TRANSPOSÉ
    /// `[in_dim,out_dim]` (= `W^T`, layout `[K,N]` du GEMM NA), dans l'encodeur
    /// partagé. Pour le chemin prefill matmul2d.
    pub(super) fn encode_dequant_qweight_to_bf16_t(
        &self,
        encoder: &ComputeCommandEncoderRef,
        packed: &BufferRef,
        packed_offset: NSUInteger,
        scales: &BufferRef,
        scales_offset: NSUInteger,
        biases: &BufferRef,
        biases_offset: NSUInteger,
        wt: &BufferRef,
        out_dim: usize,
        in_dim: usize,
        packed_cols: usize,
        bits: usize,
    ) -> Result<()> {
        let (pipeline, name) = match bits {
            5 => (&self.dequant_u5_to_bf16_t_gs64, "dequant_u5_to_bf16_t_gs64"),
            6 => (&self.dequant_u6_to_bf16_t_gs64, "dequant_u6_to_bf16_t_gs64"),
            8 => (&self.dequant_u8_to_bf16_t_gs64, "dequant_u8_to_bf16_t_gs64"),
            _ => {
                return Err(InferError::Config(format!(
                    "déquant NA : bits={bits} non supporté"
                )))
            }
        };
        let total = checked_len(out_dim, in_dim, "dequant na total")?;
        let dims = [
            checked_u32(out_dim, "dequant na out_dim")?,
            checked_u32(in_dim, "dequant na in_dim")?,
            checked_u32(packed_cols, "dequant na packed_cols")?,
            0,
        ];
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(packed), packed_offset);
        encoder.set_buffer(1, Some(scales), scales_offset);
        encoder.set_buffer(2, Some(biases), biases_offset);
        encoder.set_buffer(3, Some(wt), 0);
        set_u32_bytes(encoder, 4, &dims, "dequant_na_dims")?;
        trace_dispatch_path(name, out_dim, in_dim, packed_cols);
        self.dispatch_1d(encoder, pipeline, total)?;
        Ok(())
    }

    pub(crate) fn encode_copy(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        output_buffer: &BufferRef,
        len: usize,
    ) -> Result<()> {
        self.encode_copy_with_offsets(encoder, input_buffer, 0, output_buffer, 0, len)
    }

    pub(crate) fn encode_copy_with_offsets(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        input_offset: u64,
        output_buffer: &BufferRef,
        output_offset: u64,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "copy len")?;
        encoder.set_compute_pipeline_state(&self.copy_f32);
        encoder.set_buffer(0, Some(input_buffer), input_offset);
        encoder.set_buffer(1, Some(output_buffer), output_offset);
        set_u32_bytes(encoder, 2, &[len_u32], "copy_len")?;
        self.dispatch_1d(encoder, &self.copy_f32, len)
    }

    pub(crate) fn encode_copy_u16(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        output_buffer: &BufferRef,
        len: usize,
    ) -> Result<()> {
        self.encode_copy_u16_with_offsets(encoder, input_buffer, 0, output_buffer, 0, len)
    }

    pub(crate) fn encode_copy_u16_with_offsets(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        input_offset: u64,
        output_buffer: &BufferRef,
        output_offset: u64,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "copy u16 len")?;
        encoder.set_compute_pipeline_state(&self.copy_u16);
        encoder.set_buffer(0, Some(input_buffer), input_offset);
        encoder.set_buffer(1, Some(output_buffer), output_offset);
        set_u32_bytes(encoder, 2, &[len_u32], "copy_u16_len")?;
        self.dispatch_1d(encoder, &self.copy_u16, len)
    }

    /// Encode `rms_norm` par ligne (`rows × dim`) vers `output_buffer` résident.
    /// Exposé `pub(crate)` pour l'input/final norm du decode résident (1c).
    pub(crate) fn encode_rms_norm_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        weight_buffer: &BufferRef,
        output_buffer: &BufferRef,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.encode_rms_norm_rows_strided(
            encoder,
            input_buffer,
            0,
            weight_buffer,
            output_buffer,
            0,
            rows,
            dim,
            dim,
            eps,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "norme par ligne à pas de sortie: buffers, offset et dimensions explicites"
    )]
    pub(super) fn encode_rms_norm_rows_strided(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        input_offset: u64,
        weight_buffer: &BufferRef,
        output_buffer: &BufferRef,
        output_offset: u64,
        rows: usize,
        dim: usize,
        out_stride: usize,
        eps: f32,
    ) -> Result<()> {
        encoder.set_compute_pipeline_state(&self.rms_norm_rows_f32);
        encoder.set_buffer(0, Some(input_buffer), input_offset);
        encoder.set_buffer(1, Some(weight_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), output_offset);
        set_u32_bytes(
            encoder,
            3,
            &[checked_u32(dim, "rms strided dim")?],
            "rms_strided_dim",
        )?;
        set_f32_bytes(encoder, 4, &[eps], "rms_strided_eps")?;
        set_u32_bytes(
            encoder,
            5,
            &[checked_u32(out_stride, "rms strided stride")?],
            "rms_strided_stride",
        )?;
        trace_dispatch_path("rms_norm_rows_f32", rows, dim, 0);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "rms strided rows")?, 1, 1),
            MTLSize::new(MATMUL_ROW_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    /// Encode `rms_norm` par ligne en reproduisant BIT-À-BIT le prologue rms des
    /// kernels fusionnés (`affine_qmv_rms_fast`, `affine_qkv_split_rms_qmv_fast`) :
    /// 1 simdgroup par row, accumulation séquentielle 16 valeurs/thread.
    /// Chemin duo light-batch (E2.2) : rms_simd → qmm2 == fused(rms+qmv) en bits.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `dim % 512 != 0` (précondition des kernels fusionnés).
    pub(crate) fn encode_rms_norm_simd_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        weight_buffer: &BufferRef,
        output_buffer: &BufferRef,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        if !dim.is_multiple_of(512) {
            return Err(InferError::Dimension(format!(
                "rms_norm_simd exige dim % 512 == 0, reçu {dim}"
            )));
        }
        encoder.set_compute_pipeline_state(&self.rms_norm_simd_rows_f32);
        encoder.set_buffer(0, Some(input_buffer), 0);
        encoder.set_buffer(1, Some(weight_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(
            encoder,
            3,
            &[checked_u32(dim, "rms simd rows dim")?],
            "rms_simd_rows_dim",
        )?;
        set_f32_bytes(encoder, 4, &[eps], "rms_simd_rows_eps")?;
        trace_dispatch_path("rms_norm_simd_rows_f32", rows, dim, 0);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "rms simd rows")?, 1, 1),
            MTLSize::new(32, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    /// Encode le `rms_norm` avec la partition 8 valeurs/thread du qmv u3.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `dim % 256 != 0`.
    pub(crate) fn encode_rms_norm_simd_u3_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        weight_buffer: &BufferRef,
        output_buffer: &BufferRef,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        if !dim.is_multiple_of(256) {
            return Err(InferError::Dimension(format!(
                "rms_norm_simd_u3 exige dim % 256 == 0, reçu {dim}"
            )));
        }
        encoder.set_compute_pipeline_state(&self.rms_norm_simd_u3_rows_f32);
        encoder.set_buffer(0, Some(input_buffer), 0);
        encoder.set_buffer(1, Some(weight_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(
            encoder,
            3,
            &[checked_u32(dim, "rms simd u3 rows dim")?],
            "rms_simd_u3_rows_dim",
        )?;
        set_f32_bytes(encoder, 4, &[eps], "rms_simd_u3_rows_eps")?;
        trace_dispatch_path("rms_norm_simd_u3_rows_f32", rows, dim, 0);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "rms simd u3 rows")?, 1, 1),
            MTLSize::new(32, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(())
    }

    /// Encode `summed = left + right` puis `normed = rms_norm(summed)` par ligne
    /// (résiduel + post-norm fusionnés), vers buffers résidents. Exposé
    /// `pub(crate)` pour le tail du decode résident (1c).
    pub(crate) fn encode_add_rms_norm_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        left_buffer: &BufferRef,
        right_buffer: &BufferRef,
        weight_buffer: &BufferRef,
        summed_buffer: &BufferRef,
        normed_buffer: &BufferRef,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        encoder.set_compute_pipeline_state(&self.add_rms_norm_rows_f32);
        encoder.set_buffer(0, Some(left_buffer), 0);
        encoder.set_buffer(1, Some(right_buffer), 0);
        encoder.set_buffer(2, Some(weight_buffer), 0);
        encoder.set_buffer(3, Some(summed_buffer), 0);
        encoder.set_buffer(4, Some(normed_buffer), 0);
        set_u32_bytes(
            encoder,
            5,
            &[checked_u32(dim, "add rms rows dim")?],
            "add_rms_rows_dim",
        )?;
        set_f32_bytes(encoder, 6, &[eps], "add_rms_rows_eps")?;
        trace_dispatch_path("add_rms_norm_rows_f32", rows, dim, 0);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "add rms rows")?, 1, 1),
            MTLSize::new(MATMUL_ROW_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    pub(crate) fn encode_swiglu(
        &self,
        encoder: &ComputeCommandEncoderRef,
        _owned_buffers: &mut Vec<metal::Buffer>,
        gate_buffer: &BufferRef,
        up_buffer: &BufferRef,
        output_buffer: &BufferRef,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "swiglu len")?;
        encoder.set_compute_pipeline_state(&self.swiglu_f32);
        encoder.set_buffer(0, Some(gate_buffer), 0);
        encoder.set_buffer(1, Some(up_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(encoder, 3, &[len_u32], "swiglu_len")?;
        trace_dispatch_path("swiglu_f32", len, 1, 0);
        self.dispatch_1d(encoder, &self.swiglu_f32, len)
    }

    /// Encode `out = gelu_tanh(gate) * up` élément par élément.
    pub(crate) fn encode_geglu_tanh(
        &self,
        encoder: &ComputeCommandEncoderRef,
        _owned_buffers: &mut Vec<metal::Buffer>,
        gate_buffer: &BufferRef,
        up_buffer: &BufferRef,
        output_buffer: &BufferRef,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "geglu tanh len")?;
        encoder.set_compute_pipeline_state(&self.geglu_tanh_f32);
        encoder.set_buffer(0, Some(gate_buffer), 0);
        encoder.set_buffer(1, Some(up_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(encoder, 3, &[len_u32], "geglu_tanh_len")?;
        trace_dispatch_path("geglu_tanh_f32", len, 1, 0);
        self.dispatch_1d(encoder, &self.geglu_tanh_f32, len)
    }

    pub(crate) fn encode_accumulate_scaled(
        &self,
        encoder: &ComputeCommandEncoderRef,
        _owned_buffers: &mut Vec<metal::Buffer>,
        src_buffer: &BufferRef,
        dst_buffer: &BufferRef,
        scale: f32,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "acc len")?;
        encoder.set_compute_pipeline_state(&self.accumulate_scaled_f32);
        encoder.set_buffer(0, Some(src_buffer), 0);
        encoder.set_buffer(1, Some(dst_buffer), 0);
        set_f32_bytes(encoder, 2, &[scale], "acc_scale")?;
        set_u32_bytes(encoder, 3, &[len_u32], "acc_len")?;
        trace_dispatch_path("accumulate_scaled_f32", 1, len, 0);
        self.dispatch_1d(encoder, &self.accumulate_scaled_f32, len)
    }

    pub(crate) fn encode_add_scaled(
        &self,
        encoder: &ComputeCommandEncoderRef,
        _owned_buffers: &mut Vec<metal::Buffer>,
        left_buffer: &BufferRef,
        right_buffer: &BufferRef,
        output_buffer: &BufferRef,
        scale: f32,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "add scaled len")?;
        encoder.set_compute_pipeline_state(&self.add_scaled_f32);
        encoder.set_buffer(0, Some(left_buffer), 0);
        encoder.set_buffer(1, Some(right_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_f32_bytes(encoder, 3, &[scale], "add_scaled_scale")?;
        set_u32_bytes(encoder, 4, &[len_u32], "add_scaled_len")?;
        trace_dispatch_path("add_scaled_f32", 1, len, 0);
        self.dispatch_1d(encoder, &self.add_scaled_f32, len)
    }

    #[track_caller]
    pub(super) fn dispatch_qmv(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        out_dim: usize,
        batch: usize,
    ) -> Result<()> {
        let threads_per_group = self.qmv_thread_group_size(pipeline);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(out_dim, "out_dim")?,
                checked_nsuint(batch, "batch")?,
                1,
            ),
            MTLSize::new(threads_per_group, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    #[track_caller]
    pub(super) fn dispatch_1d(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        len: usize,
    ) -> Result<()> {
        let width = pipeline.thread_execution_width().max(1);
        let threads = checked_nsuint(len, "threads")?;
        profile_dispatch();
        encoder.dispatch_threads(MTLSize::new(threads, 1, 1), MTLSize::new(width, 1, 1));
        post_dispatch_barrier(encoder);
        Ok(())
    }
}
