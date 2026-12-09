//! Matmuls Metal et résolution des poids linéaires.

use super::matmul_select::{select_u6_matmul_kernel, AffineMatmulKernel};
use super::*;

// Instrumentation Phase 2 (byte-id, hors chemin prod) : cumul du temps passé à
// re-concaténer les poids linéaires (qkv, linear-attn) — non mémoïsé donc
// re-payé à chaque génération. Lu et remis à zéro par la trace de setup MTP.
static CONCAT_PROFILE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CONCAT_PROFILE_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fraction du working-set Metal recommandé au-delà de laquelle on cesse de retenir
/// les buffers concat fusionnés (cache adaptatif — voir `concat_cache_within_vram_budget`).
/// En-deçà : cache plein (setup ~3,5 ms). Au-delà : rebuild par génération, sans OOM.
const CONCAT_CACHE_VRAM_FRACTION: f64 = 0.85;

/// Renvoie puis remet à zéro `(micros cumulés, nombre de rebuilds)` de concat de
/// poids non mémoïsés. Un rebuild = un cache-miss ayant re-concaténé/ré-uploadé
/// (les hits ne sont pas comptés) : la trace de setup MTP le lit pour chiffrer le
/// coût récurrent restant.
#[cfg(gpu_metal)]
pub(crate) fn take_concat_profile() -> (u64, u64) {
    use std::sync::atomic::Ordering;
    (
        CONCAT_PROFILE_US.swap(0, Ordering::Relaxed),
        CONCAT_PROFILE_COUNT.swap(0, Ordering::Relaxed),
    )
}

/// Renvoie l'identité stable d'un poids linéaire pour les caches Metal.
fn linear_weight_id(weight: &LinearWeight) -> LinearWeightId {
    match weight {
        LinearWeight::Dense(tensor) => LinearWeightId::Dense(tensor.data().as_ptr().addr()),
        LinearWeight::MicroScaled(tensor) => LinearWeightId::Affine(tensor.weight_id()),
        LinearWeight::DenseShared(tensor) => LinearWeightId::Dense(tensor.data().as_ptr().addr()),
        LinearWeight::DenseBf16(tensor) => LinearWeightId::Dense(tensor.data().as_ptr().addr()),
        LinearWeight::AffineQuantized(weight) => LinearWeightId::Affine(weight.weight_id()),
    }
}

/// Octets du buffer que bâtirait la concaténation de `weights` (paquets u32,
/// échelles et biais bf16 ; f32 en dense). `None` si les données CPU d'un poids
/// quantifié sont libérées (concat impossible) ou si le compte déborde.
fn concat_copy_bytes(weights: &[&LinearWeight]) -> Option<u64> {
    weights.iter().try_fold(0_u64, |total, weight| {
        let bytes = match weight {
            LinearWeight::Dense(weight) => weight.len().checked_mul(4)?,
            LinearWeight::MicroScaled(weight) => weight
                .packed()
                .len()
                .checked_mul(4)?
                .checked_add(weight.scales().len())?,
            LinearWeight::DenseShared(weight) => weight.data().len().checked_mul(4)?,
            LinearWeight::DenseBf16(weight) => weight.data().len().checked_mul(2)?,
            LinearWeight::AffineQuantized(weight) => {
                if !weight.cpu_data_available() {
                    return None;
                }
                let params = weight
                    .shape()
                    .iter()
                    .product::<usize>()
                    .checked_div(weight.group_size())?;
                weight
                    .packed_len()
                    .checked_mul(4)?
                    .checked_add(params.checked_mul(2 * 2)?)?
            }
        };
        total.checked_add(u64::try_from(bytes).ok()?)
    })
}

#[cfg(test)]
thread_local! {
    // Par thread : un test contraint le budget sans gêner les autres.
    static CONCAT_VRAM_FRACTION_TEST_OVERRIDE: std::cell::Cell<Option<f64>> =
        const { std::cell::Cell::new(None) };
}

/// Force la fraction du budget VRAM des concats sur ce thread le temps de
/// `run`, pour tester le repli sous budget contraint.
#[cfg(test)]
pub(crate) fn with_concat_vram_fraction_override<R>(fraction: f64, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<f64>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CONCAT_VRAM_FRACTION_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore =
        Restore(CONCAT_VRAM_FRACTION_TEST_OVERRIDE.with(|cell| cell.replace(Some(fraction))));
    run()
}

/// Construit la clé de cache d'une concaténation : la suite ordonnée des identités
/// sources. `None` si la liste est vide (l'appel échouera de toute façon), pour
/// ne jamais mémoïser une entrée dégénérée.
fn concat_weight_key(weights: &[&LinearWeight]) -> Option<ConcatWeightKey> {
    if weights.is_empty() {
        return None;
    }
    Some(ConcatWeightKey {
        weights: weights
            .iter()
            .map(|weight| linear_weight_id(weight))
            .collect(),
    })
}

/// Active le chemin GEMM bf16 de l'encodeur Whisper (matmul2d Neural Accelerators)
/// par défaut si disponible. `SARAGOSSA_STT_F32=1` force l'ancien chemin f32 ;
/// `SARAGOSSA_STT_BF16=0` garde aussi un kill-switch compatible avec les anciens benches.
/// bf16-input / accumulation f32.
#[cfg(any(feature = "stt", feature = "diar"))]
pub(crate) fn whisper_bf16_gemm_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        if crate::runtime_flags::env_var_os("SARAGOSSA_STT_F32").is_some() {
            return false;
        }
        !matches!(
            crate::runtime_flags::env_var("SARAGOSSA_STT_BF16").as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// Projections d'attention du decode Whisper (q, k, v, o, cross q et o) sur les
/// poids bf16 du QMV decode. Opt-in `SARAGOSSA_STT_DEC_ATTN_BF16=1` : l'arrondi
/// bf16 des poids change les logits ; défaut OFF (f32, inchangé).
#[cfg(any(feature = "stt", feature = "diar"))]
pub(crate) fn whisper_decode_attn_bf16_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        whisper_decode_bf16_qmv_enabled() && crate::runtime_flags::stt_dec_attn_bf16()
    })
}

/// Active le QMV decode Whisper avec poids bf16 row-major pour les projections
/// M=1 où le microbench montre un gain. `SARAGOSSA_STT_F32=1` force le chemin f32.
pub(crate) fn whisper_decode_bf16_qmv_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        if crate::runtime_flags::env_var_os("SARAGOSSA_STT_F32").is_some() {
            return false;
        }
        !matches!(
            crate::runtime_flags::env_var("SARAGOSSA_STT_DECODE_BF16_QMV").as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "wrappers d'encodage Metal: buffers, dimensions et offsets restent explicites"
)]
impl MetalExecutor {
    /// Multiplie `input` par la transposée du poids dense logique `[out,in]`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si les dimensions sont incompatibles ou si Metal échoue.
    pub fn matmul_rhs_t_dense(&self, input: &Tensor, rhs_out_in: &Tensor) -> Result<Tensor> {
        let (batch, in_dim) = input.as_matrix()?;
        let (out_dim, rhs_in_dim) = rhs_out_in.as_matrix()?;
        if batch == 0 || in_dim == 0 || out_dim == 0 {
            return Err(InferError::Dimension(format!(
                "matmul Metal dimensions nulles x=[{batch},{in_dim}] rhs=[{out_dim},{rhs_in_dim}]"
            )));
        }
        if in_dim != rhs_in_dim {
            return Err(InferError::Dimension(format!(
                "matmul Metal x=[{batch},{in_dim}] rhs_t_source=[{out_dim},{rhs_in_dim}]"
            )));
        }

        let lhs_buffer = self.upload_f32_buffer(input.data(), "input")?;
        let rhs_buffer = self.cached_buffer_from_f32(rhs_out_in.data(), "rhs")?;
        let output_len = checked_len(batch, out_dim, "sortie matmul Metal")?;
        let output_buffer = self.device.new_buffer(
            byte_len::<f32>(output_len)?,
            MTLResourceOptions::StorageModeShared,
        );
        let dims = [
            checked_u32(batch, "batch")?,
            checked_u32(out_dim, "out_dim")?,
            checked_u32(in_dim, "in_dim")?,
        ];
        let dims_buffer = self.buffer_from_u32(&dims, "dims")?;

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        encoder.set_compute_pipeline_state(&self.dense_matmul_rhs_t_f32);
        encoder.set_buffer(0, Some(&lhs_buffer), 0);
        encoder.set_buffer(1, Some(&rhs_buffer), 0);
        encoder.set_buffer(2, Some(&output_buffer), 0);
        encoder.set_buffer(3, Some(&dims_buffer), 0);
        let threads_per_group = self.qmv_thread_group_size(&self.dense_matmul_rhs_t_f32);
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
        encoder_guard.end();
        commit_and_wait(command_buffer)?;

        let output = read_f32_buffer(&output_buffer, output_len)?;
        Tensor::from_vec(vec![batch, out_dim], output)
    }

    /// Encode le matmul dense **qmv** `out = lhs · rhs^T` dans un encoder PARTAGÉ
    /// (buffers résidents, zéro readback) — cœur de [`Self::matmul_rhs_t_dense`]
    /// réutilisé par le decode résident. MÊME kernel `dense_matmul_rhs_t_f32` ⇒
    /// byte-identique au decode per-op (qui passe par `matmul_rhs_t_dense` en
    /// batch=1). `out` peut être lié à un offset (append KV in-place).
    pub(crate) fn encode_dense_qmv(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs: &BufferRef,
        rhs: &BufferRef,
        out: &BufferRef,
        out_offset_bytes: u64,
        batch: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(batch, "qmv batch")?,
            checked_u32(out_dim, "qmv out_dim")?,
            checked_u32(in_dim, "qmv in_dim")?,
        ];
        encoder.set_compute_pipeline_state(&self.dense_matmul_rhs_t_f32);
        encoder.set_buffer(0, Some(lhs), 0);
        encoder.set_buffer(1, Some(rhs), 0);
        encoder.set_buffer(2, Some(out), out_offset_bytes);
        encoder.set_bytes(
            3,
            std::mem::size_of::<[u32; 3]>() as u64,
            dims.as_ptr().cast::<std::ffi::c_void>(),
        );
        let threads_per_group = self.qmv_thread_group_size(&self.dense_matmul_rhs_t_f32);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(out_dim, "qmv out_dim")?,
                checked_nsuint(batch, "qmv batch")?,
                1,
            ),
            MTLSize::new(threads_per_group, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Même qmv f32 (ou GEMM tuilé explicitement demandé) que le poids CPU.
    pub(crate) fn matmul_rhs_t_shared_f32(
        &self,
        input: &Tensor,
        weight: &crate::linear::DenseSharedTensor,
        tiled: bool,
    ) -> Result<Tensor> {
        let (batch, in_dim) = input.as_matrix()?;
        let out_dim = weight.shape()[0];
        if batch == 0 || in_dim == 0 || in_dim != weight.shape()[1] {
            return Err(InferError::Dimension(
                "matmul f32 partagé incompatible".into(),
            ));
        }
        let lhs = self.upload_f32_buffer(input.data(), "input")?;
        let len = checked_len(batch, out_dim, "sortie matmul f32 partagé")?;
        let out = self
            .device
            .new_buffer(byte_len::<f32>(len)?, MTLResourceOptions::StorageModeShared);
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        if tiled && batch > 1 {
            self.encode_dense_gemm(encoder, &lhs, weight.buffer(), &out, batch, out_dim, in_dim)?;
        } else {
            self.encode_dense_qmv(
                encoder,
                &lhs,
                weight.buffer(),
                &out,
                0,
                batch,
                out_dim,
                in_dim,
            )?;
        }
        guard.end();
        commit_and_wait(command_buffer)?;
        Tensor::from_vec(vec![batch, out_dim], read_f32_buffer(&out, len)?)
    }

    pub(crate) fn matmul_rhs_t_dense_bf16(
        &self,
        input: &Tensor,
        weight: &crate::DenseBf16Tensor,
    ) -> Result<Tensor> {
        let (batch, in_dim) = input.as_matrix()?;
        let out_dim = weight.shape()[0];
        let lhs = self.buffer_from_f32(input.data(), "dense_bf16_input")?;
        let len = checked_len(batch, out_dim, "dense bf16 output")?;
        let out = self.uncached_f32_buffer(len, "dense_bf16_output")?;
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        self.encode_dense_bf16_weight(
            encoder,
            &lhs,
            weight.buffer(),
            &out,
            batch,
            in_dim,
            out_dim,
            weight.shape()[1],
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;
        Tensor::from_vec(vec![batch, out_dim], read_f32_buffer(&out, len)?)
    }

    pub(super) fn encode_dense_bf16_weight(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs: &BufferRef,
        rhs: &BufferRef,
        out: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        rhs_in_dim: usize,
    ) -> Result<usize> {
        if in_dim != rhs_in_dim || batch == 0 || in_dim == 0 || out_dim == 0 {
            return Err(InferError::Dimension(format!(
                "matmul bf16 x=[{batch},{in_dim}] rhs=[{out_dim},{rhs_in_dim}]"
            )));
        }
        // NOTE: GEMM bf16 à un produit (activation arrondie une fois en bf16)
        // pour les modèles de décision et, par défaut, les couches du prefill
        // résident d'un LLM Qwen dense bf16 (`DenseBf16X1Scope`) ; ailleurs
        // (decode, vérification, tête MTP, drafter, Gemma, modèles quantifiés)
        // hi + lo. KL du 27B BF16 dans docs/perf/prefill-bf16.md.
        if let Some(pso) = self
            .na_gemm_bf16_nt_bn128
            .as_ref()
            .filter(|_| uses_dense_bf16_gemm_x1(batch, in_dim, out_dim))
        {
            // NOTE: scratch bf16 M×K mis en cache par longueur : un tampon par
            // K distinct (5120, 6144, 17408 sur le 27B), soit 2·M·K octets,
            // 142 Mo pour le down_proj à 4096 lignes et 285 Mo à 8192.
            let len = checked_len(batch, in_dim, "GEMM bf16 un produit A bf16")?;
            let lhs_bf16 = self.private_bf16_buffer(len, "dense_bf16_gemm_lhs_bf16")?;
            self.encode_f32_to_bf16(encoder, lhs, &lhs_bf16, len)?;
            self.dispatch_dense_bf16_gemm_x1(
                encoder, pso, &lhs_bf16, rhs, out, batch, out_dim, in_dim,
            )?;
            return Ok(out_dim);
        }
        if let Some(pso) = self
            .na_gemm_bf16_nt_tiled_x2
            .as_ref()
            .filter(|_| can_use_dense_bf16_gemm(batch, in_dim, out_dim))
        {
            self.encode_dense_bf16_gemm(encoder, pso, lhs, rhs, out, batch, out_dim, in_dim)?;
        } else {
            self.encode_dense_qmv_rhs_bf16(encoder, lhs, rhs, out, batch, out_dim, in_dim)?;
        }
        Ok(out_dim)
    }

    /// matmul2d bf16 `C[M,N] = A[M,K]·B[N,K]^T`, A déjà en bf16, N%128=0.
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatch Metal: pipeline, buffers et dimensions restent explicites"
    )]
    pub(super) fn dispatch_dense_bf16_gemm_x1(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pso: &ComputePipelineState,
        lhs_bf16: &BufferRef,
        rhs: &BufferRef,
        out: &BufferRef,
        batch: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        let mnk = [
            checked_u32(batch, "bf16 gemm batch")?,
            checked_u32(out_dim, "bf16 gemm out_dim")?,
            checked_u32(in_dim, "bf16 gemm in_dim")?,
            0,
        ];
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(lhs_bf16), 0);
        encoder.set_buffer(1, Some(rhs), 0);
        encoder.set_buffer(2, Some(out), 0);
        encoder.set_bytes(3, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        trace_dispatch_path("gemm_nax_bf16_nt_bn128", batch, out_dim, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(out_dim / 128, "bf16 gemm out tiles")?,
                checked_nsuint(batch.div_ceil(64), "bf16 gemm batch tiles")?,
                1,
            ),
            MTLSize::new(pso.thread_execution_width().max(1) * 8, 1, 1),
        );
        // Barrière complète : le scratch A est réécrit par le GEMM suivant.
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Projections b/a bf16 denses de la linear attention au prefill : un GEMM
    /// hi + lo (`gemm_nax_bf16_nt_tiled_x2_maskn`) sur la concaténation
    /// `[first; second]`, sortie `[rows, 2·heads]`. `None` hors flag ou hors
    /// forme : l'appelant garde ses deux qmv.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la concaténation ou une dimension échoue.
    pub(crate) fn encode_dense_bf16_pair_gemm(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        rows: usize,
        in_dim: usize,
        [first, second]: [&LinearWeight; 2],
        label: &'static str,
    ) -> Result<Option<Buffer>> {
        let (LinearWeight::DenseBf16(_), LinearWeight::DenseBf16(_)) = (first, second) else {
            return Ok(None);
        };
        let Some(pso) = self.na_gemm_bf16_nt_tiled_x2_maskn.as_ref().filter(|_| {
            crate::runtime_flags::dense_bf16_la_ba_gemm_enabled()
                && crate::runtime_flags::dense_bf16_gemm_enabled()
                && rows >= dense_bf16_gemm_min_batch()
                && in_dim.is_multiple_of(64)
        }) else {
            return Ok(None);
        };
        let MetalLinearWeightBuffers::DenseBf16 { rhs, out_dim, .. } =
            self.resolve_concat_linear_weight_buffers(&[first, second], label)?
        else {
            return Err(InferError::Dimension(format!(
                "{label}: concat bf16 attendue"
            )));
        };
        let out = self.private_f32_buffer(checked_len(rows, out_dim, label)?, label)?;
        self.encode_dense_bf16_gemm(encoder, pso, input, &rhs, &out, rows, out_dim, in_dim)?;
        Ok(Some(out))
    }

    /// GEMM NA tuilé `C[M,N] = A[M,K]·B[N,K]^T`, A f32 scindé hi + lo, B bf16.
    fn encode_dense_bf16_gemm(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pso: &ComputePipelineState,
        lhs: &BufferRef,
        rhs_bf16: &BufferRef,
        out: &BufferRef,
        batch: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        let mnk = [
            checked_u32(batch, "bf16 gemm batch")?,
            checked_u32(out_dim, "bf16 gemm out_dim")?,
            checked_u32(in_dim, "bf16 gemm in_dim")?,
            0,
        ];
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(lhs), 0);
        encoder.set_buffer(1, Some(rhs_bf16), 0);
        encoder.set_buffer(2, Some(out), 0);
        encoder.set_bytes(3, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        trace_dispatch_path("gemm_nax_bf16_nt_tiled_x2", batch, out_dim, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(64), "bf16 gemm batch tiles")?,
                checked_nsuint(out_dim.div_ceil(64), "bf16 gemm out tiles")?,
                1,
            ),
            MTLSize::new(128, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, out);
        Ok(())
    }

    /// QMV dense batch>=1 avec poids bf16 row-major `[out_dim,in_dim]`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si une dimension déborde ou si Metal échoue.
    pub(crate) fn encode_dense_qmv_rhs_bf16(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs: &BufferRef,
        rhs_bf16: &BufferRef,
        out: &BufferRef,
        batch: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        self.encode_dense_qmv_rhs_bf16_at(encoder, lhs, rhs_bf16, out, 0, batch, out_dim, in_dim)
    }

    /// [`Self::encode_dense_qmv_rhs_bf16`] avec un décalage d'écriture (append KV).
    #[expect(clippy::too_many_arguments, reason = "qmv bas niveau (dims + buffers)")]
    pub(crate) fn encode_dense_qmv_rhs_bf16_at(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs: &BufferRef,
        rhs_bf16: &BufferRef,
        out: &BufferRef,
        out_offset_bytes: u64,
        batch: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(batch, "bf16 qmv batch")?,
            checked_u32(out_dim, "bf16 qmv out_dim")?,
            checked_u32(in_dim, "bf16 qmv in_dim")?,
        ];
        // Le noyau à blocs de 256 garde l'ordre d'accumulation du qmv par ligne.
        let stage =
            in_dim.is_multiple_of(256) && crate::runtime_flags::dense_bf16_qmv_stage_enabled();
        // Plusieurs lignes (vérification MTP/DFlash) : le bloc de poids est lu une
        // fois pour R ≤ 16 lignes au lieu d'une, même arithmétique par ligne.
        let rows = (stage && batch > 1 && crate::runtime_flags::dense_bf16_qmv_rows_enabled())
            .then(|| batch.min(16));
        // Lignes de poids par simdgroup : 1 jusqu'à 8 lignes d'activation, 4 au-delà
        // pour réutiliser chaque activation chargée. Sonde
        // `dense_bf16_qmv_rows_variants_probe` (27B, ms, NR = 1 contre NR = 4) :
        // gate 17408×5120 R = 5 0,36/0,53, R = 6 0,36/0,58, R = 8 0,47/0,76,
        // R = 9 0,93/0,70 ; down 5120×17408 R = 6 0,49/0,67 ; lm_head R = 6
        // 4,7/7,5, R = 9 12,1/6,6. M = 1 : gate 0,35, down 0,38, lm_head 4,4.
        let per_simdgroup = if batch <= 8 { 1 } else { 4 };
        let rows_pipeline = rows
            .map(|r| {
                self.qmvt_pipeline(&format!(
                    "dense_qmv_rhs_bf16_rows_f32_r{r}_n{per_simdgroup}"
                ))
            })
            .transpose()?;
        let (pipeline, name, rows_per_group, batch_groups) = match (&rows_pipeline, rows) {
            (Some(pipeline), Some(r)) => (
                pipeline,
                "dense_qmv_rhs_bf16_rows_f32",
                4 * per_simdgroup,
                batch.div_ceil(r),
            ),
            _ if stage => (
                &self.dense_qmv_rhs_bf16_stage_f32,
                "dense_qmv_rhs_bf16_stage_f32",
                4,
                batch,
            ),
            _ => (
                &self.dense_qmv_rhs_bf16_f32,
                "dense_qmv_rhs_bf16_f32",
                1,
                batch,
            ),
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs), 0);
        encoder.set_buffer(1, Some(rhs_bf16), 0);
        encoder.set_buffer(2, Some(out), out_offset_bytes);
        encoder.set_bytes(
            3,
            std::mem::size_of::<[u32; 3]>() as u64,
            dims.as_ptr().cast::<std::ffi::c_void>(),
        );
        // Noyau à blocs : un simdgroup par ligne de poids, 4 par threadgroup ;
        // noyau en lignes : 4 simdgroups de 4 lignes de poids chacun.
        let threads_per_group = if rows.is_some() {
            128
        } else if stage {
            32 * rows_per_group as NSUInteger
        } else {
            self.qmv_thread_group_size(pipeline)
        };
        trace_dispatch_path(name, batch, out_dim, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(out_dim.div_ceil(rows_per_group), "bf16 qmv out_dim")?,
                checked_nsuint(batch_groups, "bf16 qmv batch")?,
                1,
            ),
            MTLSize::new(threads_per_group, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Variante GEMM tuilée de [`Self::matmul_rhs_t_dense`] pour `batch ≫ 1`
    /// (prefill encodeur Whisper). Le kernel qmv re-lit la ligne de poids par
    /// ligne de batch (memory-bound) ; ici les tuiles 16×16 sont réutilisées en
    /// mémoire threadgroup. Accumulation in-order (≈ `dot` CPU), pas l'ordre
    /// `simd_sum` du qmv → résultats f32 voisins mais non bit-à-bit identiques.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si les dimensions sont incompatibles ou si Metal échoue.
    pub(crate) fn matmul_rhs_t_dense_tiled(
        &self,
        input: &Tensor,
        rhs_out_in: &Tensor,
    ) -> Result<Tensor> {
        let (batch, in_dim) = input.as_matrix()?;
        let (out_dim, rhs_in_dim) = rhs_out_in.as_matrix()?;
        if batch == 0 || in_dim == 0 || out_dim == 0 {
            return Err(InferError::Dimension(format!(
                "gemm Metal dimensions nulles x=[{batch},{in_dim}] rhs=[{out_dim},{rhs_in_dim}]"
            )));
        }
        if in_dim != rhs_in_dim {
            return Err(InferError::Dimension(format!(
                "gemm Metal x=[{batch},{in_dim}] rhs_t_source=[{out_dim},{rhs_in_dim}]"
            )));
        }

        let lhs_buffer = self.upload_f32_buffer(input.data(), "gemm_input")?;
        let rhs_buffer = self.cached_buffer_from_f32(rhs_out_in.data(), "gemm_rhs")?;
        let output_len = checked_len(batch, out_dim, "sortie gemm Metal")?;
        let output_buffer = self.device.new_buffer(
            byte_len::<f32>(output_len)?,
            MTLResourceOptions::StorageModeShared,
        );

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        self.encode_dense_gemm(
            encoder,
            &lhs_buffer,
            &rhs_buffer,
            &output_buffer,
            batch,
            out_dim,
            in_dim,
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;

        let output = read_f32_buffer(&output_buffer, output_len)?;
        Tensor::from_vec(vec![batch, out_dim], output)
    }

    /// Encode le GEMM dense tuilé `out = lhs · rhs^T` dans un encoder PARTAGÉ
    /// (buffers résidents, zéro readback) — cœur de [`Self::matmul_rhs_t_dense_tiled`]
    /// réutilisé par l'encodeur résident. MÊME kernel `dense_gemm_rhs_t_f32` ⇒
    /// résultats byte-identiques au chemin standalone.
    pub(crate) fn encode_dense_gemm(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs: &BufferRef,
        rhs: &BufferRef,
        out: &BufferRef,
        batch: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(batch, "batch")?,
            checked_u32(out_dim, "out_dim")?,
            checked_u32(in_dim, "in_dim")?,
        ];
        // GEMM dense f32 byte-identique. Le chemin bf16 (encodeur) passe par le
        // matmul2d NA résident (`encode_na_gemm`), pas par ce dispatch.
        encoder.set_compute_pipeline_state(&self.dense_gemm_rhs_t_f32);
        encoder.set_buffer(0, Some(lhs), 0);
        encoder.set_buffer(1, Some(rhs), 0);
        encoder.set_buffer(2, Some(out), 0);
        encoder.set_bytes(
            3,
            std::mem::size_of::<[u32; 3]>() as u64,
            dims.as_ptr().cast::<std::ffi::c_void>(),
        );
        const TILE: NSUInteger = 64; // tuile de sortie 64×64 (micro-bloc 4×4 / thread)
        const THREADS: NSUInteger = 16; // 16×16 = 256 threads
        let groups = MTLSize::new(
            checked_nsuint(out_dim, "out_dim")?.div_ceil(TILE),
            checked_nsuint(batch, "batch")?.div_ceil(TILE),
            1,
        );
        profile_dispatch();
        encoder.dispatch_thread_groups(groups, MTLSize::new(THREADS, THREADS, 1));
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Multiplie `input` par un poids affine compact MLX `[out,in]`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si les dimensions ou paramètres quantifiés divergent.
    pub fn matmul_rhs_t_affine(
        &self,
        input: &Tensor,
        weight: &AffineQuantizedTensor,
    ) -> Result<Tensor> {
        let (batch, in_dim) = input.as_matrix()?;
        let [out_dim, weight_in_dim] = weight.shape() else {
            return Err(InferError::Dimension(format!(
                "poids Metal quantifié attendu rang 2, reçu {:?}",
                weight.shape()
            )));
        };
        let [packed_rows, packed_cols] = weight.packed_shape() else {
            return Err(InferError::Dimension(format!(
                "packed_shape Metal attendu rang 2, reçu {:?}",
                weight.packed_shape()
            )));
        };
        if batch == 0 || in_dim == 0 || *out_dim == 0 {
            return Err(InferError::Dimension(format!(
                "matmul Metal quantifié dimensions nulles x=[{batch},{in_dim}] rhs=[{out_dim},{weight_in_dim}]"
            )));
        }
        if in_dim != *weight_in_dim || *packed_rows != *out_dim {
            return Err(InferError::Dimension(format!(
                "matmul Metal quantifié x=[{batch},{in_dim}] rhs=[{out_dim},{weight_in_dim}] packed={:?}",
                weight.packed_shape()
            )));
        }
        let groups = in_dim
            .checked_div(weight.group_size())
            .ok_or_else(|| InferError::Metal("group_size quantifié nul".to_string()))?;
        if groups * weight.group_size() != in_dim {
            return Err(InferError::Dimension(format!(
                "in_dim={in_dim} non divisible par group_size={}",
                weight.group_size()
            )));
        }

        let lhs_buffer = self.upload_f32_buffer(input.data(), "input")?;
        let packed_buffer = self.cached_affine_packed(weight, "packed")?;
        let packed_offset = affine_packed_offset(weight)?;
        let scales_buffer = self.cached_affine_scales(weight, "scales")?;
        let scales_offset = affine_scales_offset(weight)?;
        let biases_buffer = self.cached_affine_biases(weight, "biases")?;
        let biases_offset = affine_biases_offset(weight)?;
        let aligned_weights = AffineMatmulKernel::FastQmvU4.supports_offsets(
            packed_offset,
            scales_offset,
            biases_offset,
        );
        let output_len = checked_len(batch, *out_dim, "sortie matmul Metal quantifiée")?;
        let output_buffer = self.device.new_buffer(
            byte_len::<f32>(output_len)?,
            MTLResourceOptions::StorageModeShared,
        );
        let dims = [
            checked_u32(batch, "batch")?,
            checked_u32(*out_dim, "out_dim")?,
            checked_u32(in_dim, "in_dim")?,
            checked_u32(*packed_cols, "packed_cols")?,
        ];
        let quant = [
            checked_u32(weight.group_size(), "group_size")?,
            checked_u32(weight.bits(), "bits")?,
            checked_u32(groups, "groups")?,
            0,
        ];
        let dims_buffer = self.buffer_from_u32(&dims, "dims")?;
        let quant_buffer = self.buffer_from_u32(&quant, "quant")?;
        let mut owned_buffers = Vec::new();

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        if aligned_weights
            && (can_use_fast_affine_qmm2(batch, in_dim, weight)
                || can_use_fast_affine_qmm2_u3(batch, in_dim, weight)
                || can_use_fast_affine_qmm2_u8(batch, in_dim, weight))
        {
            trace_dispatch_path("standalone_qmm2", batch, *out_dim, in_dim);
            let fast_dims = [
                checked_u32(*out_dim, "qmm2 out_dim")?,
                checked_u32(in_dim, "qmm2 in_dim")?,
                checked_u32(*packed_cols, "qmm2 packed_cols")?,
                checked_u32(groups, "qmm2 groups")?,
            ];
            let fast_dims_buffer = self.buffer_from_u32(&fast_dims, "qmm2_dims")?;
            owned_buffers.push(fast_dims_buffer.clone());
            let pipeline = if weight.bits() == FAST_QMV_BITS {
                &self.affine_qmm2_fast_aligned_u4_gs64_f32
            } else if weight.bits() == FAST_QMV_U3_BITS {
                &self.affine_qmm2_fast_aligned_u3_gs64_f32
            } else if weight.group_size() == FAST_QMV_GROUP_SIZE {
                &self.affine_qmm2_fast_aligned_u8_gs64_f32
            } else {
                &self.affine_qmm2_fast_aligned_u8_gs128_f32
            };
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(&lhs_buffer), 0);
            encoder.set_buffer(1, Some(&packed_buffer), packed_offset);
            encoder.set_buffer(2, Some(&scales_buffer), scales_offset);
            encoder.set_buffer(3, Some(&biases_buffer), biases_offset);
            encoder.set_buffer(4, Some(&output_buffer), 0);
            encoder.set_buffer(5, Some(&fast_dims_buffer), 0);
            profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(
                    1,
                    checked_nsuint(out_dim.div_ceil(8), "qmm2 out groups")?,
                    1,
                ),
                MTLSize::new(64, 1, 1),
            );
            post_dispatch_barrier(encoder);
        } else if aligned_weights && can_use_fast_affine_qmv(batch, in_dim, weight) {
            trace_dispatch_path("standalone_qmv_u4", batch, *out_dim, in_dim);
            let fast_dims = [
                checked_u32(*out_dim, "fast out_dim")?,
                checked_u32(in_dim, "fast in_dim")?,
                checked_u32(*packed_cols, "fast packed_cols")?,
                checked_u32(groups, "fast groups")?,
            ];
            let fast_dims_buffer = self.buffer_from_u32(&fast_dims, "fast_dims")?;
            owned_buffers.push(fast_dims_buffer.clone());
            let pipeline = if *out_dim % 8 == 0 {
                &self.affine_qmv_fast_aligned_u4_gs64_f32
            } else {
                &self.affine_qmv_fast_u4_gs64_f32
            };
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(&lhs_buffer), 0);
            encoder.set_buffer(1, Some(&packed_buffer), packed_offset);
            encoder.set_buffer(2, Some(&scales_buffer), scales_offset);
            encoder.set_buffer(3, Some(&biases_buffer), biases_offset);
            encoder.set_buffer(4, Some(&output_buffer), 0);
            encoder.set_buffer(5, Some(&fast_dims_buffer), 0);
            profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(
                    checked_nsuint(batch, "batch")?,
                    checked_nsuint(out_dim.div_ceil(8), "fast out groups")?,
                    1,
                ),
                MTLSize::new(64, 1, 1),
            );
            post_dispatch_barrier(encoder);
        } else if aligned_weights && can_use_fast_affine_qmv_u2(batch, in_dim, weight) {
            self.encode_affine_qmv_u2_buffers(
                encoder,
                &lhs_buffer,
                &packed_buffer,
                packed_offset,
                &scales_buffer,
                scales_offset,
                &biases_buffer,
                biases_offset,
                &output_buffer,
                batch,
                in_dim,
                *out_dim,
                *packed_cols,
                groups,
            )?;
        } else if aligned_weights && can_use_fast_affine_qmv_u3(batch, in_dim, weight) {
            self.encode_affine_qmv_u3_buffers(
                encoder,
                &lhs_buffer,
                &packed_buffer,
                packed_offset,
                &scales_buffer,
                scales_offset,
                &biases_buffer,
                biases_offset,
                &output_buffer,
                batch,
                in_dim,
                *out_dim,
                *packed_cols,
                groups,
            )?;
        } else if aligned_weights && can_use_fast_affine_qmv_u5(batch, in_dim, weight) {
            self.encode_affine_qmv_u5_buffers(
                encoder,
                &lhs_buffer,
                &packed_buffer,
                packed_offset,
                &scales_buffer,
                scales_offset,
                &biases_buffer,
                biases_offset,
                &output_buffer,
                batch,
                in_dim,
                *out_dim,
                *packed_cols,
                groups,
            )?;
        } else if aligned_weights && can_use_fast_affine_qmv_u6(batch, in_dim, weight) {
            let encode = if matches!(
                select_u6_matmul_kernel(batch, qmm_u6_enabled()),
                AffineMatmulKernel::QmmBatchedU6
            ) {
                Self::encode_affine_qmm_batched_u6_buffers
            } else {
                Self::encode_affine_qmv_u6_buffers
            };
            encode(
                self,
                encoder,
                &lhs_buffer,
                &packed_buffer,
                packed_offset,
                &scales_buffer,
                scales_offset,
                &biases_buffer,
                biases_offset,
                &output_buffer,
                batch,
                in_dim,
                *out_dim,
                *packed_cols,
                groups,
            )?;
        } else if aligned_weights && can_use_fast_affine_qmv_u8(batch, in_dim, weight) {
            trace_dispatch_path("standalone_qmv_u8", batch, *out_dim, in_dim);
            let fast_dims = [
                checked_u32(*out_dim, "fast u8 out_dim")?,
                checked_u32(in_dim, "fast u8 in_dim")?,
                checked_u32(*packed_cols, "fast u8 packed_cols")?,
                checked_u32(groups, "fast u8 groups")?,
            ];
            let fast_dims_buffer = self.buffer_from_u32(&fast_dims, "fast_u8_dims")?;
            owned_buffers.push(fast_dims_buffer.clone());
            let pipeline = match weight.group_size() == FAST_QMV_GROUP_SIZE {
                true => &self.affine_qmv_fast_aligned_u8_gs64_f32,
                false => &self.affine_qmv_fast_aligned_u8_gs128_f32,
            };
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(&lhs_buffer), 0);
            encoder.set_buffer(1, Some(&packed_buffer), packed_offset);
            encoder.set_buffer(2, Some(&scales_buffer), scales_offset);
            encoder.set_buffer(3, Some(&biases_buffer), biases_offset);
            encoder.set_buffer(4, Some(&output_buffer), 0);
            encoder.set_buffer(5, Some(&fast_dims_buffer), 0);
            profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(
                    checked_nsuint(batch, "batch")?,
                    checked_nsuint(out_dim.div_ceil(8), "fast u8 out groups")?,
                    1,
                ),
                MTLSize::new(64, 1, 1),
            );
            post_dispatch_barrier(encoder);
        } else {
            trace_dispatch_path("affine_matmul_rhs_t_u32_f32", batch, *out_dim, in_dim);
            encoder.set_compute_pipeline_state(&self.affine_matmul_rhs_t_u32_f32);
            encoder.set_buffer(0, Some(&lhs_buffer), 0);
            encoder.set_buffer(1, Some(&packed_buffer), packed_offset);
            encoder.set_buffer(2, Some(&scales_buffer), scales_offset);
            encoder.set_buffer(3, Some(&biases_buffer), biases_offset);
            encoder.set_buffer(4, Some(&output_buffer), 0);
            encoder.set_buffer(5, Some(&dims_buffer), 0);
            encoder.set_buffer(6, Some(&quant_buffer), 0);
            let threads_per_group = self.qmv_thread_group_size(&self.affine_matmul_rhs_t_u32_f32);
            profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(
                    checked_nsuint(*out_dim, "out_dim")?,
                    checked_nsuint(batch, "batch")?,
                    1,
                ),
                MTLSize::new(threads_per_group, 1, 1),
            );
            post_dispatch_barrier(encoder);
        }
        encoder_guard.end();
        commit_and_wait(command_buffer)?;

        let output = read_f32_buffer(&output_buffer, output_len)?;
        Tensor::from_vec(vec![batch, *out_dim], output)
    }

    /// Projette `N` couches linéaires indépendantes sur la même entrée dans une
    /// seule commande ; chaque projection garde son propre noyau, donc les
    /// mêmes octets qu'une projection seule.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si une projection porte un biais ou si les dimensions
    /// sont incompatibles avec l'entrée.
    pub(crate) fn project_biasless<const N: usize>(
        &self,
        input: &Tensor,
        linears: [&Linear; N],
    ) -> Result<[Tensor; N]> {
        for linear in linears {
            ensure_biasless(linear, "projection")?;
        }
        let (batch, in_dim) = input.as_matrix()?;
        let input_buffer = self.upload_f32_buffer(input.data(), "project_input")?;
        // Un label par sortie : le scratch est indexé par label et taille, deux
        // sorties de même forme partageraient sinon le même buffer.
        const LABELS: [&str; 4] = [
            "project_out0",
            "project_out1",
            "project_out2",
            "project_out3",
        ];
        const { assert!(N <= 4, "au plus 4 projections") };
        let mut outputs = Vec::with_capacity(N);
        for (linear, label) in linears.iter().zip(LABELS) {
            let out_dim = linear_out_dim(linear.weight())?;
            let buffer = self.new_f32_buffer(checked_len(batch, out_dim, "project out")?, label)?;
            outputs.push((out_dim, buffer));
        }
        let mut owned_buffers = Vec::new();
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        for (linear, (_, buffer)) in linears.iter().zip(&outputs) {
            self.encode_matmul_weight(
                encoder,
                &mut owned_buffers,
                &input_buffer,
                batch,
                in_dim,
                linear.weight(),
                buffer,
            )?;
        }
        encoder_guard.end();
        commit_and_wait(command_buffer)?;
        let tensors = outputs
            .iter()
            .map(|(out_dim, buffer)| {
                Tensor::from_vec(
                    vec![batch, *out_dim],
                    read_f32_buffer(buffer, batch * out_dim)?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        tensors
            .try_into()
            .map_err(|_| InferError::Dimension("projections: nombre de sorties".to_string()))
    }

    /// Encode un matmul `[batch,in_dim] · weightᵀ` (dense ou quantifié) vers
    /// `output_buffer` résident, sans commit ni readback. Exposé `pub(crate)` pour
    /// le chaînage des projections résidentes (prefill, attention, MoE, lm_head,
    /// decode résident).
    pub(crate) fn encode_matmul_weight(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<metal::Buffer>,
        lhs_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        weight: &LinearWeight,
        output_buffer: &BufferRef,
    ) -> Result<usize> {
        self.encode_matmul_weight_inner(
            encoder,
            owned_buffers,
            lhs_buffer,
            batch,
            in_dim,
            weight,
            output_buffer,
            false,
        )
    }

    /// Résout les buffers Metal d'un poids linéaire une fois par session résidente.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la forme du poids est invalide ou si la création du
    /// buffer Metal échoue.
    pub(crate) fn resolve_linear_weight_buffers(
        &self,
        weight: &LinearWeight,
        label: &'static str,
    ) -> Result<MetalLinearWeightBuffers> {
        match weight {
            LinearWeight::MicroScaled(weight) => Ok(MetalLinearWeightBuffers::MicroScaled(
                self.resolve_micro(weight)?,
            )),
            LinearWeight::DenseShared(weight) => Ok(MetalLinearWeightBuffers::Dense {
                rhs: weight.buffer().clone(),
                rhs_bf16: None,
                out_dim: weight.shape()[0],
                in_dim: weight.shape()[1],
            }),
            LinearWeight::DenseBf16(weight) => Ok(MetalLinearWeightBuffers::DenseBf16 {
                rhs: weight.buffer().clone(),
                out_dim: weight.shape()[0],
                in_dim: weight.shape()[1],
            }),
            LinearWeight::Dense(weight) => {
                let (out_dim, in_dim) = weight.as_matrix()?;
                Ok(MetalLinearWeightBuffers::Dense {
                    rhs: self.cached_buffer_from_f32(weight.data(), label)?,
                    rhs_bf16: None,
                    out_dim,
                    in_dim,
                })
            }
            LinearWeight::AffineQuantized(weight) => {
                let [out_dim, in_dim] = weight.shape() else {
                    return Err(InferError::Dimension(format!(
                        "poids Metal quantifié attendu rang 2, reçu {:?}",
                        weight.shape()
                    )));
                };
                let [packed_rows, packed_cols] = weight.packed_shape() else {
                    return Err(InferError::Dimension(format!(
                        "packed_shape Metal attendu rang 2, reçu {:?}",
                        weight.packed_shape()
                    )));
                };
                if *packed_rows != *out_dim {
                    return Err(InferError::Dimension(format!(
                        "packed_rows={packed_rows} incompatible avec out_dim={out_dim}"
                    )));
                }
                let groups = in_dim
                    .checked_div(weight.group_size())
                    .ok_or_else(|| InferError::Metal("group_size quantifié nul".to_string()))?;
                Ok(MetalLinearWeightBuffers::AffineQuantized {
                    packed: self.cached_affine_packed(weight, label)?,
                    packed_offset: affine_packed_offset(weight)?,
                    scales: self.cached_affine_scales(weight, label)?,
                    scales_offset: affine_scales_offset(weight)?,
                    biases: self.cached_affine_biases(weight, label)?,
                    biases_offset: affine_biases_offset(weight)?,
                    out_dim: *out_dim,
                    in_dim: *in_dim,
                    packed_cols: *packed_cols,
                    group_size: weight.group_size(),
                    bits: weight.bits(),
                    groups,
                })
            }
        }
    }

    /// Vrai si une concaténation copierait des poids déjà adossés au stockage
    /// single-copy (check STRUCTUREL pur). Utilisé tel quel pour les PETITES
    /// paires (in_proj_a/b : la fusion vaut <1 % de decode, le split sur vues
    /// est gratuit et déterministe).
    pub(crate) fn concat_would_duplicate_affine_storage(&self, weights: &[&LinearWeight]) -> bool {
        weights.len() > 1
            && weights.iter().any(|weight| {
                matches!(weight, LinearWeight::DenseBf16(_))
                    || weight.affine_quantized().is_some_and(|weight| {
                        weight.scales_metal_view().is_some() && weight.biases_metal_view().is_some()
                    })
            })
    }

    /// Variante ADAPTATIVE pour la GROSSE concat qkv+z (même politique VRAM que
    /// le cache concat MTP) : la concat fusée duplique les poids single-copy en
    /// GPU (~+1 Go dense) mais vaut ~10 % de decode (mesuré 35,5 → 32,0 en
    /// split forcé). Grosse RAM → concat (vitesse) ; budget VRAM tendu → split
    /// sur les vues storage (mémoire) — byte-identique dans les deux cas.
    /// Les matrices denses bf16 gardent les vues dès que le site permet le split.
    pub(crate) fn concat_duplication_worth_avoiding(&self, weights: &[&LinearWeight]) -> bool {
        weights
            .iter()
            .any(|w| matches!(w, LinearWeight::DenseBf16(_)))
            || self.concat_would_duplicate_affine_storage(weights)
                && !(self.preserving_weight_caches() || self.concat_cache_within_vram_budget())
    }

    /// Résout (et mémoïse) la concaténation de poids linéaires en un buffer Metal.
    ///
    /// Le buffer concaténé est une fonction pure des poids sources (invariants
    /// sur la vie du process) : mémoïsé par la suite des identités sources, il
    /// n'est bâti qu'une fois (upload compris) puis partagé entre générations.
    /// C'était le poste dominant du setup MTP (concat re-payé à chaque
    /// génération) ; le cache le ramène à un clone de poignée `metal::Buffer`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si les poids sont incompatibles ou si l'upload échoue.
    pub(crate) fn resolve_concat_linear_weight_buffers(
        &self,
        weights: &[&LinearWeight],
        label: &'static str,
    ) -> Result<MetalLinearWeightBuffers> {
        // Coupe-circuit : le rebuild par génération reste accessible pour l'A/B
        // et le repli prod. Le comportement est byte-identique (cache ⇒ mêmes
        // octets ; verdict `Incompatible` ⇒ même repli split).
        let cache_enabled = crate::runtime_flags::resident_concat_cache_enabled()
            || self.preserving_weight_caches();
        let key = cache_enabled.then(|| concat_weight_key(weights)).flatten();
        // Court-circuit : un hit ne re-concatène ni ne ré-upload rien. Un buffer
        // clone partage le même `MTLBuffer` (compté par référence) ; un verdict
        // `Incompatible` renvoie l'erreur de dimension sans recopie partielle.
        // Byte-identique dans les deux cas (issue invariante des poids).
        if let Some(key) = key.as_ref() {
            let cache = self.concat_buffers.lock().map_err(|_| {
                InferError::Metal(format!("cache concat Metal empoisonné: {label}"))
            })?;
            match cache.get(key) {
                Some(ConcatCacheEntry::Buffers(buffers)) => return Ok(buffers.clone()),
                Some(ConcatCacheEntry::Incompatible) => {
                    return Err(InferError::Dimension(format!(
                        "{label}: poids concat incompatibles (mémoïsé)"
                    )));
                }
                None => {}
            }
        }
        let concat_started = std::time::Instant::now();
        let result = self.resolve_concat_linear_weight_buffers_inner(weights, label);
        use std::sync::atomic::Ordering;
        CONCAT_PROFILE_US.fetch_add(
            u64::try_from(concat_started.elapsed().as_micros()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        CONCAT_PROFILE_COUNT.fetch_add(1, Ordering::Relaxed);
        // Ne mémoïse que les issues INVARIANTES : succès (buffer) et incompatibilité
        // structurelle (`Dimension`). Toute autre erreur (upload Metal, etc.) peut
        // être transitoire → on la propage sans la cacher.
        let entry = match &result {
            Ok(buffers) => Some(ConcatCacheEntry::Buffers(buffers.clone())),
            Err(InferError::Dimension(_)) => Some(ConcatCacheEntry::Incompatible),
            Err(_) => None,
        };
        // Gate budget VRAM sur la RÉTENTION du buffer fusionné (les ~2,4 Go du 27B) :
        // ne le retenir que s'il reste de la marge sous le working-set recommandé,
        // sinon on le rebâtit à la prochaine génération (transitoire, aucun OOM ni
        // pression sur le KV cache / STT / TTS). Le marqueur d'incompatibilité (sans
        // donnée GPU) est toujours mémoïsé pour éviter de ré-échouer.
        let retain = match &entry {
            Some(ConcatCacheEntry::Buffers(_)) => {
                self.preserving_weight_caches() || self.concat_cache_within_vram_budget()
            }
            _ => true,
        };
        if let (Some(key), Some(entry)) = (key, entry) {
            if retain {
                let mut cache = self.concat_buffers.lock().map_err(|_| {
                    InferError::Metal(format!("cache concat Metal empoisonné: {label}"))
                })?;
                cache.insert(key, entry);
            }
        }
        result
    }

    /// Réutilise les blocs QKV et z d'un concat complet déjà retenu.
    /// Les vues existantes gardent le même dispatch ; convertir un poids CPU
    /// ici changerait la sélection concat/split et l'arrondi de ses affines.
    pub(crate) fn retained_linear_attn_qkv_z_aliases(
        &self,
        weights: LinearAttnResidentWeights<'_>,
    ) -> Result<Option<(AffineQuantizedTensor, AffineQuantizedTensor)>> {
        if !linear_full_concat_enabled() {
            return Ok(None);
        }
        let Some(qkv) = weights.in_proj_qkv.weight().affine_quantized() else {
            return Ok(None);
        };
        let Some(z) = weights.in_proj_z.weight().affine_quantized() else {
            return Ok(None);
        };
        if [qkv, z].iter().any(|weight| {
            [
                weight.packed_metal_view(),
                weight.scales_metal_view(),
                weight.biases_metal_view(),
            ]
            .iter()
            .any(|view| !matches!(view, Some((_, 0))))
        }) {
            return Ok(None);
        }
        let sources = [
            weights.in_proj_qkv.weight(),
            weights.in_proj_z.weight(),
            weights.in_proj_b.weight(),
            weights.in_proj_a.weight(),
        ];
        let Some(key) = concat_weight_key(&sources) else {
            return Ok(None);
        };
        let concats = self.concat_buffers.lock().map_err(|_| {
            InferError::Metal("cache concat Metal empoisonné: alias QKV".to_string())
        })?;
        let Some(ConcatCacheEntry::Buffers(MetalLinearWeightBuffers::AffineQuantized {
            packed,
            packed_offset: 0,
            scales,
            scales_offset: 0,
            biases,
            biases_offset: 0,
            ..
        })) = concats.get(&key)
        else {
            return Ok(None);
        };
        // Les offsets des vues sont en éléments (u32 / bf16), ceux de Metal
        // en octets. Les tailles du préfixe évitent toute hypothèse de group_size.
        let packed_start = qkv.packed_len();
        let scales_start = qkv.scales_len();
        let biases_start = qkv.biases_len();
        if !AffineMatmulKernel::QmmNaFusedTiledU4.supports_offsets(
            byte_len::<u32>(packed_start)?,
            byte_len::<u16>(scales_start)?,
            byte_len::<u16>(biases_start)?,
        ) {
            return Ok(None);
        }
        // Les vues conservent les longueurs propres à QKV/z. Les kernels bornent
        // leurs lectures par N/K (tuiles u4 : K % 64, lecture uint4 de 32 poids),
        // jamais par la longueur du buffer concat qui inclut aussi b/a.
        // Valider les six vues sur des clones avant de toucher aux caches ou aux
        // propriétaires : une erreur laisse QKV et z intacts, identités comprises.
        let mut alias = qkv.clone();
        alias.set_packed_metal_view(packed.clone(), 0)?;
        alias.set_affine_metal_views(scales.clone(), 0, biases.clone(), 0)?;
        let mut z_alias = z.clone();
        z_alias.set_packed_metal_view(packed.clone(), packed_start)?;
        z_alias.set_affine_metal_views(
            scales.clone(),
            scales_start,
            biases.clone(),
            biases_start,
        )?;
        let mut cached = self.weight_buffers.lock().map_err(|_| {
            InferError::Metal("cache poids Metal empoisonné: alias QKV".to_string())
        })?;
        for (key, buffer) in cached.iter_mut() {
            if let MetalBufferSource::Affine { weight_id, part } = key.source {
                if weight_id == qkv.weight_id() || weight_id == z.weight_id() {
                    *buffer = match part {
                        AffineWeightPart::Packed => packed.clone(),
                        AffineWeightPart::Scales => scales.clone(),
                        AffineWeightPart::Biases => biases.clone(),
                    };
                }
            }
        }
        Ok(Some((alias, z_alias)))
    }

    /// Vrai si le concat de `weights` sert sans reconstruction à chaque appel :
    /// déjà mémoïsé, ou bâtissable depuis des données CPU encore présentes et
    /// retenu ensuite. Après libération des poids CPU, un concat absent du cache
    /// ne peut plus être bâti.
    pub(super) fn concat_reusable(&self, weights: &[&LinearWeight]) -> bool {
        let cache_enabled = crate::runtime_flags::resident_concat_cache_enabled()
            || self.preserving_weight_caches();
        cache_enabled
            && (self.concat_cached(weights)
                || ((self.preserving_weight_caches() || self.concat_cache_within_vram_budget())
                    && weights.iter().all(|weight| {
                        weight
                            .affine_quantized()
                            .is_none_or(AffineQuantizedTensor::cpu_data_available)
                    })))
    }

    /// Vrai si le concat de `weights` est déjà mémoïsé (rien à allouer).
    fn concat_cached(&self, weights: &[&LinearWeight]) -> bool {
        let Some(key) = concat_weight_key(weights) else {
            return false;
        };
        self.concat_buffers
            .lock()
            .is_ok_and(|cache| matches!(cache.get(&key), Some(ConcatCacheEntry::Buffers(_))))
    }

    /// Vrai si la copie concaténée de `weights` tient dans le budget VRAM,
    /// nouvelle allocation comprise, y compris quand les caches de poids sont
    /// préservés : déjà mémoïsée, ou bâtissable depuis les données CPU avec
    /// `allocation courante + octets de la copie` sous le budget.
    pub(crate) fn concat_copy_fits_vram_budget(&self, weights: &[&LinearWeight]) -> bool {
        if self.concat_cached(weights) {
            return true;
        }
        let Some(bytes) = concat_copy_bytes(weights) else {
            return false;
        };
        self.concat_vram_budget().is_none_or(|budget| {
            self.device.current_allocated_size().saturating_add(bytes) < budget
        })
    }

    /// Renvoie `true` s'il reste de la marge VRAM pour retenir un buffer concat.
    ///
    /// Réutilise le working-set recommandé du device : au-delà de
    /// [`CONCAT_CACHE_VRAM_FRACTION`] de l'allocation courante, on cesse de retenir
    /// les fusions (rebuild par génération) — cache adaptatif, plein sur grosse RAM,
    /// dégradé sans OOM sur machine tendue.
    fn concat_cache_within_vram_budget(&self) -> bool {
        self.concat_vram_budget()
            .is_none_or(|budget| self.device.current_allocated_size() < budget)
    }

    /// Budget VRAM des concats en octets ; `None` si le device n'annonce pas
    /// de working-set recommandé.
    fn concat_vram_budget(&self) -> Option<u64> {
        let recommended = self.device.recommended_max_working_set_size();
        if recommended == 0 {
            return None;
        }
        #[cfg(test)]
        if let Some(fraction) = CONCAT_VRAM_FRACTION_TEST_OVERRIDE.with(std::cell::Cell::get) {
            return Some((recommended as f64 * fraction) as u64);
        }
        // Fraction ajustable par machine (`SARAGOSSA_RUST_CONCAT_CACHE_VRAM_FRACTION`) ;
        // valeur hors ]0, +∞[ ignorée → défaut `CONCAT_CACHE_VRAM_FRACTION`.
        let fraction = crate::runtime_flags::env_var("SARAGOSSA_RUST_CONCAT_CACHE_VRAM_FRACTION")
            .and_then(|value| value.trim().parse::<f64>().ok())
            .filter(|value| value.is_finite() && *value > 0.0)
            .unwrap_or(CONCAT_CACHE_VRAM_FRACTION);
        Some((recommended as f64 * fraction) as u64)
    }

    fn resolve_concat_linear_weight_buffers_inner(
        &self,
        weights: &[&LinearWeight],
        label: &'static str,
    ) -> Result<MetalLinearWeightBuffers> {
        let Some(first) = weights.first() else {
            return Err(InferError::Dimension(format!(
                "{label}: liste de poids vide"
            )));
        };
        match first {
            LinearWeight::MicroScaled(first_weight) => {
                let mode = first_weight.mode();
                let in_dim = first_weight.shape()[1];
                let mut rows = 0usize;
                let mut packed = Vec::new();
                let mut scales = Vec::new();
                for weight in weights {
                    let LinearWeight::MicroScaled(weight) = weight else {
                        return Err(InferError::Dimension(
                            "concat micro avec stockage différent".into(),
                        ));
                    };
                    if weight.mode() != mode || weight.shape()[1] != in_dim {
                        return Err(InferError::Dimension("concat micro incompatible".into()));
                    }
                    rows = rows
                        .checked_add(weight.shape()[0])
                        .ok_or_else(|| InferError::Shape("concat micro trop grande".into()))?;
                    packed.extend_from_slice(weight.packed());
                    scales.extend_from_slice(weight.scales());
                }
                Ok(MetalLinearWeightBuffers::MicroScaled(
                    micro::MicroWeightBuffers {
                        packed: self.buffer_from_u32(&packed, label)?,
                        scales: self.buffer_from_slice(&scales, label)?,
                        out_dim: rows,
                        in_dim,
                        mode,
                    },
                ))
            }
            LinearWeight::DenseBf16(first_weight) => {
                // Certains sites exigent encore une concat : la copie reste bf16
                // et le vecteur temporaire disparaît après l'upload partagé.
                let in_dim = first_weight.shape()[1];
                let mut out_dim = 0usize;
                let mut data = Vec::new();
                for weight in weights {
                    let LinearWeight::DenseBf16(weight) = weight else {
                        return Err(InferError::Dimension(format!(
                            "{label}: mélange de stockages"
                        )));
                    };
                    if weight.shape()[1] != in_dim {
                        return Err(InferError::Dimension(format!(
                            "{label}: in_dim incompatible"
                        )));
                    }
                    out_dim = out_dim.checked_add(weight.shape()[0]).ok_or_else(|| {
                        InferError::Dimension(format!("{label}: out_dim concat déborde"))
                    })?;
                    data.extend_from_slice(weight.data());
                }
                Ok(MetalLinearWeightBuffers::DenseBf16 {
                    rhs: self.buffer_from_slice(&data, label)?,
                    out_dim,
                    in_dim,
                })
            }
            LinearWeight::Dense(_) | LinearWeight::DenseShared(_) => {
                let &[_, in_dim] = first.shape() else {
                    return Err(InferError::Dimension(format!(
                        "{label}: matrice dense attendue"
                    )));
                };
                let mut out_dim = 0usize;
                let mut sources = Vec::with_capacity(weights.len());
                for weight in weights {
                    let (shape, values) = match weight {
                        LinearWeight::Dense(weight) => (weight.shape(), weight.data()),
                        LinearWeight::DenseShared(weight) => (weight.shape(), weight.data()),
                        _ => {
                            return Err(InferError::Dimension(format!(
                                "{label}: mélange dense/quantifié non supporté"
                            )))
                        }
                    };
                    let &[rows, cols] = shape else {
                        return Err(InferError::Dimension(format!(
                            "{label}: matrice dense attendue"
                        )));
                    };
                    if cols != in_dim {
                        return Err(InferError::Dimension(format!(
                            "{label}: in_dim incompatible {cols} != {in_dim}"
                        )));
                    }
                    out_dim = out_dim.checked_add(rows).ok_or_else(|| {
                        InferError::Dimension(format!("{label}: out_dim concat déborde"))
                    })?;
                    if checked_len(rows, cols, "concat dense")? != values.len() {
                        return Err(InferError::Shape(format!(
                            "{label}: données denses absentes"
                        )));
                    }
                    sources.push(values);
                }
                let len = checked_len(out_dim, in_dim, "concat dense")?;
                let rhs = self.weight_buffer_f32_with(len, |data| {
                    let mut start = 0;
                    for source in sources {
                        data[start..start + source.len()].copy_from_slice(source);
                        start += source.len();
                    }
                    Ok(())
                })?;
                Ok(MetalLinearWeightBuffers::Dense {
                    rhs,
                    rhs_bf16: None,
                    out_dim,
                    in_dim,
                })
            }
            LinearWeight::AffineQuantized(first_weight) => {
                let [_, in_dim] = first_weight.shape() else {
                    return Err(InferError::Dimension(format!(
                        "{label}: poids quantifié attendu rang 2, reçu {:?}",
                        first_weight.shape()
                    )));
                };
                let [_, packed_cols] = first_weight.packed_shape() else {
                    return Err(InferError::Dimension(format!(
                        "{label}: packed_shape attendu rang 2, reçu {:?}",
                        first_weight.packed_shape()
                    )));
                };
                let group_size = first_weight.group_size();
                let bits = first_weight.bits();
                let groups = in_dim
                    .checked_div(group_size)
                    .ok_or_else(|| InferError::Metal(format!("{label}: group_size nul")))?;
                let mut out_dim = 0usize;
                let mut packed = Vec::new();
                let mut scales = Vec::new();
                let mut biases = Vec::new();
                for weight in weights {
                    let LinearWeight::AffineQuantized(weight) = weight else {
                        return Err(InferError::Dimension(format!(
                            "{label}: mélange dense/quantifié non supporté"
                        )));
                    };
                    let [rows, cols] = weight.shape() else {
                        return Err(InferError::Dimension(format!(
                            "{label}: poids quantifié attendu rang 2, reçu {:?}",
                            weight.shape()
                        )));
                    };
                    let [packed_rows, cols_packed] = weight.packed_shape() else {
                        return Err(InferError::Dimension(format!(
                            "{label}: packed_shape attendu rang 2, reçu {:?}",
                            weight.packed_shape()
                        )));
                    };
                    if *cols != *in_dim
                        || cols_packed != packed_cols
                        || weight.group_size() != group_size
                        || weight.bits() != bits
                    {
                        return Err(InferError::Dimension(format!(
                            "{label}: poids concat incompatibles cols={cols}/{in_dim} packed_cols={cols_packed}/{packed_cols} group_size={}/{} bits={}/{}",
                            weight.group_size(),
                            group_size,
                            weight.bits(),
                            bits
                        )));
                    }
                    if packed_rows != rows {
                        return Err(InferError::Dimension(format!(
                            "{label}: packed_rows={packed_rows} incompatible avec rows={rows}"
                        )));
                    }
                    out_dim = out_dim.checked_add(*rows).ok_or_else(|| {
                        InferError::Dimension(format!("{label}: out_dim concat déborde"))
                    })?;
                    packed.extend_from_slice(weight.packed_data());
                    scales.extend_from_slice(weight.scales_f32().as_ref());
                    biases.extend_from_slice(weight.biases_f32().as_ref());
                }
                Ok(MetalLinearWeightBuffers::AffineQuantized {
                    packed: self.buffer_from_slice(&packed, label)?,
                    packed_offset: 0,
                    scales: self.buffer_from_f32_as_bf16(&scales, label)?,
                    scales_offset: 0,
                    biases: self.buffer_from_f32_as_bf16(&biases, label)?,
                    biases_offset: 0,
                    out_dim,
                    in_dim: *in_dim,
                    packed_cols: *packed_cols,
                    group_size,
                    bits,
                    groups,
                })
            }
        }
    }
}

/// Plancher de lignes du GEMM NA bf16. En dessous (decode, vérification
/// spéculative), le qmv garde son résultat par ligne indépendant du batch, ce
/// qui préserve l'identité vérification/AR ; au-dessus (prefill), relire le
/// poids par ligne bornait le débit à ~20 tok/s sur un 27B BF16.
/// `SARAGOSSA_RUST_DENSE_BF16_GEMM_MIN_BATCH` (diagnostic seulement, de 1 à
/// 64) abaisse le plancher pour mesurer le GEMM sur peu de lignes ; hors de
/// cette plage, le plancher reste 64. L'alignement automatique des reprises
/// (`runtime_flags::prefix_align_for_model`) suppose le plancher de 64.
pub(crate) const DENSE_BF16_GEMM_MIN_BATCH: usize = 64;

fn dense_bf16_gemm_min_batch() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_DENSE_BF16_GEMM_MIN_BATCH")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|min| (1..=DENSE_BF16_GEMM_MIN_BATCH).contains(min))
            .unwrap_or(DENSE_BF16_GEMM_MIN_BATCH)
    })
}

/// Prédicat du GEMM bf16 à un produit (`gemm_nax_bf16_nt_bn128`), hors
/// disponibilité du pipeline ; partagé avec le MLP bf16 fusionné.
pub(super) fn uses_dense_bf16_gemm_x1(batch: usize, in_dim: usize, out_dim: usize) -> bool {
    (crate::runtime_flags::decision_gemm_bf16_enabled()
        || crate::runtime_flags::dense_bf16_gemm_x1_enabled())
        && out_dim.is_multiple_of(128)
        && can_use_dense_bf16_gemm(batch, in_dim, out_dim)
}

fn can_use_dense_bf16_gemm(batch: usize, in_dim: usize, out_dim: usize) -> bool {
    batch >= dense_bf16_gemm_min_batch()
        && in_dim.is_multiple_of(64)
        && out_dim.is_multiple_of(64)
        && crate::runtime_flags::dense_bf16_gemm_enabled()
}

#[cfg(test)]
mod cache_key_tests {
    use super::*;

    #[test]
    fn affine_concat_key_survives_cpu_payload_release() {
        let scales = Tensor::from_vec(vec![1, 1], vec![0.5]).expect("invariant: scales valides");
        let biases = Tensor::from_vec(vec![1, 1], vec![0.0]).expect("invariant: biases valides");
        let affine = AffineQuantizedTensor::new(&[1, 1], vec![0x7654_3210], scales, biases, 8, 4)
            .expect("invariant: poids affine valide");
        let mut weight = LinearWeight::AffineQuantized(affine);
        let before = concat_weight_key(&[&weight]).expect("invariant: clé non vide");

        let mut released = Vec::new();
        weight.release_affine_cpu_data(&mut released);
        let after = concat_weight_key(&[&weight]).expect("invariant: clé non vide");

        assert_eq!(before, after);
        assert_eq!(released.len(), 1);
    }
}
