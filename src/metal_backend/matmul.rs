//! Metal matmuls and linear weight resolution.

use super::matmul_select::{select_u6_matmul_kernel, AffineMatmulKernel};
use super::ops::linear::projection;
use super::*;

// Phase 2 instrumentation (byte-id, outside the prod path): cumulated time spent
// re-concatenating the linear weights (qkv, linear-attn), not memoized and so
// paid again at each generation. Read and reset by the MTP setup trace.
static CONCAT_PROFILE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CONCAT_PROFILE_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fraction of the recommended Metal working set beyond which we stop retaining
/// the fused concat buffers (adaptive cache, see `concat_cache_within_vram_budget`).
/// Below it: full cache (setup ~3.5 ms). Beyond it: rebuild per generation, no OOM.
const CONCAT_CACHE_VRAM_FRACTION: f64 = 0.85;

/// Returns then resets `(cumulated micros, number of rebuilds)` of non-memoized
/// weight concats. A rebuild = a cache miss that re-concatenated/re-uploaded
/// (hits are not counted): the MTP setup trace reads it to quantify the
/// remaining recurring cost.
#[cfg(gpu_metal)]
pub(crate) fn take_concat_profile() -> (u64, u64) {
    use std::sync::atomic::Ordering;
    (
        CONCAT_PROFILE_US.swap(0, Ordering::Relaxed),
        CONCAT_PROFILE_COUNT.swap(0, Ordering::Relaxed),
    )
}

/// Returns the stable identity of a linear weight for the Metal caches.
fn linear_weight_id(weight: &LinearWeight) -> LinearWeightId {
    match weight {
        LinearWeight::Dense(tensor) => LinearWeightId::Dense(tensor.data().as_ptr().addr()),
        LinearWeight::MicroScaled(tensor) => LinearWeightId::Affine(tensor.weight_id()),
        LinearWeight::DenseShared(tensor) => LinearWeightId::Dense(tensor.data().as_ptr().addr()),
        LinearWeight::DenseBf16(tensor) => LinearWeightId::Dense(tensor.data().as_ptr().addr()),
        LinearWeight::AffineQuantized(weight) => LinearWeightId::Affine(weight.weight_id()),
    }
}

/// Bytes of the buffer that the concatenation of `weights` would build (u32
/// packs, bf16 scales and biases; f32 in dense). `None` if the CPU data of a
/// quantized weight is released (concat impossible) or if the count overflows.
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
    // Per thread: a test constrains the budget without disturbing the others.
    static CONCAT_VRAM_FRACTION_TEST_OVERRIDE: std::cell::Cell<Option<f64>> =
        const { std::cell::Cell::new(None) };
}

/// Forces the VRAM budget fraction of the concats on this thread for the
/// duration of `run`, to test the fallback under a constrained budget.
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

/// Builds the cache key of a concatenation: the ordered sequence of the source
/// identities. `None` if the list is empty (the call will fail anyway), so a
/// degenerate entry is never memoized.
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

/// Enables the bf16 GEMM path of the Whisper encoder (matmul2d Neural Accelerators)
/// by default if available. `SARAGOSSA_STT_F32=1` forces the old f32 path;
/// `SARAGOSSA_STT_BF16=0` also keeps a kill-switch compatible with the old benches.
/// bf16-input / f32 accumulation.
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

/// Whisper decode attention projections (q, k, v, o, cross q and o) on the
/// bf16 weights of the decode QMV. Opt-in `SARAGOSSA_STT_DEC_ATTN_BF16=1`: the bf16
/// rounding of the weights changes the logits; default OFF (f32, unchanged).
#[cfg(any(feature = "stt", feature = "diar"))]
pub(crate) fn whisper_decode_attn_bf16_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        whisper_decode_bf16_qmv_enabled() && crate::runtime_flags::stt_dec_attn_bf16()
    })
}

/// Enables the Whisper decode QMV with row-major bf16 weights for the M=1
/// projections where the microbench shows a gain. `SARAGOSSA_STT_F32=1` forces the f32 path.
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
    reason = "Metal encoding wrappers: buffers, dimensions and offsets stay explicit"
)]
impl MetalExecutor {
    /// Multiplies `input` by the transpose of the logical dense weight `[out,in]`.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions are incompatible or if Metal fails.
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
        let output_len = checked_len(batch, out_dim, "Metal matmul output")?;
        let output_buffer = self.device.new_buffer(
            byte_len::<f32>(output_len)?,
            MTLResourceOptions::StorageModeShared,
        );
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        if self.shared_linear() {
            projection::encode_standalone_dense(
                self,
                encoder,
                [&lhs_buffer, &rhs_buffer, &output_buffer],
                LinearLayout::rhs_t(batch, in_dim, out_dim),
                false,
            )?;
        } else {
            let dims = [
                checked_u32(batch, "batch")?,
                checked_u32(out_dim, "out_dim")?,
                checked_u32(in_dim, "in_dim")?,
            ];
            let dims_buffer = self.buffer_from_u32(&dims, "dims")?;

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
        }
        encoder_guard.end();
        commit_and_wait(command_buffer)?;

        let output = read_f32_buffer(&output_buffer, output_len)?;
        Tensor::from_vec(vec![batch, out_dim], output)
    }

    /// Encodes the dense **qmv** matmul `out = lhs · rhs^T` into a SHARED encoder
    /// (resident buffers, zero readback): core of [`Self::matmul_rhs_t_dense`]
    /// reused by resident decode. SAME kernel `dense_matmul_rhs_t_f32`, so
    /// byte-identical to per-op decode (which goes through `matmul_rhs_t_dense`
    /// with batch=1). `out` can be bound at an offset (in-place KV append).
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

    /// Same f32 qmv (or explicitly requested tiled GEMM) as the CPU weight.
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
                "incompatible shared f32 matmul".into(),
            ));
        }
        let lhs = self.upload_f32_buffer(input.data(), "input")?;
        let len = checked_len(batch, out_dim, "shared f32 matmul output")?;
        let out = self
            .device
            .new_buffer(byte_len::<f32>(len)?, MTLResourceOptions::StorageModeShared);
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        if self.shared_linear() {
            projection::encode_standalone_dense(
                self,
                encoder,
                [&lhs, weight.buffer(), &out],
                LinearLayout::rhs_t(batch, in_dim, out_dim),
                tiled,
            )?;
        } else if tiled && batch > 1 {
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
        encoder: impl DispatchEncoder,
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
        // NOTE: single-product bf16 GEMM (activation rounded once to bf16)
        // for the decision models and, by default, the layers of the resident
        // prefill of a dense bf16 Qwen LLM (`DenseBf16X1Scope`); elsewhere
        // (decode, verification, MTP head, drafter, Gemma, quantized models)
        // hi + lo. KL of the 27B BF16 in docs/perf/prefill-bf16.md.
        let x1 = if self.shared_linear() {
            projection::bf16_x1(
                self.na_gemm_bf16_nt_bn128.as_ref(),
                LinearLayout::rhs_t(batch, in_dim, out_dim),
            )
        } else {
            self.na_gemm_bf16_nt_bn128
                .as_ref()
                .filter(|_| uses_dense_bf16_gemm_x1(batch, in_dim, out_dim))
        };
        if let Some(pso) = x1 {
            // NOTE: bf16 MxK scratch cached by length: one buffer per distinct
            // K (5120, 6144, 17408 on the 27B), i.e. 2*M*K bytes,
            // 142 MB for the down_proj at 4096 rows and 285 MB at 8192.
            let len = checked_len(batch, in_dim, "single-product bf16 GEMM A bf16")?;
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

    /// bf16 matmul2d `C[M,N] = A[M,K]·B[N,K]^T`, A already in bf16, N%128=0.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal dispatch: pipeline, buffers and dimensions stay explicit"
    )]
    pub(super) fn dispatch_dense_bf16_gemm_x1(
        &self,
        encoder: impl DispatchEncoder,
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
        encoder.bind_pipeline(pso)?;
        encoder.set_buffer(0, Some(lhs_bf16), 0);
        encoder.set_buffer(1, Some(rhs), 0);
        encoder.set_buffer(2, Some(out), 0);
        encoder.set_bytes(3, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        encoder.choice(crate::chrome_trace::paths::Choice::Nax);
        encoder.observe(|| trace_dispatch_path("gemm_nax_bf16_nt_bn128", batch, out_dim, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(out_dim / 128, "bf16 gemm out tiles")?,
                checked_nsuint(batch.div_ceil(64), "bf16 gemm batch tiles")?,
                1,
            ),
            MTLSize::new(pso.thread_execution_width().max(1) * 8, 1, 1),
        );
        // Full barrier: the A scratch is rewritten by the next GEMM.
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Dense bf16 b/a projections of the linear attention at prefill: one hi + lo
    /// GEMM (`gemm_nax_bf16_nt_tiled_x2_maskn`) over the concatenation
    /// `[first; second]`, output `[rows, 2*heads]`. `None` without the flag or
    /// outside the shape: the caller keeps its two qmv.
    ///
    /// # Errors
    ///
    /// Returns an error if the concatenation or a dimension fails.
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
                "{label}: bf16 concat expected"
            )));
        };
        let out = self.private_f32_buffer(checked_len(rows, out_dim, label)?, label)?;
        self.encode_dense_bf16_gemm(encoder, pso, input, &rhs, &out, rows, out_dim, in_dim)?;
        Ok(Some(out))
    }

    /// Tiled NA GEMM `C[M,N] = A[M,K]·B[N,K]^T`, A f32 split into hi + lo, B bf16.
    pub(super) fn encode_dense_bf16_gemm(
        &self,
        encoder: impl DispatchEncoder,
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
        encoder.bind_pipeline(pso)?;
        encoder.set_buffer(0, Some(lhs), 0);
        encoder.set_buffer(1, Some(rhs_bf16), 0);
        encoder.set_buffer(2, Some(out), 0);
        encoder.set_bytes(3, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        encoder.choice(crate::chrome_trace::paths::Choice::Nax);
        encoder
            .observe(|| trace_dispatch_path("gemm_nax_bf16_nt_tiled_x2", batch, out_dim, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(64), "bf16 gemm batch tiles")?,
                checked_nsuint(out_dim.div_ceil(64), "bf16 gemm out tiles")?,
                1,
            ),
            MTLSize::new(128, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, out);
        Ok(())
    }

    /// Dense QMV batch>=1 with row-major bf16 weights `[out_dim,in_dim]`.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows or if Metal fails.
    pub(crate) fn encode_dense_qmv_rhs_bf16(
        &self,
        encoder: impl DispatchEncoder,
        lhs: &BufferRef,
        rhs_bf16: &BufferRef,
        out: &BufferRef,
        batch: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        self.encode_dense_qmv_rhs_bf16_at(encoder, lhs, rhs_bf16, out, 0, batch, out_dim, in_dim)
    }

    /// [`Self::encode_dense_qmv_rhs_bf16`] with a write offset (KV append).
    #[expect(clippy::too_many_arguments, reason = "low-level qmv (dims + buffers)")]
    pub(crate) fn encode_dense_qmv_rhs_bf16_at(
        &self,
        encoder: impl DispatchEncoder,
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
        let (stage, rows) = dense_bf16_qmv_layout(batch, in_dim);
        // Weight rows per simdgroup: 1 up to 8 activation rows, 4 beyond, to
        // reuse each loaded activation. Probe
        // `dense_bf16_qmv_rows_variants_probe` (27B, ms, NR = 1 vs NR = 4):
        // gate 17408x5120 R = 5 0.36/0.53, R = 6 0.36/0.58, R = 8 0.47/0.76,
        // R = 9 0.93/0.70; down 5120x17408 R = 6 0.49/0.67; lm_head R = 6
        // 4.7/7.5, R = 9 12.1/6.6. M = 1: gate 0.35, down 0.38, lm_head 4.4.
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
        encoder.bind_pipeline(pipeline)?;
        encoder.set_buffer(0, Some(lhs), 0);
        encoder.set_buffer(1, Some(rhs_bf16), 0);
        encoder.set_buffer(2, Some(out), out_offset_bytes);
        encoder.set_bytes(
            3,
            std::mem::size_of::<[u32; 3]>() as u64,
            dims.as_ptr().cast::<std::ffi::c_void>(),
        );
        // Block kernel: one simdgroup per weight row, 4 per threadgroup;
        // row-wise kernel: 4 simdgroups of 4 weight rows each.
        let threads_per_group = if rows.is_some() {
            128
        } else if stage {
            32 * rows_per_group as NSUInteger
        } else {
            self.qmv_thread_group_size(pipeline)
        };
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path(name, batch, out_dim, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(out_dim.div_ceil(rows_per_group), "bf16 qmv out_dim")?,
                checked_nsuint(batch_groups, "bf16 qmv batch")?,
                1,
            ),
            MTLSize::new(threads_per_group, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Tiled GEMM variant of [`Self::matmul_rhs_t_dense`] for `batch >> 1`
    /// (Whisper encoder prefill). The qmv kernel re-reads the weight row for each
    /// batch row (memory-bound); here the 16x16 tiles are reused in threadgroup
    /// memory. In-order accumulation (about CPU `dot`), not the qmv `simd_sum`
    /// order, so f32 results are close but not bit-identical.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions are incompatible or if Metal fails.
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
        let output_len = checked_len(batch, out_dim, "Metal gemm output")?;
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

    /// Encodes the tiled dense GEMM `out = lhs · rhs^T` into a SHARED encoder
    /// (resident buffers, zero readback): core of [`Self::matmul_rhs_t_dense_tiled`]
    /// reused by the resident encoder. SAME kernel `dense_gemm_rhs_t_f32`, so
    /// results byte-identical to the standalone path.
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
        // Byte-identical dense f32 GEMM. The bf16 path (encoder) goes through the
        // resident NA matmul2d (`encode_na_gemm`), not through this dispatch.
        encoder.set_compute_pipeline_state(&self.dense_gemm_rhs_t_f32);
        encoder.set_buffer(0, Some(lhs), 0);
        encoder.set_buffer(1, Some(rhs), 0);
        encoder.set_buffer(2, Some(out), 0);
        encoder.set_bytes(
            3,
            std::mem::size_of::<[u32; 3]>() as u64,
            dims.as_ptr().cast::<std::ffi::c_void>(),
        );
        const TILE: NSUInteger = 64; // 64x64 output tile (4x4 micro-block / thread)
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

    /// Multiplies `input` by a compact MLX affine weight `[out,in]`.
    ///
    /// # Errors
    ///
    /// Returns an error if the quantized dimensions or parameters diverge.
    pub fn matmul_rhs_t_affine(
        &self,
        input: &Tensor,
        weight: &AffineQuantizedTensor,
    ) -> Result<Tensor> {
        let (batch, in_dim) = input.as_matrix()?;
        let [out_dim, weight_in_dim] = weight.shape() else {
            return Err(InferError::Dimension(format!(
                "quantized Metal weight expected rank 2, got {:?}",
                weight.shape()
            )));
        };
        let [packed_rows, packed_cols] = weight.packed_shape() else {
            return Err(InferError::Dimension(format!(
                "Metal packed_shape expected rank 2, got {:?}",
                weight.packed_shape()
            )));
        };
        if batch == 0 || in_dim == 0 || *out_dim == 0 {
            return Err(InferError::Dimension(format!(
                "quantized Metal matmul zero dimensions x=[{batch},{in_dim}] rhs=[{out_dim},{weight_in_dim}]"
            )));
        }
        if in_dim != *weight_in_dim || *packed_rows != *out_dim {
            return Err(InferError::Dimension(format!(
                "quantized Metal matmul x=[{batch},{in_dim}] rhs=[{out_dim},{weight_in_dim}] packed={:?}",
                weight.packed_shape()
            )));
        }
        let groups = in_dim
            .checked_div(weight.group_size())
            .ok_or_else(|| InferError::Metal("quantized group_size is zero".to_string()))?;
        if groups * weight.group_size() != in_dim {
            return Err(InferError::Dimension(format!(
                "in_dim={in_dim} not divisible by group_size={}",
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
        let output_len = checked_len(batch, *out_dim, "quantized Metal matmul output")?;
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
        use AffineMatmulKernel as Kernel;
        let kernel = if self.shared_linear() {
            projection::Entry::Standalone.select(
                self,
                LinearLayout::rhs_t(batch, in_dim, *out_dim),
                AffinePrecision {
                    bits: weight.bits(),
                    group_size: weight.group_size(),
                },
                false,
                [packed_offset, scales_offset, biases_offset],
            )
        } else if !aligned_weights {
            Kernel::Fallback
        } else if can_use_fast_affine_qmm2(batch, in_dim, weight)
            || can_use_fast_affine_qmm2_u3(batch, in_dim, weight)
            || can_use_fast_affine_qmm2_u8(batch, in_dim, weight)
        {
            Kernel::Qmm2
        } else if can_use_fast_affine_qmv(batch, in_dim, weight) {
            Kernel::FastQmvU4
        } else if can_use_fast_affine_qmv_u2(batch, in_dim, weight) {
            Kernel::FastQmvU2
        } else if can_use_fast_affine_qmv_u3(batch, in_dim, weight) {
            Kernel::FastQmvU3
        } else if can_use_fast_affine_qmv_u5(batch, in_dim, weight) {
            Kernel::FastQmvU5
        } else if can_use_fast_affine_qmv_u6(batch, in_dim, weight) {
            select_u6_matmul_kernel(batch, qmm_u6_enabled())
        } else if can_use_fast_affine_qmv_u8(batch, in_dim, weight) {
            Kernel::FastQmvU8
        } else {
            Kernel::Fallback
        };
        if kernel == Kernel::Qmm2 {
            crate::chrome_trace::paths::Choice::Simd.record();
            trace_dispatch_path("standalone_qmm2", batch, *out_dim, in_dim);
            let fast_dims =
                projection::vector_dims!("qmm2", *out_dim, in_dim, *packed_cols, groups);
            let fast_dims_buffer = self.buffer_from_u32(&fast_dims, "qmm2_dims")?;
            owned_buffers.push(fast_dims_buffer.clone());
            let (pipeline, _) = projection::qmm2(self, weight.bits(), weight.group_size());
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
        } else if kernel == Kernel::FastQmvU4 {
            crate::chrome_trace::paths::Choice::Qmv.record();
            trace_dispatch_path("standalone_qmv_u4", batch, *out_dim, in_dim);
            let fast_dims =
                projection::vector_dims!("fast", *out_dim, in_dim, *packed_cols, groups);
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
        } else if kernel == Kernel::FastQmvU2 {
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
        } else if kernel == Kernel::FastQmvU3 {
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
        } else if kernel == Kernel::FastQmvU5 {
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
        } else if matches!(kernel, Kernel::FastQmvU6 | Kernel::QmmBatchedU6) {
            let encode = if matches!(kernel, AffineMatmulKernel::QmmBatchedU6) {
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
        } else if kernel == Kernel::FastQmvU8 {
            crate::chrome_trace::paths::Choice::Qmv.record();
            trace_dispatch_path("standalone_qmv_u8", batch, *out_dim, in_dim);
            let fast_dims =
                projection::vector_dims!("fast u8", *out_dim, in_dim, *packed_cols, groups);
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
            crate::chrome_trace::paths::Choice::Simd.record();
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

    /// Projects `N` independent linear layers onto the same input in a single
    /// command; each projection keeps its own kernel, so the same bytes as a
    /// single projection.
    ///
    /// # Errors
    ///
    /// Returns an error if a projection carries a bias or if the dimensions
    /// are incompatible with the input.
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
        // One label per output: the scratch is indexed by label and size, so two
        // outputs of the same shape would otherwise share the same buffer.
        const LABELS: [&str; 4] = [
            "project_out0",
            "project_out1",
            "project_out2",
            "project_out3",
        ];
        const { assert!(N <= 4, "at most 4 projections") };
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
            .map_err(|_| InferError::Dimension("projections: number of outputs".to_string()))
    }

    /// Encodes a matmul `[batch,in_dim] · weight^T` (dense or quantized) into the
    /// resident `output_buffer`, with no commit or readback. Exposed `pub(crate)` for
    /// chaining the resident projections (prefill, attention, MoE, lm_head,
    /// resident decode).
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

    /// Resolves the Metal buffers of a linear weight once per resident session.
    ///
    /// # Errors
    ///
    /// Returns an error if the weight shape is invalid or if the creation of the
    /// Metal buffer fails.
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
                        "quantized Metal weight expected rank 2, got {:?}",
                        weight.shape()
                    )));
                };
                let [packed_rows, packed_cols] = weight.packed_shape() else {
                    return Err(InferError::Dimension(format!(
                        "Metal packed_shape expected rank 2, got {:?}",
                        weight.packed_shape()
                    )));
                };
                if *packed_rows != *out_dim {
                    return Err(InferError::Dimension(format!(
                        "packed_rows={packed_rows} incompatible with out_dim={out_dim}"
                    )));
                }
                let groups = in_dim
                    .checked_div(weight.group_size())
                    .ok_or_else(|| InferError::Metal("quantized group_size is zero".to_string()))?;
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

    /// True if a concatenation would copy weights already backed by the
    /// single-copy storage (pure STRUCTURAL check). Used as is for the SMALL
    /// pairs (in_proj_a/b: the fusion is worth <1% of decode, the split on views
    /// is free and deterministic).
    pub(crate) fn concat_would_duplicate_affine_storage(&self, weights: &[&LinearWeight]) -> bool {
        weights.len() > 1
            && weights.iter().any(|weight| {
                matches!(weight, LinearWeight::DenseBf16(_))
                    || weight.affine_quantized().is_some_and(|weight| {
                        weight.scales_metal_view().is_some() && weight.biases_metal_view().is_some()
                    })
            })
    }

    /// ADAPTIVE variant for the BIG qkv+z concat (same VRAM policy as the MTP
    /// concat cache): the fused concat duplicates the single-copy weights on the
    /// GPU (~+1 GB dense) but is worth ~10% of decode (measured 35.5 -> 32.0 with
    /// a forced split). Big RAM -> concat (speed); tight VRAM budget -> split on
    /// the storage views (memory); byte-identical in both cases.
    /// Dense bf16 matrices keep the views whenever the site allows the split.
    pub(crate) fn concat_duplication_worth_avoiding(&self, weights: &[&LinearWeight]) -> bool {
        weights
            .iter()
            .any(|w| matches!(w, LinearWeight::DenseBf16(_)))
            || self.concat_would_duplicate_affine_storage(weights)
                && !(self.preserving_weight_caches() || self.concat_cache_within_vram_budget())
    }

    /// Resolves (and memoizes) the concatenation of linear weights into a Metal buffer.
    ///
    /// The concatenated buffer is a pure function of the source weights (invariant
    /// over the process lifetime): memoized by the sequence of source identities,
    /// it is built only once (upload included) then shared across generations.
    /// It was the dominant item of the MTP setup (concat paid again at each
    /// generation); the cache brings it down to a clone of a `metal::Buffer` handle.
    ///
    /// # Errors
    ///
    /// Returns an error if the weights are incompatible or if the upload fails.
    pub(crate) fn resolve_concat_linear_weight_buffers(
        &self,
        weights: &[&LinearWeight],
        label: &'static str,
    ) -> Result<MetalLinearWeightBuffers> {
        // Circuit breaker: the per-generation rebuild stays reachable for the A/B
        // and the prod fallback. Behavior is byte-identical (cache => same
        // bytes; `Incompatible` verdict => same split fallback).
        let cache_enabled = crate::runtime_flags::resident_concat_cache_enabled()
            || self.preserving_weight_caches();
        let key = cache_enabled.then(|| concat_weight_key(weights)).flatten();
        // Short circuit: a hit neither re-concatenates nor re-uploads anything. A
        // cloned buffer shares the same `MTLBuffer` (reference-counted); an
        // `Incompatible` verdict returns the dimension error without a partial copy.
        // Byte-identical in both cases (invariant outcome of the weights).
        if let Some(key) = key.as_ref() {
            let cache = self
                .concat_buffers
                .lock()
                .map_err(|_| InferError::Metal(format!("Metal concat cache poisoned: {label}")))?;
            match cache.get(key) {
                Some(ConcatCacheEntry::Buffers(buffers)) => return Ok(buffers.clone()),
                Some(ConcatCacheEntry::Incompatible) => {
                    return Err(InferError::Dimension(format!(
                        "{label}: incompatible concat weights (memoized)"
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
        // Memoizes only the INVARIANT outcomes: success (buffer) and structural
        // incompatibility (`Dimension`). Any other error (Metal upload, etc.) may
        // be transient, so it is propagated without being cached.
        let entry = match &result {
            Ok(buffers) => Some(ConcatCacheEntry::Buffers(buffers.clone())),
            Err(InferError::Dimension(_)) => Some(ConcatCacheEntry::Incompatible),
            Err(_) => None,
        };
        // VRAM budget gate on the RETENTION of the fused buffer (the ~2.4 GB of the
        // 27B): retain it only if there is room under the recommended working set,
        // otherwise rebuild it at the next generation (transient, no OOM or
        // pressure on the KV cache / STT / TTS). The incompatibility marker (no
        // GPU data) is always memoized to avoid failing again.
        let retain = match &entry {
            Some(ConcatCacheEntry::Buffers(_)) => {
                self.preserving_weight_caches() || self.concat_cache_within_vram_budget()
            }
            _ => true,
        };
        if let (Some(key), Some(entry)) = (key, entry) {
            if retain {
                let mut cache = self.concat_buffers.lock().map_err(|_| {
                    InferError::Metal(format!("Metal concat cache poisoned: {label}"))
                })?;
                cache.insert(key, entry);
            }
        }
        result
    }

    /// Reuses the QKV and z blocks of an already retained full concat.
    /// The existing views keep the same dispatch; converting a CPU weight
    /// here would change the concat/split selection and the rounding of its affines.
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
        let concats = self
            .concat_buffers
            .lock()
            .map_err(|_| InferError::Metal("Metal concat cache poisoned: alias QKV".to_string()))?;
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
        // The view offsets are in elements (u32 / bf16), those of Metal
        // in bytes. The prefix sizes avoid any group_size assumption.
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
        // The views keep the lengths specific to QKV/z. The kernels bound
        // their reads by N/K (u4 tiles: K % 64, uint4 read of 32 weights),
        // never by the length of the concat buffer, which also includes b/a.
        // Validate the six views on clones before touching the caches or the
        // owners: an error leaves QKV and z intact, identities included.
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
        let mut cached = self
            .weight_buffers
            .lock()
            .map_err(|_| InferError::Metal("Metal weight cache poisoned: alias QKV".to_string()))?;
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

    /// True if the concat of `weights` is served without a rebuild at each call:
    /// already memoized, or buildable from CPU data still present and
    /// retained afterwards. After the CPU weights are released, a concat absent from
    /// the cache can no longer be built.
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

    /// True if the concat of `weights` is already memoized (nothing to allocate).
    fn concat_cached(&self, weights: &[&LinearWeight]) -> bool {
        let Some(key) = concat_weight_key(weights) else {
            return false;
        };
        self.concat_buffers
            .lock()
            .is_ok_and(|cache| matches!(cache.get(&key), Some(ConcatCacheEntry::Buffers(_))))
    }

    /// True if the concatenated copy of `weights` fits in the VRAM budget,
    /// new allocation included, including when the weight caches are
    /// preserved: already memoized, or buildable from the CPU data with
    /// `current allocation + bytes of the copy` under the budget.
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

    /// Returns `true` if there is VRAM headroom to retain a concat buffer.
    ///
    /// Reuses the device's recommended working set: beyond
    /// [`CONCAT_CACHE_VRAM_FRACTION`] of the current allocation, we stop retaining
    /// the fusions (rebuild per generation): adaptive cache, full on big RAM,
    /// degraded without OOM on a tight machine.
    fn concat_cache_within_vram_budget(&self) -> bool {
        self.concat_vram_budget()
            .is_none_or(|budget| self.device.current_allocated_size() < budget)
    }

    /// VRAM budget of the concats in bytes; `None` if the device does not report
    /// a recommended working set.
    fn concat_vram_budget(&self) -> Option<u64> {
        let recommended = self.device.recommended_max_working_set_size();
        if recommended == 0 {
            return None;
        }
        #[cfg(test)]
        if let Some(fraction) = CONCAT_VRAM_FRACTION_TEST_OVERRIDE.with(std::cell::Cell::get) {
            return Some((recommended as f64 * fraction) as u64);
        }
        // Fraction adjustable per machine (`SARAGOSSA_RUST_CONCAT_CACHE_VRAM_FRACTION`);
        // a value outside ]0, +inf[ is ignored, the default `CONCAT_CACHE_VRAM_FRACTION` applies.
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
            return Err(InferError::Dimension(format!("{label}: empty weight list")));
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
                            "micro concat with different storage".into(),
                        ));
                    };
                    if weight.mode() != mode || weight.shape()[1] != in_dim {
                        return Err(InferError::Dimension("incompatible micro concat".into()));
                    }
                    rows = rows
                        .checked_add(weight.shape()[0])
                        .ok_or_else(|| InferError::Shape("micro concat too large".into()))?;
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
                // Some sites still require a concat: the copy stays bf16
                // and the temporary vector disappears after the shared upload.
                let in_dim = first_weight.shape()[1];
                let mut out_dim = 0usize;
                let mut data = Vec::new();
                for weight in weights {
                    let LinearWeight::DenseBf16(weight) = weight else {
                        return Err(InferError::Dimension(format!("{label}: mixed storages")));
                    };
                    if weight.shape()[1] != in_dim {
                        return Err(InferError::Dimension(format!("{label}: in_dim mismatch")));
                    }
                    out_dim = out_dim.checked_add(weight.shape()[0]).ok_or_else(|| {
                        InferError::Dimension(format!("{label}: concat out_dim overflows"))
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
                        "{label}: dense matrix expected"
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
                                "{label}: dense/quantized mix not supported"
                            )))
                        }
                    };
                    let &[rows, cols] = shape else {
                        return Err(InferError::Dimension(format!(
                            "{label}: dense matrix expected"
                        )));
                    };
                    if cols != in_dim {
                        return Err(InferError::Dimension(format!(
                            "{label}: in_dim mismatch {cols} != {in_dim}"
                        )));
                    }
                    out_dim = out_dim.checked_add(rows).ok_or_else(|| {
                        InferError::Dimension(format!("{label}: concat out_dim overflows"))
                    })?;
                    if checked_len(rows, cols, "concat dense")? != values.len() {
                        return Err(InferError::Shape(format!("{label}: dense data missing")));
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
                        "{label}: quantized weight expected rank 2, got {:?}",
                        first_weight.shape()
                    )));
                };
                let [_, packed_cols] = first_weight.packed_shape() else {
                    return Err(InferError::Dimension(format!(
                        "{label}: packed_shape expected rank 2, got {:?}",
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
                            "{label}: dense/quantized mix not supported"
                        )));
                    };
                    let [rows, cols] = weight.shape() else {
                        return Err(InferError::Dimension(format!(
                            "{label}: quantized weight expected rank 2, got {:?}",
                            weight.shape()
                        )));
                    };
                    let [packed_rows, cols_packed] = weight.packed_shape() else {
                        return Err(InferError::Dimension(format!(
                            "{label}: packed_shape expected rank 2, got {:?}",
                            weight.packed_shape()
                        )));
                    };
                    if *cols != *in_dim
                        || cols_packed != packed_cols
                        || weight.group_size() != group_size
                        || weight.bits() != bits
                    {
                        return Err(InferError::Dimension(format!(
                            "{label}: incompatible concat weights cols={cols}/{in_dim} packed_cols={cols_packed}/{packed_cols} group_size={}/{} bits={}/{}",
                            weight.group_size(),
                            group_size,
                            weight.bits(),
                            bits
                        )));
                    }
                    if packed_rows != rows {
                        return Err(InferError::Dimension(format!(
                            "{label}: packed_rows={packed_rows} incompatible with rows={rows}"
                        )));
                    }
                    out_dim = out_dim.checked_add(*rows).ok_or_else(|| {
                        InferError::Dimension(format!("{label}: concat out_dim overflows"))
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

/// Row floor of the bf16 NA GEMM. Below it (decode, speculative
/// verification), the qmv keeps its per-row result independent of the batch,
/// which preserves the verification/AR identity; above it (prefill), re-reading
/// the weight per row capped the throughput at ~20 tok/s on a 27B BF16.
/// `SARAGOSSA_RUST_DENSE_BF16_GEMM_MIN_BATCH` (diagnostic only, from 1 to
/// 64) lowers the floor to measure the GEMM on few rows; outside this
/// range, the floor stays 64. The automatic alignment of resumes
/// (`runtime_flags::prefix_align_for_model`) assumes the floor of 64.
pub(crate) const DENSE_BF16_GEMM_MIN_BATCH: usize = 64;

pub(super) fn dense_bf16_qmv_layout(batch: usize, in_dim: usize) -> (bool, Option<usize>) {
    // The 256-block kernel keeps the accumulation order of the per-row qmv.
    let stage = in_dim.is_multiple_of(256) && crate::runtime_flags::dense_bf16_qmv_stage_enabled();
    // Several rows (MTP/DFlash verification): the weight block is read once
    // for R <= 16 rows instead of once per row, same arithmetic per row.
    let rows = (stage && batch > 1 && crate::runtime_flags::dense_bf16_qmv_rows_enabled())
        .then(|| batch.min(16));
    (stage, rows)
}

fn dense_bf16_gemm_min_batch() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_DENSE_BF16_GEMM_MIN_BATCH")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|min| (1..=DENSE_BF16_GEMM_MIN_BATCH).contains(min))
            .unwrap_or(DENSE_BF16_GEMM_MIN_BATCH)
    })
}

/// Predicate of the single-product bf16 GEMM (`gemm_nax_bf16_nt_bn128`), outside
/// pipeline availability; shared with the fused bf16 MLP.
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
            .expect("invariant: valid affine weight");
        let mut weight = LinearWeight::AffineQuantized(affine);
        let before = concat_weight_key(&[&weight]).expect("invariant: non-empty key");

        let mut released = Vec::new();
        weight.release_affine_cpu_data(&mut released);
        let after = concat_weight_key(&[&weight]).expect("invariant: non-empty key");

        assert_eq!(before, after);
        assert_eq!(released.len(), 1);
    }
}
