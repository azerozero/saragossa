//! Encode-form ops of the resident Whisper encoder: LayerNorm, GELU, bias.
//!
//! The resident LLM has RMSNorm/SwiGLU; Whisper has LayerNorm (mean + bias) and
//! exact GELU. These kernels reproduce `norm.rs::layer_norm` and
//! `activation.rs::gelu_scalar`. Each op exists in two forms: `encode_*`
//! (in a SHARED command buffer, zero readback, for the resident path) and
//! a standalone wrapper (commit+wait+readback, for the `==CPU` tests).

use super::ops::linear::dense::DenseKernel;
use super::*;
use crate::runtime_flags::AudioOps;
use std::ffi::c_void;

#[cfg(all(test, feature = "stt"))]
#[path = "whisper_ops_tests.rs"]
mod tests;

#[derive(Clone, Copy)]
struct WhisperGemm {
    na: bool,
    shared: bool,
}

#[derive(Clone, Copy)]
enum WhisperQmv {
    Attention(u64),
    Ffn,
}

impl MetalExecutor {
    /// True if the resident Whisper encoder routes its projections through the bf16
    /// NA GEMM: their f32 GPU weights are then useless.
    pub(crate) fn whisper_encoder_na_available(&self) -> bool {
        self.na_gemm_bf16.is_some() && super::whisper_bf16_gemm_enabled()
    }

    /// Encodes a row-by-row LayerNorm: `out = (x-µ)/σ · weight + bias`.
    #[allow(
        clippy::too_many_arguments,
        reason = "hot Whisper encoder: buffers and dimensions mirror the LayerNorm kernel bindings"
    )]
    pub(crate) fn encode_layer_norm_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        weight: &BufferRef,
        bias: &BufferRef,
        out: &BufferRef,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let dim_u32 = checked_u32(dim, "layer_norm dim")?;
        encoder.set_compute_pipeline_state(&self.layer_norm_rows_f32);
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(weight), 0);
        encoder.set_buffer(2, Some(bias), 0);
        encoder.set_buffer(3, Some(out), 0);
        encoder.set_bytes(4, 4, std::ptr::from_ref(&dim_u32).cast::<c_void>());
        encoder.set_bytes(5, 4, std::ptr::from_ref(&eps).cast::<c_void>());
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "layer_norm rows")?, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + dimensions"
    )]
    pub(crate) fn encode_layer_norm_rows_bf16out(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        weight: &BufferRef,
        bias: &BufferRef,
        out: &BufferRef,
        out_bf16: &BufferRef,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let dim_u32 = checked_u32(dim, "layer_norm dim")?;
        encoder.set_compute_pipeline_state(&self.layer_norm_rows_f32_bf16out);
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(weight), 0);
        encoder.set_buffer(2, Some(bias), 0);
        encoder.set_buffer(3, Some(out), 0);
        encoder.set_buffer(4, Some(out_bf16), 0);
        encoder.set_bytes(5, 4, std::ptr::from_ref(&dim_u32).cast::<c_void>());
        encoder.set_bytes(6, 4, std::ptr::from_ref(&eps).cast::<c_void>());
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "layer_norm rows")?, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Encodes `summed = left + right` then `normed = LayerNorm(summed)` (residual
    /// + norm fusion).
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + dimensions"
    )]
    pub(crate) fn encode_add_layer_norm_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        left: &BufferRef,
        right: &BufferRef,
        weight: &BufferRef,
        bias: &BufferRef,
        summed: &BufferRef,
        normed: &BufferRef,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let dim_u32 = checked_u32(dim, "add_layer_norm dim")?;
        encoder.set_compute_pipeline_state(&self.add_layer_norm_rows_f32);
        encoder.set_buffer(0, Some(left), 0);
        encoder.set_buffer(1, Some(right), 0);
        encoder.set_buffer(2, Some(weight), 0);
        encoder.set_buffer(3, Some(bias), 0);
        encoder.set_buffer(4, Some(summed), 0);
        encoder.set_buffer(5, Some(normed), 0);
        encoder.set_bytes(6, 4, std::ptr::from_ref(&dim_u32).cast::<c_void>());
        encoder.set_bytes(7, 4, std::ptr::from_ref(&eps).cast::<c_void>());
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "add_layer_norm rows")?, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + dimensions"
    )]
    pub(crate) fn encode_add_layer_norm_rows_bf16out(
        &self,
        encoder: &ComputeCommandEncoderRef,
        left: &BufferRef,
        right: &BufferRef,
        weight: &BufferRef,
        bias: &BufferRef,
        summed: &BufferRef,
        normed: &BufferRef,
        normed_bf16: &BufferRef,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let dim_u32 = checked_u32(dim, "add_layer_norm dim")?;
        encoder.set_compute_pipeline_state(&self.add_layer_norm_rows_f32_bf16out);
        encoder.set_buffer(0, Some(left), 0);
        encoder.set_buffer(1, Some(right), 0);
        encoder.set_buffer(2, Some(weight), 0);
        encoder.set_buffer(3, Some(bias), 0);
        encoder.set_buffer(4, Some(summed), 0);
        encoder.set_buffer(5, Some(normed), 0);
        encoder.set_buffer(6, Some(normed_bf16), 0);
        encoder.set_bytes(7, 4, std::ptr::from_ref(&dim_u32).cast::<c_void>());
        encoder.set_bytes(8, 4, std::ptr::from_ref(&eps).cast::<c_void>());
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "add_layer_norm rows")?, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Encodes the exact element-wise GELU `out = gelu(input)`.
    pub(crate) fn encode_gelu(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        out: &BufferRef,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "gelu len")?;
        encoder.set_compute_pipeline_state(&self.gelu_f32);
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(out), 0);
        encoder.set_bytes(2, 4, std::ptr::from_ref(&len_u32).cast::<c_void>());
        let width = self.gelu_f32.thread_execution_width().max(1);
        profile_dispatch();
        encoder.dispatch_threads(
            MTLSize::new(checked_nsuint(len, "gelu len")?, 1, 1),
            MTLSize::new(width, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    pub(crate) fn encode_gelu_bf16out(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        out: &BufferRef,
        out_bf16: &BufferRef,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "gelu len")?;
        encoder.set_compute_pipeline_state(&self.gelu_f32_bf16out);
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(out), 0);
        encoder.set_buffer(2, Some(out_bf16), 0);
        encoder.set_bytes(3, 4, std::ptr::from_ref(&len_u32).cast::<c_void>());
        let width = self.gelu_f32_bf16out.thread_execution_width().max(1);
        profile_dispatch();
        encoder.dispatch_threads(
            MTLSize::new(checked_nsuint(len, "gelu len")?, 1, 1),
            MTLSize::new(width, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Encodes the conv1d im2col: `input [frames, in_ch]` → `output [out_frames,
    /// in_ch·kernel]` (zero-pad), for a resident tiled conv1d GEMM.
    #[expect(
        clippy::too_many_arguments,
        reason = "signature im2col: buffers + dimensions conv"
    )]
    pub(crate) fn encode_im2col(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        output: &BufferRef,
        out_frames: usize,
        in_ch: usize,
        kernel: usize,
        frames: usize,
        stride: usize,
        padding: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(out_frames, "im2col out_frames")?,
            checked_u32(in_ch, "im2col in_ch")?,
            checked_u32(kernel, "im2col kernel")?,
            checked_u32(frames, "im2col frames")?,
        ];
        let params = [
            checked_u32(stride, "im2col stride")?,
            checked_u32(padding, "im2col padding")?,
        ];
        let total = checked_len(out_frames, in_ch * kernel, "im2col total")?;
        encoder.set_compute_pipeline_state(&self.im2col_f32);
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(output), 0);
        encoder.set_bytes(2, 16, dims.as_ptr().cast::<c_void>());
        encoder.set_bytes(3, 8, params.as_ptr().cast::<c_void>());
        let width = self.im2col_f32.thread_execution_width().max(1);
        profile_dispatch();
        encoder.dispatch_threads(
            MTLSize::new(checked_nsuint(total, "im2col total")?, 1, 1),
            MTLSize::new(width, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Encodes the single-query attention `out = softmax(q·Kᵀ·scale)·V` (Whisper
    /// decode, self or cross), one head per threadgroup.
    #[allow(
        clippy::too_many_arguments,
        reason = "hot Whisper encoder: QKV, output and dimensions match the attention kernel"
    )]
    pub(crate) fn encode_whisper_attn_decode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q: &BufferRef,
        keys: &BufferRef,
        values: &BufferRef,
        out: &BufferRef,
        heads: usize,
        head_dim: usize,
        len: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(heads, "attn heads")?,
            checked_u32(head_dim, "attn head_dim")?,
            checked_u32(len, "attn len")?,
            0u32,
        ];
        let use_vec64 = head_dim == 64;
        let pipeline = if use_vec64 {
            &self.whisper_attn_decode_vec64_f32
        } else {
            &self.whisper_attn_decode_f32
        };
        let threads = if use_vec64 { 1024 } else { 256 };
        check_threadgroup_size(pipeline, threads, "Whisper attention decode")?;
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(q), 0);
        encoder.set_buffer(1, Some(keys), 0);
        encoder.set_buffer(2, Some(values), 0);
        encoder.set_buffer(3, Some(out), 0);
        encoder.set_bytes(4, 16, dims.as_ptr().cast::<c_void>());
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(heads, "attn heads")?, 1, 1),
            MTLSize::new(threads, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// RESIDENT Whisper mel conv frontend: `conv1(im2col)→GELU→conv2(im2col)→GELU
    /// →+positions` in ONE command buffer (zero readback), through the tiled GEMM.
    /// `nlc` = transposed mel `[frames, num_mel_bins]` (frames-major). Returns
    /// `h [out_frames2, d_model]` ready for the encoder. Conv as GEMM ⇒ different
    /// accumulation order from the CPU conv (drift ~1e-6, checked against the golden).
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows or if Metal fails.
    pub(crate) fn encode_whisper_conv(
        &self,
        nlc: &Tensor,
        w: &WhisperConvWeights,
    ) -> Result<Tensor> {
        let resident = self.encode_whisper_conv_resident(nlc, w)?;
        Tensor::from_vec(
            vec![resident.rows, resident.cols],
            read_f32_buffer(
                &resident.buffer,
                checked_len(resident.rows, resident.cols, "conv out")?,
            )?,
        )
    }

    /// Whisper mel conv frontend into a resident GPU buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows or if Metal fails.
    pub(crate) fn encode_whisper_conv_resident(
        &self,
        nlc: &Tensor,
        w: &WhisperConvWeights,
    ) -> Result<WhisperResidentMatrix> {
        let (frames1, in_ch1) = nlc.as_matrix()?;
        if in_ch1 != w.num_mel_bins {
            return Err(InferError::Dimension(format!(
                "resident conv: nlc in_ch={in_ch1}, expected {}",
                w.num_mel_bins
            )));
        }
        let d = w.d_model;
        let k = w.kernel;
        let pad = 1usize;
        // conv1 stride 1, conv2 stride 2 (Whisper).
        let out1 = (frames1 + 2 * pad)
            .checked_sub(k)
            .ok_or_else(|| InferError::Dimension("conv1 kernel > input".to_string()))?
            + 1;
        let out2 = (out1 + 2 * pad)
            .checked_sub(k)
            .ok_or_else(|| InferError::Dimension("conv2 kernel > input".to_string()))?
            / 2
            + 1;
        let cols1 = in_ch1 * k;
        let cols2 = d * k;
        let n1 = checked_len(out1, d, "conv n1")?;
        let n2 = checked_len(out2, d, "conv n2")?;

        let nlc_buf = self.upload_f32_buffer(nlc.data(), "conv_nlc")?;
        let im1 = self.new_f32_buffer(checked_len(out1, cols1, "conv im1")?, "conv_im1")?;
        let x1 = self.new_f32_buffer(n1, "conv_x1")?;
        let g1 = self.new_f32_buffer(n1, "conv_g1")?;
        let im2 = self.new_f32_buffer(checked_len(out2, cols2, "conv im2")?, "conv_im2")?;
        let h = self.new_f32_buffer(n2, "conv_h")?;
        let g2 = self.new_f32_buffer(n2, "conv_g2")?;
        let mut owned: Vec<Buffer> = Vec::new();
        let use_na = super::whisper_bf16_gemm_enabled()
            && !matches!(
                crate::runtime_flags::env_var("SARAGOSSA_STT_CONV_NAX").as_deref(),
                Some("0" | "false" | "off" | "no")
            )
            && w.conv1_weight_na.is_some()
            && w.conv2_weight_na.is_some()
            && self.na_gemm_bf16.is_some();

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);

        // conv1 : im2col → GEMM(+bias) → GELU.
        self.encode_im2col(encoder, &nlc_buf, &im1, out1, in_ch1, k, frames1, 1, pad)?;
        if let (true, Some(conv1_weight_na)) = (use_na, w.conv1_weight_na.as_ref()) {
            let im1_bf16 =
                self.new_bf16_buffer(checked_len(out1, cols1, "conv_im1_bf16")?, "conv_im1_bf16")?;
            self.encode_f32_to_bf16(encoder, &im1, &im1_bf16, out1 * cols1)?;
            self.encode_na_gemm(encoder, &im1_bf16, conv1_weight_na, &x1, out1, d, cols1)?;
        } else {
            self.encode_dense_gemm(encoder, &im1, &w.conv1_weight, &x1, out1, d, cols1)?;
        }
        self.encode_add_row_bias(encoder, &x1, 0, &w.conv1_bias, out1, d)?;
        self.encode_gelu(encoder, &x1, &g1, n1)?;
        // conv2 : im2col(g1) → GEMM(+bias) → GELU.
        self.encode_im2col(encoder, &g1, &im2, out2, d, k, out1, 2, pad)?;
        if let (true, Some(conv2_weight_na)) = (use_na, w.conv2_weight_na.as_ref()) {
            let im2_bf16 =
                self.new_bf16_buffer(checked_len(out2, cols2, "conv_im2_bf16")?, "conv_im2_bf16")?;
            self.encode_f32_to_bf16(encoder, &im2, &im2_bf16, out2 * cols2)?;
            self.encode_na_gemm(encoder, &im2_bf16, conv2_weight_na, &h, out2, d, cols2)?;
        } else {
            self.encode_dense_gemm(encoder, &im2, &w.conv2_weight, &h, out2, d, cols2)?;
        }
        self.encode_add_row_bias(encoder, &h, 0, &w.conv2_bias, out2, d)?;
        self.encode_gelu(encoder, &h, &g2, n2)?;
        // + positions (g2 += positions[0..out2]).
        self.encode_accumulate_scaled(encoder, &mut owned, &w.positions, &g2, 1.0, n2)?;

        guard.end();
        commit_and_wait(command_buffer)?;
        Ok(WhisperResidentMatrix {
            buffer: g2,
            rows: out2,
            cols: d,
        })
    }

    /// RESIDENT Whisper encoder: unrolls the `n` layers in ONE command buffer,
    /// resident GPU buffers, ZERO readback between ops (vs ~7 `commit_and_wait`/
    /// layer on the per-op path). f32 math unchanged (same GEMM/attention; only
    /// LayerNorm/GELU/add move to the GPU) ⇒ transcription byte-identical to the golden.
    ///
    /// `h_input` = conv output + positions `[seq, d_model]` (conv stays on the CPU,
    /// one upload). Returns the encoder features `[seq, d_model]` (one readback).
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows or if Metal fails.
    pub(crate) fn encode_whisper_encoder(
        &self,
        h_input: &Tensor,
        enc: &WhisperResidentEncoder,
    ) -> Result<Tensor> {
        let (seq, _) = h_input.as_matrix()?;
        self.encode_whisper_encoder_keys(h_input, enc, seq)
    }

    /// Like [`Self::encode_whisper_encoder`], but only the first `key_rows`
    /// frames serve as keys (tail frames masked).
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows or if Metal fails.
    pub(crate) fn encode_whisper_encoder_keys(
        &self,
        h_input: &Tensor,
        enc: &WhisperResidentEncoder,
        key_rows: usize,
    ) -> Result<Tensor> {
        let (seq, dim) = h_input.as_matrix()?;
        let h = self.upload_f32_buffer(h_input.data(), "we_h")?;
        let resident = self.encode_whisper_encoder_buffer(&h, seq, dim, enc, key_rows)?;
        Tensor::from_vec(
            vec![resident.rows, resident.cols],
            read_f32_buffer(
                &resident.buffer,
                checked_len(resident.rows, resident.cols, "we out")?,
            )?,
        )
    }

    /// Conv frontend then encoder, output left on the GPU: removes the conv
    /// readback, its re-upload, the features readback and their
    /// re-upload for the cross KV. Fewer exact f32 copies: the features
    /// are bit-identical to [`Self::encode_whisper_conv`] followed by
    /// [`Self::encode_whisper_encoder`].
    ///
    /// NOTE: the returned buffer is memoized by label (`we_normed`); it must be
    /// consumed before the next Whisper encoding on this executor. Invariant
    /// upheld by serve: `AudioState::with_stt` takes `&mut self` (src/serve/audio.rs:208)
    /// from `ServeState::audio_mut(&mut self)` (src/serve/state.rs:152), both
    /// on the single engine thread (`assert_engine_thread`, src/serve/state.rs:211),
    /// and the STT executor (src/serve/audio.rs:244) is shared with no other
    /// model (diarization has its own, audio.rs:260): two STTs never overlap.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows or if Metal fails.
    pub(crate) fn encode_whisper_features_resident(
        &self,
        nlc: &Tensor,
        conv: &WhisperConvWeights,
        enc: &WhisperResidentEncoder,
    ) -> Result<WhisperResidentMatrix> {
        let h = self.encode_whisper_conv_resident(nlc, conv)?;
        self.encode_whisper_encoder_buffer(&h.buffer, h.rows, h.cols, enc, h.rows)
    }

    /// Decode KV from features left on the GPU
    /// ([`Self::encode_whisper_features_resident`]).
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes diverge or if Metal fails.
    pub(crate) fn build_whisper_decode_kv_from_resident(
        &self,
        features: &WhisperResidentMatrix,
        dec: &WhisperResidentDecoder,
        capacity: usize,
    ) -> Result<WhisperDecodeKv> {
        self.build_whisper_decode_kv_resident_from_buffer(
            &features.buffer,
            features.rows,
            features.cols,
            dec,
            capacity,
        )
    }

    fn encode_whisper_encoder_buffer(
        &self,
        h: &BufferRef,
        seq: usize,
        dim: usize,
        enc: &WhisperResidentEncoder,
        key_rows: usize,
    ) -> Result<WhisperResidentMatrix> {
        if dim != enc.d_model {
            return Err(InferError::Dimension(format!(
                "resident encoder: h dim={dim}, expected {}",
                enc.d_model
            )));
        }
        if enc.heads == 0 || !dim.is_multiple_of(enc.heads) {
            return Err(InferError::Dimension(format!(
                "resident encoder: d_model={dim} not divisible by heads={}",
                enc.heads
            )));
        }
        let head_dim = dim / enc.heads;
        let ffn = enc.ffn_dim;
        let nd = checked_len(seq, dim, "we nd")?;
        let nf = checked_len(seq, ffn, "we nf")?;
        let eps = enc.eps;

        // Resident buffers (memoized by label; reused across utterances).
        let normed = self.new_f32_buffer(nd, "we_normed")?;
        let q = self.new_f32_buffer(nd, "we_q")?;
        let k = self.new_f32_buffer(nd, "we_k")?;
        let v = self.new_f32_buffer(nd, "we_v")?;
        // Allocated only if a layer fuses q/k/v.
        #[cfg(feature = "diar")]
        let qkv_buf = if enc.layers.iter().any(|l| l.qkv.is_some()) {
            self.new_f32_buffer(3 * nd, "we_qkv")?
        } else {
            self.new_f32_buffer(1, "we_qkv")?
        };
        let ctx = self.new_f32_buffer(nd, "we_ctx")?;
        let proj = self.new_f32_buffer(nd, "we_proj")?;
        let f1 = self.new_f32_buffer(nf, "we_f1")?;
        let g = self.new_f32_buffer(nf, "we_g")?;

        // bf16 matmul2d NA path (`SARAGOSSA_STT_BF16`): lhs operands converted to bf16,
        // weights already cached in bf16 (`weight_na`). f32 accumulation → transcription
        // preserved (checked against the golden). Otherwise: byte-identical dense f32 GEMM.
        let na = self.whisper_encoder_na_available()
            && enc.layers.iter().all(|l| {
                l.q.weight_na.is_some()
                    && l.k.weight_na.is_some()
                    && l.v.weight_na.is_some()
                    && l.o.weight_na.is_some()
                    && l.fc1.weight_na.is_some()
                    && l.fc2.weight_na.is_some()
            });
        let shared = AudioOps::resolve().whisper;
        // NOTE: Diarization borrows the encoder with its own rotary and QKV policy.
        #[cfg(feature = "diar")]
        let shared = shared && enc.rope_theta.is_none();
        let gemm = WhisperGemm { na, shared };
        let normed_bf16 = self.new_bf16_buffer(nd, "we_normed_bf16")?;
        let ctx_bf16 = self.new_bf16_buffer(nd, "we_ctx_bf16")?;
        let g_bf16 = self.new_bf16_buffer(nf, "we_g_bf16")?;

        let attn_spec = PrefillAttentionSpec {
            seq,
            hidden_dim: dim,
            q_heads: enc.heads,
            kv_heads: enc.heads,
            head_dim,
            rope_dims: 0,
            rope_frequency_dim: 0,
            rope_theta: 0.0,
            attn_scalar: head_dim as f32,
            window: None,
            k_eq_v: false,
            value_norm: false,
            eps: 0.0,
        };

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);

        let first = enc
            .layers
            .first()
            .ok_or_else(|| InferError::Config("resident encoder: zero layers".to_string()))?;
        if na {
            self.encode_layer_norm_rows_bf16out(
                encoder,
                h,
                &first.self_ln.weight,
                &first.self_ln.bias,
                &normed,
                &normed_bf16,
                seq,
                dim,
                eps,
            )?;
        } else {
            self.encode_layer_norm_rows(
                encoder,
                h,
                &first.self_ln.weight,
                &first.self_ln.bias,
                &normed,
                seq,
                dim,
                eps,
            )?;
        }

        for (i, layer) in enc.layers.iter().enumerate() {
            // Self-attention: q/k/v from `normed`.
            match (&layer.qkv, na) {
                #[cfg(feature = "diar")]
                (Some(qkv), false) => {
                    let n3 = 3 * dim;
                    self.encode_dense_gemm(
                        encoder,
                        &normed,
                        qkv.f32_weight()?,
                        &qkv_buf,
                        seq,
                        n3,
                        dim,
                    )?;
                    self.encode_proj_bias(encoder, &qkv_buf, qkv.bias.as_ref(), seq, n3)?;
                    self.encode_split_qkv(encoder, &qkv_buf, [&q, &k, &v], seq, dim)?;
                }
                _ => {
                    for (proj, out) in [(&layer.q, &q), (&layer.k, &k), (&layer.v, &v)] {
                        self.encode_proj_gemm(
                            encoder,
                            gemm,
                            &normed,
                            &normed_bf16,
                            proj,
                            out,
                            seq,
                            dim,
                            dim,
                        )?;
                        self.encode_proj_bias(encoder, out, proj.bias.as_ref(), seq, dim)?;
                    }
                }
            }
            #[cfg(feature = "diar")]
            if let Some(theta) = enc.rope_theta {
                self.encode_rope_heads_inplace(encoder, &q, seq, enc.heads, head_dim, theta)?;
                self.encode_rope_heads_inplace(encoder, &k, seq, enc.heads, head_dim, theta)?;
            }
            self.encode_noncausal_attention_prefill_keys(
                encoder, &q, &k, &v, &ctx, attn_spec, key_rows,
            )?;
            if na {
                self.encode_f32_to_bf16(encoder, &ctx, &ctx_bf16, nd)?;
            }
            self.encode_proj_gemm(
                encoder, gemm, &ctx, &ctx_bf16, &layer.o, &proj, seq, dim, dim,
            )?;
            self.encode_proj_bias(encoder, &proj, layer.o.bias.as_ref(), seq, dim)?;
            // h += attn ; normed = final_ln(h).
            if na {
                self.encode_add_layer_norm_rows_bf16out(
                    encoder,
                    h,
                    &proj,
                    &layer.final_ln.weight,
                    &layer.final_ln.bias,
                    h,
                    &normed,
                    &normed_bf16,
                    seq,
                    dim,
                    eps,
                )?;
            } else {
                self.encode_add_layer_norm_rows(
                    encoder,
                    h,
                    &proj,
                    &layer.final_ln.weight,
                    &layer.final_ln.bias,
                    h,
                    &normed,
                    seq,
                    dim,
                    eps,
                )?;
            }
            // FFN : fc1 → gelu → fc2.
            self.encode_proj_gemm(
                encoder,
                gemm,
                &normed,
                &normed_bf16,
                &layer.fc1,
                &f1,
                seq,
                ffn,
                dim,
            )?;
            self.encode_proj_bias(encoder, &f1, layer.fc1.bias.as_ref(), seq, ffn)?;
            if na {
                self.encode_gelu_bf16out(encoder, &f1, &g, &g_bf16, nf)?;
            } else {
                self.encode_gelu(encoder, &f1, &g, nf)?;
            }
            self.encode_proj_gemm(encoder, gemm, &g, &g_bf16, &layer.fc2, &proj, seq, dim, ffn)?;
            self.encode_proj_bias(encoder, &proj, layer.fc2.bias.as_ref(), seq, dim)?;
            // h += ff; normed = norm of the next layer (or the final encoder LayerNorm).
            let next = if i + 1 < enc.layers.len() {
                &enc.layers[i + 1].self_ln
            } else {
                &enc.encoder_ln
            };
            if na {
                self.encode_add_layer_norm_rows_bf16out(
                    encoder,
                    h,
                    &proj,
                    &next.weight,
                    &next.bias,
                    h,
                    &normed,
                    &normed_bf16,
                    seq,
                    dim,
                    eps,
                )?;
            } else {
                self.encode_add_layer_norm_rows(
                    encoder,
                    h,
                    &proj,
                    &next.weight,
                    &next.bias,
                    h,
                    &normed,
                    seq,
                    dim,
                    eps,
                )?;
            }
        }

        guard.end();
        commit_and_wait(command_buffer)?;
        // `normed` carries the final encoder LayerNorm (last add+norm fusion).
        Ok(WhisperResidentMatrix {
            buffer: normed,
            rows: seq,
            cols: dim,
        })
    }

    /// `[seq, 3d]` → three `[seq, d]` buffers (exact copy).
    #[cfg(feature = "diar")]
    fn encode_split_qkv(
        &self,
        encoder: &ComputeCommandEncoderRef,
        qkv: &BufferRef,
        [q, k, v]: [&BufferRef; 3],
        seq: usize,
        dim: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(seq, "split seq")?,
            checked_u32(dim, "split dim")?,
        ];
        encoder.set_compute_pipeline_state(&self.split_qkv_rows_f32);
        encoder.set_buffer(0, Some(qkv), 0);
        encoder.set_buffer(1, Some(q), 0);
        encoder.set_buffer(2, Some(k), 0);
        encoder.set_buffer(3, Some(v), 0);
        set_u32_bytes(encoder, 4, &dims, "split_qkv_dims")?;
        profile_dispatch();
        encoder.dispatch_threads(
            MTLSize::new(
                checked_nsuint(dim, "split dim")?,
                checked_nsuint(seq, "split seq")?,
                1,
            ),
            MTLSize::new(32, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// In-place rotate-half RoPE on `[seq, heads * head_dim]`, positions `0..seq`.
    #[cfg(feature = "diar")]
    fn encode_rope_heads_inplace(
        &self,
        encoder: &ComputeCommandEncoderRef,
        x: &BufferRef,
        seq: usize,
        heads: usize,
        head_dim: usize,
        theta: f32,
    ) -> Result<()> {
        if !head_dim.is_multiple_of(2) {
            return Err(InferError::Dimension(format!(
                "encoder RoPE: head_dim={head_dim} is odd"
            )));
        }
        let dims = [
            checked_u32(seq, "rope seq")?,
            checked_u32(heads, "rope heads")?,
            checked_u32(head_dim, "rope head_dim")?,
        ];
        let frequencies = self.rope_frequencies(theta, head_dim)?;
        encoder.set_compute_pipeline_state(&self.rope_heads_inplace_f32);
        encoder.set_buffer(0, Some(x), 0);
        set_u32_bytes(encoder, 1, &dims, "rope_inplace_dims")?;
        encoder.set_buffer(2, Some(&frequencies), 0);
        profile_dispatch();
        encoder.dispatch_threads(
            MTLSize::new(
                checked_nsuint(head_dim / 2, "rope pairs")?,
                checked_nsuint(heads, "rope heads")?,
                checked_nsuint(seq, "rope seq")?,
            ),
            MTLSize::new(32, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// GEMM of an encoder projection: NA matmul2d (`na`, bf16 lhs + `weight_na`)
    /// or byte-identical dense f32 GEMM. `out[m,n] = lhs[m,k]·weight[n,k]^T`.
    #[expect(clippy::too_many_arguments, reason = "low-level GEMM (dims + buffers)")]
    fn encode_proj_gemm(
        &self,
        encoder: &ComputeCommandEncoderRef,
        gemm: WhisperGemm,
        lhs_f32: &BufferRef,
        lhs_bf16: &BufferRef,
        proj: &WhisperResidentProj,
        out: &BufferRef,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if gemm.shared {
            let kernel = DenseKernel::gemm(gemm.na);
            let (lhs, rhs) = if kernel == DenseKernel::GemmNa {
                (
                    lhs_bf16,
                    proj.weight_na.as_ref().ok_or_else(|| {
                        InferError::Config("NA encoder: weight_na missing".into())
                    })?,
                )
            } else {
                (lhs_f32, proj.f32_weight()?)
            };
            #[cfg(test)]
            ops::shadow::visit(if gemm.na { "gemm_na" } else { "gemm_f32" });
            return kernel.encode(
                self,
                encoder,
                LinearLayout::rhs_t(m, k, n),
                lhs,
                rhs,
                out,
                0,
            );
        }
        if gemm.na {
            #[cfg(test)]
            ops::shadow::visit("gemm_na");
            let wna = proj
                .weight_na
                .as_ref()
                .ok_or_else(|| InferError::Config("NA encoder: weight_na missing".to_string()))?;
            self.encode_na_gemm(encoder, lhs_bf16, wna, out, m, n, k)
        } else {
            #[cfg(test)]
            ops::shadow::visit("gemm_f32");
            self.encode_dense_gemm(encoder, lhs_f32, proj.f32_weight()?, out, m, n, k)
        }
    }

    fn encode_whisper_qmv(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs: &BufferRef,
        proj: &WhisperResidentProj,
        out: &BufferRef,
        layout: LinearLayout,
        site: WhisperQmv,
    ) -> Result<()> {
        let (bf16, offset) = match site {
            WhisperQmv::Attention(offset) => (super::whisper_decode_attn_bf16_enabled(), offset),
            WhisperQmv::Ffn => (super::whisper_decode_bf16_qmv_enabled(), 0),
        };
        let kernel = DenseKernel::qmv(bf16, proj.weight_bf16.is_some());
        let rhs = if kernel == DenseKernel::QmvBf16 {
            proj.weight_bf16
                .as_ref()
                .ok_or_else(|| InferError::Config("missing bf16 row weight".into()))?
        } else {
            proj.f32_weight()?
        };
        #[cfg(test)]
        ops::shadow::visit(match (site, kernel) {
            (WhisperQmv::Ffn, DenseKernel::QmvBf16) => "ffn_bf16",
            (WhisperQmv::Ffn, _) => "ffn_f32",
            (_, DenseKernel::QmvBf16) => "attn_bf16",
            _ => "attn_f32",
        });
        kernel.encode(self, encoder, layout, lhs, rhs, out, offset)
    }

    fn encode_decode_ffn_qmv(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs: &BufferRef,
        proj: &WhisperResidentProj,
        out: &BufferRef,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        if AudioOps::resolve().whisper {
            return self.encode_whisper_qmv(
                encoder,
                lhs,
                proj,
                out,
                LinearLayout::rhs_t(1, in_dim, out_dim),
                WhisperQmv::Ffn,
            );
        }
        if super::whisper_decode_bf16_qmv_enabled() {
            if let Some(weight_bf16) = proj.weight_bf16.as_ref() {
                #[cfg(test)]
                ops::shadow::visit("ffn_bf16");
                return self.encode_dense_qmv_rhs_bf16(
                    encoder,
                    lhs,
                    weight_bf16,
                    out,
                    1,
                    out_dim,
                    in_dim,
                );
            }
        }
        #[cfg(test)]
        ops::shadow::visit("ffn_f32");
        self.encode_dense_qmv(encoder, lhs, proj.f32_weight()?, out, 0, 1, out_dim, in_dim)
    }

    /// QMV of a decode attention projection: bf16 weights opt-in
    /// (`SARAGOSSA_STT_DEC_ATTN_BF16`), otherwise unchanged f32. `out_offset` is used
    /// for the K/V append.
    #[expect(clippy::too_many_arguments, reason = "low-level qmv (dims + buffers)")]
    fn encode_decode_attn_qmv(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs: &BufferRef,
        proj: &WhisperResidentProj,
        out: &BufferRef,
        out_offset: u64,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        if AudioOps::resolve().whisper {
            return self.encode_whisper_qmv(
                encoder,
                lhs,
                proj,
                out,
                LinearLayout::rhs_t(1, in_dim, out_dim),
                WhisperQmv::Attention(out_offset),
            );
        }
        if super::whisper_decode_attn_bf16_enabled() {
            if let Some(weight_bf16) = proj.weight_bf16.as_ref() {
                #[cfg(test)]
                ops::shadow::visit("attn_bf16");
                return self.encode_dense_qmv_rhs_bf16_at(
                    encoder,
                    lhs,
                    weight_bf16,
                    out,
                    out_offset,
                    1,
                    out_dim,
                    in_dim,
                );
            }
        }
        #[cfg(test)]
        ops::shadow::visit("attn_f32");
        self.encode_dense_qmv(
            encoder,
            lhs,
            proj.f32_weight()?,
            out,
            out_offset,
            1,
            out_dim,
            in_dim,
        )
    }

    /// Adds the bias if present (k_proj is biasless in Whisper).
    fn encode_proj_bias(
        &self,
        encoder: &ComputeCommandEncoderRef,
        data: &BufferRef,
        bias: Option<&Buffer>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        if let Some(bias) = bias {
            self.encode_add_row_bias(encoder, data, 0, bias, rows, cols)?;
        }
        Ok(())
    }

    /// RESIDENT Whisper decode of ONE token: layers + greedy head in ONE command
    /// buffer, **resident** self KV (device-side append at `kv.len`), **resident**
    /// (static) cross KV, zero readback between ops, a single final readback of
    /// the token id (`u32`). This removes the full logits readback and the
    /// second `decoder_head` command buffer of the per-op path. Increments
    /// `kv.len`.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows, if the KV capacity is reached
    /// or if Metal fails.
    pub(crate) fn encode_whisper_decode_step(
        &self,
        h_input: &Tensor,
        dec: &WhisperResidentDecoder,
        kv: &mut WhisperDecodeKv,
        emit: WhisperStepEmit,
    ) -> Result<WhisperStepOutput> {
        let emit_argmax = emit == WhisperStepEmit::Argmax;
        let (rows, dim) = h_input.as_matrix()?;
        if rows != 1 || dim != dec.d_model {
            return Err(InferError::Dimension(format!(
                "resident decode: h=[{rows},{dim}], expected [1,{}]",
                dec.d_model
            )));
        }
        if kv.len >= kv.capacity {
            return Err(InferError::Dimension(format!(
                "resident decode: KV capacity {} reached",
                kv.capacity
            )));
        }
        let n = dec.layers.len();
        if kv.self_keys.len() != n || kv.cross_keys.len() != n {
            return Err(InferError::Dimension(
                "resident decode: inconsistent number of KV layers".to_string(),
            ));
        }
        let head_dim = dim / dec.heads;
        let ffn = dec.ffn_dim;
        let eps = dec.eps;
        let self_len = kv.len + 1; // append then attention over [0..=len]
        let kv_off = u64::try_from(kv.len * dim * std::mem::size_of::<f32>()).map_err(|_| {
            InferError::Dimension("resident decode: KV offset exceeds u64".to_string())
        })?;

        let h = self.upload_f32_buffer(h_input.data(), "wd_h")?;
        let normed = self.new_f32_buffer(dim, "wd_normed")?;
        let q = self.new_f32_buffer(dim, "wd_q")?;
        let ctx = self.new_f32_buffer(dim, "wd_ctx")?;
        let proj = self.new_f32_buffer(dim, "wd_proj")?;
        let cross_q = self.new_f32_buffer(dim, "wd_cross_q")?;
        let f1 = self.new_f32_buffer(ffn, "wd_f1")?;
        let g = self.new_f32_buffer(ffn, "wd_g")?;
        let next_index = if emit_argmax {
            Some(self.new_u32_buffer(1, "wd_next_index")?)
        } else {
            None
        };
        let mut owned: Vec<Buffer> = Vec::new();

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);

        let first = &dec.layers[0];
        self.encode_layer_norm_rows(
            encoder,
            &h,
            &first.self_ln.weight,
            &first.self_ln.bias,
            &normed,
            1,
            dim,
            eps,
        )?;

        for (i, layer) in dec.layers.iter().enumerate() {
            let self_keys = &kv.self_keys[i];
            let self_values = &kv.self_values[i];
            // Self-attn: q→scratch, k/v→device-side append into the KV at row `len`.
            self.encode_decode_attn_qmv(encoder, &normed, &layer.q, &q, 0, dim, dim)?;
            self.encode_proj_bias(encoder, &q, layer.q.bias.as_ref(), 1, dim)?;
            self.encode_decode_attn_qmv(encoder, &normed, &layer.k, self_keys, kv_off, dim, dim)?;
            self.encode_decode_attn_qmv(encoder, &normed, &layer.v, self_values, kv_off, dim, dim)?;
            if let Some(bias) = layer.v.bias.as_ref() {
                self.encode_add_row_bias(encoder, self_values, kv_off, bias, 1, dim)?;
            }
            self.encode_whisper_attn_decode(
                encoder,
                &q,
                self_keys,
                self_values,
                &ctx,
                dec.heads,
                head_dim,
                self_len,
            )?;
            self.encode_decode_attn_qmv(encoder, &ctx, &layer.o, &proj, 0, dim, dim)?;
            self.encode_proj_bias(encoder, &proj, layer.o.bias.as_ref(), 1, dim)?;
            // h += attn ; normed = cross_ln(h).
            self.encode_add_layer_norm_rows(
                encoder,
                &h,
                &proj,
                &layer.cross_ln.weight,
                &layer.cross_ln.bias,
                &h,
                &normed,
                1,
                dim,
                eps,
            )?;
            // Cross-attn over the static KV.
            self.encode_decode_attn_qmv(encoder, &normed, &layer.cross_q, &cross_q, 0, dim, dim)?;
            self.encode_proj_bias(encoder, &cross_q, layer.cross_q.bias.as_ref(), 1, dim)?;
            self.encode_whisper_attn_decode(
                encoder,
                &cross_q,
                &kv.cross_keys[i],
                &kv.cross_values[i],
                &ctx,
                dec.heads,
                head_dim,
                kv.cross_len,
            )?;
            #[cfg(test)]
            ops::shadow::save(self, encoder, &[("cross_context", &ctx, dim)])?;
            self.encode_decode_attn_qmv(encoder, &ctx, &layer.cross_o, &proj, 0, dim, dim)?;
            self.encode_proj_bias(encoder, &proj, layer.cross_o.bias.as_ref(), 1, dim)?;
            // h += cross ; normed = final_ln(h).
            self.encode_add_layer_norm_rows(
                encoder,
                &h,
                &proj,
                &layer.final_ln.weight,
                &layer.final_ln.bias,
                &h,
                &normed,
                1,
                dim,
                eps,
            )?;
            // FFN.
            self.encode_decode_ffn_qmv(encoder, &normed, &layer.fc1, &f1, ffn, dim)?;
            self.encode_proj_bias(encoder, &f1, layer.fc1.bias.as_ref(), 1, ffn)?;
            self.encode_gelu(encoder, &f1, &g, ffn)?;
            self.encode_decode_ffn_qmv(encoder, &g, &layer.fc2, &proj, dim, ffn)?;
            self.encode_proj_bias(encoder, &proj, layer.fc2.bias.as_ref(), 1, dim)?;
            // h += ff; normed = self_ln of the next layer (otherwise bare add: the
            // final decoder LayerNorm is applied by the caller `decoder_head`).
            if i + 1 < n {
                self.encode_add_layer_norm_rows(
                    encoder,
                    &h,
                    &proj,
                    &dec.layers[i + 1].self_ln.weight,
                    &dec.layers[i + 1].self_ln.bias,
                    &h,
                    &normed,
                    1,
                    dim,
                    eps,
                )?;
            } else {
                self.encode_accumulate_scaled(encoder, &mut owned, &proj, &h, 1.0, dim)?;
            }
        }
        if let Some(next_index) = next_index.as_ref() {
            self.encode_layer_norm_rows(
                encoder,
                &h,
                &dec.final_ln.weight,
                &dec.final_ln.bias,
                &normed,
                1,
                dim,
                eps,
            )?;
            self.encode_lm_head_argmax_buffers(
                encoder,
                &mut owned,
                &normed,
                &dec.lm_head,
                next_index,
                dim,
            )?;
        }

        guard.end();
        commit_and_wait(command_buffer)?;
        kv.len += 1;
        match (emit, next_index) {
            (WhisperStepEmit::Argmax, Some(next_index)) => read_u32_buffer(&next_index, 1)?
                .into_iter()
                .next()
                .map(WhisperStepOutput::Token)
                .ok_or_else(|| {
                    InferError::Metal("resident decode: argmax without token".to_string())
                }),
            // `h` precedes the final LayerNorm: the caller applies the full head.
            (WhisperStepEmit::Hidden, _) => read_f32_buffer(&h, dim).map(WhisperStepOutput::Hidden),
            _ => Ok(WhisperStepOutput::Advanced),
        }
    }

    /// Prepares the Whisper decode KV directly on the GPU: empty self KV and cross
    /// KV projected from `audio_features` without an intermediate host readback.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes diverge or if Metal fails.
    pub(crate) fn build_whisper_decode_kv_resident(
        &self,
        audio_features: &Tensor,
        dec: &WhisperResidentDecoder,
        capacity: usize,
    ) -> Result<WhisperDecodeKv> {
        let (frames, dim) = audio_features.as_matrix()?;
        if dim != dec.d_model {
            return Err(InferError::Dimension(format!(
                "resident KV decode: audio dim={dim}, expected {}",
                dec.d_model
            )));
        }
        let audio = self.upload_f32_buffer(audio_features.data(), "wd_audio_features")?;
        self.build_whisper_decode_kv_resident_from_buffer(&audio, frames, dim, dec, capacity)
    }

    fn build_whisper_decode_kv_resident_from_buffer(
        &self,
        audio: &BufferRef,
        frames: usize,
        dim: usize,
        dec: &WhisperResidentDecoder,
        capacity: usize,
    ) -> Result<WhisperDecodeKv> {
        if dim != dec.d_model {
            return Err(InferError::Dimension(format!(
                "resident KV decode: audio dim={dim}, expected {}",
                dec.d_model
            )));
        }
        let kv_len = checked_len(frames, dim, "decode cross kv")?;
        let self_len = checked_len(capacity, dim, "decode self kv")?;
        let mut self_keys = Vec::with_capacity(dec.layers.len());
        let mut self_values = Vec::with_capacity(dec.layers.len());
        let mut cross_keys = Vec::with_capacity(dec.layers.len());
        let mut cross_values = Vec::with_capacity(dec.layers.len());

        for _ in &dec.layers {
            self_keys.push(self.alloc_resident_f32(self_len)?);
            self_values.push(self.alloc_resident_f32(self_len)?);
            cross_keys.push(self.alloc_resident_f32(kv_len)?);
            cross_values.push(self.alloc_resident_f32(kv_len)?);
        }
        let na = self.na_gemm_bf16.is_some()
            && super::whisper_bf16_gemm_enabled()
            && dec.layers.iter().all(|layer| {
                layer.cross_k.weight_na.is_some() && layer.cross_v.weight_na.is_some()
            });
        let gemm = WhisperGemm {
            na,
            shared: AudioOps::resolve().whisper,
        };
        let audio_bf16 = self.new_bf16_buffer(kv_len, "wd_audio_bf16")?;

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        if na {
            self.encode_f32_to_bf16(encoder, audio, &audio_bf16, kv_len)?;
        }
        for (index, layer) in dec.layers.iter().enumerate() {
            self.encode_proj_gemm(
                encoder,
                gemm,
                audio,
                &audio_bf16,
                &layer.cross_k,
                &cross_keys[index],
                frames,
                dim,
                dim,
            )?;
            self.encode_proj_bias(
                encoder,
                &cross_keys[index],
                layer.cross_k.bias.as_ref(),
                frames,
                dim,
            )?;
            self.encode_proj_gemm(
                encoder,
                gemm,
                audio,
                &audio_bf16,
                &layer.cross_v,
                &cross_values[index],
                frames,
                dim,
                dim,
            )?;
            self.encode_proj_bias(
                encoder,
                &cross_values[index],
                layer.cross_v.bias.as_ref(),
                frames,
                dim,
            )?;
        }
        guard.end();
        commit_and_wait(command_buffer)?;

        Ok(WhisperDecodeKv {
            self_keys,
            self_values,
            cross_keys,
            cross_values,
            cross_len: frames,
            len: 0,
            capacity,
        })
    }

    /// Allocates a resident `[len]` f32 buffer (not memoized) for the decoder KV state.
    ///
    /// # Errors
    ///
    /// Returns an error if `len` overflows.
    pub(crate) fn alloc_resident_f32(&self, len: usize) -> Result<Buffer> {
        Ok(self
            .device
            .new_buffer(byte_len::<f32>(len)?, MTLResourceOptions::StorageModeShared))
    }
}

/// GPU weights (memoized) of the Whisper mel conv frontend.
pub(crate) struct WhisperConvWeights {
    /// conv1 `[d_model, num_mel_bins·kernel]` (memory conv1_weight `[out,in,k]`).
    pub conv1_weight: Buffer,
    pub conv1_weight_na: Option<Buffer>,
    pub conv1_bias: Buffer,
    /// conv2 `[d_model, d_model·kernel]`.
    pub conv2_weight: Buffer,
    pub conv2_weight_na: Option<Buffer>,
    pub conv2_bias: Buffer,
    /// Encoder position table `[≥out_frames2, d_model]`.
    pub positions: Buffer,
    pub num_mel_bins: usize,
    pub d_model: usize,
    pub kernel: usize,
}

/// Whisper f32 matrix already materialized in a Metal buffer.
pub(crate) struct WhisperResidentMatrix {
    pub buffer: Buffer,
    pub rows: usize,
    pub cols: usize,
}

/// GPU weights (memoized) of a Whisper norm.
pub(crate) struct WhisperResidentNorm {
    pub weight: Buffer,
    pub bias: Buffer,
}

/// GPU weights of a Whisper dense projection (optional bias).
pub(crate) struct WhisperResidentProj {
    /// Row-major f32 weights `[N,K]`; `None` when the bf16 NA GEMM always
    /// replaces it (encoder), to avoid keeping a never-read GPU copy.
    pub weight: Option<Buffer>,
    pub bias: Option<Buffer>,
    /// bf16 transposed weights `rhs^T [K,N]` for the NA GEMM (Some if `SARAGOSSA_STT_BF16`).
    pub weight_na: Option<Buffer>,
    /// Row-major bf16 weights `[N,K]` for the M=1 decode QMV.
    pub weight_bf16: Option<Buffer>,
}

impl WhisperResidentProj {
    fn f32_weight(&self) -> Result<&Buffer> {
        self.weight
            .as_ref()
            .ok_or_else(|| InferError::Config("Whisper projection without f32 weights".to_string()))
    }
}

/// GPU weights of a Whisper encoder layer.
pub(crate) struct WhisperResidentLayer {
    pub self_ln: WhisperResidentNorm,
    pub q: WhisperResidentProj,
    pub k: WhisperResidentProj,
    pub v: WhisperResidentProj,
    /// Stacked `[q; k; v]` `[3d, d]` (diarization, `SARAGOSSA_DIAR_FUSED_QKV=1`):
    /// a single GEMM replaces the three. Ignored by the bf16 NA path.
    pub qkv: Option<WhisperResidentProj>,
    pub o: WhisperResidentProj,
    pub final_ln: WhisperResidentNorm,
    pub fc1: WhisperResidentProj,
    pub fc2: WhisperResidentProj,
}

/// GPU weights of the resident Whisper encoder (prepared once by `whisper.rs`).
pub(crate) struct WhisperResidentEncoder {
    pub layers: Vec<WhisperResidentLayer>,
    pub encoder_ln: WhisperResidentNorm,
    pub d_model: usize,
    pub heads: usize,
    pub ffn_dim: usize,
    pub eps: f32,
    /// Rotate-half RoPE on q and k before attention (Nemotron diarization);
    /// `None` for Whisper, whose positions are learned.
    #[cfg(feature = "diar")]
    pub rope_theta: Option<f32>,
}

/// GPU weights of a Whisper decoder layer (self-attn + cross-attn + FFN).
pub(crate) struct WhisperDecodeLayer {
    pub self_ln: WhisperResidentNorm,
    pub q: WhisperResidentProj,
    pub k: WhisperResidentProj,
    pub v: WhisperResidentProj,
    pub o: WhisperResidentProj,
    pub cross_ln: WhisperResidentNorm,
    pub cross_q: WhisperResidentProj,
    pub cross_k: WhisperResidentProj,
    pub cross_v: WhisperResidentProj,
    pub cross_o: WhisperResidentProj,
    pub final_ln: WhisperResidentNorm,
    pub fc1: WhisperResidentProj,
    pub fc2: WhisperResidentProj,
}

/// GPU weights of the resident Whisper decoder (prepared once by `whisper.rs`).
pub(crate) struct WhisperResidentDecoder {
    pub layers: Vec<WhisperDecodeLayer>,
    pub final_ln: WhisperResidentNorm,
    pub lm_head: MetalLinearWeightBuffers,
    pub d_model: usize,
    pub heads: usize,
    pub ffn_dim: usize,
    pub eps: f32,
}

/// Resident decoder KV state (append-only self + static cross), mutable
/// between tokens. Memoized GPU buffers, allocated once per utterance.
pub(crate) struct WhisperDecodeKv {
    pub self_keys: Vec<Buffer>,
    pub self_values: Vec<Buffer>,
    pub cross_keys: Vec<Buffer>,
    pub cross_values: Vec<Buffer>,
    pub cross_len: usize,
    pub len: usize,
    pub capacity: usize,
}

/// Output requested at a resident Whisper decode step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WhisperStepEmit {
    /// Advances the KV without output (prefix).
    Nothing,
    /// GPU argmax of the head: only the token id is read back.
    Argmax,
    /// Reads back the hidden state before the final LayerNorm, for full logits.
    Hidden,
}

/// Result of a resident Whisper decode step.
#[derive(Debug)]
pub(crate) enum WhisperStepOutput {
    Advanced,
    Token(u32),
    Hidden(Vec<f32>),
}
