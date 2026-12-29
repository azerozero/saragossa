//! Resident GPU forward pass of the TTS codec vocoder (`decoder.decoder` loop).
//!
//! The CPU codec (`tts_codec.rs`) is compute-bound: ~94 % of its time goes into
//! three convolutions (`causal_conv1d`, `causal_transpose1d`, `conv1d_nopad`) at
//! resolutions up to 1920×N. This module ports that section to the GPU and keeps
//! the tensors **resident**: a single command buffer, no intermediate readback
//! (memory barriers between dependent dispatches), one final read of the PCM.
//! The Snake-β activations and the residual addition also run on the GPU so the
//! hot section never goes back through the CPU.
//!
//! The rest (RVQ, `pre_transformer`, upsampling/`convnext` loop) stays on the
//! CPU: it is marginal (~5 %) and would otherwise require porting
//! LayerNorm/Linear/GELU.
//!
//! **Separate** Metal library (kernels below, compiled independently): no kernel
//! shared with the LLM is touched. GPU numerics differ from the CPU scalar
//! reduction at the f32 rounding level (FMA / order); the gate is an audio
//! tolerance (see the `tts_codec` tests), not byte equality.

#![cfg(gpu_metal)]

use crate::metal_backend::{
    checked_buffer, commit_and_wait, compile_library, install_dispatch_barrier_scope, pipeline,
    post_dispatch_barrier, read_f32_buffer, shared_f32_buffer,
};
use crate::tts::TtsDecoderConfig;
use crate::{InferError, Result, Tensor};
use metal::{
    Buffer, CommandQueue, ComputeCommandEncoderRef, ComputePipelineState, Device,
    MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::ffi::c_void;

mod prefix;
#[cfg(test)]
mod profile;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use profile::KernelTime;

const CODEC_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

// conv1d gather (causal AND valid/nopad): one thread per (out_ch, out_time).
// Weights reordered to [out_dim, k, in_per_group] (same values as the CPU version).
// p = [out_time, out_dim, in_per_group, k, dilation, pad, out_per_group, channels, x_time, has_bias, out_start]
kernel void codec_conv1d_f32(
    device const float* x      [[buffer(0)]],
    device const float* w      [[buffer(1)]],
    device const float* bias   [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant uint* p           [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint out_time = p[0];
    uint out_dim = p[1];
    uint oc = gid.x;
    uint t = gid.y;
    if (oc >= out_dim || t >= out_time) { return; }
    uint in_per_group = p[2];
    uint ksize = p[3];
    uint dilation = p[4];
    uint pad = p[5];
    uint out_per_group = p[6];
    uint channels = p[7];
    uint x_time = p[8];
    uint has_bias = p[9];
    uint out_start = p[10];
    uint group = oc / out_per_group;
    uint in_start = group * in_per_group;
    float acc = (has_bias != 0u) ? bias[oc] : 0.0f;
    for (uint k = 0; k < ksize; ++k) {
        int src = int(t + out_start) + int(k * dilation) - int(pad);
        if (src < 0 || src >= int(x_time)) { continue; }
        uint xbase = uint(src) * channels + in_start;
        uint wbase = (oc * ksize + k) * in_per_group;
        for (uint ic = 0; ic < in_per_group; ++ic) {
            acc += x[xbase + ic] * w[wbase + ic];
        }
    }
    out[t * out_dim + oc] = acc;
}

// 1d transposed conv, gather form: one thread per (out_ch, out_time).
// Weights reordered to [out_dim, k, in_dim]. p = [out_time, out_dim, in_dim, k, stride, x_time, has_bias, out_start]
kernel void codec_transpose1d_f32(
    device const float* x      [[buffer(0)]],
    device const float* w      [[buffer(1)]],
    device const float* bias   [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant uint* p           [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint out_time = p[0];
    uint out_dim = p[1];
    uint oc = gid.x;
    uint out_row = gid.y;
    if (oc >= out_dim || out_row >= out_time) { return; }
    uint pp = out_row + p[7];
    uint in_dim = p[2];
    uint ksize = p[3];
    uint stride = p[4];
    uint x_time = p[5];
    uint has_bias = p[6];
    uint t_max = min(pp / stride, x_time - 1u);
    uint t_min = (pp >= ksize) ? ((pp - ksize) / stride + 1u) : 0u;
    float acc = 0.0f;
    for (uint t = t_min; t <= t_max; ++t) {
        uint k = pp - t * stride;
        uint xbase = t * in_dim;
        uint wbase = (oc * ksize + k) * in_dim;
        for (uint ic = 0; ic < in_dim; ++ic) {
            acc += x[xbase + ic] * w[wbase + ic];
        }
    }
    if (has_bias != 0u) { acc += bias[oc]; }
    out[out_row * out_dim + oc] = acc;
}

// Tiled conv1d and transposed conv (implicit im2col): threadgroup of 128
// threads, tile of (16·TM) rows × 32 output channels, TM×4 outputs per thread,
// inputs and weights staged in threadgroup memory in slices of 16 input channels.
// TM = 4 (64 rows) by default, TM = 1 (16 rows) when the grid would be too
// small to occupy the GPU.
// Each output keeps the accumulation order of the gather kernel (bias first for
// the conv, last for the transposed one; taps then channels in increasing
// order): an out-of-bounds row loads 0 instead of being skipped, which leaves
// the accumulator unchanged unless it is a signed zero. Only exception: a NaN or
// infinite weight gives 0·w = NaN where the gather skipped the tap; the codec
// weights are finite.
// p = [out_time, out_dim, inner, ksize, dilation, pad, x_time, has_bias, out_start,
//      transpose, stride, taps, has_residual]
// Conv: output row `row`, tap k reads x[row + out_start + k·dilation - pad].
// Transposed (phase r = grid z): row q = out_start/stride + i, tap j reads
// x[q - (taps-1) + j] with weight k = r + (taps-1-j)·stride, output i·stride + r.
#define CT_BN 32u
#define CT_BK 16u
template <uint TM>
inline void codec_conv_tiled(
    device const float* x,
    device const float* w,
    device const float* bias,
    device float* out,
    constant uint* p,
    device const float* residual,
    uint3 tg,
    uint tid,
    threadgroup float* xs,
    threadgroup float* ws
) {
    constexpr uint BM = 16u * TM;
    constexpr uint XS = BM + 1u;
    constexpr uint WS = CT_BN + 1u;
    const uint out_time = p[0];
    const uint out_dim = p[1];
    const uint inner = p[2];
    const uint ksize = p[3];
    const uint dilation = p[4];
    const uint pad = p[5];
    const int x_time = int(p[6]);
    const bool has_bias = p[7] != 0u;
    const uint out_start = p[8];
    const bool transpose = p[9] != 0u;
    const uint stride = p[10];
    const uint taps = p[11];
    const bool has_residual = p[12] != 0u;
    const uint phase = tg.z;
    const uint oc0 = tg.x * CT_BN;
    const uint i0 = tg.y * BM;
    const uint tx = tid & 7u;
    const uint ty = tid >> 3u;
    float acc[TM][4];
    for (uint j = 0u; j < 4u; ++j) {
        const float b0 = (!transpose && has_bias) ? bias[oc0 + tx + 8u * j] : 0.0f;
        for (uint i = 0u; i < TM; ++i) { acc[i][j] = b0; }
    }
    const uint q0 = transpose ? out_start / stride : 0u;
    for (uint tap = 0u; tap < taps; ++tap) {
        const uint k = transpose ? phase + (taps - 1u - tap) * stride : tap;
        for (uint ic0 = 0u; ic0 < inner; ic0 += CT_BK) {
            for (uint e = 0u; e < 2u * TM; ++e) {
                const uint lin = tid + 128u * e;
                const uint r = lin / CT_BK;
                const uint c = lin % CT_BK;
                const int src = transpose
                    ? int(q0 + i0 + r) - int(taps - 1u) + int(tap)
                    : int(i0 + r + out_start + k * dilation) - int(pad);
                const bool ok = src >= 0 && src < x_time;
                xs[c * XS + r] = ok ? x[uint(src) * inner + ic0 + c] : 0.0f;
            }
            for (uint e = 0u; e < 4u; ++e) {
                const uint lin = tid + 128u * e;
                const uint n = lin / CT_BK;
                const uint c = lin % CT_BK;
                ws[c * WS + n] = w[((oc0 + n) * ksize + k) * inner + ic0 + c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < CT_BK; ++kk) {
                float xv[TM];
                float wv[4];
                for (uint i = 0u; i < TM; ++i) { xv[i] = xs[kk * XS + ty + 16u * i]; }
                for (uint j = 0u; j < 4u; ++j) { wv[j] = ws[kk * WS + tx + 8u * j]; }
                for (uint i = 0u; i < TM; ++i) {
                    for (uint j = 0u; j < 4u; ++j) { acc[i][j] += xv[i] * wv[j]; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = 0u; i < TM; ++i) {
        const uint li = i0 + ty + 16u * i;
        const uint row = transpose ? li * stride + phase : li;
        if (row >= out_time) { continue; }
        for (uint j = 0u; j < 4u; ++j) {
            const uint oc = oc0 + tx + 8u * j;
            float v = acc[i][j];
            if (transpose && has_bias) { v += bias[oc]; }
            if (has_residual) { v = residual[row * out_dim + oc] + v; }
            out[row * out_dim + oc] = v;
        }
    }
}

#define CODEC_CONV_TILED_KERNEL(NAME, TM)                                         \
kernel void NAME(                                                                 \
    device const float* x        [[buffer(0)]],                                   \
    device const float* w        [[buffer(1)]],                                   \
    device const float* bias     [[buffer(2)]],                                   \
    device float* out            [[buffer(3)]],                                   \
    constant uint* p             [[buffer(4)]],                                   \
    device const float* residual [[buffer(5)]],                                   \
    uint3 tg [[threadgroup_position_in_grid]],                                    \
    uint tid [[thread_index_in_threadgroup]]                                      \
) {                                                                               \
    threadgroup float xs[CT_BK * (16u * TM + 1u)];                                \
    threadgroup float ws[CT_BK * (CT_BN + 1u)];                                   \
    codec_conv_tiled<TM>(x, w, bias, out, p, residual, tg, tid, xs, ws);          \
}
CODEC_CONV_TILED_KERNEL(codec_conv_tiled_f32, 4u)
CODEC_CONV_TILED_KERNEL(codec_conv_tiled_small_f32, 1u)

// Snake-β: one thread per element. a_exp/b_exp = exp(alpha)/exp(beta) per channel,
// precomputed on the CPU (identical to the CPU version). p = [total, channels]
kernel void codec_snake_beta_f32(
    device const float* x      [[buffer(0)]],
    device const float* a_exp  [[buffer(1)]],
    device const float* b_exp  [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant uint* p           [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p[0];
    if (gid >= total) { return; }
    uint channels = p[1];
    uint ch = gid % channels;
    float v = x[gid];
    float s = sin(v * a_exp[ch]);
    out[gid] = v + (s * s) / (b_exp[ch] + 1.0e-9f);
}

// Element-wise addition (residual connection). p = [total]
kernel void codec_add_f32(
    device const float* a      [[buffer(0)]],
    device const float* b      [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant uint* p           [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p[0];
    if (gid >= total) { return; }
    out[gid] = a[gid] + b[gid];
}

// Concatenates a `[context_time, channels]` context and the new `[time, channels]` block.
// p = [total, context_total]
kernel void codec_concat_rows_f32(
    device const float* context [[buffer(0)]],
    device const float* x       [[buffer(1)]],
    device float* out           [[buffer(2)]],
    constant uint* p            [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p[0];
    if (gid >= total) { return; }
    uint context_total = p[1];
    if (gid < context_total) {
        out[gid] = context[gid];
    } else {
        out[gid] = x[gid - context_total];
    }
}

// Copies the last rows of a `[time, channels]` tensor into a context.
// p = [total, channels, start_row]
kernel void codec_tail_rows_f32(
    device const float* x [[buffer(0)]],
    device float* out     [[buffer(1)]],
    constant uint* p      [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p[0];
    if (gid >= total) { return; }
    uint channels = p[1];
    uint start_row = p[2];
    uint row = gid / channels;
    uint ch = gid - row * channels;
    out[gid] = x[(start_row + row) * channels + ch];
}
"#;

const TG_2D: (u64, u64) = (32, 8);
const TG_1D: u64 = 256;
/// Tile of `codec_conv_tiled_f32`: rows (16·TM, TM = 4), output channels
/// (`CT_BN`), input channels per slice (`CT_BK`) and threads of the `tid`
/// layout. Consistency with the Metal source is checked by the test
/// `tile_constants_match_metal_source`.
const TILE_M: u64 = 64;
const TILE_N: usize = 32;
const TILE_K: usize = 16;
const TILE_THREADS: u64 = 128;
/// Grid threshold (threadgroups with 64-row tiles) below which the 16-row tiles
/// take over: 2 per core on a 40-core M5 Max.
///
/// NOTE: the threshold is tuned on the M5 Max (40 GPU cores); a chip with fewer
/// cores keeps an identical PCM (same accumulation) but may prefer another threshold.
const TILE_SMALL_BELOW: u64 = 80;

/// Metadata and GPU buffer of a convolution (weights reordered once).
#[derive(Debug)]
struct GpuConv {
    wkc: Buffer,
    bias: Option<Buffer>,
    out_dim: usize,
    inner: usize,
    kernel: usize,
    /// Convolution groups (1, or `out_dim` for depthwise).
    groups: usize,
}

impl GpuConv {
    fn in_channels(&self) -> usize {
        self.inner * self.groups
    }
}

/// GPU buffers of a Snake-β activation (`exp(alpha)`/`exp(beta)` per channel).
#[derive(Debug)]
struct GpuSnake {
    a_exp: Buffer,
    b_exp: Buffer,
    channels: usize,
}

/// Resident GPU forward pass of the vocoder (`decoder.decoder` section + tail).
#[derive(Debug)]
pub(crate) struct CodecGpu {
    device: Device,
    queue: CommandQueue,
    conv_pipeline: ComputePipelineState,
    transpose_pipeline: ComputePipelineState,
    snake_pipeline: ComputePipelineState,
    add_pipeline: ComputePipelineState,
    concat_pipeline: ComputePipelineState,
    tail_pipeline: ComputePipelineState,
    tiled_pipeline: ComputePipelineState,
    tiled_small_pipeline: ComputePipelineState,
    /// Tiled convolutions (`SARAGOSSA_TTS_CODEC_CONV_TILED`).
    conv_tiled: bool,
    convs: HashMap<String, GpuConv>,
    transposes: HashMap<String, GpuConv>,
    snakes: HashMap<String, GpuSnake>,
    upsample_rates: Vec<usize>,
    /// GPU prefix (RVQ → upsampling); `None` means the CPU prefix.
    prefix: Option<prefix::GpuPrefix>,
}

/// Streaming state of the GPU codec: causal contexts per conv/transpose layer.
#[derive(Debug, Default)]
pub(crate) struct CodecGpuStream {
    contexts: HashMap<String, GpuContext>,
    /// Resident K/V cache of the `pre_transformer`, per layer (GPU prefix).
    kv: Vec<Option<prefix::GpuKv>>,
}

#[cfg(test)]
impl CodecGpuStream {
    pub(crate) fn capture_audio_state(&self) -> Result<()> {
        use crate::metal_backend::ops::shadow::audio;
        let mut contexts = self.contexts.iter().collect::<Vec<_>>();
        contexts.sort_by_key(|(name, _)| *name);
        assert!(!contexts.is_empty());
        for (name, ctx) in contexts {
            audio::floats(
                name,
                &read_f32_buffer(&ctx.buffer, ctx.time * ctx.channels)?,
            );
        }
        for kv in self.kv.iter().flatten() {
            kv.capture_audio_state()?;
        }
        Ok(())
    }
}

#[derive(Debug)]
struct GpuContext {
    buffer: Buffer,
    time: usize,
    channels: usize,
}

/// GPU tensor `[time, channels]` (row-major), possibly taken from the pool.
struct GpuNlc {
    buffer: Buffer,
    pool_index: Option<usize>,
    time: usize,
    channels: usize,
}

impl GpuNlc {
    fn len(&self) -> usize {
        self.time * self.channels
    }
}

/// Reusable slot of the intermediate pool.
struct PoolSlot {
    buffer: Buffer,
    len: usize,
    busy: bool,
}

/// Pool of intermediate buffers (reused by exact length, aliasing prevented by
/// the `busy` flag). All passes are serialized by memory barriers, so reusing a
/// released slot is safe: the last read was encoded before the new write.
struct BufPool {
    device: Device,
    options: MTLResourceOptions,
    slots: Vec<PoolSlot>,
}

impl BufPool {
    fn new(device: Device, options: MTLResourceOptions) -> Self {
        Self {
            device,
            options,
            slots: Vec::new(),
        }
    }

    fn acquire(&mut self, time: usize, channels: usize) -> Result<GpuNlc> {
        let len = time
            .checked_mul(channels)
            .filter(|n| *n > 0)
            .ok_or_else(|| InferError::Metal("zero-sized codec GPU buffer".to_string()))?;
        let free = self.slots.iter().position(|s| !s.busy && s.len == len);
        let index = match free {
            Some(index) => index,
            None => {
                let bytes = u64::try_from(len * std::mem::size_of::<f32>()).map_err(|_| {
                    InferError::Metal("codec buffer size does not fit in u64".to_string())
                })?;
                self.slots.push(PoolSlot {
                    buffer: checked_buffer(&self.device, bytes, self.options)?,
                    len,
                    busy: false,
                });
                self.slots.len() - 1
            }
        };
        self.slots[index].busy = true;
        Ok(GpuNlc {
            buffer: self.slots[index].buffer.clone(),
            pool_index: Some(index),
            time,
            channels,
        })
    }

    fn release(&mut self, tensor: GpuNlc) {
        if let Some(index) = tensor.pool_index {
            if let Some(slot) = self.slots.get_mut(index) {
                slot.busy = false;
            }
        }
    }
}

impl CodecGpu {
    fn trace_stream_memory(&self, state: &CodecGpuStream, pool: &BufPool) {
        if !crate::tts::memory::enabled() {
            return;
        }
        crate::tts::memory::checkpoint(
            "codec_stream",
            &[
                (
                    "codec_scratch",
                    pool.slots
                        .iter()
                        .map(|slot| slot.buffer.allocated_size() as usize)
                        .sum(),
                ),
                (
                    "codec_context",
                    state
                        .contexts
                        .values()
                        .map(|context| context.buffer.allocated_size() as usize)
                        .sum(),
                ),
                (
                    "codec_kv",
                    state
                        .kv
                        .iter()
                        .flatten()
                        .map(prefix::GpuKv::allocated_bytes)
                        .sum(),
                ),
            ],
        );
    }

    /// Switches the convolutions to tiles (gather vs tiled oracles).
    #[cfg(test)]
    pub(crate) fn set_conv_tiled(&mut self, enabled: bool) {
        self.conv_tiled = enabled;
    }

    /// Creates an empty state for decoding a codec stream by suffixes.
    pub(crate) fn new_stream(&self) -> CodecGpuStream {
        CodecGpuStream::default()
    }

    /// Builds the GPU forward pass: compiles the kernels and uploads all the
    /// weights of the resident section (`decoder.decoder.*`) once.
    ///
    /// # Errors
    ///
    /// Returns an error if Metal is unavailable, if compilation fails, or if an
    /// expected weight is missing or malformed.
    pub(crate) fn new(weights: &HashMap<String, Tensor>, cfg: &TtsDecoderConfig) -> Result<Self> {
        let upsample_rates = cfg
            .upsample_rates
            .iter()
            .map(|rate| usize::try_from(*rate))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| InferError::Config("negative codec upsample_rate".to_string()))?;
        let mut gpu = Self::without_weights(upsample_rates)?;
        gpu.register_weights(weights)?;
        if crate::runtime_flags::tts_codec_gpu_prefix_enabled() {
            gpu.register_prefix(weights, cfg)?;
        }
        Ok(gpu)
    }

    /// Device, queue and compiled pipelines, with no weight registered.
    fn without_weights(upsample_rates: Vec<usize>) -> Result<Self> {
        let device = Device::system_default()
            .ok_or_else(|| InferError::Metal("no Metal device for the codec".to_string()))?;
        let queue = device.new_command_queue();
        // One compilation for the eight pipelines: same source, same options.
        let library = compile_library(&device, CODEC_KERNELS, true, "codec")?;
        let compile = |name: &str| pipeline(&library, &device, name);
        let conv_pipeline = compile("codec_conv1d_f32")?;
        let transpose_pipeline = compile("codec_transpose1d_f32")?;
        let snake_pipeline = compile("codec_snake_beta_f32")?;
        let add_pipeline = compile("codec_add_f32")?;
        let concat_pipeline = compile("codec_concat_rows_f32")?;
        let tail_pipeline = compile("codec_tail_rows_f32")?;
        let tiled_pipeline = compile("codec_conv_tiled_f32")?;
        let tiled_small_pipeline = compile("codec_conv_tiled_small_f32")?;
        Ok(Self {
            device,
            queue,
            conv_pipeline,
            transpose_pipeline,
            snake_pipeline,
            add_pipeline,
            concat_pipeline,
            tail_pipeline,
            tiled_pipeline,
            tiled_small_pipeline,
            conv_tiled: crate::runtime_flags::tts_codec_conv_tiled_enabled(),
            convs: HashMap::new(),
            transposes: HashMap::new(),
            snakes: HashMap::new(),
            upsample_rates,
            prefix: None,
        })
    }

    /// Registers (reorders and uploads) the weights of the whole resident section.
    fn register_weights(&mut self, weights: &HashMap<String, Tensor>) -> Result<()> {
        self.register_conv(weights, "decoder.decoder.0.conv")?;
        let blocks = self.upsample_rates.len();
        for block in 1..=blocks {
            self.register_snake(weights, &format!("decoder.decoder.{block}.block.0"))?;
            self.register_transpose(weights, &format!("decoder.decoder.{block}.block.1.conv"))?;
            for slot in [2_usize, 3, 4] {
                let prefix = format!("decoder.decoder.{block}.block.{slot}");
                self.register_snake(weights, &format!("{prefix}.act1"))?;
                self.register_conv(weights, &format!("{prefix}.conv1.conv"))?;
                self.register_snake(weights, &format!("{prefix}.act2"))?;
                self.register_conv(weights, &format!("{prefix}.conv2.conv"))?;
            }
        }
        let tail_snake = blocks + 1;
        let tail_conv = blocks + 2;
        self.register_snake(weights, &format!("decoder.decoder.{tail_snake}"))?;
        self.register_conv(weights, &format!("decoder.decoder.{tail_conv}.conv"))?;
        Ok(())
    }

    fn register_conv(&mut self, weights: &HashMap<String, Tensor>, prefix: &str) -> Result<()> {
        let weight = weight_of(weights, &format!("{prefix}.weight"))?;
        let [out_dim, inner, kernel] = conv_shape(weight, prefix)?;
        // Reorder [out, in, k] -> [out, k, in] (identical to `causal_conv1d`).
        let mut wkc = vec![0.0_f32; out_dim * inner * kernel];
        let wdata = weight.data();
        for oc in 0..out_dim {
            for kk in 0..kernel {
                for ic in 0..inner {
                    wkc[(oc * kernel + kk) * inner + ic] = wdata[(oc * inner + ic) * kernel + kk];
                }
            }
        }
        let bias = self.upload_bias(weights, prefix)?;
        let conv = GpuConv {
            wkc: self.upload(&wkc)?,
            bias,
            out_dim,
            inner,
            kernel,
            groups: 1,
        };
        self.convs.insert(prefix.to_string(), conv);
        Ok(())
    }

    fn register_transpose(
        &mut self,
        weights: &HashMap<String, Tensor>,
        prefix: &str,
    ) -> Result<()> {
        let weight = weight_of(weights, &format!("{prefix}.weight"))?;
        let [in_dim, out_dim, kernel] = conv_shape(weight, prefix)?;
        // Reorder [in, out, k] -> [out, k, in] (identical to `causal_transpose1d`).
        let mut wkc = vec![0.0_f32; out_dim * in_dim * kernel];
        let wdata = weight.data();
        for oc in 0..out_dim {
            for kk in 0..kernel {
                for ic in 0..in_dim {
                    wkc[(oc * kernel + kk) * in_dim + ic] =
                        wdata[(ic * out_dim + oc) * kernel + kk];
                }
            }
        }
        let bias = self.upload_bias(weights, prefix)?;
        let conv = GpuConv {
            wkc: self.upload(&wkc)?,
            bias,
            out_dim,
            inner: in_dim,
            kernel,
            groups: 1,
        };
        self.transposes.insert(prefix.to_string(), conv);
        Ok(())
    }

    fn register_snake(&mut self, weights: &HashMap<String, Tensor>, prefix: &str) -> Result<()> {
        let alpha = channel_vec(weight_of(weights, &format!("{prefix}.alpha"))?)?;
        let beta = channel_vec(weight_of(weights, &format!("{prefix}.beta"))?)?;
        if alpha.len() != beta.len() {
            return Err(InferError::Dimension(format!(
                "snake {prefix}: alpha={} beta={}",
                alpha.len(),
                beta.len()
            )));
        }
        let a_exp: Vec<f32> = alpha.iter().map(|v| v.exp()).collect();
        let b_exp: Vec<f32> = beta.iter().map(|v| v.exp()).collect();
        let snake = GpuSnake {
            channels: a_exp.len(),
            a_exp: self.upload(&a_exp)?,
            b_exp: self.upload(&b_exp)?,
        };
        self.snakes.insert(prefix.to_string(), snake);
        Ok(())
    }

    fn upload_bias(
        &self,
        weights: &HashMap<String, Tensor>,
        prefix: &str,
    ) -> Result<Option<Buffer>> {
        match weights.get(&format!("{prefix}.bias")) {
            Some(bias) => Ok(Some(self.upload(channel_slice(bias)?)?)),
            None => Ok(None),
        }
    }

    fn upload(&self, data: &[f32]) -> Result<Buffer> {
        if data.is_empty() {
            return Err(InferError::Metal("empty codec GPU upload".to_string()));
        }
        shared_f32_buffer(&self.device, data)
    }

    /// Decodes the resident section (from `decoder.decoder.0` to the tail) on the
    /// GPU and returns the mono PCM **unclamped** (the `[-1,1]` clamp stays on the
    /// CPU, as in `decode_codes`). `hidden` is the CPU output of the upsampling
    /// loop.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension is incompatible or if Metal fails.
    pub(crate) fn decode_tail(
        &self,
        hidden_time: usize,
        hidden_channels: usize,
        hidden: &[f32],
    ) -> Result<Vec<f32>> {
        if hidden.len() != hidden_time * hidden_channels {
            return Err(InferError::Dimension(format!(
                "codec GPU hidden [{hidden_time},{hidden_channels}] != {} values",
                hidden.len()
            )));
        }
        let options = MTLResourceOptions::StorageModeShared;
        let mut pool = BufPool::new(self.device.clone(), options);
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        // Memory barrier after every dispatch: the chain is sequential, the
        // intermediates stay resident, and there is no CPU read before the end.
        let _barrier_scope = install_dispatch_barrier_scope();

        let input = GpuNlc {
            buffer: shared_f32_buffer(&self.device, hidden)?,
            pool_index: None,
            time: hidden_time,
            channels: hidden_channels,
        };

        // decoder.decoder.0: causal 1×1 conv (dilation 1).
        let mut cur = self.conv(
            encoder,
            &mut pool,
            &input,
            "decoder.decoder.0.conv",
            1,
            false,
            None,
        )?;
        pool.release(input);

        let blocks = self.upsample_rates.len();
        for block in 1..=blocks {
            let stride = self.upsample_rates[block - 1];
            let snaked = self.snake(
                encoder,
                &mut pool,
                &cur,
                &format!("decoder.decoder.{block}.block.0"),
            )?;
            pool.release(cur);
            cur = self.transpose(
                encoder,
                &mut pool,
                &snaked,
                &format!("decoder.decoder.{block}.block.1.conv"),
                stride,
            )?;
            pool.release(snaked);
            for (slot, dilation) in [(2_usize, 1_usize), (3, 3), (4, 9)] {
                let prefix = format!("decoder.decoder.{block}.block.{slot}");
                cur = self.residual_unit(encoder, &mut pool, cur, &prefix, dilation)?;
            }
        }

        let tail_snake = blocks + 1;
        let tail_conv = blocks + 2;
        let snaked = self.snake(
            encoder,
            &mut pool,
            &cur,
            &format!("decoder.decoder.{tail_snake}"),
        )?;
        pool.release(cur);
        let wav = self.conv(
            encoder,
            &mut pool,
            &snaked,
            &format!("decoder.decoder.{tail_conv}.conv"),
            1,
            false,
            None,
        )?;
        pool.release(snaked);

        if wav.channels != 1 {
            return Err(InferError::Dimension(format!(
                "codec GPU wav expected mono, got {} channels",
                wav.channels
            )));
        }
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        read_f32_buffer(&wav.buffer, wav.len())
    }

    /// Residual unit: `out = x + conv2(snake(conv1(snake(x))))`.
    fn residual_unit(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pool: &mut BufPool,
        x: GpuNlc,
        prefix: &str,
        dilation: usize,
    ) -> Result<GpuNlc> {
        let h = self.snake(encoder, pool, &x, &format!("{prefix}.act1"))?;
        let h2 = self.conv(
            encoder,
            pool,
            &h,
            &format!("{prefix}.conv1.conv"),
            dilation,
            false,
            None,
        )?;
        pool.release(h);
        let h3 = self.snake(encoder, pool, &h2, &format!("{prefix}.act2"))?;
        pool.release(h2);
        // conv2 + residual connection in one dispatch (`x + conv2(...)`).
        let out = self.conv(
            encoder,
            pool,
            &h3,
            &format!("{prefix}.conv2.conv"),
            1,
            true,
            Some(&x),
        )?;
        pool.release(h3);
        pool.release(x);
        Ok(out)
    }

    /// Causal conv1d (`nopad=false`, `pad=(k-1)·dilation`, `out_time=x_time`) or
    /// valid conv1d (`nopad=true`, `pad=0`, `out_time=x_time-k+1`). Groups = 1.
    #[allow(
        clippy::too_many_arguments,
        reason = "hot codec GPU primitive: shape and residual follow the Metal dispatch"
    )]
    fn conv(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pool: &mut BufPool,
        x: &GpuNlc,
        prefix: &str,
        dilation: usize,
        nopad: bool,
        residual: Option<&GpuNlc>,
    ) -> Result<GpuNlc> {
        self.conv_with_start(encoder, pool, x, prefix, dilation, nopad, 0, residual)
    }

    /// Causal 1d transposed conv (groups = 1), `out_time = x_time·stride`.
    fn transpose(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pool: &mut BufPool,
        x: &GpuNlc,
        prefix: &str,
        stride: usize,
    ) -> Result<GpuNlc> {
        // out_time = (x_time-1)·stride + kernel - (kernel - stride) = x_time·stride
        // (identical to the causal trim of `causal_transpose1d`).
        let out_time = x.time.checked_mul(stride).ok_or_else(|| {
            InferError::Dimension(format!("transpose GPU {prefix} time overflows"))
        })?;
        self.transpose_with_start(encoder, pool, x, prefix, stride, 0, out_time)
    }

    fn snake(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pool: &mut BufPool,
        x: &GpuNlc,
        prefix: &str,
    ) -> Result<GpuNlc> {
        let snake = self
            .snakes
            .get(prefix)
            .ok_or_else(|| InferError::MissingWeight(format!("snake GPU {prefix}")))?;
        if x.channels != snake.channels {
            return Err(InferError::Dimension(format!(
                "snake GPU {prefix} channels={} got {}",
                snake.channels, x.channels
            )));
        }
        let out = pool.acquire(x.time, x.channels)?;
        let params = [u32_of(out.len())?, u32_of(x.channels)?];
        encoder.set_compute_pipeline_state(&self.snake_pipeline);
        encoder.set_buffer(0, Some(&x.buffer), 0);
        encoder.set_buffer(1, Some(&snake.a_exp), 0);
        encoder.set_buffer(2, Some(&snake.b_exp), 0);
        encoder.set_buffer(3, Some(&out.buffer), 0);
        set_params(encoder, 4, &params);
        dispatch_1d(encoder, out.len());
        post_dispatch_barrier(encoder);
        Ok(out)
    }

    fn add(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pool: &mut BufPool,
        a: &GpuNlc,
        b: &GpuNlc,
    ) -> Result<GpuNlc> {
        if a.time != b.time || a.channels != b.channels {
            return Err(InferError::Dimension(format!(
                "add GPU [{},{}] vs [{},{}]",
                a.time, a.channels, b.time, b.channels
            )));
        }
        let out = pool.acquire(a.time, a.channels)?;
        let params = [u32_of(out.len())?];
        encoder.set_compute_pipeline_state(&self.add_pipeline);
        encoder.set_buffer(0, Some(&a.buffer), 0);
        encoder.set_buffer(1, Some(&b.buffer), 0);
        encoder.set_buffer(2, Some(&out.buffer), 0);
        set_params(encoder, 3, &params);
        dispatch_1d(encoder, out.len());
        post_dispatch_barrier(encoder);
        Ok(out)
    }

    /// Decodes a suffix of `hidden`, reusing the causal contexts.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension is incompatible or if Metal fails.
    pub(crate) fn decode_tail_streaming(
        &self,
        state: &mut CodecGpuStream,
        hidden_time: usize,
        hidden_channels: usize,
        hidden: &[f32],
    ) -> Result<Vec<f32>> {
        if hidden_time == 0 {
            return Ok(Vec::new());
        }
        if hidden.len() != hidden_time * hidden_channels {
            return Err(InferError::Dimension(format!(
                "codec GPU streaming hidden [{hidden_time},{hidden_channels}] != {} values",
                hidden.len()
            )));
        }
        let options = MTLResourceOptions::StorageModeShared;
        let mut pool = BufPool::new(self.device.clone(), options);
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let _barrier_scope = install_dispatch_barrier_scope();

        let input = GpuNlc {
            buffer: shared_f32_buffer(&self.device, hidden)?,
            pool_index: None,
            time: hidden_time,
            channels: hidden_channels,
        };
        let wav = self.encode_tail_stream(state, encoder, &mut pool, input)?;
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        self.trace_stream_memory(state, &pool);
        read_f32_buffer(&wav.buffer, wav.len())
    }

    /// Decodes `time` frames from their RVQ sums (`first`: first quantizer,
    /// `rest`: the following ones, `[time, codebook_dim]`): prefix and
    /// `decoder.decoder` section in one command buffer. PCM is unclamped.
    ///
    /// # Errors
    ///
    /// Returns an error if the GPU prefix is inactive, if a shape is
    /// inconsistent, or if Metal fails.
    pub(crate) fn decode_rvq_streaming(
        &self,
        state: &mut CodecGpuStream,
        time: usize,
        first: &[f32],
        rest: &[f32],
    ) -> Result<Vec<f32>> {
        if time == 0 {
            return Ok(Vec::new());
        }
        let options = MTLResourceOptions::StorageModeShared;
        let mut pool = BufPool::new(self.device.clone(), options);
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let _barrier_scope = install_dispatch_barrier_scope();
        let hidden = self.encode_prefix_stream(state, encoder, &mut pool, time, first, rest)?;
        let wav = self.encode_tail_stream(state, encoder, &mut pool, hidden)?;
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        self.trace_stream_memory(state, &pool);
        read_f32_buffer(&wav.buffer, wav.len())
    }

    /// Encodes the streaming `decoder.decoder` section from `input` and returns
    /// the resident mono PCM.
    fn encode_tail_stream(
        &self,
        state: &mut CodecGpuStream,
        encoder: &ComputeCommandEncoderRef,
        pool: &mut BufPool,
        input: GpuNlc,
    ) -> Result<GpuNlc> {
        let mut cur = self.conv_stream(
            state,
            encoder,
            pool,
            &input,
            "decoder.decoder.0.conv",
            1,
            false,
            None,
        )?;
        pool.release(input);

        let blocks = self.upsample_rates.len();
        for block in 1..=blocks {
            let stride = self.upsample_rates[block - 1];
            let snaked = self.snake(
                encoder,
                pool,
                &cur,
                &format!("decoder.decoder.{block}.block.0"),
            )?;
            pool.release(cur);
            cur = self.transpose_stream(
                state,
                encoder,
                pool,
                &snaked,
                &format!("decoder.decoder.{block}.block.1.conv"),
                stride,
            )?;
            pool.release(snaked);
            for (slot, dilation) in [(2_usize, 1_usize), (3, 3), (4, 9)] {
                let prefix = format!("decoder.decoder.{block}.block.{slot}");
                cur = self.residual_unit_stream(state, encoder, pool, cur, &prefix, dilation)?;
            }
        }

        let tail_snake = blocks + 1;
        let tail_conv = blocks + 2;
        let snaked = self.snake(
            encoder,
            pool,
            &cur,
            &format!("decoder.decoder.{tail_snake}"),
        )?;
        pool.release(cur);
        let wav = self.conv_stream(
            state,
            encoder,
            pool,
            &snaked,
            &format!("decoder.decoder.{tail_conv}.conv"),
            1,
            false,
            None,
        )?;
        pool.release(snaked);

        if wav.channels != 1 {
            return Err(InferError::Dimension(format!(
                "codec GPU streaming wav expected mono, got {} channels",
                wav.channels
            )));
        }
        Ok(wav)
    }

    fn residual_unit_stream(
        &self,
        state: &mut CodecGpuStream,
        encoder: &ComputeCommandEncoderRef,
        pool: &mut BufPool,
        x: GpuNlc,
        prefix: &str,
        dilation: usize,
    ) -> Result<GpuNlc> {
        let h = self.snake(encoder, pool, &x, &format!("{prefix}.act1"))?;
        let h2 = self.conv_stream(
            state,
            encoder,
            pool,
            &h,
            &format!("{prefix}.conv1.conv"),
            dilation,
            false,
            None,
        )?;
        pool.release(h);
        let h3 = self.snake(encoder, pool, &h2, &format!("{prefix}.act2"))?;
        pool.release(h2);
        let out = self.conv_stream(
            state,
            encoder,
            pool,
            &h3,
            &format!("{prefix}.conv2.conv"),
            1,
            true,
            Some(&x),
        )?;
        pool.release(h3);
        pool.release(x);
        Ok(out)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "hot codec GPU path: state, buffers and convolution parameters stay explicit"
    )]
    fn conv_stream(
        &self,
        state: &mut CodecGpuStream,
        encoder: &ComputeCommandEncoderRef,
        pool: &mut BufPool,
        x: &GpuNlc,
        prefix: &str,
        dilation: usize,
        nopad: bool,
        residual: Option<&GpuNlc>,
    ) -> Result<GpuNlc> {
        let conv = self
            .convs
            .get(prefix)
            .ok_or_else(|| InferError::MissingWeight(format!("conv GPU {prefix}")))?;
        if x.channels != conv.in_channels() {
            return Err(InferError::Dimension(format!(
                "conv GPU streaming {prefix} expected in={}, got {}",
                conv.in_channels(),
                x.channels
            )));
        }
        if nopad {
            if conv.kernel != 1 {
                return Err(InferError::Config(format!(
                    "codec streaming: non-causal valid conv {prefix} kernel={}",
                    conv.kernel
                )));
            }
            return self.conv_with_start(encoder, pool, x, prefix, dilation, true, 0, residual);
        }

        let keep_rows = (conv.kernel - 1).checked_mul(dilation).ok_or_else(|| {
            InferError::Dimension(format!("codec streaming context overflows {prefix}"))
        })?;
        let key = format!("conv:{prefix}");
        let (local, context_rows, release_local) =
            self.context_input(encoder, pool, state, &key, x, keep_rows)?;
        self.copy_tail_context(encoder, state, &key, &local, keep_rows)?;
        let out = self.conv_with_start(
            encoder,
            pool,
            &local,
            prefix,
            dilation,
            false,
            context_rows,
            residual,
        )?;
        if release_local {
            pool.release(local);
        }
        Ok(out)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "hot codec GPU primitive: offset and convolution parameters follow the Metal dispatch"
    )]
    fn conv_with_start(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pool: &mut BufPool,
        x: &GpuNlc,
        prefix: &str,
        dilation: usize,
        nopad: bool,
        out_start: usize,
        residual: Option<&GpuNlc>,
    ) -> Result<GpuNlc> {
        let conv = self
            .convs
            .get(prefix)
            .ok_or_else(|| InferError::MissingWeight(format!("conv GPU {prefix}")))?;
        if x.channels != conv.in_channels() {
            return Err(InferError::Dimension(format!(
                "conv GPU {prefix} expected in={}, got {}",
                conv.in_channels(),
                x.channels
            )));
        }
        let (pad, out_time) = if nopad {
            if conv.kernel > x.time {
                return Err(InferError::Dimension(format!(
                    "conv valid GPU {prefix} kernel={} > time={}",
                    conv.kernel, x.time
                )));
            }
            (0_usize, x.time - conv.kernel + 1)
        } else {
            ((conv.kernel - 1) * dilation, x.time - out_start)
        };
        if let Some(res) = residual {
            if res.time != out_time || res.channels != conv.out_dim {
                return Err(InferError::Dimension(format!(
                    "conv GPU {prefix} residual [{},{}] != [{out_time},{}]",
                    res.time, res.channels, conv.out_dim
                )));
            }
        }
        let out = pool.acquire(out_time, conv.out_dim)?;
        if self.tiled_eligible(conv) {
            let params = [
                u32_of(out_time)?,
                u32_of(conv.out_dim)?,
                u32_of(conv.inner)?,
                u32_of(conv.kernel)?,
                u32_of(dilation)?,
                u32_of(pad)?,
                u32_of(x.time)?,
                u32::from(conv.bias.is_some()),
                u32_of(out_start)?,
                0,
                1,
                u32_of(conv.kernel)?,
                u32::from(residual.is_some()),
            ];
            self.dispatch_tiled(encoder, x, conv, &out, residual, &params, out_time, 1);
            return Ok(out);
        }
        let params = [
            u32_of(out_time)?,
            u32_of(conv.out_dim)?,
            u32_of(conv.inner)?,
            u32_of(conv.kernel)?,
            u32_of(dilation)?,
            u32_of(pad)?,
            u32_of(conv.out_dim / conv.groups)?,
            u32_of(x.channels)?,
            u32_of(x.time)?,
            u32::from(conv.bias.is_some()),
            u32_of(out_start)?,
        ];
        encoder.set_compute_pipeline_state(&self.conv_pipeline);
        encoder.set_buffer(0, Some(&x.buffer), 0);
        encoder.set_buffer(1, Some(&conv.wkc), 0);
        encoder.set_buffer(2, conv.bias.as_deref(), 0);
        encoder.set_buffer(3, Some(&out.buffer), 0);
        set_params(encoder, 4, &params);
        dispatch_2d(encoder, conv.out_dim, out_time);
        post_dispatch_barrier(encoder);
        match residual {
            Some(res) => {
                let sum = self.add(encoder, pool, res, &out)?;
                pool.release(out);
                Ok(sum)
            }
            None => Ok(out),
        }
    }

    /// The tiled kernel covers the conv: groups = 1, output channels a multiple
    /// of 32 and input channels a multiple of 16.
    fn tiled_eligible(&self, conv: &GpuConv) -> bool {
        self.conv_tiled
            && conv.groups == 1
            && conv.out_dim.is_multiple_of(TILE_N)
            && conv.inner.is_multiple_of(TILE_K)
    }

    /// Fewer than 2 threadgroups per core with 64-row tiles: use 16-row tiles,
    /// four times as many (same accumulation per output).
    fn tiled_small(&self, conv: &GpuConv, rows: usize, phases: usize) -> bool {
        let col_tiles = (conv.out_dim / TILE_N) as u64 * phases as u64;
        col_tiles * ceil_div(rows as u64, TILE_M) < TILE_SMALL_BELOW
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Metal dispatch: bound buffers and tile grid"
    )]
    fn dispatch_tiled(
        &self,
        encoder: &ComputeCommandEncoderRef,
        x: &GpuNlc,
        conv: &GpuConv,
        out: &GpuNlc,
        residual: Option<&GpuNlc>,
        params: &[u32; 13],
        rows: usize,
        phases: usize,
    ) {
        let (pipeline, tile_m) = if self.tiled_small(conv, rows, phases) {
            (&self.tiled_small_pipeline, TILE_M / 4)
        } else {
            (&self.tiled_pipeline, TILE_M)
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&x.buffer), 0);
        encoder.set_buffer(1, Some(&conv.wkc), 0);
        encoder.set_buffer(2, conv.bias.as_deref(), 0);
        encoder.set_buffer(3, Some(&out.buffer), 0);
        set_params(encoder, 4, params);
        encoder.set_buffer(5, residual.map(|res| &*res.buffer), 0);
        let groups = MTLSize::new(
            (conv.out_dim / TILE_N) as u64,
            ceil_div(rows as u64, tile_m),
            phases as u64,
        );
        encoder.dispatch_thread_groups(groups, MTLSize::new(TILE_THREADS, 1, 1));
        post_dispatch_barrier(encoder);
    }

    fn transpose_stream(
        &self,
        state: &mut CodecGpuStream,
        encoder: &ComputeCommandEncoderRef,
        pool: &mut BufPool,
        x: &GpuNlc,
        prefix: &str,
        stride: usize,
    ) -> Result<GpuNlc> {
        let conv = self
            .transposes
            .get(prefix)
            .ok_or_else(|| InferError::MissingWeight(format!("transpose GPU {prefix}")))?;
        if x.channels != conv.inner {
            return Err(InferError::Dimension(format!(
                "transpose GPU streaming {prefix} expected in={}, got {}",
                conv.inner, x.channels
            )));
        }
        let keep_rows = conv.kernel.saturating_sub(1);
        let key = format!("transpose:{prefix}");
        let (local, context_rows, release_local) =
            self.context_input(encoder, pool, state, &key, x, keep_rows)?;
        self.copy_tail_context(encoder, state, &key, &local, keep_rows)?;
        let out = self.transpose_with_start(
            encoder,
            pool,
            &local,
            prefix,
            stride,
            context_rows.checked_mul(stride).ok_or_else(|| {
                InferError::Dimension(format!(
                    "codec streaming transpose offset overflows {prefix}"
                ))
            })?,
            x.time.checked_mul(stride).ok_or_else(|| {
                InferError::Dimension(format!("codec streaming transpose time overflows {prefix}"))
            })?,
        )?;
        if release_local {
            pool.release(local);
        }
        Ok(out)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "hot codec GPU primitive: output window and stride follow the Metal dispatch"
    )]
    fn transpose_with_start(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pool: &mut BufPool,
        x: &GpuNlc,
        prefix: &str,
        stride: usize,
        out_start: usize,
        out_time: usize,
    ) -> Result<GpuNlc> {
        let conv = self
            .transposes
            .get(prefix)
            .ok_or_else(|| InferError::MissingWeight(format!("transpose GPU {prefix}")))?;
        if x.channels != conv.inner {
            return Err(InferError::Dimension(format!(
                "transpose GPU {prefix} expected in={}, got {}",
                conv.inner, x.channels
            )));
        }
        if stride == 0 || conv.kernel < stride {
            return Err(InferError::Dimension(format!(
                "transpose GPU {prefix} stride={stride} kernel={}",
                conv.kernel
            )));
        }
        let out = pool.acquire(out_time, conv.out_dim)?;
        if self.tiled_eligible(conv)
            && conv.kernel % stride == 0
            && out_start.is_multiple_of(stride)
            && out_time.is_multiple_of(stride)
        {
            let params = [
                u32_of(out_time)?,
                u32_of(conv.out_dim)?,
                u32_of(conv.inner)?,
                u32_of(conv.kernel)?,
                1,
                0,
                u32_of(x.time)?,
                u32::from(conv.bias.is_some()),
                u32_of(out_start)?,
                1,
                u32_of(stride)?,
                u32_of(conv.kernel / stride)?,
                0,
            ];
            self.dispatch_tiled(
                encoder,
                x,
                conv,
                &out,
                None,
                &params,
                out_time / stride,
                stride,
            );
            return Ok(out);
        }
        let params = [
            u32_of(out_time)?,
            u32_of(conv.out_dim)?,
            u32_of(conv.inner)?,
            u32_of(conv.kernel)?,
            u32_of(stride)?,
            u32_of(x.time)?,
            u32::from(conv.bias.is_some()),
            u32_of(out_start)?,
        ];
        encoder.set_compute_pipeline_state(&self.transpose_pipeline);
        encoder.set_buffer(0, Some(&x.buffer), 0);
        encoder.set_buffer(1, Some(&conv.wkc), 0);
        encoder.set_buffer(2, conv.bias.as_deref(), 0);
        encoder.set_buffer(3, Some(&out.buffer), 0);
        set_params(encoder, 4, &params);
        dispatch_2d(encoder, conv.out_dim, out_time);
        post_dispatch_barrier(encoder);
        Ok(out)
    }

    fn context_input(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pool: &mut BufPool,
        state: &CodecGpuStream,
        key: &str,
        x: &GpuNlc,
        keep_rows: usize,
    ) -> Result<(GpuNlc, usize, bool)> {
        let Some(context) = state.contexts.get(key) else {
            let borrowed = GpuNlc {
                buffer: x.buffer.clone(),
                pool_index: None,
                time: x.time,
                channels: x.channels,
            };
            return Ok((borrowed, 0, false));
        };
        if context.channels != x.channels {
            return Err(InferError::Dimension(format!(
                "codec streaming context {key} channels={} got {}",
                context.channels, x.channels
            )));
        }
        let context_time = context.time.min(keep_rows);
        let total_time = context_time.checked_add(x.time).ok_or_else(|| {
            InferError::Dimension(format!("codec streaming context overflows {key}"))
        })?;
        let out = pool.acquire(total_time, x.channels)?;
        let params = [u32_of(out.len())?, u32_of(context_time * x.channels)?];
        encoder.set_compute_pipeline_state(&self.concat_pipeline);
        encoder.set_buffer(0, Some(&context.buffer), 0);
        encoder.set_buffer(1, Some(&x.buffer), 0);
        encoder.set_buffer(2, Some(&out.buffer), 0);
        set_params(encoder, 3, &params);
        dispatch_1d(encoder, out.len());
        post_dispatch_barrier(encoder);
        Ok((out, context_time, true))
    }

    fn copy_tail_context(
        &self,
        encoder: &ComputeCommandEncoderRef,
        state: &mut CodecGpuStream,
        key: &str,
        source: &GpuNlc,
        keep_rows: usize,
    ) -> Result<()> {
        if keep_rows == 0 {
            state.contexts.remove(key);
            return Ok(());
        }
        let keep_time = keep_rows.min(source.time);
        if keep_time == 0 {
            state.contexts.remove(key);
            return Ok(());
        }
        let len = keep_time.checked_mul(source.channels).ok_or_else(|| {
            InferError::Dimension(format!("codec streaming context size overflows {key}"))
        })?;
        let bytes = u64::try_from(len * std::mem::size_of::<f32>())
            .map_err(|_| InferError::Metal("codec context does not fit in u64".to_string()))?;
        let buffer = checked_buffer(&self.device, bytes, MTLResourceOptions::StorageModeShared)?;
        let params = [
            u32_of(len)?,
            u32_of(source.channels)?,
            u32_of(source.time - keep_time)?,
        ];
        encoder.set_compute_pipeline_state(&self.tail_pipeline);
        encoder.set_buffer(0, Some(&source.buffer), 0);
        encoder.set_buffer(1, Some(&buffer), 0);
        set_params(encoder, 2, &params);
        dispatch_1d(encoder, len);
        post_dispatch_barrier(encoder);
        state.contexts.insert(
            key.to_string(),
            GpuContext {
                buffer,
                time: keep_time,
                channels: source.channels,
            },
        );
        Ok(())
    }
}

fn set_params(encoder: &ComputeCommandEncoderRef, index: u64, params: &[u32]) {
    let bytes = std::mem::size_of_val(params) as u64;
    encoder.set_bytes(index, bytes, params.as_ptr().cast::<c_void>());
}

fn dispatch_2d(encoder: &ComputeCommandEncoderRef, dim_x: usize, dim_y: usize) {
    // Single column (final mono conv): column-shaped threadgroups, otherwise
    // 31 threads out of 32 exit immediately. Same computation per thread.
    // NOTE: `SARAGOSSA_TTS_CODEC_CONV_TILED=0` does not restore the old (32, 8)
    // geometry: the gather kernel keeps the column shape, PCM unchanged.
    let (tgx, tgy) = if dim_x == 1 { (1, 256) } else { TG_2D };
    let groups = MTLSize::new(ceil_div(dim_x as u64, tgx), ceil_div(dim_y as u64, tgy), 1);
    encoder.dispatch_thread_groups(groups, MTLSize::new(tgx, tgy, 1));
}

fn dispatch_1d(encoder: &ComputeCommandEncoderRef, total: usize) {
    let groups = MTLSize::new(ceil_div(total as u64, TG_1D), 1, 1);
    encoder.dispatch_thread_groups(groups, MTLSize::new(TG_1D, 1, 1));
}

fn ceil_div(value: u64, divisor: u64) -> u64 {
    value.div_ceil(divisor).max(1)
}

fn u32_of(value: usize) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| InferError::Metal(format!("codec dimension does not fit in u32: {value}")))
}

fn weight_of<'a>(weights: &'a HashMap<String, Tensor>, key: &str) -> Result<&'a Tensor> {
    weights
        .get(key)
        .ok_or_else(|| InferError::MissingWeight(key.to_string()))
}

fn conv_shape(weight: &Tensor, name: &str) -> Result<[usize; 3]> {
    match weight.shape() {
        [a, b, c] => Ok([*a, *b, *c]),
        shape => Err(InferError::Dimension(format!(
            "codec conv weight {name} expected rank 3, got {shape:?}"
        ))),
    }
}

fn channel_slice(tensor: &Tensor) -> Result<&[f32]> {
    match tensor.shape() {
        [n] | [1, n] => Ok(&tensor.data()[..*n]),
        shape => Err(InferError::Dimension(format!(
            "incompatible codec channel parameter shape={shape:?}"
        ))),
    }
}

fn channel_vec(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(channel_slice(tensor)?.to_vec())
}
