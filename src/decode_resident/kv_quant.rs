//! Format of the resident full-attn KV: dense (f32, bf16) or affine quantized.

use super::arena::alloc_tensor;
use super::gpu_position::to_u32;
use super::kernels::compile_kernels;
use super::utils::byte_offset;
use super::*;
use rayon::prelude::*;

/// Encoding of ONE resident K or V tensor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum KvEncoding {
    F32,
    Bf16,
    /// 8-bit codes, scale and bias per group of values.
    Q8,
    /// 4-bit codes, two per byte, scale and bias per group of values.
    Q4,
}

impl KvEncoding {
    /// Element type of the payload buffer.
    pub(crate) const fn element(self) -> GpuElement {
        match self {
            Self::F32 => GpuElement::F32,
            Self::Bf16 => GpuElement::Bf16,
            Self::Q8 | Self::Q4 => GpuElement::U8,
        }
    }

    /// Bits per code, `None` for a dense encoding.
    pub(crate) const fn bits(self) -> Option<usize> {
        match self {
            Self::F32 | Self::Bf16 => None,
            Self::Q8 => Some(8),
            Self::Q4 => Some(4),
        }
    }

    /// Elements of the payload buffer for `cells` values (bytes for a
    /// quantized encoding), `None` if `cells` does not fill whole groups
    /// or overflows.
    pub(crate) fn payload_len(self, cells: usize) -> Option<usize> {
        match self.bits() {
            None => Some(cells),
            Some(bits) if cells.is_multiple_of(KV_QUANT_GROUP) => {
                cells.checked_mul(bits).map(|total| total / 8)
            }
            Some(_) => None,
        }
    }

    /// Bytes allocated for `cells` values: the payload, plus for a quantized
    /// encoding the f32 scale and bias of each group.
    pub(crate) fn bytes(self, cells: usize) -> Option<usize> {
        let payload = self
            .payload_len(cells)?
            .checked_mul(self.element().byte_size())?;
        let scales = match self.bits() {
            None => 0,
            Some(_) => (cells / KV_QUANT_GROUP).checked_mul(2 * std::mem::size_of::<f32>())?,
        };
        payload.checked_add(scales)
    }
}

/// Format of the resident KV of a full-attn layer.
///
/// K and V each carry their own encoding: an error on K distorts the scores
/// before the softmax, an error on V only the weighted mean, hence the
/// mixed K8V4 mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum KvFormat {
    F32,
    Bf16,
    Q8,
    K8V4,
    Q4,
}

impl KvFormat {
    /// Encoding of the keys.
    pub(crate) const fn keys(self) -> KvEncoding {
        match self {
            Self::F32 => KvEncoding::F32,
            Self::Bf16 => KvEncoding::Bf16,
            Self::Q8 | Self::K8V4 => KvEncoding::Q8,
            Self::Q4 => KvEncoding::Q4,
        }
    }

    /// Encoding of the values.
    pub(crate) const fn values(self) -> KvEncoding {
        match self {
            Self::F32 => KvEncoding::F32,
            Self::Bf16 => KvEncoding::Bf16,
            Self::Q8 => KvEncoding::Q8,
            Self::K8V4 | Self::Q4 => KvEncoding::Q4,
        }
    }

    /// Bytes allocated for the keys and the values, `cells` values each.
    pub(crate) fn pair_bytes(self, cells: usize) -> Option<usize> {
        self.keys()
            .bytes(cells)?
            .checked_add(self.values().bytes(cells)?)
    }

    /// Tells whether the format is quantized (K and V quantized together).
    pub(crate) const fn is_quantized(self) -> bool {
        matches!(self, Self::Q8 | Self::K8V4 | Self::Q4)
    }
}

/// Values per quantization group, contiguous along `head_dim`
/// (d256: 4 groups per head and per row, d128: 2). A group never straddles
/// two heads since `head_dim` is a multiple of 64.
pub(crate) const KV_QUANT_GROUP: usize = 64;

/// Affine code of a value, exact mirror of the kernel's `kv_code`: a zero
/// or NaN scale, or a NaN value or one below the bias, gives 0; saturation at `levels`. The
/// explicit comparisons make these cases identical on CPU and GPU.
/// NOTE: a ±inf value makes the scale infinite and the whole group read back
/// as NaN (`fma(0, inf, b)`), where bf16 only loses one value; an infinite K/V
/// already signals a diverged model.
fn quant_code(x: f32, scale: f32, bias: f32, levels: u8) -> u8 {
    let t = (x - bias) / scale;
    if scale > 0.0 && t > 0.0 {
        if t >= f32::from(levels) {
            levels
        } else {
            // `t` is in ]0, levels[: the rounding fits in a u8.
            t.round_ties_even() as u8
        }
    } else {
        0
    }
}

/// Quantizes a group of [`KV_QUANT_GROUP`] values: writes the packed codes
/// into `out` (64 bytes in Q8, 32 in Q4, `q[2i]` in the low nibble)
/// and returns `[scale, bias]`.
///
/// Sequential min/max from `j = 0` to 63 with strict comparisons, like the
/// kernel: a leading NaN propagates to the scale (all codes zero), elsewhere
/// it is ignored by the bounds and coded 0.
fn quantize_group(bits: usize, x: &[f32], out: &mut [u8]) -> [f32; 2] {
    let levels: u8 = if bits == 8 { 255 } else { 15 };
    let mut lo = x[0];
    let mut hi = x[0];
    for &value in &x[1..] {
        if value < lo {
            lo = value;
        }
        if value > hi {
            hi = value;
        }
    }
    let scale = (hi - lo) / f32::from(levels);
    if bits == 8 {
        for (code, &value) in out.iter_mut().zip(x) {
            *code = quant_code(value, scale, lo, levels);
        }
    } else {
        for (byte, pair) in out.iter_mut().zip(x.chunks_exact(2)) {
            *byte = quant_code(pair[0], scale, lo, levels)
                | (quant_code(pair[1], scale, lo, levels) << 4);
        }
    }
    [scale, lo]
}

/// Checks the lengths of a block of quantized rows and returns the bits
/// per code.
fn check_quant_rows(
    encoding: KvEncoding,
    kv_dim: usize,
    values: usize,
    payload: usize,
    scales: usize,
) -> Result<usize> {
    let bits = encoding.bits().ok_or_else(|| {
        InferError::Config(format!("quantized KV: encoding {encoding:?} is dense"))
    })?;
    if kv_dim == 0 || !kv_dim.is_multiple_of(KV_QUANT_GROUP) || !values.is_multiple_of(kv_dim) {
        return Err(InferError::Dimension(format!(
            "quantized KV: {values} values for rows of {kv_dim} (groups of {KV_QUANT_GROUP})"
        )));
    }
    let groups = values / KV_QUANT_GROUP;
    if encoding.payload_len(values) != Some(payload) || groups.checked_mul(2) != Some(scales) {
        return Err(InferError::Dimension(format!(
            "quantized KV: {values} values, payload {payload} bytes, {scales} scales"
        )));
    }
    Ok(bits)
}

/// CPU oracle: quantizes `[rows, kv_dim]` rows into `payload` (codes)
/// and `scales` (`[rows, kv_dim / 64]` scale, bias pairs), same layout
/// as the resident KV. Parallel per group, each being independent.
///
/// # Errors
///
/// Returns an error if the encoding is dense or if the lengths do not form
/// whole rows of complete groups.
pub(super) fn quantize_rows(
    encoding: KvEncoding,
    kv_dim: usize,
    values: &[f32],
    payload: &mut [u8],
    scales: &mut [f32],
) -> Result<()> {
    let bits = check_quant_rows(encoding, kv_dim, values.len(), payload.len(), scales.len())?;
    values
        .par_chunks(KV_QUANT_GROUP)
        .zip(payload.par_chunks_mut(KV_QUANT_GROUP * bits / 8))
        .zip(scales.par_chunks_mut(2))
        .for_each(|((x, out), scale_bias)| {
            scale_bias.copy_from_slice(&quantize_group(bits, x, out));
        });
    Ok(())
}

/// CPU oracle: dequantizes rows produced by [`quantize_rows`] (or
/// by the kernel) into `out`, with `fma(code, scale, bias)` like the attention
/// kernel: the values read back are exactly those the GPU reads.
///
/// # Errors
///
/// Same conditions as [`quantize_rows`].
pub(super) fn dequantize_rows(
    encoding: KvEncoding,
    kv_dim: usize,
    payload: &[u8],
    scales: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let bits = check_quant_rows(encoding, kv_dim, out.len(), payload.len(), scales.len())?;
    out.par_chunks_mut(KV_QUANT_GROUP)
        .zip(payload.par_chunks(KV_QUANT_GROUP * bits / 8))
        .zip(scales.par_chunks(2))
        .for_each(|((x, codes), scale_bias)| {
            let (scale, bias) = (scale_bias[0], scale_bias[1]);
            for (index, value) in x.iter_mut().enumerate() {
                let code = if bits == 8 {
                    codes[index]
                } else {
                    (codes[index / 2] >> ((index % 2) * 4)) & 0x0f
                };
                *value = f32::from(code).mul_add(scale, bias);
            }
        });
    Ok(())
}

/// KV quantization kernels, compiled WITHOUT fast-math: division and
/// rounding reproduce [`quantize_rows`] bit for bit (codes and scales).
///
/// One thread per (row, group of 64) writes the codes AND the scale of its
/// group: no write is shared between threads (Q4 nibbles included), and
/// a row rewritten after truncation (MTP rejection) keeps nothing of the old one.
const KV_QUANTIZE_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Mirror of `quant_code` (kv_quant.rs).
inline uint kv_code(float x, float s, float b, float levels) {
    const float t = (x - b) / s;
    if (s > 0.0f && t > 0.0f) {
        return (t >= levels) ? uint(levels) : uint(rint(t));
    }
    return 0u;
}

// p = [cols, in_stride, rows, 0]; `payload` and `scales` are bound to the
// first target row, `input` to the first source row (stride in floats).
template <uint BITS>
inline void kv_quantize_rows(
    device const float* input,
    device uchar* payload,
    device float2* scales,
    constant uint4& p,
    uint gid
) {
    constexpr uint G = 64u;
    constexpr uint PER_BYTE = 8u / BITS;
    constexpr float LEVELS = float((1u << BITS) - 1u);
    const uint groups = p.x / G;
    if (gid >= groups * p.z) { return; }
    const uint row = gid / groups;
    const uint g = gid - row * groups;
    // 64-bit index: `row * stride` overflows a uint beyond ~1M rows of 4096.
    const device float* x = input + ulong(row) * p.y + g * G;
    float lo = x[0];
    float hi = x[0];
    for (uint j = 1u; j < G; ++j) {
        const float v = x[j];
        if (v < lo) { lo = v; }
        if (v > hi) { hi = v; }
    }
    const float s = (hi - lo) / LEVELS;
    scales[ulong(row) * groups + g] = float2(s, lo);
    device uchar* out = payload + (ulong(row) * p.x + g * G) / PER_BYTE;
    for (uint j = 0u; j < G; j += PER_BYTE) {
        uint byte = 0u;
        for (uint c = 0u; c < PER_BYTE; ++c) {
            byte |= kv_code(x[j + c], s, lo, LEVELS) << (c * BITS);
        }
        out[j / PER_BYTE] = uchar(byte);
    }
}

kernel void kv_quantize_rows_q8(
    device const float* input [[buffer(0)]],
    device uchar* payload [[buffer(1)]],
    device float2* scales [[buffer(2)]],
    constant uint4& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    kv_quantize_rows<8u>(input, payload, scales, p, gid);
}

kernel void kv_quantize_rows_q4(
    device const float* input [[buffer(0)]],
    device uchar* payload [[buffer(1)]],
    device float2* scales [[buffer(2)]],
    constant uint4& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    kv_quantize_rows<4u>(input, payload, scales, p, gid);
}
"#;

/// Pass 1 of the split-K 2-pass attention over a quantized KV, derived from
/// `attention_decode_2pass_1_rows_dDHEAD_SUFFIX` (rows.rs): same grid,
/// partials and pass 2. Each lane reads its `QK` raw codes and applies the
/// scale and bias of its group outside the products (see the kernel):
/// the rounding therefore differs from `dequantize_rows`. On the V side, `o` and `o_bias`
/// accumulate separately then add up: when they cancel each other,
/// the gap grows (Q8 fp32 simulation, 256k identical rows, extrema ±100:
/// 2.7e-4 against a quantization step of 0.78), negligible next to
/// the quantization error itself. The single-row kernel
/// is the case `rows = 1` (`tidtg.z = 0`). A lane reads one whole scale
/// group (64 >= QK): a single pair per lane and per row.
///
/// NOTE: measured (q24/kv4, Q8, 256k, one layer): 2.09 ms, of which 0.24 for pass 2
/// and the call, against 1.28 ms at the bandwidth ceiling. With data
/// always in cache, pass 1 still costs 1.12 ms: the per-row and per-head
/// compute does not hide behind memory. Tried without enough gain:
/// prefetching the next row (0%), one simdgroup for the six heads
/// (2x slower), one head per threadgroup (3x), tiles loaded jointly with
/// codes unpacked once in threadgroup memory (-6% at 8 rows, worse
/// beyond). The threshold set for a new kernel (<= 1.6 ms) is not reached.
const KV_QUANT_ATTENTION_TEMPLATE: &str = r#"
kernel void attention_decode_2pass_1_q_dDHEAD_FMT(
    device const float* q [[buffer(0)]],
    device const uchar* keys [[buffer(1)]],
    device const uchar* values [[buffer(2)]],
    device float* partials [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    device const float2* key_scales [[buffer(7)]],
    device const float2* value_scales [[buffer(8)]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BD = 32u;
    constexpr uint D = DHEADu;
    constexpr uint QK = D / BD;
    constexpr uint G = 64u;
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint blocks = dims.w;
    const uint gqa = q_heads / kv_heads;
    const uint kv_head = tid.x;
    const uint block_idx = tid.y;
    const uint q_in_group = tidtg.y;
    const uint row = tidtg.z;
    const uint len = dims.z + row;
    const uint q_head = kv_head * gqa + q_in_group;
    if (q_head >= q_heads || block_idx >= blocks) { return; }
    const uint slot = row * q_heads + q_head;
    const uint kv_dim = kv_heads * D;
    const uint groups = kv_dim / G;
    const float scale = rsqrt(float(D));

    float ql[QK];
    {
        const device float* q_ = q + slot * D + simd_lid * QK;
        for (uint j = 0u; j < QK; ++j) { ql[j] = scale * q_[j]; }
    }
    const uint lane = kv_head * D + simd_lid * QK;
    const device uchar* k_ = keys + (block_idx * kv_dim + lane) * K_BITSu / 8u;
    const device uchar* v_ = values + (block_idx * kv_dim + lane) * V_BITSu / 8u;
    const device float2* ks_ = key_scales + block_idx * groups + lane / G;
    const device float2* vs_ = value_scales + block_idx * groups + lane / G;
    const uint k_step = blocks * kv_dim * K_BITSu / 8u;
    const uint v_step = blocks * kv_dim * V_BITSu / 8u;
    const uint s_step = blocks * groups;

    // Scale and bias come out of the products: `q·(s·c + b) = s·(q·c) + b·Σq`
    // for K, and `p·(s·c + b)` accumulates as `(p·s)·c` plus a bias term
    // shared by the lane's QK values (a single group of 64 per lane). The
    // loop is bound by dequantization instructions, not by the
    // bytes read: this folding removes one in two.
    float q_sum = 0.0f;
    for (uint j = 0u; j < QK; ++j) { q_sum += ql[j]; }
    float o[QK];
    for (uint j = 0u; j < QK; ++j) { o[j] = 0.0f; }
    float o_bias = 0.0f;
    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint i = block_idx; i < len; i += blocks) {
        float k[QK];
        kv_codes_K_BITS(k_, k);
        const float2 ks = *ks_;
        float dot = 0.0f;
        for (uint j = 0u; j < QK; ++j) { dot += ql[j] * k[j]; }
        const float score = simd_sum(fma(ks.x, dot, ks.y * q_sum));
        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_score;
        float v[QK];
        kv_codes_V_BITS(v_, v);
        const float2 vs = *vs_;
        const float weight = exp_score * vs.x;
        for (uint j = 0u; j < QK; ++j) { o[j] = fma(weight, v[j], o[j] * factor); }
        o_bias = fma(exp_score, vs.y, o_bias * factor);
        k_ += k_step;
        v_ += v_step;
        ks_ += s_step;
        vs_ += s_step;
    }
    for (uint j = 0u; j < QK; ++j) { o[j] += o_bias; }

    if (simd_lid == 0u) {
        sums[slot * blocks + block_idx] = sum_exp;
        maxs[slot * blocks + block_idx] = max_score;
    }
    device float* out_ = partials + (slot * blocks + block_idx) * D + simd_lid * QK;
    for (uint j = 0u; j < QK; ++j) { out_[j] = o[j]; }
}
"#;

/// Quantized formats and the suffix of their attention kernel.
const KV_QUANT_FORMATS: [(KvFormat, &str); 3] = [
    (KvFormat::Q8, "q8"),
    (KvFormat::K8V4, "k8v4"),
    (KvFormat::Q4, "q4"),
];

/// Raw codes (as floats) of a lane's `qk` values of `bits` bits, read
/// in one aligned load; code `c` of a word at shift `c·bits`
/// (little-endian: low nibble = even index).
fn lane_codes_source(bits: usize, qk: usize) -> String {
    // A single vector load per lane: the loop cost follows the
    // number of reads, not their size (measured: Q4 as slow as Q8).
    let (load, words) = match bits * qk {
        16 => ("ushort", 1),
        32 => ("uint", 1),
        64 => ("uint2", 2),
        _ => ("uint4", 4),
    };
    let per_word = qk / words;
    let mask = (1_u32 << bits) - 1;
    let word = |i: usize| {
        if words == 1 {
            String::new()
        } else {
            format!("[{i}]")
        }
    };
    let mut body = String::new();
    for i in 0..words {
        for c in 0..per_word {
            body.push_str(&format!(
                "    x[{}] = float((uint(w{}) >> {}u) & {mask}u);\n",
                i * per_word + c,
                word(i),
                c * bits
            ));
        }
    }
    format!(
        "
inline void kv_codes_{bits}(const device uchar* p, thread float* x) {{
    const {load} w = *(const device {load}*)p;
{body}}}
"
    )
}

/// Source of the three quantized attention kernels for `head_dim`.
fn attention_source(head_dim: usize) -> String {
    let qk = head_dim / 32;
    let mut source = String::from(
        "#include <metal_stdlib>\n#include <metal_simdgroup>\nusing namespace metal;\n",
    );
    source.push_str(&lane_codes_source(8, qk));
    source.push_str(&lane_codes_source(4, qk));
    for (format, suffix) in KV_QUANT_FORMATS {
        let bits = |encoding: KvEncoding| encoding.bits().unwrap_or(8).to_string();
        source.push_str(
            &KV_QUANT_ATTENTION_TEMPLATE
                .replace("DHEAD", &head_dim.to_string())
                .replace("FMT", suffix)
                .replace("K_BITS", &bits(format.keys()))
                .replace("V_BITS", &bits(format.values())),
        );
    }
    source
}

/// Quantized KV pipelines, compiled when the first quantized KV is built.
#[derive(Debug)]
pub(super) struct KvQuantKernels {
    quantize_q8: ComputePipelineState,
    quantize_q4: ComputePipelineState,
    /// Attention pass 1 per `(head_dim, format)`.
    attention: Vec<((usize, KvFormat), ComputePipelineState)>,
}

impl DecodeResidentState {
    pub(super) fn kv_quant_kernels(&self) -> Result<&KvQuantKernels> {
        if let Some(kernels) = self.kv_quant_kernels.get() {
            return Ok(kernels);
        }
        let mut quantize = compile_kernels(
            &self.device,
            KV_QUANTIZE_KERNELS,
            &["kv_quantize_rows_q8", "kv_quantize_rows_q4"],
            false,
        )?
        .into_iter();
        let (Some(quantize_q8), Some(quantize_q4)) = (quantize.next(), quantize.next()) else {
            return Err(InferError::Metal(
                "incomplete KV quantization kernels".to_string(),
            ));
        };
        let mut attention = Vec::new();
        for head_dim in [128, 256] {
            let names: Vec<String> = KV_QUANT_FORMATS
                .iter()
                .map(|(_, suffix)| format!("attention_decode_2pass_1_q_d{head_dim}_{suffix}"))
                .collect();
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            // Fast-math like the dense attention kernels (explicit `fast::exp`).
            let pipelines =
                compile_kernels(&self.device, &attention_source(head_dim), &names, true)?;
            for ((format, _), pipeline) in KV_QUANT_FORMATS.iter().zip(pipelines) {
                attention.push(((head_dim, *format), pipeline));
            }
        }
        let kernels = KvQuantKernels {
            quantize_q8,
            quantize_q4,
            attention,
        };
        Ok(self.kv_quant_kernels.get_or_init(|| kernels))
    }

    /// Allocates the metadata of a `format` KV of `cells` values per tensor.
    ///
    /// # Errors
    ///
    /// Returns an error if the format is dense, if `head_dim` has no
    /// quantized attention kernel, or if compilation fails.
    pub(super) fn kv_quant(
        &self,
        format: KvFormat,
        head_dim: usize,
        cells: usize,
    ) -> Result<KvQuant> {
        let attention = self
            .kv_quant_kernels()?
            .attention
            .iter()
            .find(|(key, _)| *key == (head_dim, format))
            .map(|(_, pipeline)| pipeline.clone())
            .ok_or_else(|| {
                InferError::Config(format!(
                    "KV {format:?}: head_dim={head_dim} not supported (128 or 256)"
                ))
            })?;
        Ok(KvQuant {
            keys: self.quant_tensor(format.keys(), cells)?,
            values: self.quant_tensor(format.values(), cells)?,
            attention,
        })
    }

    /// Allocates the scales of a quantized tensor of `cells` values.
    fn quant_tensor(&self, encoding: KvEncoding, cells: usize) -> Result<QuantTensor> {
        let kernels = self.kv_quant_kernels()?;
        let quantize = match encoding {
            KvEncoding::Q8 => kernels.quantize_q8.clone(),
            KvEncoding::Q4 => kernels.quantize_q4.clone(),
            KvEncoding::F32 | KvEncoding::Bf16 => {
                return Err(InferError::Config(format!(
                    "quantized KV: encoding {encoding:?} is dense"
                )));
            }
        };
        let scale_cells = (cells / KV_QUANT_GROUP)
            .checked_mul(2)
            .ok_or_else(|| InferError::Dimension("KV scales overflow".to_string()))?;
        Ok(QuantTensor {
            encoding,
            scales: alloc_tensor(&self.device, self.options, scale_cells, GpuElement::F32)?,
            quantize,
        })
    }
}

/// Metadata of the K and V tensors of a quantized KV.
#[derive(Debug)]
pub(super) struct KvQuant {
    pub(super) keys: QuantTensor,
    pub(super) values: QuantTensor,
    /// 2-pass attention pass 1 for this format and this `head_dim`.
    pub(super) attention: ComputePipelineState,
}

/// Metadata of ONE quantized K or V tensor: scales `[capacity, kv_dim/64]`
/// as `float2` pairs (scale, bias) and the write kernel. The payload
/// (codes) stays the state's u8 `GpuTensor`.
#[derive(Debug)]
pub(super) struct QuantTensor {
    encoding: KvEncoding,
    scales: GpuTensor,
    quantize: ComputePipelineState,
}

impl QuantTensor {
    pub(super) fn scales(&self) -> &GpuTensor {
        &self.scales
    }

    /// Offsets (payload bytes, scale bytes) of row `row`.
    fn row_offsets(&self, row: usize, kv_dim: usize) -> Result<(u64, u64)> {
        let cells = row
            .checked_mul(kv_dim)
            .ok_or_else(|| InferError::Dimension("quantized KV row overflows".to_string()))?;
        let payload = self
            .encoding
            .payload_len(cells)
            .ok_or_else(|| InferError::Dimension("invalid quantized KV offset".to_string()))?;
        Ok((
            byte_offset(payload, GpuElement::U8, "quantized KV offset")?,
            byte_offset(
                cells / KV_QUANT_GROUP * 2,
                GpuElement::F32,
                "KV scales offset",
            )?,
        ))
    }

    /// Encodes the quantization of `rows` rows: row `r` reads
    /// `input[input_offset + r·in_stride ..]` (stride in floats) and writes
    /// row `first_row + r` of `payload` and of the scales. Bounds checked by
    /// the caller (capacity).
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: source + offset + stride, target + rows"
    )]
    pub(super) fn encode_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        payload: &GpuTensor,
        input: &BufferRef,
        input_offset: u64,
        in_stride: usize,
        first_row: usize,
        rows: usize,
        kv_dim: usize,
    ) -> Result<()> {
        let (payload_offset, scales_offset) = self.row_offsets(first_row, kv_dim)?;
        let threads = rows
            .checked_mul(kv_dim / KV_QUANT_GROUP)
            .ok_or_else(|| InferError::Dimension("KV quantization overflows".to_string()))?;
        let p = [
            to_u32(kv_dim, "quantification KV kv_dim")?,
            to_u32(in_stride, "quantification KV stride")?,
            to_u32(rows, "KV quantization rows")?,
            0,
        ];
        to_u32(threads, "quantification KV threads")?;
        encoder.set_compute_pipeline_state(&self.quantize);
        encoder.set_buffer(0, Some(input), input_offset);
        encoder.set_buffer(1, Some(payload.buffer()), payload_offset);
        encoder.set_buffer(2, Some(self.scales.buffer()), scales_offset);
        encoder.set_bytes(
            3,
            std::mem::size_of::<[u32; 4]>() as u64,
            p.as_ptr().cast::<c_void>(),
        );
        let width = self.quantize.thread_execution_width().max(1);
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_threads(
            MTLSize::new(threads as u64, 1, 1),
            MTLSize::new(width, 1, 1),
        );
        crate::metal_backend::post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Quantizes on the CPU (oracle [`quantize_rows`]) the `values` rows into
    /// rows `first_row..` of `payload` and of the scales, before any commit
    /// that would read them (same discipline as `write_f32_at`).
    ///
    /// # Errors
    ///
    /// Returns an error if the rows fall outside the buffer or if the lengths
    /// do not form whole rows.
    #[expect(
        unsafe_code,
        reason = "CPU write to a StorageModeShared MTLBuffer before commit"
    )]
    pub(super) fn write_rows(
        &self,
        payload: &GpuTensor,
        first_row: usize,
        kv_dim: usize,
        values: &[f32],
    ) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }
        let (payload_range, scales_range) =
            self.ranges(payload, first_row, kv_dim, values.len())?;
        let payload_ptr = payload.buffer().contents().cast::<u8>();
        let scales_ptr = self.scales.buffer().contents().cast::<f32>();
        if payload_ptr.is_null() || scales_ptr.is_null() {
            return Err(InferError::Metal(
                "StorageModeShared MTLBuffer without a CPU pointer".to_string(),
            ));
        }
        // SAFETY: distinct StorageModeShared buffers, ranges checked by
        // `ranges` against their logical lengths; the write happens before the commit of the
        // command buffer that will read these rows, no other concurrent CPU access.
        let (codes, scales) = unsafe {
            (
                std::slice::from_raw_parts_mut(
                    payload_ptr.add(payload_range.start),
                    payload_range.len(),
                ),
                std::slice::from_raw_parts_mut(
                    scales_ptr.add(scales_range.start),
                    scales_range.len(),
                ),
            )
        };
        quantize_rows(self.encoding, kv_dim, values, codes, scales)
    }

    /// Reads back and dequantizes `rows` rows starting at `first_row`, after the end
    /// of the command buffer that wrote them.
    ///
    /// # Errors
    ///
    /// Returns an error if the rows fall outside the buffer.
    #[expect(
        unsafe_code,
        reason = "CPU read of a StorageModeShared MTLBuffer after wait_until_completed"
    )]
    pub(super) fn read_rows(
        &self,
        payload: &GpuTensor,
        first_row: usize,
        rows: usize,
        kv_dim: usize,
    ) -> Result<Vec<f32>> {
        let cells = rows
            .checked_mul(kv_dim)
            .ok_or_else(|| InferError::Dimension("quantized KV read overflows".to_string()))?;
        if cells == 0 {
            return Ok(Vec::new());
        }
        let (payload_range, scales_range) = self.ranges(payload, first_row, kv_dim, cells)?;
        let payload_ptr = payload.buffer().contents().cast::<u8>();
        let scales_ptr = self.scales.buffer().contents().cast::<f32>();
        if payload_ptr.is_null() || scales_ptr.is_null() {
            return Err(InferError::Metal(
                "StorageModeShared MTLBuffer without a CPU pointer".to_string(),
            ));
        }
        // SAFETY: ranges checked by `ranges`, writer command buffer finished;
        // read-only with no concurrent write.
        let (codes, scales) = unsafe {
            (
                std::slice::from_raw_parts(
                    payload_ptr.add(payload_range.start),
                    payload_range.len(),
                ),
                std::slice::from_raw_parts(scales_ptr.add(scales_range.start), scales_range.len()),
            )
        };
        let mut out = vec![0.0_f32; cells];
        dequantize_rows(self.encoding, kv_dim, codes, scales, &mut out)?;
        Ok(out)
    }

    /// Ranges (code bytes, scale floats) of `cells` values starting
    /// at row `first_row`, checked against the logical lengths.
    fn ranges(
        &self,
        payload: &GpuTensor,
        first_row: usize,
        kv_dim: usize,
        cells: usize,
    ) -> Result<(std::ops::Range<usize>, std::ops::Range<usize>)> {
        let invalid = || {
            InferError::Dimension(format!(
                "quantized KV: {cells} values from row {first_row} outside the buffer"
            ))
        };
        if kv_dim == 0 || !kv_dim.is_multiple_of(KV_QUANT_GROUP) || !cells.is_multiple_of(kv_dim) {
            return Err(invalid());
        }
        let start = first_row.checked_mul(kv_dim).ok_or_else(invalid)?;
        let end = start.checked_add(cells).ok_or_else(invalid)?;
        let code = |cells| self.encoding.payload_len(cells).ok_or_else(invalid);
        let payload_range = code(start)?..code(end)?;
        let scales_range = start / KV_QUANT_GROUP * 2..end / KV_QUANT_GROUP * 2;
        if payload_range.end > payload.len() || scales_range.end > self.scales.len() {
            return Err(invalid());
        }
        Ok((payload_range, scales_range))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_bytes_match_each_allocated_format() {
        // 4096 cells per tensor: 64 groups, f32 scale and bias each.
        let cells = 4096;
        let scales = cells / KV_QUANT_GROUP * 2 * 4;
        assert_eq!(KvFormat::F32.pair_bytes(cells), Some(2 * cells * 4));
        assert_eq!(KvFormat::Bf16.pair_bytes(cells), Some(2 * cells * 2));
        assert_eq!(KvFormat::Q8.pair_bytes(cells), Some(2 * (cells + scales)));
        assert_eq!(
            KvFormat::K8V4.pair_bytes(cells),
            Some(cells + scales + cells / 2 + scales)
        );
        assert_eq!(
            KvFormat::Q4.pair_bytes(cells),
            Some(2 * (cells / 2 + scales))
        );
        // Q4: 0.625 bytes per value, not the 2 bytes of bf16.
        assert_eq!(
            KvFormat::Q4.pair_bytes(cells).map(|b| b * 8),
            Some(2 * cells * 5)
        );
        assert_eq!(KvFormat::Q4.pair_bytes(cells + 1), None);
    }

    #[test]
    fn resident_kv_bytes_follow_dense_and_refusal_fallbacks() {
        use super::super::utils::{resident_kv_bytes, with_kv_format_override};
        // 27B geometry (24 Q heads, 4 K/V, d256), 1024 rows.
        let heads = (24, 4, 256);
        let cells = 1024 * 4 * 256;
        for (format, quantized) in [
            (KvFormat::Bf16, KvFormat::Bf16),
            (KvFormat::Q8, KvFormat::Q8),
            (KvFormat::K8V4, KvFormat::K8V4),
            (KvFormat::Q4, KvFormat::Q4),
        ] {
            with_kv_format_override(format, || {
                let expect = |f: KvFormat| f.pair_bytes(cells).and_then(|b| u64::try_from(b).ok());
                assert_eq!(
                    resident_kv_bytes(true, false, heads, 1024),
                    expect(quantized)
                );
                // Sliding window or sinks: never quantized.
                assert_eq!(
                    resident_kv_bytes(true, true, heads, 1024),
                    expect(KvFormat::Bf16)
                );
                // d96 without a quantized kernel: bf16 fallback like `full_attention`.
                let refused = (24, 4, 96);
                let cells_96 = 1024 * 4 * 96;
                assert_eq!(
                    resident_kv_bytes(true, false, refused, 1024),
                    KvFormat::Bf16
                        .pair_bytes(cells_96)
                        .and_then(|b| u64::try_from(b).ok())
                );
            });
        }
        with_kv_format_override(KvFormat::F32, || {
            assert_eq!(
                resident_kv_bytes(false, false, heads, 1024),
                u64::try_from(cells * 2 * 4).ok()
            );
        });
    }

    fn quantize(encoding: KvEncoding, kv_dim: usize, values: &[f32]) -> (Vec<u8>, Vec<f32>) {
        let bytes = encoding.payload_len(values.len()).unwrap_or(0);
        let mut payload = vec![0_u8; bytes];
        let mut scales = vec![0.0_f32; values.len() / KV_QUANT_GROUP * 2];
        quantize_rows(encoding, kv_dim, values, &mut payload, &mut scales)
            .expect("invariant: consistent test lengths");
        (payload, scales)
    }

    fn roundtrip(encoding: KvEncoding, kv_dim: usize, values: &[f32]) -> Vec<f32> {
        let (payload, scales) = quantize(encoding, kv_dim, values);
        let mut out = vec![0.0_f32; values.len()];
        dequantize_rows(encoding, kv_dim, &payload, &scales, &mut out)
            .expect("invariant: consistent test lengths");
        out
    }

    #[test]
    fn aller_retour_borne_par_demi_pas() {
        let kv_dim = 256;
        let values: Vec<f32> = (0..4 * kv_dim)
            .map(|i| (i as f32 * 0.731).sin() * (1.0 + (i / 64) as f32))
            .collect();
        for (encoding, levels) in [(KvEncoding::Q8, 255.0_f32), (KvEncoding::Q4, 15.0)] {
            let out = roundtrip(encoding, kv_dim, &values);
            for (group, (x, y)) in values
                .chunks(KV_QUANT_GROUP)
                .zip(out.chunks(KV_QUANT_GROUP))
                .enumerate()
            {
                let lo = x.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let half_step = (hi - lo) / levels / 2.0;
                for (a, b) in x.iter().zip(y) {
                    assert!(
                        (a - b).abs() <= half_step * 1.001 + 1e-6,
                        "{encoding:?} group {group}: {a} -> {b} (half-step {half_step})"
                    );
                }
                // The group minimum is coded 0: restored exactly.
                assert_eq!(y.iter().copied().fold(f32::INFINITY, f32::min), lo);
            }
        }
    }

    #[test]
    fn groupe_constant_et_disposition_q4() {
        let mut values = vec![3.5_f32; 128];
        // Second group: 0..15 repeated → exact codes, low nibble = even index.
        for (i, value) in values[64..].iter_mut().enumerate() {
            *value = (i % 16) as f32;
        }
        let (payload, scales) = quantize(KvEncoding::Q4, 64, &values);
        assert_eq!(&scales, &[0.0, 3.5, 1.0, 0.0], "zero scale, exact bias");
        assert!(payload[..32].iter().all(|&b| b == 0), "constant group → 0");
        assert_eq!(payload[32], 0x10, "q[0]=0 low, q[1]=1 high");
        assert_eq!(payload[39], 0xfe, "q[14]=14 low, q[15]=15 high");
        assert_eq!(
            roundtrip(KvEncoding::Q4, 64, &values),
            values,
            "values on the grid: exact"
        );
    }

    #[test]
    fn valeurs_non_finies_definies() {
        let mut values: Vec<f32> = (0..64).map(|i| i as f32).collect();
        values[5] = f32::NAN;
        // NaN outside the head: ignored by the bounds, coded 0.
        let (payload, scales) = quantize(KvEncoding::Q8, 64, &values);
        assert_eq!(scales, [63.0 / 255.0, 0.0]);
        assert_eq!(payload[5], 0);
        assert_eq!(payload[63], 255);
        // NaN at the head: NaN scale, all codes 0.
        values[0] = f32::NAN;
        let (payload, scales) = quantize(KvEncoding::Q8, 64, &values);
        assert!(scales[0].is_nan());
        assert!(payload.iter().all(|&b| b == 0));
        // Infinity: infinite scale, defined codes (0), no code out of range.
        values[0] = f32::INFINITY;
        values[5] = 1.0;
        let (payload, scales) = quantize(KvEncoding::Q8, 64, &values);
        assert_eq!(scales, [f32::INFINITY, 1.0]);
        assert!(payload.iter().all(|&b| b == 0));
    }

    #[test]
    fn longueurs_incoherentes_refusees() {
        let mut payload = vec![0_u8; 64];
        let mut scales = vec![0.0_f32; 2];
        let values = vec![0.0_f32; 64];
        assert!(quantize_rows(KvEncoding::Bf16, 64, &values, &mut payload, &mut scales).is_err());
        assert!(quantize_rows(KvEncoding::Q8, 96, &values, &mut payload, &mut scales).is_err());
        assert!(quantize_rows(KvEncoding::Q4, 64, &values, &mut payload, &mut scales).is_err());
        assert_eq!(KvEncoding::Q4.payload_len(64), Some(32));
        assert_eq!(KvEncoding::Q8.payload_len(32), None);
        assert_eq!(KvEncoding::Bf16.payload_len(3), Some(3));
    }
}
