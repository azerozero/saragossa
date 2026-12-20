//! Metal kernels specific to Flash-Next (`qwen4_exp`): hyper-connections and PLE.
//!
//! Each kernel transcribes the f32 operation order of the CPU reference
//! (`src/qwen4_exp/residual.rs`, `src/qwen4_exp/ple.rs`) so that the gap stays at the level of
//! accumulation.

use metal::{ComputePipelineState, Device};

use super::super::kernels::compile_kernels;
use super::prefill_kernels::FastPrefillKernels;
use crate::Result;

const SOURCE: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// RMS norm per group of `group` values, gain `1 + w` (w of the full
// width): one 1024-thread threadgroup per group, simd reduction.
// The kernels below with a `_rows` twin share one inline body: the twin only
// offsets its pointers by the row (grid z or y), so each row of a contiguous
// `[rows, ...]` buffer gets the bits of the single-row kernel.
static inline void rms_norm_1p_group(
    device const float* x, device const float* w, device float* out, uint group,
    float eps, uint tid, uint lane, uint simd, uint g, threadgroup float* partial
) {
    const uint base = g * group;
    float ss = 0.0f;
    for (uint col = tid; col < group; col += 1024u) {
        const float v = x[base + col];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) {
        partial[simd] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(lane < 32u ? partial[lane] : 0.0f);
    const float inv = 1.0f / sqrt(total / float(group) + eps);
    for (uint col = tid; col < group; col += 1024u) {
        const uint i = base + col;
        out[i] = (x[i] * inv) * (1.0f + w[i]);
    }
}

kernel void flash_next_rms_norm_1p_groups_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& group [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint g [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[32];
    rms_norm_1p_group(x, w, out, group, eps, tid, lane, simd, g, partial);
}

// Rows: grid (groups, rows), `stride` = values per row.
kernel void flash_next_rms_norm_1p_groups_rows_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& group [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& stride [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[32];
    const uint offset = tg.y * stride;
    rms_norm_1p_group(x + offset, w, out + offset, group, eps, tid, lane, simd, tg.x, partial);
}

// Injection, partial sums: `partial[s, c] = Σ_{d ∈ slice c} W[s, d]·n[d]`,
// one contiguous slice of about `width / chunks` values per threadgroup (256).
static inline void hc_inject_partial(
    device const float* normed, device const float* w, device float* partial, uint2 dims,
    uint tid, uint lane, uint simd, uint2 tg, threadgroup float* shared
) {
    const uint width = dims.x;
    const uint chunks = dims.y;
    // Slices [c·width/chunks, (c+1)·width/chunks) cover the whole row.
    const uint start = tg.x * width / chunks;
    const uint end = (tg.x + 1u) * width / chunks;
    const uint row = tg.y * width;
    float acc = 0.0f;
    for (uint d = start + tid; d < end; d += 256u) {
        acc += w[row + d] * normed[d];
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        shared[simd] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            total += shared[k];
        }
        partial[tg.y * chunks + tg.x] = total;
    }
}

kernel void flash_next_hc_inject_partial_f32(
    device const float* normed [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup float shared[8];
    hc_inject_partial(normed, w, partial, dims, tid, lane, simd, tg, shared);
}

// Rows: grid (chunks, hc, rows); `normed` rows of `width`, `partial` rows of
// `hc·chunks` (`streams` = hc).
kernel void flash_next_hc_inject_partial_rows_f32(
    device const float* normed [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    constant uint& streams [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    threadgroup float shared[8];
    hc_inject_partial(normed + tg.z * dims.x, w, partial + tg.z * streams * dims.y, dims,
                      tid, lane, simd, tg.xy, shared);
}

// NOTE: Preserve the combine ABI after a FAST injection GEMM. Only the first
// partial carries the product; clearing the rest prevents stale split-K sums
// from a preceding layer or a different prefill chunk size being consumed.
kernel void flash_next_hc_inject_gemm_partials_f32(
    device const float* products [[buffer(0)]],
    device float* partial [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < dims.x * dims.y) {
        partial[i] = i % dims.y == 0u ? products[i / dims.y] : 0.0f;
    }
}

// `low[i] = SiLU((Σ_c partial[i, c]) / hc)`: reduces the `chunks` partial
// sums of the Down (1 slice: `partial` can be `low`, in place).
static inline void hc_silu_scale(
    device const float* partial, device float* low, float hc, uint chunks, uint i
) {
    float sum = 0.0f;
    for (uint c = 0u; c < chunks; ++c) {
        sum += partial[i * chunks + c];
    }
    const float v = sum / hc;
    low[i] = v * (1.0f / (1.0f + exp(-v)));
}

kernel void flash_next_hc_silu_scale_f32(
    device const float* partial [[buffer(0)]],
    device float* low [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant float& hc [[buffer(3)]],
    constant uint& chunks [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) {
        return;
    }
    hc_silu_scale(partial, low, hc, chunks, i);
}

// Rows: grid (n, rows); `partial` rows of `n·chunks`, `low` rows of `n`.
kernel void flash_next_hc_silu_scale_rows_f32(
    device const float* partial [[buffer(0)]],
    device float* low [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant float& hc [[buffer(3)]],
    constant uint& chunks [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= n) {
        return;
    }
    hc_silu_scale(partial + gid.y * n * chunks, low + gid.y * n, hc, chunks, gid.x);
}

// Split-K qmv u8 gs64 (Down of the hyper-connections, few rows, long
// input): one simdgroup per (row, word slice), 8 rows per
// threadgroup; `partial[row, c]`. Dequantization of
// `affine_qmv_fast_aligned_u8_gs64_f32`: `float(q)·scale + bias`.
// dims = (out_dim, in_dim, packed_cols, groups), `chunks` divides `packed_cols`.
kernel void flash_next_qmv_u8_gs64_splitk_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* partial [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& chunks [[buffer(6)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint row = tile.y * 8u + simd_gid;
    if (row >= out_dim) {
        return;
    }
    const uint words = packed_cols / chunks;
    const uint first = tile.x * words;
    float acc = 0.0f;
    for (uint w = first + lane; w < first + words; w += 32u) {
        const uint word = packed[row * packed_cols + w];
        const uint col = w * 4u;
        const uint affine_index = row * groups + min(col / 64u, groups - 1u);
        const float scale = scales[affine_index];
        const float bias = biases[affine_index];
        for (uint k = 0u; k < 4u; ++k) {
            const float q = float((word >> (8u * k)) & 0xffu);
            acc += lhs[col + k] * ((q * scale) + bias);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        partial[row * chunks + tile.x] = acc;
    }
}

// Rows variant (D3): `RB` rows per threadgroup (grid z = row tiles) share each
// weight word and its scale/bias; every row keeps the single-row sequence
// (same lanes, same words, same `acc += lhs·((q·scale)+bias)`, same simd_sum).
// `lhs` rows of `in_dim`, `partial` rows of `out_dim·chunks`.
template <uint RB>
kernel void flash_next_qmv_u8_gs64_splitk_rows_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* partial [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& chunks [[buffer(6)]],
    constant uint& rows [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint row = tile.y * 8u + simd_gid;
    if (row >= out_dim) {
        return;
    }
    const uint r0 = tile.z * RB;
    const uint words = packed_cols / chunks;
    const uint first = tile.x * words;
    float acc[RB];
    for (uint r = 0u; r < RB; ++r) {
        acc[r] = 0.0f;
    }
    for (uint w = first + lane; w < first + words; w += 32u) {
        const uint word = packed[row * packed_cols + w];
        const uint col = w * 4u;
        const uint affine_index = row * groups + min(col / 64u, groups - 1u);
        const float scale = scales[affine_index];
        const float bias = biases[affine_index];
        for (uint r = 0u; r < RB; ++r) {
            if (r0 + r < rows) {
                device const float* x = lhs + (r0 + r) * in_dim;
                for (uint k = 0u; k < 4u; ++k) {
                    const float q = float((word >> (8u * k)) & 0xffu);
                    acc[r] += x[col + k] * ((q * scale) + bias);
                }
            }
        }
    }
    for (uint r = 0u; r < RB; ++r) {
        const float total = simd_sum(acc[r]);
        if (lane == 0u && r0 + r < rows) {
            partial[(r0 + r) * out_dim * chunks + row * chunks + tile.x] = total;
        }
    }
}
template [[host_name("flash_next_qmv_u8_gs64_splitk_rows8_f32")]] kernel void
flash_next_qmv_u8_gs64_splitk_rows_f32<8u>(
    device const float*, device const uint*, device const bfloat*, device const bfloat*,
    device float*, constant uint4&, constant uint&, constant uint&, uint, uint, uint3);

// NOTE: OB = 4 output rows per simdgroup lets each weight word column's
// RB x 4 activations be loaded once and reused for OB output rows. Each
// (output row, input row) keeps the same lanes, words, FMA sequence
// (`acc += x·((q·scale)+bias)`) and simd_sum as rows8, hence the same bits.
// RB = 4, OB = 4 measured fastest among 4x2, 2x4, 8x2 and 4x4; none spilled.
// Each threadgroup has 8 simdgroups and covers 8·OB output rows, with grid
// (chunks, ⌈out/(8·OB)⌉, ⌈rows/RB⌉).
template <uint RB, uint OB>
kernel void flash_next_qmv_u8_gs64_splitk_rows_ob_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* partial [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& chunks [[buffer(6)]],
    constant uint& rows [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint row0 = (tile.y * 8u + simd_gid) * OB;
    if (row0 >= out_dim) {
        return;
    }
    const uint r0 = tile.z * RB;
    const uint words = packed_cols / chunks;
    const uint first = tile.x * words;
    float acc[OB][RB];
    for (uint o = 0u; o < OB; ++o) {
        for (uint r = 0u; r < RB; ++r) {
            acc[o][r] = 0.0f;
        }
    }
    for (uint w = first + lane; w < first + words; w += 32u) {
        const uint col = w * 4u;
        float x[RB][4];
        for (uint r = 0u; r < RB; ++r) {
            for (uint k = 0u; k < 4u; ++k) {
                x[r][k] = r0 + r < rows ? lhs[(r0 + r) * in_dim + col + k] : 0.0f;
            }
        }
        for (uint o = 0u; o < OB; ++o) {
            const uint row = row0 + o;
            if (row < out_dim) {
                const uint word = packed[row * packed_cols + w];
                const uint affine_index = row * groups + min(col / 64u, groups - 1u);
                const float scale = scales[affine_index];
                const float bias = biases[affine_index];
                for (uint r = 0u; r < RB; ++r) {
                    if (r0 + r < rows) {
                        for (uint k = 0u; k < 4u; ++k) {
                            const float q = float((word >> (8u * k)) & 0xffu);
                            acc[o][r] += x[r][k] * ((q * scale) + bias);
                        }
                    }
                }
            }
        }
    }
    for (uint o = 0u; o < OB; ++o) {
        const uint row = row0 + o;
        for (uint r = 0u; r < RB; ++r) {
            const float total = simd_sum(acc[o][r]);
            if (lane == 0u && row < out_dim && r0 + r < rows) {
                partial[(r0 + r) * out_dim * chunks + row * chunks + tile.x] = total;
            }
        }
    }
}
template [[host_name("flash_next_qmv_u8_gs64_splitk_rb4ob4_f32")]] kernel void
flash_next_qmv_u8_gs64_splitk_rows_ob_f32<4u, 4u>(
    device const float*, device const uint*, device const bfloat*, device const bfloat*,
    device float*, constant uint4&, constant uint&, constant uint&, uint, uint, uint3);

// Branch input `x[d] = (Σ_s σ(up[s,d])·n[s,d]) / hc`.
static inline void hc_mix(
    device const float* normed, device const float* up, device float* x, uint hidden,
    uint hc, uint d
) {
    float acc = 0.0f;
    for (uint s = 0u; s < hc; ++s) {
        const uint i = s * hidden + d;
        acc += (1.0f / (1.0f + exp(-up[i]))) * normed[i];
    }
    x[d] = acc / float(hc);
}

kernel void flash_next_hc_mix_f32(
    device const float* normed [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* x [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= dims.x) {
        return;
    }
    hc_mix(normed, up, x, dims.x, dims.y, d);
}

// Rows: grid (hidden, rows); `normed`/`up` rows of `hidden·hc`, `x` of `hidden`.
kernel void flash_next_hc_mix_rows_f32(
    device const float* normed [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* x [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dims.x) {
        return;
    }
    const uint width = dims.x * dims.y;
    hc_mix(normed + gid.y * width, up + gid.y * width, x + gid.y * dims.x, dims.x, dims.y, gid.x);
}

// `out[s,d] = h[s,d] + 2σ(inj[s]/hc)·f[d]`, `inj[s]` reduced here from the
// `chunks` partial sums of the injection. dims = (hidden, hc, chunks, 0).
static inline void hc_combine(
    device const float* h, device const float* partial, device const float* f,
    device float* out, uint hidden, uint hc, uint chunks, uint i
) {
    const uint s = i / hidden;
    float inj = 0.0f;
    for (uint c = 0u; c < chunks; ++c) {
        inj += partial[s * chunks + c];
    }
    const float w = 2.0f * (1.0f / (1.0f + exp(-(inj / float(hc)))));
    out[i] = h[i] + w * f[i % hidden];
}

kernel void flash_next_hc_combine_f32(
    device const float* h [[buffer(0)]],
    device const float* partial [[buffer(1)]],
    device const float* f [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= dims.x * dims.y) {
        return;
    }
    hc_combine(h, partial, f, out, dims.x, dims.y, dims.z, i);
}

// Rows: grid (hidden·hc, rows); `h`/`out` rows of `hidden·hc`, `partial` of
// `hc·chunks`, `f` of `hidden`.
kernel void flash_next_hc_combine_rows_f32(
    device const float* h [[buffer(0)]],
    device const float* partial [[buffer(1)]],
    device const float* f [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint width = dims.x * dims.y;
    if (gid.x >= width) {
        return;
    }
    const uint r = gid.y;
    hc_combine(h + r * width, partial + r * dims.y * dims.z, f + r * dims.x, out + r * width,
               dims.x, dims.y, dims.z, gid.x);
}

// PLE: `emb[i] = lut[byte[i]]`, with `lut` = E4M3 × per-tensor scale
// (NaNs are rejected on the CPU side at read time).
kernel void flash_next_ple_gather_f32(
    device const uchar* bytes [[buffer(0)]],
    device const float* lut [[buffer(1)]],
    device float* emb [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        emb[i] = lut[bytes[i]];
    }
}

// PLE: per stream `s`, `d = ⟨k̂_s, q̂_s⟩/√hidden`,
// `g = σ(sign(d)·√max(|d|, 1e-6))`, `gated_s = g·value`.
kernel void flash_next_ple_gate_f32(
    device const float* key [[buffer(0)]],
    device const float* query [[buffer(1)]],
    device const float* value [[buffer(2)]],
    device float* gated [[buffer(3)]],
    constant uint& hidden [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint s [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[256];
    const uint base = s * hidden;
    float acc = 0.0f;
    for (uint d = tid; d < hidden; d += 256u) {
        acc += key[base + d] * query[base + d];
    }
    partial[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float dot = partial[0] / sqrt(float(hidden));
    const float sign = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
    const float g = 1.0f / (1.0f + exp(-(sqrt(max(fabs(dot), 1.0e-6f)) * sign)));
    for (uint d = tid; d < hidden; d += 256u) {
        gated[base + d] = g * value[d];
    }
}

// PLE: dilated depthwise conv over the `normed` history, then
// `out = h + (gated + SiLU(acc))`. `ring` keeps the last `span = (k−1)·dilation`
// columns; the slot of the current step is read back (t − span) before
// being overwritten. dims = (width, kernel, dilation, step).
kernel void flash_next_ple_conv_add_f32(
    device const float* h [[buffer(0)]],
    device const float* gated [[buffer(1)]],
    device const float* normed [[buffer(2)]],
    device float* ring [[buffer(3)]],
    device const float* conv [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    uint c [[thread_position_in_grid]]
) {
    const uint width = dims.x;
    const uint k = dims.y;
    const uint dilation = dims.z;
    const uint step = dims.w;
    if (c >= width) {
        return;
    }
    const uint span = (k - 1u) * dilation;
    float acc = 0.0f;
    for (uint j = 0u; j < k; ++j) {
        const uint back = span - j * dilation;
        if (back == 0u) {
            acc += conv[c * k + j] * normed[c];
        } else if (step >= back) {
            acc += conv[c * k + j] * ring[((step - back) % span) * width + c];
        }
    }
    const float ple = gated[c] + acc * (1.0f / (1.0f + exp(-acc)));
    out[c] = h[c] + ple;
    if (span > 0u) {
        ring[(step % span) * width + c] = normed[c];
    }
}

// Sparse QSA, pooling of an indexer block: mean of the 4 raw keys
// (`raw[k, d]`), `k_layernorm` with gain `1 + w`, RoPE (`freqs`, first
// 2·|freqs| dimensions, `rotate_half`) at the block start position `start`;
// writes `pooled[block, :]`. One threadgroup of `d` threads (d = 128).
// The row twin sums the same keys in the same order, read from the ring or
// from the chunk rows, then shares this tail.
static inline void index_pool_finish(
    float v, device const float* norm, device const float* freqs, device float* pooled,
    uint d, uint compress, uint block, uint half_rot, float eps, uint tid, uint lane,
    uint simd, threadgroup float* values, threadgroup float* partial
) {
    v = v / float(compress);
    const float ss = simd_sum(v * v);
    if (lane == 0u) {
        partial[simd] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint k = 0u; k < d / 32u; ++k) {
        total += partial[k];
    }
    const float inv = 1.0f / sqrt(total / float(d) + eps);
    values[tid] = (v * inv) * norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = values[tid];
    const float position = float(block * compress);
    if (tid < half_rot) {
        const float angle = position * freqs[tid];
        out = values[tid] * precise::cos(angle) - values[tid + half_rot] * precise::sin(angle);
    } else if (tid < 2u * half_rot) {
        const float angle = position * freqs[tid - half_rot];
        out = values[tid] * precise::cos(angle) + values[tid - half_rot] * precise::sin(angle);
    }
    pooled[block * d + tid] = out;
}

kernel void flash_next_index_pool_f32(
    device const float* raw [[buffer(0)]],
    device const float* norm [[buffer(1)]],
    device const float* freqs [[buffer(2)]],
    device float* pooled [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    const uint d = dims.x;
    const uint compress = dims.y;
    threadgroup float values[256];
    threadgroup float partial[8];
    float v = 0.0f;
    for (uint t = 0u; t < compress; ++t) {
        v += raw[t * d + tid];
    }
    index_pool_finish(v, norm, freqs, pooled, d, compress, dims.z, dims.w, eps, tid, lane,
                      simd, values, partial);
}

// Row twin: one threadgroup per block completed inside the chunk, block
// `dims.z + tg`. The key of position `p` comes from the ring (`p < base`, the
// block started in an earlier chunk) or from the chunk row `p − base` of the
// indexer projections. src = (base, row stride of `qk`, offset of the raw key).
kernel void flash_next_index_pool_rows_f32(
    device const float* raw [[buffer(0)]],
    device const float* norm [[buffer(1)]],
    device const float* freqs [[buffer(2)]],
    device float* pooled [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint4& src [[buffer(6)]],
    device const float* qk [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    const uint d = dims.x;
    const uint compress = dims.y;
    const uint block = dims.z + tg;
    threadgroup float values[256];
    threadgroup float partial[8];
    float v = 0.0f;
    for (uint t = 0u; t < compress; ++t) {
        const uint p = block * compress + t;
        v += p < src.x ? raw[t * d + tid] : qk[(p - src.x) * src.y + src.z + tid];
    }
    index_pool_finish(v, norm, freqs, pooled, d, compress, block, dims.w, eps, tid, lane,
                      simd, values, partial);
}

// RMS norm per head (gains `1 + w`) then partial rotate-half RoPE at the
// token position, for the attention q/k and the indexer queries.
// The angle follows the CPU reference (`rope_in_place`, like transformers):
// `position·inv_freq` in f32, then accurate sin/cos. The arena generic
// kernel computes `position / pow(θ, e)` in fast-math, and its error grows
// with the position (1e-4 relative at 32k). One threadgroup of d threads per head
// (d ≤ 256, multiple of 32). dims = (d, rotary/2, position, 0).
static inline void rms_norm_rope_head(
    device const float* input, device const float* norm, device const float* freqs,
    device float* out, uint d, uint half_rot, float position, float eps, uint tid,
    uint lane, uint simd, uint head, threadgroup float* values, threadgroup float* partial
) {
    const uint start = head * d;
    const float v = input[start + tid];
    const float ss = simd_sum(v * v);
    if (lane == 0u) {
        partial[simd] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint k = 0u; k < d / 32u; ++k) {
        total += partial[k];
    }
    const float inv = 1.0f / sqrt(total / float(d) + eps);
    values[tid] = (v * inv) * norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float result = values[tid];
    if (tid < half_rot) {
        const float angle = position * freqs[tid];
        result = values[tid] * precise::cos(angle) - values[tid + half_rot] * precise::sin(angle);
    } else if (tid < 2u * half_rot) {
        const float angle = position * freqs[tid - half_rot];
        result = values[tid] * precise::cos(angle) + values[tid - half_rot] * precise::sin(angle);
    }
    out[start + tid] = result;
}

kernel void flash_next_rms_norm_rope_f32(
    device const float* input [[buffer(0)]],
    device const float* norm [[buffer(1)]],
    device const float* freqs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    threadgroup float values[256];
    threadgroup float partial[8];
    rms_norm_rope_head(input, norm, freqs, out, dims.x, dims.y, float(dims.z), eps, tid, lane,
                       simd, head, values, partial);
}

// Row twin: threadgroup (head, row), row `row` read at `row·strides.x`,
// written at `row·strides.y` and rotated at position `dims.z + row`.
kernel void flash_next_rms_norm_rope_rows_f32(
    device const float* input [[buffer(0)]],
    device const float* norm [[buffer(1)]],
    device const float* freqs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint2& strides [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup float values[256];
    threadgroup float partial[8];
    rms_norm_rope_head(input + tg.y * strides.x, norm, freqs, out + tg.y * strides.y, dims.x,
                       dims.y, float(dims.z + tg.y), eps, tid, lane, simd, tg.x, values,
                       partial);
}


// MTP input: broadcast each token's fc_embedding over its own streams.
// The scalar dispatch has a single row (gid.y == 0).
kernel void flash_next_mtp_add_streams_f32(
    device const float* fh [[buffer(0)]],
    device const float* fe [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x < dims.x) {
        const uint i = gid.y * dims.x + gid.x;
        out[i] = fh[i] + fe[gid.y * dims.y + gid.x % dims.y];
    }
}

// Sparse QSA, scores of the full blocks: `s_b = Σ_h ReLU(q_h·k̄_b)/√d + 0`
// (normalized signed zeros). One simdgroup per block, 8 blocks per threadgroup.
// dims = (heads, d, full blocks, 0).
static inline void index_scores_block(
    device const float* q, device const float* pooled, device float* scores, uint heads,
    uint d, uint blocks, uint lane, uint simd, uint tg
) {
    const uint b = tg * 8u + simd;
    if (b >= blocks) {
        return;
    }
    float s = 0.0f;
    for (uint h = 0u; h < heads; ++h) {
        float acc = 0.0f;
        for (uint i = lane; i < d; i += 32u) {
            acc += q[h * d + i] * pooled[b * d + i];
        }
        s += max(simd_sum(acc), 0.0f);
    }
    if (lane == 0u) {
        scores[b] = s / sqrt(float(d)) + 0.0f;
    }
}

kernel void flash_next_index_scores_f32(
    device const float* q [[buffer(0)]],
    device const float* pooled [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    index_scores_block(q, pooled, scores, dims.x, dims.y, dims.z, lane, simd, tg);
}

// Row twin: threadgroup (blocks / 8, row); the row sees `visible = dims.z +
// row` tokens, hence `visible / dims.w` complete blocks. Its queries are
// `[heads, d]` at `row·heads·d`, its scores at `row·stride`.
kernel void flash_next_index_scores_rows_f32(
    device const float* q [[buffer(0)]],
    device const float* pooled [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant uint& stride [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint heads = dims.x;
    const uint d = dims.y;
    index_scores_block(q + tg.y * heads * d, pooled, scores + tg.y * stride, heads, d,
                       (dims.z + tg.y) / dims.w, lane, simd, tg.x);
}

// Sparse QSA, top-`keep` blocks by exact radix on the f32 bits (scores ≥ 0,
// bit order = value order): 4 passes of 8 bits from most to least
// significant give the threshold value T and the number `r` of ties at T to
// keep; the index-ordered compaction keeps the scores > T and the first `r`
// equal to T (smallest indices, like `select_for_query`), sorted.
// One threadgroup of 1024 threads.
static inline void index_topk_body(
    device const float* scores, device uint* selected, uint count, uint keep, uint tid,
    uint lane, uint simd, threadgroup atomic_uint* hist, threadgroup uint* shared_state,
    threadgroup uint* scan_a, threadgroup uint* scan_b
) {
    uint prefix = 0u;
    uint prefix_mask = 0u;
    uint remaining = keep;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256u) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < count; i += 1024u) {
            const uint bits = as_type<uint>(scores[i] + 0.0f);
            if ((bits & prefix_mask) == prefix) {
                atomic_fetch_add_explicit(&hist[(bits >> uint(shift)) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint above = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (above + c >= remaining) {
                    shared_state[0] = prefix | (uint(bin) << uint(shift));
                    shared_state[1] = remaining - above;
                    break;
                }
                above += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = shared_state[0];
        remaining = shared_state[1];
        prefix_mask |= 255u << uint(shift);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint threshold = prefix;
    uint out_base = 0u;
    uint eq_taken = 0u;
    for (uint start = 0u; start < count; start += 1024u) {
        const uint i = start + tid;
        const uint bits = i < count ? as_type<uint>(scores[i] + 0.0f) : 0u;
        const uint gt = (i < count && bits > threshold) ? 1u : 0u;
        const uint eq = (i < count && bits == threshold) ? 1u : 0u;
        // Rank of the equal values in the chunk (simd exclusive prefix then threadgroup).
        const uint eq_simd = simd_prefix_exclusive_sum(eq);
        const uint eq_total_simd = simd_sum(eq);
        if (lane == 0u) {
            scan_a[simd] = eq_total_simd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_before = 0u;
        uint eq_chunk = 0u;
        for (uint k = 0u; k < 32u; ++k) {
            eq_before += k < simd ? scan_a[k] : 0u;
            eq_chunk += scan_a[k];
        }
        const uint take_eq = (eq == 1u && eq_taken + eq_before + eq_simd < remaining) ? 1u : 0u;
        const uint sel = gt | take_eq;
        const uint sel_simd = simd_prefix_exclusive_sum(sel);
        const uint sel_total_simd = simd_sum(sel);
        if (lane == 0u) {
            scan_b[simd] = sel_total_simd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sel_before = 0u;
        uint sel_chunk = 0u;
        for (uint k = 0u; k < 32u; ++k) {
            sel_before += k < simd ? scan_b[k] : 0u;
            sel_chunk += scan_b[k];
        }
        if (sel == 1u) {
            selected[out_base + sel_before + sel_simd] = i;
        }
        out_base += sel_chunk;
        eq_taken = min(remaining, eq_taken + eq_chunk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void flash_next_index_topk_f32(
    device const float* scores [[buffer(0)]],
    device uint* selected [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup atomic_uint hist[256];
    threadgroup uint shared_state[2];
    threadgroup uint scan_a[32];
    threadgroup uint scan_b[32];
    index_topk_body(scores, selected, dims.x, dims.y, tid, lane, simd, hist, shared_state,
                    scan_a, scan_b);
}

// Row twin: one threadgroup per row, `(dims.x + row) / dims.z` complete
// blocks, scores at `row·dims.w`, selection at `row·keep`.
kernel void flash_next_index_topk_rows_f32(
    device const float* scores [[buffer(0)]],
    device uint* selected [[buffer(1)]],
    constant uint4& dims [[buffer(2)]],
    constant uint& keep [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    threadgroup atomic_uint hist[256];
    threadgroup uint shared_state[2];
    threadgroup uint scan_a[32];
    threadgroup uint scan_b[32];
    index_topk_body(scores + row * dims.w, selected + row * keep, (dims.x + row) / dims.z, keep,
                    tid, lane, simd, hist, shared_state, scan_a, scan_b);
}
// Decode-only histogram update. Exponent skew (or all-equal inputs) must cost
// one atomic per occupied SIMD bin, rather than one serialized atomic per lane.
// Every lane participates, including inactive lanes in the last slice/prefix.
static inline void decode_topk_hist_add(
    threadgroup atomic_uint* hist, uint digit, bool active, uint lane
) {
    uint next = simd_min(active ? digit : 0xffffffffu);
    while (next != 0xffffffffu) {
        const uint n = simd_sum((active && digit == next) ? 1u : 0u);
        if (lane == 0u) {
            atomic_fetch_add_explicit(&hist[next], n, memory_order_relaxed);
        }
        active = active && digit != next;
        next = simd_min(active ? digit : 0xffffffffu);
    }
}

// Variant B: one 1024-score slice per group, 256 threads and 8 KiB of counters.
// 11/11/10 bits need three histogram passes, without 65536-bin clears/partials.
// Each SIMD contributes one atomic per occupied bin; each group then owns its
// device row exclusively, so no device atomics or clearing dispatch are needed.
// dims = (count, keep, groups, shift); partial rows always have stride 2048.
kernel void flash_next_index_topk_decode_hist_f32(
    device const float* scores [[buffer(0)]],
    device uint* partials [[buffer(2)]],
    device const uint* state [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    threadgroup atomic_uint hist[2048];
    const uint bins = dims.w == 0u ? 1024u : 2048u;
    const uint prefix = dims.w == 21u ? 0u : state[0];
    const uint mask = dims.w == 21u ? 0u : (dims.w == 10u ? 0xffe00000u : 0xfffffc00u);
    for (uint bin = tid; bin < bins; bin += 256u) {
        atomic_store_explicit(&hist[bin], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = 0u; offset < 1024u; offset += 256u) {
        const uint i = group * 1024u + offset + tid;
        const uint bits = i < dims.x ? as_type<uint>(scores[i] + 0.0f) : 0u;
        decode_topk_hist_add(hist, (bits >> dims.w) & (bins - 1u),
                            i < dims.x && (bits & mask) == prefix, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint bin = tid; bin < bins; bin += 256u) {
        partials[group * 2048u + bin] = atomic_load_explicit(&hist[bin], memory_order_relaxed);
    }
}

// One 1024-thread group: each thread owns two adjacent bins (one for the last
// digit). Threads and their local bins run highest first, so exclusive prefix
// sums in this reversed order count values strictly above each bin.
static inline uint2 decode_topk_merge(
    device const uint* partials, device const uint* state, uint4 dims,
    uint tid, uint lane, uint simd, threadgroup uint* sums, threadgroup uint* result
) {
    const uint bins = dims.w == 0u ? 1024u : 2048u;
    const uint per_thread = bins / 1024u;
    const uint first_bin = bins - (tid + 1u) * per_thread;
    const uint prefix = dims.w == 21u ? 0u : state[0];
    const uint remaining = dims.w == 21u ? dims.y : state[1];
    uint2 counts = uint2(0u);
    for (uint group = 0u; group < dims.z; ++group) {
        device const uint* row = partials + group * 2048u;
        if (per_thread == 2u) {
            // Both the row stride and first_bin are even: adjacent uint2 loads
            // are aligned and coalesced across lanes in each group row.
            counts += reinterpret_cast<device const uint2*>(row)[first_bin / 2u];
        } else {
            // The final histogram leaves its upper 1024 counters untouched.
            counts.x += row[first_bin];
        }
    }
    const uint total = counts.x + counts.y;
    const uint simd_above = simd_prefix_exclusive_sum(total);
    const uint group_total = simd_sum(total);
    if (lane == 0u) {
        sums[simd] = group_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const uint value = sums[lane];
        sums[lane] = simd_prefix_exclusive_sum(value);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint above = sums[simd] + simd_above;
    for (uint j = per_thread; j > 0u; --j) {
        const uint n = counts[j - 1u];
        // The strict lower bound excludes empty bins and bins below an exact
        // quota boundary, leaving precisely one writer for 0 < keep <= count.
        if (above < remaining && above + n >= remaining) {
            const uint bin = first_bin + j - 1u;
            result[0] = prefix | (bin << dims.w);
            result[1] = remaining - above;
            break;
        }
        above += n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return uint2(result[0], result[1]);
}

kernel void flash_next_index_topk_decode_merge_f32(
    device const uint* partials [[buffer(2)]],
    device uint* state [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint sums[32];
    threadgroup uint result[2];
    const uint2 next = decode_topk_merge(partials, state, dims, tid, lane, simd, sums, result);
    if (tid == 0u) {
        state[0] = next.x;
        state[1] = next.y;
    }
}

// Once the final merge fixes T/r, histogram storage is dead. Reuse its first
// [groups][2] words for each slice's (gt, eq) counts; no extra scratch is needed.
// A dispatch barrier separates the final merge, this pass and the write pass.
kernel void flash_next_index_topk_decode_count_f32(
    device const float* scores [[buffer(0)]],
    device uint2* counts [[buffer(2)]],
    device const uint* state [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    threadgroup uint2 sums[8];
    const uint threshold = state[0];
    uint2 total = uint2(0u);
    for (uint offset = 0u; offset < 1024u; offset += 256u) {
        const uint i = group * 1024u + offset + tid;
        const uint bits = i < dims.x ? as_type<uint>(scores[i] + 0.0f) : 0u;
        total += uint2((i < dims.x && bits > threshold) ? 1u : 0u,
                       (i < dims.x && bits == threshold) ? 1u : 0u);
    }
    const uint2 simd_total = uint2(simd_sum(total.x), simd_sum(total.y));
    if (lane == 0u) {
        sums[simd] = simd_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const uint2 value = lane < 8u ? sums[lane] : uint2(0u);
        const uint2 slice_total = uint2(simd_sum(value.x), simd_sum(value.y));
        if (lane == 0u) {
            counts[group] = slice_total;
        }
    }
}

// One threadgroup per 1024-score slice, one score per thread. Only SIMD 0 reads
// preceding slice counts (at most eight entries per lane at 262144 capacity).
// For index i, gt_before + min(eq_before, r) is its exact index-ordered output
// rank; ties are retained only while eq_before < r, even across slice boundaries.
kernel void flash_next_index_topk_decode_write_f32(
    device const float* scores [[buffer(0)]],
    device uint* selected [[buffer(1)]],
    device const uint2* counts [[buffer(2)]],
    device const uint* state [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    threadgroup uint2 scan[32];
    threadgroup uint2 slice_before;
    const uint threshold = state[0];
    const uint remaining = state[1];
    const uint i = group * 1024u + tid;
    const uint bits = i < dims.x ? as_type<uint>(scores[i] + 0.0f) : 0u;
    const uint gt = (i < dims.x && bits > threshold) ? 1u : 0u;
    const uint eq = (i < dims.x && bits == threshold) ? 1u : 0u;
    const uint2 local_before = uint2(simd_prefix_exclusive_sum(gt),
                                     simd_prefix_exclusive_sum(eq));
    const uint2 simd_total = uint2(simd_sum(gt), simd_sum(eq));
    if (lane == 0u) {
        scan[simd] = simd_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const uint2 value = scan[lane];
        scan[lane] = uint2(simd_prefix_exclusive_sum(value.x),
                           simd_prefix_exclusive_sum(value.y));
        uint2 preceding = uint2(0u);
        for (uint slice = lane; slice < group; slice += 32u) {
            preceding += counts[slice];
        }
        const uint2 prefix = uint2(simd_sum(preceding.x), simd_sum(preceding.y));
        if (lane == 0u) {
            slice_before = prefix;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 before = slice_before + scan[simd] + local_before;
    if (gt != 0u || (eq != 0u && before.y < remaining)) {
        selected[before.x + min(before.y, remaining)] = i;
    }
}

// Sparse QSA, copy of the retained K/V rows (blocks × compress, then the tail
// `[compress·full, visible)`) into a compact KV, in CPU order.
// dims = (kv_dim, keep, full, visible); `compress` in buffer 6.
kernel void flash_next_gather_kv_f32(
    device const float* keys [[buffer(0)]],
    device const float* values [[buffer(1)]],
    device const uint* selected [[buffer(2)]],
    device float* gathered_keys [[buffer(3)]],
    device float* gathered_values [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& compress [[buffer(6)]],
    uint2 g [[thread_position_in_grid]]
) {
    const uint kv_dim = dims.x;
    const uint keep = dims.y;
    const uint complete = dims.z;
    const uint visible = dims.w;
    const uint picked = keep * compress;
    const uint count = picked + (visible - complete * compress);
    const uint row = g.y;
    const uint col = g.x;
    if (row >= count || col >= kv_dim) {
        return;
    }
    const uint token = row < picked
        ? selected[row / compress] * compress + row % compress
        : complete * compress + (row - picked);
    gathered_keys[row * kv_dim + col] = keys[token * kv_dim + col];
    gathered_values[row * kv_dim + col] = values[token * kv_dim + col];
}
"#;

/// Oracle-only kernels.
#[cfg(test)]
const TEST_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `dst[offset + i] = src[i]`, bit for bit (expert indices).
kernel void flash_next_copy_u32(
    device const uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < dims.x) {
        dst[dims.y + i] = src[i];
    }
}
"#;

/// Pipelines of the Flash-Next kernels.
pub(crate) struct FlashNextKernels {
    /// Empty until multi-row FAST prefill; decode and MTP steps never compile it.
    fast_prefill: Option<FastPrefillKernels>,
    pub(super) rms_norm_1p_groups: ComputePipelineState,
    pub(super) hc_silu_scale: ComputePipelineState,
    pub(super) hc_mix: ComputePipelineState,
    pub(super) hc_combine: ComputePipelineState,
    pub(super) hc_inject_partial: ComputePipelineState,
    pub(super) qmv_u8_splitk: ComputePipelineState,
    /// Row twins of the hyper-connection kernels (contiguous `[rows, ...]`).
    pub(super) rms_norm_1p_groups_rows: ComputePipelineState,
    pub(super) hc_inject_partial_rows: ComputePipelineState,
    pub(super) hc_inject_gemm_partials: ComputePipelineState,
    pub(super) hc_silu_scale_rows: ComputePipelineState,
    pub(super) qmv_u8_splitk_rows8: ComputePipelineState,
    /// HC Down shares activations across 4 output rows for 4 input rows.
    pub(super) qmv_u8_splitk_rows_ob: ComputePipelineState,
    pub(super) hc_mix_rows: ComputePipelineState,
    pub(super) hc_combine_rows: ComputePipelineState,
    /// Row twins of the QSA kernels, and the indexed split-K pass 1 that
    /// reads the selected K/V rows in place of the gathered copy.
    pub(super) norm_rope_rows: ComputePipelineState,
    pub(super) index_pool_rows: ComputePipelineState,
    pub(super) index_scores_rows: ComputePipelineState,
    /// Compiled only when tiled sparse prefill scores are requested.
    pub(super) index_scores_batch: Option<ComputePipelineState>,
    pub(super) index_topk_rows: ComputePipelineState,
    pub(super) attention_indexed: ComputePipelineState,
    /// Absent when staging is disabled; the reference pipeline stays available.
    pub(super) attention_indexed_staged: Option<ComputePipelineState>,
    pub(super) index_pool: ComputePipelineState,
    pub(super) norm_rope: ComputePipelineState,
    pub(super) index_scores: ComputePipelineState,
    pub(super) index_topk: ComputePipelineState,
    pub(super) index_topk_decode_hist: ComputePipelineState,
    pub(super) index_topk_decode_merge: ComputePipelineState,
    pub(super) index_topk_decode_count: ComputePipelineState,
    pub(super) index_topk_decode_write: ComputePipelineState,
    pub(super) gather_kv: ComputePipelineState,
    pub(super) ple_gather: ComputePipelineState,
    pub(super) ple_gate: ComputePipelineState,
    pub(super) ple_conv_add: ComputePipelineState,
    pub(super) mtp_add_streams: ComputePipelineState,
    /// Oracles: copy of u32 indices (per-layer GPU routing).
    #[cfg(test)]
    pub(super) copy_u32: ComputePipelineState,
}

impl FlashNextKernels {
    /// Sparse row prefill shares K/V only for the eight-head D=256 geometry.
    /// Exact and FAST use the same pass 1; other geometries keep the reference.
    pub(super) fn attention_indexed_rows(
        &self,
        head_dim: usize,
        gqa: usize,
    ) -> &ComputePipelineState {
        self.attention_indexed_staged
            .as_ref()
            .filter(|_| {
                head_dim == 256 && gqa == 8 && crate::runtime_flags::qwen4_qsa_stage_enabled()
            })
            .unwrap_or(&self.attention_indexed)
    }

    /// Compiles and checks FAST-only pipelines on first activation.
    /// Call only from the multi-row FAST prefill branch, before staging inputs.
    pub(crate) fn prepare_fast_prefill(&mut self, device: &Device) -> Result<()> {
        if self.fast_prefill.is_none() {
            self.fast_prefill = Some(FastPrefillKernels::new(device)?);
        }
        Ok(())
    }

    /// Accesses pipelines already prepared by the FAST prefill entry point.
    pub(crate) fn fast_prefill(&self) -> Result<&FastPrefillKernels> {
        self.fast_prefill.as_ref().ok_or_else(|| {
            crate::InferError::Config("FAST prefill pipelines were not prepared".into())
        })
    }

    /// Compiles the kernels (without fast-math: `exp` and divisions follow the oracle).
    ///
    /// # Errors
    ///
    /// Returns an error if the Metal compilation fails.
    pub(crate) fn new(device: &Device) -> Result<Self> {
        let mut pipelines = compile_kernels(
            device,
            SOURCE,
            &[
                "flash_next_rms_norm_1p_groups_f32",
                "flash_next_hc_silu_scale_f32",
                "flash_next_hc_mix_f32",
                "flash_next_hc_combine_f32",
                "flash_next_hc_inject_partial_f32",
                "flash_next_qmv_u8_gs64_splitk_f32",
                "flash_next_index_pool_f32",
                "flash_next_rms_norm_rope_f32",
                "flash_next_index_scores_f32",
                "flash_next_index_topk_f32",
                "flash_next_gather_kv_f32",
                "flash_next_ple_gather_f32",
                "flash_next_ple_gate_f32",
                "flash_next_ple_conv_add_f32",
                "flash_next_mtp_add_streams_f32",
                "flash_next_rms_norm_1p_groups_rows_f32",
                "flash_next_hc_inject_partial_rows_f32",
                "flash_next_hc_inject_gemm_partials_f32",
                "flash_next_hc_silu_scale_rows_f32",
                "flash_next_qmv_u8_gs64_splitk_rows8_f32",
                "flash_next_hc_mix_rows_f32",
                "flash_next_hc_combine_rows_f32",
                "flash_next_rms_norm_rope_rows_f32",
                "flash_next_index_pool_rows_f32",
                "flash_next_index_scores_rows_f32",
                "flash_next_index_topk_rows_f32",
                "flash_next_qmv_u8_gs64_splitk_rb4ob4_f32",
                "flash_next_index_topk_decode_hist_f32",
                "flash_next_index_topk_decode_merge_f32",
                "flash_next_index_topk_decode_count_f32",
                "flash_next_index_topk_decode_write_f32",
            ],
            false,
        )?
        .into_iter();
        let mut next = || {
            pipelines
                .next()
                .ok_or_else(|| crate::InferError::Metal("pipeline Flash-Next absent".to_string()))
        };
        let rms_norm_1p_groups = next()?;
        // The grouped norm assumes 1024 threads (32 simdgroups, `partial[32]`).
        if rms_norm_1p_groups.max_total_threads_per_threadgroup() < 1024 {
            return Err(crate::InferError::Metal(format!(
                "Flash-Next grouped norm: {} threads per threadgroup, 1024 required",
                rms_norm_1p_groups.max_total_threads_per_threadgroup()
            )));
        }
        let kernels = Self {
            fast_prefill: None,
            rms_norm_1p_groups,
            hc_silu_scale: next()?,
            hc_mix: next()?,
            hc_combine: next()?,
            hc_inject_partial: next()?,
            qmv_u8_splitk: next()?,
            index_pool: next()?,
            norm_rope: next()?,
            index_scores: next()?,
            index_topk: next()?,
            gather_kv: next()?,
            ple_gather: next()?,
            ple_gate: next()?,
            ple_conv_add: next()?,
            mtp_add_streams: next()?,
            rms_norm_1p_groups_rows: next()?,
            hc_inject_partial_rows: next()?,
            hc_inject_gemm_partials: next()?,
            hc_silu_scale_rows: next()?,
            qmv_u8_splitk_rows8: next()?,
            hc_mix_rows: next()?,
            hc_combine_rows: next()?,
            norm_rope_rows: next()?,
            index_pool_rows: next()?,
            index_scores_rows: next()?,
            index_scores_batch: if crate::runtime_flags::qwen4_qsa_batch_enabled() {
                let pipeline = compile_kernels(
                    device,
                    include_str!("qsa_scores.metal"),
                    &["flash_next_index_scores_batch_d128_f32"],
                    false,
                )?
                .pop()
                .ok_or_else(|| {
                    crate::InferError::Metal("pipeline index_scores_batch absent".into())
                })?;
                if pipeline.thread_execution_width() != 32
                    || pipeline.max_total_threads_per_threadgroup() < 256
                {
                    return Err(crate::InferError::Metal(
                        "Flash-Next batched QSA scores require 32 lanes and 256 threads".into(),
                    ));
                }
                Some(pipeline)
            } else {
                None
            },
            index_topk_rows: next()?,
            qmv_u8_splitk_rows_ob: next()?,
            index_topk_decode_hist: next()?,
            index_topk_decode_merge: next()?,
            index_topk_decode_count: next()?,
            index_topk_decode_write: next()?,
            // Fast-math like the arena's decode attention, whose bits it keeps.
            attention_indexed: compile_kernels(
                device,
                super::qsa_rows::ATTENTION_INDEXED_SOURCE,
                &["flash_next_attention_2pass_1_indexed_d256_f32"],
                true,
            )?
            .pop()
            .ok_or_else(|| {
                crate::InferError::Metal("pipeline attention_indexed absent".to_string())
            })?,
            attention_indexed_staged: if crate::runtime_flags::qwen4_qsa_stage_enabled() {
                Some(
                    compile_kernels(
                        device,
                        super::qsa_rows::ATTENTION_INDEXED_STAGED_SOURCE,
                        &["flash_next_attention_2pass_1_indexed_staged_d256_f32"],
                        true,
                    )?
                    .pop()
                    .ok_or_else(|| {
                        crate::InferError::Metal(
                            "pipeline attention_indexed_staged absent".to_string(),
                        )
                    })?,
                )
            } else {
                None
            },
            #[cfg(test)]
            copy_u32: compile_kernels(device, TEST_SOURCE, &["flash_next_copy_u32"], false)?
                .pop()
                .ok_or_else(|| crate::InferError::Metal("pipeline copy_u32 absent".to_string()))?,
        };
        // The indexer top-k assumes 1024 threads (32 simdgroups, stride 1024).
        if kernels.index_topk.max_total_threads_per_threadgroup() < 1024
            || kernels.index_topk_rows.max_total_threads_per_threadgroup() < 1024
        {
            return Err(crate::InferError::Metal(format!(
                "Flash-Next indexer top-k: {} threads per threadgroup, 1024 required",
                kernels.index_topk.max_total_threads_per_threadgroup()
            )));
        }
        // The decode scans assume 32 lanes; reject unsupported pipelines before
        // encoding rather than dispatching fewer threads and silently losing bins.
        for (name, pipeline, threads) in [
            ("B histogram", &kernels.index_topk_decode_hist, 256),
            ("B merge", &kernels.index_topk_decode_merge, 1024),
            ("B count", &kernels.index_topk_decode_count, 256),
            ("B write", &kernels.index_topk_decode_write, 1024),
        ] {
            if pipeline.thread_execution_width() != 32
                || pipeline.max_total_threads_per_threadgroup() < threads
            {
                return Err(crate::InferError::Metal(format!(
                    "Flash-Next decode top-k {name}: {} lanes, {} threads per threadgroup; 32 lanes and {threads} threads required",
                    pipeline.thread_execution_width(),
                    pipeline.max_total_threads_per_threadgroup()
                )));
            }
        }
        if let Some(pipeline) = &kernels.attention_indexed_staged {
            if pipeline.thread_execution_width() != 32
                || pipeline.max_total_threads_per_threadgroup() < 256
                || pipeline.static_threadgroup_memory_length() > 16 * 1024
            {
                return Err(crate::InferError::Metal(format!(
                    "Flash-Next staged QSA: {} lanes, {} threads, {} threadgroup bytes; requires 32 lanes, 256 threads and at most 16384 bytes",
                    pipeline.thread_execution_width(),
                    pipeline.max_total_threads_per_threadgroup(),
                    pipeline.static_threadgroup_memory_length()
                )));
            }
        }
        Ok(kernels)
    }
}
