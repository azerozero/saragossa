//! Affine u4/u8 gs64 Olala routed experts (load-time quantization).
//!
//! Each kernel is the exact-order kernel of `moe.metal` it mirrors
//! (`olala_expert_in`, `olala_expert_out_parts`, `olala_expert_grouped_seq`)
//! with the weight read replaced by `code·scale + bias` in f32, contraction
//! off, the same value as `OlalaAffine::dequantize`. Sums keep their order,
//! so a quantized session must match, bit for bit, the f32 kernels run on
//! the dequantized weights (oracle test in `quant_tests.rs`).

pub(super) const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Same file-scope contraction rule as `moe.metal`: products and sums stay
// separate roundings, as in the f32 kernels these mirror.
#pragma METAL fp contract(off)

// Value at `(row, col)` of an affine matrix with `cols` columns: codes packed
// LSB first per uint, bf16 scale and bias per group of 64 columns.
template <uint BITS>
inline float olala_deq(
    device const uint* packed,
    device const bfloat* scales,
    device const bfloat* biases,
    ulong row,
    uint col,
    uint cols
) {
    #pragma METAL fp contract(off)
    constexpr uint PER = 32u / BITS;
    constexpr uint MASK = (1u << BITS) - 1u;
    const uint word = packed[row * ulong(cols / PER) + col / PER];
    const uint code = (word >> ((col % PER) * BITS)) & MASK;
    const ulong g = row * ulong(cols / 64u) + col / 64u;
    return float(code) * float(scales[g]) + float(biases[g]);
}

// `olala_expert_in` (decode): `h[t, j, i] = relu²(latent_t · W_in[e_j, i])`.
template <uint BITS>
kernel void olala_expert_in_q(
    device const float* latent [[buffer(0)]],
    device const uint* w_in [[buffer(1)]],
    device const uint* ids [[buffer(2)]],
    device float* h [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    device const bfloat* scales [[buffer(5)]],
    device const bfloat* biases [[buffer(6)]],
    uint idx [[thread_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint width = dims.x;
    const uint inter = dims.y;
    if (idx >= dims.w * dims.z * inter) {
        return;
    }
    const uint t = idx / (dims.z * inter);
    const uint j = idx / inter;
    const uint i = idx % inter;
    const ulong row = ulong(ids[j]) * inter + i;
    device const float* lat = latent + ulong(t) * width;
    float acc = 0.0f;
    for (uint c = 0u; c < width; ++c) {
        acc += lat[c] * olala_deq<BITS>(w_in, scales, biases, row, c, width);
    }
    const float m = max(acc, 0.0f);
    h[idx] = m * m;
}

// `olala_expert_out_parts` (decode): one thread per `(t, j, c)`.
template <uint BITS>
kernel void olala_expert_out_parts_q(
    device const float* h [[buffer(0)]],
    device const uint* w_out [[buffer(1)]],
    device const uint* ids [[buffer(2)]],
    device float* partial [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    device const bfloat* scales [[buffer(5)]],
    device const bfloat* biases [[buffer(6)]],
    uint idx [[thread_position_in_grid]]
) {
    const uint width = dims.x;
    const uint inter = dims.y;
    if (idx >= dims.w * dims.z * width) {
        return;
    }
    const uint tj = idx / width;
    const uint c = idx % width;
    const ulong row = ulong(ids[tj]) * width + c;
    float d = 0.0f;
    for (uint i = 0u; i < inter; ++i) {
        d += h[ulong(tj) * inter + i] * olala_deq<BITS>(w_out, scales, biases, row, i, inter);
    }
    partial[idx] = d;
}

// `olala_expert_grouped_seq` (prefill): weights dequantized into the same
// threadgroup tile, then the same sums.
template <uint BITS, bool IN>
kernel void olala_expert_grouped_seq_q(
    device const float* x [[buffer(0)]],
    device const uint* w [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device const uint* slots [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    device const bfloat* scales [[buffer(6)]],
    device const bfloat* biases [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint kdim = dims.x;
    const uint ndim = dims.y;
    const uint top_k = dims.z;
    const uint e = tg.x;
    const uint n0 = tg.y * 128u;
    const uint n = n0 + tid;
    const uint b = offsets[e];
    const uint end = offsets[e + 1u];
    if (b == end) {
        return;
    }
    threadgroup float ws[128 * 33];
    threadgroup float xs[8 * 32];
    for (uint u0 = b; u0 < end; u0 += 8u) {
        const uint count = min(8u, end - u0);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k0 = 0u; k0 < kdim; k0 += 32u) {
            const uint kn = min(32u, kdim - k0);
            for (uint idx = tid; idx < 128u * 32u; idx += 128u) {
                const uint r = idx / 32u;
                const uint c = idx % 32u;
                ws[r * 33u + c] = (n0 + r < ndim && c < kn)
                    ? olala_deq<BITS>(w, scales, biases, ulong(e) * ndim + n0 + r, k0 + c, kdim)
                    : 0.0f;
            }
            for (uint idx = tid; idx < count * 32u; idx += 128u) {
                const uint sl = idx / 32u;
                const uint c = idx % 32u;
                const uint slot = slots[u0 + sl];
                const uint row = IN ? slot / top_k : slot;
                xs[sl * 32u + c] = c < kn ? x[ulong(row) * kdim + k0 + c] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < kn; ++kk) {
                const float wv = ws[tid * 33u + kk];
                for (uint sl = 0u; sl < count; ++sl) {
                    acc[sl] += xs[sl * 32u + kk] * wv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (n < ndim) {
            for (uint sl = 0u; sl < count; ++sl) {
                const uint slot = slots[u0 + sl];
                float v = acc[sl];
                if (IN) {
                    const float m = max(v, 0.0f);
                    v = m * m;
                }
                out[ulong(slot) * ndim + n] = v;
            }
        }
    }
}

#define OLALA_Q(BITS) \
template [[host_name("olala_expert_in_q" #BITS)]] kernel void olala_expert_in_q<BITS>( \
    device const float*, device const uint*, device const uint*, device float*, \
    constant uint4&, device const bfloat*, device const bfloat*, uint); \
template [[host_name("olala_expert_out_parts_q" #BITS)]] kernel void olala_expert_out_parts_q<BITS>( \
    device const float*, device const uint*, device const uint*, device float*, \
    constant uint4&, device const bfloat*, device const bfloat*, uint); \
template [[host_name("olala_expert_in_seq_q" #BITS)]] kernel void olala_expert_grouped_seq_q<BITS, true>( \
    device const float*, device const uint*, device const uint*, device const uint*, \
    device float*, constant uint4&, device const bfloat*, device const bfloat*, uint, uint2); \
template [[host_name("olala_expert_out_seq_q" #BITS)]] kernel void olala_expert_grouped_seq_q<BITS, false>( \
    device const float*, device const uint*, device const uint*, device const uint*, \
    device float*, constant uint4&, device const bfloat*, device const bfloat*, uint, uint2);

OLALA_Q(4)
OLALA_Q(8)
"#;
