#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

// Keep affine_qmv_fast_aligned_u8_gs{64,128}_f32's scalar loads, contraction
// policy, lane assignment and per-512 accumulation. One SIMD group handles
// just one projection. Interleaving two accumulators or shuffling vector
// loads can change the fast-math reduction. The scalar uses the same loop
// with one result, as in affine_qmv_one_fast_u8_gs64_f32.
template <uint GS, uint NR>
inline void shared_u8_qmv(
    device const float* lhs,
    device const uint* packed,
    device const bfloat* scales,
    device const bfloat* biases,
    uint in_dim, uint out_dim, uint row_base, uint simd_lid,
    thread float* result
) {
    const uint packed_cols = in_dim / 4u;
    const uint groups = in_dim / GS;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_block = values_per_word * words_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + simd_lid * values_per_word;

    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < NR; ++row) {
            if (row_base + row >= out_dim) {
                continue;
            }
            const device uint* row_words = ws + row * packed_cols;
            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / (GS / 4u);
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                const uint base = word * values_per_word;
                accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
            }
            result[row] += accum;
        }
        ws += words_per_block;
        scale_base += values_per_block / GS;
        bias_base += values_per_block / GS;
        x += values_per_block;
    }
}

template <uint GS, bool WIDE>
kernel void shared_u8_swiglu(
    device const float* lhs [[buffer(0)]],
    device const uint* gate_packed [[buffer(1)]],
    device const bfloat* gate_scales [[buffer(2)]],
    device const bfloat* gate_biases [[buffer(3)]],
    device const uint* up_packed [[buffer(4)]],
    device const bfloat* up_scales [[buffer(5)]],
    device const bfloat* up_biases [[buffer(6)]],
    device const uint* scalar_packed [[buffer(7)]],
    device const bfloat* scalar_scales [[buffer(8)]],
    device const bfloat* scalar_biases [[buffer(9)]],
    device float* hidden [[buffer(10)]],
    device float* scalar [[buffer(11)]],
    constant uint2& dims [[buffer(12)]],
    device const float* dense_scalar [[buffer(13)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint n = dims.x;
    const uint k = dims.y;
    const device float* x = lhs + tile.x * k;
    // Give the independent dense dot the first tile so it can overlap the
    // projections. Keep dense_matmul_rhs_t_f32's stride and single reduction.
    // Both SIMD groups leave each scalar tile before the shared barrier.
    if (WIDE && tile.y == 0u) {
        if (sg == 0u) {
            float acc = 0.0f;
            for (uint i = lane; i < k; i += 32u) {
                acc += x[i] * dense_scalar[i];
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                scalar[tile.x] = acc;
            }
        }
        return;
    }

    // Widen the output grid, never K. Each projection keeps its four
    // consecutive 512-element blocks and one simd_sum per output at K=2048.
    constexpr uint NR = WIDE ? 1u : 4u;
    const uint row_base = (tile.y - uint(WIDE)) * NR;
    // Only the original grid can append a gs64 scalar tile.
    if (!WIDE && row_base == n) {
        if (sg == 0u) {
            float s[1] = {0.0f};
            shared_u8_qmv<64, 1>(x, scalar_packed, scalar_scales, scalar_biases,
                                 k, 1u, 0u, lane, s);
            const float reduced = simd_sum(s[0]);
            if (lane == 0u) {
                scalar[tile.x] = reduced;
            }
        }
        return;
    }

    float result[NR] = {0.0f};
    shared_u8_qmv<GS, NR>(x, sg == 0u ? gate_packed : up_packed,
                         sg == 0u ? gate_scales : up_scales,
                         sg == 0u ? gate_biases : up_biases,
                         k, n, row_base, lane, result);

    // Materialize the two f32 stores before swiglu_f32's expression. Each
    // consumer reads the other SIMD group's result across the barrier.
    threadgroup float projected[2][NR];
    for (uint row = 0u; row < NR; ++row) {
        const float reduced = simd_sum(result[row]);
        if (lane == 0u) {
            projected[sg][row] = reduced;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < NR) {
        const float g = projected[0][lane];
        hidden[tile.x * n + row_base + lane] = (g / (1.0f + exp(-g))) * projected[1][lane];
    }
}

#define SHARED_U8(NAME, GS, WIDE) \
    template [[host_name(#NAME)]] kernel void shared_u8_swiglu<GS, WIDE>( \
        device const float*, device const uint*, device const bfloat*, device const bfloat*, \
        device const uint*, device const bfloat*, device const bfloat*, \
        device const uint*, device const bfloat*, device const bfloat*, \
        device float*, device float*, constant uint2&, device const float*, uint, uint, uint2);
SHARED_U8(shared_u8_swiglu_gs64, 64, false)
SHARED_U8(shared_u8_swiglu_gs128, 128, false)
SHARED_U8(shared_u8_swiglu_gs64_wide, 64, true)
SHARED_U8(shared_u8_swiglu_gs128_wide, 128, true)
