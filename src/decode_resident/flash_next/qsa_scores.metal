#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Each SIMD group owns four queries by BLOCKS pooled blocks. Keep the keys
// in registers across rows and heads, and reuse each query across columns.
// As in index_scores_block, lane l sums l, l+32, l+64, l+96 in that order.
// Each head gets its own simd_sum and ReLU before the serial head sum.
template <uint BLOCKS>
kernel void index_scores_batch_d128(
    device const float* q [[buffer(0)]],
    device const float* pooled [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // heads, d, first visible, compression
    constant uint2& shape [[buffer(4)]], // score stride, sparse rows
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint D = 128u;
    constexpr uint ROWS = 4u;
    const uint b0 = (tg.x * 8u + simd) * BLOCKS;
    const uint r0 = tg.y * ROWS;
    const uint end = min(r0 + ROWS, shape.y);
    const uint blocks = (dims.z + end - 1u) / dims.w;
    if (b0 >= blocks) { return; }

    // The final tile may have fewer than BLOCKS pooled keys. Clamp loads to
    // its last valid key and mask stores against each row's own causal end.
    float keys[BLOCKS][D / 32u];
    #pragma unroll
    for (uint b = 0u; b < BLOCKS; ++b) {
        const uint key = min(b0 + b, blocks - 1u);
        #pragma unroll
        for (uint j = 0u; j < D / 32u; ++j) {
            keys[b][j] = pooled[key * D + lane + j * 32u];
        }
    }

    for (uint row = r0; row < end; ++row) {
        float s[BLOCKS] = {};
        for (uint h = 0u; h < dims.x; ++h) {
            float acc[BLOCKS] = {};
            #pragma unroll
            for (uint j = 0u; j < D / 32u; ++j) {
                const float x = q[(row * dims.x + h) * D + lane + j * 32u];
                #pragma unroll
                for (uint b = 0u; b < BLOCKS; ++b) {
                    acc[b] += x * keys[b][j];
                }
            }
            #pragma unroll
            for (uint b = 0u; b < BLOCKS; ++b) {
                s[b] += max(simd_sum(acc[b]), 0.0f);
            }
        }
        if (lane == 0u) {
            const uint complete = (dims.z + row) / dims.w;
            #pragma unroll
            for (uint b = 0u; b < BLOCKS; ++b) {
                if (b0 + b < complete) {
                    scores[row * shape.x + b0 + b] = s[b] / sqrt(float(dims.y)) + 0.0f;
                }
            }
        }
    }
}

template [[host_name("flash_next_index_scores_batch_d128_f32")]]
kernel void index_scores_batch_d128<4u>(device const float*, device const float*, device float*,
                                       constant uint4&, constant uint2&, uint, uint, uint2);
template [[host_name("flash_next_index_scores_batch_d128_4x8_f32")]]
kernel void index_scores_batch_d128<8u>(device const float*, device const float*, device float*,
                                       constant uint4&, constant uint2&, uint, uint, uint2);
