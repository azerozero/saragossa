#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Injection, partial sums: `partial[s, c] = Σ_{d ∈ slice c} W[s, d]·n[d]`,
// one contiguous slice of about `width / chunks` values per threadgroup (256).
template <typename Input>
static inline void hc_inject_partial(
    Input normed, device const float* w, device float* partial, uint2 dims,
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

// Split-K qmv u8 gs64 (Down of the hyper-connections, few rows, long
// input): one simdgroup per (row, word slice), 8 rows per
// threadgroup; `partial[row, c]`. Dequantization of
// `affine_qmv_fast_aligned_u8_gs64_f32`: `float(q)·scale + bias`.
// dims = (out_dim, in_dim, packed_cols, groups), `chunks` divides `packed_cols`.
static inline void hc_down_partial(
    device const float* lhs, device const uint* packed, device const bfloat* scales,
    device const bfloat* biases, device float* partial, uint4 dims, uint chunks,
    uint simd_gid, uint lane, uint2 tile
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
