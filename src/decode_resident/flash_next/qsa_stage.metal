#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Indexed split-K pass 1 for D=256, GQA=8. Each SIMD group stages one token
// of this split, then all eight Q heads consume the same K/V in order.
kernel void flash_next_attention_2pass_1_indexed_staged_d256_f32(
    device const float* q [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* partials [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    device const uint* selected [[buffer(7)]],
    constant uint2& sel [[buffer(8)]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BD = 32u;
    constexpr uint D = 256u;
    constexpr uint QK = D / BD;
    constexpr uint STAGE = 8u;
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint blocks = dims.w;
    const uint gqa = q_heads / kv_heads;
    const uint kv_head = tid.x;
    const uint block_idx = tid.y;
    const uint row = tid.z;
    const uint q_in_group = tidtg.y;
    // This guard is uniform across the threadgroup: no head may skip a barrier.
    if (gqa != STAGE || kv_head >= kv_heads || block_idx >= blocks) { return; }
    const uint keep = sel.x;
    const uint compress = sel.y;
    const uint visible = dims.z + row;
    const uint complete = visible / compress;
    const uint picked = keep * compress;
    const uint len = picked + (visible - complete * compress);
    const device uint* chosen = selected + row * keep;
    const uint q_head = kv_head * gqa + q_in_group;
    const uint slot = row * q_heads + q_head;
    const uint kv_dim = kv_heads * D;
    const float scale = rsqrt(float(D));

    // 8 tokens * 256 floats * 4 bytes * K/V = 16 KiB, with no second stage.
    threadgroup float staged_k[STAGE * D];
    threadgroup float staged_v[STAGE * D];

    float ql[QK];
    {
        const device float* q_ = q + slot * D + simd_lid * QK;
        for (uint j = 0u; j < QK; ++j) { ql[j] = scale * q_[j]; }
    }

    float o[QK];
    for (uint j = 0u; j < QK; ++j) { o[j] = 0.0f; }
    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint base = block_idx; base < len; base += STAGE * blocks) {
        // Stage successive members of this split, not consecutive selected
        // positions: each head still visits block_idx, block_idx + blocks, ...
        const uint count = min(STAGE, 1u + (len - 1u - base) / blocks);
        if (q_in_group < count) {
            const uint i = base + q_in_group * blocks;
            const uint token = i < picked
                ? chosen[i / compress] * compress + i % compress
                : complete * compress + (i - picked);
            const device float* k_ = keys + token * kv_dim + kv_head * D + simd_lid * QK;
            const device float* v_ = values + token * kv_dim + kv_head * D + simd_lid * QK;
            const uint dst = q_in_group * D + simd_lid * QK;
            for (uint j = 0u; j < QK; ++j) {
                staged_k[dst + j] = k_[j];
                staged_v[dst + j] = v_[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Keep the reference's lane reduction and online-softmax expressions.
        // The short final stage includes any 0-3 uncompressed tail tokens.
        for (uint t = 0u; t < count; ++t) {
            const threadgroup float* k_ = staged_k + t * D + simd_lid * QK;
            const threadgroup float* v_ = staged_v + t * D + simd_lid * QK;
            float score = 0.0f;
            for (uint j = 0u; j < QK; ++j) { score += ql[j] * k_[j]; }
            score = simd_sum(score);
            const float new_max = max(max_score, score);
            const float factor = fast::exp(max_score - new_max);
            const float exp_score = fast::exp(score - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + exp_score;
            for (uint j = 0u; j < QK; ++j) { o[j] = o[j] * factor + exp_score * v_[j]; }
        }
        // All heads must finish reading before a faster SIMD overwrites K/V.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0u) {
        sums[slot * blocks + block_idx] = sum_exp;
        maxs[slot * blocks + block_idx] = max_score;
    }
    device float* out_ = partials + (slot * blocks + block_idx) * D + simd_lid * QK;
    for (uint j = 0u; j < QK; ++j) { out_[j] = o[j]; }
}
