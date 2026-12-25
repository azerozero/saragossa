//! Metal sources of the resident decode and pipeline compilation.

use super::*;

/// `scores` is a **device** buffer (leased from the pool), so `len` is unbounded.
pub(super) const ATTENTION_DECODE_KERNEL: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

kernel void attention_decode_naive_f32(
    device const float* q [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* scores [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& window_start [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint q_head [[threadgroup_position_in_grid]]
) {
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint head_dim = dims.z;
    const uint len = dims.w;
    if (q_head >= q_heads || len == 0u) {
        return;
    }

    const uint group = q_heads / kv_heads;
    const uint kv_head = q_head / group;
    const uint kv_dim = kv_heads * head_dim;
    const uint q_start = q_head * head_dim;
    const uint kv_head_start = kv_head * head_dim;
    const uint score_base = q_head * len;
    const float scale = rsqrt(float(head_dim));

    threadgroup float partial[256];

    // Phase 1: scores[r] = dot(q[head], keys[r, kv_head]) * scale
    for (uint r = window_start; r < len; ++r) {
        const uint k_start = r * kv_dim + kv_head_start;
        float dot = 0.0f;
        for (uint c = tid; c < head_dim; c += 256u) {
            dot += q[q_start + c] * keys[k_start + c];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            scores[score_base + r] = partial[0] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2: causal softmax (thread 0, serial over len, acceptable in 1b)
    if (tid == 0u) {
        float max_score = scores[score_base + window_start];
        for (uint r = window_start + 1u; r < len; ++r) {
            max_score = max(max_score, scores[score_base + r]);
        }
        float sum = 0.0f;
        for (uint r = window_start; r < len; ++r) {
            const float value = exp(scores[score_base + r] - max_score);
            scores[score_base + r] = value;
            sum += value;
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (uint r = window_start; r < len; ++r) {
            scores[score_base + r] *= inv_sum;
        }
    }
    // The probabilities written by thread 0 into `scores` (device memory)
    // are re-read by every thread: `mem_threadgroup` alone does not guarantee
    // their visibility.
    threadgroup_barrier(mem_flags::mem_device);

    // Phase 3: out[head, c] = Σ_r softmax[r] * values[r, kv_head, c]
    for (uint c = tid; c < head_dim; c += 256u) {
        float acc = 0.0f;
        for (uint r = window_start; r < len; ++r) {
            acc += scores[score_base + r] * values[r * kv_dim + kv_head_start + c];
        }
        out[q_start + c] = acc;
    }
}

kernel void attention_decode_naive_bf16(
    device const float* q [[buffer(0)]],
    device const bfloat* keys [[buffer(1)]],
    device const bfloat* values [[buffer(2)]],
    device float* scores [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& window_start [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint q_head [[threadgroup_position_in_grid]]
) {
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint head_dim = dims.z;
    const uint len = dims.w;
    if (q_head >= q_heads || len == 0u) {
        return;
    }

    const uint group = q_heads / kv_heads;
    const uint kv_head = q_head / group;
    const uint kv_dim = kv_heads * head_dim;
    const uint q_start = q_head * head_dim;
    const uint kv_head_start = kv_head * head_dim;
    const uint score_base = q_head * len;
    const float scale = rsqrt(float(head_dim));

    threadgroup float partial[256];

    for (uint r = window_start; r < len; ++r) {
        const uint k_start = r * kv_dim + kv_head_start;
        float dot = 0.0f;
        for (uint c = tid; c < head_dim; c += 256u) {
            dot += q[q_start + c] * float(keys[k_start + c]);
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            scores[score_base + r] = partial[0] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float max_score = scores[score_base + window_start];
        for (uint r = window_start + 1u; r < len; ++r) {
            max_score = max(max_score, scores[score_base + r]);
        }
        float sum = 0.0f;
        for (uint r = window_start; r < len; ++r) {
            const float value = exp(scores[score_base + r] - max_score);
            scores[score_base + r] = value;
            sum += value;
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (uint r = window_start; r < len; ++r) {
            scores[score_base + r] *= inv_sum;
        }
    }
    // Same re-read of the device probabilities as in the f32 variant.
    threadgroup_barrier(mem_flags::mem_device);

    for (uint c = tid; c < head_dim; c += 256u) {
        float acc = 0.0f;
        for (uint r = window_start; r < len; ++r) {
            acc += scores[score_base + r] * float(values[r * kv_dim + kv_head_start + c]);
        }
        out[q_start + c] = acc;
    }
}

kernel void attention_decode_flash_f32(
    device const float* q [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint q_head [[threadgroup_position_in_grid]]
) {
    constexpr uint BN = 32u;
    constexpr uint BD = 32u;
    constexpr uint MAX_PER_THREAD = 8u;

    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint head_dim = dims.z;
    const uint len = dims.w;
    if (q_head >= q_heads || len == 0u || head_dim == 0u) {
        return;
    }

    const uint elems_per_thread = (head_dim + BD - 1u) / BD;
    if (elems_per_thread > MAX_PER_THREAD) {
        return;
    }

    const uint group = q_heads / kv_heads;
    const uint kv_head = q_head / group;
    const uint kv_dim = kv_heads * head_dim;
    const uint q_start = q_head * head_dim;
    const uint kv_head_start = kv_head * head_dim;
    const float scale = rsqrt(float(head_dim));

    thread float q_lane[MAX_PER_THREAD];
    thread float o_lane[MAX_PER_THREAD];
    for (uint j = 0u; j < MAX_PER_THREAD; ++j) {
        const uint c = simd_lid * elems_per_thread + j;
        q_lane[j] = (j < elems_per_thread && c < head_dim)
            ? (q[q_start + c] * scale)
            : 0.0f;
        o_lane[j] = 0.0f;
    }

    float max_score = -INFINITY;
    float sum_exp_score = 0.0f;
    for (uint r = simd_gid; r < len; r += BN) {
        const uint k_start = r * kv_dim + kv_head_start;
        float score = 0.0f;
        for (uint j = 0u; j < elems_per_thread; ++j) {
            const uint c = simd_lid * elems_per_thread + j;
            if (c < head_dim) {
                score += q_lane[j] * keys[k_start + c];
            }
        }
        score = simd_sum(score);

        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        const uint v_start = r * kv_dim + kv_head_start;
        for (uint j = 0u; j < elems_per_thread; ++j) {
            const uint c = simd_lid * elems_per_thread + j;
            if (c < head_dim) {
                o_lane[j] = o_lane[j] * factor + exp_score * values[v_start + c];
            }
        }
    }

    threadgroup float max_scores[BN];
    threadgroup float sum_exp_scores[BN];
    threadgroup float outputs[BN * BD];
    if (simd_lid == 0u) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float partial_max = max_scores[simd_lid];
    const float global_max = simd_max(partial_max);
    const float partial_factor = fast::exp(partial_max - global_max);
    const float global_sum = simd_sum(sum_exp_scores[simd_lid] * partial_factor);

    for (uint j = 0u; j < elems_per_thread; ++j) {
        outputs[simd_lid * BD + simd_gid] = o_lane[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float reduced = simd_sum(outputs[simd_gid * BD + simd_lid] * partial_factor);
        reduced = (global_sum == 0.0f) ? reduced : (reduced / global_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lid == 0u) {
            const uint c = simd_gid * elems_per_thread + j;
            if (c < head_dim) {
                out[q_start + c] = reduced;
            }
        }
    }
}

kernel void attention_decode_flash_bf16(
    device const float* q [[buffer(0)]],
    device const bfloat* keys [[buffer(1)]],
    device const bfloat* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint q_head [[threadgroup_position_in_grid]]
) {
    constexpr uint BN = 32u;
    constexpr uint BD = 32u;
    constexpr uint MAX_PER_THREAD = 8u;

    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint head_dim = dims.z;
    const uint len = dims.w;
    if (q_head >= q_heads || len == 0u || head_dim == 0u) {
        return;
    }

    const uint elems_per_thread = (head_dim + BD - 1u) / BD;
    if (elems_per_thread > MAX_PER_THREAD) {
        return;
    }

    const uint group = q_heads / kv_heads;
    const uint kv_head = q_head / group;
    const uint kv_dim = kv_heads * head_dim;
    const uint q_start = q_head * head_dim;
    const uint kv_head_start = kv_head * head_dim;
    const float scale = rsqrt(float(head_dim));

    thread float q_lane[MAX_PER_THREAD];
    thread float o_lane[MAX_PER_THREAD];
    for (uint j = 0u; j < MAX_PER_THREAD; ++j) {
        const uint c = simd_lid * elems_per_thread + j;
        q_lane[j] = (j < elems_per_thread && c < head_dim)
            ? (q[q_start + c] * scale)
            : 0.0f;
        o_lane[j] = 0.0f;
    }

    float max_score = -INFINITY;
    float sum_exp_score = 0.0f;
    for (uint r = simd_gid; r < len; r += BN) {
        const uint k_start = r * kv_dim + kv_head_start;
        float score = 0.0f;
        for (uint j = 0u; j < elems_per_thread; ++j) {
            const uint c = simd_lid * elems_per_thread + j;
            if (c < head_dim) {
                score += q_lane[j] * float(keys[k_start + c]);
            }
        }
        score = simd_sum(score);

        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        const uint v_start = r * kv_dim + kv_head_start;
        for (uint j = 0u; j < elems_per_thread; ++j) {
            const uint c = simd_lid * elems_per_thread + j;
            if (c < head_dim) {
                o_lane[j] = o_lane[j] * factor + exp_score * float(values[v_start + c]);
            }
        }
    }

    threadgroup float max_scores[BN];
    threadgroup float sum_exp_scores[BN];
    threadgroup float outputs[BN * BD];
    if (simd_lid == 0u) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float partial_max = max_scores[simd_lid];
    const float global_max = simd_max(partial_max);
    const float partial_factor = fast::exp(partial_max - global_max);
    const float global_sum = simd_sum(sum_exp_scores[simd_lid] * partial_factor);

    for (uint j = 0u; j < elems_per_thread; ++j) {
        outputs[simd_lid * BD + simd_gid] = o_lane[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float reduced = simd_sum(outputs[simd_gid * BD + simd_lid] * partial_factor);
        reduced = (global_sum == 0.0f) ? reduced : (reduced / global_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lid == 0u) {
            const uint c = simd_gid * elems_per_thread + j;
            if (c < head_dim) {
                out[q_start + c] = reduced;
            }
        }
    }
}

kernel void attention_decode_flash_d256_f32(
    device const float* q [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint q_head [[threadgroup_position_in_grid]]
) {
    constexpr uint BN = 32u;
    constexpr uint BD = 32u;
    constexpr uint HEAD_DIM = 256u;
    constexpr uint ELEMS_PER_THREAD = HEAD_DIM / BD;

    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint len = dims.w;
    if (q_head >= q_heads || len == 0u) {
        return;
    }

    const uint group = q_heads / kv_heads;
    const uint kv_head = q_head / group;
    const uint kv_dim = kv_heads * HEAD_DIM;
    const uint q_start = q_head * HEAD_DIM;
    const uint kv_head_start = kv_head * HEAD_DIM;
    const float scale = rsqrt(float(HEAD_DIM));

    thread float q_lane[ELEMS_PER_THREAD];
    thread float o_lane[ELEMS_PER_THREAD];
    for (uint j = 0u; j < ELEMS_PER_THREAD; ++j) {
        const uint c = simd_lid * ELEMS_PER_THREAD + j;
        q_lane[j] = q[q_start + c] * scale;
        o_lane[j] = 0.0f;
    }

    float max_score = -INFINITY;
    float sum_exp_score = 0.0f;
    for (uint r = simd_gid; r < len; r += BN) {
        const uint k_start = r * kv_dim + kv_head_start;
        float score = 0.0f;
        for (uint j = 0u; j < ELEMS_PER_THREAD; ++j) {
            const uint c = simd_lid * ELEMS_PER_THREAD + j;
            score += q_lane[j] * keys[k_start + c];
        }
        score = simd_sum(score);

        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        const uint v_start = r * kv_dim + kv_head_start;
        for (uint j = 0u; j < ELEMS_PER_THREAD; ++j) {
            const uint c = simd_lid * ELEMS_PER_THREAD + j;
            o_lane[j] = o_lane[j] * factor + exp_score * values[v_start + c];
        }
    }

    threadgroup float max_scores[BN];
    threadgroup float sum_exp_scores[BN];
    threadgroup float outputs[BN * BD];
    if (simd_lid == 0u) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float partial_max = max_scores[simd_lid];
    const float global_max = simd_max(partial_max);
    const float partial_factor = fast::exp(partial_max - global_max);
    const float global_sum = simd_sum(sum_exp_scores[simd_lid] * partial_factor);

    for (uint j = 0u; j < ELEMS_PER_THREAD; ++j) {
        outputs[simd_lid * BD + simd_gid] = o_lane[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float reduced = simd_sum(outputs[simd_gid * BD + simd_lid] * partial_factor);
        reduced = (global_sum == 0.0f) ? reduced : (reduced / global_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lid == 0u) {
            out[q_start + simd_gid * ELEMS_PER_THREAD + j] = reduced;
        }
    }
}

kernel void attention_decode_flash_d256_bf16(
    device const float* q [[buffer(0)]],
    device const bfloat* keys [[buffer(1)]],
    device const bfloat* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint q_head [[threadgroup_position_in_grid]]
) {
    constexpr uint BN = 32u;
    constexpr uint BD = 32u;
    constexpr uint HEAD_DIM = 256u;
    constexpr uint ELEMS_PER_THREAD = HEAD_DIM / BD;

    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint len = dims.w;
    if (q_head >= q_heads || len == 0u) {
        return;
    }

    const uint group = q_heads / kv_heads;
    const uint kv_head = q_head / group;
    const uint kv_dim = kv_heads * HEAD_DIM;
    const uint q_start = q_head * HEAD_DIM;
    const uint kv_head_start = kv_head * HEAD_DIM;
    const float scale = rsqrt(float(HEAD_DIM));

    thread float q_lane[ELEMS_PER_THREAD];
    thread float o_lane[ELEMS_PER_THREAD];
    for (uint j = 0u; j < ELEMS_PER_THREAD; ++j) {
        const uint c = simd_lid * ELEMS_PER_THREAD + j;
        q_lane[j] = q[q_start + c] * scale;
        o_lane[j] = 0.0f;
    }

    float max_score = -INFINITY;
    float sum_exp_score = 0.0f;
    for (uint r = simd_gid; r < len; r += BN) {
        const uint k_start = r * kv_dim + kv_head_start;
        float score = 0.0f;
        for (uint j = 0u; j < ELEMS_PER_THREAD; ++j) {
            const uint c = simd_lid * ELEMS_PER_THREAD + j;
            score += q_lane[j] * float(keys[k_start + c]);
        }
        score = simd_sum(score);

        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        const uint v_start = r * kv_dim + kv_head_start;
        for (uint j = 0u; j < ELEMS_PER_THREAD; ++j) {
            const uint c = simd_lid * ELEMS_PER_THREAD + j;
            o_lane[j] = o_lane[j] * factor + exp_score * float(values[v_start + c]);
        }
    }

    threadgroup float max_scores[BN];
    threadgroup float sum_exp_scores[BN];
    threadgroup float outputs[BN * BD];
    if (simd_lid == 0u) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float partial_max = max_scores[simd_lid];
    const float global_max = simd_max(partial_max);
    const float partial_factor = fast::exp(partial_max - global_max);
    const float global_sum = simd_sum(sum_exp_scores[simd_lid] * partial_factor);

    for (uint j = 0u; j < ELEMS_PER_THREAD; ++j) {
        outputs[simd_lid * BD + simd_gid] = o_lane[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float reduced = simd_sum(outputs[simd_gid * BD + simd_lid] * partial_factor);
        reduced = (global_sum == 0.0f) ? reduced : (reduced / global_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lid == 0u) {
            out[q_start + simd_gid * ELEMS_PER_THREAD + j] = reduced;
        }
    }
}

// 2-pass split-K SDPA decode (head_dim 128/256), aligned with mlx's `sdpa_vector_2pass`:
// pass 1 = one threadgroup per (kv_head, block) with gqa_factor
// simdgroups (one q_head each), so the GQA group's redundant KV reads
// hit the threadgroup's L1 (NOT DRAM), and the length is split into
// `blocks` (parallelism + L1 tiles). Pass 2 = online-softmax reduction of the
// partial `blocks` per q_head. Targeted gain: a single KV read (about 8x less
// DRAM traffic than single-pass, where each q_head is a distinct threadgroup).
kernel void attention_decode_2pass_1_d128_f32(
    device const float* q [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* partials [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BD = 32u;
    constexpr uint D = 128u;
    constexpr uint QK = D / BD; // 4 elements/lane
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint len = dims.z;
    const uint blocks = dims.w;
    const uint gqa = q_heads / kv_heads;
    const uint kv_head = tid.x;
    const uint block_idx = tid.y;
    const uint q_in_group = tidtg.y; // simdgroup = one q_head of the GQA group
    const uint q_head = kv_head * gqa + q_in_group;
    if (q_head >= q_heads || block_idx >= blocks) { return; }
    const uint kv_dim = kv_heads * D;
    const float scale = rsqrt(float(D));

    float ql[QK];
    {
        const device float* q_ = q + q_head * D + simd_lid * QK;
        for (uint j = 0u; j < QK; ++j) { ql[j] = scale * q_[j]; }
    }
    const device float* k_ = keys + block_idx * kv_dim + kv_head * D + simd_lid * QK;
    const device float* v_ = values + block_idx * kv_dim + kv_head * D + simd_lid * QK;

    float o[QK];
    for (uint j = 0u; j < QK; ++j) { o[j] = 0.0f; }
    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint i = block_idx; i < len; i += blocks) {
        float score = 0.0f;
        for (uint j = 0u; j < QK; ++j) { score += ql[j] * k_[j]; }
        score = simd_sum(score);
        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_score;
        for (uint j = 0u; j < QK; ++j) { o[j] = o[j] * factor + exp_score * v_[j]; }
        k_ += blocks * kv_dim;
        v_ += blocks * kv_dim;
    }

    if (simd_lid == 0u) {
        sums[q_head * blocks + block_idx] = sum_exp;
        maxs[q_head * blocks + block_idx] = max_score;
    }
    device float* out_ = partials + (q_head * blocks + block_idx) * D + simd_lid * QK;
    for (uint j = 0u; j < QK; ++j) { out_[j] = o[j]; }
}

kernel void attention_decode_2pass_1_d128_bf16(
    device const float* q [[buffer(0)]],
    device const bfloat* keys [[buffer(1)]],
    device const bfloat* values [[buffer(2)]],
    device float* partials [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BD = 32u;
    constexpr uint D = 128u;
    constexpr uint QK = D / BD; // 4 elements/lane
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint len = dims.z;
    const uint blocks = dims.w;
    const uint gqa = q_heads / kv_heads;
    const uint kv_head = tid.x;
    const uint block_idx = tid.y;
    const uint q_in_group = tidtg.y; // simdgroup = one q_head of the GQA group
    const uint q_head = kv_head * gqa + q_in_group;
    if (q_head >= q_heads || block_idx >= blocks) { return; }
    const uint kv_dim = kv_heads * D;
    const float scale = rsqrt(float(D));

    float ql[QK];
    {
        const device float* q_ = q + q_head * D + simd_lid * QK;
        for (uint j = 0u; j < QK; ++j) { ql[j] = scale * q_[j]; }
    }
    const device bfloat* k_ = keys + block_idx * kv_dim + kv_head * D + simd_lid * QK;
    const device bfloat* v_ = values + block_idx * kv_dim + kv_head * D + simd_lid * QK;

    float o[QK];
    for (uint j = 0u; j < QK; ++j) { o[j] = 0.0f; }
    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint i = block_idx; i < len; i += blocks) {
        float score = 0.0f;
        for (uint j = 0u; j < QK; ++j) { score += ql[j] * float(k_[j]); }
        score = simd_sum(score);
        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_score;
        for (uint j = 0u; j < QK; ++j) { o[j] = o[j] * factor + exp_score * float(v_[j]); }
        k_ += blocks * kv_dim;
        v_ += blocks * kv_dim;
    }

    if (simd_lid == 0u) {
        sums[q_head * blocks + block_idx] = sum_exp;
        maxs[q_head * blocks + block_idx] = max_score;
    }
    device float* out_ = partials + (q_head * blocks + block_idx) * D + simd_lid * QK;
    for (uint j = 0u; j < QK; ++j) { out_[j] = o[j]; }
}

kernel void attention_decode_2pass_1_d256_f32(
    device const float* q [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* partials [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BD = 32u;
    constexpr uint D = 256u;
    constexpr uint QK = D / BD; // 8 elements/lane
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint len = dims.z;
    const uint blocks = dims.w;
    const uint gqa = q_heads / kv_heads;
    const uint kv_head = tid.x;
    const uint block_idx = tid.y;
    const uint q_in_group = tidtg.y; // simdgroup = one q_head of the GQA group
    const uint q_head = kv_head * gqa + q_in_group;
    if (q_head >= q_heads || block_idx >= blocks) { return; }
    const uint kv_dim = kv_heads * D;
    const float scale = rsqrt(float(D));

    float ql[QK];
    {
        const device float* q_ = q + q_head * D + simd_lid * QK;
        for (uint j = 0u; j < QK; ++j) { ql[j] = scale * q_[j]; }
    }
    const device float* k_ = keys + block_idx * kv_dim + kv_head * D + simd_lid * QK;
    const device float* v_ = values + block_idx * kv_dim + kv_head * D + simd_lid * QK;

    float o[QK];
    for (uint j = 0u; j < QK; ++j) { o[j] = 0.0f; }
    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint i = block_idx; i < len; i += blocks) {
        float score = 0.0f;
        for (uint j = 0u; j < QK; ++j) { score += ql[j] * k_[j]; }
        score = simd_sum(score);
        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_score;
        for (uint j = 0u; j < QK; ++j) { o[j] = o[j] * factor + exp_score * v_[j]; }
        k_ += blocks * kv_dim;
        v_ += blocks * kv_dim;
    }

    if (simd_lid == 0u) {
        sums[q_head * blocks + block_idx] = sum_exp;
        maxs[q_head * blocks + block_idx] = max_score;
    }
    device float* out_ = partials + (q_head * blocks + block_idx) * D + simd_lid * QK;
    for (uint j = 0u; j < QK; ++j) { out_[j] = o[j]; }
}

kernel void attention_decode_2pass_1_d256_bf16(
    device const float* q [[buffer(0)]],
    device const bfloat* keys [[buffer(1)]],
    device const bfloat* values [[buffer(2)]],
    device float* partials [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BD = 32u;
    constexpr uint D = 256u;
    constexpr uint QK = D / BD; // 8 elements/lane
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint len = dims.z;
    const uint blocks = dims.w;
    const uint gqa = q_heads / kv_heads;
    const uint kv_head = tid.x;
    const uint block_idx = tid.y;
    const uint q_in_group = tidtg.y; // simdgroup = one q_head of the GQA group
    const uint q_head = kv_head * gqa + q_in_group;
    if (q_head >= q_heads || block_idx >= blocks) { return; }
    const uint kv_dim = kv_heads * D;
    const float scale = rsqrt(float(D));

    float ql[QK];
    {
        const device float* q_ = q + q_head * D + simd_lid * QK;
        for (uint j = 0u; j < QK; ++j) { ql[j] = scale * q_[j]; }
    }
    const device bfloat* k_ = keys + block_idx * kv_dim + kv_head * D + simd_lid * QK;
    const device bfloat* v_ = values + block_idx * kv_dim + kv_head * D + simd_lid * QK;

    float o[QK];
    for (uint j = 0u; j < QK; ++j) { o[j] = 0.0f; }
    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint i = block_idx; i < len; i += blocks) {
        float score = 0.0f;
        for (uint j = 0u; j < QK; ++j) { score += ql[j] * float(k_[j]); }
        score = simd_sum(score);
        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_score;
        for (uint j = 0u; j < QK; ++j) { o[j] = o[j] * factor + exp_score * float(v_[j]); }
        k_ += blocks * kv_dim;
        v_ += blocks * kv_dim;
    }

    if (simd_lid == 0u) {
        sums[q_head * blocks + block_idx] = sum_exp;
        maxs[q_head * blocks + block_idx] = max_score;
    }
    device float* out_ = partials + (q_head * blocks + block_idx) * D + simd_lid * QK;
    for (uint j = 0u; j < QK; ++j) { out_[j] = o[j]; }
}

kernel void attention_decode_2pass_2_d256_f32(
    device const float* partials [[buffer(0)]],
    device const float* sums [[buffer(1)]],
    device const float* maxs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& blocks [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 32u;
    constexpr uint BD = 32u;
    constexpr uint D = 256u;
    constexpr uint EPT = D / BD; // 8
    const uint head_idx = tid.x;

    const device float* part = partials + head_idx * blocks * D + simd_gid * D + simd_lid * EPT;
    const device float* sm = sums + head_idx * blocks;
    const device float* mx = maxs + head_idx * blocks;
    device float* out_ = out + head_idx * D + simd_gid * EPT;

    float o[EPT];
    for (uint i = 0u; i < EPT; ++i) { o[i] = 0.0f; }
    threadgroup float outputs[BN * BD];

    float max_score = -INFINITY;
    for (uint b = 0u; b < blocks / BN; ++b) {
        max_score = max(max_score, mx[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    float sum_exp = 0.0f;
    for (uint b = 0u; b < blocks / BN; ++b) {
        const float factor = fast::exp(mx[simd_lid + BN * b] - max_score);
        sum_exp += factor * sm[simd_lid + BN * b];
    }
    sum_exp = simd_sum(sum_exp);

    const device float* mx_b = mx;
    const device float* part_b = part;
    for (uint b = 0u; b < blocks / BN; ++b) {
        const float factor = fast::exp(mx_b[simd_gid] - max_score);
        for (uint i = 0u; i < EPT; ++i) { o[i] += factor * part_b[i]; }
        mx_b += BN;
        part_b += BN * D;
    }

    for (uint i = 0u; i < EPT; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float reduced = simd_sum(outputs[simd_gid * BD + simd_lid]);
        reduced = (sum_exp == 0.0f) ? reduced : (reduced / sum_exp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lid == 0u) {
            out_[i] = reduced;
        }
    }
}

kernel void attention_decode_2pass_2_d128_f32(
    device const float* partials [[buffer(0)]],
    device const float* sums [[buffer(1)]],
    device const float* maxs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& blocks [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 32u;
    constexpr uint BD = 32u;
    constexpr uint D = 128u;
    constexpr uint EPT = D / BD; // 4
    const uint head_idx = tid.x;

    const device float* part = partials + head_idx * blocks * D + simd_gid * D + simd_lid * EPT;
    const device float* sm = sums + head_idx * blocks;
    const device float* mx = maxs + head_idx * blocks;
    device float* out_ = out + head_idx * D + simd_gid * EPT;

    float o[EPT];
    for (uint i = 0u; i < EPT; ++i) { o[i] = 0.0f; }
    threadgroup float outputs[BN * BD];

    float max_score = -INFINITY;
    for (uint b = 0u; b < blocks / BN; ++b) {
        max_score = max(max_score, mx[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    float sum_exp = 0.0f;
    for (uint b = 0u; b < blocks / BN; ++b) {
        const float factor = fast::exp(mx[simd_lid + BN * b] - max_score);
        sum_exp += factor * sm[simd_lid + BN * b];
    }
    sum_exp = simd_sum(sum_exp);

    const device float* mx_b = mx;
    const device float* part_b = part;
    for (uint b = 0u; b < blocks / BN; ++b) {
        const float factor = fast::exp(mx_b[simd_gid] - max_score);
        for (uint i = 0u; i < EPT; ++i) { o[i] += factor * part_b[i]; }
        mx_b += BN;
        part_b += BN * D;
    }

    for (uint i = 0u; i < EPT; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float reduced = simd_sum(outputs[simd_gid * BD + simd_lid]);
        reduced = (sum_exp == 0.0f) ? reduced : (reduced / sum_exp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lid == 0u) {
            out_[i] = reduced;
        }
    }
}
"#;

/// Decode attention with **learned sinks** (flint, `softmax_offset`): one logit
/// per head, counted in the max and added ONCE to the denominator, with no value.
///
/// Separate source from [`ATTENTION_DECODE_KERNEL`], compiled on first use:
/// the sink-free kernels (Qwen, Gemma) stay textually unchanged, hence
/// bit-identical. In 2-pass mode the sink only enters in pass 2 (final
/// reduction), never per split-K partition: adding it to each block would
/// count it `blocks` times. Rescaling the numerator when the sink raises the
/// maximum goes through the existing `exp(block_max - max)` factor.
pub(super) const ATTENTION_SINK_KERNELS: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

template <typename T>
inline void attention_decode_naive_sink(
    device const float* q,
    device const T* keys,
    device const T* values,
    device float* scores,
    device float* out,
    constant uint4& dims,
    uint window_start,
    device const float* sinks,
    threadgroup float* partial,
    uint tid,
    uint q_head
) {
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint head_dim = dims.z;
    const uint len = dims.w;
    if (q_head >= q_heads || len == 0u) {
        return;
    }

    const uint group = q_heads / kv_heads;
    const uint kv_head = q_head / group;
    const uint kv_dim = kv_heads * head_dim;
    const uint q_start = q_head * head_dim;
    const uint kv_head_start = kv_head * head_dim;
    const uint score_base = q_head * len;
    const float scale = rsqrt(float(head_dim));

    for (uint r = window_start; r < len; ++r) {
        const uint k_start = r * kv_dim + kv_head_start;
        float dot = 0.0f;
        for (uint c = tid; c < head_dim; c += 256u) {
            dot += q[q_start + c] * float(keys[k_start + c]);
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            scores[score_base + r] = partial[0] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float sink = sinks[q_head];
        float max_score = sink;
        for (uint r = window_start; r < len; ++r) {
            max_score = max(max_score, scores[score_base + r]);
        }
        float sum = exp(sink - max_score);
        for (uint r = window_start; r < len; ++r) {
            const float value = exp(scores[score_base + r] - max_score);
            scores[score_base + r] = value;
            sum += value;
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (uint r = window_start; r < len; ++r) {
            scores[score_base + r] *= inv_sum;
        }
    }
    // The probabilities written by thread 0 live in `device` memory:
    // only a `mem_device` barrier makes them visible to the other threads.
    threadgroup_barrier(mem_flags::mem_device);

    for (uint c = tid; c < head_dim; c += 256u) {
        float acc = 0.0f;
        for (uint r = window_start; r < len; ++r) {
            acc += scores[score_base + r] * float(values[r * kv_dim + kv_head_start + c]);
        }
        out[q_start + c] = acc;
    }
}

kernel void attention_decode_naive_sink_f32(
    device const float* q [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* scores [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& window_start [[buffer(6)]],
    device const float* sinks [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint q_head [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[256];
    attention_decode_naive_sink<float>(
        q, keys, values, scores, out, dims, window_start, sinks, partial, tid, q_head);
}

kernel void attention_decode_naive_sink_bf16(
    device const float* q [[buffer(0)]],
    device const bfloat* keys [[buffer(1)]],
    device const bfloat* values [[buffer(2)]],
    device float* scores [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& window_start [[buffer(6)]],
    device const float* sinks [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint q_head [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[256];
    attention_decode_naive_sink<bfloat>(
        q, keys, values, scores, out, dims, window_start, sinks, partial, tid, q_head);
}

// Pass 2 of the d128 2-pass with sink: identical to
// `attention_decode_2pass_2_d128_f32`, plus `max(block_max, sink)` and
// `exp(sink - max)` added once to the reduced sum.
kernel void attention_decode_2pass_2_d128_sink_f32(
    device const float* partials [[buffer(0)]],
    device const float* sums [[buffer(1)]],
    device const float* maxs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& blocks [[buffer(4)]],
    device const float* sinks [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 32u;
    constexpr uint BD = 32u;
    constexpr uint D = 128u;
    constexpr uint EPT = D / BD; // 4
    const uint head_idx = tid.x;

    const device float* part = partials + head_idx * blocks * D + simd_gid * D + simd_lid * EPT;
    const device float* sm = sums + head_idx * blocks;
    const device float* mx = maxs + head_idx * blocks;
    device float* out_ = out + head_idx * D + simd_gid * EPT;

    float o[EPT];
    for (uint i = 0u; i < EPT; ++i) { o[i] = 0.0f; }
    threadgroup float outputs[BN * BD];

    const float sink = sinks[head_idx];
    float max_score = -INFINITY;
    for (uint b = 0u; b < blocks / BN; ++b) {
        max_score = max(max_score, mx[simd_lid + BN * b]);
    }
    max_score = max(simd_max(max_score), sink);

    float sum_exp = 0.0f;
    for (uint b = 0u; b < blocks / BN; ++b) {
        const float factor = fast::exp(mx[simd_lid + BN * b] - max_score);
        sum_exp += factor * sm[simd_lid + BN * b];
    }
    sum_exp = simd_sum(sum_exp) + fast::exp(sink - max_score);

    const device float* mx_b = mx;
    const device float* part_b = part;
    for (uint b = 0u; b < blocks / BN; ++b) {
        const float factor = fast::exp(mx_b[simd_gid] - max_score);
        for (uint i = 0u; i < EPT; ++i) { o[i] += factor * part_b[i]; }
        mx_b += BN;
        part_b += BN * D;
    }

    for (uint i = 0u; i < EPT; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float reduced = simd_sum(outputs[simd_gid * BD + simd_lid]);
        reduced = (sum_exp == 0.0f) ? reduced : (reduced / sum_exp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lid == 0u) {
            out_[i] = reduced;
        }
    }
}
"#;

/// Full-attn output gate kernels (model `attn_output_gate=true`).
///
/// `split_q_gate_f32` deinterleaves the q_proj projection `[2*q_dim]` (per-head
/// layout `[q_head | gate_head]`, `start = head·2·head_dim`) into `q [q_dim]` and
/// `gate [q_dim]` RESIDENT on the GPU, reproducing `split_attention_gate`
/// (decoder.rs) without a CPU readback. `attn_gate_f32` applies `out = ctx · σ(gate)`
/// (the output gate, after attention, outside any readback).
pub(super) const GATE_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void split_q_gate_f32(
    device const float* proj [[buffer(0)]],
    device float* q [[buffer(1)]],
    device float* gate [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint num_heads = dims.x;
    const uint head_dim = dims.y;
    const uint q_dim = num_heads * head_dim;
    if (gid >= q_dim) { return; }
    const uint head = gid / head_dim;
    const uint col = gid % head_dim;
    const uint base = head * 2u * head_dim;
    q[gid] = proj[base + col];
    gate[gid] = proj[base + head_dim + col];
}

kernel void attn_gate_f32(
    device const float* ctx [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) { return; }
    const float g = 1.0f / (1.0f + exp(-gate[gid]));
    out[gid] = ctx[gid] * g;
}
"#;

/// Kernels of the resident decode full-attn path: RoPE+norm at one POSITION
/// (single-query) and copy at an OFFSET (device-side KV append).
///
/// `rms_norm_rope_heads_decode_f32`: per-head rms_norm + RoPE at position
/// `dims.w` (NOT the row index like the prefill kernel, which would rotate at 0).
/// Reproduces `rms_norm_rope_heads_at` (decoder.rs) for the current token.
/// `copy_at_f32`: `out[i] = in[i]`; binding `out` at an offset writes the
/// `KV[position]` row device-side (append, read-after-write hazard proven in R3).
/// `copy_at_f32_to_bf16` applies the same append into a compact bf16 KV;
/// `rms_norm_rope_append_kv_{f32,bf16}` fuse the K rotation and the K/V
/// append (one dispatch instead of three), with the same bits;
/// `copy_at_bf16` and `copy_at_bf16_to_f32` seed the arena from a K/V stored
/// in bf16 by prefill (exact copy, exact widening).
pub(super) const ROPE_DECODE_COPY_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Body shared by the rotation alone and the rotation fused with the append:
// same instructions, hence same bits (the `T(value)` conversion to bfloat
// is that of `copy_at_f32_to_bf16`).
template <typename T>
inline void rms_norm_rope_head(
    device const float* input,
    device const float* weight,
    device T* out,
    uint4 dims,
    float4 params,
    device const float* inv_freq,
    uint tid,
    uint head,
    threadgroup float* partial
) {
    const uint head_dim = dims.y;
    const uint rope_dims = dims.z;
    const uint position = dims.w;
    const float eps = params.x;

    const uint start = head * head_dim;
    // Non-zero `params.z`: head without QK-norm (Llama, Mistral), rotation only,
    // x × 1 × 1 exact; `weight` is then a bound but never used buffer.
    // Flag uniform across the threadgroup: the reduction and its barriers are
    // skipped as a block, the arithmetic order of the normed branch is unchanged.
    const bool rope_only = params.z != 0.0f;
    float inv_rms = 1.0f;
    if (!rope_only) {
        float sumsq = 0.0f;
        for (uint col = tid; col < head_dim; col += 256u) {
            const float value = input[start + col];
            sumsq += value * value;
        }
        partial[tid] = sumsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) { partial[tid] += partial[tid + stride]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        inv_rms = rsqrt((partial[0] / float(head_dim)) + eps);
    }
    const uint pairs = rope_dims / 2u;
    // Gemma proportional separates partners across the whole head;
    // partial Qwen keeps the rotary half-slice.
    const uint pair_offset = uint(params.y);
    for (uint col = tid; col < head_dim; col += 256u) {
        float value = input[start + col] * inv_rms * (rope_only ? 1.0f : weight[col]);
        if (col < pairs || (col >= pair_offset && col < pair_offset + pairs)) {
            // The host frequencies share the f32 roundings of the CPU reference.
            const uint pair = (col < pair_offset) ? col : (col - pair_offset);
            const float angle = float(position) * inv_freq[pair];
            const float c = precise::cos(angle);
            const float s = precise::sin(angle);
            const float first = input[start + pair] * inv_rms * (rope_only ? 1.0f : weight[pair]);
            const float second = input[start + pair + pair_offset] * inv_rms * (rope_only ? 1.0f : weight[pair + pair_offset]);
            // Fast-math may contract first*c - second*s into an FMA;
            // this gap is accepted under the 1e-5 CPU gate.
            value = (col < pair_offset) ? (first * c - second * s) : (first * s + second * c);
        }
        out[start + col] = T(value);
    }
}

kernel void rms_norm_rope_heads_decode_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant float4& params [[buffer(4)]],
    device const float* inv_freq [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    if (head >= dims.x) { return; }
    threadgroup float partial[256];
    rms_norm_rope_head(input, weight, out, dims, params, inv_freq, tid, head, partial);
}

// K/V append of the current token in one dispatch: normed and rotated K written
// directly into `keys` (bound at the row offset), V copied into `values`.
template <typename T>
inline void rope_append_kv(
    device const float* k_in,
    device const float* weight,
    device T* keys,
    uint4 dims,
    float4 params,
    device const float* inv_freq,
    device const float* v_in,
    device T* values,
    uint tid,
    uint head,
    threadgroup float* partial
) {
    rms_norm_rope_head(k_in, weight, keys, dims, params, inv_freq, tid, head, partial);
    const uint start = head * dims.y;
    for (uint col = tid; col < dims.y; col += 256u) {
        values[start + col] = T(v_in[start + col]);
    }
}

kernel void rms_norm_rope_append_kv_f32(
    device const float* k_in [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* keys [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant float4& params [[buffer(4)]],
    device const float* inv_freq [[buffer(5)]],
    device const float* v_in [[buffer(6)]],
    device float* values [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    if (head >= dims.x) { return; }
    threadgroup float partial[256];
    rope_append_kv(k_in, weight, keys, dims, params, inv_freq, v_in, values, tid, head, partial);
}

kernel void rms_norm_rope_append_kv_bf16(
    device const float* k_in [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device bfloat* keys [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant float4& params [[buffer(4)]],
    device const float* inv_freq [[buffer(5)]],
    device const float* v_in [[buffer(6)]],
    device bfloat* values [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    if (head >= dims.x) { return; }
    threadgroup float partial[256];
    rope_append_kv(k_in, weight, keys, dims, params, inv_freq, v_in, values, tid, head, partial);
}

// Q and K of the token in one dispatch: the first `q_heads` threadgroups normalize
// and rotate Q (like `rms_norm_rope_heads_decode_f32`), the others do
// the K/V append of `rope_append_kv`. Same per-head computations as the two paths.
template <typename T>
inline void rope_qk_append_kv(
    device const float* q_in,
    device const float* q_weight,
    device float* q_out,
    device const float* k_in,
    device const float* k_weight,
    device T* keys,
    uint4 dims,
    float4 params,
    device const float* inv_freq,
    device const float* v_in,
    device T* values,
    uint q_heads,
    uint tid,
    uint head,
    threadgroup float* partial
) {
    if (head < q_heads) {
        rms_norm_rope_head(q_in, q_weight, q_out, dims, params, inv_freq, tid, head, partial);
    } else if (head - q_heads < dims.x) {
        rope_append_kv(k_in, k_weight, keys, dims, params, inv_freq, v_in, values, tid, head - q_heads, partial);
    }
}

kernel void rms_norm_rope_qk_append_kv_f32(
    device const float* k_in [[buffer(0)]],
    device const float* k_weight [[buffer(1)]],
    device float* keys [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant float4& params [[buffer(4)]],
    device const float* inv_freq [[buffer(5)]],
    device const float* v_in [[buffer(6)]],
    device float* values [[buffer(7)]],
    device const float* q_in [[buffer(8)]],
    device const float* q_weight [[buffer(9)]],
    device float* q_out [[buffer(10)]],
    constant uint& q_heads [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[256];
    rope_qk_append_kv(q_in, q_weight, q_out, k_in, k_weight, keys, dims, params, inv_freq, v_in, values, q_heads, tid, head, partial);
}

kernel void rms_norm_rope_qk_append_kv_bf16(
    device const float* k_in [[buffer(0)]],
    device const float* k_weight [[buffer(1)]],
    device bfloat* keys [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant float4& params [[buffer(4)]],
    device const float* inv_freq [[buffer(5)]],
    device const float* v_in [[buffer(6)]],
    device bfloat* values [[buffer(7)]],
    device const float* q_in [[buffer(8)]],
    device const float* q_weight [[buffer(9)]],
    device float* q_out [[buffer(10)]],
    constant uint& q_heads [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[256];
    rope_qk_append_kv(q_in, q_weight, q_out, k_in, k_weight, keys, dims, params, inv_freq, v_in, values, q_heads, tid, head, partial);
}

kernel void copy_at_f32(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) { return; }
    output[i] = input[i];
}

kernel void copy_at_f32_to_bf16(
    device const float* input [[buffer(0)]],
    device bfloat* output [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) { return; }
    output[i] = bfloat(input[i]);
}

kernel void copy_at_bf16(
    device const bfloat* input [[buffer(0)]],
    device bfloat* output [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) { return; }
    output[i] = input[i];
}

kernel void copy_at_bf16_to_f32(
    device const bfloat* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) { return; }
    output[i] = float(input[i]);
}
"#;

/// Compiles an embedded Metal kernel and returns its compute pipeline.
///
/// # Errors
///
/// Returns an error if the source does not compile, if the function is missing,
/// or if the pipeline is invalid.
pub(super) fn compile_kernel(
    device: &Device,
    source: &str,
    name: &str,
) -> Result<ComputePipelineState> {
    let mut pipelines = compile_kernels(device, source, &[name], true)?;
    pipelines
        .pop()
        .ok_or_else(|| InferError::Metal(format!("pipeline kernel {name} absent")))
}

#[cfg(test)]
thread_local! {
    static COMPILED: std::cell::Cell<[usize; 3]> = const { std::cell::Cell::new([0; 3]) };
}

/// Count actual library builds, entry points and libraries with effective
/// fast math on the calling thread. No cache or cross-test reset is needed.
#[cfg(test)]
pub(super) fn count_compiles<T>(build: impl FnOnce() -> T) -> (T, [usize; 3]) {
    let before = COMPILED.get();
    let result = build();
    let after = COMPILED.get();
    (result, std::array::from_fn(|i| after[i] - before[i]))
}

/// Compiles a Metal source ONCE and returns the pipelines of `names`, in
/// order. `fast_math = false` is for kernels whose division and rounding
/// must reproduce a CPU oracle bit for bit (KV quantization).
///
/// # Errors
///
/// Returns an error if the source does not compile, if a function is missing,
/// or if a pipeline is invalid.
pub(super) fn compile_kernels(
    device: &Device,
    source: &str,
    names: &[&str],
    fast_math: bool,
) -> Result<Vec<ComputePipelineState>> {
    let options = crate::metal_backend::compile_options(fast_math);
    let library = device
        .new_library_with_source(source, &options)
        .map_err(|error| InferError::Metal(format!("compilation kernels {names:?}: {error}")))?;
    #[cfg(test)]
    {
        let [libraries, entries, fast] = COMPILED.get();
        COMPILED.set([
            libraries + 1,
            entries + names.len(),
            fast + usize::from(options.is_fast_math_enabled()),
        ]);
    }
    names
        .iter()
        .map(|name| {
            let function = library
                .get_function(name, None)
                .map_err(|error| InferError::Metal(format!("kernel function {name}: {error}")))?;
            device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|error| InferError::Metal(format!("pipeline kernel {name}: {error}")))
        })
        .collect()
}
