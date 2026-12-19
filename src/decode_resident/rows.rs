//! Fused row-wise full-attn path (MTP verification, host position).
//!
//! For `rows` contiguous positions, RoPE (Q then K), the KV append (K then V)
//! and attention each fit in ONE dispatch instead of one per row. The row-wise
//! 2-pass kernel reads each KV block once for `gqa × rows` simdgroups (the L1
//! serves the re-reads), where the per-row loop re-read the whole KV for each
//! row. The kernels reuse the arithmetic of the single-row kernels (same
//! accumulation order): bit-identical results without a window, proven by
//! `full_attn_rows_fused_matches_row_loop` (tests). With a window (DFlash
//! drafter), flash/2-pass and split-K are chosen on the effective length of
//! each row: the reduction order differs from the naive one (gap ≤ 2e-8,
//! `full_attn_rows_windowed_matches_naive_and_cpu`).
//! On dense bf16 KV, from 2 rows and 16k of context, the prefix goes through
//! the prefill NAX by default (`SARAGOSSA_RUST_VERIFY_ROWS_NAX=0` turns it
//! off): Q in bf16, no longer bit-identical to the per-row loop (gap ≤ 2.3e-5
//! to the CPU oracle, `verify_rows_nax_matches_cpu_oracle`).

use super::attention::FullAttentionMetalState;
use super::gpu_position::to_u32;
use super::kernels::compile_kernel;
use super::utils::{
    byte_offset, flash_sdpa_enabled, sdpa_2pass_blocks, sdpa_2pass_enabled, sdpa_2pass_min_len,
};
use super::*;
use crate::metal_backend::VerifyTree;
use std::rc::Rc;

/// Source compiled twice: `KV_T` → `float`/`bfloat`, `SUFFIX` → `f32`/`bf16`.
/// The row-wise RoPE kernel (f32 only) is taken only in the f32 variant.
const ROWS_KERNELS_TEMPLATE: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
#ifdef TREE_ROWS
// Virtual position `v` of a tree row → stored row: the prefix `[0, root)`
// as is, then the k-th ancestor of the mask (topological order, hence by
// increasing depth).
static inline uint tree_stored_row(uint v, uint root, uint mask) {
    if (v < root) { return v; }
    uint m = mask;
    for (uint k = v - root; k > 0u; --k) { m &= m - 1u; }
    return root + ctz(m);
}
#endif

// Row-wise single-pass flash: threadgroup (q_head, row), len = dims.w + row.
kernel void attention_decode_flash_rows_SUFFIX(
    device const float* q [[buffer(0)]],
    device const KV_T* keys [[buffer(1)]],
    device const KV_T* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant uint& window [[buffer(5)]],
#ifdef TREE_ROWS
    // Tree (DFlash verification): tree[0] = stored row of the root,
    // tree[1] = first row of the chunk, tree[2 + row] = ancestor mask.
    constant uint* tree [[buffer(6)]],
#endif
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint BN = 32u;
    constexpr uint BD = 32u;
    constexpr uint MAX_PER_THREAD = 8u;

    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint head_dim = dims.z;
    const uint q_head = tg.x;
    const uint row = tg.y;
#ifdef TREE_ROWS
    // Tree: the row sees the prefix then its path (root included), walked in
    // contiguous virtual positions like the AR step of the path: same
    // key → simdgroup assignment, hence the same bits.
    const uint tree_mask = tree[2u + tree[1] + row];
    const uint len = tree[0] + popcount(tree_mask);
#else
    const uint len = dims.w + row;
#endif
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
    const uint q_start = row * q_heads * head_dim + q_head * head_dim;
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
    // Sliding window (`window` > 0): the row attends only to its last `window`
    // positions, with a start specific to each row.
    const uint start = (window != 0u && len > window) ? (len - window) : 0u;
    for (uint v = start + simd_gid; v < len; v += BN) {
#ifdef TREE_ROWS
        const uint r = tree_stored_row(v, tree[0], tree_mask);
#else
        const uint r = v;
#endif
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

// Append of `p.z` cells: `out[i] = in[row * p.y + col]`, `cols = p.x`.
// `out` is bound at the offset of the first target KV row (contiguous rows).
kernel void copy_rows_at_SUFFIX(
    device const float* input [[buffer(0)]],
    device KV_T* output [[buffer(1)]],
    constant uint3& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.z) { return; }
    const uint row = i / p.x;
    const uint col = i - row * p.x;
    output[i] = KV_T(input[row * p.y + col]);
}

// Per-head rms_norm + RoPE of `rows` rows: threadgroup (head, row), position
// `dims.w + row`, input/output strides in elements (`strides.x`, `strides.y`).
kernel void rms_norm_rope_heads_decode_rows_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant float4& params [[buffer(4)]],
    device const float* inv_freq [[buffer(5)]],
    constant uint2& strides [[buffer(6)]],
#ifdef TREE_ROWS
    // Tree: the row rotates at `dims.w + depth` (siblings at the same position).
    constant uint* depths [[buffer(7)]],
#endif
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint heads = dims.x;
    const uint head_dim = dims.y;
    const uint rope_dims = dims.z;
    const uint head = tg.x;
    const uint row = tg.y;
#ifdef TREE_ROWS
    const uint position = dims.w + depths[row];
#else
    const uint position = dims.w + row;
#endif
    const float eps = params.x;
    if (head >= heads) { return; }
    input += row * strides.x;
    out += row * strides.y;

    threadgroup float partial[256];
    const uint start = head * head_dim;
    // `params.z` non-zero: head without QK-norm (Llama, Mistral), rotation only,
    // x × 1 × 1 exact; `weight` is then a bound but unused buffer. The flag is
    // uniform across the threadgroup: the reduction and its barriers are skipped
    // as a block, and the arithmetic order of the normed branch is unchanged.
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
    // Gemma proportional separates the partners over the whole head;
    // partial Qwen keeps the rotary half-slice.
    const uint pair_offset = uint(params.y);
    for (uint col = tid; col < head_dim; col += 256u) {
        float value = input[start + col] * inv_rms * (rope_only ? 1.0f : weight[col]);
        if (col < pairs || (col >= pair_offset && col < pair_offset + pairs)) {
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
        out[start + col] = value;
    }
}
"#;

/// Source compiled per `head_dim` (`DHEAD` → `128`/`256`) and KV dtype: row-wise
/// 2-pass and specialized row-wise flash (loops unrolled over `HEAD_DIM / 32`
/// elements per lane, like `attention_decode_flash_d256_*`).
const ROWS_HEAD_KERNELS_TEMPLATE: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
#ifdef TREE_ROWS
// Virtual position `v` of a tree row → stored row: the prefix `[0, root)`
// as is, then the k-th ancestor of the mask (topological order, hence by
// increasing depth).
static inline uint tree_stored_row(uint v, uint root, uint mask) {
    if (v < root) { return v; }
    uint m = mask;
    for (uint k = v - root; k > 0u; --k) { m &= m - 1u; }
    return root + ctz(m);
}
#endif

kernel void attention_decode_flash_rows_dDHEAD_SUFFIX(
    device const float* q [[buffer(0)]],
    device const KV_T* keys [[buffer(1)]],
    device const KV_T* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant uint& window [[buffer(5)]],
#ifdef TREE_ROWS
    // Tree (DFlash verification): tree[0] = stored row of the root,
    // tree[1] = first row of the chunk, tree[2 + row] = ancestor mask.
    constant uint* tree [[buffer(6)]],
#endif
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint BN = 32u;
    constexpr uint BD = 32u;
    constexpr uint HEAD_DIM = DHEADu;
    constexpr uint ELEMS_PER_THREAD = HEAD_DIM / BD;

    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint q_head = tg.x;
    const uint row = tg.y;
#ifdef TREE_ROWS
    // Tree: the row sees the prefix then its path (root included), walked in
    // contiguous virtual positions like the AR step of the path: same
    // key → simdgroup assignment, hence the same bits.
    const uint tree_mask = tree[2u + tree[1] + row];
    const uint len = tree[0] + popcount(tree_mask);
#else
    const uint len = dims.w + row;
#endif
    if (q_head >= q_heads || len == 0u) {
        return;
    }

    const uint group = q_heads / kv_heads;
    const uint kv_head = q_head / group;
    const uint kv_dim = kv_heads * HEAD_DIM;
    const uint q_start = row * q_heads * HEAD_DIM + q_head * HEAD_DIM;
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
    // Sliding window (`window` > 0): the row attends only to its last `window`
    // positions, with a start specific to each row.
    const uint start = (window != 0u && len > window) ? (len - window) : 0u;
    for (uint v = start + simd_gid; v < len; v += BN) {
#ifdef TREE_ROWS
        const uint r = tree_stored_row(v, tree[0], tree_mask);
#else
        const uint r = v;
#endif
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

// Row-wise 2-pass split-K, pass 1: threadgroup (32, gqa, rows) per
// (kv_head, block). Row `row` attends to `dims.z + row` positions. The
// partials are indexed by `slot = row * q_heads + q_head`, readable as is by
// the single-row pass 2 dispatched over `q_heads × rows`.
kernel void attention_decode_2pass_1_rows_dDHEAD_SUFFIX(
    device const float* q [[buffer(0)]],
    device const KV_T* keys [[buffer(1)]],
    device const KV_T* values [[buffer(2)]],
    device float* partials [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint& window [[buffer(7)]],
#ifdef TREE_ROWS
    constant uint* tree [[buffer(8)]],
#endif
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BD = 32u;
    constexpr uint D = DHEADu;
    constexpr uint QK = D / BD;
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint blocks = dims.w;
    const uint gqa = q_heads / kv_heads;
    const uint kv_head = tid.x;
    const uint block_idx = tid.y;
    const uint q_in_group = tidtg.y;
    const uint row = tidtg.z;
#ifdef TREE_ROWS
    const uint tree_mask = tree[2u + tree[1] + row];
    const uint len = tree[0] + popcount(tree_mask);
#else
    const uint len = dims.z + row;
#endif
    const uint q_head = kv_head * gqa + q_in_group;
    if (q_head >= q_heads || block_idx >= blocks) { return; }
    const uint slot = row * q_heads + q_head;
    const uint kv_dim = kv_heads * D;
    const float scale = rsqrt(float(D));

    float ql[QK];
    {
        const device float* q_ = q + slot * D + simd_lid * QK;
        for (uint j = 0u; j < QK; ++j) { ql[j] = scale * q_[j]; }
    }
    // Sliding window (`window` > 0): start specific to each row, the split-K
    // blocks partition `[start, len)` instead of `[0, len)`.
    const uint start = (window != 0u && len > window) ? (len - window) : 0u;
    const uint first = start + block_idx;
    const device KV_T* k_ = keys + first * kv_dim + kv_head * D + simd_lid * QK;
    const device KV_T* v_ = values + first * kv_dim + kv_head * D + simd_lid * QK;

    float o[QK];
    for (uint j = 0u; j < QK; ++j) { o[j] = 0.0f; }
    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint i = first; i < len; i += blocks) {
#ifdef TREE_ROWS
        // Virtual position `i` → stored row (prefix, then path).
        const uint stored = tree_stored_row(i, tree[0], tree_mask);
        k_ = keys + stored * kv_dim + kv_head * D + simd_lid * QK;
        v_ = values + stored * kv_dim + kv_head * D + simd_lid * QK;
#endif
        float score = 0.0f;
        for (uint j = 0u; j < QK; ++j) { score += ql[j] * float(k_[j]); }
        score = simd_sum(score);
        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_score;
        for (uint j = 0u; j < QK; ++j) { o[j] = o[j] * factor + exp_score * float(v_[j]); }
#ifndef TREE_ROWS
        // Under a tree, the pointers are recomputed per virtual position.
        k_ += blocks * kv_dim;
        v_ += blocks * kv_dim;
#endif
    }

    if (simd_lid == 0u) {
        sums[slot * blocks + block_idx] = sum_exp;
        maxs[slot * blocks + block_idx] = max_score;
    }
    device float* out_ = partials + (slot * blocks + block_idx) * D + simd_lid * QK;
    for (uint j = 0u; j < QK; ++j) { out_[j] = o[j]; }
}

"#;

/// Scalar kernels around the row-wise NAX prefix (bf16 KV, `DHEAD` → 128/256).
const ROWS_NAX_KERNELS_TEMPLATE: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Q f32 `[row][q_head][d]` → bf16 `[kv_head][row·gqa + h][d]`, where
// `q_head = kv_head·gqa + h`: one NAX tile per KV head. dims = (q_heads, kv_heads, rows).
kernel void rows_nax_pack_q_dDHEAD(
    device const float* q [[buffer(0)]],
    device bfloat* packed [[buffer(1)]],
    constant uint3& dims [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    constexpr uint D = DHEADu;
    const uint q_heads = dims.x;
    const uint rows = dims.z;
    if (i >= rows * q_heads * D) { return; }
    const uint gqa = q_heads / dims.y;
    const uint row = i / (q_heads * D);
    const uint q_head = (i / D) % q_heads;
    const uint kv = q_head / gqa;
    const uint h = q_head - kv * gqa;
    packed[((kv * rows + row) * gqa + h) * D + i % D] = bfloat(q[i]);
}

// Threadgroup (q_head, row), one thread per component: the diagonal
// `[prefix, prefix + row]` in scalar (f32 Q), then per-row merge of the
// `blocks` NAX partials (normalized output, LSE in natural log):
// `out = Σ exp(lse_b − M)·O_b / Σ exp(lse_b − M)`, exact when every block
// is non-empty. dims = (q_heads, kv_heads, prefix, blocks).
kernel void rows_nax_reduce_dDHEAD(
    device const float* q [[buffer(0)]],
    device const bfloat* keys [[buffer(1)]],
    device const bfloat* values [[buffer(2)]],
    device const float* partials [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
#ifdef TREE_ROWS
    // Tree: tree[2 + row] = ancestor mask (tree[0], tree[1] unused).
    constant uint* tree [[buffer(7)]],
#endif
    uint d [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]]
) {
    constexpr uint D = DHEADu;
    constexpr uint SG = D / 32u;
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint prefix = dims.z;
    const uint blocks = dims.w;
    const uint q_head = tg.x;
    const uint row = tg.y;
    const uint gqa = q_heads / kv_heads;
    const uint kv = q_head / gqa;
    const uint q_rows = gqa * grid.y;
    const uint s = row * gqa + (q_head - kv * gqa);
    const uint kv_dim = kv_heads * D;
    const uint slot = row * q_heads + q_head;
    const float qd = q[slot * D + d] * rsqrt(float(D));

    threadgroup float partial[SG];
    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    for (uint p = prefix; p <= prefix + row; ++p) {
#ifdef TREE_ROWS
        // Uniform across the threadgroup (row and position shared): the loop
        // barriers are still reached by all.
        if (((tree[2u + row] >> (p - prefix)) & 1u) == 0u) {
            continue;
        }
#endif
        const uint base = p * kv_dim + kv * D + d;
        const float dot = simd_sum(qd * float(keys[base]));
        if (simd_lid == 0u) { partial[simd_gid] = dot; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = 0.0f;
        for (uint g = 0u; g < SG; ++g) { score += partial[g]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float m_new = max(m, score);
        const float f = fast::exp(m - m_new);
        const float e = fast::exp(score - m_new);
        l = l * f + e;
        acc = acc * f + e * float(values[base]);
        m = m_new;
    }
    for (uint b = 0u; b < blocks; ++b) {
        const uint cell = (b * kv_heads + kv) * q_rows + s;
        const float lb = lse[cell];
        const float m_new = max(m, lb);
        const float f = fast::exp(m - m_new);
        const float e = fast::exp(lb - m_new);
        l = l * f + e;
        acc = acc * f + e * partials[cell * D + d];
        m = m_new;
    }
    out[slot * D + d] = acc / l;
}
"#;

/// Row-wise NAX path of one `head_dim`: the prefill NAX and its two scalar
/// kernels (Q packing, diagonal + merge).
#[derive(Debug)]
pub(super) struct RowsNax {
    nax: crate::metal_backend::NaxRowsAttention,
    pack_q: ComputePipelineState,
    reduce: ComputePipelineState,
    /// Reduction compiled as the tree variant (`TREE_ROWS`).
    tree: bool,
}

impl RowsNax {
    /// `Ok(None)` if the NAX does not compile for this shape (2-pass fallback).
    ///
    /// # Errors
    ///
    /// Returns an error if the scalar kernels do not compile.
    pub(super) fn compile(device: &Device, head_dim: usize, tree: bool) -> Result<Option<Self>> {
        let Some(nax) = crate::metal_backend::NaxRowsAttention::compile(device, head_dim) else {
            return Ok(None);
        };
        let source =
            tree_define(tree) + &ROWS_NAX_KERNELS_TEMPLATE.replace("DHEAD", &head_dim.to_string());
        let pack = format!("rows_nax_pack_q_d{head_dim}");
        let reduce = format!("rows_nax_reduce_d{head_dim}");
        let mut pipelines = super::kernels::compile_kernels(
            device,
            &source,
            &[pack.as_str(), reduce.as_str()],
            true,
        )?
        .into_iter();
        let (Some(pack_q), Some(reduce)) = (pipelines.next(), pipelines.next()) else {
            return Err(InferError::Metal("rows NAX: pipelines missing".to_string()));
        };
        Ok(Some(Self {
            nax,
            pack_q,
            reduce,
            tree,
        }))
    }
}

/// Pipelines of the row-wise path, compiled on first use (outside MTP: no cost).
#[derive(Debug)]
pub(super) struct RowsKernels {
    /// Generic row-wise flash (`head_dim ≤ 256`, multiple of 32), per KV dtype.
    flash_rows: ComputePipelineState,
    flash_rows_bf16: ComputePipelineState,
    /// Specialized d256 row-wise flash, per KV dtype.
    flash_rows_d256: ComputePipelineState,
    flash_rows_d256_bf16: ComputePipelineState,
    /// Row-wise 2-pass (pass 1), per `head_dim` then KV dtype.
    two_pass_rows_d128: ComputePipelineState,
    two_pass_rows_d128_bf16: ComputePipelineState,
    two_pass_rows_d256: ComputePipelineState,
    two_pass_rows_d256_bf16: ComputePipelineState,
    rope_rows: ComputePipelineState,
    copy_rows: ComputePipelineState,
    copy_rows_bf16: ComputePipelineState,
    /// NAX prefix (`SARAGOSSA_RUST_VERIFY_ROWS_NAX`, default ON), compiled on
    /// first use of each `head_dim` (`None`: NAX unavailable).
    device: Device,
    nax_d128: OnceLock<Option<RowsNax>>,
    nax_d256: OnceLock<Option<RowsNax>>,
    /// Tree variant (`TREE_ROWS`): ancestor mask and RoPE by depth.
    tree: bool,
    /// Tree variant of these kernels, compiled when the first tree is installed
    /// ([`crate::metal_backend::install_verify_tree_scope`]).
    tree_variant: OnceLock<Box<RowsKernels>>,
}

impl RowsKernels {
    /// NAX path of `head_dim`, compiled on first request.
    ///
    /// # Errors
    ///
    /// Returns an error if the scalar kernels do not compile.
    fn nax(&self, head_dim: usize) -> Result<Option<&RowsNax>> {
        let cell = match head_dim {
            128 => &self.nax_d128,
            256 => &self.nax_d256,
            _ => return Ok(None),
        };
        if let Some(nax) = cell.get() {
            return Ok(nax.as_ref());
        }
        let nax = RowsNax::compile(&self.device, head_dim, self.tree)?;
        if nax.is_none() {
            stderrln!("row-wise NAX attention d{head_dim} unavailable: 2-pass fallback");
        }
        Ok(cell.get_or_init(|| nax).as_ref())
    }

    /// Kernels to use for an encoding: the tree variant if a tree is installed
    /// on this thread (returned with it), otherwise `self` unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error if the tree variant does not compile.
    fn select(&self) -> Result<(&Self, Option<Rc<VerifyTree>>)> {
        let Some(tree) = crate::metal_backend::verify_tree() else {
            return Ok((self, None));
        };
        Ok((self.tree_variant()?, Some(tree)))
    }

    /// Tree variant of these kernels (`self` if it already is), compiled on
    /// first request.
    ///
    /// # Errors
    ///
    /// Returns an error if the tree variant does not compile.
    fn tree_variant(&self) -> Result<&Self> {
        if self.tree {
            return Ok(self);
        }
        if let Some(variant) = self.tree_variant.get() {
            return Ok(variant);
        }
        let variant = Box::new(compile_rows_kernels(&self.device, true)?);
        Ok(self.tree_variant.get_or_init(|| variant))
    }
}

/// `#define TREE_ROWS` at the top of the source for the tree variant; nothing
/// otherwise (legacy source unchanged).
fn tree_define(tree: bool) -> String {
    if tree {
        "#define TREE_ROWS 1\n".to_string()
    } else {
        String::new()
    }
}

/// Tree data of an attention dispatch: `[stored root, first row of the chunk,
/// masks...]` (see `tree` of the `TREE_ROWS` kernels).
fn tree_attention_bytes(tree: &VerifyTree, base: usize, first_row: usize) -> Result<Vec<u32>> {
    let mut bytes = Vec::with_capacity(tree.rows() + 2);
    bytes.push(to_u32(base, "attention tree base")?);
    bytes.push(to_u32(first_row, "attention tree row")?);
    bytes.extend_from_slice(tree.masks());
    Ok(bytes)
}

/// Split-K division of the prefix: `(keys per block, full blocks, remainder, blocks)`.
/// The blocks hold `⌈prefix / target⌉` keys rounded to 32; the remainder forms a
/// last block.
fn rows_nax_layout(prefix: usize, target_blocks: usize) -> (usize, usize, usize, usize) {
    let block_len = prefix
        .div_ceil(target_blocks.max(1))
        .max(1)
        .next_multiple_of(32);
    let (full, rem) = (prefix / block_len, prefix % block_len);
    (block_len, full, rem, full + usize::from(rem > 0))
}

/// The scalar kernels index K/V (`position·kv_dim`) and the partials
/// (`cell·d`) as `uint`: the NAX is rejected as soon as one of these indices
/// would leave `u32` (the 2-pass takes over).
pub(super) fn rows_nax_indices_fit(
    len: usize,
    rows: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    target_blocks: usize,
) -> bool {
    let limit = u32::MAX as usize;
    let Some(prefix) = len.checked_sub(rows) else {
        return false;
    };
    let (_, _, _, blocks) = rows_nax_layout(prefix, target_blocks);
    let kv_cells = len
        .checked_mul(kv_heads)
        .and_then(|cells| cells.checked_mul(head_dim));
    let partial_cells = blocks
        .checked_mul(rows)
        .and_then(|cells| cells.checked_mul(q_heads))
        .and_then(|cells| cells.checked_mul(head_dim));
    kv_cells.is_some_and(|cells| cells <= limit)
        && partial_cells.is_some_and(|cells| cells <= limit)
}

fn rows_source(kv_type: &str, suffix: &str, tree: bool) -> String {
    tree_define(tree)
        + &ROWS_KERNELS_TEMPLATE
            .replace("KV_T", kv_type)
            .replace("SUFFIX", suffix)
}

fn rows_head_source(kv_type: &str, suffix: &str, head_dim: usize, tree: bool) -> String {
    tree_define(tree)
        + &ROWS_HEAD_KERNELS_TEMPLATE
            .replace("KV_T", kv_type)
            .replace("SUFFIX", suffix)
            .replace("DHEAD", &head_dim.to_string())
}

/// Compiles the row-wise kernels, legacy or tree variant (`tree`).
///
/// # Errors
///
/// Returns an error if a kernel does not compile.
fn compile_rows_kernels(device: &Device, tree: bool) -> Result<RowsKernels> {
    let f32_source = rows_source("float", "f32", tree);
    let bf16_source = rows_source("bfloat", "bf16", tree);
    let rows_head_source =
        |kv_type: &str, suffix: &str, head_dim| rows_head_source(kv_type, suffix, head_dim, tree);
    let compile = |source: &str, name: &str| compile_kernel(device, source, name);
    Ok(RowsKernels {
        device: device.clone(),
        nax_d128: OnceLock::new(),
        nax_d256: OnceLock::new(),
        tree,
        tree_variant: OnceLock::new(),
        flash_rows: compile(&f32_source, "attention_decode_flash_rows_f32")?,
        flash_rows_bf16: compile(&bf16_source, "attention_decode_flash_rows_bf16")?,
        flash_rows_d256: compile(
            &rows_head_source("float", "f32", 256),
            "attention_decode_flash_rows_d256_f32",
        )?,
        flash_rows_d256_bf16: compile(
            &rows_head_source("bfloat", "bf16", 256),
            "attention_decode_flash_rows_d256_bf16",
        )?,
        two_pass_rows_d128: compile(
            &rows_head_source("float", "f32", 128),
            "attention_decode_2pass_1_rows_d128_f32",
        )?,
        two_pass_rows_d128_bf16: compile(
            &rows_head_source("bfloat", "bf16", 128),
            "attention_decode_2pass_1_rows_d128_bf16",
        )?,
        two_pass_rows_d256: compile(
            &rows_head_source("float", "f32", 256),
            "attention_decode_2pass_1_rows_d256_f32",
        )?,
        two_pass_rows_d256_bf16: compile(
            &rows_head_source("bfloat", "bf16", 256),
            "attention_decode_2pass_1_rows_d256_bf16",
        )?,
        rope_rows: compile(&f32_source, "rms_norm_rope_heads_decode_rows_f32")?,
        copy_rows: compile(&f32_source, "copy_rows_at_f32")?,
        copy_rows_bf16: compile(&bf16_source, "copy_rows_at_bf16")?,
    })
}

impl DecodeResidentState {
    /// Precompiles the row-wise kernels of the tree verification (and their NAX
    /// for `head_dims` if the row-wise NAX is active): outside any open encoder,
    /// so the compilation is not paid on the first round.
    ///
    /// # Errors
    ///
    /// Returns an error if a kernel does not compile.
    #[cfg(feature = "devtools")]
    pub(crate) fn warm_verify_tree_kernels(&self, head_dims: &[usize]) -> Result<()> {
        let tree = self.rows_kernels()?.tree_variant()?;
        if crate::runtime_flags::verify_rows_nax_enabled() {
            for &head_dim in head_dims {
                tree.nax(head_dim)?;
            }
        }
        Ok(())
    }

    pub(super) fn rows_kernels(&self) -> Result<&RowsKernels> {
        if let Some(kernels) = self.rows_kernels.get() {
            return Ok(kernels);
        }
        let kernels = compile_rows_kernels(&self.device, false)?;
        Ok(self.rows_kernels.get_or_init(|| kernels))
    }

    /// Per-head rms_norm + RoPE of `rows` rows in one dispatch: row `row` reads
    /// `input[input_offset + row·input_stride ..]`, rotates at `position + row`
    /// and writes `output[row·output_stride ..]` (strides in f32 elements).
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows `u32` or if the kernels do not compile.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the rms_norm+RoPE parameters (dims + position + frequencies) and strides"
    )]
    pub(super) fn encode_rms_norm_rope_decode_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        kernels: &RowsKernels,
        input: &BufferRef,
        input_offset: u64,
        input_stride: usize,
        weight: Option<&BufferRef>,
        output: &BufferRef,
        output_stride: usize,
        num_heads: usize,
        head_dim: usize,
        rope_dims: usize,
        frequencies: &BufferRef,
        position: usize,
        rows: usize,
        eps: f32,
    ) -> Result<()> {
        let dims = [
            to_u32(num_heads, "rope rows num_heads")?,
            to_u32(head_dim, "rope rows head_dim")?,
            to_u32(rope_dims, "rope rows rope_dims")?,
            to_u32(position, "rope rows position")?,
        ];
        let params = super::attention::rope_params(eps, frequencies, weight.is_none());
        let strides = [
            to_u32(input_stride, "rope rows input_stride")?,
            to_u32(output_stride, "rope rows output_stride")?,
        ];
        let (kernels, tree) = kernels.select()?;
        if let Some(tree) = &tree {
            tree.check_rows(rows, "row-wise RoPE")?;
            set_bytes(encoder, 7, tree.depths());
        }
        encoder.set_compute_pipeline_state(&kernels.rope_rows);
        encoder.set_buffer(0, Some(input), input_offset);
        encoder.set_buffer(1, Some(weight.unwrap_or(input)), 0);
        encoder.set_buffer(2, Some(output), 0);
        set_bytes(encoder, 3, &dims);
        set_bytes(encoder, 4, &params);
        encoder.set_buffer(5, Some(frequencies), 0);
        set_bytes(encoder, 6, &strides);
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(u64::from(dims[0]), to_u64(rows, "rope rows")?, 1),
            MTLSize::new(256, 1, 1),
        );
        crate::metal_backend::post_dispatch_barrier(encoder);
        Ok(())
    }
}

impl FullAttentionMetalState {
    /// The row-wise path covers dense KV under flash SDPA, `head_dim ≤ 256`
    /// multiple of 32 (the 2-pass also requires `head_dim` 128/256 and a real GQA,
    /// otherwise the row-wise flash takes over whatever the length). A quantized
    /// KV (d128/d256 by construction) always goes through the row-wise 2-pass,
    /// like its single-row path.
    /// Tree verification (DFlash) goes only through the fused row-wise path on
    /// dense KV without sinks: only these kernels have an ancestor-masked
    /// variant.
    #[cfg(any(feature = "devtools", test))]
    pub(crate) fn verify_tree_supported(&self) -> bool {
        self.rows_fused_supported()
            && super::utils::full_rows_fused_enabled()
            && self.quant().is_none()
            && !self.has_sinks()
    }

    pub(super) fn rows_fused_supported(&self) -> bool {
        // Bounded arena (sliding layer with sinks): non-zero window, outside
        // the row-wise path.
        self.len() == self.stored_len()
            && flash_sdpa_enabled()
            && self.head_dim() <= 256
            && self.head_dim().is_multiple_of(32)
    }

    /// Exception reserved for the drafter: the translation keeps min(N, W) for
    /// each row, hence the same SIMD, split-K partitions and chunks. The
    /// predicate shared with the target is unchanged.
    pub(super) fn dflash_rows_supported(&self, window: Option<usize>) -> bool {
        window.is_some_and(|w| w > 0)
            && self.dflash_dense_unadopted()
            && flash_sdpa_enabled()
            && self.head_dim() <= 256
            && self.head_dim().is_multiple_of(32)
    }

    /// Appends the `rows` K then V (contiguous rows starting at `len`) in two
    /// dispatches. `k_buf`/`v_buf` are read at `offset + row·stride` (elements).
    ///
    /// # Errors
    ///
    /// Returns an error if the capacity is exceeded or a dimension overflows.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: K/V buffers, source offsets and strides, rows"
    )]
    pub(super) fn encode_append_kv_rows(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        kernels: &RowsKernels,
        k_buf: &BufferRef,
        k_offset: u64,
        k_stride: usize,
        v_buf: &BufferRef,
        v_offset: u64,
        v_stride: usize,
        rows: usize,
    ) -> Result<()> {
        let kv_dim = self.kv_dim();
        // Capacity checked BEFORE any encoding: nothing is bound or dispatched
        // outside the KV (the final `advance_len` only consumes the rows).
        let fits = self
            .stored_len()
            .checked_add(rows)
            .is_some_and(|next| next <= self.capacity());
        if rows == 0 || !fits {
            return Err(InferError::Dimension(format!(
                "append KV rows: {} + {rows} rows beyond capacity {}",
                self.stored_len(),
                self.capacity()
            )));
        }
        if let Some(quant) = self.quant() {
            for (tensor, payload, input, offset, stride) in [
                (&quant.keys, self.keys(), k_buf, k_offset, k_stride),
                (&quant.values, self.values(), v_buf, v_offset, v_stride),
            ] {
                tensor.encode_rows(
                    encoder,
                    payload,
                    input,
                    offset,
                    stride,
                    self.stored_len(),
                    rows,
                    kv_dim,
                )?;
            }
            return self.advance_len(rows);
        }
        let cells = rows
            .checked_mul(kv_dim)
            .ok_or_else(|| InferError::Dimension("append KV rows overflows".to_string()))?;
        let element = self.keys().element();
        let pipeline = match element {
            GpuElement::F32 => &kernels.copy_rows,
            GpuElement::Bf16 => &kernels.copy_rows_bf16,
            GpuElement::U32 | GpuElement::U8 => {
                return Err(InferError::Metal(format!(
                    "append KV rows into an invalid {element:?} buffer"
                )));
            }
        };
        let base = self
            .stored_len()
            .checked_mul(kv_dim)
            .ok_or_else(|| InferError::Dimension("append KV rows offset overflows".to_string()))?;
        let output_offset = byte_offset(base, element, "append KV rows offset")?;
        let n = to_u32(cells, "append KV rows cells")?;
        let cols = to_u32(kv_dim, "append KV rows kv_dim")?;
        for (input, offset, stride, output) in [
            (k_buf, k_offset, k_stride, self.keys().buffer()),
            (v_buf, v_offset, v_stride, self.values().buffer()),
        ] {
            let p = [cols, to_u32(stride, "append KV rows stride")?, n];
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(input), offset);
            encoder.set_buffer(1, Some(output), output_offset);
            set_bytes(encoder, 2, &p);
            let width = pipeline.thread_execution_width().max(1);
            crate::metal_backend::profile_dispatch();
            encoder.dispatch_threads(MTLSize::new(u64::from(n), 1, 1), MTLSize::new(width, 1, 1));
            crate::metal_backend::post_dispatch_barrier(encoder);
        }
        self.advance_len(rows)
    }

    /// Attention of the last `rows` appended rows: row `row` (query
    /// `q_rows[row·q_dim ..]`) attends to `len - rows + row + 1` positions and
    /// writes `out_rows[row·q_dim ..]`. Row-wise 2-pass from `len ≥ threshold`
    /// (chunks of rows bounded by the threadgroup), row-wise flash otherwise. With
    /// a sliding window `window`, the row of length `l` attends only to positions
    /// `[max(0, l − window), l)` (unbounded dense KV: absolute positions).
    ///
    /// # Errors
    ///
    /// Returns an error if `rows > len`, if the KV is not f32/bf16, if a window is
    /// zero or requested on a quantized KV, or if a dimension overflows.
    pub(super) fn encode_attention_decode_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        kernels: &RowsKernels,
        q_rows: &BufferRef,
        out_rows: &BufferRef,
        rows: usize,
        window: Option<usize>,
    ) -> Result<()> {
        let (kernels, _) = kernels.select()?;
        if crate::metal_backend::verify_rows_nax_allowed() && self.rows_nax_eligible(rows, window) {
            if let Some(nax) = kernels.nax(self.head_dim())? {
                return self.encode_attention_rows_nax(encoder, nax, q_rows, out_rows, rows);
            }
        }
        self.encode_attention_decode_rows_chunked(
            encoder,
            kernels,
            q_rows,
            out_rows,
            rows,
            window,
            rows_group_override(),
        )
    }

    /// Legacy path of [`Self::encode_attention_decode_rows`] (row-wise flash or
    /// 2-pass, never the NAX). `max_rows_per_group` bounds the rows per
    /// threadgroup of the 2-pass (tests: forced chunks).
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: Q/output buffers, rows, window and chunking"
    )]
    pub(super) fn encode_attention_decode_rows_chunked(
        &self,
        encoder: &ComputeCommandEncoderRef,
        kernels: &RowsKernels,
        q_rows: &BufferRef,
        out_rows: &BufferRef,
        rows: usize,
        window: Option<usize>,
        max_rows_per_group: Option<usize>,
    ) -> Result<()> {
        let len = self.stored_len();
        if rows == 0 || rows > len {
            return Err(InferError::Dimension(format!(
                "attention rows: rows={rows} outside [1, len={len}]"
            )));
        }
        // Local lengths for addresses, window unchanged: if the base exceeds
        // N-W, min(local length, W) would no longer be that of the full KV.
        if self.len() != len {
            self.check_dflash_window(self.len() - rows, window)?;
            if !self.dflash_rows_supported(window) {
                return Err(InferError::Config(
                    "attention rows: base outside drafter scope".to_string(),
                ));
            }
        }
        let (kernels, tree) = kernels.select()?;
        if let Some(tree) = &tree {
            tree.check_rows(rows, "row-wise attention")?;
            // The quantized 2-pass and the window have no tree variant.
            if self.quant().is_some() || window.is_some() {
                return Err(InferError::Config(
                    "row-wise tree attention on quantized or windowed KV not supported".to_string(),
                ));
            }
        }
        // The row-wise kernels have no sink variant: explicit rejection rather
        // than wrong attention (MTP, DFlash, resident prefill).
        if self.has_sinks() {
            return Err(InferError::Config(
                "row-wise attention with sinks not supported".to_string(),
            ));
        }
        let (q_heads, kv_heads, head_dim) = (self.q_heads(), self.kv_heads(), self.head_dim());
        let gqa = q_heads / kv_heads.max(1);
        let len0 = len - rows + 1;
        let element = self.keys().element();
        let q_dim = q_heads * head_dim;
        // Same flash/2-pass choice as `encode_attention_decode_dims`, evaluated on the
        // length of the LAST row of the chunk (always 2-pass if quantized).
        let quant = self.quant();
        // Window → `u32` read by the kernels (0 = no window). The quantized 2-pass
        // has no lower bound: rejection rather than wrong attention.
        let window_u32 = match window {
            None => 0,
            Some(0) => {
                return Err(InferError::Dimension(
                    "attention rows: zero window".to_string(),
                ));
            }
            Some(_) if quant.is_some() => {
                return Err(InferError::Config(
                    "windowed attention rows on quantized KV not supported".to_string(),
                ));
            }
            Some(window) => to_u32(window, "attention rows window")?,
        };
        // Length actually read by a row: it picks the kernel and the split-K grid,
        // as for a KV of that length.
        let effective = |length: usize| window.map_or(length, |window| length.min(window));
        let two_pass_for = |length: usize| {
            let length = effective(length);
            quant.is_some()
                || sdpa_2pass_enabled()
                    && flash_sdpa_enabled()
                    && matches!(head_dim, 128 | 256)
                    && gqa > 1
                    && q_heads % kv_heads == 0
                    && length >= sdpa_2pass_min_len()
        };
        // `None` for a quantized KV: `two_pass_for` then excludes the flash.
        let flash = match (element, head_dim == 256) {
            (GpuElement::F32, true) => Some(&kernels.flash_rows_d256),
            (GpuElement::F32, false) => Some(&kernels.flash_rows),
            (GpuElement::Bf16, true) => Some(&kernels.flash_rows_d256_bf16),
            (GpuElement::Bf16, false) => Some(&kernels.flash_rows_bf16),
            (GpuElement::U8, _) if quant.is_some() => None,
            (GpuElement::U32 | GpuElement::U8, _) => {
                return Err(InferError::Metal(format!(
                    "attention rows on an invalid {element:?} KV"
                )));
            }
        };
        let pass1 = match (quant, element, head_dim) {
            (Some(quant), _, _) => &quant.attention,
            (None, GpuElement::F32, 128) => &kernels.two_pass_rows_d128,
            (None, GpuElement::F32, _) => &kernels.two_pass_rows_d256,
            (None, GpuElement::Bf16, 128) => &kernels.two_pass_rows_d128_bf16,
            (None, GpuElement::Bf16, _) => &kernels.two_pass_rows_d256_bf16,
            (None, GpuElement::U32 | GpuElement::U8, _) => {
                return Err(InferError::Metal(format!(
                    "attention rows 2pass on an invalid {element:?} KV"
                )));
            }
        };
        let pass2 = if head_dim == 128 {
            self.attention_2pass_2_d128()
        } else {
            self.attention_2pass_2()
        };
        // Under a tree, a row reads the prefix then its path: its length is
        // `prefix + depth + 1`, that of the AR step of this path (kernel and
        // blocks chosen on it), not its stored position.
        let row_len = |row: usize| match &tree {
            Some(tree) => len - rows + tree.depths()[row] as usize + 1,
            None => len0 + row,
        };
        let threads_per_row = 32 * gqa;
        let group_limit = usize::try_from(pass1.max_total_threads_per_threadgroup())
            .unwrap_or(threads_per_row)
            / threads_per_row;
        let cap = max_rows_per_group.unwrap_or(usize::MAX).max(1);
        let two_pass_cap = cap.min(group_limit).max(1);
        let kv_heads_u32 = to_u32(kv_heads, "attention rows kv_heads")?;
        let mut start = 0;
        while start < rows {
            // NOTE: each row keeps the kernel and split-K blocks of its own
            // length, as the per-row loop, so the bits do not depend on the
            // chunking. A flash threadgroup is one (q_head, row) that reads its
            // own length, so a whole run of flash rows is one dispatch. A
            // 2-pass threadgroup holds every row of the chunk: its rows share
            // one block count and stay under the pipeline's thread limit.
            let flash_row = !two_pass_for(row_len(start));
            let blocks = sdpa_2pass_blocks(effective(row_len(start)));
            let chunk = if flash_row {
                (start..rows)
                    .take(cap)
                    .take_while(|&row| !two_pass_for(row_len(row)))
                    .count()
            } else {
                (start..rows)
                    .take(two_pass_cap)
                    .take_while(|&row| {
                        two_pass_for(row_len(row))
                            && sdpa_2pass_blocks(effective(row_len(row))) == blocks
                    })
                    .count()
            };
            let chunk_len0 = len0 + start;
            let row_offset = byte_offset(start * q_dim, GpuElement::F32, "attention rows offset")?;
            if flash_row {
                let flash = flash.ok_or_else(|| {
                    InferError::Metal("attention rows: flash on quantized KV".to_string())
                })?;
                let dims = [
                    to_u32(q_heads, "attention rows q_heads")?,
                    kv_heads_u32,
                    to_u32(head_dim, "attention rows head_dim")?,
                    to_u32(chunk_len0, "attention rows len")?,
                ];
                crate::metal_backend::check_threadgroup_size(flash, 1024, "attention flash rows")?;
                encoder.set_compute_pipeline_state(flash);
                encoder.set_buffer(0, Some(q_rows), row_offset);
                encoder.set_buffer(1, Some(self.keys().buffer()), 0);
                encoder.set_buffer(2, Some(self.values().buffer()), 0);
                encoder.set_buffer(3, Some(out_rows), row_offset);
                set_bytes(encoder, 4, &dims);
                set_bytes(encoder, 5, &[window_u32]);
                if let Some(tree) = &tree {
                    set_bytes(encoder, 6, &tree_attention_bytes(tree, len - rows, start)?);
                }
                crate::metal_backend::profile_dispatch();
                encoder.dispatch_thread_groups(
                    MTLSize::new(u64::from(dims[0]), to_u64(chunk, "attention rows")?, 1),
                    MTLSize::new(1024, 1, 1),
                );
                crate::metal_backend::post_dispatch_barrier(encoder);
                start += chunk;
                continue;
            }
            let blocks_u32 = to_u32(blocks, "attention rows blocks")?;
            let reduce_cells = q_heads
                .checked_mul(chunk)
                .and_then(|slots| slots.checked_mul(blocks))
                .ok_or_else(|| {
                    InferError::Dimension("attention rows reduce overflows".to_string())
                })?;
            let partial_cells = reduce_cells.checked_mul(head_dim).ok_or_else(|| {
                InferError::Dimension("attention rows partials overflow".to_string())
            })?;
            let partials = self.scratch().lease(partial_cells, GpuElement::F32)?;
            let sums = self.scratch().lease(reduce_cells, GpuElement::F32)?;
            let maxs = self.scratch().lease(reduce_cells, GpuElement::F32)?;
            let dims = [
                to_u32(q_heads, "attention rows q_heads")?,
                kv_heads_u32,
                to_u32(chunk_len0, "attention rows len")?,
                blocks_u32,
            ];
            encoder.set_compute_pipeline_state(pass1);
            encoder.set_buffer(0, Some(q_rows), row_offset);
            encoder.set_buffer(1, Some(self.keys().buffer()), 0);
            encoder.set_buffer(2, Some(self.values().buffer()), 0);
            encoder.set_buffer(3, Some(partials.tensor().buffer()), 0);
            encoder.set_buffer(4, Some(sums.tensor().buffer()), 0);
            encoder.set_buffer(5, Some(maxs.tensor().buffer()), 0);
            set_bytes(encoder, 6, &dims);
            if let Some(quant) = quant {
                encoder.set_buffer(7, Some(quant.keys.scales().buffer()), 0);
                encoder.set_buffer(8, Some(quant.values.scales().buffer()), 0);
            } else {
                set_bytes(encoder, 7, &[window_u32]);
            }
            if let Some(tree) = &tree {
                set_bytes(encoder, 8, &tree_attention_bytes(tree, len - rows, start)?);
            }
            crate::metal_backend::profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(u64::from(kv_heads_u32), u64::from(blocks_u32), 1),
                MTLSize::new(
                    32,
                    to_u64(gqa, "attention rows gqa")?,
                    to_u64(chunk, "attention rows chunk")?,
                ),
            );
            crate::metal_backend::post_dispatch_barrier(encoder);

            encoder.set_compute_pipeline_state(pass2);
            encoder.set_buffer(0, Some(partials.tensor().buffer()), 0);
            encoder.set_buffer(1, Some(sums.tensor().buffer()), 0);
            encoder.set_buffer(2, Some(maxs.tensor().buffer()), 0);
            encoder.set_buffer(3, Some(out_rows), row_offset);
            set_bytes(encoder, 4, &[blocks_u32]);
            crate::metal_backend::profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(to_u64(q_heads * chunk, "attention rows slots")?, 1, 1),
                MTLSize::new(32, 32, 1),
            );
            crate::metal_backend::post_dispatch_barrier(encoder);
            start += chunk;
        }
        Ok(())
    }

    /// Scope of the NAX prefix (flag aside): d128/d256 with real GQA, dense bf16
    /// KV without window or sinks, non-empty prefix (`1 < rows < len`),
    /// length ≥ the 2-pass threshold and ≥ `verify_rows_nax_min_len`, `u32`
    /// indices for the scalar kernels. At one row, the 2-pass (bandwidth-limited)
    /// stays faster.
    pub(super) fn rows_nax_eligible(&self, rows: usize, window: Option<usize>) -> bool {
        let len = self.stored_len();
        let (q_heads, kv_heads, head_dim) = (self.q_heads(), self.kv_heads(), self.head_dim());
        rows > 1
            && rows < len
            && window.is_none()
            && self.quant().is_none()
            && !self.has_sinks()
            && self.keys().element() == GpuElement::Bf16
            && matches!(head_dim, 128 | 256)
            && kv_heads > 0
            && q_heads > kv_heads
            && q_heads % kv_heads == 0
            && sdpa_2pass_enabled()
            && flash_sdpa_enabled()
            && len - rows + 1 >= sdpa_2pass_min_len()
            && len >= crate::runtime_flags::verify_rows_nax_min_len()
            && rows_nax_indices_fit(
                len,
                rows,
                q_heads,
                kv_heads,
                head_dim,
                crate::runtime_flags::verify_rows_nax_blocks(),
            )
    }

    /// Attention of the last `rows` rows through the NAX: the prefix
    /// `[0, len − rows)` as split-K over the batch dimension (Q packed as bf16),
    /// the diagonal (rows of the round, causal) and the block merge by
    /// `rows_nax_reduce`. Scope checked by the caller
    /// ([`Self::rows_nax_eligible`]). The remainder of the prefix (see
    /// `rows_nax_layout`) is dispatched separately.
    ///
    /// # Errors
    ///
    /// Returns an error if `rows` is not in `[1, len)`, if the KV is not bf16, or
    /// if a dimension or a kernel index overflows.
    pub(super) fn encode_attention_rows_nax(
        &self,
        encoder: &ComputeCommandEncoderRef,
        nax: &RowsNax,
        q_rows: &BufferRef,
        out_rows: &BufferRef,
        rows: usize,
    ) -> Result<()> {
        let len = self.stored_len();
        if rows == 0 || rows >= len || self.keys().element() != GpuElement::Bf16 {
            return Err(InferError::Dimension(format!(
                "attention rows NAX: rows={rows} outside [1, len={len}) or KV not bf16"
            )));
        }
        let tree = crate::metal_backend::verify_tree();
        if tree.is_some() != nax.tree {
            return Err(InferError::Config(
                "attention rows NAX: tree variant and installed tree disagree".to_string(),
            ));
        }
        if let Some(tree) = &tree {
            tree.check_rows(rows, "attention rows NAX")?;
        }
        let (q_heads, kv_heads, head_dim) = (self.q_heads(), self.kv_heads(), self.head_dim());
        let gqa = q_heads / kv_heads.max(1);
        let q_dim = q_heads * head_dim;
        let kv_dim = self.kv_dim();
        let target_blocks = crate::runtime_flags::verify_rows_nax_blocks();
        if !rows_nax_indices_fit(len, rows, q_heads, kv_heads, head_dim, target_blocks) {
            return Err(InferError::Dimension(format!(
                "attention rows NAX: indices out of u32 range (len={len}, rows={rows})"
            )));
        }
        let prefix = len - rows;
        let (block_len, full, rem, blocks) = rows_nax_layout(prefix, target_blocks);
        let overflow = || InferError::Dimension("attention rows NAX overflows".to_string());
        let q_cells = rows.checked_mul(q_dim).ok_or_else(overflow)?;
        let lse_cells = blocks.checked_mul(rows * q_heads).ok_or_else(overflow)?;
        let partial_cells = q_cells.checked_mul(blocks).ok_or_else(overflow)?;
        // NOTE: the leases are returned on return, before the commit. This is
        // safe only because any reuse follows in the same encoder, behind the
        // end-of-dispatch barrier (`post_dispatch_barrier`).
        let packed = self.scratch().lease(q_cells, GpuElement::Bf16)?;
        let partials = self.scratch().lease(partial_cells, GpuElement::F32)?;
        let lse = self.scratch().lease(lse_cells, GpuElement::F32)?;
        let dims = [
            to_u32(q_heads, "rows NAX q_heads")?,
            to_u32(kv_heads, "rows NAX kv_heads")?,
            to_u32(rows, "rows NAX rows")?,
        ];
        encoder.set_compute_pipeline_state(&nax.pack_q);
        encoder.set_buffer(0, Some(q_rows), 0);
        encoder.set_buffer(1, Some(packed.tensor().buffer()), 0);
        set_bytes(encoder, 2, &dims);
        let width = nax.pack_q.thread_execution_width().max(1);
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_threads(
            MTLSize::new(to_u64(q_cells, "rows NAX q")?, 1, 1),
            MTLSize::new(width, 1, 1),
        );
        crate::metal_backend::post_dispatch_barrier(encoder);

        let (keys, values) = (self.keys().buffer(), self.values().buffer());
        // Full block then remainder: `(first block, blocks, keys per block)`.
        for (first, batches, block) in [(0, full, block_len), (full, 1, rem)] {
            if batches == 0 || block == 0 {
                continue;
            }
            let kv_offset =
                byte_offset(first * block_len * kv_dim, GpuElement::Bf16, "rows NAX kv")?;
            let buffers = crate::metal_backend::NaxRowsBuffers {
                q: packed.tensor().buffer(),
                keys: (keys, kv_offset),
                values: (values, kv_offset),
                out: (
                    partials.tensor().buffer(),
                    byte_offset(first * q_cells, GpuElement::F32, "rows NAX out")?,
                ),
                lse: (
                    lse.tensor().buffer(),
                    byte_offset(first * rows * q_heads, GpuElement::F32, "rows NAX lse")?,
                ),
            };
            nax.nax.encode(
                encoder,
                &buffers,
                crate::metal_backend::NaxRowsDispatch {
                    kv_heads,
                    q_rows: gqa * rows,
                    block_len: block,
                    batches,
                },
            )?;
        }

        let dims = [
            to_u32(q_heads, "rows NAX q_heads")?,
            to_u32(kv_heads, "rows NAX kv_heads")?,
            to_u32(prefix, "rows NAX prefix")?,
            to_u32(blocks, "rows NAX blocks")?,
        ];
        encoder.set_compute_pipeline_state(&nax.reduce);
        encoder.set_buffer(0, Some(q_rows), 0);
        encoder.set_buffer(1, Some(keys), 0);
        encoder.set_buffer(2, Some(values), 0);
        encoder.set_buffer(3, Some(partials.tensor().buffer()), 0);
        encoder.set_buffer(4, Some(lse.tensor().buffer()), 0);
        encoder.set_buffer(5, Some(out_rows), 0);
        set_bytes(encoder, 6, &dims);
        if let Some(tree) = &tree {
            set_bytes(encoder, 7, &tree_attention_bytes(tree, prefix, 0)?);
        }
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(u64::from(dims[0]), to_u64(rows, "rows NAX rows")?, 1),
            MTLSize::new(to_u64(head_dim, "rows NAX head_dim")?, 1, 1),
        );
        crate::metal_backend::post_dispatch_barrier(encoder);
        Ok(())
    }
}

/// Diagnostic: `SARAGOSSA_RUST_FULL_ROWS_GROUP=n` bounds the rows per threadgroup
/// of the row-wise 2-pass (1 = one dispatch per row, like the legacy loop).
pub(super) fn rows_group_override() -> Option<usize> {
    static VALUE: OnceLock<Option<usize>> = OnceLock::new();
    *VALUE.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_FULL_ROWS_GROUP")
            .and_then(|value| value.parse().ok())
            .filter(|rows| *rows > 0)
    })
}

fn to_u64(value: usize, label: &str) -> Result<u64> {
    u64::try_from(value).map_err(|_| InferError::Dimension(format!("{label} out of u64 range")))
}

fn set_bytes<T: Copy>(encoder: &ComputeCommandEncoderRef, index: u64, values: &[T]) {
    encoder.set_bytes(
        index,
        std::mem::size_of_val(values) as u64,
        values.as_ptr().cast::<c_void>(),
    );
}

#[cfg(test)]
#[test]
fn flash_rows_rejects_insufficient_threadgroup_limit() -> Result<()> {
    let Some(state) = super::tests::try_state()? else {
        return Ok(());
    };
    let limited = crate::metal_backend::tests::limited_threadgroup_pipeline(state.device())?;
    let mut kernels = compile_rows_kernels(state.device(), false)?;
    kernels.flash_rows = limited.clone();
    kernels.flash_rows_d256 = limited.clone();
    kernels.flash_rows_bf16 = limited.clone();
    kernels.flash_rows_d256_bf16 = limited;
    for head_dim in [128, 256] {
        for format in [KvFormat::F32, KvFormat::Bf16] {
            let mut kv = state.full_attention_format_for_test(2, 1, 1, head_dim, format)?;
            kv.seed(&vec![0.0; head_dim], &vec![0.0; head_dim], 1)?;
            let buffer = state.scratch().lease(head_dim, GpuElement::F32)?;
            let cb = state.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            let buf = buffer.tensor().buffer();
            let result =
                kv.encode_attention_decode_rows_chunked(enc, &kernels, buf, buf, 1, None, None);
            enc.end_encoding();
            assert!(
                matches!(result, Err(InferError::Metal(message)) if message.contains("1024") && message.contains("512"))
            );
        }
    }
    Ok(())
}
