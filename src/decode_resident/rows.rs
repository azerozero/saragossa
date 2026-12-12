//! Chemin full-attn « en lignes » fusionné (vérification MTP, position hôte).
//!
//! Pour `rows` positions contiguës, le RoPE (Q puis K), l'append KV (K puis V)
//! et l'attention tiennent chacun en UN dispatch au lieu d'un par ligne. Le
//! kernel 2-passes en lignes lit chaque bloc KV une fois pour `gqa × rows`
//! simdgroups (le L1 sert les relectures), là où la boucle par ligne relisait
//! tout le KV par ligne. Les kernels reprennent l'arithmétique des kernels
//! mono-ligne (même ordre d'accumulation) : résultats bit-identiques sans
//! fenêtre, prouvés par `full_attn_rows_fused_matches_row_loop` (tests). Avec
//! fenêtre (drafter DFlash), flash/2-passes et split-K se choisissent sur la
//! longueur effective de chaque ligne : l'ordre de réduction diffère du naïf
//! (écart ≤ 2e-8, `full_attn_rows_windowed_matches_naive_and_cpu`).
//! Sur KV bf16 dense, à partir de 2 lignes et de 16k de contexte, le préfixe
//! passe par défaut par le NAX du prefill (`SARAGOSSA_RUST_VERIFY_ROWS_NAX=0`
//! pour l'écarter) : Q en bf16, plus bit-identique à la boucle par ligne
//! (écart ≤ 2,3e-5 à l'oracle CPU, `verify_rows_nax_matches_cpu_oracle`).

use super::attention::FullAttentionMetalState;
use super::gpu_position::to_u32;
use super::kernels::compile_kernel;
use super::utils::{
    byte_offset, flash_sdpa_enabled, sdpa_2pass_blocks, sdpa_2pass_enabled, sdpa_2pass_min_len,
};
use super::*;
use crate::metal_backend::VerifyTree;
use std::rc::Rc;

/// Source compilée deux fois : `KV_T` → `float`/`bfloat`, `SUFFIX` → `f32`/`bf16`.
/// Le kernel RoPE en lignes (f32 seul) n'est pris que dans la variante f32.
const ROWS_KERNELS_TEMPLATE: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
#ifdef TREE_ROWS
// Position virtuelle `v` d'une ligne d'arbre → ligne stockée : le préfixe
// `[0, root)` tel quel, puis le k-ième ancêtre du masque (ordre topologique,
// donc par profondeur croissante).
static inline uint tree_stored_row(uint v, uint root, uint mask) {
    if (v < root) { return v; }
    uint m = mask;
    for (uint k = v - root; k > 0u; --k) { m &= m - 1u; }
    return root + ctz(m);
}
#endif

// Flash single-pass en lignes : threadgroup (q_head, ligne), len = dims.w + ligne.
kernel void attention_decode_flash_rows_SUFFIX(
    device const float* q [[buffer(0)]],
    device const KV_T* keys [[buffer(1)]],
    device const KV_T* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant uint& window [[buffer(5)]],
#ifdef TREE_ROWS
    // Arbre (vérification DFlash) : tree[0] = ligne stockée de la racine,
    // tree[1] = première ligne du chunk, tree[2 + ligne] = masque d'ancêtres.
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
    // Arbre : la ligne voit le préfixe puis son chemin (racine comprise),
    // parcourus en positions virtuelles contiguës comme le pas AR du chemin :
    // même affectation clé → simdgroup, donc mêmes bits.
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
    // Fenêtre glissante (`window` > 0) : la ligne n'attend que ses `window`
    // dernières positions, début propre à chaque ligne.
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

// Append de `p.z` cellules : `out[i] = in[row * p.y + col]`, `cols = p.x`.
// `out` est lié à l'offset de la première ligne KV cible (lignes contiguës).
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

// rms_norm par tête + RoPE de `rows` lignes : threadgroup (tête, ligne), position
// `dims.w + ligne`, strides d'entrée/sortie en éléments (`strides.x`, `strides.y`).
kernel void rms_norm_rope_heads_decode_rows_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant float4& params [[buffer(4)]],
    device const float* inv_freq [[buffer(5)]],
    constant uint2& strides [[buffer(6)]],
#ifdef TREE_ROWS
    // Arbre : la ligne tourne à `dims.w + profondeur` (frères à la même position).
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
    // `params.z` non nul : tête sans QK-norm (Llama, Mistral), rotation seule,
    // x × 1 × 1 exact ; `weight` est alors un tampon lié mais jamais utile.
    // Drapeau uniforme sur le threadgroup : la réduction et ses barrières sont
    // sautées d'un bloc, l'ordre arithmétique de la branche normée est inchangé.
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
    // Gemma proportional sépare les partenaires sur la tête entière ;
    // Qwen partiel conserve la demi-tranche rotative.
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
            // Fast-math peut contracter first*c - second*s en FMA ;
            // cet écart est admis sous la porte CPU de 1e-5.
            value = (col < pair_offset) ? (first * c - second * s) : (first * s + second * c);
        }
        out[start + col] = value;
    }
}
"#;

/// Source compilée par `head_dim` (`DHEAD` → `128`/`256`) et dtype KV : 2-passes en
/// lignes et flash en lignes spécialisé (boucles déroulées sur `HEAD_DIM / 32`
/// éléments par lane, comme `attention_decode_flash_d256_*`).
const ROWS_HEAD_KERNELS_TEMPLATE: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
#ifdef TREE_ROWS
// Position virtuelle `v` d'une ligne d'arbre → ligne stockée : le préfixe
// `[0, root)` tel quel, puis le k-ième ancêtre du masque (ordre topologique,
// donc par profondeur croissante).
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
    // Arbre (vérification DFlash) : tree[0] = ligne stockée de la racine,
    // tree[1] = première ligne du chunk, tree[2 + ligne] = masque d'ancêtres.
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
    // Arbre : la ligne voit le préfixe puis son chemin (racine comprise),
    // parcourus en positions virtuelles contiguës comme le pas AR du chemin :
    // même affectation clé → simdgroup, donc mêmes bits.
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
    // Fenêtre glissante (`window` > 0) : la ligne n'attend que ses `window`
    // dernières positions, début propre à chaque ligne.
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

// 2-passes split-K en lignes, passe 1 : threadgroup (32, gqa, lignes) par
// (kv_head, bloc) ; la ligne `row` attend sur `dims.z + row` positions. Les
// partiels sont indexés par `slot = row * q_heads + q_head`, lisibles tels
// quels par la passe 2 mono-ligne dispatchée sur `q_heads × lignes`.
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
    // Fenêtre glissante (`window` > 0) : début propre à chaque ligne, les blocs
    // split-K partitionnent `[start, len)` au lieu de `[0, len)`.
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
        // Position virtuelle `i` → ligne stockée (préfixe, puis chemin).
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
        // Sous arbre, les pointeurs sont recalculés par position virtuelle.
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

/// Noyaux scalaires autour du préfixe NAX en lignes (KV bf16, `DHEAD` → 128/256).
const ROWS_NAX_KERNELS_TEMPLATE: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Q f32 `[ligne][q_head][d]` → bf16 `[kv_head][ligne·gqa + h][d]`, où
// `q_head = kv_head·gqa + h` : une tuile NAX par tête KV. dims = (q_heads, kv_heads, lignes).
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

// Threadgroup (q_head, ligne), un thread par composante : la diagonale
// `[prefix, prefix + ligne]` en scalaire (Q f32), puis fusion en ligne des
// `blocks` partiels NAX (sortie normalisée, LSE en log naturel) :
// `out = Σ exp(lse_b − M)·O_b / Σ exp(lse_b − M)`, exact quand chaque bloc
// est non vide. dims = (q_heads, kv_heads, prefix, blocks).
kernel void rows_nax_reduce_dDHEAD(
    device const float* q [[buffer(0)]],
    device const bfloat* keys [[buffer(1)]],
    device const bfloat* values [[buffer(2)]],
    device const float* partials [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
#ifdef TREE_ROWS
    // Arbre : tree[2 + ligne] = masque d'ancêtres (tree[0], tree[1] inutilisés).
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
        // Uniforme sur le threadgroup (ligne et position partagées) : les
        // barrières de la boucle restent atteintes par tous.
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

/// Chemin NAX en lignes d'une `head_dim` : NAX du prefill et ses deux noyaux
/// scalaires (packing de Q, diagonale + fusion).
#[derive(Debug)]
pub(super) struct RowsNax {
    nax: crate::metal_backend::NaxRowsAttention,
    pack_q: ComputePipelineState,
    reduce: ComputePipelineState,
    /// Réduction compilée en variante arbre (`TREE_ROWS`).
    tree: bool,
}

impl RowsNax {
    /// `Ok(None)` si le NAX ne compile pas pour cette forme (repli 2-passes).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si les noyaux scalaires ne compilent pas.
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
            return Err(InferError::Metal("rows NAX: pipelines absents".to_string()));
        };
        Ok(Some(Self {
            nax,
            pack_q,
            reduce,
            tree,
        }))
    }
}

/// Pipelines du chemin en lignes, compilés au premier usage (hors MTP : aucun coût).
#[derive(Debug)]
pub(super) struct RowsKernels {
    /// Flash en lignes générique (`head_dim ≤ 256`, multiple de 32), par dtype KV.
    flash_rows: ComputePipelineState,
    flash_rows_bf16: ComputePipelineState,
    /// Flash en lignes spécialisé d256, par dtype KV.
    flash_rows_d256: ComputePipelineState,
    flash_rows_d256_bf16: ComputePipelineState,
    /// 2-passes en lignes (passe 1), par `head_dim` puis dtype KV.
    two_pass_rows_d128: ComputePipelineState,
    two_pass_rows_d128_bf16: ComputePipelineState,
    two_pass_rows_d256: ComputePipelineState,
    two_pass_rows_d256_bf16: ComputePipelineState,
    rope_rows: ComputePipelineState,
    copy_rows: ComputePipelineState,
    copy_rows_bf16: ComputePipelineState,
    /// Préfixe NAX (`SARAGOSSA_RUST_VERIFY_ROWS_NAX`, défaut ON), compilé au
    /// premier usage de chaque `head_dim` (`None` : NAX indisponible).
    device: Device,
    nax_d128: OnceLock<Option<RowsNax>>,
    nax_d256: OnceLock<Option<RowsNax>>,
    /// Variante arbre (`TREE_ROWS`) : masque d'ancêtres et RoPE par profondeur.
    tree: bool,
    /// Variante arbre de ces kernels, compilée au premier arbre installé
    /// ([`crate::metal_backend::install_verify_tree_scope`]).
    tree_variant: OnceLock<Box<RowsKernels>>,
}

impl RowsKernels {
    /// Chemin NAX de `head_dim`, compilé à la première demande.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si les noyaux scalaires ne compilent pas.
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
            eprintln!("attention NAX en lignes d{head_dim} indisponible : repli 2-passes");
        }
        Ok(cell.get_or_init(|| nax).as_ref())
    }

    /// Kernels à utiliser pour un encodage : la variante arbre si un arbre est
    /// installé sur ce thread (rendu avec), sinon `self` inchangé.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la variante arbre ne compile pas.
    fn select(&self) -> Result<(&Self, Option<Rc<VerifyTree>>)> {
        let Some(tree) = crate::metal_backend::verify_tree() else {
            return Ok((self, None));
        };
        Ok((self.tree_variant()?, Some(tree)))
    }

    /// Variante arbre de ces kernels (`self` s'il l'est déjà), compilée à la
    /// première demande.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la variante arbre ne compile pas.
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

/// `#define TREE_ROWS` en tête de source pour la variante arbre ; rien sinon
/// (source historique inchangée).
fn tree_define(tree: bool) -> String {
    if tree {
        "#define TREE_ROWS 1\n".to_string()
    } else {
        String::new()
    }
}

/// Données d'arbre d'un dispatch d'attention : `[racine stockée, première ligne
/// du chunk, masques…]` (cf. `tree` des kernels `TREE_ROWS`).
fn tree_attention_bytes(tree: &VerifyTree, base: usize, first_row: usize) -> Result<Vec<u32>> {
    let mut bytes = Vec::with_capacity(tree.rows() + 2);
    bytes.push(to_u32(base, "attention arbre base")?);
    bytes.push(to_u32(first_row, "attention arbre ligne")?);
    bytes.extend_from_slice(tree.masks());
    Ok(bytes)
}

/// Découpage split-K du préfixe : `(clés par bloc, blocs pleins, reste, blocs)`.
/// Les blocs font `⌈préfixe / cible⌉` clés arrondies à 32 ; le reste forme un
/// dernier bloc.
fn rows_nax_layout(prefix: usize, target_blocks: usize) -> (usize, usize, usize, usize) {
    let block_len = prefix
        .div_ceil(target_blocks.max(1))
        .max(1)
        .next_multiple_of(32);
    let (full, rem) = (prefix / block_len, prefix % block_len);
    (block_len, full, rem, full + usize::from(rem > 0))
}

/// Les noyaux scalaires indexent K/V (`position·kv_dim`) et les partiels
/// (`cellule·d`) en `uint` : refus du NAX dès qu'un de ces indices sortirait
/// de `u32` (le 2-passes prend le relais).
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

/// Compile les kernels en lignes, historiques ou variante arbre (`tree`).
///
/// # Errors
///
/// Renvoie une erreur si un kernel ne compile pas.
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
    /// Compile d'avance les kernels en lignes de la vérification en arbre (et
    /// leur NAX pour `head_dims` si le NAX en lignes est actif) : hors de tout
    /// encodeur ouvert, pour ne pas payer la compilation au premier tour.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si un kernel ne compile pas.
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

    /// rms_norm par tête + RoPE de `rows` lignes en un dispatch : la ligne `row`
    /// lit `input[input_offset + row·input_stride ..]`, tourne à `position + row`
    /// et écrit `output[row·output_stride ..]` (strides en éléments f32).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si une dimension déborde `u32` ou si les kernels ne compilent pas.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror des paramètres rms_norm+RoPE (dims + position + fréquences) et strides"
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
            tree.check_rows(rows, "RoPE en lignes")?;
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
    /// Le chemin en lignes couvre les KV denses sous flash SDPA, `head_dim ≤ 256`
    /// multiple de 32 (le 2-passes exige en plus `head_dim` 128/256 et une GQA
    /// réelle, sinon le flash en lignes prend le relais quelle que soit la
    /// longueur). Un KV quantifié (d128/d256 par construction) passe toujours
    /// par le 2-passes en lignes, comme son chemin mono-ligne.
    /// La vérification en arbre (DFlash) passe uniquement par le chemin en
    /// lignes fusionné sur KV dense sans sinks : seuls ces kernels ont une
    /// variante masquée par ancêtres.
    #[cfg(any(feature = "devtools", test))]
    pub(crate) fn verify_tree_supported(&self) -> bool {
        self.rows_fused_supported()
            && super::utils::full_rows_fused_enabled()
            && self.quant().is_none()
            && !self.has_sinks()
    }

    pub(super) fn rows_fused_supported(&self) -> bool {
        // Arène bornée (couche glissante à sinks) : fenêtre non nulle, hors
        // du chemin en lignes.
        self.len() == self.stored_len()
            && flash_sdpa_enabled()
            && self.head_dim() <= 256
            && self.head_dim().is_multiple_of(32)
    }

    /// Exception réservée au drafter : la translation conserve pour chaque
    /// ligne min(N, W), donc les mêmes SIMD, partitions split-K et chunks.
    /// Le prédicat partagé avec la cible reste inchangé.
    pub(super) fn dflash_rows_supported(&self, window: Option<usize>) -> bool {
        window.is_some_and(|w| w > 0)
            && self.dflash_dense_unadopted()
            && flash_sdpa_enabled()
            && self.head_dim() <= 256
            && self.head_dim().is_multiple_of(32)
    }

    /// Append des `rows` K puis V (lignes contiguës à partir de `len`) en deux
    /// dispatches ; `k_buf`/`v_buf` sont lus à `offset + row·stride` (éléments).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la capacité est dépassée ou si une dimension déborde.
    #[expect(
        clippy::too_many_arguments,
        reason = "encodage Metal: buffers K/V, offsets et strides sources, lignes"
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
        // Capacité vérifiée AVANT tout encodage : rien n'est lié ni dispatché hors
        // du KV (le `advance_len` final ne fait que consommer les lignes).
        let fits = self
            .stored_len()
            .checked_add(rows)
            .is_some_and(|next| next <= self.capacity());
        if rows == 0 || !fits {
            return Err(InferError::Dimension(format!(
                "append KV rows: {} + {rows} lignes hors capacité {}",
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
            .ok_or_else(|| InferError::Dimension("append KV rows déborde".to_string()))?;
        let element = self.keys().element();
        let pipeline = match element {
            GpuElement::F32 => &kernels.copy_rows,
            GpuElement::Bf16 => &kernels.copy_rows_bf16,
            GpuElement::U32 | GpuElement::U8 => {
                return Err(InferError::Metal(format!(
                    "append KV rows vers un buffer {element:?} invalide"
                )));
            }
        };
        let base = self
            .stored_len()
            .checked_mul(kv_dim)
            .ok_or_else(|| InferError::Dimension("append KV rows offset déborde".to_string()))?;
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

    /// Attention des `rows` dernières lignes appendues : la ligne `row` (requête
    /// `q_rows[row·q_dim ..]`) attend sur `len - rows + row + 1` positions et écrit
    /// `out_rows[row·q_dim ..]`. 2-passes en lignes dès `len ≥ seuil` (chunks de
    /// lignes bornés par le threadgroup), flash en lignes sinon. Avec une fenêtre
    /// glissante `window`, la ligne de longueur `l` n'attend que les positions
    /// `[max(0, l − window), l)` (KV dense non borné : positions absolues).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `rows > len`, si le KV n'est pas f32/bf16, si une
    /// fenêtre est nulle ou demandée sur un KV quantifié, ou si une dimension déborde.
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

    /// Chemin historique de [`Self::encode_attention_decode_rows`] (flash ou
    /// 2-passes en lignes, jamais le NAX) ; `max_rows_per_group` borne les
    /// lignes par threadgroup du 2-passes (tests : chunks forcés).
    #[expect(
        clippy::too_many_arguments,
        reason = "encodage Metal: buffers Q/sortie, lignes, fenêtre et découpage"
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
                "attention rows: rows={rows} hors [1, len={len}]"
            )));
        }
        // Longueurs locales pour les adresses, fenêtre inchangée : si la base
        // dépasse N-W, min(longueur locale, W) ne serait plus celle du KV plein.
        if self.len() != len {
            self.check_dflash_window(self.len() - rows, window)?;
            if !self.dflash_rows_supported(window) {
                return Err(InferError::Config(
                    "attention rows: base hors périmètre drafter".to_string(),
                ));
            }
        }
        let (kernels, tree) = kernels.select()?;
        if let Some(tree) = &tree {
            tree.check_rows(rows, "attention en lignes")?;
            // Le 2-passes quantifié et la fenêtre n'ont pas de variante arbre.
            if self.quant().is_some() || window.is_some() {
                return Err(InferError::Config(
                    "attention en lignes arbre sur KV quantifié ou fenêtré non supportée"
                        .to_string(),
                ));
            }
        }
        // Les kernels en lignes n'ont pas de variante avec sink : refus
        // explicite plutôt qu'une attention fausse (MTP, DFlash, prefill résident).
        if self.has_sinks() {
            return Err(InferError::Config(
                "attention en lignes avec sinks non supportée".to_string(),
            ));
        }
        let (q_heads, kv_heads, head_dim) = (self.q_heads(), self.kv_heads(), self.head_dim());
        let gqa = q_heads / kv_heads.max(1);
        let len0 = len - rows + 1;
        let element = self.keys().element();
        let q_dim = q_heads * head_dim;
        // Même choix flash/2-passes que `encode_attention_decode_dims`, évalué sur la
        // longueur de la DERNIÈRE ligne du chunk (toujours 2-passes si quantifié).
        let quant = self.quant();
        // Fenêtre → `u32` lu par les kernels (0 = sans fenêtre). Le 2-passes
        // quantifié n'a pas de borne basse : refus plutôt qu'une attention fausse.
        let window_u32 = match window {
            None => 0,
            Some(0) => {
                return Err(InferError::Dimension(
                    "attention rows: fenêtre nulle".to_string(),
                ));
            }
            Some(_) if quant.is_some() => {
                return Err(InferError::Config(
                    "attention rows fenêtrée sur KV quantifié non supportée".to_string(),
                ));
            }
            Some(window) => to_u32(window, "attention rows window")?,
        };
        // Longueur réellement lue par une ligne : c'est elle qui choisit le kernel
        // et la grille split-K, comme pour un KV de cette longueur.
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
        // `None` pour un KV quantifié : `two_pass_for` exclut alors le flash.
        let flash = match (element, head_dim == 256) {
            (GpuElement::F32, true) => Some(&kernels.flash_rows_d256),
            (GpuElement::F32, false) => Some(&kernels.flash_rows),
            (GpuElement::Bf16, true) => Some(&kernels.flash_rows_d256_bf16),
            (GpuElement::Bf16, false) => Some(&kernels.flash_rows_bf16),
            (GpuElement::U8, _) if quant.is_some() => None,
            (GpuElement::U32 | GpuElement::U8, _) => {
                return Err(InferError::Metal(format!(
                    "attention rows sur KV {element:?} invalide"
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
                    "attention rows 2pass sur KV {element:?} invalide"
                )));
            }
        };
        let pass2 = if head_dim == 128 {
            self.attention_2pass_2_d128()
        } else {
            self.attention_2pass_2()
        };
        // Sous un arbre, une ligne lit le préfixe puis son chemin : sa longueur
        // est `préfixe + profondeur + 1`, celle du pas AR de ce chemin (kernel et
        // blocs choisis dessus), pas sa position stockée.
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
                    InferError::Metal("attention rows: flash sur KV quantifié".to_string())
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
                    InferError::Dimension("attention rows reduce déborde".to_string())
                })?;
            let partial_cells = reduce_cells.checked_mul(head_dim).ok_or_else(|| {
                InferError::Dimension("attention rows partials débordent".to_string())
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

    /// Périmètre du préfixe NAX (hors flag) : d128/d256 en GQA réelle, KV bf16
    /// dense sans fenêtre ni sinks, préfixe non vide (`1 < rows < len`),
    /// longueur ≥ seuil du 2-passes et ≥ `verify_rows_nax_min_len`, indices
    /// `u32` des noyaux scalaires. À
    /// une ligne, le 2-passes (limité par la bande passante) reste plus rapide.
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

    /// Attention des `rows` dernières lignes par le NAX : le préfixe
    /// `[0, len − rows)` en split-K sur la dimension batch (Q packé en bf16),
    /// la diagonale (lignes du tour, causale) et la fusion des blocs par
    /// `rows_nax_reduce`. Périmètre vérifié par l'appelant
    /// ([`Self::rows_nax_eligible`]). Le reste du préfixe (voir
    /// `rows_nax_layout`) est dispatché à part.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `rows` n'est pas dans `[1, len)`, si le KV n'est pas
    /// bf16, ou si une dimension ou un indice des noyaux déborde.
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
                "attention rows NAX: rows={rows} hors [1, len={len}) ou KV non bf16"
            )));
        }
        let tree = crate::metal_backend::verify_tree();
        if tree.is_some() != nax.tree {
            return Err(InferError::Config(
                "attention rows NAX: variante arbre et arbre installé divergent".to_string(),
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
                "attention rows NAX: indices hors u32 (len={len}, rows={rows})"
            )));
        }
        let prefix = len - rows;
        let (block_len, full, rem, blocks) = rows_nax_layout(prefix, target_blocks);
        let overflow = || InferError::Dimension("attention rows NAX déborde".to_string());
        let q_cells = rows.checked_mul(q_dim).ok_or_else(overflow)?;
        let lse_cells = blocks.checked_mul(rows * q_heads).ok_or_else(overflow)?;
        let partial_cells = q_cells.checked_mul(blocks).ok_or_else(overflow)?;
        // NOTE: les baux sont rendus au retour, avant le commit : c'est sûr
        // seulement parce que tout réemploi suit dans le même encodeur,
        // derrière la barrière de fin de dispatch (`post_dispatch_barrier`).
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
        // Bloc plein puis reste : `(premier bloc, blocs, clés par bloc)`.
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

/// Diagnostic : `SARAGOSSA_RUST_FULL_ROWS_GROUP=n` borne les lignes par threadgroup
/// du 2-passes en lignes (1 = un dispatch par ligne, comme la boucle historique).
pub(super) fn rows_group_override() -> Option<usize> {
    static VALUE: OnceLock<Option<usize>> = OnceLock::new();
    *VALUE.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_FULL_ROWS_GROUP")
            .and_then(|value| value.parse().ok())
            .filter(|rows| *rows > 0)
    })
}

fn to_u64(value: usize, label: &str) -> Result<u64> {
    u64::try_from(value).map_err(|_| InferError::Dimension(format!("{label} hors u64")))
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
