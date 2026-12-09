//! Decode et prefill Metal des couches V d'Olala (attention TPA différentielle).
//!
//! Une passe de `T` tokens (1 en decode) par couche : une projection fusionnée
//! (`c_q`, `W_A`/`W_B` de K et V, `shift_proj`, `lambda_proj`, `gate_proj`),
//! normes et token shift, attention causale à softcap sur un anneau KV bf16 de
//! `W + T_max` lignes (fenêtre glissante `[pos − W, pos]`, sans borne de
//! longueur ; le K/V d'une passe est écrit avant l'attention), combinaison
//! différentielle et gate, puis `mixer_proj`. Chaque kernel transcrit l'ordre
//! des opérations f32 de la référence CPU (`src/olala_ref/attention.rs`) :
//! sommes séquentielles, contraction FMA coupée, arrondis bf16 de `q`/`k`/`v`
//! et de la sortie d'attention aux mêmes endroits.
//!
//! Ces kernels exacts restent l'oracle (`SARAGOSSA_OLALA_EXACT=1`). Le défaut
//! ([`OlalaFast::DEFAULT`]) prend les poids denses bf16 par le qmv bf16 et
//! des réorganisations, identiques au bit à l'exact ; attention en softmax en
//! ligne et sommes en arbre restent hors défaut (tolérances v3 non tenues,
//! voir `corpus_tests.rs`), disponibles par `SARAGOSSA_OLALA_FAST`.
//!
//! Les couches M (Mamba-3 MIMO) passent par [`mamba::OlalaMambaMetal`], les
//! géodésiques et le MoE par [`moe::OlalaMoeMetal`] ;
//! [`block::OlalaBlocksMetal`] enchaîne mélangeur et fin de bloc sur GPU sans
//! relecture intermédiaire ; [`session::OlalaSession`] y ajoute embeddings,
//! lm_head et sampling dans le même command buffer.

mod block;
#[cfg(test)]
mod corpus_tests;
mod mamba;
mod moe;
mod quant;
#[cfg(test)]
mod quant_tests;
mod session;
#[cfg(test)]
mod session_tests;
#[cfg(test)]
mod tests;

pub(crate) use session::{OlalaSampling, OlalaSession, OlalaStateMode};

/// Leviers des kernels rapides, chacun avec son oracle exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OlalaFast {
    /// Poids denses bf16 exacts par le qmv bf16, au prefill comme au decode.
    pub(crate) weights: bool,
    /// Attention à softcap en softmax en ligne.
    pub(crate) attention: bool,
    /// Sommes en arbre ou par simdgroup : géodésiques, routeur, experts,
    /// sortie MIMO ; experts regroupés par expert au prefill.
    pub(crate) reductions: bool,
    /// Réorganisations identiques au bit aux kernels exacts : logits du
    /// routeur répartis sur plusieurs threadgroups (somme séquentielle) et
    /// top-k par `simd_max`, sortie des experts en un thread par `(t, j, c)`,
    /// préparation Mamba en deux dispatchs, opérandes des sommes séquentielles
    /// des géodésiques et du softmax d'attention copiés d'abord en mémoire de
    /// threadgroup, `s·q_r` Mamba et géodésiques lus par float4, maximum et
    /// `exp` de l'attention en parallèle.
    pub(crate) reorg: bool,
}

impl OlalaFast {
    /// Tous les leviers.
    #[cfg(test)]
    pub(crate) const ALL: Self = Self {
        weights: true,
        attention: true,
        reductions: true,
        reorg: true,
    };
    /// Leviers par défaut : la configuration la plus rapide qui tient les
    /// tolérances v3 du corpus (`corpus_tests.rs`) : poids bf16 par le qmv
    /// bf16 et réorganisations, tous deux identiques au bit aux kernels
    /// exacts ; attention en ligne et sommes en arbre échouent v3 et restent
    /// hors défaut (`SARAGOSSA_OLALA_FAST`).
    pub(crate) const DEFAULT: Self = Self {
        weights: true,
        attention: false,
        reductions: false,
        reorg: true,
    };
    /// Kernels exacts, oracle.
    pub(crate) const EXACT: Self = Self {
        weights: false,
        attention: false,
        reductions: false,
        reorg: false,
    };

    /// Leviers des drapeaux : `SARAGOSSA_OLALA_EXACT=1`, sinon la liste de
    /// `SARAGOSSA_OLALA_FAST`, sinon [`Self::DEFAULT`].
    pub(crate) fn from_flags() -> Self {
        if crate::runtime_flags::olala_exact_kernels() {
            return Self::EXACT;
        }
        crate::runtime_flags::olala_fast_levers().map_or(
            Self::DEFAULT,
            |[weights, attention, reductions, reorg]| Self {
                weights,
                attention,
                reductions,
                reorg,
            },
        )
    }
}

#[cfg(test)]
use block::OlalaBlocksMetal;
#[cfg(test)]
use mamba::OlalaMambaMetal;

use metal::{
    Buffer, CommandQueue, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions,
    MTLSize,
};

use super::kernels::compile_kernels;
use crate::metal_backend::{
    commit_and_wait, post_dispatch_barrier, read_f32_buffer, EncoderEndGuard, MetalExecutor,
    MetalLinearWeightBuffers,
};
use crate::olala_ref::OlalaReference;
use crate::qwen_loader::olala::{OlalaAffine, OlalaCheckpoint, OlalaConfig, OlalaLayerKind};
use crate::{InferError, Result, Tensor};

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Arrondi au plus proche pair vers bf16 (`bf16_round` de la référence).
static inline float bf16r(float v) {
    uint b = as_type<uint>(v);
    b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    return as_type<float>(b);
}

// q : un threadgroup de `d` threads par (tête, ligne `t`). Norme RMS à gain
// `1 + w` (somme séquentielle), échelle `scaler[h]·ln(min(pos_t+1, W))`
// (`log_pos[t]`, calculé sur CPU), arrondi bf16.
kernel void olala_q_prep(
    device const float* proj [[buffer(0)]],
    device const float* gain [[buffer(1)]],
    device const float* scaler [[buffer(2)]],
    device float* q [[buffer(3)]],
    constant uint3& dims [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant float* log_pos [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint d = dims.x;
    const uint h = tg.x;
    const uint t = tg.y;
    proj += ulong(t) * dims.y;
    q += ulong(t) * dims.z * d;
    threadgroup float inv;
    if (tid == 0u) {
        float ss = 0.0f;
        for (uint c = 0u; c < d; ++c) {
            const float v = proj[h * d + c];
            ss += v * v;
        }
        inv = 1.0f / sqrt(ss / float(d) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = h * d + tid;
    const float s = scaler[h] * log_pos[t];
    q[i] = bf16r(((proj[i] * inv) * (1.0f + gain[tid])) * s);
}

// `(A·B)/R` brut de la tête KV `j` (K ou V selon les décalages) d'une ligne.
static inline float olala_tpa_raw(
    device const float* proj, uint a_off, uint b_off, uint j, uint rank, uint d, uint tid
) {
    #pragma METAL fp contract(off)
    float raw = 0.0f;
    for (uint r = 0u; r < rank; ++r) {
        raw += proj[a_off + j * rank + r] * proj[b_off + r * d + tid];
    }
    return raw / float(rank);
}

// K (tg.y pair) et V (tg.y impair) d'une tête KV `tg.x` à la ligne
// `t = tg.y / 2`, `d` threads : `(A·B)/R`, token shift `α·brut_{t-1} +
// (1-α)·brut_t` (absent à la position 0 ; le brut précédent est recalculé
// depuis la ligne `t - 1`, ou lu dans `prev` pour `t = 0`), norme RMS `1 + w`
// de K, arrondi bf16 écrit dans la ligne `(slot0 + t) % ring` de l'anneau KV.
// Le brut de la dernière ligne va dans `prev` pour un seul token, sinon dans
// `last` (copié dans `prev` après le dispatch : `prev` est encore lu).
kernel void olala_kv_prep(
    device const float* proj [[buffer(0)]],
    device const float* k_norm [[buffer(1)]],
    device float* prev [[buffer(2)]],
    device bfloat* keys [[buffer(3)]],
    device bfloat* values [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint4& tpa [[buffer(6)]],
    constant uint2& shift [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    constant uint4& rows [[buffer(9)]],
    device float* last [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint kv = dims.x;
    const uint rank = dims.y;
    const uint d = dims.z;
    const uint j = tg.x;
    const bool is_v = (tg.y & 1u) == 1u;
    const uint t = tg.y / 2u;
    const uint count = rows.x;
    const uint stride = rows.w;
    const uint a_off = is_v ? tpa.z : tpa.x;
    const uint b_off = is_v ? tpa.w : tpa.y;
    device const float* pr = proj + ulong(t) * stride;
    const float raw = olala_tpa_raw(pr, a_off, b_off, j, rank, d, tid);
    const uint cell = (is_v ? kv * d : 0u) + j * d + tid;
    float value = raw;
    // dims.w : la première ligne a un token précédent.
    if (t > 0u || dims.w != 0u) {
        const float before = t > 0u
            ? olala_tpa_raw(pr - stride, a_off, b_off, j, rank, d, tid)
            : prev[cell];
        const float al = 1.0f / (1.0f + exp(-pr[(is_v ? shift.y : shift.x) + j]));
        value = al * before + (1.0f - al) * raw;
    }
    if (t + 1u == count) {
        if (count == 1u) {
            prev[cell] = raw;
        } else {
            last[cell] = raw;
        }
    }
    const uint slot = (rows.y + t) % rows.z;
    const ulong row_off = ulong(slot) * kv * d + j * d + tid;
    if (is_v) {
        values[row_off] = bfloat(bf16r(value));
        return;
    }
    threadgroup float row[1024];
    threadgroup float inv;
    row[tid] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float ss = 0.0f;
        for (uint c = 0u; c < d; ++c) {
            ss += row[c] * row[c];
        }
        inv = 1.0f / sqrt(ss / float(d) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    keys[row_off] = bfloat(bf16r((value * inv) * (1.0f + k_norm[tid])));
}

// Attention causale à softcap, 256 threads par (tête q, ligne `t0 + tg.y`) :
// la ligne à la position `p = pos0 + t` voit les positions `first..=p`, `first
// = max(p − W, 0)` (ligne `pos % cap` de l'anneau). Scores à produit
// séquentiel, `cap·tanh(s·scale/cap)`, softmax séquentiel (thread 0), sortie
// `Σ (e/Σe)·v` dans l'ordre des positions, comme la référence ; chaque ligne
// refait exactement le calcul du decode d'un token.
kernel void olala_attention_softcap_bf16(
    device const float* q [[buffer(0)]],
    device const bfloat* keys [[buffer(1)]],
    device const bfloat* values [[buffer(2)]],
    device float* scores [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint4& ring [[buffer(6)]],
    constant float2& scale_cap [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint d = dims.z;
    // ring : (pos0, W, cap, largeur d'une ligne de scores) ; t0 = dims.w.
    const uint t = dims.w + tg.y;
    const uint p = ring.x + t;
    const uint first = p > ring.y ? p - ring.y : 0u;
    const uint count = p + 1u - first;
    const uint cap = ring.z;
    const uint q_head = tg.x;
    q += ulong(t) * q_heads * d;
    out += ulong(t) * q_heads * d;
    const uint kv_head = q_head / (q_heads / kv_heads);
    const uint kv_dim = kv_heads * d;
    const ulong base = (ulong(tg.y) * q_heads + q_head) * ring.w;
    for (uint i = tid; i < count; i += 256u) {
        const ulong row = ulong((first + i) % cap) * kv_dim + kv_head * d;
        float dot = 0.0f;
        for (uint c = 0u; c < d; ++c) {
            dot += q[q_head * d + c] * float(keys[row + c]);
        }
        scores[base + i] = tanh(dot * scale_cap.x / scale_cap.y) * scale_cap.y;
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup float total;
    if (tid == 0u) {
        float max_score = -INFINITY;
        for (uint i = 0u; i < count; ++i) {
            max_score = max(max_score, scores[base + i]);
        }
        float sum = 0.0f;
        for (uint i = 0u; i < count; ++i) {
            const float e = exp(scores[base + i] - max_score);
            scores[base + i] = e;
            sum += e;
        }
        total = sum;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint c = tid; c < d; c += 256u) {
        float acc = 0.0f;
        for (uint i = 0u; i < count; ++i) {
            const ulong row = ulong((first + i) % cap) * kv_dim + kv_head * d;
            acc += scores[base + i] / total * float(values[row + c]);
        }
        out[q_head * d + c] = acc;
    }
}

// Réorganisation exacte de `olala_attention_softcap_bf16`, mêmes buffers :
// `q` copié en mémoire de threadgroup, maximum réduit en parallèle (le
// maximum ne dépend pas de l'ordre), `exp` en parallèle, somme séquentielle
// du thread 0 par blocs de 1024 copiés en mémoire de threadgroup, poids
// `e/Σe` calculés une fois en parallèle, puis la même somme `Σ (e/Σe)·v`
// dans l'ordre des positions par blocs. Chaque valeur est celle du kernel
// exact.
kernel void olala_attention_softcap_reorg(
    device const float* q [[buffer(0)]],
    device const bfloat* keys [[buffer(1)]],
    device const bfloat* values [[buffer(2)]],
    device float* scores [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint4& ring [[buffer(6)]],
    constant float2& scale_cap [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint d = dims.z;
    const uint t = dims.w + tg.y;
    const uint p = ring.x + t;
    const uint first = p > ring.y ? p - ring.y : 0u;
    const uint count = p + 1u - first;
    const uint cap = ring.z;
    const uint q_head = tg.x;
    q += ulong(t) * q_heads * d;
    out += ulong(t) * q_heads * d;
    const uint kv_head = q_head / (q_heads / kv_heads);
    const uint kv_dim = kv_heads * d;
    const ulong base = (ulong(tg.y) * q_heads + q_head) * ring.w;
    threadgroup float qs[256];
    threadgroup float block[1024];
    threadgroup float part[256];
    threadgroup float total;
    for (uint c = tid; c < d; c += 256u) {
        qs[c] = q[q_head * d + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local_max = -INFINITY;
    for (uint i = tid; i < count; i += 256u) {
        const ulong row = ulong((first + i) % cap) * kv_dim + kv_head * d;
        float dot = 0.0f;
        for (uint c = 0u; c < d; ++c) {
            dot += qs[c] * float(keys[row + c]);
        }
        const float s = tanh(dot * scale_cap.x / scale_cap.y) * scale_cap.y;
        scores[base + i] = s;
        local_max = max(local_max, s);
    }
    part[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            part[tid] = max(part[tid], part[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float max_score = part[0];
    float sum = 0.0f;
    for (uint b = 0u; b < count; b += 1024u) {
        const uint n = min(1024u, count - b);
        for (uint i = tid; i < n; i += 256u) {
            const float e = exp(scores[base + b + i] - max_score);
            scores[base + b + i] = e;
            block[i] = e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            for (uint i = 0u; i < n; ++i) {
                sum += block[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        total = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = total;
    float acc = 0.0f;
    const uint c = tid;
    for (uint b = 0u; b < count; b += 1024u) {
        const uint n = min(1024u, count - b);
        for (uint i = tid; i < n; i += 256u) {
            block[i] = scores[base + b + i] / tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c < d) {
            for (uint i = 0u; i < n; ++i) {
                const ulong row = ulong((first + b + i) % cap) * kv_dim + kv_head * d;
                acc += block[i] * float(values[row + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (c < d) {
        out[q_head * d + c] = acc;
    }
}

// Combinaison différentielle par groupe (`signal − σ(λ)·bruit`, sorties
// d'attention arrondies en bf16) puis gate `silu(g + biais)`, `rows.x` lignes.
kernel void olala_diff_gate(
    device const float* ctx [[buffer(0)]],
    device const float* proj [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant uint2& offsets [[buffer(4)]],
    constant float& gate_bias [[buffer(5)]],
    constant uint3& rows [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint group = dims.y;
    const uint d = dims.z;
    if (gid >= rows.x * dims.w) {
        return;
    }
    // rows : (lignes, largeur de `proj`, largeur de `ctx`).
    const uint t = gid / dims.w;
    const uint idx = gid % dims.w;
    ctx += ulong(t) * rows.z;
    proj += ulong(t) * rows.y;
    out += ulong(t) * dims.w;
    const uint snr = group - 1u;
    const uint c = idx % d;
    const uint i = (idx / d) % snr;
    const uint g = idx / (d * snr);
    const float lam = 1.0f / (1.0f + exp(-proj[offsets.x + g]));
    const float sig = bf16r(ctx[(g * group + i) * d + c]);
    const float noise = bf16r(ctx[(g * group + snr) * d + c]);
    const float gv = proj[offsets.y + idx] + gate_bias;
    out[idx] = (sig - lam * noise) * (gv * (1.0f / (1.0f + exp(-gv))));
}

// Attention à softcap rapide (softmax en ligne), mode rapide : un threadgroup
// de `heads / kv` simdgroups par (tête KV `tg.x`, ligne `t0 + tg.y`, tranche
// `tg.z` des positions visibles). Chaque simdgroup porte une tête q du groupe
// (K/V relus depuis le cache par les autres têtes) et parcourt les positions
// par blocs de 32 : la lane `l` fait le produit q·k entier de la position
// `bloc + l` (q en mémoire de threadgroup), softcap, `exp` et maximum une
// fois par position, puis chaque lane accumule ses canaux `l + 32·i` de
// `Σ p·v` (poids diffusés par `simd_shuffle`). Une seule tranche écrit la
// sortie normalisée ; plusieurs (decode) écrivent `(m, l, acc)` dans
// `partial`, fusionnés par `olala_attention_merge`. `d % 4 == 0`,
// `(heads / kv)·d ≤ 4096`.
kernel void olala_attention_fast(
    device const float* q [[buffer(0)]],
    device const bfloat* keys [[buffer(1)]],
    device const bfloat* values [[buffer(2)]],
    device float* partial [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint4& ring [[buffer(6)]],
    constant float2& scale_cap [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    // dims : (têtes q, têtes KV, d, tranches) ; ring : (pos0, W, cap, t0).
    const uint heads = dims.x;
    const uint kv = dims.y;
    const uint d = dims.z;
    const uint splits = dims.w;
    const uint per = (d + 31u) / 32u;
    const uint t = ring.w + tg.y;
    const uint p = ring.x + t;
    const uint first = p > ring.y ? p - ring.y : 0u;
    const uint count = p + 1u - first;
    const uint chunk = (count + splits - 1u) / splits;
    const uint begin = first + min(count, tg.z * chunk);
    const uint end = first + min(count, (tg.z + 1u) * chunk);
    const uint head = tg.x * (heads / kv) + sg;
    threadgroup float qs_all[4096];
    threadgroup float* qs = qs_all + sg * d;
    device const float* qh = q + (ulong(t) * heads + head) * d;
    for (uint c = lane; c < d; c += 32u) {
        qs[c] = qh[c];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = scale_cap.x / scale_cap.y;
    float acc[8];
    for (uint i = 0u; i < per; ++i) {
        acc[i] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    for (uint base = begin; base < end; base += 32u) {
        const uint pos = base + lane;
        float sc = -INFINITY;
        if (pos < end) {
            device const bfloat4* k4 =
                (device const bfloat4*)(keys + (ulong(pos % ring.z) * kv + tg.x) * d);
            threadgroup const float4* q4 = (threadgroup const float4*)qs;
            float4 dot4 = 0.0f;
            for (uint c = 0u; c < d / 4u; ++c) {
                dot4 += q4[c] * float4(k4[c]);
            }
            sc = tanh((dot4.x + dot4.y + dot4.z + dot4.w) * scale) * scale_cap.y;
        }
        const float m_new = max(m, simd_max(sc));
        const float corr = exp(m - m_new);
        const float e = pos < end ? exp(sc - m_new) : 0.0f;
        l = l * corr + simd_sum(e);
        for (uint i = 0u; i < per; ++i) {
            acc[i] *= corr;
        }
        const uint n = min(32u, end - base);
        for (uint j = 0u; j < n; ++j) {
            const float pj = simd_shuffle(e, ushort(j));
            device const bfloat* v =
                values + (ulong((base + j) % ring.z) * kv + tg.x) * d + lane;
            for (uint i = 0u; i < per; ++i) {
                if (lane + 32u * i < d) {
                    acc[i] += pj * float(v[32u * i]);
                }
            }
        }
        m = m_new;
    }
    if (splits == 1u) {
        device float* o = out + (ulong(t) * heads + head) * d;
        for (uint i = 0u; i < per; ++i) {
            if (lane + 32u * i < d) {
                o[lane + 32u * i] = acc[i] / l;
            }
        }
        return;
    }
    device float* part = partial + ((ulong(tg.y) * heads + head) * splits + tg.z) * (d + 2u);
    if (lane == 0u) {
        part[0] = m;
        part[1] = l;
    }
    for (uint i = 0u; i < per; ++i) {
        if (lane + 32u * i < d) {
            part[2u + lane + 32u * i] = acc[i];
        }
    }
}

// Fusion des tranches de `olala_attention_fast` : `d` threads par (tête, ligne).
kernel void olala_attention_merge(
    device const float* partial [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint4& dims [[buffer(2)]],
    constant uint& t0 [[buffer(3)]],
    uint c [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint heads = dims.x;
    const uint d = dims.z;
    const uint splits = dims.w;
    device const float* part = partial + (ulong(tg.y) * heads + tg.x) * splits * (d + 2u);
    float m = -INFINITY;
    for (uint s = 0u; s < splits; ++s) {
        m = max(m, part[s * (d + 2u)]);
    }
    float l = 0.0f;
    float acc = 0.0f;
    for (uint s = 0u; s < splits; ++s) {
        device const float* ps = part + s * (d + 2u);
        const float w = ps[1] > 0.0f ? exp(ps[0] - m) : 0.0f;
        l += ps[1] * w;
        acc += ps[2u + c] * w;
    }
    out[(ulong(t0 + tg.y) * heads + tg.x) * d + c] = acc / l;
}
"#;

/// Tranches de positions au plus de l'attention rapide d'un token seul.
const MAX_SPLITS: usize = 64;

/// Tokens au plus par passe : `ln(min(pos + 1, W))` de chaque ligne part en
/// `set_bytes` (4 Kio).
pub(crate) const MAX_ROWS: usize = 1024;

/// Scores f32 d'attention d'une passe : une ligne `[heads, ring]` au moins,
/// sinon un budget fixe découpé en sous-passes de lignes.
const SCORES_BUDGET: usize = 16 << 20;

fn scores_len(heads: usize, ring: usize, rows: usize) -> usize {
    (heads * ring).max(SCORES_BUDGET.min(rows * heads * ring))
}

/// Pipelines des couches V.
struct Kernels {
    q_prep: ComputePipelineState,
    kv_prep: ComputePipelineState,
    attention: ComputePipelineState,
    diff_gate: ComputePipelineState,
    attention_fast: ComputePipelineState,
    attention_reorg: ComputePipelineState,
    attention_merge: ComputePipelineState,
}

/// Dimensions et décalages de la projection fusionnée `[rows, hidden]` :
/// `q | A_k | B_k | A_v | B_v | shift_k | shift_v | λ | gate`.
#[derive(Clone, Copy, Debug)]
struct Layout {
    hidden: usize,
    heads: usize,
    kv: usize,
    rank: usize,
    d: usize,
    a_k: usize,
    b_k: usize,
    a_v: usize,
    b_v: usize,
    shift_k: usize,
    shift_v: usize,
    lambda: usize,
    gate: usize,
    rows: usize,
    /// Largeur d'une ligne de la projection (`rows` ; plus de complément
    /// depuis le retrait du GEMM NAX).
    stride: usize,
}

impl Layout {
    fn new(c: &OlalaConfig) -> Result<Self> {
        let (heads, kv, rank, d) = (c.heads, c.noise_heads(), c.tpa_rank, c.head_dim);
        if kv == 0 || heads % kv != 0 || heads / kv < 2 || d == 0 || d > 256 || rank == 0 {
            return Err(InferError::Config(format!(
                "olala Metal : têtes {heads}/{kv}, head_dim {d}, rang {rank} non supportés"
            )));
        }
        let a_k = heads * d;
        let b_k = a_k + kv * rank;
        let a_v = b_k + rank * d;
        let b_v = a_v + kv * rank;
        let shift_k = b_v + rank * d;
        let shift_v = shift_k + kv;
        let lambda = shift_v + kv;
        let gate = lambda + kv;
        let rows = gate + kv * (heads / kv - 1) * d;
        if u32::try_from(rows.max(c.window)).is_err() {
            return Err(InferError::Config(
                "olala Metal : dimensions hors u32".into(),
            ));
        }
        Ok(Self {
            hidden: c.hidden,
            heads,
            kv,
            rank,
            d,
            a_k,
            b_k,
            a_v,
            b_v,
            shift_k,
            shift_v,
            lambda,
            gate,
            rows,
            stride: rows,
        })
    }

    fn group(self) -> usize {
        self.heads / self.kv
    }

    fn gated(self) -> usize {
        self.kv * (self.group() - 1) * self.d
    }
}

/// Couche V résidente : poids, anneau KV bf16 et K/V bruts du dernier token.
struct VLayer {
    proj: MetalLinearWeightBuffers,
    mixer_proj: MetalLinearWeightBuffers,
    q_norm: Buffer,
    k_norm: Buffer,
    scaler: Buffer,
    /// `[W + 1, kv·d]` bf16 : la position `p` occupe la ligne `p % (W + 1)`.
    keys: Buffer,
    values: Buffer,
    /// `[2, kv·d]` f32 : K puis V bruts (avant shift) du dernier token.
    prev: Buffer,
    /// Position absolue du prochain token.
    pos: usize,
}

/// Intermédiaires partagés par les couches.
struct Scratch {
    proj: Buffer,
    q: Buffer,
    scores: Buffer,
    ctx: Buffer,
    gated: Buffer,
    /// `[2, kv·d]` : K/V bruts du dernier token d'un morceau, avant copie
    /// dans `VLayer::prev`.
    last: Buffer,
    /// `[heads, MAX_SPLITS, d + 2]` : tranches `(m, l, acc)` de l'attention
    /// rapide d'un token seul.
    partial: Buffer,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    y: Buffer,
}

/// Couches V d'Olala sur Metal, pour le decode hybride.
pub(crate) struct OlalaAttnMetal {
    executor: MetalExecutor,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    queue: CommandQueue,
    kernels: Kernels,
    layout: Layout,
    window: usize,
    /// Lignes de l'anneau KV : `W + rows` (un morceau de `rows` tokens écrit
    /// son K/V avant l'attention sans écraser une position encore visible).
    ring: usize,
    /// Tokens au plus par passe.
    rows: usize,
    eps: f32,
    gate_bias: f32,
    softmax_scale: f32,
    softcap: f32,
    /// Attention en softmax en ligne (`olala_attention_fast`) au lieu de
    /// l'ordre séquentiel exact.
    fast_attention: bool,
    /// Attention exacte réorganisée (`olala_attention_softcap_reorg`).
    reorg_attention: bool,
    /// Une entrée par couche du modèle, `Some` pour les couches V.
    layers: Vec<Option<VLayer>>,
    scratch: Scratch,
}

fn f32_buffer(executor: &MetalExecutor, data: &[f32]) -> Buffer {
    executor.device().new_buffer_with_data(
        data.as_ptr().cast(),
        std::mem::size_of_val(data) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn dense(
    executor: &MetalExecutor,
    rows: usize,
    cols: usize,
    data: &[f32],
) -> Result<MetalLinearWeightBuffers> {
    if data.len() != rows * cols {
        return Err(InferError::Shape(format!(
            "olala Metal : poids [{rows}, {cols}] de {} valeurs",
            data.len()
        )));
    }
    Ok(MetalLinearWeightBuffers::Dense {
        rhs: f32_buffer(executor, data),
        rhs_bf16: None,
        out_dim: rows,
        in_dim: cols,
    })
}

/// Poids `[rows, cols]` d'un matmul, lignes complétées de zéros jusqu'à
/// `stride` : bf16 en mode rapide si chaque valeur l'est exactement (lecture
/// sans perte, qmv bf16 de [`linear`]), f32 sinon.
fn weights(
    executor: &MetalExecutor,
    rows: usize,
    stride: usize,
    cols: usize,
    data: &[f32],
    fast: bool,
    affine: Option<&OlalaAffine>,
) -> Result<MetalLinearWeightBuffers> {
    if let Some(affine) = affine.filter(|_| fast) {
        return affine_weights(executor, rows, stride, cols, affine);
    }
    if data.len() != rows * cols || stride < rows {
        return Err(InferError::Shape(format!(
            "olala Metal : poids [{rows}, {cols}] de {} valeurs",
            data.len()
        )));
    }
    let mut padded;
    let data = if stride > rows {
        padded = data.to_vec();
        padded.resize(stride * cols, 0.0);
        padded.as_slice()
    } else {
        data
    };
    match fast.then(|| moe::exact_bf16(data)).flatten() {
        Some(bits) => Ok(MetalLinearWeightBuffers::DenseBf16 {
            rhs: executor.device().new_buffer_with_data(
                bits.as_ptr().cast(),
                std::mem::size_of_val(bits.as_slice()) as u64,
                MTLResourceOptions::StorageModeShared,
            ),
            out_dim: stride,
            in_dim: cols,
        }),
        None => dense(executor, stride, cols, data),
    }
}

/// Affine u4/u8 gs64 weights of a matmul, zero rows up to `stride`, read by
/// the Qwen affine kernels (`encode_matmul_weight_buffers`).
fn affine_weights(
    executor: &MetalExecutor,
    rows: usize,
    stride: usize,
    cols: usize,
    affine: &OlalaAffine,
) -> Result<MetalLinearWeightBuffers> {
    if affine.rows != rows || affine.cols != cols {
        return Err(InferError::Shape(format!(
            "olala Metal: affine [{}, {}] for weights [{rows}, {cols}]",
            affine.rows, affine.cols
        )));
    }
    let padded = OlalaAffine::concat(&[affine], stride)?;
    let raw = |bytes: &[u8]| {
        executor.device().new_buffer_with_data(
            bytes.as_ptr().cast(),
            bytes.len() as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    let (packed, scales, biases) = (
        bytemuck::cast_slice(&padded.packed),
        bytemuck::cast_slice(&padded.scales),
        bytemuck::cast_slice(&padded.biases),
    );
    Ok(MetalLinearWeightBuffers::AffineQuantized {
        packed: raw(packed),
        packed_offset: 0,
        scales: raw(scales),
        scales_offset: 0,
        biases: raw(biases),
        biases_offset: 0,
        out_dim: stride,
        in_dim: cols,
        packed_cols: padded.packed_cols(),
        group_size: crate::qwen_loader::olala::OLALA_GROUP_SIZE,
        bits: padded.bits,
        groups: padded.groups(),
    })
}

/// Affine form of the row concatenation of `names` (a fused projection),
/// `None` unless every part is quantized at the same width.
fn fused_affine(ckpt: &OlalaCheckpoint, names: &[String]) -> Result<Option<OlalaAffine>> {
    let mut parts = Vec::with_capacity(names.len());
    for name in names {
        match ckpt.affine(name)? {
            Some(part) => parts.push(part),
            None => return Ok(None),
        }
    }
    let refs: Vec<&OlalaAffine> = parts.iter().map(|p| p.as_ref()).collect();
    // Mixed widths (convert overrides) cannot share one affine matmul: the
    // fused projection then runs on the dequantized values.
    if refs
        .windows(2)
        .any(|w| (w[0].bits, w[0].cols) != (w[1].bits, w[1].cols))
    {
        return Ok(None);
    }
    let rows = refs.iter().map(|p| p.rows).sum();
    OlalaAffine::concat(&refs, rows).map(Some)
}

/// Matmul `out = x·Wᵀ` de `rows` lignes. Poids bf16 : qmv bf16 (blocs de 256,
/// en lignes de 16 au prefill), même arithmétique par ligne que le decode et
/// mêmes bits que le qmv f32 exact, jamais le GEMM NAX hi + lo (activation
/// tronquée à ~16 bits). Poids f32 : chemin résident habituel.
fn linear(
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    x: &Buffer,
    rows: usize,
    in_dim: usize,
    weight: &MetalLinearWeightBuffers,
    out: &Buffer,
) -> Result<()> {
    match weight {
        MetalLinearWeightBuffers::DenseBf16 {
            rhs,
            out_dim,
            in_dim: weight_in,
        } if *weight_in == in_dim => {
            executor.encode_dense_qmv_rhs_bf16(encoder, x, rhs, out, rows, *out_dim, in_dim)?;
        }
        _ => {
            executor.encode_matmul_weight_buffers(encoder, x, rows, in_dim, weight, out, true)?;
        }
    }
    post_dispatch_barrier(encoder);
    Ok(())
}

/// Lie `buffers` aux indices 0, 1, 2… de `encoder`.
fn bind(encoder: &ComputeCommandEncoderRef, buffers: &[&Buffer]) {
    for (index, buffer) in buffers.iter().enumerate() {
        encoder.set_buffer(index as u64, Some(buffer), 0);
    }
}

/// Pipelines `names` de `source`, dans l'ordre des noms.
fn pipelines<const N: usize>(
    executor: &MetalExecutor,
    source: &str,
    names: [&str; N],
) -> Result<[ComputePipelineState; N]> {
    compile_kernels(executor.device(), source, &names, false)?
        .try_into()
        .map_err(|_| InferError::Metal("pipelines olala incomplets".into()))
}

fn set_value<T>(encoder: &ComputeCommandEncoderRef, index: u64, value: &T) {
    encoder.set_bytes(
        index,
        std::mem::size_of::<T>() as u64,
        std::ptr::from_ref(value).cast(),
    );
}

fn dispatch(encoder: &ComputeCommandEncoderRef, groups: (usize, usize), threads: usize) {
    crate::metal_backend::profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(groups.0 as u64, groups.1 as u64, 1),
        MTLSize::new(threads as u64, 1, 1),
    );
    post_dispatch_barrier(encoder);
}

impl OlalaAttnMetal {
    /// Charge les couches V de `reference` sur GPU pour des passes d'au plus
    /// `rows` tokens (1 à [`MAX_ROWS`]), anneau KV de `W + rows` lignes.
    ///
    /// Poids f32 (exacts, la fixture mêle f32 et bf16) ; si `fast`, bf16
    /// quand ils le sont exactement et attention en softmax en ligne.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur de config, de lecture ou de compilation Metal.
    pub(crate) fn new(reference: &OlalaReference, rows: usize, fast: OlalaFast) -> Result<Self> {
        let ckpt = reference.checkpoint();
        let c = &ckpt.config;
        let layout = Layout::new(c)?;
        let ring = c.window + rows;
        let executor = MetalExecutor::new()?;
        let queue = executor.device().new_command_queue();
        let kv_bytes = (ring * layout.kv * layout.d * 2) as u64;
        let [q_prep, kv_prep, attention, diff_gate, attention_fast, attention_merge, attention_reorg] =
            pipelines(
                &executor,
                SOURCE,
                [
                    "olala_q_prep",
                    "olala_kv_prep",
                    "olala_attention_softcap_bf16",
                    "olala_diff_gate",
                    "olala_attention_fast",
                    "olala_attention_merge",
                    "olala_attention_softcap_reorg",
                ],
            )?;
        let kernels = Kernels {
            q_prep,
            kv_prep,
            attention,
            diff_gate,
            attention_fast,
            attention_merge,
            attention_reorg,
        };
        let mut layers = Vec::with_capacity(c.layer_kinds.len());
        for (index, kind) in c.layer_kinds.iter().enumerate() {
            if *kind != OlalaLayerKind::Attention {
                layers.push(None);
                continue;
            }
            let l = format!("model.layers.{index}.");
            let w = reference.attn_weights(&format!("{l}mixer."))?;
            let gate = ckpt.matrix(&format!("{l}gate_proj.weight"))?;
            let mut fused = Vec::with_capacity(layout.rows * layout.hidden);
            for part in [
                &w.c_q, &w.a_k, &w.b_k, &w.a_v, &w.b_v, &w.shift_k, &w.shift_v, &w.lambda, &gate,
            ] {
                fused.extend_from_slice(part.data());
            }
            let mixer = ckpt.matrix(&format!("{l}mixer_proj.weight"))?;
            let fused_names: Vec<String> = [
                "mixer.c_q",
                "mixer.W_A_k",
                "mixer.W_B_k",
                "mixer.W_A_v",
                "mixer.W_B_v",
                "mixer.shift_proj_k",
                "mixer.shift_proj_v",
                "mixer.lambda_proj",
                "gate_proj",
            ]
            .iter()
            .map(|n| format!("{l}{n}.weight"))
            .collect();
            layers.push(Some(VLayer {
                proj: weights(
                    &executor,
                    layout.rows,
                    layout.stride,
                    layout.hidden,
                    &fused,
                    fast.weights,
                    fused_affine(ckpt, &fused_names)?.as_ref(),
                )?,
                mixer_proj: weights(
                    &executor,
                    layout.hidden,
                    layout.hidden,
                    layout.gated(),
                    mixer.data(),
                    fast.weights,
                    ckpt.affine(&format!("{l}mixer_proj.weight"))?.as_deref(),
                )?,
                q_norm: f32_buffer(&executor, &w.q_norm),
                k_norm: f32_buffer(&executor, &w.k_norm),
                scaler: f32_buffer(&executor, &w.scaler),
                keys: executor
                    .device()
                    .new_buffer(kv_bytes, MTLResourceOptions::StorageModePrivate),
                values: executor
                    .device()
                    .new_buffer(kv_bytes, MTLResourceOptions::StorageModePrivate),
                prev: f32_buffer(&executor, &vec![0.0; 2 * layout.kv * layout.d]),
                pos: 0,
            }));
        }
        let buffer = |len: usize| f32_buffer(&executor, &vec![0.0; len]);
        let private = |len: usize| {
            executor
                .device()
                .new_buffer(4 * len as u64, MTLResourceOptions::StorageModePrivate)
        };
        let scratch = Scratch {
            proj: private(rows * layout.stride),
            q: private(rows * layout.heads * layout.d),
            scores: private(scores_len(layout.heads, ring, rows)),
            ctx: private(rows * layout.heads * layout.d),
            gated: private(rows * layout.gated()),
            last: private(2 * layout.kv * layout.d),
            partial: private(layout.heads * MAX_SPLITS * (layout.d + 2)),
            y: buffer(layout.hidden),
        };
        Ok(Self {
            executor,
            queue,
            kernels,
            layout,
            window: c.window,
            ring,
            rows,
            eps: c.norm_eps,
            gate_bias: c.gate_bias,
            softmax_scale: c.softmax_scale,
            softcap: c.softcap,
            fast_attention: fast.attention
                && layout.d % 4 == 0
                && layout.group() <= 32
                && layout.group() * layout.d <= 4096,
            reorg_attention: fast.reorg && layout.d <= 256,
            layers,
            scratch,
        })
    }

    /// Mélangeur de la couche V `layer` sur `x` `[T, hidden]` (prefill joué
    /// token par token) → `[T, hidden]` après `mixer_proj`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `layer` n'est pas une couche V, sur forme ou
    /// échec Metal.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    pub(crate) fn mixer(&mut self, layer: usize, x: &Tensor) -> Result<Tensor> {
        let (tokens, width) = x.as_matrix()?;
        if width != self.layout.hidden {
            return Err(InferError::Shape(format!("olala Metal : largeur {width}")));
        }
        let mut out = Vec::with_capacity(tokens * width);
        for row in x.data().chunks_exact(width) {
            out.extend(self.step(layer, row)?);
        }
        Tensor::from_vec(vec![tokens, width], out)
    }

    /// Repart de la position 0 : l'anneau est réécrit avant d'être lu et le
    /// token shift est absent à la position 0.
    pub(super) fn reset(&mut self) {
        self.layers.iter_mut().flatten().for_each(|l| l.pos = 0);
    }

    /// États des couches V, bits par couche : K/V bruts du dernier token puis
    /// lignes K et V des positions encore visibles `[pos − W, pos)`, dans
    /// l'ordre des positions (indépendant de la taille de l'anneau).
    #[cfg(test)]
    pub(super) fn snapshot(&self) -> Result<Vec<(String, Vec<u32>)>> {
        let width = self.layout.kv * self.layout.d;
        let mut out = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let Some(l) = layer else { continue };
            let prev = read_f32_buffer(&l.prev, 2 * width)?;
            out.push((
                format!("couche {index} prev"),
                prev.iter().map(|v| v.to_bits()).collect(),
            ));
            for (what, buffer) in [("K", &l.keys), ("V", &l.values)] {
                let shared = self
                    .executor
                    .device()
                    .new_buffer(buffer.length(), MTLResourceOptions::StorageModeShared);
                let command_buffer = self.queue.new_command_buffer().to_owned();
                let blit = command_buffer.new_blit_command_encoder();
                blit.copy_from_buffer(buffer, 0, &shared, 0, buffer.length());
                blit.end_encoding();
                commit_and_wait(&command_buffer)?;
                let all = crate::metal_backend::read_u16_buffer(&shared, self.ring * width)?;
                let rows = (l.pos.saturating_sub(self.window)..l.pos).flat_map(|p| {
                    let slot = p % self.ring;
                    all[slot * width..(slot + 1) * width]
                        .iter()
                        .map(|&v| u32::from(v))
                });
                out.push((format!("couche {index} {what}"), rows.collect()));
            }
        }
        Ok(out)
    }

    /// Vrai si `layer` est une couche V chargée.
    pub(crate) fn is_attention(&self, layer: usize) -> bool {
        matches!(self.layers.get(layer), Some(Some(_)))
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    fn step(&mut self, layer: usize, x: &[f32]) -> Result<Vec<f32>> {
        // ponytail: un buffer d'entrée par pas ; le bloc complet passe par
        // `OlalaBlocksMetal` sans relecture.
        let x_buf = f32_buffer(&self.executor, x);
        let command_buffer = self.queue.new_command_buffer().to_owned();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        let y = self.scratch.y.clone();
        self.encode(encoder, layer, &x_buf, &y, 1)?;
        guard.end();
        commit_and_wait(&command_buffer)?;
        read_f32_buffer(&y, self.layout.hidden)
    }

    /// Encode le mélangeur de la couche V `layer` sur `rows` tokens, `x`
    /// `[rows, hidden]` → `y` `[rows, hidden]`, et avance la position d'autant.
    /// Chaque ligne refait le calcul du decode d'un token dans le même ordre
    /// f32 : le K/V du morceau est écrit dans l'anneau avant l'attention.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `layer` n'est pas une couche V, si `rows` dépasse
    /// la capacité, sur position hors u32 ou sur encodage.
    pub(super) fn encode(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        layer: usize,
        x_buf: &Buffer,
        y: &Buffer,
        rows: usize,
    ) -> Result<()> {
        let lay = self.layout;
        let (window, ring) = (self.window, self.ring);
        if rows == 0 || rows > self.rows {
            return Err(InferError::Shape(format!(
                "olala Metal : {rows} lignes pour une capacité de {}",
                self.rows
            )));
        }
        let Self {
            executor,
            kernels,
            scratch,
            layers,
            ..
        } = self;
        let state = layers
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or_else(|| InferError::Config(format!("olala Metal : couche {layer} non V")))?;
        let pos = state.pos;
        let pos_u32 = u32::try_from(pos + rows)
            .map(|end| end - rows as u32)
            .map_err(|_| InferError::Config("olala Metal : position hors u32".into()))?;
        let log_pos: Vec<f32> = (pos..pos + rows)
            .map(|p| ((p + 1).min(window) as f32).ln())
            .collect();
        linear(
            executor,
            encoder,
            x_buf,
            rows,
            lay.hidden,
            &state.proj,
            &scratch.proj,
        )?;
        encoder.set_compute_pipeline_state(&kernels.q_prep);
        bind(
            encoder,
            &[&scratch.proj, &state.q_norm, &state.scaler, &scratch.q],
        );
        set_value(
            encoder,
            4,
            &[lay.d as u32, lay.stride as u32, lay.heads as u32],
        );
        set_value(encoder, 5, &self.eps);
        encoder.set_bytes(
            6,
            std::mem::size_of_val(log_pos.as_slice()) as u64,
            log_pos.as_ptr().cast(),
        );
        dispatch(encoder, (lay.heads, rows), lay.d);
        encoder.set_compute_pipeline_state(&kernels.kv_prep);
        bind(
            encoder,
            &[
                &scratch.proj,
                &state.k_norm,
                &state.prev,
                &state.keys,
                &state.values,
            ],
        );
        set_value(
            encoder,
            5,
            &[
                lay.kv as u32,
                lay.rank as u32,
                lay.d as u32,
                u32::from(pos > 0),
            ],
        );
        set_value(
            encoder,
            6,
            &[
                lay.a_k as u32,
                lay.b_k as u32,
                lay.a_v as u32,
                lay.b_v as u32,
            ],
        );
        set_value(encoder, 7, &[lay.shift_k as u32, lay.shift_v as u32]);
        set_value(encoder, 8, &self.eps);
        set_value(
            encoder,
            9,
            &[
                rows as u32,
                (pos % ring) as u32,
                ring as u32,
                lay.stride as u32,
            ],
        );
        encoder.set_buffer(10, Some(&scratch.last), 0);
        dispatch(encoder, (lay.kv, 2 * rows), lay.d);
        if rows > 1 {
            executor.encode_copy(encoder, &scratch.last, &state.prev, 2 * lay.kv * lay.d)?;
            post_dispatch_barrier(encoder);
        }
        if self.fast_attention {
            // Un token seul découpe ses positions visibles en tranches de 64
            // au moins ; un morceau a assez de lignes pour remplir le GPU.
            let splits = if rows == 1 {
                ((pos.min(window) + 1).div_ceil(64)).clamp(1, MAX_SPLITS)
            } else {
                1
            };
            let dims = [lay.heads as u32, lay.kv as u32, lay.d as u32, splits as u32];
            encoder.set_compute_pipeline_state(&kernels.attention_fast);
            bind(
                encoder,
                &[
                    &scratch.q,
                    &state.keys,
                    &state.values,
                    &scratch.partial,
                    &scratch.ctx,
                ],
            );
            set_value(encoder, 5, &dims);
            set_value(encoder, 6, &[pos_u32, window as u32, ring as u32, 0u32]);
            set_value(encoder, 7, &[self.softmax_scale, self.softcap]);
            crate::metal_backend::profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(lay.kv as u64, rows as u64, splits as u64),
                MTLSize::new((32 * lay.group()) as u64, 1, 1),
            );
            post_dispatch_barrier(encoder);
            if splits > 1 {
                encoder.set_compute_pipeline_state(&kernels.attention_merge);
                bind(encoder, &[&scratch.partial, &scratch.ctx]);
                set_value(encoder, 2, &dims);
                set_value(encoder, 3, &0u32);
                dispatch(encoder, (lay.heads, rows), lay.d);
            }
        } else {
            encoder.set_compute_pipeline_state(if self.reorg_attention {
                &kernels.attention_reorg
            } else {
                &kernels.attention
            });
            bind(
                encoder,
                &[
                    &scratch.q,
                    &state.keys,
                    &state.values,
                    &scratch.scores,
                    &scratch.ctx,
                ],
            );
            set_value(encoder, 7, &[self.softmax_scale, self.softcap]);
            // Sous-passes de lignes : la ligne `[heads, largeur]` de scores de
            // chaque token tient dans le budget, largeur = positions visibles
            // du dernier token de la sous-passe.
            let budget = scratch.scores.length() as usize / 4;
            let visible = |t: usize| (pos + t).min(window) + 1;
            let mut t0 = 0;
            while t0 < rows {
                let mut t1 = t0 + 1;
                while t1 < rows && (t1 + 1 - t0) * lay.heads * visible(t1) <= budget {
                    t1 += 1;
                }
                set_value(
                    encoder,
                    5,
                    &[lay.heads as u32, lay.kv as u32, lay.d as u32, t0 as u32],
                );
                set_value(
                    encoder,
                    6,
                    &[pos_u32, window as u32, ring as u32, visible(t1 - 1) as u32],
                );
                dispatch(encoder, (lay.heads, t1 - t0), 256);
                t0 = t1;
            }
        }
        encoder.set_compute_pipeline_state(&kernels.diff_gate);
        bind(encoder, &[&scratch.ctx, &scratch.proj, &scratch.gated]);
        set_value(
            encoder,
            3,
            &[
                lay.kv as u32,
                lay.group() as u32,
                lay.d as u32,
                lay.gated() as u32,
            ],
        );
        set_value(encoder, 4, &[lay.lambda as u32, lay.gate as u32]);
        set_value(encoder, 5, &self.gate_bias);
        set_value(
            encoder,
            6,
            &[rows as u32, lay.stride as u32, (lay.heads * lay.d) as u32],
        );
        dispatch(encoder, ((rows * lay.gated()).div_ceil(256), 1), 256);
        linear(
            executor,
            encoder,
            &scratch.gated,
            rows,
            lay.gated(),
            &state.mixer_proj,
            y,
        )?;
        state.pos += rows;
        Ok(())
    }
}
