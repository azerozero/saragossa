//! Fin de bloc Olala sur Metal : géodésique du mélangeur, MoE, géodésique du
//! MLP (`OlalaReference::finish_layer`).
//!
//! MoE : routeur σ f32 (`moe_gate` en produit séquentiel, comme la référence,
//! pour que la sélection top-k sur marge faible soit celle du CPU), biais
//! d'experts pour la seule sélection, renormalisation des σ non biaisés
//! `× moe_routed_scaling_factor` ; latent `down_proj`, experts relu² sans gate,
//! somme pondérée dans l'ordre croissant des experts, `up_proj` ; expert
//! partagé relu² ; somme partagé + routé dans la géodésique. Les probas restent
//! f32 (dtype d'entrée de la référence). L'ordre des opérations f32 est celui
//! de `src/olala_ref/moe.rs` et `forward.rs`, sauf les matmuls `down_proj`,
//! `up_proj` et l'expert partagé (réduction GPU). `exp`, `sqrt`, `sin`, `cos`
//! et les divisions de la géodésique et du routeur sont correctement arrondis,
//! comme la libm CPU, pour que l'entrée et les σ du routeur soient ceux de la
//! référence au bit près.

use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions};

use super::{bind, dispatch, f32_buffer, linear, pipelines, quant, set_value, weights, OlalaFast};
use crate::metal_backend::{read_f32_buffer, MetalExecutor, MetalLinearWeightBuffers};
use crate::olala_ref::OlalaReference;
use crate::qwen_loader::olala::{OlalaAffine, OlalaConfig};
use crate::{InferError, Result};

pub(super) const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Fonctions correctement arrondies (hors cas à moins de ~2^-40 d'un milieu)
// pour reproduire au bit la libm CPU de la référence : `sqrt` et division
// corrigées par résidu fma, `exp`/`sin`/`cos` évaluées en double-float puis
// arrondies une fois. Les versions Metal diffèrent de 1 à 2 ulp et basculent
// le top-k du routeur sur les marges d'un ulp.
#pragma METAL fp contract(off)
struct ff { float hi; float lo; };
static inline ff two_sum(float a, float b) {
    const float s = a + b;
    const float bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}
static inline ff quick_sum(float a, float b) {
    const float s = a + b;
    return {s, b - (s - a)};
}
static inline ff ff_add(ff a, ff b) {
    const ff s = two_sum(a.hi, b.hi);
    return quick_sum(s.hi, s.lo + (a.lo + b.lo));
}
static inline ff ff_mul(ff a, ff b) {
    const float p = a.hi * b.hi;
    const float e = fma(a.hi, b.hi, -p);
    return quick_sum(p, e + (a.hi * b.lo + a.lo * b.hi));
}
// Horner `Σ c_i t^i` (`c` du degré 0 au degré `n - 1`).
static inline ff ff_poly(constant const float2* c, uint n, ff t) {
    ff p = {c[n - 1u].x, c[n - 1u].y};
    for (uint i = n - 1u; i > 0u; --i) {
        p = ff_add(ff_mul(p, t), ff{c[i - 1u].x, c[i - 1u].y});
    }
    return p;
}
constant float2 EXP_C[13] = {
    {1.0f, 0.0f}, {1.0f, 0.0f}, {0.5f, 0.0f},
    {0.1666666716337204f, -4.967053879312289e-09f},
    {0.0416666679084301f, -1.2417634698280722e-09f},
    {0.008333333767950535f, -4.34617203337595e-10f},
    {0.0013888889225199819f, -3.3631094437103215e-11f},
    {0.00019841270113829523f, -2.725596874933456e-12f},
    {2.4801587642286904e-05f, -3.40699609366682e-13f},
    {2.7557318844628753e-06f, 3.793571224297229e-14f},
    {2.755731998149713e-07f, -7.575112209051195e-15f},
    {2.5052107943679403e-08f, 4.4176230446483665e-16f},
    {2.0876755879584152e-09f, 1.1082839147459852e-16f},
};
constant float2 SIN_C[9] = {
    {1.0f, 0.0f},
    {-0.1666666716337204f, 4.967053879312289e-09f},
    {0.008333333767950535f, -4.34617203337595e-10f},
    {-0.00019841270113829523f, 2.725596874933456e-12f},
    {2.7557318844628753e-06f, 3.793571224297229e-14f},
    {-2.5052107943679403e-08f, -4.4176230446483665e-16f},
    {1.6059044372074283e-10f, -5.352526511562726e-18f},
    {-7.647163609812713e-13f, -1.2200710471178288e-20f},
    {2.8114573589663704e-15f, -1.0462084739763658e-22f},
};
constant float2 COS_C[10] = {
    {1.0f, 0.0f}, {-0.5f, 0.0f},
    {0.0416666679084301f, -1.2417634698280722e-09f},
    {-0.0013888889225199819f, 3.3631094437103215e-11f},
    {2.4801587642286904e-05f, -3.40699609366682e-13f},
    {-2.755731998149713e-07f, 7.575112209051195e-15f},
    {2.0876755879584152e-09f, 1.1082839147459852e-16f},
    {-1.147074536050896e-11f, -2.372207689231238e-19f},
    {4.7794772561329454e-14f, 7.62544404448643e-22f},
    {-1.5619206814541513e-16f, -1.5404471465941993e-24f},
};
static inline float exp_cr(float x) {
    if (x > 88.8f) {
        return INFINITY;
    }
    if (x < -104.0f) {
        return 0.0f;
    }
    const float k = rint(x * 1.44269504f);
    const ff r = ff_add(ff{x, 0.0f}, ff_mul(ff{-k, 0.0f}, ff{0.6931471824645996f, -1.9046542121259336e-09f}));
    const ff e = ff_poly(EXP_C, 13u, r);
    return ldexp(e.hi + e.lo, int(k));
}
// `(cos θ, sin θ)` pour |θ| ≤ 1 ; au-delà, fonctions Metal.
static inline float2 cos_sin_cr(float t) {
    if (fabs(t) > 1.0f) {
        return float2(cos(t), sin(t));
    }
    const ff x = {t, 0.0f};
    const ff x2 = ff_mul(x, x);
    const ff c = ff_poly(COS_C, 10u, x2);
    const ff s = ff_mul(ff_poly(SIN_C, 9u, x2), x);
    return float2(c.hi + c.lo, s.hi + s.lo);
}
static inline float sqrt_cr(float x) {
    const float r = sqrt(x);
    float best = r;
    float err = fabs(fma(-r, r, x));
    const float down = nextafter(r, 0.0f);
    const float up = nextafter(r, INFINITY);
    if (fabs(fma(-down, down, x)) < err) {
        best = down;
        err = fabs(fma(-down, down, x));
    }
    if (fabs(fma(-up, up, x)) < err) {
        best = up;
    }
    return best;
}
static inline float div_cr(float a, float b) {
    const float q = a / b;
    if (!isfinite(q) || q == 0.0f) {
        return q;
    }
    float best = q;
    float err = fabs(fma(-q, b, a));
    const float down = nextafter(q, -INFINITY);
    const float up = nextafter(q, INFINITY);
    if (fabs(fma(-down, b, a)) < err) {
        best = down;
        err = fabs(fma(-down, b, a));
    }
    if (fabs(fma(-up, b, a)) < err) {
        best = up;
    }
    return best;
}

// Somme sur les 256 threads d'un threadgroup (8 simdgroups), mode rapide :
// tous les threads reçoivent la somme. Ordre en arbre, pas celui du CPU.
static inline float tg_sum256(float v, threadgroup float* part, uint tid) {
    v = simd_sum(v);
    if ((tid & 31u) == 0u) {
        part[tid >> 5] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        s += part[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// Géodésique de la ligne `row` (`geodesic` de la référence), un threadgroup
// de 256 threads par ligne : `g = ga (+ gb)`, sommes séquentielles par le thread 0, planchers
// 1e-12 (|x|²), 1e-8 (|g_⊥|) et 1e-6 (|x|). `MODE` 1 (rapide) : sommes en
// arbre ; 2 (réorganisation exacte) : `x` et `g` d'abord copiés en mémoire de
// threadgroup par tous les threads, puis les mêmes sommes séquentielles du
// thread 0 y lisent sans latence mémoire.
template <uint MODE>
kernel void olala_geodesic(
    device const float* x [[buffer(0)]],
    device const float* ga [[buffer(1)]],
    device const float* gb [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    constant float4& params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint width = dims.x;
    const bool add = dims.y != 0u;
    x += ulong(row) * width;
    ga += ulong(row) * width;
    gb += ulong(row) * width;
    out += ulong(row) * width;
    threadgroup float grad[2048];
    threadgroup float proj;
    threadgroup float radius;
    threadgroup float4 coef;
    threadgroup float part[8];
    threadgroup float xs[MODE == 2u ? 2048 : 1];
    threadgroup float gs[MODE == 2u ? 2048 : 1];
    const bool FAST = MODE == 1u;
    if (MODE == 2u) {
        for (uint c = tid; c < width; c += 256u) {
            xs[c] = x[c];
            gs[c] = add ? ga[c] + gb[c] : ga[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float norm_sq = 0.0f;
            float dotv = 0.0f;
            // Lectures par float4, sommes toujours dans l'ordre des canaux.
            threadgroup const float4* x4 = (threadgroup const float4*)xs;
            threadgroup const float4* g4 = (threadgroup const float4*)gs;
            uint c = 0u;
            for (; c + 4u <= width; c += 4u) {
                const float4 xv = x4[c / 4u];
                const float4 gv = g4[c / 4u];
                norm_sq += xv.x * xv.x;
                dotv += xv.x * gv.x;
                norm_sq += xv.y * xv.y;
                dotv += xv.y * gv.y;
                norm_sq += xv.z * xv.z;
                dotv += xv.z * gv.z;
                norm_sq += xv.w * xv.w;
                dotv += xv.w * gv.w;
            }
            for (; c < width; ++c) {
                norm_sq += xs[c] * xs[c];
                dotv += xs[c] * gs[c];
            }
            proj = div_cr(dotv, max(norm_sq, 1.0e-12f));
            radius = max(sqrt_cr(norm_sq), 1.0e-6f);
        }
    } else if (FAST) {
        float norm_sq = 0.0f;
        float dotv = 0.0f;
        for (uint c = tid; c < width; c += 256u) {
            const float g = add ? ga[c] + gb[c] : ga[c];
            norm_sq += x[c] * x[c];
            dotv += x[c] * g;
        }
        norm_sq = tg_sum256(norm_sq, part, tid);
        dotv = tg_sum256(dotv, part, tid);
        if (tid == 0u) {
            proj = div_cr(dotv, max(norm_sq, 1.0e-12f));
            radius = max(sqrt_cr(norm_sq), 1.0e-6f);
        }
    } else if (tid == 0u) {
        float norm_sq = 0.0f;
        float dotv = 0.0f;
        for (uint c = 0u; c < width; ++c) {
            const float g = add ? ga[c] + gb[c] : ga[c];
            norm_sq += x[c] * x[c];
            dotv += x[c] * g;
        }
        proj = div_cr(dotv, max(norm_sq, 1.0e-12f));
        radius = max(sqrt_cr(norm_sq), 1.0e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < width; c += 256u) {
        const float g = add ? ga[c] + gb[c] : ga[c];
        grad[c] = g - proj * x[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tsq = 0.0f;
    if (FAST) {
        for (uint c = tid; c < width; c += 256u) {
            tsq += grad[c] * grad[c];
        }
        tsq = tg_sum256(tsq, part, tid);
    }
    if (tid == 0u) {
        if (MODE == 2u) {
            threadgroup const float4* g4 = (threadgroup const float4*)grad;
            uint c = 0u;
            for (; c + 4u <= width; c += 4u) {
                const float4 v = g4[c / 4u];
                tsq += v.x * v.x;
                tsq += v.y * v.y;
                tsq += v.z * v.z;
                tsq += v.w * v.w;
            }
            for (; c < width; ++c) {
                tsq += grad[c] * grad[c];
            }
        } else if (!FAST) {
            for (uint c = 0u; c < width; ++c) {
                tsq += grad[c] * grad[c];
            }
        }
        const float tangent = max(sqrt_cr(tsq), 1.0e-8f);
        const float clamp = params.w;
        float theta = min(div_cr(tangent, radius), clamp);
        theta = min(div_cr(theta * params.x + params.y, params.z), clamp);
        const float2 cs = cos_sin_cr(theta);
        coef = float4(cs.x, cs.y, tangent, radius);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < width; c += 256u) {
        out[c] = x[c] * coef.x + div_cr(grad[c], coef.z) * coef.w * coef.y;
    }
}

// Routeur, un threadgroup de 256 threads par ligne `row` : logit séquentiel par expert, σ,
// score biaisé ; le thread 0 prend les `k + 1` meilleurs scores biaisés
// (égalité : plus petit indice), somme les σ choisis dans cet ordre + 1e-20,
// poids `σ/somme·échelle`, puis range les `k` experts par indice croissant.
// `weights[k]` reçoit la marge `biaisé_k − biaisé_{k+1}`.
kernel void olala_router(
    device const float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device uint* ids [[buffer(3)]],
    device float* weights [[buffer(4)]],
    constant uint3& dims [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    device float* trace [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint hidden = dims.x;
    const uint experts = dims.y;
    const uint top_k = dims.z;
    x += ulong(row) * hidden;
    ids += row * top_k;
    weights += row * (top_k + 1u);
    trace += ulong(row) * 2u * experts;
    threadgroup float score[1024];
    threadgroup float biased[1024];
    for (uint e = tid; e < experts; e += 256u) {
        float acc = 0.0f;
        for (uint c = 0u; c < hidden; ++c) {
            acc += x[c] * gate[ulong(e) * hidden + c];
        }
        const float s = div_cr(1.0f, 1.0f + exp_cr(-acc));
        score[e] = s;
        biased[e] = s + bias[e];
        trace[e] = acc;
        trace[experts + e] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) {
        return;
    }
    uint chosen[65];
    float value[65];
    const uint picks = min(top_k + 1u, experts);
    for (uint j = 0u; j < picks; ++j) {
        uint best = 0u;
        float best_value = -INFINITY;
        bool found = false;
        for (uint e = 0u; e < experts; ++e) {
            if (biased[e] == -INFINITY) {
                continue;
            }
            if (!found || biased[e] > best_value) {
                best = e;
                best_value = biased[e];
                found = true;
            }
        }
        chosen[j] = best;
        value[j] = best_value;
        biased[best] = -INFINITY;
    }
    weights[top_k] = picks > top_k ? value[top_k - 1u] - value[top_k] : INFINITY;
    float sum = 0.0f;
    for (uint j = 0u; j < top_k; ++j) {
        sum += score[chosen[j]];
    }
    sum += 1.0e-20f;
    float w[64];
    for (uint j = 0u; j < top_k; ++j) {
        w[j] = div_cr(score[chosen[j]], sum) * scale;
    }
    for (uint j = 1u; j < top_k; ++j) {
        uint ce = chosen[j];
        float cw = w[j];
        uint i = j;
        while (i > 0u && chosen[i - 1u] > ce) {
            chosen[i] = chosen[i - 1u];
            w[i] = w[i - 1u];
            --i;
        }
        chosen[i] = ce;
        w[i] = cw;
    }
    for (uint j = 0u; j < top_k; ++j) {
        ids[j] = chosen[j];
        weights[j] = w[j];
    }
}

// Mode rapide, routeur en deux dispatchs. Logits : un simdgroup par expert
// `tg.y·8 + sg` de la ligne `tg.x`, lanes sur la largeur (lecture coalescée),
// `simd_sum` ; logit puis σ dans `trace` `[rows, 2, E]`.
kernel void olala_router_logits_fast(
    device const float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* trace [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint hidden = dims.x;
    const uint experts = dims.y;
    const uint e = tg.y * 8u + sg;
    if (e >= experts) {
        return;
    }
    x += ulong(tg.x) * hidden;
    device const float* g = gate + ulong(e) * hidden;
    float acc = 0.0f;
    for (uint c = lane; c < hidden; c += 32u) {
        acc += x[c] * g[c];
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        trace += ulong(tg.x) * 2u * experts;
        trace[e] = acc;
        trace[experts + e] = div_cr(1.0f, 1.0f + exp_cr(-acc));
    }
}

// Sélection : un simdgroup par ligne ; chacun des `k + 1` tours prend le
// meilleur score biaisé (égalité : plus petit indice) par `simd_max` puis
// `simd_min` des indices ; la lane 0 finit comme `olala_router`.
kernel void olala_router_select_fast(
    device const float* trace [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* ids [[buffer(2)]],
    device float* weights [[buffer(3)]],
    constant uint3& dims [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint experts = dims.y;
    const uint top_k = dims.z;
    device const float* score = trace + ulong(row) * 2u * experts + experts;
    ids += row * top_k;
    weights += row * (top_k + 1u);
    threadgroup float biased[1024];
    for (uint e = lane; e < experts; e += 32u) {
        biased[e] = score[e] + bias[e];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint chosen[65];
    float value[65];
    const uint picks = min(top_k + 1u, experts);
    for (uint j = 0u; j < picks; ++j) {
        float best_value = -INFINITY;
        uint best = 0xffffffffu;
        for (uint e = lane; e < experts; e += 32u) {
            const float v = biased[e];
            if (v != -INFINITY && (best == 0xffffffffu || v > best_value)) {
                best = e;
                best_value = v;
            }
        }
        const float top = simd_max(best_value);
        const uint pick = simd_min(best != 0xffffffffu && best_value == top ? best : 0xffffffffu);
        const uint chosen_e = pick == 0xffffffffu ? 0u : pick;
        chosen[j] = chosen_e;
        value[j] = top;
        if (lane == 0u) {
            biased[chosen_e] = -INFINITY;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane != 0u) {
        return;
    }
    weights[top_k] = picks > top_k ? value[top_k - 1u] - value[top_k] : INFINITY;
    float sum = 0.0f;
    for (uint j = 0u; j < top_k; ++j) {
        sum += score[chosen[j]];
    }
    sum += 1.0e-20f;
    float w[64];
    for (uint j = 0u; j < top_k; ++j) {
        w[j] = div_cr(score[chosen[j]], sum) * scale;
    }
    for (uint j = 1u; j < top_k; ++j) {
        uint ce = chosen[j];
        float cw = w[j];
        uint i = j;
        while (i > 0u && chosen[i - 1u] > ce) {
            chosen[i] = chosen[i - 1u];
            w[i] = w[i - 1u];
            --i;
        }
        chosen[i] = ce;
        w[i] = cw;
    }
    for (uint j = 0u; j < top_k; ++j) {
        ids[j] = chosen[j];
        weights[j] = w[j];
    }
}

// Entrée des experts choisis : `h[t, j, i] = relu²(latent_t · W_in[e_j, i])`,
// produit séquentiel, un thread par `(t, j, i)` (`dims.w` lignes).
template <typename T>
kernel void olala_expert_in(
    device const float* latent [[buffer(0)]],
    device const T* w_in [[buffer(1)]],
    device const uint* ids [[buffer(2)]],
    device float* h [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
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
    device const T* row = w_in + (ulong(ids[j]) * inter + i) * width;
    device const float* lat = latent + ulong(t) * width;
    float acc = 0.0f;
    for (uint c = 0u; c < width; ++c) {
        acc += lat[c] * float(row[c]);
    }
    const float m = max(acc, 0.0f);
    h[idx] = m * m;
}

// Sortie des experts : `out[t, c] = Σ_j (h_{t,j} · W_out[e_j, c])·p_{t,j}`,
// experts par indice croissant, produits séquentiels, un thread par `(t, c)`.
template <typename T>
kernel void olala_expert_out(
    device const float* h [[buffer(0)]],
    device const T* w_out [[buffer(1)]],
    device const uint* ids [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint width = dims.x;
    const uint inter = dims.y;
    const uint top_k = dims.z;
    if (idx >= dims.w * width) {
        return;
    }
    const uint t = idx / width;
    const uint c = idx % width;
    float acc = 0.0f;
    for (uint j = 0u; j < top_k; ++j) {
        const uint tj = t * top_k + j;
        device const T* row = w_out + (ulong(ids[tj]) * width + c) * inter;
        float d = 0.0f;
        for (uint i = 0u; i < inter; ++i) {
            d += h[ulong(tj) * inter + i] * float(row[i]);
        }
        acc += d * weights[t * (top_k + 1u) + j];
    }
    out[idx] = acc;
}

// Mode rapide : entrée des experts, un simdgroup par `(t, j, i)` (8 par
// threadgroup), lanes sur la largeur (lecture coalescée), `simd_sum`.
template <typename T>
kernel void olala_expert_in_fast(
    device const float* latent [[buffer(0)]],
    device const T* w_in [[buffer(1)]],
    device const uint* ids [[buffer(2)]],
    device float* h [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    const uint width = dims.x;
    const uint inter = dims.y;
    const uint idx = tg * 8u + sg;
    if (idx >= dims.w * dims.z * inter) {
        return;
    }
    const uint t = idx / (dims.z * inter);
    const uint j = idx / inter;
    const uint i = idx % inter;
    device const T* row = w_in + (ulong(ids[j]) * inter + i) * width;
    device const float* lat = latent + ulong(t) * width;
    float acc = 0.0f;
    for (uint c = lane; c < width; c += 32u) {
        acc += lat[c] * float(row[c]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        const float m = max(acc, 0.0f);
        h[idx] = m * m;
    }
}

// Mode rapide : sortie des experts, un simdgroup par `(t, c)` (8 par
// threadgroup), experts par indice croissant, lanes sur `inter`, `simd_sum`.
template <typename T>
kernel void olala_expert_out_fast(
    device const float* h [[buffer(0)]],
    device const T* w_out [[buffer(1)]],
    device const uint* ids [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    const uint width = dims.x;
    const uint inter = dims.y;
    const uint top_k = dims.z;
    const uint idx = tg * 8u + sg;
    if (idx >= dims.w * width) {
        return;
    }
    const uint t = idx / width;
    const uint c = idx % width;
    float acc = 0.0f;
    for (uint j = 0u; j < top_k; ++j) {
        const uint tj = t * top_k + j;
        device const T* row = w_out + (ulong(ids[tj]) * width + c) * inter;
        device const float* ht = h + ulong(tj) * inter;
        float d = 0.0f;
        for (uint i = lane; i < inter; i += 32u) {
            d += ht[i] * float(row[i]);
        }
        acc += simd_sum(d) * weights[t * (top_k + 1u) + j];
    }
    if (lane == 0u) {
        out[idx] = acc;
    }
}

// Mode rapide, morceau de plusieurs lignes : couples (ligne, rang) regroupés
// par expert, un threadgroup de 256 threads. `offsets[e]..offsets[e + 1]`
// borne les couples de l'expert `e` dans `slots` (ordre interne quelconque :
// chaque couple se calcule seul).
kernel void olala_moe_group(
    device const uint* ids [[buffer(0)]],
    device uint* offsets [[buffer(1)]],
    device uint* slots [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint experts = dims.x;
    const uint total = dims.y;
    threadgroup atomic_uint counts[1024];
    threadgroup uint start[1024];
    for (uint e = tid; e < experts; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < total; s += 256u) {
        atomic_fetch_add_explicit(&counts[ids[s]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint e = 0u; e < experts; ++e) {
            start[e] = acc;
            offsets[e] = acc;
            acc += atomic_load_explicit(&counts[e], memory_order_relaxed);
        }
        offsets[experts] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < experts; e += 256u) {
        atomic_store_explicit(&counts[e], start[e], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < total; s += 256u) {
        slots[atomic_fetch_add_explicit(&counts[ids[s]], 1u, memory_order_relaxed)] = s;
    }
}

// Entrée des experts regroupée : un simdgroup par ligne `i = tg.y·8 + sg`
// de l'expert `tg.x`, poids en registres une fois, puis chaque couple de
// l'expert ; même ordre de somme que `olala_expert_in_fast` (`width ≤ 512`).
template <typename T>
kernel void olala_expert_in_grouped(
    device const float* latent [[buffer(0)]],
    device const T* w_in [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device const uint* slots [[buffer(3)]],
    device float* h [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint width = dims.x;
    const uint inter = dims.y;
    const uint top_k = dims.z;
    const uint e = tg.x;
    const uint i = tg.y * 8u + sg;
    const uint b = offsets[e];
    const uint end = offsets[e + 1u];
    if (i >= inter || b == end) {
        return;
    }
    device const T* row = w_in + (ulong(e) * inter + i) * width;
    float w[16];
    for (uint m = 0u; m < 16u; ++m) {
        const uint c = lane + 32u * m;
        w[m] = c < width ? float(row[c]) : 0.0f;
    }
    for (uint u = b; u < end; ++u) {
        const uint slot = slots[u];
        device const float* lat = latent + ulong(slot / top_k) * width;
        float acc = 0.0f;
        for (uint m = 0u; m < 16u; ++m) {
            const uint c = lane + 32u * m;
            if (c < width) {
                acc += lat[c] * w[m];
            }
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            const float mx = max(acc, 0.0f);
            h[ulong(slot) * inter + i] = mx * mx;
        }
    }
}

// Sortie des experts regroupée : un simdgroup par ligne `c = tg.y·8 + sg`
// de l'expert `tg.x`, produit `h_slot · W_out[e, c]` de chaque couple dans
// `partial` ; même ordre de somme que `olala_expert_out_fast` (`inter ≤
// 1024`).
template <typename T>
kernel void olala_expert_out_grouped(
    device const float* h [[buffer(0)]],
    device const T* w_out [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device const uint* slots [[buffer(3)]],
    device float* partial [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint width = dims.x;
    const uint inter = dims.y;
    const uint e = tg.x;
    const uint c = tg.y * 8u + sg;
    const uint b = offsets[e];
    const uint end = offsets[e + 1u];
    if (c >= width || b == end) {
        return;
    }
    device const T* row = w_out + (ulong(e) * width + c) * inter;
    float w[32];
    for (uint m = 0u; m < 32u; ++m) {
        const uint i = lane + 32u * m;
        w[m] = i < inter ? float(row[i]) : 0.0f;
    }
    for (uint u = b; u < end; ++u) {
        const uint slot = slots[u];
        device const float* ht = h + ulong(slot) * inter;
        float d = 0.0f;
        for (uint m = 0u; m < 32u; ++m) {
            const uint i = lane + 32u * m;
            if (i < inter) {
                d += ht[i] * w[m];
            }
        }
        d = simd_sum(d);
        if (lane == 0u) {
            partial[ulong(slot) * width + c] = d;
        }
    }
}

// Réorganisation exacte du routeur : logits répartis sur des threadgroups
// de 64 threads (`e = tg.y·64 + tid` de la ligne `tg.x`, entrée copiée en
// mémoire de threadgroup, poids lus par float4), produit séquentiel et σ
// identiques à `olala_router` ; la sélection passe par
// `olala_router_select_fast`, identique à celle d'`olala_router`.
kernel void olala_router_logits_seq(
    device const float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* trace [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint hidden = dims.x;
    const uint experts = dims.y;
    const uint e = tg.y * 64u + tid;
    threadgroup float xs[2048];
    x += ulong(tg.x) * hidden;
    for (uint c = tid; c < hidden; c += 64u) {
        xs[c] = x[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e >= experts) {
        return;
    }
    float acc = 0.0f;
    device const float* g = gate + ulong(e) * hidden;
    uint c = 0u;
    // float4 seulement si chaque ligne de `gate` est alignée sur 16 octets ;
    // sinon la boucle scalaire fait toute la somme, dans le même ordre.
    const uint vec_end = (hidden & 3u) == 0u ? hidden : 0u;
    for (; c + 4u <= vec_end; c += 4u) {
        const float4 w = *(device const float4*)(g + c);
        acc += xs[c] * w.x;
        acc += xs[c + 1u] * w.y;
        acc += xs[c + 2u] * w.z;
        acc += xs[c + 3u] * w.w;
    }
    for (; c < hidden; ++c) {
        acc += xs[c] * g[c];
    }
    trace += ulong(tg.x) * 2u * experts;
    trace[e] = acc;
    trace[experts + e] = div_cr(1.0f, 1.0f + exp_cr(-acc));
}

// Réorganisation exacte des experts au prefill, regroupés par expert
// (`olala_moe_group`) : un threadgroup de 128 threads par (expert `tg.x`,
// tuile `tg.y` de 128 sorties), un thread par sortie `n`. Les poids `[128,
// 32]` et les entrées `[8 couples, 32]` passent par la mémoire de threadgroup
// (lectures coalescées, poids lus une fois pour 8 couples) ; chaque thread
// garde la somme séquentielle de l'exact sur `k` croissant, un accumulateur
// par couple. `IN` : entrée (ligne `slot / k` de `x`, relu²), sinon sortie
// (ligne `slot` de `x`, produit brut dans `out`, puis `olala_expert_combine`).
template <typename T, bool IN>
kernel void olala_expert_grouped_seq(
    device const float* x [[buffer(0)]],
    device const T* w [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device const uint* slots [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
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
                    ? float(w[(ulong(e) * ndim + n0 + r) * kdim + k0 + c])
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

template [[host_name("olala_expert_in_seq_f32")]] kernel void olala_expert_grouped_seq<float, true>(
    device const float*, device const float*, device const uint*, device const uint*,
    device float*, constant uint4&, uint, uint2);
template [[host_name("olala_expert_in_seq_bf16")]] kernel void olala_expert_grouped_seq<bfloat, true>(
    device const float*, device const bfloat*, device const uint*, device const uint*,
    device float*, constant uint4&, uint, uint2);
template [[host_name("olala_expert_out_seq_f32")]] kernel void olala_expert_grouped_seq<float, false>(
    device const float*, device const float*, device const uint*, device const uint*,
    device float*, constant uint4&, uint, uint2);
template [[host_name("olala_expert_out_seq_bf16")]] kernel void olala_expert_grouped_seq<bfloat, false>(
    device const float*, device const bfloat*, device const uint*, device const uint*,
    device float*, constant uint4&, uint, uint2);

// Réorganisation exacte de la sortie des experts : un thread par
// `(t, j, c)`, produit séquentiel identique à `olala_expert_out`, puis
// `olala_expert_combine`.
template <typename T>
kernel void olala_expert_out_parts(
    device const float* h [[buffer(0)]],
    device const T* w_out [[buffer(1)]],
    device const uint* ids [[buffer(2)]],
    device float* partial [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    const uint width = dims.x;
    const uint inter = dims.y;
    if (idx >= dims.w * dims.z * width) {
        return;
    }
    const uint tj = idx / width;
    const uint c = idx % width;
    device const T* row = w_out + (ulong(ids[tj]) * width + c) * inter;
    float d = 0.0f;
    for (uint i = 0u; i < inter; ++i) {
        d += h[ulong(tj) * inter + i] * float(row[i]);
    }
    partial[idx] = d;
}

template [[host_name("olala_expert_out_parts_f32")]] kernel void olala_expert_out_parts<float>(
    device const float*, device const float*, device const uint*, device float*,
    constant uint4&, uint);
template [[host_name("olala_expert_out_parts_bf16")]] kernel void olala_expert_out_parts<bfloat>(
    device const float*, device const bfloat*, device const uint*, device float*,
    constant uint4&, uint);

// Somme pondérée des experts de chaque ligne dans l'ordre des rangs, comme
// `olala_expert_out` et `olala_expert_out_fast`, un thread par `(t, c)`.
kernel void olala_expert_combine(
    device const float* partial [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    const uint width = dims.x;
    const uint top_k = dims.z;
    if (idx >= dims.w * width) {
        return;
    }
    const uint t = idx / width;
    const uint c = idx % width;
    float acc = 0.0f;
    for (uint j = 0u; j < top_k; ++j) {
        acc += partial[ulong(t * top_k + j) * width + c] * weights[t * (top_k + 1u) + j];
    }
    out[idx] = acc;
}

template [[host_name("olala_expert_in_grouped_f32")]] kernel void olala_expert_in_grouped<float>(
    device const float*, device const float*, device const uint*, device const uint*,
    device float*, constant uint4&, uint, uint, uint2);
template [[host_name("olala_expert_in_grouped_bf16")]] kernel void olala_expert_in_grouped<bfloat>(
    device const float*, device const bfloat*, device const uint*, device const uint*,
    device float*, constant uint4&, uint, uint, uint2);
template [[host_name("olala_expert_out_grouped_f32")]] kernel void olala_expert_out_grouped<float>(
    device const float*, device const float*, device const uint*, device const uint*,
    device float*, constant uint4&, uint, uint, uint2);
template [[host_name("olala_expert_out_grouped_bf16")]] kernel void olala_expert_out_grouped<bfloat>(
    device const float*, device const bfloat*, device const uint*, device const uint*,
    device float*, constant uint4&, uint, uint, uint2);

template [[host_name("olala_expert_in_fast_f32")]] kernel void olala_expert_in_fast<float>(
    device const float*, device const float*, device const uint*, device float*,
    constant uint4&, uint, uint, uint);
template [[host_name("olala_expert_in_fast_bf16")]] kernel void olala_expert_in_fast<bfloat>(
    device const float*, device const bfloat*, device const uint*, device float*,
    constant uint4&, uint, uint, uint);
template [[host_name("olala_expert_out_fast_f32")]] kernel void olala_expert_out_fast<float>(
    device const float*, device const float*, device const uint*, device const float*,
    device float*, constant uint4&, uint, uint, uint);
template [[host_name("olala_expert_out_fast_bf16")]] kernel void olala_expert_out_fast<bfloat>(
    device const float*, device const bfloat*, device const uint*, device const float*,
    device float*, constant uint4&, uint, uint, uint);
template [[host_name("olala_geodesic")]] kernel void olala_geodesic<0u>(
    device const float*, device const float*, device const float*, device float*,
    constant uint2&, constant float4&, uint, uint);
template [[host_name("olala_geodesic_fast")]] kernel void olala_geodesic<1u>(
    device const float*, device const float*, device const float*, device float*,
    constant uint2&, constant float4&, uint, uint);
template [[host_name("olala_geodesic_reorg")]] kernel void olala_geodesic<2u>(
    device const float*, device const float*, device const float*, device float*,
    constant uint2&, constant float4&, uint, uint);
template [[host_name("olala_expert_in_f32")]] kernel void olala_expert_in<float>(
    device const float*, device const float*, device const uint*, device float*,
    constant uint4&, uint);
template [[host_name("olala_expert_in_bf16")]] kernel void olala_expert_in<bfloat>(
    device const float*, device const bfloat*, device const uint*, device float*,
    constant uint4&, uint);
template [[host_name("olala_expert_out_f32")]] kernel void olala_expert_out<float>(
    device const float*, device const float*, device const uint*, device const float*,
    device float*, constant uint4&, uint);
template [[host_name("olala_expert_out_bf16")]] kernel void olala_expert_out<bfloat>(
    device const float*, device const bfloat*, device const uint*, device const float*,
    device float*, constant uint4&, uint);

// Embedding normalisé L2 du token `ids[row]` (`OlalaReference::embed`), 256
// threads par ligne : somme séquentielle par le thread 0, plancher 1e-12, divisions
// correctement arrondies.
kernel void olala_embed(
    device const bfloat* table [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint* ids [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    device const bfloat* row = table + ulong(ids[t]) * width;
    out += ulong(t) * width;
    threadgroup float norm;
    if (tid == 0u) {
        float ss = 0.0f;
        for (uint c = 0u; c < width; ++c) {
            const float v = float(row[c]);
            ss += v * v;
        }
        norm = max(sqrt_cr(ss), 1.0e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < width; c += 256u) {
        out[c] = div_cr(float(row[c]), norm);
    }
}

// relu² en place.
kernel void olala_relu2(
    device float* v [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint idx [[thread_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    if (idx < n) {
        const float m = max(v[idx], 0.0f);
        v[idx] = m * m;
    }
}
"#;

/// Pipelines de la fin de bloc ; experts `[f32, bf16]`.
struct Kernels {
    geodesic: ComputePipelineState,
    /// Routeur exact, ou logits du routeur rapide.
    router: ComputePipelineState,
    /// Sélection top-k du routeur rapide.
    router_select: ComputePipelineState,
    /// Regroupement par expert et experts regroupés du prefill rapide.
    group: ComputePipelineState,
    expert_in_grouped: [ComputePipelineState; 2],
    expert_out_grouped: [ComputePipelineState; 2],
    combine: ComputePipelineState,
    /// Réorganisations exactes : logits séquentiels répartis, sortie des
    /// experts par `(t, j, c)`.
    router_seq: ComputePipelineState,
    expert_out_parts: [ComputePipelineState; 2],
    geodesic_reorg: ComputePipelineState,
    /// Experts regroupés exacts du prefill réorganisé.
    expert_in_seq: [ComputePipelineState; 2],
    expert_out_seq: [ComputePipelineState; 2],
    expert_in: [ComputePipelineState; 2],
    expert_out: [ComputePipelineState; 2],
    relu2: ComputePipelineState,
    embed: ComputePipelineState,
    /// Affine experts (`quant.rs`) for u4 then u8, compiled only for a
    /// quantized session.
    quant: Option<[QuantKernels; 2]>,
}

/// Exact-order affine expert kernels: decode in, decode out parts, prefill
/// grouped in and out.
struct QuantKernels {
    expert_in: ComputePipelineState,
    expert_out_parts: ComputePipelineState,
    expert_in_seq: ComputePipelineState,
    expert_out_seq: ComputePipelineState,
}

/// Poids empilés des experts routés, bf16 quand le checkpoint l'est
/// exactement (lecture sans perte), f32 sinon ; affine codes when quantized
/// (`w_in`/`w_out` then hold the packed codes).
struct Experts {
    w_in: Buffer,
    w_out: Buffer,
    bf16: bool,
    affine: Option<AffineScales>,
}

/// Widths, bf16 scales and biases of the affine expert stacks.
struct AffineScales {
    in_bits: usize,
    out_bits: usize,
    in_scales: Buffer,
    in_biases: Buffer,
    out_scales: Buffer,
    out_biases: Buffer,
}

/// Fin de bloc résidente d'une couche.
struct Layer {
    gate: Buffer,
    expert_bias: Buffer,
    down: MetalLinearWeightBuffers,
    up: MetalLinearWeightBuffers,
    fc_1: MetalLinearWeightBuffers,
    fc_2: MetalLinearWeightBuffers,
    experts: Experts,
    /// `(scale, bias)` des géodésiques du mélangeur et du MLP.
    geo: [(f32, f32); 2],
}

/// Intermédiaires partagés par les couches.
struct Scratch {
    mid: Buffer,
    latent: Buffer,
    ids: Buffer,
    /// `[k]` poids puis la marge du routeur.
    weights: Buffer,
    h: Buffer,
    routed_latent: Buffer,
    routed: Buffer,
    shared_h: Buffer,
    shared: Buffer,
    /// `[E]` logits puis `[E]` σ du routeur, pour le diagnostic des bascules.
    trace: Buffer,
    /// `[E + 1]` bornes des couples de chaque expert dans `slots`.
    offsets: Buffer,
    /// `[rows·k]` couples `t·k + j` triés par expert.
    slots: Buffer,
    /// `[rows·k, latent]` produits de sortie de chaque couple.
    partial: Buffer,
}

/// Dimensions du MoE.
#[derive(Clone, Copy)]
struct Dims {
    hidden: usize,
    experts: usize,
    top_k: usize,
    latent: usize,
    inter: usize,
    shared_inter: usize,
}

/// Géodésiques et MoE d'Olala sur Metal.
pub(super) struct OlalaMoeMetal {
    executor: MetalExecutor,
    kernels: Kernels,
    dims: Dims,
    scale: f32,
    layers: Vec<Layer>,
    scratch: Scratch,
    /// Lignes au plus par passe.
    rows: usize,
    /// Kernels rapides (sommes en arbre, un simdgroup par produit scalaire
    /// des experts et du routeur) au lieu des kernels exacts.
    fast: bool,
    /// Réorganisations identiques au bit (routeur, sortie des experts).
    reorg: bool,
    /// Mesure : seule l'étape `k` de [`Self::encode`] est encodée (géodésique,
    /// routeur, down, entrée et sortie des experts, up, expert partagé,
    /// géodésique finale, de 0 à 7).
    #[cfg(test)]
    pub(super) only: std::cell::Cell<Option<u32>>,
}

/// Convertit en bf16 si chaque valeur l'est exactement.
pub(super) fn exact_bf16(data: &[f32]) -> Option<Vec<u16>> {
    data.iter()
        .all(|v| v.to_bits() & 0xffff == 0)
        .then(|| data.iter().map(|v| (v.to_bits() >> 16) as u16).collect())
}

fn experts_buffers(executor: &MetalExecutor, w_in: &[f32], w_out: &[f32]) -> Experts {
    let raw = |data: &[u16]| {
        executor.device().new_buffer_with_data(
            data.as_ptr().cast(),
            std::mem::size_of_val(data) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    match (exact_bf16(w_in), exact_bf16(w_out)) {
        (Some(a), Some(b)) => Experts {
            w_in: raw(&a),
            w_out: raw(&b),
            bf16: true,
            affine: None,
        },
        _ => Experts {
            w_in: f32_buffer(executor, w_in),
            w_out: f32_buffer(executor, w_out),
            bf16: false,
            affine: None,
        },
    }
}

fn affine_experts(executor: &MetalExecutor, w_in: &OlalaAffine, w_out: &OlalaAffine) -> Experts {
    let raw = |bytes: &[u8]| {
        executor.device().new_buffer_with_data(
            bytes.as_ptr().cast(),
            bytes.len() as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    Experts {
        w_in: raw(bytemuck::cast_slice(&w_in.packed)),
        w_out: raw(bytemuck::cast_slice(&w_out.packed)),
        bf16: false,
        affine: Some(AffineScales {
            in_bits: w_in.bits,
            out_bits: w_out.bits,
            in_scales: raw(bytemuck::cast_slice(&w_in.scales)),
            in_biases: raw(bytemuck::cast_slice(&w_in.biases)),
            out_scales: raw(bytemuck::cast_slice(&w_out.scales)),
            out_biases: raw(bytemuck::cast_slice(&w_out.biases)),
        }),
    }
}

impl Dims {
    fn new(c: &OlalaConfig) -> Result<Self> {
        if c.hidden > 2048 || c.experts > 1024 || c.top_k == 0 || c.top_k > 64 {
            return Err(InferError::Config(format!(
                "olala Metal : hidden {}, experts {}, top_k {} non supportés",
                c.hidden, c.experts, c.top_k
            )));
        }
        Ok(Self {
            hidden: c.hidden,
            experts: c.experts,
            top_k: c.top_k,
            latent: c.routed_dim,
            inter: c.routed_inter,
            shared_inter: c.shared_inter,
        })
    }

    fn moe(self, rows: usize) -> [u32; 4] {
        [
            self.latent as u32,
            self.inter as u32,
            self.top_k as u32,
            rows as u32,
        ]
    }
}

/// Affine expert kernels for `bits`, `None` without quantization. They
/// mirror the exact-order kernels picked by the reorganized default, so a
/// quantized session needs `reorg` without `reductions`.
fn quant_kernels(
    executor: &MetalExecutor,
    quantized: bool,
    fast: OlalaFast,
) -> Result<Option<[QuantKernels; 2]>> {
    if !quantized {
        return Ok(None);
    }
    if !fast.reorg || fast.reductions {
        return Err(InferError::Config(
            "olala: quantized experts need the reorg lever without reductions".into(),
        ));
    }
    let kernels = |bits: usize| -> Result<QuantKernels> {
        let [expert_in, expert_out_parts, expert_in_seq, expert_out_seq] = pipelines(
            executor,
            quant::SOURCE,
            [
                format!("olala_expert_in_q{bits}").as_str(),
                format!("olala_expert_out_parts_q{bits}").as_str(),
                format!("olala_expert_in_seq_q{bits}").as_str(),
                format!("olala_expert_out_seq_q{bits}").as_str(),
            ],
        )?;
        Ok(QuantKernels {
            expert_in,
            expert_out_parts,
            expert_in_seq,
            expert_out_seq,
        })
    };
    Ok(Some([kernels(4)?, kernels(8)?]))
}

impl OlalaMoeMetal {
    /// Charge les géodésiques et MoE de toutes les couches de `reference`,
    /// intermédiaires dimensionnés pour `rows` tokens par passe.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur de config, de lecture ou de compilation Metal.
    pub(super) fn new(reference: &OlalaReference, rows: usize, fast: OlalaFast) -> Result<Self> {
        let ckpt = reference.checkpoint();
        let c = &ckpt.config;
        let dims = Dims::new(c)?;
        let executor = MetalExecutor::new()?;
        let fast_or = |fast_name, exact_name| {
            if fast.reductions {
                fast_name
            } else {
                exact_name
            }
        };
        let [geodesic, router, in_f32, in_bf16, out_f32, out_bf16, relu2, embed, router_select, group, in_grouped_f32, in_grouped_bf16, out_grouped_f32, out_grouped_bf16, combine, router_seq, parts_f32, parts_bf16, geodesic_reorg, in_seq_f32, in_seq_bf16, out_seq_f32, out_seq_bf16] =
            pipelines(
                &executor,
                SOURCE,
                [
                    fast_or("olala_geodesic_fast", "olala_geodesic"),
                    fast_or("olala_router_logits_fast", "olala_router"),
                    fast_or("olala_expert_in_fast_f32", "olala_expert_in_f32"),
                    fast_or("olala_expert_in_fast_bf16", "olala_expert_in_bf16"),
                    fast_or("olala_expert_out_fast_f32", "olala_expert_out_f32"),
                    fast_or("olala_expert_out_fast_bf16", "olala_expert_out_bf16"),
                    "olala_relu2",
                    "olala_embed",
                    "olala_router_select_fast",
                    "olala_moe_group",
                    "olala_expert_in_grouped_f32",
                    "olala_expert_in_grouped_bf16",
                    "olala_expert_out_grouped_f32",
                    "olala_expert_out_grouped_bf16",
                    "olala_expert_combine",
                    "olala_router_logits_seq",
                    "olala_expert_out_parts_f32",
                    "olala_expert_out_parts_bf16",
                    "olala_geodesic_reorg",
                    "olala_expert_in_seq_f32",
                    "olala_expert_in_seq_bf16",
                    "olala_expert_out_seq_f32",
                    "olala_expert_out_seq_bf16",
                ],
            )?;
        let kernels = Kernels {
            geodesic,
            router,
            expert_in: [in_f32, in_bf16],
            expert_out: [out_f32, out_bf16],
            relu2,
            embed,
            router_select,
            group,
            expert_in_grouped: [in_grouped_f32, in_grouped_bf16],
            expert_out_grouped: [out_grouped_f32, out_grouped_bf16],
            combine,
            router_seq,
            expert_out_parts: [parts_f32, parts_bf16],
            geodesic_reorg,
            expert_in_seq: [in_seq_f32, in_seq_bf16],
            expert_out_seq: [out_seq_f32, out_seq_bf16],
            quant: quant_kernels(&executor, ckpt.quant_bits().is_some() && fast.weights, fast)?,
        };
        let mut layers = Vec::with_capacity(c.layer_kinds.len());
        for index in 0..c.layer_kinds.len() {
            let l = format!("model.layers.{index}.");
            let m = format!("{l}mlp.");
            let mat = |n: &str| ckpt.matrix(&format!("{m}{n}.weight"));
            let s = |n: &str| ckpt.scalar(&format!("{l}{n}"));
            let dense = |rows: usize, cols: usize, n: &str| {
                let name = format!("{m}{n}.weight");
                weights(
                    &executor,
                    rows,
                    rows,
                    cols,
                    mat(n)?.data(),
                    fast.weights,
                    ckpt.affine(&name)?.as_deref(),
                )
            };
            let (in_name, out_name) = (
                format!("{m}experts.experts.weight"),
                format!("{m}experts.output_experts.weight"),
            );
            let affine = match (
                &kernels.quant,
                ckpt.affine(&in_name)?,
                ckpt.affine(&out_name)?,
            ) {
                (Some(_), Some(a), Some(b)) => Some((a, b)),
                _ => None,
            };
            let experts = match affine {
                Some((a, b)) => affine_experts(&executor, &a, &b),
                None => {
                    experts_buffers(&executor, &ckpt.floats(&in_name)?, &ckpt.floats(&out_name)?)
                }
            };
            layers.push(Layer {
                gate: f32_buffer(&executor, mat("moe_gate")?.data()),
                expert_bias: f32_buffer(&executor, &ckpt.floats(&format!("{m}expert_bias"))?),
                down: dense(dims.latent, dims.hidden, "down_proj")?,
                up: dense(dims.hidden, dims.latent, "up_proj")?,
                fc_1: dense(dims.shared_inter, dims.hidden, "shared_experts.fc_1")?,
                fc_2: dense(dims.hidden, dims.shared_inter, "shared_experts.fc_2")?,
                experts,
                geo: [
                    (s("geodesic_mixer.scale")?, s("geodesic_mixer.bias")?),
                    (s("geodesic_mlp.scale")?, s("geodesic_mlp.bias")?),
                ],
            });
        }
        let buffer = |len: usize| f32_buffer(&executor, &vec![0.0; rows * len]);
        let scratch = Scratch {
            mid: buffer(dims.hidden),
            latent: buffer(dims.latent),
            ids: buffer(dims.top_k),
            weights: buffer(dims.top_k + 1),
            h: buffer(dims.top_k * dims.inter),
            routed_latent: buffer(dims.latent),
            routed: buffer(dims.hidden),
            shared_h: buffer(dims.shared_inter),
            shared: buffer(dims.hidden),
            trace: buffer(2 * dims.experts),
            offsets: f32_buffer(&executor, &vec![0.0; dims.experts + 1]),
            slots: buffer(dims.top_k),
            partial: buffer(dims.top_k * dims.latent),
        };
        Ok(Self {
            executor,
            kernels,
            dims,
            scale: c.routed_scale,
            layers,
            scratch,
            rows,
            fast: fast.reductions,
            reorg: fast.reorg,
            #[cfg(test)]
            only: std::cell::Cell::new(None),
        })
    }

    /// Experts choisis (indices croissants) et marge du routeur du dernier
    /// bloc encodé, à lire après exécution du command buffer.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si un buffer est illisible.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    pub(super) fn route(&self) -> Result<(Vec<usize>, f32)> {
        let k = self.dims.top_k;
        // Les indices u32 relus comme f32 gardent leurs bits.
        let ids = read_f32_buffer(&self.scratch.ids, k)?;
        let weights = read_f32_buffer(&self.scratch.weights, k + 1)?;
        Ok((
            ids.iter().map(|v| v.to_bits() as usize).collect(),
            weights[k],
        ))
    }

    /// Entrée du routeur (sortie de la première géodésique), logits et σ du
    /// dernier bloc encodé, pour diagnostiquer une bascule de routage.
    #[cfg(test)]
    pub(super) fn router_trace(&self) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let e = self.dims.experts;
        let mut trace = read_f32_buffer(&self.scratch.trace, 2 * e)?;
        let sigma = trace.split_off(e);
        Ok((
            read_f32_buffer(&self.scratch.mid, self.dims.hidden)?,
            trace,
            sigma,
        ))
    }

    /// Encode les embeddings normalisés des tokens `ids` (au plus
    /// [`super::MAX_ROWS`], passés en `set_bytes`) depuis `table` (bf16
    /// `[vocab, hidden]`) dans `out` `[ids.len(), hidden]`.
    pub(super) fn encode_embed(
        &self,
        encoder: &ComputeCommandEncoderRef,
        table: &Buffer,
        ids: &[u32],
        out: &Buffer,
    ) {
        encoder.set_compute_pipeline_state(&self.kernels.embed);
        bind(encoder, &[table, out]);
        encoder.set_bytes(2, std::mem::size_of_val(ids) as u64, ids.as_ptr().cast());
        set_value(encoder, 3, &(self.dims.hidden as u32));
        dispatch(encoder, (ids.len(), 1), 256);
    }

    fn encode_geodesic(
        &self,
        encoder: &ComputeCommandEncoderRef,
        buffers: [&Buffer; 4],
        add: bool,
        (scale, bias): (f32, f32),
        layer: usize,
        rows: usize,
    ) {
        encoder.set_compute_pipeline_state(if self.reorg && !self.fast {
            &self.kernels.geodesic_reorg
        } else {
            &self.kernels.geodesic
        });
        bind(encoder, &buffers);
        set_value(encoder, 4, &[self.dims.hidden as u32, u32::from(add)]);
        set_value(
            encoder,
            5,
            &[scale, bias, (layer + 1) as f32, std::f32::consts::FRAC_PI_4],
        );
        dispatch(encoder, (rows, 1), 256);
    }

    /// Encode la fin du bloc `layer` sur `rows` tokens : entrée `x` et sortie
    /// `y` du mélangeur (`[rows, hidden]` f32) → résiduel de sortie `out`.
    /// Chaque ligne refait le calcul d'un token seul, dans le même ordre f32.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `layer` n'existe pas, si `rows` dépasse la
    /// capacité ou sur encodage d'un matmul.
    pub(super) fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        layer: usize,
        x: &Buffer,
        y: &Buffer,
        out: &Buffer,
        rows: usize,
    ) -> Result<()> {
        let d = self.dims;
        let s = &self.scratch;
        if rows == 0 || rows > self.rows {
            return Err(InferError::Shape(format!(
                "olala Metal : {rows} lignes pour une capacité de {}",
                self.rows
            )));
        }
        let w = self
            .layers
            .get(layer)
            .ok_or_else(|| InferError::Config(format!("olala Metal : couche {layer} absente")))?;
        if self.step(0) {
            self.encode_geodesic(encoder, [x, y, y, &s.mid], false, w.geo[0], layer, rows);
        }
        if self.step(1) {
            self.encode_router(encoder, w, rows);
        }
        let matmul =
            |input: &Buffer, in_dim: usize, weight: &MetalLinearWeightBuffers, output: &Buffer| {
                linear(&self.executor, encoder, input, rows, in_dim, weight, output)
            };
        if self.step(2) {
            matmul(&s.mid, d.hidden, &w.down, &s.latent)?;
        }
        // Morceau de plusieurs lignes : couples regroupés par expert, poids
        // lus une fois par morceau ; mêmes sommes que le chemin par ligne.
        let grouped = self.fast && rows > 1 && d.latent <= 512 && d.inter <= 1024;
        if self.step(3) {
            self.encode_experts_in(encoder, w, rows, grouped);
        }
        if self.step(4) {
            self.encode_experts_out(encoder, w, rows, grouped);
        }
        if self.step(5) {
            matmul(&s.routed_latent, d.latent, &w.up, &s.routed)?;
        }
        if self.step(6) {
            matmul(&s.mid, d.hidden, &w.fc_1, &s.shared_h)?;
            encoder.set_compute_pipeline_state(&self.kernels.relu2);
            bind(encoder, &[&s.shared_h]);
            set_value(encoder, 1, &((rows * d.shared_inter) as u32));
            dispatch(encoder, ((rows * d.shared_inter).div_ceil(256), 1), 256);
            matmul(&s.shared_h, d.shared_inter, &w.fc_2, &s.shared)?;
        }
        if self.step(7) {
            self.encode_geodesic(
                encoder,
                [&s.mid, &s.shared, &s.routed, out],
                true,
                w.geo[1],
                layer,
                rows,
            );
        }
        Ok(())
    }

    /// Routeur : experts choisis `ids`, poids et marge `weights`, logits et σ
    /// dans `trace` (rapide, réorganisé exact ou exact).
    fn encode_router(&self, encoder: &ComputeCommandEncoderRef, w: &Layer, rows: usize) {
        let (d, s) = (self.dims, &self.scratch);
        let dims = [d.hidden as u32, d.experts as u32, d.top_k as u32];
        if !(self.fast || self.reorg) {
            encoder.set_compute_pipeline_state(&self.kernels.router);
            bind(
                encoder,
                &[&s.mid, &w.gate, &w.expert_bias, &s.ids, &s.weights],
            );
            set_value(encoder, 5, &dims);
            set_value(encoder, 6, &self.scale);
            encoder.set_buffer(7, Some(&s.trace), 0);
            dispatch(encoder, (rows, 1), 256);
            return;
        }
        bind(encoder, &[&s.mid, &w.gate, &s.trace]);
        set_value(encoder, 3, &dims);
        if self.fast {
            encoder.set_compute_pipeline_state(&self.kernels.router);
            dispatch(encoder, (rows, d.experts.div_ceil(8)), 256);
        } else {
            encoder.set_compute_pipeline_state(&self.kernels.router_seq);
            dispatch(encoder, (rows, d.experts.div_ceil(64)), 64);
        }
        encoder.set_compute_pipeline_state(&self.kernels.router_select);
        bind(encoder, &[&s.trace, &w.expert_bias, &s.ids, &s.weights]);
        set_value(encoder, 4, &dims);
        set_value(encoder, 5, &self.scale);
        dispatch(encoder, (rows, 1), 32);
    }

    /// Entrée des experts choisis `h` : regroupée par expert (`grouped`), ou
    /// par ligne (un simdgroup par sortie en rapide, un thread sinon).
    fn encode_experts_in(
        &self,
        encoder: &ComputeCommandEncoderRef,
        w: &Layer,
        rows: usize,
        grouped: bool,
    ) {
        let (d, s) = (self.dims, &self.scratch);
        if let (Some(qs), Some(a)) = (&self.kernels.quant, &w.experts.affine) {
            let q = &qs[usize::from(a.in_bits == 8)];
            if self.seq_grouped(rows) {
                self.encode_group(encoder, rows);
                encoder.set_compute_pipeline_state(&q.expert_in_seq);
                bind(
                    encoder,
                    &[&s.latent, &w.experts.w_in, &s.offsets, &s.slots, &s.h],
                );
                set_value(
                    encoder,
                    5,
                    &[d.latent as u32, d.inter as u32, d.top_k as u32, 0],
                );
                encoder.set_buffer(6, Some(&a.in_scales), 0);
                encoder.set_buffer(7, Some(&a.in_biases), 0);
                dispatch(encoder, (d.experts, d.inter.div_ceil(128)), 128);
            } else {
                encoder.set_compute_pipeline_state(&q.expert_in);
                bind(encoder, &[&s.latent, &w.experts.w_in, &s.ids, &s.h]);
                set_value(encoder, 4, &d.moe(rows));
                encoder.set_buffer(5, Some(&a.in_scales), 0);
                encoder.set_buffer(6, Some(&a.in_biases), 0);
                dispatch(encoder, ((rows * d.top_k * d.inter).div_ceil(256), 1), 256);
            }
            return;
        }
        let variant = usize::from(w.experts.bf16);
        if self.seq_grouped(rows) {
            self.encode_group(encoder, rows);
            encoder.set_compute_pipeline_state(&self.kernels.expert_in_seq[variant]);
            bind(
                encoder,
                &[&s.latent, &w.experts.w_in, &s.offsets, &s.slots, &s.h],
            );
            set_value(
                encoder,
                5,
                &[d.latent as u32, d.inter as u32, d.top_k as u32, 0],
            );
            dispatch(encoder, (d.experts, d.inter.div_ceil(128)), 128);
            return;
        }
        if grouped {
            encoder.set_compute_pipeline_state(&self.kernels.group);
            bind(encoder, &[&s.ids, &s.offsets, &s.slots]);
            set_value(encoder, 3, &[d.experts as u32, (rows * d.top_k) as u32]);
            dispatch(encoder, (1, 1), 256);
            encoder.set_compute_pipeline_state(&self.kernels.expert_in_grouped[variant]);
            bind(
                encoder,
                &[&s.latent, &w.experts.w_in, &s.offsets, &s.slots, &s.h],
            );
            set_value(encoder, 5, &d.moe(rows));
            dispatch(encoder, (d.experts, d.inter.div_ceil(8)), 256);
            return;
        }
        let per_group = if self.fast { 8 } else { 256 };
        encoder.set_compute_pipeline_state(&self.kernels.expert_in[variant]);
        bind(encoder, &[&s.latent, &w.experts.w_in, &s.ids, &s.h]);
        set_value(encoder, 4, &d.moe(rows));
        dispatch(
            encoder,
            ((rows * d.top_k * d.inter).div_ceil(per_group), 1),
            256,
        );
    }

    /// Sortie des experts, somme pondérée dans `routed_latent` : regroupée,
    /// réorganisée exacte par `(t, j, c)`, ou par ligne.
    fn encode_experts_out(
        &self,
        encoder: &ComputeCommandEncoderRef,
        w: &Layer,
        rows: usize,
        grouped: bool,
    ) {
        let (d, s) = (self.dims, &self.scratch);
        let variant = usize::from(w.experts.bf16);
        if grouped || (self.reorg && !self.fast) {
            if let (Some(qs), Some(a)) = (&self.kernels.quant, &w.experts.affine) {
                let q = &qs[usize::from(a.out_bits == 8)];
                if self.seq_grouped(rows) {
                    encoder.set_compute_pipeline_state(&q.expert_out_seq);
                    bind(
                        encoder,
                        &[&s.h, &w.experts.w_out, &s.offsets, &s.slots, &s.partial],
                    );
                    set_value(
                        encoder,
                        5,
                        &[d.inter as u32, d.latent as u32, d.top_k as u32, 0],
                    );
                    encoder.set_buffer(6, Some(&a.out_scales), 0);
                    encoder.set_buffer(7, Some(&a.out_biases), 0);
                    dispatch(encoder, (d.experts, d.latent.div_ceil(128)), 128);
                } else {
                    encoder.set_compute_pipeline_state(&q.expert_out_parts);
                    bind(encoder, &[&s.h, &w.experts.w_out, &s.ids, &s.partial]);
                    set_value(encoder, 4, &d.moe(rows));
                    encoder.set_buffer(5, Some(&a.out_scales), 0);
                    encoder.set_buffer(6, Some(&a.out_biases), 0);
                    dispatch(encoder, ((rows * d.top_k * d.latent).div_ceil(256), 1), 256);
                }
            } else if self.seq_grouped(rows) {
                encoder.set_compute_pipeline_state(&self.kernels.expert_out_seq[variant]);
                bind(
                    encoder,
                    &[&s.h, &w.experts.w_out, &s.offsets, &s.slots, &s.partial],
                );
                set_value(
                    encoder,
                    5,
                    &[d.inter as u32, d.latent as u32, d.top_k as u32, 0],
                );
                dispatch(encoder, (d.experts, d.latent.div_ceil(128)), 128);
            } else if grouped {
                encoder.set_compute_pipeline_state(&self.kernels.expert_out_grouped[variant]);
                bind(
                    encoder,
                    &[&s.h, &w.experts.w_out, &s.offsets, &s.slots, &s.partial],
                );
                set_value(encoder, 5, &d.moe(rows));
                dispatch(encoder, (d.experts, d.latent.div_ceil(8)), 256);
            } else {
                encoder.set_compute_pipeline_state(&self.kernels.expert_out_parts[variant]);
                bind(encoder, &[&s.h, &w.experts.w_out, &s.ids, &s.partial]);
                set_value(encoder, 4, &d.moe(rows));
                dispatch(encoder, ((rows * d.top_k * d.latent).div_ceil(256), 1), 256);
            }
            encoder.set_compute_pipeline_state(&self.kernels.combine);
            bind(encoder, &[&s.partial, &s.weights, &s.routed_latent]);
            set_value(encoder, 3, &d.moe(rows));
            dispatch(encoder, ((rows * d.latent).div_ceil(256), 1), 256);
            return;
        }
        let per_group = if self.fast { 8 } else { 256 };
        encoder.set_compute_pipeline_state(&self.kernels.expert_out[variant]);
        bind(
            encoder,
            &[&s.h, &w.experts.w_out, &s.ids, &s.weights, &s.routed_latent],
        );
        set_value(encoder, 5, &d.moe(rows));
        dispatch(encoder, ((rows * d.latent).div_ceil(per_group), 1), 256);
    }

    /// Experts regroupés exacts : réorganisation sans réductions rapides, sur
    /// un morceau de plusieurs lignes.
    fn seq_grouped(&self, rows: usize) -> bool {
        self.reorg && !self.fast && rows > 1
    }

    /// Couples (ligne, rang) regroupés par expert dans `offsets`/`slots`.
    fn encode_group(&self, encoder: &ComputeCommandEncoderRef, rows: usize) {
        let (d, s) = (self.dims, &self.scratch);
        encoder.set_compute_pipeline_state(&self.kernels.group);
        bind(encoder, &[&s.ids, &s.offsets, &s.slots]);
        set_value(encoder, 3, &[d.experts as u32, (rows * d.top_k) as u32]);
        dispatch(encoder, (1, 1), 256);
    }

    /// Vrai si l'étape `k` de [`Self::encode`] est encodée : toujours, sauf
    /// en mesure par étape (champ `only` des tests).
    fn step(&self, k: u32) -> bool {
        #[cfg(test)]
        if let Some(only) = self.only.get() {
            return only == k;
        }
        let _ = k;
        true
    }
}
