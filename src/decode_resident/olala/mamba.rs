//! Decode et prefill Metal des couches M d'Olala (Mamba-3 MIMO).
//!
//! Une passe de `T` tokens (1 en decode) par couche : projection fusionnée
//! (un matmul sur les `T` lignes)
//! (`in_proj` entrelacé par tête `[z, x, dt, A, trap]` puis `in_proj_dyn`
//! `[B, C, angles]`), normes RMS de B et C, préparation par tête (pas de temps,
//! angle cumulé non réduit, `q`/`k` biaisés et tournés), mise à jour de l'état
//! SSM f32 `[H, P, N]` et sortie MIMO, puis `mixer_proj`. L'ordre des
//! opérations f32 est celui de la référence CPU (`src/olala_ref/mamba.rs`) :
//! sommes séquentielles, contraction FMA coupée. La préparation par tête et
//! l'état SSM bouclent sur les `T` tokens dans l'ordre, un dispatch chacun :
//! récurrence séquentielle avec état initial, identique au bit au decode
//! token par token (pas de scan par blocs, dont la sommation différerait).
//!
//! Les états (angle, SSM, dernier `k` et dernier `x`) restent f32 exacts,
//! comme `OlalaCache::exact` ; le dernier `k`/`x` alterne entre deux buffers
//! selon la parité de la position. Le récurrent existant (gated delta, linear
//! attention) ne s'applique pas : mise à jour de rang `R` trapézoïdale avec le
//! terme du token précédent et rotation des paires.

use metal::{Buffer, CommandQueue, ComputeCommandEncoderRef, ComputePipelineState};

use super::{dispatch, f32_buffer, set_value, weights, OlalaFast};
use crate::decode_resident::kernels::compile_kernels;
use crate::metal_backend::{
    commit_and_wait, post_dispatch_barrier, read_f32_buffer, EncoderEndGuard, MetalExecutor,
    MetalLinearWeightBuffers,
};
use crate::olala_ref::OlalaReference;
use crate::qwen_loader::olala::{OlalaConfig, OlalaLayerKind};
use crate::{InferError, Result, Tensor};

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `ln(1 + eˣ)` à seuil 20 (`F.softplus`) ; `log1p` par la correction de
// Goldberg, absente de Metal, pour suivre `ln_1p` de la référence.
static inline float softplus(float x) {
    if (x > 20.0f) {
        return x;
    }
    const float e = exp(x);
    const float u = 1.0f + e;
    return u == 1.0f ? e : log(u) * (e / (u - 1.0f));
}

// Normes RMS (gain `1 + w`) des groupes `N` de B (tg.x < R) et C (tg.x ≥ R)
// de la ligne `tg.y`, somme séquentielle, `N` threads.
kernel void olala_m_bc_norm(
    device const float* proj [[buffer(0)]],
    device const float* b_norm [[buffer(1)]],
    device const float* c_norm [[buffer(2)]],
    device float* bc [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint n = dims.x;
    const uint rank = dims.y;
    const uint g = tg.x;
    proj += ulong(tg.y) * dims.w;
    bc += ulong(tg.y) * 2u * rank * n;
    const uint src = dims.z + g * n;
    threadgroup float inv;
    if (tid == 0u) {
        float ss = 0.0f;
        for (uint c = 0u; c < n; ++c) {
            ss += proj[src + c] * proj[src + c];
        }
        inv = 1.0f / sqrt(ss / float(n) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float w = g < rank ? b_norm[tid] : c_norm[tid];
    bc[g * n + tid] = (proj[src + tid] * inv) * (1.0f + w);
}

// Préparation d'une tête `h` sur `rows.x` lignes dans l'ordre, `N` threads :
// coefficients `(e^{A dt}, (1-trap)·dt·e^{A dt}, trap·dt)`, angle `+=
// tanh(a)·dt·π` (cumul séquentiel d'une ligne à la suivante), `q = C + biais`
// et `k = B + biais` tournés par paires `(i, i + N/2)`, `x` brut copié.
kernel void olala_m_head(
    device const float* proj [[buffer(0)]],
    device const float* bc [[buffer(1)]],
    device const float* b_bias [[buffer(2)]],
    device const float* c_bias [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* angle [[buffer(5)]],
    device float* coef [[buffer(6)]],
    device float* q [[buffer(7)]],
    device float* k [[buffer(8)]],
    device float* x [[buffer(9)]],
    constant uint4& dims [[buffer(10)]],
    constant uint4& rows [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint h [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint p = dims.x;
    const uint n = dims.y;
    const uint rank = dims.z;
    const uint angles = dims.w;
    // rows : (lignes, début de `in_proj_dyn`, largeur de `proj`, têtes).
    const uint dyn_off = rows.y;
    const uint heads = rows.w;
    const uint head = h * (2u * p + 3u);
    const uint half_n = n / 2u;
    const uint i = tid % half_n;
    const bool low = tid < half_n;
    threadgroup float dt;
    threadgroup float cs[512];
    threadgroup float sn[512];
    for (uint t = 0u; t < rows.x; ++t) {
        device const float* pr = proj + ulong(t) * rows.z;
        device const float* bct = bc + ulong(t) * 2u * rank * n;
        device float* co = coef + ulong(t) * 3u * heads;
        device float* qt = q + ulong(t) * heads * rank * n;
        device float* kt = k + ulong(t) * heads * rank * n;
        device float* xt = x + ulong(t) * heads * p;
        if (tid == 0u) {
            dt = softplus(pr[head + 2u * p] + dt_bias[h]);
            const float a = min(-softplus(pr[head + 2u * p + 1u]), -1.0e-4f);
            const float trap = 1.0f / (1.0f + exp(-pr[head + 2u * p + 2u]));
            const float decay = exp(a * dt);
            co[h * 3u] = decay;
            co[h * 3u + 1u] = (1.0f - trap) * dt * decay;
            co[h * 3u + 2u] = trap * dt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < angles; j += n) {
            const float raw = pr[dyn_off + 2u * rank * n + j];
            const float value = angle[h * angles + j] + tanh(raw) * dt * M_PI_F;
            angle[h * angles + j] = value;
            cs[j] = cos(value);
            sn[j] = sin(value);
        }
        for (uint c = tid; c < p; c += n) {
            xt[h * p + c] = pr[head + p + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < rank; ++r) {
            const uint bias = (h * rank + r) * n;
            const uint cb = rank * n + r * n;
            const uint bb = r * n;
            float qv = bct[cb + tid] + c_bias[bias + tid];
            float kv = bct[bb + tid] + b_bias[bias + tid];
            if (i < angles) {
                const uint lo = low ? tid : tid - half_n;
                const uint hi = lo + half_n;
                const float qa = bct[cb + lo] + c_bias[bias + lo];
                const float qb = bct[cb + hi] + c_bias[bias + hi];
                const float ka = bct[bb + lo] + b_bias[bias + lo];
                const float kb = bct[bb + hi] + b_bias[bias + hi];
                if (low) {
                    qv = qa * cs[i] - qb * sn[i];
                    kv = ka * cs[i] - kb * sn[i];
                } else {
                    qv = qa * sn[i] + qb * cs[i];
                    kv = ka * sn[i] + kb * cs[i];
                }
            }
            qt[bias + tid] = qv;
            kt[bias + tid] = kv;
        }
        // `dt`, `cs` et `sn` sont réécrits à la ligne suivante.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Mode rapide, préparation en deux dispatchs. Angle cumulé d'une tête `h`
// sur les `rows.x` lignes dans l'ordre, un thread par angle, sans barrière :
// chaque thread recalcule le pas de temps de la ligne (même expression que
// `olala_m_head`) et écrit l'angle courant de chaque ligne dans `angles_t`
// `[rows, H, angles]`.
kernel void olala_m_angle(
    device const float* proj [[buffer(0)]],
    device const float* dt_bias [[buffer(1)]],
    device float* angle [[buffer(2)]],
    device float* angles_t [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant uint4& rows [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint h [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint p = dims.x;
    const uint n = dims.y;
    const uint rank = dims.z;
    const uint angles = dims.w;
    const uint heads = rows.w;
    const uint head = h * (2u * p + 3u);
    if (tid >= angles) {
        return;
    }
    float value = angle[h * angles + tid];
    for (uint t = 0u; t < rows.x; ++t) {
        device const float* pr = proj + ulong(t) * rows.z;
        const float dt = softplus(pr[head + 2u * p] + dt_bias[h]);
        const float raw = pr[rows.y + 2u * rank * n + tid];
        value = value + tanh(raw) * dt * M_PI_F;
        angles_t[(ulong(t) * heads + h) * angles + tid] = value;
    }
    angle[h * angles + tid] = value;
}

// Mode rapide : le reste de `olala_m_head` pour la ligne `tg.y` et la tête
// `tg.x` (coefficients, `q`/`k` tournés depuis `angles_t`, `x` copié), `N`
// threads, toutes les lignes en parallèle.
kernel void olala_m_head_rows(
    device const float* proj [[buffer(0)]],
    device const float* bc [[buffer(1)]],
    device const float* b_bias [[buffer(2)]],
    device const float* c_bias [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device const float* angles_t [[buffer(5)]],
    device float* coef [[buffer(6)]],
    device float* q [[buffer(7)]],
    device float* k [[buffer(8)]],
    device float* x [[buffer(9)]],
    constant uint4& dims [[buffer(10)]],
    constant uint4& rows [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint p = dims.x;
    const uint n = dims.y;
    const uint rank = dims.z;
    const uint angles = dims.w;
    const uint heads = rows.w;
    const uint h = tg.x;
    const uint t = tg.y;
    const uint head = h * (2u * p + 3u);
    const uint half_n = n / 2u;
    const uint i = tid % half_n;
    const bool low = tid < half_n;
    threadgroup float cs[512];
    threadgroup float sn[512];
    device const float* pr = proj + ulong(t) * rows.z;
    device const float* bct = bc + ulong(t) * 2u * rank * n;
    device float* co = coef + ulong(t) * 3u * heads;
    device float* qt = q + ulong(t) * heads * rank * n;
    device float* kt = k + ulong(t) * heads * rank * n;
    device float* xt = x + ulong(t) * heads * p;
    if (tid == 0u) {
        const float dt = softplus(pr[head + 2u * p] + dt_bias[h]);
        const float a = min(-softplus(pr[head + 2u * p + 1u]), -1.0e-4f);
        const float trap = 1.0f / (1.0f + exp(-pr[head + 2u * p + 2u]));
        const float decay = exp(a * dt);
        co[h * 3u] = decay;
        co[h * 3u + 1u] = (1.0f - trap) * dt * decay;
        co[h * 3u + 2u] = trap * dt;
    }
    for (uint j = tid; j < angles; j += n) {
        const float value = angles_t[(ulong(t) * heads + h) * angles + j];
        cs[j] = cos(value);
        sn[j] = sin(value);
    }
    for (uint c = tid; c < p; c += n) {
        xt[h * p + c] = pr[head + p + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < rank; ++r) {
        const uint bias = (h * rank + r) * n;
        const uint cb = rank * n + r * n;
        const uint bb = r * n;
        float qv = bct[cb + tid] + c_bias[bias + tid];
        float kv = bct[bb + tid] + b_bias[bias + tid];
        if (i < angles) {
            const uint lo = low ? tid : tid - half_n;
            const uint hi = lo + half_n;
            const float qa = bct[cb + lo] + c_bias[bias + lo];
            const float qb = bct[cb + hi] + c_bias[bias + hi];
            const float ka = bct[bb + lo] + b_bias[bias + lo];
            const float kb = bct[bb + hi] + b_bias[bias + hi];
            if (low) {
                qv = qa * cs[i] - qb * sn[i];
                kv = ka * cs[i] - kb * sn[i];
            } else {
                qv = qa * sn[i] + qb * cs[i];
                kv = ka * sn[i] + kb * cs[i];
            }
        }
        qt[bias + tid] = qv;
        kt[bias + tid] = kv;
    }
}

// État SSM d'une ligne `(h, pi)` sur `rows.x` tokens dans l'ordre, `N`
// threads : `s·e^{A dt} + Σ_r β·v'_r k'_r + Σ_r γ·v_r k_r` avec `v_r =
// x·mimo_x[h,r]` (terme précédent lu dans `k_prev`/`x_prev` pour le premier
// token, absent à la position 0), puis sortie `Σ_r out[h,r,pi]·(s·q_r +
// D·v_r)·silu(z·mimo_z[h,r,pi])` : le thread `r < R` fait le produit
// séquentiel `s·q_r`, le thread 0 somme les `R` termes dans l'ordre.
// `MODE` 1 (rapide) : `s·q_r` réduit par `simd_sum` puis entre simdgroups ;
// 2 (réorganisation exacte, `N % 4 == 0`) : mêmes produits séquentiels lus
// par float4.
template <uint MODE>
kernel void olala_m_state(
    device const float* proj [[buffer(0)]],
    device const float* coef [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device const float* k [[buffer(3)]],
    device const float* x [[buffer(4)]],
    device const float* k_prev [[buffer(5)]],
    device const float* x_prev [[buffer(6)]],
    device const float* mimo_x [[buffer(7)]],
    device const float* mimo_z [[buffer(8)]],
    device const float* mimo_out [[buffer(9)]],
    device const float* d_skip [[buffer(10)]],
    device float* ssm [[buffer(11)]],
    device float* y [[buffer(12)]],
    constant uint4& dims [[buffer(13)]],
    constant uint4& rows [[buffer(14)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint p = dims.x;
    const uint n = dims.y;
    const uint rank = dims.z;
    const uint groups = (n + 31u) / 32u;
    const bool FAST = MODE == 1u;
    threadgroup float red[2048];
    const uint pi = tg.x;
    const uint h = tg.y;
    // rows : (lignes, largeur de `proj`, têtes).
    const uint heads = rows.z;
    const ulong kn = ulong(heads) * rank * n;
    const ulong xn = ulong(heads) * p;
    threadgroup float row[1024];
    threadgroup float hq[64];
    const uint idx = (h * p + pi) * n + tid;
    float s = ssm[idx];
    for (uint t = 0u; t < rows.x; ++t) {
        device const float* co = coef + ulong(t) * 3u * heads;
        device const float* kt = k + ulong(t) * kn;
        device const float* xt = x + ulong(t) * xn;
        device const float* qt = q + ulong(t) * kn;
        s = s * co[h * 3u];
        if (t > 0u || dims.w != 0u) {
            device const float* kp = t > 0u ? kt - kn : k_prev;
            device const float* xp = t > 0u ? xt - xn : x_prev;
            for (uint r = 0u; r < rank; ++r) {
                const float vs = xp[h * p + pi] * mimo_x[(h * rank + r) * p + pi] * co[h * 3u + 1u];
                s = s + vs * kp[(h * rank + r) * n + tid];
            }
        }
        for (uint r = 0u; r < rank; ++r) {
            const float vs = xt[h * p + pi] * mimo_x[(h * rank + r) * p + pi] * co[h * 3u + 2u];
            s = s + vs * kt[(h * rank + r) * n + tid];
        }
        if (FAST) {
            for (uint r = 0u; r < rank; ++r) {
                const float v = simd_sum(s * qt[(h * rank + r) * n + tid]);
                if ((tid & 31u) == 0u) {
                    red[r * groups + (tid >> 5)] = v;
                }
            }
        } else {
            row[tid] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < rank) {
            float acc = 0.0f;
            if (FAST) {
                for (uint g = 0u; g < groups; ++g) {
                    acc += red[tid * groups + g];
                }
            } else if (MODE == 2u) {
                threadgroup const float4* r4 = (threadgroup const float4*)row;
                device const float4* q4 = (device const float4*)(qt + (h * rank + tid) * n);
                for (uint j = 0u; j < n / 4u; ++j) {
                    const float4 a = r4[j];
                    const float4 b = q4[j];
                    acc += a.x * b.x;
                    acc += a.y * b.y;
                    acc += a.z * b.z;
                    acc += a.w * b.w;
                }
            } else {
                for (uint j = 0u; j < n; ++j) {
                    acc += row[j] * qt[(h * rank + tid) * n + j];
                }
            }
            hq[tid] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            const float z = proj[ulong(t) * rows.y + h * (2u * p + 3u) + pi];
            float acc = 0.0f;
            for (uint r = 0u; r < rank; ++r) {
                const uint base = (h * rank + r) * p + pi;
                const float o = hq[r] + d_skip[h] * (xt[h * p + pi] * mimo_x[base]);
                const float g = z * mimo_z[base];
                acc += mimo_out[base] * o * (g * (1.0f / (1.0f + exp(-g))));
            }
            y[ulong(t) * xn + h * p + pi] = acc;
        }
    }
    ssm[idx] = s;
}

template [[host_name("olala_m_state")]] kernel void olala_m_state<0u>(
    device const float*, device const float*, device const float*, device const float*,
    device const float*, device const float*, device const float*, device const float*,
    device const float*, device const float*, device const float*, device float*,
    device float*, constant uint4&, constant uint4&, uint, uint2);
template [[host_name("olala_m_state_fast")]] kernel void olala_m_state<1u>(
    device const float*, device const float*, device const float*, device const float*,
    device const float*, device const float*, device const float*, device const float*,
    device const float*, device const float*, device const float*, device float*,
    device float*, constant uint4&, constant uint4&, uint, uint2);
template [[host_name("olala_m_state_reorg")]] kernel void olala_m_state<2u>(
    device const float*, device const float*, device const float*, device const float*,
    device const float*, device const float*, device const float*, device const float*,
    device const float*, device const float*, device const float*, device float*,
    device float*, constant uint4&, constant uint4&, uint, uint2);

// Mode rapide, `N % 32 == 0` et `N ≤ 256` : un simdgroup par ligne `(h, pi)`
// (`tg.x·8 + sg`), chaque lane porte les éléments `l + 32·i` de l'état. Mise
// à jour élément par élément identique à `olala_m_state` ; `s·q_r` réduit
// par `simd_sum`, sans barrière de threadgroup.
kernel void olala_m_state_simd(
    device const float* proj [[buffer(0)]],
    device const float* coef [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device const float* k [[buffer(3)]],
    device const float* x [[buffer(4)]],
    device const float* k_prev [[buffer(5)]],
    device const float* x_prev [[buffer(6)]],
    device const float* mimo_x [[buffer(7)]],
    device const float* mimo_z [[buffer(8)]],
    device const float* mimo_out [[buffer(9)]],
    device const float* d_skip [[buffer(10)]],
    device float* ssm [[buffer(11)]],
    device float* y [[buffer(12)]],
    constant uint4& dims [[buffer(13)]],
    constant uint4& rows [[buffer(14)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint p = dims.x;
    const uint n = dims.y;
    const uint rank = dims.z;
    const uint per = n / 32u;
    const uint pi = tg.x * 8u + sg;
    const uint h = tg.y;
    if (pi >= p) {
        return;
    }
    const uint heads = rows.z;
    const ulong kn = ulong(heads) * rank * n;
    const ulong xn = ulong(heads) * p;
    device float* state = ssm + (h * p + pi) * n + lane;
    float s[8];
    for (uint i = 0u; i < per; ++i) {
        s[i] = state[32u * i];
    }
    for (uint t = 0u; t < rows.x; ++t) {
        device const float* co = coef + ulong(t) * 3u * heads;
        device const float* kt = k + ulong(t) * kn;
        device const float* xt = x + ulong(t) * xn;
        device const float* qt = q + ulong(t) * kn;
        for (uint i = 0u; i < per; ++i) {
            s[i] = s[i] * co[h * 3u];
        }
        if (t > 0u || dims.w != 0u) {
            device const float* kp = t > 0u ? kt - kn : k_prev;
            device const float* xp = t > 0u ? xt - xn : x_prev;
            for (uint r = 0u; r < rank; ++r) {
                const float vs = xp[h * p + pi] * mimo_x[(h * rank + r) * p + pi] * co[h * 3u + 1u];
                for (uint i = 0u; i < per; ++i) {
                    s[i] = s[i] + vs * kp[(h * rank + r) * n + lane + 32u * i];
                }
            }
        }
        for (uint r = 0u; r < rank; ++r) {
            const float vs = xt[h * p + pi] * mimo_x[(h * rank + r) * p + pi] * co[h * 3u + 2u];
            for (uint i = 0u; i < per; ++i) {
                s[i] = s[i] + vs * kt[(h * rank + r) * n + lane + 32u * i];
            }
        }
        const float z = proj[ulong(t) * rows.y + h * (2u * p + 3u) + pi];
        float acc = 0.0f;
        for (uint r = 0u; r < rank; ++r) {
            float part = 0.0f;
            for (uint i = 0u; i < per; ++i) {
                part += s[i] * qt[(h * rank + r) * n + lane + 32u * i];
            }
            const float hq = simd_sum(part);
            const uint base = (h * rank + r) * p + pi;
            const float o = hq + d_skip[h] * (xt[h * p + pi] * mimo_x[base]);
            const float g = z * mimo_z[base];
            acc += mimo_out[base] * o * (g * (1.0f / (1.0f + exp(-g))));
        }
        if (lane == 0u) {
            y[ulong(t) * xn + h * p + pi] = acc;
        }
    }
    for (uint i = 0u; i < per; ++i) {
        state[32u * i] = s[i];
    }
}

// Arrondis du cache amont en fin d'appel (`round` de la référence) : dernier
// `k`/`x` en bf16 au plus proche pair et, après un prefill (`dims.w`), angle
// réduit `rem_euclid(2π)` ; `fmod` est exact.
kernel void olala_m_round(
    device float* k [[buffer(0)]],
    device float* x [[buffer(1)]],
    device float* angle [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant float& tau [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    if (idx < dims.x) {
        uint b = as_type<uint>(k[idx]);
        k[idx] = as_type<float>((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
    }
    if (idx < dims.y) {
        uint b = as_type<uint>(x[idx]);
        x[idx] = as_type<float>((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
    }
    if (dims.w != 0u && idx < dims.z) {
        const float r = fmod(angle[idx], tau);
        angle[idx] = r < 0.0f ? r + tau : r;
    }
}
"#;

/// Pipelines des couches M.
struct Kernels {
    bc_norm: ComputePipelineState,
    head: ComputePipelineState,
    state: ComputePipelineState,
    round: ComputePipelineState,
    angle: ComputePipelineState,
    head_rows: ComputePipelineState,
    state_simd: ComputePipelineState,
}

/// Dimensions de la projection fusionnée `[in_proj ; in_proj_dyn]`.
#[derive(Clone, Copy, Debug)]
struct Layout {
    hidden: usize,
    heads: usize,
    p: usize,
    n: usize,
    rank: usize,
    angles: usize,
    /// Début de `in_proj_dyn` dans la projection.
    dyn_off: usize,
    rows: usize,
    /// Largeur d'une ligne de la projection : `rows`, complétée au multiple de
    /// 64 en mode rapide (GEMM NAX).
    stride: usize,
}

impl Layout {
    fn new(c: &OlalaConfig, fast: OlalaFast) -> Result<Self> {
        let (heads, p, n, rank, angles) = (
            c.mamba_heads(),
            c.mamba_headdim,
            c.mamba_state,
            c.mimo,
            c.mamba_angles(),
        );
        if n == 0
            || n > 1024
            || n % 2 != 0
            || angles > n / 2
            || p == 0
            || rank == 0
            || rank > n.min(64)
        {
            return Err(InferError::Config(format!(
                "olala Metal : Mamba P {p}, N {n}, R {rank}, angles {angles} non supportés"
            )));
        }
        let dyn_off = c.in_proj_width();
        let rows = dyn_off + c.in_proj_dyn_width();
        if u32::try_from(rows.max(heads * p * n)).is_err() {
            return Err(InferError::Config(
                "olala Metal : dimensions hors u32".into(),
            ));
        }
        Ok(Self {
            hidden: c.hidden,
            heads,
            p,
            n,
            rank,
            angles,
            dyn_off,
            rows,
            stride: if fast.weights {
                rows.next_multiple_of(64)
            } else {
                rows
            },
        })
    }

    fn inner(self) -> usize {
        self.heads * self.p
    }

    fn dims(self, last: usize) -> [u32; 4] {
        [self.p as u32, self.n as u32, self.rank as u32, last as u32]
    }
}

/// Couche M résidente : poids et états f32.
struct MLayer {
    proj: MetalLinearWeightBuffers,
    mixer_proj: MetalLinearWeightBuffers,
    b_norm: Buffer,
    c_norm: Buffer,
    b_bias: Buffer,
    c_bias: Buffer,
    dt_bias: Buffer,
    d: Buffer,
    mimo_x: Buffer,
    mimo_z: Buffer,
    mimo_out: Buffer,
    /// `[H, angles]`, cumulé sans réduction.
    angle: Buffer,
    /// `[H, P, N]`.
    ssm: Buffer,
    /// `k` `[H, R, N]` et `x` `[H, P]`, indexés par la parité de la position.
    k: [Buffer; 2],
    x: [Buffer; 2],
    pos: usize,
}

/// Intermédiaires partagés par les couches, `rows` lignes.
struct Scratch {
    proj: Buffer,
    bc: Buffer,
    coef: Buffer,
    q: Buffer,
    /// `k` `[rows, H, R, N]` et `x` `[rows, H, P]` d'un morceau.
    k: Buffer,
    x: Buffer,
    inner: Buffer,
    /// `[rows, H, angles]` : angle cumulé de chaque ligne (mode rapide).
    angles_t: Buffer,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    y: Buffer,
}

/// Couches M d'Olala sur Metal, pour le decode hybride.
pub(crate) struct OlalaMambaMetal {
    executor: MetalExecutor,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    queue: CommandQueue,
    kernels: Kernels,
    layout: Layout,
    eps: f32,
    /// Une entrée par couche du modèle, `Some` pour les couches M.
    layers: Vec<Option<MLayer>>,
    scratch: Scratch,
    /// Tokens au plus par passe.
    rows: usize,
    /// Sortie MIMO réduite par simdgroup au lieu du kernel exact.
    fast: bool,
    /// Préparation par tête en deux dispatchs (lignes en parallèle),
    /// identique au bit.
    split: bool,
}

fn bind(encoder: &ComputeCommandEncoderRef, buffers: &[&Buffer]) {
    for (index, buffer) in buffers.iter().enumerate() {
        encoder.set_buffer(index as u64, Some(buffer), 0);
    }
}

impl OlalaMambaMetal {
    /// Charge les couches M de `reference` sur GPU, poids f32
    /// (bf16 exacts si `fast`, voir [`super::weights`]), intermédiaires pour
    /// des passes d'au plus `rows` tokens.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur de config, de lecture ou de compilation Metal.
    pub(crate) fn new(reference: &OlalaReference, rows: usize, fast: OlalaFast) -> Result<Self> {
        let ckpt = reference.checkpoint();
        let c = &ckpt.config;
        let layout = Layout::new(c, fast)?;
        let executor = MetalExecutor::new()?;
        let queue = executor.device().new_command_queue();
        let mut pipelines = compile_kernels(
            executor.device(),
            SOURCE,
            &[
                "olala_m_bc_norm",
                "olala_m_head",
                if fast.reductions {
                    "olala_m_state_fast"
                } else if fast.reorg && layout.n % 4 == 0 {
                    "olala_m_state_reorg"
                } else {
                    "olala_m_state"
                },
                "olala_m_round",
                "olala_m_angle",
                "olala_m_head_rows",
                "olala_m_state_simd",
            ],
            false,
        )?
        .into_iter();
        let mut next = || {
            pipelines
                .next()
                .ok_or_else(|| InferError::Metal("pipeline olala M manquant".into()))
        };
        let kernels = Kernels {
            bc_norm: next()?,
            head: next()?,
            state: next()?,
            round: next()?,
            angle: next()?,
            head_rows: next()?,
            state_simd: next()?,
        };
        let buffer = |len: usize| f32_buffer(&executor, &vec![0.0; len]);
        let mut layers = Vec::with_capacity(c.layer_kinds.len());
        for (index, kind) in c.layer_kinds.iter().enumerate() {
            if *kind != OlalaLayerKind::Mamba {
                layers.push(None);
                continue;
            }
            let l = format!("model.layers.{index}.");
            let w = reference.mamba_weights(&format!("{l}mixer."))?;
            let mut fused = Vec::with_capacity(layout.rows * layout.hidden);
            fused.extend_from_slice(w.in_proj.data());
            fused.extend_from_slice(w.in_proj_dyn.data());
            let mixer = ckpt.matrix(&format!("{l}mixer_proj.weight"))?;
            let f = |v: &[f32]| f32_buffer(&executor, v);
            layers.push(Some(MLayer {
                proj: weights(
                    &executor,
                    layout.rows,
                    layout.stride,
                    layout.hidden,
                    &fused,
                    fast.weights,
                )?,
                mixer_proj: weights(
                    &executor,
                    layout.hidden,
                    layout.hidden,
                    layout.inner(),
                    mixer.data(),
                    fast.weights,
                )?,
                b_norm: f(&w.b_norm),
                c_norm: f(&w.c_norm),
                b_bias: f(&w.b_bias),
                c_bias: f(&w.c_bias),
                dt_bias: f(&w.dt_bias),
                d: f(&w.d),
                mimo_x: f(&w.mimo_x),
                mimo_z: f(&w.mimo_z),
                mimo_out: f(&w.mimo_out),
                angle: buffer(layout.heads * layout.angles),
                ssm: buffer(layout.inner() * layout.n),
                k: [0, 1].map(|_| buffer(layout.heads * layout.rank * layout.n)),
                x: [0, 1].map(|_| buffer(layout.inner())),
                pos: 0,
            }));
        }
        let rows = rows.max(1);
        let private = |len: usize| {
            executor.device().new_buffer(
                (4 * rows * len) as u64,
                metal::MTLResourceOptions::StorageModePrivate,
            )
        };
        let k_len = layout.heads * layout.rank * layout.n;
        let scratch = Scratch {
            proj: private(layout.stride),
            bc: private(2 * layout.rank * layout.n),
            coef: private(3 * layout.heads),
            q: private(k_len),
            k: private(k_len),
            x: private(layout.inner()),
            inner: private(layout.inner()),
            angles_t: private(layout.heads * layout.angles),
            y: buffer(layout.hidden),
        };
        Ok(Self {
            executor,
            queue,
            kernels,
            layout,
            eps: c.norm_eps,
            layers,
            scratch,
            rows,
            fast: fast.reductions,
            split: fast.reductions || fast.reorg,
        })
    }

    /// Arrondit l'état de toutes les couches M comme le cache amont en fin
    /// d'appel : dernier `k`/`x` en bf16, angle réduit mod 2π si `prefill`.
    pub(super) fn encode_round(&self, encoder: &ComputeCommandEncoderRef, prefill: bool) {
        let lay = self.layout;
        let k_len = lay.heads * lay.rank * lay.n;
        let a_len = lay.heads * lay.angles;
        let total = k_len.max(lay.inner()).max(a_len);
        encoder.set_compute_pipeline_state(&self.kernels.round);
        for state in self.layers.iter().flatten().filter(|s| s.pos > 0) {
            let last = (state.pos + 1) % 2;
            bind(encoder, &[&state.k[last], &state.x[last], &state.angle]);
            set_value(
                encoder,
                3,
                &[
                    k_len as u32,
                    lay.inner() as u32,
                    a_len as u32,
                    u32::from(prefill),
                ],
            );
            set_value(encoder, 4, &std::f32::consts::TAU);
            dispatch(encoder, (total.div_ceil(256), 1), 256);
        }
    }

    /// États à remettre à zéro avant une nouvelle séquence (SSM et angle).
    pub(super) fn reset_buffers(&self) -> impl Iterator<Item = &Buffer> {
        self.layers
            .iter()
            .flatten()
            .flat_map(|l| [&l.ssm, &l.angle])
    }

    /// Repart de la position 0 (après remise à zéro de [`Self::reset_buffers`]).
    pub(super) fn reset(&mut self) {
        self.layers.iter_mut().flatten().for_each(|l| l.pos = 0);
    }

    /// États des couches M, bits par couche : SSM, angle, dernier `k` et `x`.
    #[cfg(test)]
    pub(super) fn snapshot(&self) -> Result<Vec<(String, Vec<u32>)>> {
        let lay = self.layout;
        let mut out = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let Some(l) = layer else { continue };
            let last = (l.pos + 1) % 2;
            for (what, buffer, len) in [
                ("ssm", &l.ssm, lay.inner() * lay.n),
                ("angle", &l.angle, lay.heads * lay.angles),
                ("k", &l.k[last], lay.heads * lay.rank * lay.n),
                ("x", &l.x[last], lay.inner()),
            ] {
                let bits = read_f32_buffer(buffer, len)?
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                out.push((format!("couche {index} {what}"), bits));
            }
        }
        Ok(out)
    }

    /// Vrai si `layer` est une couche M chargée.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    pub(crate) fn is_mamba(&self, layer: usize) -> bool {
        matches!(self.layers.get(layer), Some(Some(_)))
    }

    /// Mélangeur de la couche M `layer` sur `x` `[T, hidden]` (prefill joué
    /// token par token) → `[T, hidden]` après `mixer_proj`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `layer` n'est pas une couche M, sur forme ou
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

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    fn step(&mut self, layer: usize, x: &[f32]) -> Result<Vec<f32>> {
        // ponytail: un buffer d'entrée par pas, comme les couches V ; le bloc
        // complet passe par `OlalaBlocksMetal` sans relecture.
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

    /// Encode le mélangeur de la couche M `layer` sur `rows` tokens, `x`
    /// `[rows, hidden]` → `y` `[rows, hidden]`, et avance l'état d'autant :
    /// projections en un matmul, récurrence séquentielle des tokens dans un
    /// dispatch (même ordre f32 que le decode d'un token).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `layer` n'est pas une couche M, si `rows` dépasse
    /// la capacité ou sur encodage.
    pub(super) fn encode(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        layer: usize,
        x_buf: &Buffer,
        y: &Buffer,
        rows: usize,
    ) -> Result<()> {
        let lay = self.layout;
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
            eps,
            fast,
            split,
            ..
        } = self;
        let state = layers
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or_else(|| InferError::Config(format!("olala Metal : couche {layer} non M")))?;
        let (last, prev) = ((state.pos + rows + 1) % 2, (state.pos + 1) % 2);
        // Un token écrit `k`/`x` directement dans l'état ; un morceau passe
        // par le scratch, dernière ligne copiée après la récurrence.
        let (k_rows, x_rows) = if rows == 1 {
            (state.k[last].clone(), state.x[last].clone())
        } else {
            (scratch.k.clone(), scratch.x.clone())
        };
        executor.encode_matmul_weight_buffers(
            encoder,
            x_buf,
            rows,
            lay.hidden,
            &state.proj,
            &scratch.proj,
            true,
        )?;
        post_dispatch_barrier(encoder);
        encoder.set_compute_pipeline_state(&kernels.bc_norm);
        bind(
            encoder,
            &[&scratch.proj, &state.b_norm, &state.c_norm, &scratch.bc],
        );
        set_value(
            encoder,
            4,
            &[
                lay.n as u32,
                lay.rank as u32,
                lay.dyn_off as u32,
                lay.stride as u32,
            ],
        );
        set_value(encoder, 5, eps);
        dispatch(encoder, (2 * lay.rank, rows), lay.n);
        let (fast, split) = (*fast, *split);
        if split {
            encoder.set_compute_pipeline_state(&kernels.angle);
            bind(
                encoder,
                &[
                    &scratch.proj,
                    &state.dt_bias,
                    &state.angle,
                    &scratch.angles_t,
                ],
            );
            set_value(encoder, 4, &lay.dims(lay.angles));
            set_value(
                encoder,
                5,
                &[
                    rows as u32,
                    lay.dyn_off as u32,
                    lay.stride as u32,
                    lay.heads as u32,
                ],
            );
            dispatch(encoder, (lay.heads, 1), lay.angles.max(1));
        }
        encoder.set_compute_pipeline_state(if split {
            &kernels.head_rows
        } else {
            &kernels.head
        });
        bind(
            encoder,
            &[
                &scratch.proj,
                &scratch.bc,
                &state.b_bias,
                &state.c_bias,
                &state.dt_bias,
                if split {
                    &scratch.angles_t
                } else {
                    &state.angle
                },
                &scratch.coef,
                &scratch.q,
                &k_rows,
                &x_rows,
            ],
        );
        set_value(encoder, 10, &lay.dims(lay.angles));
        set_value(
            encoder,
            11,
            &[
                rows as u32,
                lay.dyn_off as u32,
                lay.stride as u32,
                lay.heads as u32,
            ],
        );
        dispatch(encoder, (lay.heads, if split { rows } else { 1 }), lay.n);
        encoder.set_compute_pipeline_state(&kernels.state);
        bind(
            encoder,
            &[
                &scratch.proj,
                &scratch.coef,
                &scratch.q,
                &k_rows,
                &x_rows,
                &state.k[prev],
                &state.x[prev],
                &state.mimo_x,
                &state.mimo_z,
                &state.mimo_out,
                &state.d,
                &state.ssm,
                &scratch.inner,
            ],
        );
        set_value(encoder, 13, &lay.dims(usize::from(state.pos > 0)));
        set_value(
            encoder,
            14,
            &[rows as u32, lay.stride as u32, lay.heads as u32, 0],
        );
        if fast && lay.n % 32 == 0 && lay.n <= 256 {
            encoder.set_compute_pipeline_state(&kernels.state_simd);
            dispatch(encoder, (lay.p.div_ceil(8), lay.heads), 256);
        } else {
            dispatch(encoder, (lay.p, lay.heads), lay.n);
        }
        if rows > 1 {
            let k_len = lay.heads * lay.rank * lay.n;
            let tail = |len: usize| ((rows - 1) * len * 4) as u64;
            executor.encode_copy_with_offsets(
                encoder,
                &scratch.k,
                tail(k_len),
                &state.k[last],
                0,
                k_len,
            )?;
            executor.encode_copy_with_offsets(
                encoder,
                &scratch.x,
                tail(lay.inner()),
                &state.x[last],
                0,
                lay.inner(),
            )?;
            post_dispatch_barrier(encoder);
        }
        executor.encode_matmul_weight_buffers(
            encoder,
            &scratch.inner,
            rows,
            lay.inner(),
            &state.mixer_proj,
            y,
            true,
        )?;
        post_dispatch_barrier(encoder);
        state.pos += rows;
        Ok(())
    }
}
