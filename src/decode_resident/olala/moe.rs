//! Olala block end on Metal: mixer geodesic, MoE, geodesic of the
//! MLP (`OlalaReference::finish_layer`).
//!
//! MoE: f32 σ router (`moe_gate` as a sequential product, like the reference,
//! so that the top-k selection on a small margin matches the CPU one), expert
//! bias for the selection only, renormalization of the unbiased σ
//! `× moe_routed_scaling_factor`; latent `down_proj`, relu² experts without gate,
//! sum weighted in ascending expert order, `up_proj`; shared
//! expert relu²; shared + routed sum in the geodesic. The probabilities stay
//! f32 (input dtype of the reference). The order of the f32 operations is that
//! of `src/olala_ref/moe.rs` and `forward.rs`, except the `down_proj`,
//! `up_proj` and shared expert matmuls (GPU reduction). `exp`, `sqrt`, `sin`, `cos`
//! and the divisions of the geodesic and the router are correctly rounded,
//! like the CPU libm, so that the input and the router σ are those of the
//! reference bit for bit on the exact paths. Single-row opt-ins use compensated
//! geodesic and gate dots, or SIMD expert products. They leave multi-row
//! prefill and Mamba alone. The older `reductions` bundle also changes both.
//! The independent grouped bf16 prefill path keeps the router and final
//! weighted sum intact. Only its two expert products use NAX.

use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions};

use super::{
    bind, dispatch, f32_buffer, linear, pipelines, quant, set_value, weights, OlalaFast,
    TiledPrecision,
};
use crate::metal_backend::{
    compile_library, pipeline, read_f32_buffer, MetalExecutor, MetalLinearWeightBuffers,
    MOE_COOP_TILE_M,
};
use crate::olala_ref::OlalaReference;
use crate::qwen_loader::olala::{OlalaAffine, OlalaConfig};
use crate::{InferError, Result};

pub(super) const SOURCE: &str = concat!(
    include_str!("../../metal_backend/moe_shared/compensated.metal"),
    r#"

// Correctly rounded functions (outside cases within ~2^-40 of a midpoint)
// to reproduce the CPU libm of the reference bit for bit: `sqrt` and division
// corrected by an fma residual, `exp`/`sin`/`cos` evaluated in double-float then
// rounded once. The Metal versions differ by 1 to 2 ulp and flip
// the router's top-k on 1-ulp margins.
#pragma METAL fp contract(off)
static inline ff ff_mul(ff a, ff b) {
    const float p = a.hi * b.hi;
    const float e = fma(a.hi, b.hi, -p);
    return quick_sum(p, e + (a.hi * b.lo + a.lo * b.hi));
}
// Horner `Σ c_i t^i` (`c` from degree 0 to degree `n - 1`).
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
// `(cos θ, sin θ)` for |θ| ≤ 1; beyond that, Metal functions.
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

// Sum over the 256 threads of a threadgroup (8 simdgroups), fast mode:
// all threads receive the sum. Tree order, not the CPU one.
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

// Geodesic of row `row` (`geodesic` of the reference), one threadgroup
// of 256 threads per row: `g = ga (+ gb)`, sequential sums by thread 0, floors
// 1e-12 (|x|²), 1e-8 (|g_⊥|) and 1e-6 (|x|). `MODE` 1 (fast): tree
// sums; 2 (exact reorganization): `x` and `g` first copied to
// threadgroup memory by all threads, then the same sequential sums of
// thread 0 read them with no memory latency. Mode 3 compensates all three
// single-row sums, keeping the same floors and correctly rounded functions.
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
    threadgroup ff compensated[MODE == 3u ? 8 : 1];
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
            // float4 reads, sums always in channel order.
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
    } else if (MODE == 3u) {
        ff norm = {0.0f, 0.0f};
        ff dotv = {0.0f, 0.0f};
        for (uint c = tid; c < width; c += 256u) {
            const float g = add ? ga[c] + gb[c] : ga[c];
            norm = dot_add(norm, x[c], x[c]);
            dotv = dot_add(dotv, x[c], g);
        }
        const float norm_sq = tg_dot_sum(norm, compensated, tid);
        const float projection = tg_dot_sum(dotv, compensated, tid);
        if (tid == 0u) {
            proj = div_cr(projection, max(norm_sq, 1.0e-12f));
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
    if (MODE == 3u) {
        ff tangent_sq = {0.0f, 0.0f};
        for (uint c = tid; c < width; c += 256u) {
            tangent_sq = dot_add(tangent_sq, grad[c], grad[c]);
        }
        tsq = tg_dot_sum(tangent_sq, compensated, tid);
    } else if (FAST) {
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
        } else if (MODE == 0u) {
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

// Router, one threadgroup of 256 threads per row `row`: sequential logit per expert, σ,
// biased score; thread 0 takes the `k + 1` best biased scores
// (tie: smallest index), sums the chosen σ in that order + 1e-20,
// weights `σ/sum·scale`, then stores the `k` experts by ascending index.
// `weights[k]` receives the margin `biased_k − biased_{k+1}`.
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

// Fast mode, router in two dispatches. Logits: one simdgroup per expert
// `tg.y·8 + sg` of row `tg.x`, lanes over the width (coalesced read),
// logit then σ in `trace` `[rows, 2, E]`. Compensate the single-row
// dot before rounding to f32 for the same sigmoid and biased top-k.
template <bool COMPENSATED>
kernel void olala_router_logits_simd(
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
    if (COMPENSATED) {
        ff dotv = {0.0f, 0.0f};
        for (uint c = lane; c < hidden; c += 32u) {
            dotv = dot_add(dotv, x[c], g[c]);
        }
        dotv = simd_dot_sum(dotv);
        acc = dotv.hi + dotv.lo;
    } else {
        for (uint c = lane; c < hidden; c += 32u) {
            acc += x[c] * g[c];
        }
        acc = simd_sum(acc);
    }
    if (lane == 0u) {
        trace += ulong(tg.x) * 2u * experts;
        trace[e] = acc;
        trace[experts + e] = div_cr(1.0f, 1.0f + exp_cr(-acc));
    }
}

template [[host_name("olala_router_logits_fast")]] kernel void olala_router_logits_simd<false>(
    device const float*, device const float*, device float*, constant uint3&, uint, uint, uint2);
template [[host_name("olala_router_logits_compensated")]] kernel void olala_router_logits_simd<true>(
    device const float*, device const float*, device float*, constant uint3&, uint, uint, uint2);

// Selection: one simdgroup per row; each of the `k + 1` rounds takes the
// best biased score (tie: smallest index) by `simd_max` then
// `simd_min` of the indices; lane 0 finishes like `olala_router`.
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

// Input of the chosen experts: `h[t, j, i] = relu²(latent_t · W_in[e_j, i])`,
// sequential product, one thread per `(t, j, i)` (`dims.w` rows).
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

// Output of the experts: `out[t, c] = Σ_j (h_{t,j} · W_out[e_j, c])·p_{t,j}`,
// experts by ascending index, sequential products, one thread per `(t, c)`.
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

// Fast mode: expert input, one simdgroup per `(t, j, i)` (8 per
// threadgroup), lanes over the width (coalesced read), `simd_sum`.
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

// Fast mode: expert output, one simdgroup per `(t, c)` (8 per
// threadgroup), experts by ascending index, lanes over `inter`, `simd_sum`.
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

// Fast mode, multi-row chunk: (row, rank) pairs grouped
// by expert, one threadgroup of 256 threads. `offsets[e]..offsets[e + 1]`
// bounds the pairs of expert `e` in `slots` (any internal order:
// each pair is computed on its own). For NAX, emit one descriptor per
// nonempty tile instead of offsets so hot experts run across multiple groups.
kernel void olala_moe_group(
    device const uint* ids [[buffer(0)]],
    device uint* offsets [[buffer(1)]],
    device uint* slots [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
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
        uint tiles = 0u;
        const uint bm = dims.z;
        for (uint e = 0u; e < experts; ++e) {
            start[e] = acc;
            const uint first = acc;
            acc += atomic_load_explicit(&counts[e], memory_order_relaxed);
            if (bm == 0u) {
                offsets[e] = first;
            } else {
                for (uint p = first; p < acc; p += bm) {
                    offsets[1u + 3u * tiles] = e;
                    offsets[2u + 3u * tiles] = p;
                    offsets[3u + 3u * tiles] = min(p + bm, acc);
                    ++tiles;
                }
            }
        }
        if (bm == 0u) { offsets[experts] = acc; }
        else { offsets[0] = tiles; }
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

// Grouped expert input: one simdgroup per row `i = tg.y·8 + sg`
// of expert `tg.x`, weights in registers once, then each pair of
// the expert; same sum order as `olala_expert_in_fast` (`width ≤ 512`).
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

// Grouped expert output: one simdgroup per row `c = tg.y·8 + sg`
// of expert `tg.x`, product `h_slot · W_out[e, c]` of each pair in
// `partial`; same sum order as `olala_expert_out_fast` (`inter ≤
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

// Exact router reorganization: logits spread over threadgroups
// of 64 threads (`e = tg.y·64 + tid` of row `tg.x`, input copied to
// threadgroup memory, weights read by float4), sequential product and σ
// identical to `olala_router`; the selection goes through
// `olala_router_select_fast`, identical to that of `olala_router`.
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
    // float4 only if each row of `gate` is aligned on 16 bytes;
    // otherwise the scalar loop does the whole sum, in the same order.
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

// Exact reorganization of the experts at prefill, grouped by expert
// (`olala_moe_group`): one threadgroup of 128 threads per (expert `tg.x`,
// tile `tg.y` of 128 outputs), one thread per output `n`. The weights `[128,
// 32]` and the inputs `[8 pairs, 32]` go through threadgroup memory
// (coalesced reads, weights read once for 8 pairs); each thread
// keeps the exact sequential sum over increasing `k`, one accumulator
// per pair. `IN`: input (row `slot / k` of `x`, relu²), otherwise output
// (row `slot` of `x`, raw product in `out`, then `olala_expert_combine`).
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

// Exact reorganization of the expert output: one thread per
// `(t, j, c)`, sequential product identical to `olala_expert_out`, then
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

// Weighted sum of the experts of each row in rank order, like
// `olala_expert_out` and `olala_expert_out_fast`, one thread per `(t, c)`.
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
template [[host_name("olala_geodesic_compensated")]] kernel void olala_geodesic<3u>(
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

// L2-normalized embedding of token `ids[row]` (`OlalaReference::embed`), 256
// threads per row: sequential sum by thread 0, floor 1e-12, divisions
// correctly rounded.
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

// relu² in place.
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
"#
);

/// The monolithic router and the two logits grids have distinct bindings
/// or thread counts. Both SIMD variants feed the exact same top-k kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Router {
    Exact,
    Sequential,
    Tree,
    Compensated,
}

/// Select by the current pass, never by the session's maximum chunk size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowPlan {
    geodesic: &'static str,
    router: Router,
    simd_experts: bool,
}

impl RowPlan {
    fn new(fast: OlalaFast, rows: usize) -> Self {
        let prefill_tree = rows > 1 && fast.reductions;
        Self {
            geodesic: if rows == 1 && fast.geodesic {
                "olala_geodesic_compensated"
            } else if prefill_tree {
                "olala_geodesic_fast"
            } else if fast.reorg {
                "olala_geodesic_reorg"
            } else {
                "olala_geodesic"
            },
            router: if rows == 1 && fast.router {
                Router::Compensated
            } else if prefill_tree {
                Router::Tree
            } else if fast.reorg {
                Router::Sequential
            } else {
                Router::Exact
            },
            simd_experts: (rows == 1 && fast.experts) || prefill_tree,
        }
    }
}

/// Pipelines of the block end; experts `[f32, bf16]`.
struct RowKernels {
    plan: RowPlan,
    geodesic: ComputePipelineState,
    router: ComputePipelineState,
    expert_in: [ComputePipelineState; 2],
    expert_out: [ComputePipelineState; 2],
}

struct Kernels {
    decode: RowKernels,
    prefill: RowKernels,
    /// Top-k selection of the fast router.
    router_select: ComputePipelineState,
    /// Expert grouping and grouped experts of the fast prefill.
    group: ComputePipelineState,
    expert_in_grouped: [ComputePipelineState; 2],
    expert_out_grouped: [ComputePipelineState; 2],
    combine: ComputePipelineState,
    /// Exact reorganized expert output by `(t, j, c)`.
    expert_out_parts: [ComputePipelineState; 2],
    /// Exact grouped experts of the reorganized prefill.
    expert_in_seq: [ComputePipelineState; 2],
    expert_out_seq: [ComputePipelineState; 2],
    relu2: ComputePipelineState,
    embed: ComputePipelineState,
    /// Affine experts (`quant.rs`) for u4 then u8, compiled only for a
    /// quantized session.
    quant: Option<[QuantKernels; 2]>,
}

impl Kernels {
    fn new(executor: &MetalExecutor, fast: OlalaFast, quantized: bool) -> Result<Self> {
        let quant = quant_kernels(executor, quantized && fast.weights, fast)?;
        let library = compile_library(executor.device(), SOURCE, false, "Olala MoE")?;
        let load = |name: &str| pipeline(&library, executor.device(), name);
        let pair = |name: &str| -> Result<_> {
            Ok([
                load(&format!("olala_expert_{name}_f32"))?,
                load(&format!("olala_expert_{name}_bf16"))?,
            ])
        };
        let router = |kind| {
            load(match kind {
                Router::Exact => "olala_router",
                Router::Sequential => "olala_router_logits_seq",
                Router::Tree => "olala_router_logits_fast",
                Router::Compensated => "olala_router_logits_compensated",
            })
        };
        // Keep both plans resident, sharing every unchanged pipeline.
        let row_kernels = |plan: RowPlan, reuse: Option<&RowKernels>| -> Result<RowKernels> {
            let geodesic = match reuse {
                Some(k) if k.plan.geodesic == plan.geodesic => k.geodesic.clone(),
                _ => load(plan.geodesic)?,
            };
            let router = match reuse {
                Some(k) if k.plan.router == plan.router => k.router.clone(),
                _ => router(plan.router)?,
            };
            let (expert_in, expert_out) = match reuse {
                Some(k) if k.plan.simd_experts == plan.simd_experts => {
                    (k.expert_in.clone(), k.expert_out.clone())
                }
                _ if plan.simd_experts => (pair("in_fast")?, pair("out_fast")?),
                _ => (pair("in")?, pair("out")?),
            };
            Ok(RowKernels {
                plan,
                geodesic,
                router,
                expert_in,
                expert_out,
            })
        };
        let decode = row_kernels(RowPlan::new(fast, 1), None)?;
        let prefill = row_kernels(RowPlan::new(fast, 2), Some(&decode))?;
        Ok(Self {
            decode,
            prefill,
            relu2: load("olala_relu2")?,
            embed: load("olala_embed")?,
            router_select: load("olala_router_select_fast")?,
            group: load("olala_moe_group")?,
            expert_in_grouped: pair("in_grouped")?,
            expert_out_grouped: pair("out_grouped")?,
            combine: load("olala_expert_combine")?,
            expert_out_parts: pair("out_parts")?,
            expert_in_seq: pair("in_seq")?,
            expert_out_seq: pair("out_seq")?,
            quant,
        })
    }

    fn for_rows(&self, rows: usize) -> &RowKernels {
        if rows == 1 {
            &self.decode
        } else {
            &self.prefill
        }
    }
}

/// Exact-order affine expert kernels: decode in, decode out parts, prefill
/// grouped in and out.
struct QuantKernels {
    expert_in: ComputePipelineState,
    expert_out_parts: ComputePipelineState,
    expert_in_seq: ComputePipelineState,
    expert_out_seq: ComputePipelineState,
}

/// Stacked weights of the routed experts, bf16 when the checkpoint is so
/// exactly (lossless read), f32 otherwise; affine codes when quantized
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

/// Resident block end of a layer.
struct Layer {
    gate: Buffer,
    expert_bias: Buffer,
    down: MetalLinearWeightBuffers,
    up: MetalLinearWeightBuffers,
    fc_1: MetalLinearWeightBuffers,
    fc_2: MetalLinearWeightBuffers,
    experts: Experts,
    /// `(scale, bias)` of the geodesics of the mixer and the MLP.
    geo: [(f32, f32); 2],
}

/// Intermediates shared by the layers.
struct Scratch {
    mid: Buffer,
    latent: Buffer,
    ids: Buffer,
    /// `[k]` weights then the router margin.
    weights: Buffer,
    /// Slot-major f32, or compact expert-major bf16 for both NAX products.
    h: Buffer,
    routed_latent: Buffer,
    routed: Buffer,
    shared_h: Buffer,
    shared: Buffer,
    /// `[E]` logits then `[E]` router σ, for the diagnosis of flips.
    trace: Buffer,
    /// `[E + 1]` bounds of each expert in `slots`, or the NAX tile plan.
    offsets: Buffer,
    /// `[rows·k]` pairs `t·k + j` sorted by expert.
    slots: Buffer,
    /// `[rows·k, latent]` output products of each pair.
    partial: Buffer,
}

/// Dimensions of the MoE.
#[derive(Clone, Copy)]
struct Dims {
    hidden: usize,
    experts: usize,
    top_k: usize,
    latent: usize,
    inter: usize,
    shared_inter: usize,
}

/// One decision for both products. Only Direct folds the weighted sum into
/// the output kernel, and only the grouped paths consume offsets and slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpertDispatch {
    Direct,
    Parts,
    GroupedSeq,
    GroupedSimd,
    GroupedNax,
}

/// Geodesics and MoE of Olala on Metal.
pub(super) struct OlalaMoeMetal {
    executor: MetalExecutor,
    kernels: Kernels,
    dims: Dims,
    scale: f32,
    layers: Vec<Layer>,
    scratch: Scratch,
    /// Maximum rows per pass.
    rows: usize,
    fast: OlalaFast,
    /// Measurement: only step `k` of [`Self::encode`] is encoded (geodesic,
    /// router, down, expert input and output, up, shared expert,
    /// final geodesic, from 0 to 7).
    #[cfg(test)]
    pub(super) only: std::cell::Cell<Option<u32>>,
    /// Replay the former default for the digest and segment profile.
    #[cfg(test)]
    pub(super) force_grouped_prefill: bool,
    /// Count both NAX products to catch silent fallbacks in the KL probe.
    #[cfg(test)]
    pub(super) grouped_products: std::cell::Cell<usize>,
    #[cfg(test)]
    pub(super) grouped_precise: std::cell::Cell<usize>,
    #[cfg(test)]
    route_capture: Option<RouteCapture>,
}

/// Per layer, all IDs followed by all weights and margins, in token order
/// independent of the chunk boundaries. Only allocated by diagnostic tests.
#[cfg(test)]
struct RouteCapture {
    bits: Buffer,
    tokens: usize,
    position: std::cell::Cell<usize>,
}

/// Converts to bf16 if every value is exactly so.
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
                "olala Metal: hidden {}, experts {}, top_k {} unsupported",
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

    /// Each active expert contributes at most 15 unused lanes in its
    /// last tile. No expert can contribute more tiles than live slots.
    fn max_tiles(self, rows: usize) -> usize {
        let slots = rows * self.top_k;
        slots.min((slots + self.experts * (MOE_COOP_TILE_M - 1)) / MOE_COOP_TILE_M)
    }

    /// The grouping kernel can emit a tile plan even without NAX products.
    /// Reserve its requested layout before selecting the executable variant.
    fn grouped_plan(
        self,
        rows: usize,
        requested: Option<TiledPrecision>,
        available: impl FnOnce(TiledPrecision) -> bool,
    ) -> (usize, Option<TiledPrecision>) {
        let mut words = self.experts + 1;
        if requested.is_some() {
            words = words.max(1 + 3 * self.max_tiles(rows));
        }
        (words, requested.filter(|&p| available(p)))
    }

    fn expert_dispatch(self, rows: usize, bf16: bool, fast: OlalaFast) -> ExpertDispatch {
        // The two products swap N and K. Both must cover whole 32-column
        // tiles, which also satisfies the 16-wide K step. The kernel uses
        // 32-bit activation indices and 64-bit stacked weight offsets.
        if fast.grouped_experts.is_some()
            && rows > 1
            && bf16
            && [self.latent, self.inter].into_iter().all(|n| {
                n > 0 && n.is_multiple_of(32) && n <= u32::MAX as usize / (rows * self.top_k)
            })
        {
            return ExpertDispatch::GroupedNax;
        }
        if RowPlan::new(fast, rows).simd_experts {
            return if rows > 1 && self.latent <= 512 && self.inter <= 1024 {
                ExpertDispatch::GroupedSimd
            } else {
                ExpertDispatch::Direct
            };
        }
        if !fast.reorg {
            return ExpertDispatch::Direct;
        }
        if rows == 1 {
            // Decode needs the parallelism of one output product per rank.
            return ExpertDispatch::Parts;
        }
        // olala_expert_grouped_seq stages 128 x 32 weights and pays two
        // barriers per K tile for up to eight slots. Below one full tile
        // per expert on average, skip grouping, staging and the separate
        // combine for bf16. At 256 rows Olala averages 256 * 6 / 256 = 6.
        // This is a shape estimate, with no router readback. Both paths
        // accumulate in increasing K, then in ascending expert order.
        const SLOTS_PER_TILE: usize = 8;
        if bf16 && rows * self.top_k < SLOTS_PER_TILE * self.experts {
            ExpertDispatch::Direct
        } else {
            ExpertDispatch::GroupedSeq
        }
    }
}

/// Affine expert kernels for `bits`, `None` without quantization. They
/// mirror the exact-order kernels picked by the reorganized default, so a
/// quantized session needs `reorg` without SIMD expert products.
fn quant_kernels(
    executor: &MetalExecutor,
    quantized: bool,
    fast: OlalaFast,
) -> Result<Option<[QuantKernels; 2]>> {
    if !quantized {
        return Ok(None);
    }
    if !fast.affine_kernels() {
        return Err(InferError::Config(
            "olala: packed experts require `reorg` without `reductions` or `experts`".into(),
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
    /// Loads the geodesics and MoE of all layers of `reference`,
    /// intermediates sized for `rows` tokens per pass.
    ///
    /// # Errors
    ///
    /// Returns an error on a config, read or Metal compilation failure.
    pub(super) fn new(reference: &OlalaReference, rows: usize, fast: OlalaFast) -> Result<Self> {
        let ckpt = reference.checkpoint();
        let c = &ckpt.config;
        let dims = Dims::new(c)?;
        let executor = MetalExecutor::new()?;
        let kernels = Kernels::new(&executor, fast, ckpt.quant_bits().is_some())?;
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
        Ok(Self::from_layers(
            executor,
            kernels,
            dims,
            c.routed_scale,
            layers,
            rows,
            fast,
        ))
    }

    fn from_layers(
        executor: MetalExecutor,
        kernels: Kernels,
        dims: Dims,
        scale: f32,
        layers: Vec<Layer>,
        rows: usize,
        mut fast: OlalaFast,
    ) -> Self {
        let (plan_words, grouped) = dims.grouped_plan(rows, fast.grouped_experts, |p| {
            executor.grouped_relu2_pipelines(p).is_some()
        });
        fast.grouped_experts = grouped;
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
            offsets: f32_buffer(&executor, &vec![0.0; plan_words]),
            slots: buffer(dims.top_k),
            partial: buffer(dims.top_k * dims.latent),
        };
        Self {
            executor,
            kernels,
            dims,
            scale,
            layers,
            scratch,
            rows,
            fast,
            #[cfg(test)]
            only: std::cell::Cell::new(None),
            #[cfg(test)]
            force_grouped_prefill: false,
            #[cfg(test)]
            grouped_products: std::cell::Cell::new(0),
            #[cfg(test)]
            grouped_precise: std::cell::Cell::new(0),
            #[cfg(test)]
            route_capture: None,
        }
    }

    #[cfg(test)]
    pub(super) fn capture_routes(&mut self, tokens: usize) {
        let words = self.layers.len() * tokens * (2 * self.dims.top_k + 1);
        self.route_capture = Some(RouteCapture {
            bits: f32_buffer(&self.executor, &vec![0.0; words]),
            tokens,
            position: std::cell::Cell::new(0),
        });
    }

    #[cfg(test)]
    pub(super) fn take_routes(&mut self) -> Result<Vec<u32>> {
        let capture = self
            .route_capture
            .take()
            .expect("invariant: capture active");
        assert_eq!(capture.position.get(), capture.tokens);
        crate::metal_backend::read_u32_buffer(&capture.bits, capture.bits.length() as usize / 4)
    }

    #[cfg(test)]
    fn record_routes(
        &self,
        encoder: &ComputeCommandEncoderRef,
        layer: usize,
        rows: usize,
        capture: &RouteCapture,
    ) -> Result<()> {
        let k = self.dims.top_k;
        let pos = capture.position.get();
        assert!(pos + rows <= capture.tokens);
        let base = layer * capture.tokens * (2 * k + 1);
        // Copy raw halves so even small integer IDs never pass through f32.
        for (src, offset, width) in [
            (&self.scratch.ids, base, k),
            (&self.scratch.weights, base + capture.tokens * k, k + 1),
        ] {
            self.executor.encode_copy_u16_with_offsets(
                encoder,
                src,
                0,
                &capture.bits,
                ((offset + pos * width) * 4) as u64,
                rows * width * 2,
            )?;
        }
        if layer + 1 == self.layers.len() {
            capture.position.set(pos + rows);
        }
        Ok(())
    }

    /// Chosen experts (ascending indices) and router margin of the last
    /// encoded block, to be read after the command buffer has run.
    ///
    /// # Errors
    ///
    /// Returns an error if a buffer is unreadable.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-by-layer path of the tests")
    )]
    pub(super) fn route(&self) -> Result<(Vec<usize>, f32)> {
        let k = self.dims.top_k;
        // The u32 indices read back as f32 keep their bits.
        let ids = read_f32_buffer(&self.scratch.ids, k)?;
        let weights = read_f32_buffer(&self.scratch.weights, k + 1)?;
        Ok((
            ids.iter().map(|v| v.to_bits() as usize).collect(),
            weights[k],
        ))
    }

    /// Router input (output of the first geodesic), logits and σ of the
    /// last encoded block, to diagnose a routing flip.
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

    /// Encodes the normalized embeddings of tokens `ids` (at most
    /// [`super::MAX_ROWS`], passed as `set_bytes`) from `table` (bf16
    /// `[vocab, hidden]`) into `out` `[ids.len(), hidden]`.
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
        encoder.set_compute_pipeline_state(&self.kernels.for_rows(rows).geodesic);
        bind(encoder, &buffers);
        set_value(encoder, 4, &[self.dims.hidden as u32, u32::from(add)]);
        set_value(
            encoder,
            5,
            &[scale, bias, (layer + 1) as f32, std::f32::consts::FRAC_PI_4],
        );
        dispatch(encoder, (rows, 1), 256);
    }

    /// Encodes the end of block `layer` over `rows` tokens: input `x` and output
    /// `y` of the mixer (`[rows, hidden]` f32) → output residual `out`.
    /// The optional NAX projections leave routing and routed expert dispatch
    /// under their own levers.
    ///
    /// # Errors
    ///
    /// Returns an error if `layer` does not exist, if `rows` exceeds the
    /// capacity or on a matmul encoding failure.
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
                "olala Metal: {rows} rows for a capacity of {}",
                self.rows
            )));
        }
        let w = self
            .layers
            .get(layer)
            .ok_or_else(|| InferError::Config(format!("olala Metal: layer {layer} missing")))?;
        if self.step(0) {
            self.encode_geodesic(encoder, [x, y, y, &s.mid], false, w.geo[0], layer, rows);
        }
        if self.step(1) {
            self.encode_router(encoder, w, rows);
            #[cfg(test)]
            if let Some(capture) = &self.route_capture {
                self.record_routes(encoder, layer, rows, capture)?;
            }
        }
        let matmul =
            |input: &Buffer, in_dim: usize, weight: &MetalLinearWeightBuffers, output: &Buffer| {
                linear(
                    &self.executor,
                    encoder,
                    input,
                    [rows, in_dim],
                    weight,
                    output,
                    self.fast.linear.map(|p| (p, self.rows)),
                )
            };
        if self.step(2) {
            matmul(&s.mid, d.hidden, &w.down, &s.latent)?;
        }
        self.encode_experts(encoder, &w.experts, rows);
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

    /// Router: chosen experts `ids`, weights and margin `weights`, logits and σ
    /// in `trace` (fast, exact reorganized or exact).
    fn encode_router(&self, encoder: &ComputeCommandEncoderRef, w: &Layer, rows: usize) {
        let (d, s) = (self.dims, &self.scratch);
        let dims = [d.hidden as u32, d.experts as u32, d.top_k as u32];
        let kernels = self.kernels.for_rows(rows);
        encoder.set_compute_pipeline_state(&kernels.router);
        if kernels.plan.router == Router::Exact {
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
        if kernels.plan.router == Router::Sequential {
            dispatch(encoder, (rows, d.experts.div_ceil(64)), 64);
        } else {
            dispatch(encoder, (rows, d.experts.div_ceil(8)), 256);
        }
        encoder.set_compute_pipeline_state(&self.kernels.router_select);
        bind(encoder, &[&s.trace, &w.expert_bias, &s.ids, &s.weights]);
        set_value(encoder, 4, &dims);
        set_value(encoder, 5, &self.scale);
        dispatch(encoder, (rows, 1), 32);
    }

    fn encode_experts(&self, encoder: &ComputeCommandEncoderRef, w: &Experts, rows: usize) {
        let experts = self.dims.expert_dispatch(rows, w.bf16, self.fast);
        #[cfg(test)]
        let experts = if self.force_grouped_prefill && rows > 1 {
            ExpertDispatch::GroupedSeq
        } else {
            experts
        };
        if self.step(3) {
            self.encode_experts_in(encoder, w, rows, experts);
        }
        if self.step(4) {
            self.encode_experts_out(encoder, w, rows, experts);
        }
    }

    /// The grouped input writes compact H (bf16 fast, f32 precise). The output restores slot
    /// order in f32 partials for the usual deterministic, weighted combine.
    fn encode_nax_product(
        &self,
        encoder: &ComputeCommandEncoderRef,
        w: &Experts,
        rows: usize,
        gather: bool,
    ) {
        let (d, s) = (self.dims, &self.scratch);
        let precision = self
            .fast
            .grouped_experts
            .expect("invariant: grouped NAX dispatch has a precision");
        let [relu2, scatter] = self
            .executor
            .grouped_relu2_pipelines(precision)
            .expect("invariant: from_layers disables grouped experts without both pipelines");
        let (kernel, x, weight, y, k, n) = if gather {
            (relu2, &s.latent, &w.w_in, &s.h, d.latent, d.inter)
        } else {
            (scatter, &s.h, &w.w_out, &s.partial, d.inter, d.latent)
        };
        encoder.set_compute_pipeline_state(kernel);
        bind(encoder, &[x, weight, &s.offsets, &s.slots, y]);
        set_value(encoder, 5, &[k as u32, n as u32, d.top_k as u32, 0]);
        dispatch(encoder, (n / 32, d.max_tiles(rows)), 32);
        #[cfg(test)]
        {
            self.grouped_products.set(self.grouped_products.get() + 1);
            if precision == TiledPrecision::Precise {
                self.grouped_precise.set(self.grouped_precise.get() + 1);
            }
        }
    }

    /// Input of the chosen experts `h`: grouped by expert, or
    /// per row (one simdgroup per output in fast mode, one thread otherwise).
    fn encode_experts_in(
        &self,
        encoder: &ComputeCommandEncoderRef,
        w: &Experts,
        rows: usize,
        path: ExpertDispatch,
    ) {
        let (d, s) = (self.dims, &self.scratch);
        if matches!(
            path,
            ExpertDispatch::GroupedSeq | ExpertDispatch::GroupedSimd | ExpertDispatch::GroupedNax
        ) {
            self.encode_group(encoder, rows, path);
        }
        if path == ExpertDispatch::GroupedNax {
            self.encode_nax_product(encoder, w, rows, true);
            return;
        }
        if let (Some(qs), Some(a)) = (&self.kernels.quant, &w.affine) {
            let q = &qs[usize::from(a.in_bits == 8)];
            if path == ExpertDispatch::GroupedSeq {
                encoder.set_compute_pipeline_state(&q.expert_in_seq);
                bind(encoder, &[&s.latent, &w.w_in, &s.offsets, &s.slots, &s.h]);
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
                bind(encoder, &[&s.latent, &w.w_in, &s.ids, &s.h]);
                set_value(encoder, 4, &d.moe(rows));
                encoder.set_buffer(5, Some(&a.in_scales), 0);
                encoder.set_buffer(6, Some(&a.in_biases), 0);
                dispatch(encoder, ((rows * d.top_k * d.inter).div_ceil(256), 1), 256);
            }
            return;
        }
        let variant = usize::from(w.bf16);
        if path == ExpertDispatch::GroupedSeq {
            encoder.set_compute_pipeline_state(&self.kernels.expert_in_seq[variant]);
            bind(encoder, &[&s.latent, &w.w_in, &s.offsets, &s.slots, &s.h]);
            set_value(
                encoder,
                5,
                &[d.latent as u32, d.inter as u32, d.top_k as u32, 0],
            );
            dispatch(encoder, (d.experts, d.inter.div_ceil(128)), 128);
            return;
        }
        if path == ExpertDispatch::GroupedSimd {
            encoder.set_compute_pipeline_state(&self.kernels.expert_in_grouped[variant]);
            bind(encoder, &[&s.latent, &w.w_in, &s.offsets, &s.slots, &s.h]);
            set_value(encoder, 5, &d.moe(rows));
            dispatch(encoder, (d.experts, d.inter.div_ceil(8)), 256);
            return;
        }
        let kernels = self.kernels.for_rows(rows);
        let per_group = if kernels.plan.simd_experts { 8 } else { 256 };
        encoder.set_compute_pipeline_state(&kernels.expert_in[variant]);
        bind(encoder, &[&s.latent, &w.w_in, &s.ids, &s.h]);
        set_value(encoder, 4, &d.moe(rows));
        dispatch(
            encoder,
            ((rows * d.top_k * d.inter).div_ceil(per_group), 1),
            256,
        );
    }

    /// Output of the experts, weighted sum in `routed_latent`: grouped,
    /// exact reorganized by `(t, j, c)`, or per row.
    fn encode_experts_out(
        &self,
        encoder: &ComputeCommandEncoderRef,
        w: &Experts,
        rows: usize,
        path: ExpertDispatch,
    ) {
        let (d, s) = (self.dims, &self.scratch);
        let variant = usize::from(w.bf16);
        if path != ExpertDispatch::Direct {
            if let (Some(qs), Some(a)) = (&self.kernels.quant, &w.affine) {
                let q = &qs[usize::from(a.out_bits == 8)];
                if path == ExpertDispatch::GroupedSeq {
                    encoder.set_compute_pipeline_state(&q.expert_out_seq);
                    bind(encoder, &[&s.h, &w.w_out, &s.offsets, &s.slots, &s.partial]);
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
                    bind(encoder, &[&s.h, &w.w_out, &s.ids, &s.partial]);
                    set_value(encoder, 4, &d.moe(rows));
                    encoder.set_buffer(5, Some(&a.out_scales), 0);
                    encoder.set_buffer(6, Some(&a.out_biases), 0);
                    dispatch(encoder, ((rows * d.top_k * d.latent).div_ceil(256), 1), 256);
                }
            } else if path == ExpertDispatch::GroupedNax {
                self.encode_nax_product(encoder, w, rows, false);
            } else if path == ExpertDispatch::GroupedSeq {
                encoder.set_compute_pipeline_state(&self.kernels.expert_out_seq[variant]);
                bind(encoder, &[&s.h, &w.w_out, &s.offsets, &s.slots, &s.partial]);
                set_value(
                    encoder,
                    5,
                    &[d.inter as u32, d.latent as u32, d.top_k as u32, 0],
                );
                dispatch(encoder, (d.experts, d.latent.div_ceil(128)), 128);
            } else if path == ExpertDispatch::GroupedSimd {
                encoder.set_compute_pipeline_state(&self.kernels.expert_out_grouped[variant]);
                bind(encoder, &[&s.h, &w.w_out, &s.offsets, &s.slots, &s.partial]);
                set_value(encoder, 5, &d.moe(rows));
                dispatch(encoder, (d.experts, d.latent.div_ceil(8)), 256);
            } else {
                encoder.set_compute_pipeline_state(&self.kernels.expert_out_parts[variant]);
                bind(encoder, &[&s.h, &w.w_out, &s.ids, &s.partial]);
                set_value(encoder, 4, &d.moe(rows));
                dispatch(encoder, ((rows * d.top_k * d.latent).div_ceil(256), 1), 256);
            }
            encoder.set_compute_pipeline_state(&self.kernels.combine);
            bind(encoder, &[&s.partial, &s.weights, &s.routed_latent]);
            set_value(encoder, 3, &d.moe(rows));
            dispatch(encoder, ((rows * d.latent).div_ceil(256), 1), 256);
            return;
        }
        let kernels = self.kernels.for_rows(rows);
        let per_group = if kernels.plan.simd_experts { 8 } else { 256 };
        encoder.set_compute_pipeline_state(&kernels.expert_out[variant]);
        bind(
            encoder,
            &[&s.h, &w.w_out, &s.ids, &s.weights, &s.routed_latent],
        );
        set_value(encoder, 5, &d.moe(rows));
        dispatch(encoder, ((rows * d.latent).div_ceil(per_group), 1), 256);
    }

    /// (row, rank) pairs grouped by expert in `offsets`/`slots`.
    fn encode_group(&self, encoder: &ComputeCommandEncoderRef, rows: usize, path: ExpertDispatch) {
        let (d, s) = (self.dims, &self.scratch);
        encoder.set_compute_pipeline_state(&self.kernels.group);
        bind(encoder, &[&s.ids, &s.offsets, &s.slots]);
        let bm = if path == ExpertDispatch::GroupedNax {
            MOE_COOP_TILE_M
        } else {
            0
        };
        set_value(
            encoder,
            3,
            &[d.experts as u32, (rows * d.top_k) as u32, bm as u32, 0],
        );
        dispatch(encoder, (1, 1), 256);
    }

    /// True if step `k` of [`Self::encode`] is encoded: always, except
    /// in per-step measurement (`only` field of the tests).
    fn step(&self, k: u32) -> bool {
        #[cfg(test)]
        if let Some(only) = self.only.get() {
            return only == k;
        }
        let _ = k;
        true
    }
}

#[cfg(test)]
fn synthetic_expert_dims() -> Dims {
    Dims {
        hidden: 64,
        experts: 37,
        top_k: 6,
        latent: 64,
        inter: 96,
        shared_inter: 64,
    }
}

#[test]
fn grouped_plan_without_nax_keeps_tile_capacity() {
    let d = synthetic_expert_dims();
    let rows = d.experts;
    assert_eq!(d.grouped_plan(rows, None, |_| false), (38, None));
    for mode in [TiledPrecision::Fast, TiledPrecision::Precise] {
        let (words, grouped_experts) = d.grouped_plan(rows, Some(mode), |_| false);
        assert_eq!((words, grouped_experts), (145, None));
        let fallback = OlalaFast {
            grouped_experts,
            ..OlalaFast::DEFAULT
        };
        assert_eq!(
            d.expert_dispatch(rows, true, fallback),
            ExpertDispatch::Direct
        );
        assert_eq!(
            d.grouped_plan(rows, Some(mode), |_| true),
            (145, Some(mode))
        );
    }
}

#[test]
#[ignore = "Metal GPU, synthetic bf16 experts with skewed routing"]
fn olala_grouped_experts_synthetic() -> Result<()> {
    use crate::metal_backend::{commit_and_wait, read_u32_buffer, EncoderEndGuard};

    // Six slots per expert on average. Include empty, singleton, full,
    // 17-slot and multi-tile experts, with unequal weights and a margin.
    let d = synthetic_expert_dims();
    let rows = d.experts;
    let executor = MetalExecutor::new()?;
    let fast = OlalaFast {
        grouped_experts: Some(TiledPrecision::Fast),
        ..OlalaFast::DEFAULT
    };
    let kernels = Kernels::new(&executor, fast, false)?;
    let mut moe = OlalaMoeMetal::from_layers(executor, kernels, d, 1.0, vec![], rows, fast);
    let candidate = moe.fast;
    let nax = candidate.grouped_experts.is_some();
    let precise = OlalaFast {
        grouped_experts: nax.then_some(TiledPrecision::Precise),
        ..candidate
    };
    assert_eq!(
        moe.executor
            .grouped_relu2_pipelines(TiledPrecision::Precise)
            .is_some(),
        nax
    );
    assert!(
        nax || !moe
            .executor
            .device()
            .supports_family(metal::MTLGPUFamily::Metal4),
        "grouped bf16 pipelines missing on Metal 4"
    );
    let queue = moe.executor.device().new_command_queue();
    let mut ids = Vec::new();
    let mut scores = Vec::new();
    for t in 0..rows as u32 {
        ids.extend([
            0,
            1 + u32::from(t >= 16),
            3 + u32::from(t >= 17),
            5 + u32::from(t != 0),
            7 + t % 11,
            18 + t * 7 % 17,
        ]);
        scores.extend((0..6).map(|j| (1 + (t + j) % 7) as f32 / 16.0));
        scores.push(-100.0); // Poison the margin column.
    }
    moe.scratch.ids = f32_buffer(&moe.executor, bytemuck::cast_slice(&ids));
    moe.scratch.weights = f32_buffer(&moe.executor, &scores);

    // Check the actual GPU plan even on macOS 15, where MPP is absent.
    let plan_words = 1 + 3 * d.max_tiles(rows);
    assert!(moe.scratch.offsets.length() >= (plan_words * size_of::<u32>()) as u64);
    let cb = queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    moe.encode_group(guard.encoder(), rows, ExpertDispatch::GroupedNax);
    guard.end();
    commit_and_wait(cb)?;
    let plan = read_u32_buffer(&moe.scratch.offsets, plan_words)?;
    assert_eq!(plan[0], 42);
    let mut slots = read_u32_buffer(&moe.scratch.slots, ids.len())?;
    let mut cursor = 0;
    for tile in plan[1..].chunks_exact(3).take(plan[0] as usize) {
        let (e, begin, end) = (tile[0], tile[1] as usize, tile[2] as usize);
        assert_eq!(begin, cursor);
        assert!((1..=MOE_COOP_TILE_M).contains(&(end - begin)));
        assert!(slots[begin..end].iter().all(|&s| ids[s as usize] == e));
        cursor = end;
    }
    assert_eq!(cursor, ids.len());
    slots.sort_unstable();
    assert!(slots.into_iter().eq(0..ids.len() as u32));

    // Small integers make every dot and bf16 conversion exact. Select three
    // signed inputs across K, including the last column, then mix all hidden
    // channels. The second pass uses dense weights and non-bf16 activations.
    let mut seed = 41_u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as f32 - 128.0
    };
    for dense in [false, true] {
        let mut w_in = vec![0.0; d.experts * d.inter * d.latent];
        for row in w_in.chunks_exact_mut(d.latent) {
            if dense {
                row.iter_mut().for_each(|x| *x = sample() / 512.0);
            } else {
                for k in [3, 32, d.latent - 1] {
                    row[k] = sample().signum();
                }
            }
        }
        let w_out: Vec<_> = (0..w_in.len()).map(|_| sample() / 512.0).collect();
        let w = experts_buffers(&moe.executor, &w_in, &w_out);
        assert!(w.bf16);
        let x: Vec<_> = (0..rows * d.latent)
            .map(|_| {
                if dense {
                    sample() / 127.0
                } else {
                    (sample() % 5.0).trunc()
                }
            })
            .collect();
        moe.scratch.latent = f32_buffer(&moe.executor, &x);
        let mut run = |mode| -> Result<_> {
            moe.fast = mode;
            let cb = queue.new_command_buffer();
            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
            moe.encode_experts(guard.encoder(), &w, rows);
            guard.end();
            commit_and_wait(cb)?;
            read_f32_buffer(&moe.scratch.routed_latent, rows * d.latent)
        };
        let got = run(candidate)?;
        let split = run(precise)?;
        let want = run(OlalaFast::EXACT)?;
        assert!(want.iter().any(|&v| v != 0.0));
        if dense && nax {
            use crate::olala_ref::tests::gemm::relative_l2;
            let fast = relative_l2(&got, &want);
            let precise = relative_l2(&split, &want);
            eprintln!("grouped relative L2 vs exact: fast={fast:.3e}, precise={precise:.3e}");
            assert!(fast < 0.015 && precise < 5e-5 && precise < fast / 50.0);
        } else {
            assert_eq!(got, want);
            assert_eq!(split, want);
        }
    }
    assert_eq!(moe.grouped_products.get(), if nax { 8 } else { 0 });
    assert_eq!(moe.grouped_precise.get(), if nax { 4 } else { 0 });
    Ok(())
}

#[test]
#[ignore = "Metal GPU, synthetic one-ulp top-k boundary"]
fn olala_router_compensated_margin_synthetic() -> Result<()> {
    use crate::metal_backend::{commit_and_wait, read_u32_buffer, EncoderEndGuard};

    // At 16, adding 2^-20 rounds back to 16. Expert 1 needs that residual
    // after cancellation with -16 from another lane. Expert 2 has the
    // same dot, but loses the residual at the first SIMD merge instead.
    // Both sigmoid scores are four ulps above 0.5. Bias expert 0 by three
    // ulps so the margin for k=2 is exactly one ulp.
    let executor = MetalExecutor::new()?;
    let [logits, select] = pipelines(
        &executor,
        SOURCE,
        [
            "olala_router_logits_compensated",
            "olala_router_select_fast",
        ],
    )?;
    let ulp = f32::EPSILON / 2.0;
    let residual = 16.0 * ulp;
    let mut gate = [0.0; 3 * 64];
    for (expert, channel) in [(1, 32), (2, 16)] {
        gate[expert * 64] = 16.0;
        gate[expert * 64 + channel] = residual;
        gate[expert * 64 + 1] = -16.0;
    }
    let buffer = |data: &[f32]| f32_buffer(&executor, data);
    let (x, gate) = (buffer(&[1.0; 64]), buffer(&gate));
    let bias = buffer(&[3.0 * ulp, 0.0, 0.0]);
    let (trace, ids, weights) = (buffer(&[0.0; 6]), buffer(&[0.0; 2]), buffer(&[0.0; 3]));
    let dims = [64_u32, 3, 2, 0];
    let queue = executor.device().new_command_queue();
    let cb = queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    let encoder = guard.encoder();
    encoder.set_compute_pipeline_state(&logits);
    bind(encoder, &[&x, &gate, &trace]);
    set_value(encoder, 3, &dims);
    dispatch(encoder, (1, 1), 256);
    encoder.set_compute_pipeline_state(&select);
    bind(encoder, &[&trace, &bias, &ids, &weights]);
    set_value(encoder, 4, &dims);
    set_value(encoder, 5, &1.0_f32);
    dispatch(encoder, (1, 1), 32);
    guard.end();
    commit_and_wait(cb)?;
    assert_eq!(read_f32_buffer(&trace, 3)?, [0.0, residual, residual]);
    assert_eq!(read_u32_buffer(&ids, 2)?, [1, 2]);
    assert_eq!(read_f32_buffer(&weights, 3)?[2], ulp);
    Ok(())
}

#[test]
fn olala_moe_reductions_are_single_row_and_independent() {
    use OlalaFast as Fast;
    let default = RowPlan {
        geodesic: "olala_geodesic_reorg",
        router: Router::Sequential,
        simd_experts: false,
    };
    let exact = RowPlan {
        geodesic: "olala_geodesic",
        router: Router::Exact,
        simd_experts: false,
    };
    let all = RowPlan {
        geodesic: "olala_geodesic_compensated",
        router: Router::Compensated,
        simd_experts: true,
    };
    for (flag, expected) in [
        (
            "geodesic",
            RowPlan {
                geodesic: all.geodesic,
                ..default
            },
        ),
        (
            "router",
            RowPlan {
                router: all.router,
                ..default
            },
        ),
        (
            "experts",
            RowPlan {
                simd_experts: true,
                ..default
            },
        ),
    ] {
        let fast = Fast::resolve(false, Some(&format!("weights,reorg,{flag}")), Fast::EXACT);
        assert_eq!(RowPlan::new(fast, 1), expected);
        assert_eq!(fast.affine_kernels(), flag != "experts");
        assert_eq!(
            super::mamba::scan_kernels(fast, 128),
            super::mamba::scan_kernels(Fast::DEFAULT, 128)
        );
        for rows in [2, 88, 256, 1024] {
            assert_eq!(RowPlan::new(fast, rows), default);
        }
    }
    for rows in [1, 256] {
        assert_eq!(RowPlan::new(Fast::EXACT, rows), exact);
        assert_eq!(RowPlan::new(Fast::DEFAULT, rows), default);
    }
    assert_eq!(RowPlan::new(Fast::ALL, 1), all);
    assert_eq!(
        RowPlan::new(Fast::ALL, 256),
        RowPlan {
            geodesic: "olala_geodesic_fast",
            router: Router::Tree,
            simd_experts: true
        }
    );
}

#[test]
fn expert_dispatch_by_shape() {
    use ExpertDispatch::{Direct, GroupedNax, GroupedSeq, GroupedSimd, Parts};

    let d = Dims {
        hidden: 1536,
        experts: 256,
        top_k: 6,
        latent: 384,
        inter: 768,
        shared_inter: 1536,
    };
    let default = OlalaFast::DEFAULT;
    for (rows, expected) in [
        (1, Parts),
        (2, Direct),
        (88, Direct), // tail of a 600-token prefill
        (256, Direct),
        (341, Direct),
        (342, GroupedSeq),
        (1024, GroupedSeq),
    ] {
        assert_eq!(d.expert_dispatch(rows, true, default), expected, "{rows}");
        assert_eq!(d.expert_dispatch(rows, true, OlalaFast::EXACT), Direct);
    }
    // Exactly eight slots per expert. The threshold follows the shape.
    let full = Dims { top_k: 8, ..d };
    assert_eq!(full.expert_dispatch(255, true, default), Direct);
    assert_eq!(full.expert_dispatch(256, true, default), GroupedSeq);

    // f32 and affine experts retain the original reorganization.
    assert_eq!(d.expert_dispatch(1, false, default), Parts);
    assert_eq!(d.expert_dispatch(256, false, default), GroupedSeq);
    let experts = OlalaFast {
        experts: true,
        ..default
    };
    for bf16 in [true, false] {
        assert_eq!(d.expert_dispatch(1, bf16, experts), Direct);
        for rows in [2, 256, 342] {
            assert_eq!(
                d.expert_dispatch(rows, bf16, experts),
                d.expert_dispatch(rows, bf16, default)
            );
        }
    }
    assert_eq!(d.expert_dispatch(1, true, OlalaFast::ALL), Direct);
    assert_eq!(d.expert_dispatch(256, true, OlalaFast::ALL), GroupedNax);
    assert_eq!(d.expert_dispatch(256, false, OlalaFast::ALL), GroupedSimd);
    assert_eq!(
        d.expert_dispatch(256, true, OlalaFast::REDUCTIONS),
        GroupedSimd
    );
    let wide = Dims { latent: 513, ..d };
    assert_eq!(wide.expert_dispatch(256, true, OlalaFast::ALL), Direct);

    for precision in [TiledPrecision::Fast, TiledPrecision::Precise] {
        let grouped = OlalaFast {
            grouped_experts: Some(precision),
            ..default
        };
        assert!(grouped.affine_kernels());
        assert_eq!(d.expert_dispatch(1, true, grouped), Parts);
        for rows in [2, 88, 256, 342, 1024] {
            assert_eq!(d.expert_dispatch(rows, true, grouped), GroupedNax);
            assert_eq!(d.expert_dispatch(rows, false, grouped), GroupedSeq);
            for ragged in [wide, Dims { inter: 752, ..d }] {
                assert_eq!(
                    ragged.expert_dispatch(rows, true, grouped),
                    ragged.expert_dispatch(rows, true, default)
                );
            }
        }
    }
    // At most one partial tile per expert, even under extreme imbalance.
    assert_eq!(d.max_tiles(2), 12);
    assert_eq!(d.max_tiles(256), 336);
    assert_eq!(d.max_tiles(1024), 624);
}
