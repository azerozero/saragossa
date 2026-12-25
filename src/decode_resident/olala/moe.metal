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
