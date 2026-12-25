//! Metal decode and prefill of Olala's M layers (Mamba-3 MIMO).
//!
//! One pass of `T` tokens (1 in decode) per layer: fused projection (one
//! matmul over the `T` rows) (`in_proj` interleaved per head
//! `[z, x, dt, A, trap]` then `in_proj_dyn` `[B, C, angles]`), RMS norms of B
//! and C, per-head preparation (time step, unreduced cumulative angle, biased
//! and rotated `q`/`k`), f32 SSM state update `[H, P, N]` and MIMO output,
//! then `mixer_proj`. The exact order of f32 operations is that of the CPU
//! reference (`src/olala_ref/mamba.rs`): sequential sums, split FMA
//! contraction. The per-head preparation and the SSM state loop over the `T`
//! tokens in order, one dispatch each: a sequential recurrence with an
//! initial state, bit-identical to token-by-token decode. The tiled
//! scan keeps this state order and parallelizes the output dots and gates.
//!
//! The states (angle, SSM, last `k` and last `x`) stay exact f32, like
//! `OlalaCache::exact`. The last `k`/`x` alternates between two buffers by
//! position parity. [`StatefulScan`] shares the chunk boundary with gated
//! delta. The trapezoidal rank-`R` update needs the previous token's factors
//! even on the first row of a continuation.

use std::sync::Arc;

use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions};

use super::{
    bind, copy_last_row, dispatch, fused_affine, pipelines, set_value, upload, weights,
    KernelLever, OlalaFast, OlalaStateMode, Pass, Projections,
};
#[cfg(test)]
use crate::metal_backend::{
    at_encoder_stage, commit_and_wait, read_f32_buffer, EncoderEndGuard, EncoderStageHook,
};
use crate::metal_backend::{
    post_dispatch_barrier, rope::RowRotation, MetalExecutor, MetalLinearWeightBuffers, RowRmsNorm,
    ScratchLease, ScratchPool, StatefulScan,
};
use crate::olala_ref::OlalaReference;
use crate::qwen_loader::olala::{OlalaConfig, OlalaLayerKind};
#[cfg(test)]
use crate::Tensor;
use crate::{InferError, Result};

mod decode;
#[cfg(test)]
mod scan_tests;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `ln(1 + eˣ)` with threshold 20 (`F.softplus`). `log1p` uses Goldberg's
// correction, which Metal lacks, to follow the reference `ln_1p`.
static inline float softplus(float x) {
    if (x > 20.0f) {
        return x;
    }
    const float e = exp(x);
    const float u = 1.0f + e;
    return u == 1.0f ? e : log(u) * (e / (u - 1.0f));
}

// RMS norms (gain `1 + w`) of the `N` groups of B (tg.x < R) and C (tg.x ≥ R)
// of row `tg.y`, sequential sum, `N` threads.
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

// Preparation of head `h` over `rows.x` rows in order, `N` threads:
// coefficients `(e^{A dt}, (1-trap)·dt·e^{A dt}, trap·dt)`, angle `+=
// tanh(a)·dt·π` (sequential accumulation from one row to the next), `q = C + bias`
// and `k = B + bias` rotated by pairs `(i, i + N/2)`, raw `x` copied.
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
    // rows: (rows, start of `in_proj_dyn`, width of `proj`, heads).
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
        // `dt`, `cs` and `sn` are rewritten on the next row.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fast mode, preparation in two dispatches. Cumulative angle of head `h`
// over the `rows.x` rows in order, one thread per angle, no barrier: each
// thread recomputes the row's time step (same expression as `olala_m_head`)
// and writes each row's current angle into `angles_t` `[rows, H, angles]`.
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

// Fast mode: the rest of `olala_m_head` for row `tg.y` and head `tg.x`
// (coefficients, `q`/`k` rotated from `angles_t`, `x` copied), `N` threads,
// all rows in parallel.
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

// SSM state of row `(h, pi)` over `rows.x` tokens in order, `N` threads:
// `s·e^{A dt} + Σ_r β·v'_r k'_r + Σ_r γ·v_r k_r` with `v_r =
// x·mimo_x[h,r]` (previous term read from `k_prev`/`x_prev` for the first
// token, absent at position 0), then output `Σ_r out[h,r,pi]·(s·q_r +
// D·v_r)·silu(z·mimo_z[h,r,pi])`: thread `r < R` does the sequential product
// `s·q_r`, thread 0 sums the `R` terms in order.
// `MODE` 1 (fast): `s·q_r` reduced by `simd_sum` then across simdgroups;
// 2 (exact reorganization, `N % 4 == 0`): same sequential products read
// as float4.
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
    // rows: (rows, width of `proj`, heads).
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

// Fast mode, `N % 32 == 0` and `N ≤ 256`: one simdgroup per row `(h, pi)`
// (`tg.x·8 + sg`), each lane carries the state elements `l + 32·i`.
// Element-by-element update identical to `olala_m_state`; `s·q_r` reduced by
// `simd_sum`, no threadgroup barrier.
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

// Upstream cache rounding at the end of the call (`round` of the reference):
// last `k`/`x` to bf16 round-to-nearest-even and, after a prefill (`dims.w`),
// angle reduced by `rem_euclid(2π)`; `fmod` is exact.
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

/// Pipelines of the M layers.
struct Kernels {
    bc_norm: ComputePipelineState,
    head: ComputePipelineState,
    state: ComputePipelineState,
    round: ComputePipelineState,
    angle: ComputePipelineState,
    head_rows: ComputePipelineState,
    /// (threadgroups along P, threads per group) for the pipeline in `state`, SIMD or exact.
    state_grid: (usize, usize),
    /// A separate angle pass makes the per-row head work independent.
    split: bool,
    tiled: Option<ComputePipelineState>,
    decode: Option<decode::Kernel>,
}

/// Dimensions of the fused projection `[in_proj ; in_proj_dyn]`.
#[derive(Clone, Copy, Debug)]
struct Layout {
    hidden: usize,
    heads: usize,
    p: usize,
    n: usize,
    rank: usize,
    angles: usize,
    /// Start of `in_proj_dyn` in the projection.
    dyn_off: usize,
    /// Number of columns after fusing the two input projections.
    stride: usize,
}

impl Layout {
    fn new(c: &OlalaConfig) -> Result<Self> {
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
                "olala Metal: Mamba P {p}, N {n}, R {rank}, angles {angles} not supported"
            )));
        }
        let dyn_off = c.in_proj_width();
        let stride = dyn_off + c.in_proj_dyn_width();
        if u32::try_from(stride.max(heads * p * n)).is_err() {
            return Err(InferError::Config(
                "olala Metal: dimensions out of u32 range".into(),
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
            stride,
        })
    }

    fn inner(self) -> usize {
        self.heads * self.p
    }

    fn dims(self, last: usize) -> [u32; 4] {
        [self.p as u32, self.n as u32, self.rank as u32, last as u32]
    }

    fn tiled_scan(self, fast: OlalaFast, rows: usize) -> bool {
        // Four 32-lane SIMD groups own two complete P rows each.
        fast.scan && rows > 1 && self.rank == 4 && self.n == 128 && self.p.is_multiple_of(8)
    }
}

/// Resident M layer: f32 weights and states.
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
    /// `[H, angles]`, accumulated without reduction.
    angle: Buffer,
    /// `[H, P, N]`.
    ssm: Buffer,
    /// `k` `[H, R, N]` and `x` `[H, P]`, indexed by position parity.
    k: [Buffer; 2],
    x: [Buffer; 2],
    pos: usize,
}

/// At a boundary after `pos` rows the previous token occupies slot
/// `(pos - 1) % 2`. At zero the kernel ignores this slot, even after reset.
fn factor_slot(pos: usize) -> usize {
    1 - pos % 2
}

/// Held until the last projection of a single mixer.
pub(super) struct Scratch {
    proj: ScratchLease,
    q: ScratchLease,
    bc: ScratchLease,
    coef: ScratchLease,
    /// `[rows, H, R, N]` keys for the chunk.
    k: ScratchLease,
    /// `[rows, H, P]` inputs for the chunk.
    x: ScratchLease,
    inner: ScratchLease,
    /// `[rows, H, angles]` cumulative angles for the fast per-row kernel.
    angles_t: ScratchLease,
}

/// Pipeline compiled for the general scan, and the optional SIMD override.
pub(super) fn scan_kernels(fast: OlalaFast, n: usize) -> (&'static str, bool) {
    if fast.reductions {
        ("olala_m_state_fast", n.is_multiple_of(32) && n <= 256)
    } else if fast.reorg && n.is_multiple_of(4) {
        ("olala_m_state_reorg", false)
    } else {
        ("olala_m_state", false)
    }
}

impl Kernels {
    /// B/C stay in f32 through bias and rotation. A single token writes
    /// directly to the next factor slot, a chunk to its `[rows, H, R, N]`
    /// keys and `[rows, H, P]` inputs.
    fn encode_heads(
        &self,
        encoder: &ComputeCommandEncoderRef,
        state: &MLayer,
        scratch: &Scratch,
        lay: Layout,
        steps: u32,
        [k_rows, x_rows]: [&Buffer; 2],
    ) -> Result<()> {
        let dims = lay.dims(lay.angles);
        let row_dims = [
            steps,
            lay.dyn_off as u32,
            lay.stride as u32,
            lay.heads as u32,
        ];
        let rotation = RowRotation::accumulated(
            encoder,
            steps as usize,
            [lay.heads, lay.n, lay.angles],
            &state.angle,
            self.split.then_some(&scratch.angles_t),
            |angle, staged| {
                encoder.set_compute_pipeline_state(&self.angle);
                bind(encoder, &[&scratch.proj, &state.dt_bias]);
                encoder.set_buffer(2, Some(angle), 0);
                encoder.set_buffer(3, Some(staged), 0);
                set_value(encoder, 4, &dims);
                set_value(encoder, 5, &row_dims);
            },
        )?;
        encoder.set_compute_pipeline_state(if self.split {
            &self.head_rows
        } else {
            &self.head
        });
        bind(
            encoder,
            &[
                &scratch.proj,
                &scratch.bc,
                &state.b_bias,
                &state.c_bias,
                &state.dt_bias,
            ],
        );
        encoder.set_buffer(6, Some(&scratch.coef), 0);
        encoder.set_buffer(7, Some(&scratch.q), 0);
        encoder.set_buffer(8, Some(k_rows), 0);
        encoder.set_buffer(9, Some(x_rows), 0);
        set_value(encoder, 10, &dims);
        set_value(encoder, 11, &row_dims);
        rotation.apply(encoder, 5);
        Ok(())
    }
}

/// Olala M layers on Metal, for the hybrid decode.
pub(crate) struct OlalaMambaMetal {
    executor: Arc<MetalExecutor>,
    kernels: Kernels,
    layout: Layout,
    eps: f32,
    /// One entry per model layer, `Some` for the M layers.
    layers: Vec<Option<MLayer>>,
    /// Maximum tokens per pass.
    rows: usize,
    fast_linear: Option<super::TiledPrecision>,
    /// Only session calls apply upstream boundary rounding.
    pub(super) mode: OlalaStateMode,
    #[cfg(test)]
    pub(super) fused_dispatches: usize,
    #[cfg(test)]
    pub(super) tiled_dispatches: usize,
}

fn check_tiled_pipeline(width: u64, max_threads: u64) -> Result<()> {
    if width != 32 || max_threads < 128 {
        return Err(InferError::Metal(format!(
            "Olala tiled scan requires SIMD width 32 and at least 128 threads per threadgroup, got {width} and {max_threads}"
        )));
    }
    Ok(())
}

fn tiled_pipeline(executor: &MetalExecutor) -> Result<ComputePipelineState> {
    let [pipeline] = pipelines(
        executor,
        include_str!("mamba_scan.metal"),
        ["olala_m_scan_tiled"],
    )?;
    check_tiled_pipeline(
        pipeline.thread_execution_width(),
        pipeline.max_total_threads_per_threadgroup(),
    )?;
    Ok(pipeline)
}

impl OlalaMambaMetal {
    /// Loads the M layers of `reference` onto the GPU, f32 weights
    /// (exact bf16 if `fast`, see [`super::weights`]), intermediates for
    /// passes of at most `rows` tokens.
    ///
    /// # Errors
    ///
    /// Returns a config, read or Metal compilation error.
    #[cfg(test)]
    pub(crate) fn new(reference: &OlalaReference, rows: usize, fast: OlalaFast) -> Result<Self> {
        Self::with_executor(Arc::new(MetalExecutor::new()?), reference, rows, fast)
    }

    pub(super) fn with_executor(
        executor: Arc<MetalExecutor>,
        reference: &OlalaReference,
        rows: usize,
        fast: OlalaFast,
    ) -> Result<Self> {
        let ckpt = reference.checkpoint();
        let c = &ckpt.config;
        let layout = Layout::new(c)?;
        let buffer = |len: usize| upload::<f32>(&executor, &vec![0.0; len]);
        let mut layers = Vec::with_capacity(c.layer_kinds.len());
        for (index, kind) in c.layer_kinds.iter().enumerate() {
            if *kind != OlalaLayerKind::Mamba {
                layers.push(None);
                continue;
            }
            let l = format!("model.layers.{index}.");
            let w = reference.mamba_weights(&format!("{l}mixer."))?;
            let mut fused = Vec::with_capacity(layout.stride * layout.hidden);
            fused.extend_from_slice(w.in_proj.data());
            fused.extend_from_slice(w.in_proj_dyn.data());
            let mixer = ckpt.matrix(&format!("{l}mixer_proj.weight"))?;
            let f = |v: &[f32]| upload(&executor, v);
            layers.push(Some(MLayer {
                proj: weights(
                    &executor,
                    layout.stride,
                    layout.hidden,
                    &fused,
                    fast.weights,
                    fused_affine(
                        ckpt,
                        &[
                            format!("{l}mixer.in_proj.weight"),
                            format!("{l}mixer.in_proj_dyn.weight"),
                        ],
                    )?
                    .as_ref(),
                )?,
                mixer_proj: weights(
                    &executor,
                    layout.hidden,
                    layout.inner(),
                    mixer.data(),
                    fast.weights,
                    ckpt.affine(&format!("{l}mixer_proj.weight"))?.as_deref(),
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
        Self::from_layers(executor, layout, c.norm_eps, rows, fast, layers)
    }

    fn from_layers(
        executor: Arc<MetalExecutor>,
        layout: Layout,
        eps: f32,
        rows: usize,
        fast: OlalaFast,
        layers: Vec<Option<MLayer>>,
    ) -> Result<Self> {
        let (state_name, simd) = scan_kernels(fast, layout.n);
        let [bc_norm, head, state, round, angle, head_rows, state_simd] = pipelines(
            &executor,
            SOURCE,
            [
                "olala_m_bc_norm",
                "olala_m_head",
                state_name,
                "olala_m_round",
                "olala_m_angle",
                "olala_m_head_rows",
                "olala_m_state_simd",
            ],
        )?;
        // Keep the tiled source out of exact and E compilation.
        let tiled = if layout.tiled_scan(fast, rows) {
            fast.optional_kernel(KernelLever::Scan, tiled_pipeline(&executor))?
        } else {
            None
        };
        // The general scan geometry depends only on the loaded head shape.
        // Tiled prefill can still override it for multi-row chunks.
        let (state, state_grid) = if simd {
            (state_simd, (layout.p.div_ceil(8), 256))
        } else {
            (state, (layout.p, layout.n))
        };
        let kernels = Kernels {
            bc_norm,
            head,
            state,
            round,
            angle,
            head_rows,
            state_grid,
            split: fast.reductions || fast.reorg,
            tiled,
            decode: if layout.fused_decode(fast) {
                fast.optional_kernel(
                    KernelLever::MambaDecode,
                    decode::Kernel::new(&executor, layout),
                )?
            } else {
                None
            },
        };
        Ok(Self {
            executor,
            kernels,
            layout,
            eps,
            layers,
            rows,
            #[cfg(test)]
            tiled_dispatches: 0,
            fast_linear: fast.linear,
            mode: OlalaStateMode::Exact,
            #[cfg(test)]
            fused_dispatches: 0,
        })
    }

    /// Rounds the state of all M layers like the upstream cache at the end of
    /// the call: last `k`/`x` to bf16, angle reduced mod 2π if `prefill`.
    pub(super) fn encode_round(&self, encoder: &ComputeCommandEncoderRef, prefill: bool) {
        // All M layers use the same layout. Fused decode rounds only its
        // outgoing factors. Even a one-row prefill tail still comes here.
        if self.mode == OlalaStateMode::Exact || (!prefill && self.kernels.decode.is_some()) {
            return;
        }
        let lay = self.layout;
        let k_len = lay.heads * lay.rank * lay.n;
        let a_len = lay.heads * lay.angles;
        let total = k_len.max(lay.inner()).max(a_len);
        encoder.set_compute_pipeline_state(&self.kernels.round);
        for state in self.layers.iter().flatten().filter(|s| s.pos > 0) {
            let last = factor_slot(state.pos);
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

    /// States to zero before a new sequence (SSM and angle).
    pub(super) fn reset_buffers(&self) -> impl Iterator<Item = &Buffer> {
        self.layers
            .iter()
            .flatten()
            .flat_map(|l| [&l.ssm, &l.angle])
    }

    /// Restarts from position 0 (after zeroing with [`Self::reset_buffers`]).
    pub(super) fn reset(&mut self) {
        self.layers.iter_mut().flatten().for_each(|l| l.pos = 0);
    }

    /// States of the M layers, bits per layer: SSM, angle, last `k` and `x`.
    #[cfg(test)]
    pub(super) fn snapshot(&self) -> Result<Vec<(String, Vec<u32>)>> {
        let lay = self.layout;
        let mut out = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let Some(l) = layer else { continue };
            let last = factor_slot(l.pos);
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
                out.push((format!("layer {index} {what}"), bits));
            }
        }
        Ok(out)
    }

    /// True if `layer` is a loaded M layer.
    #[cfg(test)]
    pub(crate) fn is_mamba(&self, layer: usize) -> bool {
        matches!(self.layers.get(layer), Some(Some(_)))
    }

    pub(super) fn scratch_widths(&self) -> [usize; 2] {
        let l = self.layout;
        [l.stride, l.heads * l.rank * l.n]
    }

    pub(super) fn scratch(&self, pool: &mut ScratchPool) -> Result<Scratch> {
        let lay = self.layout;
        let mut private = |label, rows, width| {
            pool.lease::<f32>(
                self.executor.device(),
                label,
                MTLResourceOptions::StorageModePrivate,
                [rows, width],
            )
        };
        let [stride, k_len] = self.scratch_widths();
        Ok(Scratch {
            proj: private("mixer.proj", self.rows, stride)?,
            q: private("mixer.q", self.rows, k_len)?,
            bc: private("m.bc", self.rows, 2 * lay.rank * lay.n)?,
            coef: private("m.coef", self.rows, 3 * lay.heads)?,
            k: private("m.k", self.rows, k_len)?,
            x: private("m.x", self.rows, lay.inner())?,
            inner: private("m.inner", self.rows, lay.inner())?,
            // The scratch pool rejects empty leases; one word stands in when there are no angles.
            angles_t: private("m.angles", self.rows, (lay.heads * lay.angles).max(1))?,
        })
    }

    /// Mixer of M layer `layer` on `x` `[T, hidden]` (prefill played token by
    /// token) → `[T, hidden]` after `mixer_proj`.
    ///
    /// # Errors
    ///
    /// Returns an error if `layer` is not an M layer, on a shape mismatch or a
    /// Metal failure.
    #[cfg(test)]
    pub(crate) fn mixer(&mut self, layer: usize, x: &Tensor) -> Result<Tensor> {
        let scratch = self.scratch(&mut ScratchPool::default())?;
        super::mixer_rows(
            &self.executor.clone(),
            self.layout.hidden,
            x,
            |e, input, y| self.encode(e, layer, [input, y], &scratch, Pass::Decode, None),
        )
    }

    /// Encodes the mixer of M layer `layer` over `rows` tokens, `x`
    /// `[rows, hidden]` → `y` `[rows, hidden]`, and advances the state by as
    /// much: projections in one matmul, sequential token recurrence in one
    /// dispatch (same f32 order as one-token decode).
    ///
    /// # Errors
    ///
    /// Returns an error if `layer` is not an M layer, if `rows` exceeds the
    /// capacity, or on an encoding failure. On `Err` the caller must drop the
    /// command buffer. Later steps can fail after encoding state updates
    /// but before advancing `pos`.
    #[cfg_attr(not(test), allow(clippy::needless_lifetimes))]
    pub(super) fn encode<'a>(
        &mut self,
        encoder: &'a ComputeCommandEncoderRef,
        layer: usize,
        [x_buf, y]: [&Buffer; 2],
        scratch: &Scratch,
        pass: Pass,
        #[cfg(test)] mut stages: Option<&mut EncoderStageHook<'a, '_>>,
    ) -> Result<()> {
        let rows = pass.rows();
        let lay = self.layout;
        let linear = Projections::new(&self.executor, rows, self.rows, self.fast_linear)?;
        let kernels = &self.kernels;
        let state = self
            .layers
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or_else(|| InferError::Config(format!("olala Metal: layer {layer} is not M")))?;
        // Validate the scan buffers before head preparation encodes the angle update.
        let scan = StatefulScan::new(rows, [lay.heads, lay.p, lay.n], &state.ssm, &scratch.inner)?;
        let plan = crate::runtime_flags::shared_ops()
            .scan
            .then(|| {
                crate::metal_backend::ops::scan::MimoScan::new(
                    state.pos,
                    scan.steps,
                    [lay.heads, lay.p, lay.n, lay.rank, lay.stride],
                )
            })
            .transpose()?;
        let end = plan
            .as_ref()
            .map_or_else(|| state.pos + rows, |plan| plan.end);
        linear.encode(encoder, x_buf, lay.hidden, &state.proj, &scratch.proj)?;
        let encoder = if let Some(decode) = kernels.decode.as_ref().filter(|_| pass == Pass::Decode)
        {
            #[cfg(test)]
            let encoder = at_encoder_stage(encoder, &mut stages, "M.1 fused decode")?;
            #[cfg(test)]
            crate::metal_backend::trace_dispatch_path("scan.fused", rows, lay.n, lay.p);
            decode.encode(encoder, state, &scratch.proj, &scan, self.eps, self.mode);
            #[cfg(test)]
            {
                self.fused_dispatches += 1;
            }
            encoder
        } else {
            let (prev, last) = match &plan {
                Some(plan) => (plan.previous, plan.last),
                None => (factor_slot(state.pos), factor_slot(end)),
            };
            // One token writes `k`/`x` directly into the state. A chunk goes through
            // the scratch, with the last row copied after the recurrence.
            let (k_rows, x_rows): (&Buffer, &Buffer) = if rows == 1 {
                (&state.k[last], &state.x[last])
            } else {
                (&scratch.k, &scratch.x)
            };
            #[cfg(test)]
            let encoder = at_encoder_stage(encoder, &mut stages, "M.1 prep")?;
            let shape = [rows, lay.stride, lay.n];
            let buffers: [&metal::BufferRef; 4] =
                [&scratch.proj, &state.b_norm, &state.c_norm, &scratch.bc];
            if crate::runtime_flags::shared_ops().norm {
                crate::metal_backend::ops::norm::ProjectionNorm::Factors {
                    rank: lay.rank,
                    offset: lay.dyn_off,
                }
                .encode(encoder, &kernels.bc_norm, shape, buffers, self.eps)?;
            } else {
                RowRmsNorm::Paired {
                    rank: lay.rank,
                    offset: lay.dyn_off,
                }
                .encode(encoder, &kernels.bc_norm, shape, buffers, self.eps)?;
            }
            #[cfg(test)]
            crate::metal_backend::ops::shadow::save(
                &self.executor,
                encoder,
                &[("M.norm", &scratch.bc, rows * 2 * lay.rank * lay.n)],
            )?;
            kernels.encode_heads(encoder, state, scratch, lay, scan.steps, [k_rows, x_rows])?;
            #[cfg(test)]
            let mut encoder = at_encoder_stage(encoder, &mut stages, "M.2 scan")?;
            let tiled = kernels.tiled.as_ref().filter(|_| rows > 1);
            let (pipeline, groups, threads) = if let Some(pipeline) = tiled {
                #[cfg(test)]
                {
                    self.tiled_dispatches += 1;
                }
                (pipeline, lay.p / 8, 128)
            } else {
                let (groups, threads) = kernels.state_grid;
                (&kernels.state, groups, threads)
            };
            #[cfg(test)]
            crate::metal_backend::trace_dispatch_path(
                if tiled.is_some() {
                    "scan.tiled"
                } else if kernels.split {
                    "scan.split"
                } else {
                    "scan.ordered"
                },
                rows,
                lay.n,
                lay.p,
            );
            let inputs: [&Buffer; 11] = [
                &scratch.proj,
                &scratch.coef,
                &scratch.q,
                k_rows,
                x_rows,
                &state.k[prev],
                &state.x[prev],
                &state.mimo_x,
                &state.mimo_z,
                &state.mimo_out,
                &state.d,
            ];
            if let Some(plan) = plan {
                plan.encode(
                    &scan,
                    encoder,
                    pipeline,
                    [groups, threads],
                    inputs.map(|b| b.as_ref()),
                )?;
            } else {
                encoder.set_compute_pipeline_state(pipeline);
                bind(encoder, &inputs);
                scan.bind_in_place(encoder, [11, 11], 12);
                set_value(encoder, 13, &lay.dims(usize::from(state.pos > 0)));
                set_value(
                    encoder,
                    14,
                    &[scan.steps, lay.stride as u32, lay.heads as u32, 0],
                );
                dispatch(encoder, (groups, lay.heads), threads);
            }
            if rows > 1 {
                #[cfg(test)]
                {
                    encoder = at_encoder_stage(encoder, &mut stages, "M.3 state copy")?;
                }
                for (src, dst, width) in [
                    (k_rows, &state.k[last], lay.heads * lay.rank * lay.n),
                    (x_rows, &state.x[last], lay.inner()),
                ] {
                    copy_last_row(&self.executor, encoder, src, dst, [rows, width])?;
                }
                post_dispatch_barrier(encoder);
            }
            encoder
        };
        #[cfg(test)]
        crate::metal_backend::ops::shadow::save(
            &self.executor,
            encoder,
            &[
                ("M.scan", &scratch.inner, rows * lay.inner()),
                ("M.state", &state.ssm, lay.heads * lay.p * lay.n),
                (
                    "M.k",
                    &state.k[factor_slot(end)],
                    lay.heads * lay.rank * lay.n,
                ),
                ("M.x", &state.x[factor_slot(end)], lay.inner()),
            ],
        )?;
        #[cfg(test)]
        let encoder = at_encoder_stage(encoder, &mut stages, "M.4 out_proj")?;
        linear.encode(encoder, &scratch.inner, lay.inner(), &state.mixer_proj, y)?;
        state.pos = end;
        Ok(())
    }
}

#[cfg(test)]
mod row_norm_tests {
    use super::*;
    use crate::metal_backend::read_u32_buffer;
    use crate::quantization::{bf16_bits, bf16_round};
    use crate::qwen4_exp::math::rms_norm_1p;

    // Two rows of [Q0, Q1, B, C, padding]. Powers of two make the inverse
    // RMS exact. The two gains land on opposite ties before scaling.
    const INPUT: [f32; 18] = [
        1., -1., 2., 2., -2., 2., 4., -4., 77., -2., 2., 4., -4., 4., -4., -1., -1., 88.,
    ];
    const GAIN: [f32; 2] = [1. / 256., 3. / 256.];
    const C_GAIN: [f32; 2] = [0.5, -0.25];
    const HEAD_SCALE: [f32; 2] = [1., 1.5];
    const ROW_SCALE: [f32; 2] = [1., 0.75];
    const Q: [u16; 8] = [
        0x3f80, 0xbf82, 0x3fc1, 0x3fc2, 0xbf41, 0x3f42, 0x3f91, 0xbf92,
    ];
    const BC: [f32; 8] = [
        -257. / 256.,
        259. / 256.,
        1.5,
        -0.75,
        257. / 256.,
        -259. / 256.,
        -1.5,
        -0.75,
    ];

    #[test]
    fn olala_row_norm_rounding_golden() {
        let mut q = Vec::new();
        let mut bc = Vec::new();
        for (row, scale) in INPUT.chunks_exact(9).zip(ROW_SCALE) {
            for (head, h) in row[..4].chunks_exact(2).zip(HEAD_SCALE) {
                let norm = rms_norm_1p(head, 2, 2, &GAIN, 0.);
                q.extend(norm.iter().map(|x| bf16_bits(x * (h * scale))));
            }
            bc.extend(rms_norm_1p(&row[4..6], 2, 2, &GAIN, 0.));
            bc.extend(rms_norm_1p(&row[6..8], 2, 2, &C_GAIN, 0.));
        }
        assert_eq!(q, Q);
        assert_eq!(bc, BC);
        assert_ne!(bf16_bits(bf16_round(BC[4]) * HEAD_SCALE[1]), Q[2]);
    }

    #[test]
    #[ignore = "Metal GPU, synthetic rows"]
    fn olala_row_norm_output_bits_synthetic() -> Result<()> {
        let executor = MetalExecutor::new()?;
        let queue = executor.device().new_command_queue();
        let [q] = pipelines(&executor, super::super::SOURCE, ["olala_q_prep"])?;
        let [bc] = pipelines(&executor, SOURCE, ["olala_m_bc_norm"])?;
        let input = upload(&executor, &INPUT);
        let gain = upload(&executor, &GAIN);
        let scaled = RowRmsNorm::ScaledBf16 {
            heads: 2,
            row_scale: &ROW_SCALE,
        };
        let paired = RowRmsNorm::Paired { rank: 1, offset: 4 };
        let rounded = Q.map(|b| f32::from_bits(u32::from(b) << 16));
        for (op, pipeline, aux, expected) in
            [(scaled, q, HEAD_SCALE, rounded), (paired, bc, C_GAIN, BC)]
        {
            let aux = upload(&executor, &aux);
            let out = upload::<f32>(&executor, &[42.; 9]);
            let cb = queue.new_command_buffer();
            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
            op.encode(
                guard.encoder(),
                &pipeline,
                [2, 9, 2],
                [&input, &gain, &aux, &out],
                0.,
            )?;
            guard.end();
            commit_and_wait(cb)?;
            let got = read_u32_buffer(&out, 9)?;
            assert_eq!(got[..8], expected.map(f32::to_bits));
            assert_eq!(got[8], 42_f32.to_bits());
        }
        Ok(())
    }
}
