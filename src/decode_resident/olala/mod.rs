//! Metal decode and prefill of the Olala V layers (differential TPA attention).
//!
//! One pass of `T` tokens (1 in decode) per layer: a fused projection
//! (`c_q`, `W_A`/`W_B` of K and V, `shift_proj`, `lambda_proj`, `gate_proj`),
//! norms and token shift, causal softcap attention over a bf16 KV ring of
//! `W + T_max` rows (sliding window `[pos − W, pos]`, no length
//! bound; the K/V of a pass is written before the attention), differential
//! combination and gate, then `mixer_proj`. Each kernel transcribes the f32
//! operation order of the CPU reference (`src/olala_ref/attention.rs`):
//! sequential sums, split FMA contraction, bf16 roundings of `q`/`k`/`v`
//! and of the attention output at the same places.
//!
//! These exact kernels remain the oracle (`SARAGOSSA_OLALA_EXACT=1`). The default
//! ([`OlalaFast::DEFAULT`]) takes the dense bf16 weights through the bf16 qmv and
//! reorganizations, bit-identical to the exact path; online-softmax attention and
//! tree sums stay off by default (v3 tolerances not met,
//! see `corpus_tests.rs`), available through `SARAGOSSA_OLALA_FAST`. The
//! approximate NAX prefill projections (`SARAGOSSA_OLALA_FAST_LINEAR=1`)
//! remain opt-in pending evaluation against the Olala v4 criterion.
//!
//! The M layers (Mamba-3 MIMO) go through [`mamba::OlalaMambaMetal`], the
//! geodesics and the MoE through [`moe::OlalaMoeMetal`];
//! [`block::OlalaBlocksMetal`] chains mixer and block tail on the GPU without
//! intermediate readback; [`session::OlalaSession`] adds embeddings,
//! lm_head and sampling to it in the same command buffer.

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

/// Fast-kernel levers, each with its exact oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OlalaFast {
    /// Store lossless bf16 weights or the checkpoint's affine buffers.
    pub(crate) weights: bool,
    /// Allow the shared NAX selector to round prefill activations to bf16.
    pub(crate) linear: bool,
    /// Softcap attention with online softmax.
    pub(crate) attention: bool,
    /// Tree or per-simdgroup sums: geodesics, router, experts,
    /// MIMO output; experts grouped by expert in prefill.
    pub(crate) reductions: bool,
    /// Reorganizations bit-identical to the exact kernels: router logits
    /// spread over several threadgroups (sequential sum) and
    /// top-k by `simd_max`, single-row expert output with one thread per
    /// `(t, j, c)`, grouped prefill except for bf16 chunks averaging
    /// fewer than eight routed slots per expert,
    /// Mamba preparation in two dispatches, operands of the sequential sums
    /// of the geodesics and of the attention softmax first copied to
    /// threadgroup memory, Mamba `s·q_r` and geodesics read as float4, attention
    /// maximum and `exp` in parallel.
    pub(crate) reorg: bool,
}

impl OlalaFast {
    /// All levers.
    #[cfg(test)]
    pub(crate) const ALL: Self = Self {
        weights: true,
        linear: true,
        attention: true,
        reductions: true,
        reorg: true,
    };
    /// Default levers: the fastest configuration that meets the
    /// v3 tolerances of the corpus (`corpus_tests.rs`): bf16 weights through the
    /// bf16 qmv and reorganizations, both bit-identical to the exact
    /// kernels; online attention and tree sums fail v3 and stay
    /// off by default (`SARAGOSSA_OLALA_FAST`).
    pub(crate) const DEFAULT: Self = Self {
        weights: true,
        linear: false,
        attention: false,
        reductions: false,
        reorg: true,
    };
    /// Exact kernels, oracle.
    pub(crate) const EXACT: Self = Self {
        weights: false,
        linear: false,
        attention: false,
        reductions: false,
        reorg: false,
    };

    /// Isolate the prefill projection change against the shipping default.
    #[cfg(test)]
    const DEFAULT_LINEAR: Self = Self {
        linear: true,
        ..Self::DEFAULT
    };

    /// `SARAGOSSA_OLALA_EXACT=1` overrides both the forced list and the
    /// independent `SARAGOSSA_OLALA_FAST_LINEAR` opt-in.
    pub(crate) fn from_flags() -> Self {
        Self::resolve(
            crate::runtime_flags::olala_exact_kernels(),
            crate::runtime_flags::olala_fast_levers(),
            crate::runtime_flags::olala_fast_linear(),
        )
    }

    fn resolve(exact: bool, levers: Option<&str>, linear: bool) -> Self {
        if exact {
            return Self::EXACT;
        }
        let Some(list) = levers else {
            return Self {
                linear,
                ..Self::DEFAULT
            };
        };
        let has = |name: &str| list.split(',').any(|part| part.trim() == name);
        Self {
            weights: has("weights"),
            linear: linear || has("linear"),
            attention: has("attention"),
            reductions: has("reductions"),
            reorg: has("reorg"),
        }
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
#[cfg(test)]
use crate::metal_backend::{at_encoder_stage, EncoderStageHook};
use crate::metal_backend::{
    commit_and_wait, post_dispatch_barrier, read_f32_buffer, EncoderEndGuard, LinearNaxInput,
    MetalExecutor, MetalLinearWeightBuffers,
};
use crate::olala_ref::OlalaReference;
use crate::qwen_loader::olala::{OlalaAffine, OlalaCheckpoint, OlalaConfig, OlalaLayerKind};
use crate::{InferError, Result, Tensor};

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Round to nearest even to bf16 (`bf16_round` of the reference).
static inline float bf16r(float v) {
    uint b = as_type<uint>(v);
    b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    return as_type<float>(b);
}

// q: one threadgroup of `d` threads per (head, row `t`). RMS norm with gain
// `1 + w` (sequential sum), scale `scaler[h]·ln(min(pos_t+1, W))`
// (`log_pos[t]`, computed on CPU), bf16 rounding.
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

// Raw `(A·B)/R` of the KV head `j` (K or V depending on the offsets) of a row.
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

// K (tg.y even) and V (tg.y odd) of a KV head `tg.x` at row
// `t = tg.y / 2`, `d` threads: `(A·B)/R`, token shift `α·raw_{t-1} +
// (1-α)·raw_t` (absent at position 0; the previous raw is recomputed
// from row `t - 1`, or read from `prev` for `t = 0`), RMS norm `1 + w`
// of K, bf16 rounding written to row `(slot0 + t) % ring` of the KV ring.
// The raw of the last row goes to `prev` for a single token, otherwise to
// `last` (copied to `prev` after the dispatch: `prev` is still being read).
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
    // dims.w: the first row has a previous token.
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

// Causal softcap attention, 256 threads per (q head, row `t0 + tg.y`):
// the row at position `p = pos0 + t` sees positions `first..=p`, `first
// = max(p − W, 0)` (row `pos % cap` of the ring). Scores with sequential
// product, `cap·tanh(s·scale/cap)`, sequential softmax (thread 0), output
// `Σ (e/Σe)·v` in position order, like the reference; each row
// redoes exactly the decode computation of one token.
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
    // ring: (pos0, W, cap, width of a score row); t0 = dims.w.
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

// Exact reorganization of `olala_attention_softcap_bf16`, same buffers:
// `q` copied to threadgroup memory, maximum reduced in parallel (the
// maximum does not depend on the order), `exp` in parallel, sequential sum
// by thread 0 over blocks of 1024 copied to threadgroup memory, weights
// `e/Σe` computed once in parallel, then the same sum `Σ (e/Σe)·v`
// in position order by blocks. Each value is that of the kernel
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

// Differential combination per group (`signal − σ(λ)·noise`, attention
// outputs rounded to bf16) then gate `silu(g + bias)`, `rows.x` rows.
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
    // rows: (rows, width of `proj`, width of `ctx`).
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

// Fast softcap attention (online softmax), fast mode: one threadgroup
// of `heads / kv` simdgroups per (KV head `tg.x`, row `t0 + tg.y`, slice
// `tg.z` of the visible positions). Each simdgroup carries one q head of the group
// (K/V re-read from the cache by the other heads) and walks the positions
// in blocks of 32: lane `l` computes the whole q·k product of position
// `block + l` (q in threadgroup memory), softcap, `exp` and maximum once
// per position, then each lane accumulates its channels `l + 32·i` of
// `Σ p·v` (weights broadcast by `simd_shuffle`). A single slice writes the
// normalized output; several (decode) write `(m, l, acc)` to
// `partial`, merged by `olala_attention_merge`. `d % 4 == 0`,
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
    // dims: (q heads, KV heads, d, slices); ring: (pos0, W, cap, t0).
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

// Merge of the slices of `olala_attention_fast`: `d` threads per (head, row).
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

/// Maximum position slices of the fast attention of a single token.
const MAX_SPLITS: usize = 64;

/// Maximum tokens per pass: `ln(min(pos + 1, W))` of each row goes through
/// `set_bytes` (4 KiB).
pub(crate) const MAX_ROWS: usize = 1024;

/// f32 attention scores of a pass: at least one `[heads, ring]` row,
/// otherwise a fixed budget split into row sub-passes.
const SCORES_BUDGET: usize = 16 << 20;

fn scores_len(heads: usize, ring: usize, rows: usize) -> usize {
    (heads * ring).max(SCORES_BUDGET.min(rows * heads * ring))
}

/// Pipelines of the V layers.
struct Kernels {
    q_prep: ComputePipelineState,
    kv_prep: ComputePipelineState,
    attention: ComputePipelineState,
    diff_gate: ComputePipelineState,
    attention_fast: ComputePipelineState,
    attention_reorg: ComputePipelineState,
    attention_merge: ComputePipelineState,
}

/// Dimensions and offsets of the fused projection `[rows, hidden]`:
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
    /// Width of a projection row (`rows`; no padding
    /// since the NAX GEMM was removed).
    stride: usize,
}

impl Layout {
    fn new(c: &OlalaConfig) -> Result<Self> {
        let (heads, kv, rank, d) = (c.heads, c.noise_heads(), c.tpa_rank, c.head_dim);
        if kv == 0 || heads % kv != 0 || heads / kv < 2 || d == 0 || d > 256 || rank == 0 {
            return Err(InferError::Config(format!(
                "olala Metal: heads {heads}/{kv}, head_dim {d}, rank {rank} unsupported"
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
                "olala Metal: dimensions exceed u32".into(),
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

/// Resident V layer: weights, bf16 KV ring and raw K/V of the last token.
struct VLayer {
    proj: MetalLinearWeightBuffers,
    mixer_proj: MetalLinearWeightBuffers,
    q_norm: Buffer,
    k_norm: Buffer,
    scaler: Buffer,
    /// `[W + 1, kv·d]` bf16: position `p` occupies row `p % (W + 1)`.
    keys: Buffer,
    values: Buffer,
    /// `[2, kv·d]` f32: raw K then V (before shift) of the last token.
    prev: Buffer,
    /// Absolute position of the next token.
    pos: usize,
}

/// Intermediates shared by the layers.
struct Scratch {
    proj: Buffer,
    q: Buffer,
    scores: Buffer,
    ctx: Buffer,
    gated: Buffer,
    /// `[2, kv·d]`: raw K/V of the last token of a chunk, before copy
    /// to `VLayer::prev`.
    last: Buffer,
    /// `[heads, MAX_SPLITS, d + 2]`: `(m, l, acc)` slices of the fast
    /// attention of a single token.
    partial: Buffer,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-by-layer path of the tests")
    )]
    y: Buffer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttentionKernel {
    SoftcapBf16,
    SoftcapReorg,
    Online,
}

fn attention_kernel(fast: OlalaFast, d: usize, group: usize) -> AttentionKernel {
    if fast.attention && d.is_multiple_of(4) && group <= 32 && group * d <= 4096 {
        AttentionKernel::Online
    } else if fast.reorg && d <= 256 {
        AttentionKernel::SoftcapReorg
    } else {
        AttentionKernel::SoftcapBf16
    }
}

/// Olala V layers on Metal, for hybrid decode.
pub(crate) struct OlalaAttnMetal {
    executor: MetalExecutor,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-by-layer path of the tests")
    )]
    queue: CommandQueue,
    kernels: Kernels,
    layout: Layout,
    window: usize,
    /// Rows of the KV ring: `W + rows` (a chunk of `rows` tokens writes
    /// its K/V before the attention without overwriting a still-visible position).
    ring: usize,
    /// Maximum tokens per pass.
    rows: usize,
    eps: f32,
    gate_bias: f32,
    softmax_scale: f32,
    softcap: f32,
    attention: AttentionKernel,
    fast_linear: bool,
    /// One entry per model layer, `Some` for the V layers.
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
            "olala Metal: weights [{rows}, {cols}] of {} values",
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

/// Weights `[rows, cols]` of a matmul, rows padded with zeros up to
/// `stride`: bf16 in fast mode if every value is exactly bf16 (lossless
/// read, bf16 qmv of [`linear`]), f32 otherwise.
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
            "olala Metal: weights [{rows}, {cols}] of {} values",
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

/// Olala's exact bf16 fallback must use the same QMV arithmetic as decode.
/// The generic resident bf16 fallback can itself select an approximate GEMM.
fn linear(
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    x: &Buffer,
    [rows, in_dim]: [usize; 2],
    weight: &MetalLinearWeightBuffers,
    out: &Buffer,
    fast_capacity: Option<usize>,
) -> Result<()> {
    if let Some(capacity) = fast_capacity.filter(|_| rows > 1) {
        // Each Olala executor lives across prompts. Key its lazy scratch by
        // session capacity even when the first prefill is a short chunk.
        let mut input = LinearNaxInput::with_row_capacity(x, rows, in_dim, capacity);
        // The shared selector masks dense M/N tails and declines unsupported
        // affine tiles without encoding a conversion or changing the stride.
        if executor.encode_linear_by_quant_shape_prepared(encoder, &mut input, weight, out, true)? {
            post_dispatch_barrier(encoder);
            return Ok(());
        }
        executor.validate_linear_fallback_buffers(x, rows, in_dim, weight, out)?;
    }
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

/// Binds `buffers` to indices 0, 1, 2… of `encoder`.
fn bind(encoder: &ComputeCommandEncoderRef, buffers: &[&Buffer]) {
    for (index, buffer) in buffers.iter().enumerate() {
        encoder.set_buffer(index as u64, Some(buffer), 0);
    }
}

/// Pipelines `names` of `source`, in name order.
fn pipelines<const N: usize>(
    executor: &MetalExecutor,
    source: &str,
    names: [&str; N],
) -> Result<[ComputePipelineState; N]> {
    compile_kernels(executor.device(), source, &names, false)?
        .try_into()
        .map_err(|_| InferError::Metal("incomplete olala pipelines".into()))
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
    /// Loads the V layers of `reference` onto the GPU for passes of at most
    /// `rows` tokens (1 to [`MAX_ROWS`]), KV ring of `W + rows` rows.
    ///
    /// f32 weights (exact, the fixture mixes f32 and bf16); if `fast`, bf16
    /// when they are exactly bf16 and online-softmax attention.
    ///
    /// # Errors
    ///
    /// Returns a config, read or Metal compilation error.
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
            attention: attention_kernel(fast, layout.d, layout.group()),
            fast_linear: fast.linear,
            layers,
            scratch,
        })
    }

    /// Mixer of V layer `layer` on `x` `[T, hidden]` (prefill played
    /// token by token) → `[T, hidden]` after `mixer_proj`.
    ///
    /// # Errors
    ///
    /// Returns an error if `layer` is not a V layer, on shape or
    /// Metal failure.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-by-layer path of the tests")
    )]
    pub(crate) fn mixer(&mut self, layer: usize, x: &Tensor) -> Result<Tensor> {
        let (tokens, width) = x.as_matrix()?;
        if width != self.layout.hidden {
            return Err(InferError::Shape(format!("olala Metal: width {width}")));
        }
        let mut out = Vec::with_capacity(tokens * width);
        for row in x.data().chunks_exact(width) {
            out.extend(self.step(layer, row)?);
        }
        Tensor::from_vec(vec![tokens, width], out)
    }

    /// Restarts from position 0: the ring is rewritten before being read and the
    /// token shift is absent at position 0.
    pub(super) fn reset(&mut self) {
        self.layers.iter_mut().flatten().for_each(|l| l.pos = 0);
    }

    /// States of the V layers, bits per layer: raw K/V of the last token then
    /// K and V rows of the still-visible positions `[pos − W, pos)`, in
    /// position order (independent of the ring size).
    #[cfg(test)]
    pub(super) fn snapshot(&self) -> Result<Vec<(String, Vec<u32>)>> {
        let width = self.layout.kv * self.layout.d;
        let mut out = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let Some(l) = layer else { continue };
            let prev = read_f32_buffer(&l.prev, 2 * width)?;
            out.push((
                format!("layer {index} prev"),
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
                out.push((format!("layer {index} {what}"), rows.collect()));
            }
        }
        Ok(out)
    }

    /// True if `layer` is a loaded V layer.
    pub(crate) fn is_attention(&self, layer: usize) -> bool {
        matches!(self.layers.get(layer), Some(Some(_)))
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-by-layer path of the tests")
    )]
    fn step(&mut self, layer: usize, x: &[f32]) -> Result<Vec<f32>> {
        // ponytail: one input buffer per step; the full block goes through
        // `OlalaBlocksMetal` without readback.
        let x_buf = f32_buffer(&self.executor, x);
        let command_buffer = self.queue.new_command_buffer().to_owned();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        let y = self.scratch.y.clone();
        self.encode(
            encoder,
            layer,
            &x_buf,
            &y,
            1,
            #[cfg(test)]
            None,
        )?;
        guard.end();
        commit_and_wait(&command_buffer)?;
        read_f32_buffer(&y, self.layout.hidden)
    }

    /// Encodes the mixer of V layer `layer` on `rows` tokens, `x`
    /// `[rows, hidden]` → `y` `[rows, hidden]`, and advances the position by that much.
    /// Each row redoes the decode computation of one token in the same
    /// f32 order: the K/V of the chunk is written to the ring before the attention.
    ///
    /// # Errors
    ///
    /// Returns an error if `layer` is not a V layer, if `rows` exceeds
    /// the capacity, on a position outside u32 or on encoding.
    #[cfg_attr(not(test), allow(clippy::needless_lifetimes))]
    pub(super) fn encode<'a>(
        &mut self,
        encoder: &'a ComputeCommandEncoderRef,
        layer: usize,
        x_buf: &Buffer,
        y: &Buffer,
        rows: usize,
        #[cfg(test)] mut stages: Option<&mut EncoderStageHook<'a, '_>>,
    ) -> Result<()> {
        let lay = self.layout;
        let (window, ring) = (self.window, self.ring);
        if rows == 0 || rows > self.rows {
            return Err(InferError::Shape(format!(
                "olala Metal: {rows} rows for a capacity of {}",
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
            .ok_or_else(|| {
                InferError::Config(format!("olala Metal: layer {layer} is not a V layer"))
            })?;
        let pos = state.pos;
        let pos_u32 = u32::try_from(pos + rows)
            .map(|end| end - rows as u32)
            .map_err(|_| InferError::Config("olala Metal: position exceeds u32".into()))?;
        let log_pos: Vec<f32> = (pos..pos + rows)
            .map(|p| ((p + 1).min(window) as f32).ln())
            .collect();
        linear(
            executor,
            encoder,
            x_buf,
            [rows, lay.hidden],
            &state.proj,
            &scratch.proj,
            self.fast_linear.then_some(self.rows),
        )?;
        #[cfg(test)]
        let encoder = at_encoder_stage(encoder, &mut stages, "V.1 prep")?;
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
        #[cfg(test)]
        let encoder = at_encoder_stage(encoder, &mut stages, "V.2 attention")?;
        if self.attention == AttentionKernel::Online {
            // A single token splits its visible positions into slices of at least
            // 64; a chunk has enough rows to fill the GPU.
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
            encoder.set_compute_pipeline_state(
                if self.attention == AttentionKernel::SoftcapReorg {
                    &kernels.attention_reorg
                } else {
                    &kernels.attention
                },
            );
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
            // Row sub-passes: the `[heads, width]` score row of
            // each token fits in the budget, width = visible positions
            // of the last token of the sub-pass.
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
        #[cfg(test)]
        let encoder = at_encoder_stage(encoder, &mut stages, "V.3 diff_gate")?;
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
        #[cfg(test)]
        let encoder = at_encoder_stage(encoder, &mut stages, "V.4 out_proj")?;
        linear(
            executor,
            encoder,
            &scratch.gated,
            [rows, lay.gated()],
            &state.mixer_proj,
            y,
            self.fast_linear.then_some(self.rows),
        )?;
        state.pos += rows;
        Ok(())
    }
}

#[test]
fn olala_linear_lever_is_opt_in() {
    use OlalaFast as Fast;
    let all = Some("weights, attention, reductions, reorg, linear");
    let default = Fast::resolve(false, None, false);
    assert_eq!(default, Fast::DEFAULT);
    assert!(!default.linear);
    assert_eq!(Fast::resolve(false, None, true), Fast::DEFAULT_LINEAR);
    assert_eq!(Fast::resolve(false, Some(""), false), Fast::EXACT);
    assert_eq!(
        Fast::resolve(false, Some("weights,reorg"), true),
        Fast::DEFAULT_LINEAR
    );
    assert_eq!(Fast::resolve(false, all, false), Fast::ALL);
    assert_eq!(Fast::resolve(true, all, true), Fast::EXACT);
    assert_eq!(
        Fast::resolve(false, Some("weights"), false),
        Fast {
            weights: true,
            ..Fast::EXACT
        }
    );
}

#[test]
fn olala_mixer_kernel_routing_golden() {
    use AttentionKernel::{Online, SoftcapBf16, SoftcapReorg};
    // Olala's Mamba state width and differential attention head geometry.
    for (mode, scan, attention) in [
        (OlalaFast::EXACT, ("olala_m_state", false), SoftcapBf16),
        (
            OlalaFast::DEFAULT,
            ("olala_m_state_reorg", false),
            SoftcapReorg,
        ),
        (OlalaFast::ALL, ("olala_m_state_fast", true), Online),
    ] {
        assert_eq!(mamba::scan_kernels(mode, 128), scan);
        assert_eq!(attention_kernel(mode, 128, 4), attention);
    }
    // The mini fixture uses a non-SIMD scan. Unsupported shapes fall back.
    assert_eq!(
        mamba::scan_kernels(OlalaFast::ALL, 16),
        ("olala_m_state_fast", false)
    );
    assert_eq!(
        mamba::scan_kernels(OlalaFast::DEFAULT, 6),
        ("olala_m_state", false)
    );
    assert_eq!(attention_kernel(OlalaFast::ALL, 256, 32), SoftcapReorg);
}
