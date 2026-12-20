//! Metal decode and prefill of the Olala V layers (differential TPA attention).
//!
//! One pass of `T` tokens (1 in decode) per layer: a fused projection
//! (`c_q`, `W_A`/`W_B` of K and V, `shift_proj`, `lambda_proj`, `gate_proj`),
//! norms and token shift, causal softcap attention over a bf16 KV ring of
//! `W + T_max` rows (sliding window `[pos − W, pos]`, no length
//! bound; the K/V of a pass is written before the attention), differential
//! combination and gate, then `mixer_proj`. The exact kernels follow the f32
//! operation order of the CPU reference (`src/olala_ref/attention.rs`):
//! sequential sums, split FMA contraction, bf16 roundings of `q`/`k`/`v`
//! and of the attention output at the same places.
//!
//! The bf16 session defaults to [Xp](OlalaFast::XP). It uses split
//! bf16 NAX projections and grouped experts, online decode attention, precise
//! tiled attention and a tiled rank-4 Mamba scan. The compensated geodesics
//! and router and the SIMD expert reductions apply only to single rows.
//! See `docs/perf/olala-v4.md` for the decision and the failed prompt guards.
//!
//! `SARAGOSSA_OLALA_EXACT=1` selects the oracle. `SARAGOSSA_OLALA_FAST`
//! replaces the lever list. The legacy `reductions` bundle and fused
//! `moe_decode` and `mamba_decode` are opt-in. Fusion skips multi-token prompts,
//! even if its last chunk is one row. Packed checkpoints use the exact-order
//! `weights,reorg` baseline because SIMD experts require unpacked weights.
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
#[cfg(test)]
mod v4_tests;

use crate::runtime_flags::{TiledPrecision, OLALA_PREFILL_MAX_ROWS as MAX_ROWS};
pub(crate) use session::{OlalaSampling, OlalaSession, OlalaStateMode};

/// A prefill can end on one row, or even run entirely in chunks of one.
/// Only a single-token request can use the fused decode kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    Decode,
    Prefill(usize),
}

impl Pass {
    fn new(rows: usize, prefill: bool) -> Self {
        if rows == 1 && !prefill {
            Self::Decode
        } else {
            Self::Prefill(rows)
        }
    }

    fn rows(self) -> usize {
        match self {
            Self::Decode => 1,
            Self::Prefill(rows) => rows,
        }
    }
}

/// Fast-kernel levers, each with its exact oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(serde::Serialize))]
pub(crate) struct OlalaFast {
    /// Store lossless bf16 weights or the checkpoint's affine buffers.
    pub(crate) weights: bool,
    /// Prefill projection activations use one bf16 plane or a split pair.
    pub(crate) linear: Option<TiledPrecision>,
    /// Online softmax changes the dot and normalization order. Split-K
    /// decode also reduces partial sums across SIMD lanes.
    pub(crate) attention: bool,
    /// Reuse K/V across rows of a query tile. Single rows still follow `attention`.
    pub(crate) attention_tiled: Option<TiledPrecision>,
    /// Tiled rank-4 Mamba prefill with SIMD output dots.
    pub(crate) scan: bool,
    /// Only inherited Xp levers may fall back. Keep origin out of v4 manifests.
    #[cfg_attr(test, serde(skip))]
    default_scan: bool,
    #[cfg_attr(test, serde(skip))]
    default_attention_tiled: bool,
    /// Multi-row MoE tree sums and grouped experts, plus MIMO output.
    /// The `reductions` list entry also enables all three single-row levers.
    pub(crate) reductions: bool,
    /// Single-row geodesic norms and projection.
    pub(crate) geodesic: bool,
    /// Single-row sigmoid gate logits.
    pub(crate) router: bool,
    /// Single-row routed expert products and weighted output.
    pub(crate) experts: bool,
    /// Omit the inactive experiment from the pinned v4 arm manifests.
    #[cfg_attr(test, serde(skip_serializing_if = "std::ops::Not::not"))]
    pub(crate) moe_decode: bool,
    /// Single-token rank-4 mixer with sequential Xp dots and cache stores.
    #[cfg_attr(test, serde(skip_serializing_if = "std::ops::Not::not"))]
    pub(crate) mamba_decode: bool,
    /// Multi-row bf16 routed experts on NAX.
    pub(crate) grouped_experts: Option<TiledPrecision>,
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
    /// Historical all-levers control. New experiments opt in separately.
    #[cfg(test)]
    pub(crate) const ALL: Self = Self {
        weights: true,
        reorg: true,
        linear: Some(TiledPrecision::DEFAULT),
        attention: true,
        attention_tiled: Some(TiledPrecision::DEFAULT),
        scan: true,
        grouped_experts: Some(TiledPrecision::DEFAULT),
        ..Self::REDUCTIONS
    };
    /// The original reductions bundle, including the Mamba and prefill paths.
    #[cfg(test)]
    const REDUCTIONS: Self = Self {
        reductions: true,
        geodesic: true,
        router: true,
        experts: true,
        ..Self::EXACT
    };
    /// Serving defaults may fall back independently if a tiled kernel fails.
    const DEFAULT: Self = Self {
        default_scan: true,
        default_attention_tiled: true,
        ..Self::XP
    };
    /// Strict v4 X arm. A missing tiled kernel must fail the run.
    pub(crate) const XP: Self = Self {
        linear: Some(TiledPrecision::Precise),
        attention: true,
        geodesic: true,
        router: true,
        experts: true,
        scan: true,
        grouped_experts: Some(TiledPrecision::Precise),
        attention_tiled: Some(TiledPrecision::Precise),
        ..Self::BASELINE
    };
    /// Registered v4 E arm and the default for packed affine checkpoints.
    const BASELINE: Self = Self {
        weights: true,
        reorg: true,
        ..Self::EXACT
    };
    /// Exact kernels, oracle.
    pub(crate) const EXACT: Self = Self {
        weights: false,
        linear: None,
        attention: false,
        attention_tiled: None,
        scan: false,
        default_scan: false,
        default_attention_tiled: false,
        reductions: false,
        geodesic: false,
        router: false,
        experts: false,
        moe_decode: false,
        mamba_decode: false,
        grouped_experts: None,
        reorg: false,
    };

    /// Isolate the prefill projection change against the E baseline.
    #[cfg(test)]
    const BASELINE_LINEAR: Self = Self {
        linear: Some(TiledPrecision::DEFAULT),
        ..Self::BASELINE
    };

    /// Isolate the online attention change against the E baseline.
    #[cfg(test)]
    const BASELINE_ATTENTION: Self = Self {
        attention: true,
        ..Self::BASELINE
    };

    #[cfg(test)]
    const BASELINE_ATTENTION_TILED: Self = Self {
        attention_tiled: Some(TiledPrecision::DEFAULT),
        ..Self::BASELINE
    };

    #[cfg(test)]
    const BASELINE_SCAN: Self = Self {
        scan: true,
        ..Self::BASELINE
    };

    /// Packed experts have only exact-order, reorganized kernels.
    fn affine_kernels(self) -> bool {
        self.weights && self.reorg && !self.reductions && !self.experts
    }

    /// `SARAGOSSA_OLALA_EXACT=1` overrides the forced list and all opt-ins.
    /// Packed experts cannot use Xp's single-row SIMD products. Preserve
    /// their exact-order path unless the caller supplies an explicit list.
    pub(crate) fn from_flags(quantized: bool) -> Self {
        use crate::runtime_flags as flags;
        let switches = flags::olala_fast_switches();
        let default = if quantized {
            Self::BASELINE
        } else {
            Self::DEFAULT
        };
        let mut fast = default.resolve(
            flags::olala_exact_kernels(),
            flags::olala_fast_levers(),
            Self {
                linear: flags::olala_fast_linear(),
                attention: switches.attention,
                attention_tiled: flags::olala_fast_attention_tiled(),
                scan: switches.scan,
                geodesic: switches.geodesic,
                router: switches.router,
                experts: switches.experts,
                grouped_experts: flags::olala_fast_grouped_experts(),
                ..Self::EXACT
            },
        );
        // Split NAX is bf16-only. Packed projections use the original fast
        // selector, which can dispatch tiled u8 or decline the projection.
        if quantized && fast.linear == Some(TiledPrecision::Precise) {
            fast.linear = Some(TiledPrecision::Fast);
        }
        fast
    }

    fn resolve(self, exact: bool, levers: Option<&str>, opt: Self) -> Self {
        if exact {
            return Self::EXACT;
        }
        let base = if let Some(list) = levers {
            let mut base = Self::EXACT;
            for name in list.split(',').map(str::trim) {
                match name {
                    "" => {}
                    "weights" => base.weights = true,
                    "reorg" => base.reorg = true,
                    "linear" => base.linear = Some(TiledPrecision::DEFAULT),
                    "attention" => base.attention = true,
                    "attention_tiled" => base.attention_tiled = Some(TiledPrecision::DEFAULT),
                    "scan" => base.scan = true,
                    "reductions" => {
                        base.reductions = true;
                        base.geodesic = true;
                        base.router = true;
                        base.experts = true;
                    }
                    "geodesic" => base.geodesic = true,
                    "router" => base.router = true,
                    "experts" => base.experts = true,
                    "moe_decode" => base.moe_decode = true,
                    "mamba_decode" => base.mamba_decode = true,
                    "grouped_experts" => base.grouped_experts = Some(TiledPrecision::DEFAULT),
                    _ => {
                        stderrln!("saragossa: ignoring unknown SARAGOSSA_OLALA_FAST lever {name:?}")
                    }
                }
            }
            base
        } else {
            self
        };
        Self {
            linear: opt.linear.or(base.linear),
            attention: opt.attention || base.attention,
            attention_tiled: opt.attention_tiled.or(base.attention_tiled),
            scan: opt.scan || base.scan,
            default_scan: base.default_scan && !opt.scan,
            default_attention_tiled: base.default_attention_tiled && opt.attention_tiled.is_none(),
            geodesic: opt.geodesic || base.geodesic,
            router: opt.router || base.router,
            experts: opt.experts || base.experts,
            grouped_experts: opt.grouped_experts.or(base.grouped_experts),
            ..base
        }
    }

    fn tiled_kernel<T>(self, lever: TiledLever, result: Result<T>) -> Result<Option<T>> {
        static SCAN: Once = Once::new();
        static ATTENTION: Once = Once::new();
        let (inherited, name, replacement, warned) = match lever {
            TiledLever::Scan => (self.default_scan, "scan", "E scan", &SCAN),
            TiledLever::Attention => (
                self.default_attention_tiled,
                "attention_tiled",
                "online attention",
                &ATTENTION,
            ),
        };
        match result {
            Ok(kernel) => Ok(Some(kernel)),
            Err(error) if inherited => {
                warned.call_once(|| {
                    stderrln!("saragossa: Olala {name} unavailable ({error}), using {replacement}");
                });
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
}

#[derive(Clone, Copy)]
enum TiledLever {
    Scan,
    Attention,
}

#[cfg(test)]
use block::OlalaBlocksMetal;
#[cfg(test)]
use mamba::OlalaMambaMetal;

use std::sync::{Arc, Once};

use metal::{
    Buffer, CommandQueue, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions,
};

use super::kernels::compile_kernels;
#[cfg(test)]
use crate::metal_backend::{
    at_encoder_stage, commit_and_wait, read_f32_buffer, EncoderEndGuard, EncoderStageHook,
};
use crate::metal_backend::{
    check_kv_ring, dispatch_row_groups as dispatch, post_dispatch_barrier, DifferentialOutput,
    LinearNaxInput, MetalExecutor, MetalLinearWeightBuffers, OnlineAttention, OnlineAttentionSpec,
    RowRmsNorm, ScratchLease, ScratchPool, TiledAttention,
};
use crate::olala_ref::OlalaReference;
use crate::qwen_loader::olala::{OlalaAffine, OlalaCheckpoint, OlalaConfig, OlalaLayerKind};
#[cfg(test)]
use crate::Tensor;
use crate::{InferError, Result};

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

"#;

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
    attention: Attention,
    tiled: Option<TiledAttention>,
    diff_gate: DifferentialOutput,
}

/// Only ordered attention materializes scores. The online op owns its
/// single-token split scratch and serves all V layers in encoding order.
enum Attention {
    Ordered {
        pipeline: ComputePipelineState,
        score_words: usize,
        scale_cap: [f32; 2],
    },
    Online(OnlineAttention),
}

/// Column offsets in the fused projection `[rows, stride]` in this order
/// `q | A_k | B_k | A_v | B_v | shift_k | shift_v | λ | gate`.
#[derive(Clone, Copy, Debug)]
struct Layout {
    hidden: usize,
    heads: usize,
    kv: usize,
    rank: usize,
    d: usize,
    tpa: [u32; 4],
    shift: [u32; 2],
    lambda: usize,
    gate: usize,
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
        let stride = gate + kv * (heads / kv - 1) * d;
        if u32::try_from(stride.max(c.window)).is_err() {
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
            tpa: [a_k, b_k, a_v, b_v].map(|i| i as u32),
            shift: [shift_k, shift_v].map(|i| i as u32),
            lambda,
            gate,
            stride,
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
    /// `[ring, kv·d]` bf16: position `p` occupies row `p % ring`.
    keys: Buffer,
    values: Buffer,
    /// `[2, kv·d]` f32: raw K then V (before shift) of the last token.
    prev: Buffer,
    /// Absolute position of the next token.
    pos: usize,
}

/// Held until the last projection of a single mixer.
struct Scratch {
    proj: ScratchLease,
    q: ScratchLease,
    ctx: ScratchLease,
    gated: ScratchLease,
    /// `[2, kv·d]` raw K/V of the last row, staged while the first row
    /// still reads `VLayer::prev`.
    last: ScratchLease,
    scores: Option<ScratchLease>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttentionKernel {
    SoftcapBf16,
    SoftcapReorg,
    Online,
}

fn attention_kernel(fast: OlalaFast, d: usize, group: usize) -> AttentionKernel {
    if fast.attention && OnlineAttentionSpec::supports(d, group) {
        AttentionKernel::Online
    } else if fast.reorg && d <= 256 {
        AttentionKernel::SoftcapReorg
    } else {
        AttentionKernel::SoftcapBf16
    }
}

fn tiled_prefill(fast: OlalaFast, d: usize, group: usize, rows: usize) -> Option<TiledPrecision> {
    fast.attention_tiled
        .filter(|_| rows > 1 && TiledAttention::supports(d, group))
}

/// Olala V layers on Metal, for hybrid decode.
pub(crate) struct OlalaAttnMetal {
    executor: Arc<MetalExecutor>,
    queue: CommandQueue,
    kernels: Kernels,
    layout: Layout,
    window: usize,
    /// Rows of the KV ring: `W + rows` (a chunk of `rows` tokens writes
    /// its K/V before the attention without overwriting a still-visible position).
    ring: usize,
    /// Maximum tokens per pass.
    rows: usize,
    /// Largest pass that wrote K/V on both sides of the ring boundary.
    #[cfg(test)]
    max_wrapping_rows: usize,
    eps: f32,
    fast_linear: Option<TiledPrecision>,
    /// One entry per model layer, `Some` for the V layers.
    layers: Vec<Option<VLayer>>,
}

/// A lossless upload must preserve signed zero and every retained bit.
fn exact_bf16(data: &[f32]) -> Option<Vec<u16>> {
    data.iter()
        .all(|v| v.to_bits() & 0xffff == 0)
        .then(|| data.iter().map(|v| (v.to_bits() >> 16) as u16).collect())
}

/// Copy the native f32, bf16 or packed u32 representation without conversion.
fn upload<T: bytemuck::Pod>(executor: &MetalExecutor, data: &[T]) -> Buffer {
    executor.device().new_buffer_with_data(
        data.as_ptr().cast(),
        std::mem::size_of_val(data) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

/// Check the backing slices before uploading them without padding. Each row
/// needs one scale and one bias per group, independent of the code width.
fn affine_layout(a: &OlalaAffine, rows: usize, cols: usize) -> Result<(usize, usize)> {
    if (a.rows, a.cols) != (rows, cols) {
        return Err(InferError::Shape(format!(
            "olala Metal: affine [{}, {}] for weights [{rows}, {cols}]",
            a.rows, a.cols
        )));
    }
    let (packed_cols, groups) = (a.packed_cols(), a.groups());
    let params = rows.checked_mul(groups);
    if rows.checked_mul(packed_cols) != Some(a.packed.len())
        || params != Some(a.scales.len())
        || params != Some(a.biases.len())
    {
        return Err(InferError::Shape(format!(
            "olala Metal: {}-bit affine [{rows}, {cols}] has {} packed words, {} scales and {} biases",
            a.bits, a.packed.len(), a.scales.len(), a.biases.len()
        )));
    }
    Ok((packed_cols, groups))
}

/// Weight `[N, K]` for `X[rows, K] → Y[rows, N]`. The shared selector masks
/// ragged tiles, so the projection stride is always the checkpoint width N.
fn weights(
    executor: &MetalExecutor,
    rows: usize,
    cols: usize,
    data: &[f32],
    fast: bool,
    affine: Option<&OlalaAffine>,
) -> Result<MetalLinearWeightBuffers> {
    use crate::qwen_loader::olala::OLALA_GROUP_SIZE;
    if let Some(a) = affine.filter(|_| fast) {
        let (packed_cols, groups) = affine_layout(a, rows, cols)?;
        return Ok(MetalLinearWeightBuffers::AffineQuantized {
            packed: upload(executor, &a.packed),
            packed_offset: 0,
            scales: upload(executor, &a.scales),
            scales_offset: 0,
            biases: upload(executor, &a.biases),
            biases_offset: 0,
            out_dim: rows,
            in_dim: cols,
            packed_cols,
            group_size: OLALA_GROUP_SIZE,
            bits: a.bits,
            groups,
        });
    }
    if data.len() != rows * cols {
        return Err(InferError::Shape(format!(
            "olala Metal: weights [{rows}, {cols}] of {} values",
            data.len()
        )));
    }
    Ok(match fast.then(|| exact_bf16(data)).flatten() {
        Some(bits) => MetalLinearWeightBuffers::DenseBf16 {
            rhs: upload(executor, &bits),
            out_dim: rows,
            in_dim: cols,
        },
        None => MetalLinearWeightBuffers::Dense {
            rhs: upload(executor, data),
            rhs_bf16: None,
            out_dim: rows,
            in_dim: cols,
        },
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

/// V, M and the MoE tail project the same active rows. The NAX scratch
/// cache must keep its session capacity even when the first chunk is short.
struct Projections<'a> {
    executor: &'a MetalExecutor,
    rows: usize,
    nax: Option<(TiledPrecision, usize)>,
}

impl<'a> Projections<'a> {
    /// # Errors
    ///
    /// Returns a shape error if `rows` is zero or exceeds the session capacity.
    fn new(
        executor: &'a MetalExecutor,
        rows: usize,
        capacity: usize,
        precision: Option<TiledPrecision>,
    ) -> Result<Self> {
        if rows == 0 || rows > capacity {
            return Err(InferError::Shape(format!(
                "olala Metal: {rows} rows for a capacity of {capacity}"
            )));
        }
        Ok(Self {
            executor,
            rows,
            nax: precision.filter(|_| rows > 1).map(|p| (p, capacity)),
        })
    }

    /// `X[rows, K] × W[N, K]ᵀ → Y[rows, N]`. Each input needs its own
    /// preparation because the preceding projection may reuse the same scratch.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions or buffer spans are invalid, or if
    /// the backend cannot prepare or encode the projection.
    fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        x: &Buffer,
        k: usize,
        weight: &MetalLinearWeightBuffers,
        y: &Buffer,
    ) -> Result<()> {
        let (executor, rows) = (self.executor, self.rows);
        if let Some((precision, capacity)) = self.nax {
            let mut input = LinearNaxInput::with_row_capacity(x, rows, k, capacity);
            if executor.encode_linear_by_quant_shape_with_precision(
                encoder,
                &mut input,
                weight,
                y,
                Some(precision),
            )? {
                post_dispatch_barrier(encoder);
                return Ok(());
            }
            executor.validate_linear_fallback_buffers(x, rows, k, weight, y)?;
        }
        // The generic bf16 fallback can select an approximate GEMM. Olala
        // needs decode's QMV reduction order on every declined prefill row.
        match weight {
            MetalLinearWeightBuffers::DenseBf16 {
                rhs,
                out_dim,
                in_dim,
            } if *in_dim == k => {
                executor.encode_dense_qmv_rhs_bf16(encoder, x, rhs, y, rows, *out_dim, k)?;
            }
            _ => {
                executor.encode_matmul_weight_buffers(encoder, x, rows, k, weight, y, true)?;
            }
        }
        post_dispatch_barrier(encoder);
        Ok(())
    }
}

/// Copy the last row of `[rows, width]` to `[width]`. Requires `rows > 1`
/// because callers use a single row in place. The caller places the barrier
/// after the whole group of copies (both factors for Mamba, one for the head).
fn copy_last_row(
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    x: &Buffer,
    out: &Buffer,
    [rows, width]: [usize; 2],
) -> Result<()> {
    let offset = (rows - 1) * width * std::mem::size_of::<f32>();
    executor.encode_copy_with_offsets(encoder, x, offset as u64, out, 0, width)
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

/// Bind `olala_kv_prep` in full. Even groups normalize K after the shift,
/// odd groups store V directly. Both round into the bf16 ring.
fn encode_kv_ring(
    encoder: &ComputeCommandEncoderRef,
    [proj, gain, prev, keys, values, last]: [&Buffer; 6],
    dims: [u32; 4],
    tpa: [u32; 4],
    shift: [u32; 2],
    eps: f32,
    rows: [usize; 4],
) -> Result<()> {
    let (heads, dim) = (dims[0] as usize, dims[2] as usize);
    let layout = check_kv_ring([heads, dim], rows, [gain, keys, values])?;
    bind(encoder, &[proj, gain, prev, keys, values]);
    set_value(encoder, 5, &dims);
    set_value(encoder, 6, &tpa);
    set_value(encoder, 7, &shift);
    set_value(encoder, 8, &eps);
    set_value(encoder, 9, &layout);
    encoder.set_buffer(10, Some(last), 0);
    dispatch(encoder, (heads, 2 * rows[0]), dim);
    Ok(())
}

impl Kernels {
    /// Q and context are `[rows, heads, D]`. Tiling only applies to
    /// multi-row chunks. A singleton tail uses the decode kernel.
    fn encode_attention(
        &self,
        encoder: &ComputeCommandEncoderRef,
        state: &VLayer,
        scratch: &Scratch,
        lay: Layout,
        rows: usize,
        [window, ring]: [usize; 2],
    ) -> Result<()> {
        let pos = state.pos;
        let kv = [state.keys.as_ref(), state.values.as_ref()];
        if let Some(op) = self.tiled.as_ref().filter(|_| rows > 1) {
            return op.encode(encoder, pos, rows, &scratch.q, kv, &scratch.ctx);
        }
        let (pipeline, budget, scale_cap) = match &self.attention {
            Attention::Online(op) => {
                return op.encode(encoder, pos, rows, &scratch.q, kv, &scratch.ctx)
            }
            Attention::Ordered {
                pipeline,
                score_words,
                scale_cap,
            } => (pipeline, *score_words, scale_cap),
        };
        let scores = scratch
            .scores
            .as_ref()
            .ok_or_else(|| InferError::Metal("missing ordered attention scratch".into()))?;
        encoder.set_compute_pipeline_state(pipeline);
        bind(
            encoder,
            &[&scratch.q, &state.keys, &state.values, scores, &scratch.ctx],
        );
        set_value(encoder, 7, scale_cap);
        // All rows of a sub-pass use the last row's visible width. Keep
        // the same greedy boundaries so the dispatch count stays fixed.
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
                &[lay.heads, lay.kv, lay.d, t0].map(|v| v as u32),
            );
            set_value(
                encoder,
                6,
                &[pos, window, ring, visible(t1 - 1)].map(|v| v as u32),
            );
            dispatch(encoder, (lay.heads, t1 - t0), 256);
            t0 = t1;
        }
        Ok(())
    }
}

/// The single-layer oracle reads back each row after resident submission.
#[cfg(test)]
fn mixer_rows(
    executor: &MetalExecutor,
    hidden: usize,
    x: &Tensor,
    mut encode: impl FnMut(&ComputeCommandEncoderRef, &Buffer, &Buffer) -> Result<()>,
) -> Result<Tensor> {
    let (tokens, width) = x.as_matrix()?;
    if width != hidden {
        return Err(InferError::Shape(format!("olala Metal: width {width}")));
    }
    let queue = executor.device().new_command_queue();
    let mut pool = ScratchPool::default();
    let mut buffer = |label| {
        pool.lease::<f32>(
            executor.device(),
            label,
            MTLResourceOptions::StorageModeShared,
            [1, hidden],
        )
    };
    let (input, y) = (buffer("mixer.x")?, buffer("mixer.y")?);
    let mut out = Vec::with_capacity(tokens * width);
    for row in x.data().chunks_exact(width) {
        crate::metal_backend::write_f32_buffer(&input, row)?;
        block::Execution::submit(&queue, None, |pass| {
            pass.stage("mixer", |e| encode(e, &input, &y))
        })?;
        out.extend(read_f32_buffer(&y, width)?);
    }
    Tensor::from_vec(vec![tokens, width], out)
}

impl OlalaAttnMetal {
    /// Loads the V layers of `reference` onto the GPU for passes of at most
    /// `rows` tokens (1 to [`MAX_ROWS`]), KV ring of `W + rows` rows.
    ///
    /// Lossless bf16 weights and online attention are independent levers.
    ///
    /// # Errors
    ///
    /// Returns a config, read or Metal compilation error.
    #[cfg(test)]
    pub(crate) fn new(reference: &OlalaReference, rows: usize, fast: OlalaFast) -> Result<Self> {
        Self::with_executor(Arc::new(MetalExecutor::new()?), reference, rows, fast)
    }

    fn with_executor(
        executor: Arc<MetalExecutor>,
        reference: &OlalaReference,
        rows: usize,
        fast: OlalaFast,
    ) -> Result<Self> {
        let ckpt = reference.checkpoint();
        let c = &ckpt.config;
        let layout = Layout::new(c)?;
        let ring = c.window + rows;
        let queue = executor.device().new_command_queue();
        let kv_bytes = (ring * layout.kv * layout.d * 2) as u64;
        let [q_prep, kv_prep, exact, reorg] = pipelines(
            &executor,
            SOURCE,
            [
                "olala_q_prep",
                "olala_kv_prep",
                "olala_attention_softcap_bf16",
                "olala_attention_softcap_reorg",
            ],
        )?;
        let spec = OnlineAttentionSpec {
            heads: layout.heads,
            kv_heads: layout.kv,
            head_dim: layout.d,
            ring,
            lookback: Some(c.window),
            scale: c.softmax_scale,
            softcap: Some(c.softcap),
        };
        let tiled = if let Some(precision) = tiled_prefill(fast, layout.d, layout.group(), rows) {
            fast.tiled_kernel(
                TiledLever::Attention,
                TiledAttention::new(&executor, spec, precision),
            )?
        } else {
            None
        };
        // With tiled prefill only singleton tails and decode need scores.
        let ordered_rows = if tiled.is_some() { 1 } else { rows };
        let attention = match attention_kernel(fast, layout.d, layout.group()) {
            AttentionKernel::Online => Attention::Online(OnlineAttention::new(&executor, spec)?),
            kind => Attention::Ordered {
                pipeline: if kind == AttentionKernel::SoftcapReorg {
                    reorg
                } else {
                    exact
                },
                score_words: scores_len(layout.heads, ring, ordered_rows),
                scale_cap: [c.softmax_scale, c.softcap],
            },
        };
        let kernels = Kernels {
            q_prep,
            kv_prep,
            attention,
            tiled,
            diff_gate: DifferentialOutput::new(
                &executor,
                [layout.heads, layout.kv, layout.d],
                [layout.stride, layout.lambda, layout.gate],
                c.gate_bias,
            )?,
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
            let mut fused = Vec::with_capacity(layout.stride * layout.hidden);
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
                    layout.stride,
                    layout.hidden,
                    &fused,
                    fast.weights,
                    fused_affine(ckpt, &fused_names)?.as_ref(),
                )?,
                mixer_proj: weights(
                    &executor,
                    layout.hidden,
                    layout.gated(),
                    mixer.data(),
                    fast.weights,
                    ckpt.affine(&format!("{l}mixer_proj.weight"))?.as_deref(),
                )?,
                q_norm: upload(&executor, &w.q_norm),
                k_norm: upload(&executor, &w.k_norm),
                scaler: upload(&executor, &w.scaler),
                keys: executor
                    .device()
                    .new_buffer(kv_bytes, MTLResourceOptions::StorageModePrivate),
                values: executor
                    .device()
                    .new_buffer(kv_bytes, MTLResourceOptions::StorageModePrivate),
                prev: upload::<f32>(&executor, &vec![0.0; 2 * layout.kv * layout.d]),
                pos: 0,
            }));
        }
        Ok(Self {
            executor,
            queue,
            kernels,
            layout,
            window: c.window,
            ring,
            rows,
            #[cfg(test)]
            max_wrapping_rows: 0,
            eps: c.norm_eps,
            fast_linear: fast.linear,
            layers,
        })
    }

    fn scratch(&self, pool: &mut ScratchPool) -> Result<Scratch> {
        let lay = self.layout;
        let mut private = |label, rows, width| {
            pool.lease::<f32>(
                self.executor.device(),
                label,
                MTLResourceOptions::StorageModePrivate,
                [rows, width],
            )
        };
        let scores = match &self.kernels.attention {
            Attention::Ordered { score_words, .. } => Some(private("v.scores", 1, *score_words)?),
            Attention::Online(_) => None,
        };
        Ok(Scratch {
            proj: private("mixer.proj", self.rows, lay.stride)?,
            q: private("mixer.q", self.rows, lay.heads * lay.d)?,
            ctx: private("v.ctx", self.rows, lay.heads * lay.d)?,
            gated: private("v.gated", self.rows, lay.gated())?,
            last: private("v.last", 1, 2 * lay.kv * lay.d)?,
            scores,
        })
    }

    /// Mixer of V layer `layer` on `x` `[T, hidden]` (prefill played
    /// token by token) → `[T, hidden]` after `mixer_proj`.
    ///
    /// # Errors
    ///
    /// Returns an error if `layer` is not a V layer, on shape or
    /// Metal failure.
    #[cfg(test)]
    pub(crate) fn mixer(&mut self, layer: usize, x: &Tensor) -> Result<Tensor> {
        let scratch = self.scratch(&mut ScratchPool::default())?;
        mixer_rows(
            &self.executor.clone(),
            self.layout.hidden,
            x,
            |e, input, y| self.encode(e, layer, [input, y], &scratch, 1, None),
        )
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

    /// Encodes the mixer of V layer `layer` on `rows` tokens, `x`
    /// `[rows, hidden]` → `y` `[rows, hidden]`, and advances the position by that much.
    /// The whole chunk writes K/V before attention. Ordered kernels replay
    /// the decode sums per row. Online decode can split the visible keys.
    ///
    /// # Errors
    ///
    /// Returns an error if `layer` is not a V layer, if `rows` exceeds
    /// the capacity, on a position outside u32 or on encoding.
    #[cfg_attr(not(test), allow(clippy::needless_lifetimes))]
    fn encode<'a>(
        &mut self,
        encoder: &'a ComputeCommandEncoderRef,
        layer: usize,
        [x_buf, y]: [&Buffer; 2],
        scratch: &Scratch,
        rows: usize,
        #[cfg(test)] mut stages: Option<&mut EncoderStageHook<'a, '_>>,
    ) -> Result<()> {
        let lay = self.layout;
        let (window, ring) = (self.window, self.ring);
        let linear = Projections::new(&self.executor, rows, self.rows, self.fast_linear)?;
        let kernels = &self.kernels;
        let state = self
            .layers
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or_else(|| {
                InferError::Config(format!("olala Metal: layer {layer} is not a V layer"))
            })?;
        let pos = state.pos;
        // Ordered attention binds every position as a uint, including the final row.
        u32::try_from(pos + rows)
            .map_err(|_| InferError::Config("olala Metal: position exceeds u32".into()))?;
        let log_pos: Vec<f32> = (pos..pos + rows)
            .map(|p| ((p + 1).min(window) as f32).ln())
            .collect();
        linear.encode(encoder, x_buf, lay.hidden, &state.proj, &scratch.proj)?;
        #[cfg(test)]
        let encoder = at_encoder_stage(encoder, &mut stages, "V.1 prep")?;
        // Q is already rounded after scaling. K stays fused with the shift
        // below so the raw history never passes through a bf16 store.
        RowRmsNorm::ScaledBf16 {
            heads: lay.heads,
            row_scale: &log_pos,
        }
        .encode(
            encoder,
            &kernels.q_prep,
            [rows, lay.stride, lay.d],
            [&scratch.proj, &state.q_norm, &state.scaler, &scratch.q],
            self.eps,
        )?;
        encoder.set_compute_pipeline_state(&kernels.kv_prep);
        encode_kv_ring(
            encoder,
            [
                &scratch.proj,
                &state.k_norm,
                &state.prev,
                &state.keys,
                &state.values,
                &scratch.last,
            ],
            [
                lay.kv as u32,
                lay.rank as u32,
                lay.d as u32,
                u32::from(pos > 0),
            ],
            lay.tpa,
            lay.shift,
            self.eps,
            [rows, pos % ring, ring, lay.stride],
        )?;
        if rows > 1 {
            self.executor
                .encode_copy(encoder, &scratch.last, &state.prev, 2 * lay.kv * lay.d)?;
            post_dispatch_barrier(encoder);
        }
        #[cfg(test)]
        let encoder = at_encoder_stage(encoder, &mut stages, "V.2 attention")?;
        kernels.encode_attention(encoder, state, scratch, lay, rows, [window, ring])?;
        #[cfg(test)]
        if pos % ring + rows > ring {
            self.max_wrapping_rows = self.max_wrapping_rows.max(rows);
        }
        #[cfg(test)]
        let encoder = at_encoder_stage(encoder, &mut stages, "V.3 diff_gate")?;
        kernels
            .diff_gate
            .encode(encoder, rows, &scratch.ctx, &scratch.proj, &scratch.gated)?;
        #[cfg(test)]
        let encoder = at_encoder_stage(encoder, &mut stages, "V.4 out_proj")?;
        linear.encode(encoder, &scratch.gated, lay.gated(), &state.mixer_proj, y)?;
        state.pos += rows;
        Ok(())
    }
}

#[test]
#[ignore = "Metal GPU, synthetic rows"]
fn olala_kv_row_norm_ring_bits_synthetic() -> Result<()> {
    use crate::metal_backend::read_u16_buffer;

    let executor = MetalExecutor::new()?;
    let [pipeline] = pipelines(&executor, SOURCE, ["olala_kv_prep"])?;
    let buf = |data: &[f32]| upload(&executor, data);
    // [A_k, B_k, A_v, B_v, shift_k, shift_v]. Zero logits mix the two
    // raw rows equally. The last raw K is deliberately far from its norm.
    let proj = buf(&[
        1., 3., -3., 1., 1., -1., 0., 0., 1., 1., 7., 1., 3., 3., 0., 0.,
    ]);
    let prev = buf(&[1., -1., 129. / 128., -131. / 128.]);
    let gain = buf(&[1. / 256., 3. / 256.]);
    let (keys, values, last) = (buf(&[0.; 3]), buf(&[0.; 3]), buf(&[0.; 4]));
    let queue = executor.device().new_command_queue();
    let cb = queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    let encoder = guard.encoder();
    encoder.set_compute_pipeline_state(&pipeline);
    encode_kv_ring(
        encoder,
        [&proj, &gain, &prev, &keys, &values, &last],
        [1, 1, 2, 1],
        [0, 1, 3, 4],
        [6, 7],
        0.,
        [2, 2, 3, 8],
    )?;
    guard.end();
    commit_and_wait(cb)?;
    // Wrap 2 → 0, leaving slot 1 untouched. Only K receives the gain.
    assert_eq!(
        read_u16_buffer(&keys, 6)?,
        [0x3f80, 0x3f82, 0, 0, 0x3f80, 0xbf82]
    );
    assert_eq!(
        read_u16_buffer(&values, 6)?,
        [0x4000, 0x3f80, 0, 0, 0x3f80, 0xbf82]
    );
    assert_eq!(read_f32_buffer(&last, 4)?, [1., 7., 3., 3.]);
    Ok(())
}

#[test]
fn olala_fast_levers_are_independent_and_exact_wins() {
    use OlalaFast as Fast;

    let unset = Fast::DEFAULT;
    let all = Some(
        "weights, attention, attention_tiled, reductions, reorg, linear, scan, grouped_experts",
    );
    assert_eq!(unset.resolve(false, None, Fast::EXACT), unset);
    assert_eq!(unset.resolve(false, Some(""), Fast::EXACT), Fast::EXACT);
    assert_eq!(unset.resolve(false, all, Fast::EXACT), Fast::ALL);
    assert_eq!(
        unset.resolve(false, Some("weights, lienar, ,reorg,weights"), Fast::EXACT),
        Fast::BASELINE
    );
    assert_eq!(unset.resolve(true, all, Fast::ALL), Fast::EXACT);
    let fused = Some("weights,reorg,moe_decode");
    assert_eq!(
        unset.resolve(false, fused, Fast::EXACT),
        Fast {
            moe_decode: true,
            ..Fast::BASELINE
        }
    );
    assert_eq!(unset.resolve(true, fused, Fast::ALL), Fast::EXACT);
    let mamba = Some(concat!(
        "weights,reorg,linear,attention,geodesic,router,experts,scan,",
        "grouped_experts,attention_tiled,mamba_decode"
    ));
    assert_eq!(
        unset.resolve(false, mamba, Fast::EXACT),
        Fast {
            mamba_decode: true,
            ..Fast::XP
        }
    );
    assert_eq!(unset.resolve(true, mamba, Fast::ALL), Fast::EXACT);
    assert!(!unset.mamba_decode);
    assert!(serde_json::to_value(Fast::XP)
        .expect("invariant: Xp manifest")
        .get("mamba_decode")
        .is_none());
    for precision in [TiledPrecision::Fast, TiledPrecision::Precise] {
        let gemms = Fast {
            linear: Some(precision),
            grouped_experts: Some(precision),
            ..Fast::EXACT
        };
        assert_eq!(
            unset.resolve(false, Some("linear,grouped_experts"), gemms),
            gemms
        );
        assert_eq!(unset.resolve(true, all, gemms), Fast::EXACT);
        let opt = Fast {
            attention_tiled: Some(precision),
            ..Fast::EXACT
        };
        let mode = unset.resolve(false, Some("weights,reorg,attention_tiled"), opt);
        assert_eq!(
            mode,
            Fast {
                attention_tiled: Some(precision),
                ..Fast::BASELINE
            }
        );
        assert_eq!(tiled_prefill(mode, 128, 4, 256), Some(precision));
        assert_eq!(tiled_prefill(mode, 128, 4, 1), None);
        assert_eq!(unset.resolve(true, all, opt), Fast::EXACT);
    }
    assert_eq!(
        unset.resolve(false, Some("reductions"), Fast::EXACT),
        Fast::REDUCTIONS
    );
    for (name, opt) in [
        ("linear", Fast::BASELINE_LINEAR),
        ("attention", Fast::BASELINE_ATTENTION),
        ("attention_tiled", Fast::BASELINE_ATTENTION_TILED),
        ("scan", Fast::BASELINE_SCAN),
        (
            "grouped_experts",
            Fast {
                grouped_experts: Some(TiledPrecision::DEFAULT),
                ..Fast::BASELINE
            },
        ),
        (
            "geodesic",
            Fast {
                geodesic: true,
                ..Fast::BASELINE
            },
        ),
        (
            "router",
            Fast {
                router: true,
                ..Fast::BASELINE
            },
        ),
        (
            "experts",
            Fast {
                experts: true,
                ..Fast::BASELINE
            },
        ),
    ] {
        let alone = Fast {
            weights: false,
            reorg: false,
            ..opt
        };
        assert_eq!(unset.resolve(false, Some(name), Fast::EXACT), alone);
        assert_eq!(
            unset.resolve(false, None, alone),
            Fast {
                default_scan: name != "scan",
                default_attention_tiled: name != "attention_tiled",
                ..Fast::XP
            }
        );
        assert_eq!(unset.resolve(false, Some("weights,reorg"), alone), opt);
        assert_eq!(unset.resolve(true, None, alone), Fast::EXACT);
    }
    assert_eq!(
        unset.resolve(
            false,
            Some("weights, reorg, router, experts"),
            Fast::BASELINE_LINEAR
        ),
        Fast {
            router: true,
            experts: true,
            ..Fast::BASELINE_LINEAR
        }
    );
}

#[test]
fn olala_tiled_fallback_only_for_inherited_levers() -> Result<()> {
    use OlalaFast as Fast;
    use TiledLever::{Attention, Scan};

    let unset = Fast::DEFAULT;
    for (fast, scan, attention) in [
        (unset, true, true),
        (Fast::XP, false, false),
        (unset.resolve(false, None, Fast::BASELINE_SCAN), false, true),
        (
            unset.resolve(false, None, Fast::BASELINE_ATTENTION_TILED),
            true,
            false,
        ),
        (
            unset.resolve(false, Some("scan,attention_tiled"), Fast::EXACT),
            false,
            false,
        ),
    ] {
        for (lever, inherited) in [(Scan, scan), (Attention, attention)] {
            assert_eq!(fast.tiled_kernel(lever, Ok(42))?, Some(42));
            let failure = Err::<(), _>(InferError::Metal("unavailable".into()));
            let result = fast.tiled_kernel(lever, failure);
            if inherited {
                assert_eq!(result?, None);
                if matches!(lever, Attention) {
                    assert_eq!(attention_kernel(fast, 128, 4), AttentionKernel::Online);
                }
            } else {
                assert!(matches!(result, Err(InferError::Metal(_))));
            }
        }
    }
    Ok(())
}

/// Shape tests only need the JSON. Opening the checkpoint would also
/// read the tensor inventory and couple routing tests to weight files.
#[cfg(test)]
fn shape_config() -> Result<OlalaConfig> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/olala_mini/config.json");
    let raw = std::fs::read(path).expect("invariant: mini configuration");
    OlalaConfig::from_json(&serde_json::from_slice(&raw).expect("invariant: valid mini JSON"))
}

#[test]
fn olala_fused_projection_layout() -> Result<()> {
    let mut c = shape_config()?;
    c.hidden = 1536;
    c.heads = 48;
    c.signal_heads = 36;
    c.head_dim = 128;
    c.tpa_rank = 4;
    let v = Layout::new(&c)?;
    assert_eq!(v.tpa, [6144, 6192, 6704, 6752]);
    assert_eq!(v.shift, [7264, 7276]);
    assert_eq!(
        [v.lambda, v.gate, v.stride, v.gated()],
        [7288, 7300, 11908, 4608]
    );
    Ok(())
}

#[test]
fn olala_bf16_upload_is_lossless_or_declined() {
    let values = [0.0, -0.0, 1.0, -2.0];
    assert_eq!(exact_bf16(&values), Some(vec![0, 0x8000, 0x3f80, 0xc000]));
    assert_eq!(exact_bf16(&[1., f32::from_bits(0x3f80_0001)]), None);
}

#[test]
fn olala_mixer_kernel_routing_golden() {
    use AttentionKernel::{Online, SoftcapBf16, SoftcapReorg};
    // Olala's Mamba state width and differential attention head geometry.
    for (mode, scan, attention) in [
        (OlalaFast::EXACT, ("olala_m_state", false), SoftcapBf16),
        (
            OlalaFast::BASELINE,
            ("olala_m_state_reorg", false),
            SoftcapReorg,
        ),
        (
            OlalaFast::BASELINE_ATTENTION,
            ("olala_m_state_reorg", false),
            Online,
        ),
        (
            OlalaFast::BASELINE_ATTENTION_TILED,
            ("olala_m_state_reorg", false),
            SoftcapReorg,
        ),
        (OlalaFast::XP, ("olala_m_state_reorg", false), Online),
        (OlalaFast::ALL, ("olala_m_state_fast", true), Online),
    ] {
        assert_eq!(mamba::scan_kernels(mode, 128), scan);
        assert_eq!(attention_kernel(mode, 128, 4), attention);
        assert_eq!(tiled_prefill(mode, 128, 4, 256), mode.attention_tiled);
        assert_eq!(tiled_prefill(mode, 128, 4, 1), None);
    }
    // The mini fixture uses a non-SIMD scan. Unsupported shapes fall back.
    assert_eq!(
        mamba::scan_kernels(OlalaFast::ALL, 16),
        ("olala_m_state_fast", false)
    );
    assert_eq!(
        mamba::scan_kernels(OlalaFast::BASELINE, 6),
        ("olala_m_state", false)
    );
    assert_eq!(attention_kernel(OlalaFast::ALL, 256, 32), SoftcapReorg);
    assert_eq!(tiled_prefill(OlalaFast::ALL, 256, 4, 256), None);
    assert_eq!(
        tiled_prefill(OlalaFast::ALL, 16, 4, 2),
        OlalaFast::ALL.attention_tiled
    );
}
