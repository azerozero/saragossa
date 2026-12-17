#include <metal_stdlib>
using namespace metal;

// One SIMD group per query head, grouped by KV head for L1 reuse. As in
// Olala's original online kernel, a lane scores one of 32 positions and
// broadcasts its weight. For V, lanes own contiguous groups of four channels
// (one bfloat4 per lane at D=128, two at D=256).
kernel void attention_online_bf16(
    device const float4* q [[buffer(0)]],
    device const bfloat4* keys [[buffer(1)]],
    device const bfloat4* values [[buffer(2)]],
    device float* partial [[buffer(3)]],
    device float4* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint4& ring [[buffer(6)]],
    constant float2& scale_cap [[buffer(7)]],
    threadgroup float4* queries [[threadgroup(0)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    // dims = (q heads, KV heads, D, splits), ring = (pos0, lookback, capacity, _).
    const uint heads = dims.x;
    const uint kv = dims.y;
    const uint vectors = dims.z / 4u;
    const uint splits = dims.w;
    const uint p = ring.x + tg.y;
    const uint count = min(p, ring.y) + 1u;
    const uint first = p + 1u - count;
    const uint chunk = (count - 1u) / splits + 1u;
    const uint begin = tg.z * chunk;
    const uint len = min(chunk, count - min(begin, count));
    const uint head = tg.x * (heads / kv) + sg;
    const ulong row = (ulong(tg.y) * heads + head) * vectors;
    threadgroup float4* qs = queries + sg * vectors;
    for (uint c = lane; c < vectors; c += 32u) {
        qs[c] = q[row + c];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float cap = scale_cap.y;
    const float scale = cap > 0.0f ? scale_cap.x / cap : scale_cap.x;
    float4 acc0 = 0.0f, acc1 = 0.0f;
    float m = -INFINITY, l = 0.0f;
    // Only the start needs a modulo. A visible range wraps at most once.
    uint slot = (first + begin) % ring.z;
    for (uint base = 0u; base < len;) {
        const uint n = min(32u, len - base);
        const uint until_wrap = ring.z - slot;
        float sc = -INFINITY;
        if (lane < n) {
            const uint k = lane < until_wrap ? slot + lane : lane - until_wrap;
            device const bfloat4* kh = keys + (ulong(k) * kv + tg.x) * vectors;
            float4 dot4 = 0.0f;
            for (uint c = 0u; c < vectors; ++c) {
                dot4 += qs[c] * float4(kh[c]);
            }
            sc = (dot4.x + dot4.y + dot4.z + dot4.w) * scale;
            if (cap > 0.0f) {
                sc = tanh(sc) * cap;
            }
        }
        const float m_new = max(m, simd_max(sc));
        const float corr = exp(m - m_new);
        const float e = lane < n ? exp(sc - m_new) : 0.0f;
        l = l * corr + simd_sum(e);
        acc0 *= corr;
        acc1 *= corr;
        for (uint j = 0u; j < n; ++j) {
            const float w = simd_shuffle(e, ushort(j));
            const uint v = j < until_wrap ? slot + j : j - until_wrap;
            const ulong offset = (ulong(v) * kv + tg.x) * vectors + lane;
            if (lane < vectors) {
                acc0 += w * float4(values[offset]);
            }
            if (lane + 32u < vectors) {
                acc1 += w * float4(values[offset + 32u]);
            }
        }
        m = m_new;
        slot = n < until_wrap ? slot + n : n - until_wrap;
        base += n;
    }
    if (splits == 1u) {
        if (lane < vectors) { out[row + lane] = acc0 / l; }
        if (lane + 32u < vectors) { out[row + lane + 32u] = acc1 / l; }
        return;
    }
    // Decode only. Pad (max, sum) to keep the accumulators float4-aligned.
    device float* part = partial + (ulong(head) * splits + tg.z) * (dims.z + 4u);
    if (lane == 0u) {
        part[0] = m;
        part[1] = l;
    }
    device float4* acc = (device float4*)(part + 4u);
    if (lane < vectors) { acc[lane] = acc0; }
    if (lane + 32u < vectors) { acc[lane + 32u] = acc1; }
}

// As in resident two-pass SDPA, reduce split statistics across SIMD lanes.
// The final group of splits can be ragged. Each SIMD group covers 32 channels.
kernel void attention_online_merge(
    device const float* partial [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint4& dims [[buffer(2)]],
    uint c [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    const uint d = dims.z;
    const uint splits = dims.w;
    const uint stride = d + 4u;
    device const float* part = partial + ulong(head) * splits * stride;
    float m = -INFINITY;
    for (uint s = lane; s < splits; s += 32u) {
        m = max(m, part[s * stride]);
    }
    m = simd_max(m);
    float l = 0.0f, acc = 0.0f;
    for (uint base = 0u; base < splits; base += 32u) {
        const uint s = base + lane;
        const float sum = s < splits ? part[s * stride + 1u] : 0.0f;
        const float w = sum > 0.0f ? exp(part[s * stride] - m) : 0.0f;
        l += sum * w;
        for (uint j = 0u; j < min(32u, splits - base); ++j) {
            const float factor = simd_shuffle(w, ushort(j));
            if (c < d) {
                acc += part[(base + j) * stride + 4u + c] * factor;
            }
        }
    }
    l = simd_sum(l);
    if (c < d) { out[ulong(head) * d + c] = acc / l; }
}
