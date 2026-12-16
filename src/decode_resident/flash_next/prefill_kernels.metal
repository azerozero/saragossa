// FAST-only PLE and HC kernels, compiled on first multi-row FAST prefill.
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

static inline void hc_mix(
    device const float* normed, device const float* up, device float* x, uint hidden,
    uint hc, uint d
) {
    float acc = 0.0f;
    for (uint s = 0u; s < hc; ++s) {
        const uint i = s * hidden + d;
        acc += (1.0f / (1.0f + exp(-up[i]))) * normed[i];
    }
    x[d] = acc / float(hc);
}

// FAST row mix: keep the four streams in registers, retaining the scalar
// sigmoid and left-to-right accumulation of hc_mix. Other stream counts
// use the original body. Decode and the non-FAST row twin stay unchanged.
kernel void flash_next_hc_mix_rows_local_f32(
    device const float* normed [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* x [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dims.x) return;
    const uint width = dims.x * dims.y;
    normed += gid.y * width;
    up += gid.y * width;
    x += gid.y * dims.x;
    if (dims.y != 4u) {
        hc_mix(normed, up, x, dims.x, dims.y, gid.x);
        return;
    }
    float n[4], u[4];
    for (uint s = 0u; s < 4u; ++s) {
        n[s] = normed[s * dims.x + gid.x];
        u[s] = up[s * dims.x + gid.x];
    }
    float acc = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        acc += (1.0f / (1.0f + exp(-u[s]))) * n[s];
    }
    x[gid.x] = acc / float(dims.y);
}

// FAST combine and optional next-site norm. One threadgroup owns a stream;
// its injection reduction/sigmoid is evaluated once. Up to 4096 columns stay
// local (four values per thread), with the original 1024-thread RMS tree.
// Always materialize the residual: the next branch still needs it.
// dims = (hidden, hc, injection chunks, has next norm).
kernel void flash_next_hc_combine_norm_rows_f32(
    device const float* h [[buffer(0)]],
    device const float* partial [[buffer(1)]],
    device const float* f [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    device const float* norm [[buffer(5)]],
    device float* normed [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    device bfloat* mirror [[buffer(8)]],
    constant uint& write_mirror [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup float injection;
    threadgroup float sums[32];
    const uint hidden = dims.x;
    const uint base = (tg.y * dims.y + tg.x) * hidden;
    if (tid == 0u) {
        float inj = 0.0f;
        const uint p = (tg.y * dims.y + tg.x) * dims.z;
        for (uint c = 0u; c < dims.z; ++c) inj += partial[p + c];
        injection = 2.0f * (1.0f / (1.0f + exp(-(inj / float(dims.y)))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float values[4];
    float ss = 0.0f;
    for (uint col = tid; col < hidden; col += 1024u) {
        const float v = h[base + col] + injection * f[tg.y * hidden + col];
        out[base + col] = v;
        values[col / 1024u] = v;
        ss += v * v;
    }
    if (dims.w == 0u) return;
    ss = simd_sum(ss);
    if (lane == 0u) sums[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(lane < 32u ? sums[lane] : 0.0f);
    const float inv = 1.0f / sqrt(total / float(hidden) + eps);
    for (uint col = tid; col < hidden; col += 1024u) {
        const float v = (values[col / 1024u] * inv) * (1.0f + norm[tg.x * hidden + col]);
        normed[base + col] = v;
        // Same native bfloat cast as f32_to_bf16, with no residual rounding.
        if (write_mirror != 0u) mirror[base + col] = bfloat(v);
    }
}

// Standalone HC norm before the first site or after a PLE boundary. Retain
// the reference 1024-thread reduction and scalar operation order.
kernel void flash_next_hc_norm_mirror_rows_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& group [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& stride [[buffer(5)]],
    device bfloat* mirror [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[32];
    const uint base = tg.y * stride + tg.x * group;
    float ss = 0.0f;
    for (uint col = tid; col < group; col += 1024u) {
        const float v = x[base + col];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) partial[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(lane < 32u ? partial[lane] : 0.0f);
    const float inv = 1.0f / sqrt(total / float(group) + eps);
    for (uint col = tid; col < group; col += 1024u) {
        const float v = (x[base + col] * inv) * (1.0f + w[tg.x * group + col]);
        out[base + col] = v;
        mirror[base + col] = bfloat(v);
    }
}

// One SIMD group per row, four rows per threadgroup. Each lane reuses its
// input across all four outputs; the row tail is uniform within each SIMD.
// Write [rows,4,16] directly: full dot product followed by fifteen zeros.
kernel void flash_next_hc_inject_n4_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    const uint row = tg * 4u + simd;
    if (row >= rows) return;
    float4 acc = float4(0.0f);
    for (uint k = lane; k < 8192u; k += 32u) {
        const float v = float(x[row * 8192u + k]);
        acc.x += v * float(w[k]);
        acc.y += v * float(w[8192u + k]);
        acc.z += v * float(w[16384u + k]);
        acc.w += v * float(w[24576u + k]);
    }
    for (uint s = 0u; s < 4u; ++s) {
        const float product = simd_sum(acc[s]);
        if (lane < 16u) {
            partial[(row * 4u + s) * 16u + lane] = lane == 0u ? product : 0.0f;
        }
    }
}

// Row gate twin: same 256-thread tree and scalar nonlinearities as the scan.
kernel void flash_next_ple_gate_rows_f32(
    device const float* key [[buffer(0)]],
    device const float* query [[buffer(1)]],
    device const float* value [[buffer(2)]],
    device float* gated [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[256];
    const uint hidden = dims.x;
    const uint base = (tg.y * dims.y + tg.x) * hidden;
    float acc = 0.0f;
    for (uint d = tid; d < hidden; d += 256u) {
        acc += key[base + d] * query[base + d];
    }
    partial[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float dot = partial[0] / sqrt(float(hidden));
    const float sign = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
    const float g = 1.0f / (1.0f + exp(-(sqrt(max(fabs(dot), 1.0e-6f)) * sign)));
    for (uint d = tid; d < hidden; d += 256u) {
        gated[base + d] = g * value[tg.y * hidden + d];
    }
}

// The convolution is causal only within a channel. Each thread scans the
// chunk in the old row order, reading a slot before overwriting it. Optional
// captures retain every ring slot, including history from the previous chunk.
kernel void flash_next_ple_conv_add_rows_f32(
    device const float* h [[buffer(0)]],
    device const float* gated [[buffer(1)]],
    device const float* normed [[buffer(2)]],
    device float* ring [[buffer(3)]],
    device const float* conv [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint2& batch [[buffer(7)]],
    device float* captures [[buffer(8)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= dims.x) return;
    const uint width = dims.x, k = dims.y, dilation = dims.z;
    const uint span = (k - 1u) * dilation;
    for (uint r = 0u; r < batch.x; ++r) {
        const uint step = dims.w + r;
        const uint i = r * width + c;
        float acc = 0.0f;
        for (uint j = 0u; j < k; ++j) {
            const uint back = span - j * dilation;
            if (back == 0u) {
                acc += conv[c * k + j] * normed[i];
            } else if (step >= back) {
                acc += conv[c * k + j] * ring[((step - back) % span) * width + c];
            }
        }
        const float ple = gated[i] + acc * (1.0f / (1.0f + exp(-acc)));
        out[i] = h[i] + ple;
        if (span > 0u) ring[(step % span) * width + c] = normed[i];
        if (batch.y != 0u) {
            for (uint s = 0u; s < span; ++s) {
                captures[(r * span + s) * width + c] = ring[s * width + c];
            }
        }
    }
}
