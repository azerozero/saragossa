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
    constant uint4& dims [[buffer(3)]],
    device const float* inv [[buffer(4)]],
    device const float* gain [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dims.x) return;
    const uint width = dims.x * dims.y;
    const uint offset = gid.y * width;
    up += gid.y * width;
    x += gid.y * dims.x;
    if (dims.y != 4u) {
        hc_mix(normed + offset, up, x, dims.x, dims.y, gid.x);
        return;
    }
    const HcInvNorm input = {normed, inv, gain};
    float n[4], u[4];
    for (uint s = 0u; s < 4u; ++s) {
        const uint i = offset + s * dims.x + gid.x;
        n[s] = dims.z != 0u ? input[i] : normed[i];
        u[s] = up[s * dims.x + gid.x];
    }
    float acc = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        acc += (1.0f / (1.0f + exp(-u[s]))) * n[s];
    }
    x[gid.x] = acc / float(dims.y);
}

// NAX consumes the bf16 mirror directly. A declined projection still needs
// the original f32 input, with the same row blocking and reduction order.
kernel void flash_next_hc_down_inv_rows(
    device const float* h [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* partial [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& chunks [[buffer(6)]],
    constant uint2& batch [[buffer(7)]],
    device const float* inv [[buffer(8)]],
    device const float* gain [[buffer(9)]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tile [[threadgroup_position_in_grid]]
) {
    const HcInvNorm input = {h, inv, gain};
    if (batch.y != 0u) {
        hc_down_rows<4u, 4u>(input, packed, scales, biases, partial, dims, chunks,
                             batch.x, simd, lane, tile);
    } else {
        hc_down_rows<8u, 1u>(input, packed, scales, biases, partial, dims, chunks,
                             batch.x, simd, lane, tile);
    }
}

kernel void flash_next_hc_inject_inv_rows(
    device const float* h [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    constant uint& streams [[buffer(4)]],
    device const float* inv [[buffer(5)]],
    device const float* gain [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    threadgroup float shared[8];
    const HcInvNorm input = {h + tg.z * dims.x, inv + tg.z * streams, gain};
    hc_inject_partial(input, w, partial + tg.z * streams * dims.y, dims,
                      tid, lane, simd, tg.xy, shared);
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
