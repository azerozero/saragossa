// One group owns 32 down rows and one of the eight K slices. Each slice
// spans half a stream. Recompute that stream's RMS locally so no group has
// to wait for another group, even when the previous residual is captured.
// dims = (hidden, rank, combine, unused). Keep the 1024-lane norm tree.
kernel void flash_next_hc_boundary_down(
    device const float* h [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* down [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    device const float* injection [[buffer(6)]],
    device const float* f [[buffer(7)]],
    device float* residual [[buffer(8)]],
    device const float* norm [[buffer(9)]],
    device float* normed [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint3 tile [[threadgroup_position_in_grid]]
) {
    threadgroup float gain;
    threadgroup float sums[32];
    threadgroup float slice[1280];
    const uint hidden = dims.x;
    // A grid plane owns one token. All projections and gains stay shared.
    const uint offset = tile.z * 4u * hidden;
    h += offset;
    residual += offset;
    normed += offset;
    down += tile.z * dims.y * 8u;
    injection += tile.z * 4u * 16u;
    f += tile.z * hidden;
    const uint stream = tile.x / 2u;
    const uint base = stream * hidden;
    const uint length = hidden / 2u;
    const uint start = (tile.x % 2u) * length;
    if (dims.z != 0u) {
        if (tid == 0u) {
            float inj = 0.0f;
            for (uint c = 0u; c < 16u; ++c) inj += injection[stream * 16u + c];
            gain = 2.0f * (1.0f / (1.0f + exp(-(inj / 4.0f))));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float values[3];
    float ss = 0.0f;
    for (uint col = tid; col < hidden; col += 1024u) {
        const float v = dims.z != 0u ? h[base + col] + gain * f[col] : h[base + col];
        values[col / 1024u] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) sums[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(sums[lane]);
    const float inv = 1.0f / sqrt(total / float(hidden) + eps);
    for (uint col = tid; col < hidden; col += 1024u) {
        if (col >= start && col < start + length) {
            const float v = values[col / 1024u];
            const float n = (v * inv) * (1.0f + norm[base + col]);
            slice[col - start] = n;
            // Exactly one writer per column. Other tiles only read h and f.
            if (tile.y == 0u) {
                if (dims.z != 0u) residual[base + col] = v;
                normed[base + col] = n;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // hc_down_partial: one SIMD group per (row, chunk), same words per lane.
    const uint row = tile.y * 32u + simd;
    const uint first = tile.x * (length / 4u);
    float acc = 0.0f;
    for (uint w = lane; w < length / 4u; w += 32u) {
        const uint word = packed[row * hidden + first + w];
        const uint affine = row * (hidden / 16u) + (first + w) / 16u;
        const float scale = scales[affine];
        const float bias = biases[affine];
        for (uint k = 0u; k < 4u; ++k) {
            const float q = float((word >> (8u * k)) & 0xffu);
            acc += slice[w * 4u + k] * ((q * scale) + bias);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) down[row * 8u + tile.x] = acc;
}

// Only the up QMV uses the matmul library's math mode. Both supported ranks
// occupy just the tail of affine_qmv_fast_u8_gs64_align64_f32. Map the four
// rows to the same column of different streams, retaining the lane sequence.
static inline float hc_boundary_up_row(
    threadgroup const float* low, device const uint* packed, device const bfloat* scales,
    device const bfloat* biases, uint rank, uint row, uint lane
) {
#ifdef HC_FAST_UP
#pragma METAL fp math_mode(fast)
#endif
    float accum = 0.0f;
    for (uint word = 0u; word < 4u; ++word) {
        const uint w = word * 32u + lane;
        const uint col = w * 4u;
        if (col >= rank) continue;
        const uint q = packed[row * (rank / 4u) + w];
        const uint group = row * (rank / 64u) + col / 64u;
        const float scale = scales[group];
        const float bias = biases[group];
        accum += low[col] * ((float(q & 0xffu) * scale) + bias);
        accum += low[col + 1u] * ((float((q >> 8u) & 0xffu) * scale) + bias);
        accum += low[col + 2u] * ((float((q >> 16u) & 0xffu) * scale) + bias);
        accum += low[col + 3u] * ((float((q >> 24u) & 0xffu) * scale) + bias);
    }
    float result = 0.0f;
    result += accum;
    return simd_sum(result);
}

// Grid: hidden/16 groups plus 32 groups for injection (none on the mixer).
// Injection moves to this dispatch: all readers of the previous injection
// have finished, so the existing scratch can be overwritten without a race.
kernel void flash_next_hc_boundary_mix(
    device const float* down [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* x [[buffer(4)]],
    constant uint2& dims [[buffer(5)]],
    device const float* normed [[buffer(6)]],
    device const float* inject_w [[buffer(7)]],
    device float* injection [[buffer(8)]],
    device float* low_out [[buffer(9)]],
    device float* up [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]
) {
    threadgroup float low[320];
    const uint hidden = dims.x;
    const uint rank = dims.y;
    const uint tile = group.x;
    const uint token = group.y;
    down += token * rank * 8u;
    normed += token * 4u * hidden;
    injection += token * 4u * 16u;
    low_out += token * rank;
    up += token * 4u * hidden;
    x += token * hidden;
    if (tile >= hidden / 16u) {
        // Both 256-thread halves reach the same barrier in hc_inject_partial.
        const uint half_id = tid / 256u;
        const uint index = (tile - hidden / 16u) * 2u + half_id;
        hc_inject_partial(normed, inject_w, injection, uint2(hidden * 4u, 16u),
                          tid % 256u, lane, simd % 8u, uint2(index % 16u, index / 16u),
                          low + half_id * 8u);
        return;
    }
    if (tid < rank) {
        float sum = 0.0f;
        for (uint c = 0u; c < 8u; ++c) sum += down[tid * 8u + c];
        const float v = sum / 4.0f;
        low[tid] = v * (1.0f / (1.0f + exp(-v)));
        if (tile == 0u) low_out[tid] = low[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d = tile * 16u + simd;
    float acc = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        const uint i = s * hidden + d;
        const float value = hc_boundary_up_row(low, packed, scales, biases, rank, i, lane);
        if (lane == 0u) {
            up[i] = value;
            acc += (1.0f / (1.0f + exp(-value))) * normed[i];
        }
    }
    if (lane == 0u) x[d] = acc / 4.0f;
}
