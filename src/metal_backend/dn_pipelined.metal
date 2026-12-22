// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX, omlx/custom_kernels/attention/gated_delta.py (6581c2b).
// Copyright 2025 oMLX contributors. Changes here use f32 strided conv rows,
// in-place state and a single sequence, with no runtime source generation.
#include <metal_stdlib>
using namespace metal;

namespace dn {
constant constexpr uint tokens = 12;
constant constexpr uint rows = 16;

struct Tile {
    float4 k[tokens][32];
    float4 q[tokens][32];
    float v[tokens][rows];
    float2 gates[tokens];
    float y[tokens][rows];
};

// Each of the four SIMD groups fetches three Q/K rows. The first 48
// threads also stage one float4 of V, the first 12 the two scalar gates.
struct Fetch {
    float4 k[3], q[3];
    float4 v;
    float2 gates;
};

inline void fetch(thread Fetch& block, uint start, uint count, uint tid,
                  device const float4* k, device const float4* q,
                  device const float4* v, device const float* beta,
                  device const float* decay, uint key_stride,
                  uint conv_stride, uint heads) {
    for (uint j = 0; j < 3; ++j) {
        uint t = tid / 32 + j * 4;
        if (t < count) {
            size_t i = size_t(start + t) * key_stride + tid % 32;
            block.k[j] = k[i];
            block.q[j] = q[i];
        }
    }
    if (tid < count * 4)
        block.v = v[size_t(start + tid / 4) * conv_stride + tid % 4];
    if (tid < count) {
        size_t i = size_t(start + tid) * heads;
        block.gates = float2(decay[i], beta[i]);
    }
}

struct Step {
    float4 k[4];
    float2 gates;
    float v;
};

inline void load_step(thread Step& next, threadgroup const Tile& tile,
                      uint t, uint row, uint lane) {
    for (uint i = 0; i < 4; ++i)
        next.k[i] = tile.k[t][lane + 8 * i];
    next.gates = tile.gates[t];
    next.v = tile.v[t][row];
}

// Scatter four independent sums to even lanes. The XOR tree never
// crosses an eight-lane row, and agrees with the scalar tail tree.
inline void flush4(threadgroup Tile& tile, float4 sums, uint t, uint row, uint lane) {
    bool hi = (lane & 4) != 0, odd = (lane & 2) != 0;
    float a = hi ? sums.z : sums.x;
    float b = hi ? sums.w : sums.y;
    a += simd_shuffle_xor(hi ? sums.x : sums.z, 4);
    b += simd_shuffle_xor(hi ? sums.y : sums.w, 4);
    float y = odd ? b : a;
    y += simd_shuffle_xor(odd ? a : b, 2);
    y += simd_shuffle_xor(y, 1);
    if ((lane & 1) == 0) tile.y[t + lane / 2][row] = y;
}

inline void flush1(threadgroup Tile& tile, float y, uint t, uint row, uint lane) {
    y += simd_shuffle_xor(y, 4);
    y += simd_shuffle_xor(y, 2);
    y += simd_shuffle_xor(y, 1);
    if (lane == 0) tile.y[t][row] = y;
}

// Full tiles keep four pending Q dots. The tail has one pending dot.
// Load the next operands before the K dot and overlap its dependency
// chain with the preceding output reduction.
template <bool full>
inline void advance(threadgroup Tile& tile, thread float4* state, thread Step& next,
                    thread float4& sums, uint t, uint count, uint row, uint lane) {
    Step cur = next;
    if (t + 1 < count) load_step(next, tile, t + 1, row, lane);
    float2 p = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        state[i] *= cur.gates.x;
        p = fma(state[i].xy, cur.k[i].xy, p);
        p = fma(state[i].zw, cur.k[i].zw, p);
    }
    if (full) {
        if (t && t % 4 == 0) flush4(tile, sums, t - 4, row, lane);
    } else if (t) {
        flush1(tile, sums.x, t - 1, row, lane);
    }
    float prediction = p.x + p.y;
    prediction += simd_shuffle_xor(prediction, 4);
    prediction += simd_shuffle_xor(prediction, 2);
    prediction += simd_shuffle_xor(prediction, 1);
    float delta = (cur.v - prediction) * cur.gates.y;
    float2 o = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        float4 q = tile.q[t][lane + 8 * i];
        state[i] = fma(cur.k[i], float4(delta), state[i]);
        o = fma(state[i].xy, q.xy, o);
        o = fma(state[i].zw, q.zw, o);
    }
    sums[full ? t % 4 : 0] = o.x + o.y;
}
} // namespace dn

kernel void dn_pipelined(
    device const float4* conv [[buffer(0)]],
    device const float4* q [[buffer(1)]],
    device const float4* k [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* decay [[buffer(4)]],
    device float4* ssm [[buffer(5)]],
    device float4* y [[buffer(6)]],
    constant uint4& dims [[buffer(7)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]
) {
    using namespace dn;
    const uint steps = dims.x, hk = dims.y, hv = dims.z;
    const uint head = group.y, kh = head / (hv / hk);
    // NOTE: Each eight-lane reduction must stay within one SIMD group.
    const uint row = sg * 4 + simd_lane / 8, lane = simd_lane % 8;
    const uint tid = sg * 32 + simd_lane;
    const uint v0 = head * 32 + group.x * 4; // float4 offset within V
    const uint key_stride = hk * 32, conv_stride = 2 * key_stride + hv * 32;
    const device float4* v = conv + 2 * key_stride + v0;
    device float4* s = ssm + size_t(4 * v0 + row) * 32 + lane;
    float4 state[4];
    for (uint i = 0; i < 4; ++i) state[i] = s[8 * i];

    threadgroup Tile tile;
    Fetch block;
    fetch(block, 0, min(tokens, steps), tid, k + kh * 32, q + kh * 32,
          v, beta + head, decay + head, key_stride, conv_stride, hv);
    for (uint start = 0; start < steps; start += tokens) {
        uint count = min(tokens, steps - start);
        for (uint j = 0; j < 3; ++j) {
            uint t = tid / 32 + j * 4;
            if (t < count) {
                tile.k[t][tid % 32] = block.k[j];
                tile.q[t][tid % 32] = block.q[j];
            }
        }
        if (tid < count * 4)
            for (uint i = 0; i < 4; ++i) tile.v[tid / 4][4 * (tid % 4) + i] = block.v[i];
        if (tid < count) tile.gates[tid] = block.gates;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (steps - start > tokens)
            fetch(block, start + tokens, min(tokens, steps - start - tokens), tid,
                  k + kh * 32, q + kh * 32, v, beta + head, decay + head,
                  key_stride, conv_stride, hv);
        Step next;
        load_step(next, tile, 0, row, lane);
        float4 sums = 0.0f;
        if (count == tokens) {
            #pragma clang loop unroll(full)
            for (uint t = 0; t < tokens; ++t)
                advance<true>(tile, state, next, sums, t, tokens, row, lane);
            flush4(tile, sums, tokens - 4, row, lane);
        } else {
            for (uint t = 0; t < count; ++t)
                advance<false>(tile, state, next, sums, t, count, row, lane);
            flush1(tile, sums.x, count - 1, row, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < count * 4) {
            uint t = tid / 4, c = 4 * (tid % 4);
            y[size_t(start + t) * (hv * 32) + v0 + tid % 4] =
                float4(tile.y[t][c], tile.y[t][c+1], tile.y[t][c+2], tile.y[t][c+3]);
        }
        // Only Q/K/V and gates are overwritten before the next barrier.
    }
    for (uint i = 0; i < 4; ++i) s[8 * i] = state[i];
}
