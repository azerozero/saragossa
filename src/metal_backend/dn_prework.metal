// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX, omlx/patches/qwen35_gdn_prework.py (6581c2b).
// Copyright 2025 oMLX contributors. Derived from mlx-serve's GDN_PREWORK_SOURCE.
// Changes here keep f32 activations, accept packed projections, compute
// beta/decay with V and advance the three-row convolution window in place.
//
// Copyright (c) 2026 David Dalcu
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <metal_stdlib>
using namespace metal;

inline float4 dn_sigmoid(float4 x) {
    float4 small = 1.0f / (1.0f + precise::exp(abs(x)));
    return select(1.0f - small, small, x < 0.0f);
}

// One SIMD group per logical head, four consecutive channels per lane.
// Only group.y == 0 reads the old window. It computes the first three
// tokens together before replacing its own four channels. All other
// groups read exclusively from projected QKV, so no grid fence is needed.
kernel void dn_prework(
    device const float4* qkv [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* a [[buffer(2)]],
    device const float4x4* weights [[buffer(3)]],
    device float4* history [[buffer(4)]],
    device const float* a_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]],
    device float4* conv [[buffer(7)]],
    device float4* q [[buffer(8)]],
    device float4* k [[buffer(9)]],
    device float* beta [[buffer(10)]],
    device float* decay [[buffer(11)]],
    constant uint4& dims [[buffer(12)]],
    constant uint2& strides [[buffer(13)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]
) {
    uint hk = dims.x, hv = dims.y, steps = dims.z;
    uint channel = group.x * 32 + lane;
    uint width = (2 * hk + hv) * 32;
    uint first = group.y == 0 ? 0 : group.y + 2;
    uint end = group.y == 0 ? 3 : first + 1;
    const float4x4 w = transpose(weights[channel]);
    float4 x0, x1, x2;
    if (group.y == 0) {
        x0 = history[channel];
        x1 = history[width + channel];
        x2 = history[2 * width + channel];
    } else {
        x0 = qkv[size_t(first - 3) * strides.x + channel];
        x1 = qkv[size_t(first - 2) * strides.x + channel];
        x2 = qkv[size_t(first - 1) * strides.x + channel];
    }
    for (uint t = first; t < end; ++t) {
        float4 x3 = qkv[size_t(t) * strides.x + channel];
        float4 z = x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3];
        float4 value = z * dn_sigmoid(z);
        if (group.x < 2 * hk) {
            float inv = precise::rsqrt(simd_sum(dot(value, value)) + 1.0e-6f);
            size_t base = size_t(t) * hk * 32 + channel;
            if (group.x < hk)
                q[base] = (value * inv) * 0.08838834764831845f; // 1 / sqrt(128)
            else
                k[base - hk * 32] = value * inv;
        } else {
            conv[size_t(t) * width + channel] = value;
            if (lane == 0) {
                uint h = group.x - 2 * hk;
                size_t src = size_t(t) * strides.y + h;
                size_t dst = size_t(t) * hv + h;
                float dt = a[src] + dt_bias[h];
                beta[dst] = 1.0f / (1.0f + exp(-b[src]));
                decay[dst] = exp(-exp(a_log[h]) * (dt > 20.0f ? dt : log(1.0f + exp(dt))));
            }
        }
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
    if (group.y == 0) {
        for (uint i = 0; i < 3; ++i)
            history[i * width + channel] = qkv[size_t(steps - 3 + i) * strides.x + channel];
    }
}

kernel void dn_norm_gate(
    device const float4* y [[buffer(0)]],
    device const float4* z [[buffer(1)]],
    device const float4* weights [[buffer(2)]],
    device float4* gated [[buffer(3)]],
    constant uint2& strides [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]
) {
    uint col = group.x * 32 + lane;
    size_t dst = size_t(group.y) * strides.x + col;
    float4 x = y[dst];
    float inv = precise::rsqrt(simd_sum(dot(x, x)) / 128.0f + eps);
    gated[dst] = (x * inv) * weights[lane] * dn_sigmoid(z[size_t(group.y) * strides.y + col]);
}
