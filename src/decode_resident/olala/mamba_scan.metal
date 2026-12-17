#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// One SIMD group owns two adjacent rows of a head's [P, 128] state.
// For the recurrence, lane l owns columns 4l..4l+3 of BOTH rows.
// For the epilogue, the same 32 lanes own (4 times, 2 rows, 4 ranks).
// Thus the dots reuse Q, both trapezoid terms reuse K, and each gate
// is evaluated once. No shared-memory exchange or state checkpoints.
kernel void olala_m_scan_tiled(
    device const float* proj [[buffer(0)]],
    device const float* coef [[buffer(1)]],
    device const float4* q [[buffer(2)]],
    device const float4* k [[buffer(3)]],
    device const float2* x [[buffer(4)]],
    device const float4* k_prev [[buffer(5)]],
    device const float2* x_prev [[buffer(6)]],
    device const float2* mimo_x [[buffer(7)]],
    device const float* mimo_z [[buffer(8)]],
    device const float* mimo_out [[buffer(9)]],
    device const float* d_skip [[buffer(10)]],
    device float4* ssm [[buffer(11)]],
    device float* y [[buffer(12)]],
    constant uint4& dims [[buffer(13)]],
    constant uint4& rows [[buffer(14)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint h = tg.y;
    const uint p = dims.x;
    const uint pi = tg.x * 8u + sg * 2u;
    const uint heads = rows.z;
    const uint col = h * p + pi;
    const uint kn = h * 4u * 32u + lane;
    const ulong width = ulong(heads) * p;
    const ulong k_stride = ulong(heads) * 4u * 32u;
    device float4* state = ssm + col * 32u + lane;
    float4 s0 = state[0], s1 = state[32];
    float2 mx[4];
    float4 last_k[4];
    float2 last_x = float2(0.0f);
    if (dims.w != 0u) {
        last_x = x_prev[col / 2u];
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        mx[r] = mimo_x[((h * 4u + r) * p + pi) / 2u];
        last_k[r] = dims.w != 0u ? k_prev[kn + r * 32u] : float4(0.0f);
    }

    const uint rank = lane & 3u;
    const uint side = (lane >> 2u) & 1u;
    const uint weight = (h * 4u + rank) * p + pi + side;
    // Keep every access to the rolling rank arrays statically indexed.
    const float gate_mx = mimo_x[weight / 2u][side];
    for (uint base = 0u; base < rows.x; base += 4u) {
        const uint own = base + (lane >> 3u);
        const uint end = min(base + 4u, rows.x);
        float hq = 0.0f;
        float v = 0.0f;
        for (uint t = base; t < end; ++t) {
            device const float* co = coef + (ulong(t) * heads + h) * 3u;
            const float2 xt = x[(ulong(t) * width + col) / 2u];
            s0 *= co[0];
            s1 *= co[0];
            // Only absolute position zero lacks a predecessor. The rolling
            // pair survives the tile boundary and is seeded from the cache
            // (including any upstream rounding) at the dispatch boundary.
            if (t != 0u || dims.w != 0u) {
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    const float2 b = (last_x * mx[r]) * co[1];
                    s0 += b.x * last_k[r];
                    s1 += b.y * last_k[r];
                }
            }
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                last_k[r] = k[ulong(t) * k_stride + kn + r * 32u];
                const float2 g = (xt * mx[r]) * co[2];
                s0 += g.x * last_k[r];
                s1 += g.y * last_k[r];
            }
            last_x = xt;

            // All lanes participate even for a short final tile.
            float4 dots0, dots1;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float4 qr = q[ulong(t) * k_stride + kn + r * 32u];
                dots0[r] = simd_sum(dot(s0, qr));
                dots1[r] = simd_sum(dot(s1, qr));
            }
            if (own == t) {
                hq = side == 0u ? dots0[rank] : dots1[rank];
                v = xt[side] * gate_mx;
            }
        }

        float term = 0.0f;
        if (own < end) {
            const float z = proj[ulong(own) * rows.y + h * (2u * p + 3u) + pi + side];
            const float g = z * mimo_z[weight];
            const float o = hq + d_skip[h] * v;
            term = mimo_out[weight] * o * (g * (1.0f / (1.0f + exp(-g))));
        }
        // Keep the four-rank sum in order. Never shuffle from an inactive lane.
        const ushort first = ushort(lane & ~3u);
        float acc = simd_shuffle(term, first);
        acc += simd_shuffle(term, ushort(first + 1u));
        acc += simd_shuffle(term, ushort(first + 2u));
        acc += simd_shuffle(term, ushort(first + 3u));
        if (rank == 0u && own < end) {
            y[ulong(own) * width + col + side] = acc;
        }
    }
    state[0] = s0;
    state[32] = s1;
}
