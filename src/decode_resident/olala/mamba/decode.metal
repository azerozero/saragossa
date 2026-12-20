// One 256-thread group per head, P=64, N=128, R=4, 32 rotated pairs.
// Only the next token sees the upstream bf16 rounding (olala_m_round).
static inline float olala_m_factor(float x, bool upstream) {
    if (!upstream) {
        return x;
    }
    const uint b = as_type<uint>(x);
    return as_type<float>((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}

kernel void olala_m_decode(
    device const float* proj [[buffer(0)]],
    device const float* b_norm [[buffer(1)]],
    device const float* c_norm [[buffer(2)]],
    device const float* b_bias [[buffer(3)]],
    device const float* c_bias [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* mimo_x [[buffer(6)]],
    device const float* mimo_z [[buffer(7)]],
    device const float* mimo_out [[buffer(8)]],
    device const float* d_skip [[buffer(9)]],
    device float* angle [[buffer(10)]],
    device const float4* k_prev [[buffer(11)]],
    device const float* x_prev [[buffer(12)]],
    device float* k_next [[buffer(13)]],
    device float* x_next [[buffer(14)]],
    device float4* ssm [[buffer(15)]],
    device float* y [[buffer(16)]],
    constant uint4& args [[buffer(17)]],
    constant float& eps [[buffer(18)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint h [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint tid = sg * 32u + lane;
    const bool previous = args.y != 0u;
    const bool upstream = args.z != 0u;
    device const float* head = proj + h * 131u;
    device const float* dyn = proj + args.x;
    threadgroup float inv[8];
    threadgroup float cs[32], sn[32];
    threadgroup float decay, beta, gamma;
    threadgroup float4 old_k[128], keys[128], queries[128];

    // Load the full 32 KiB head once. Each quartet owns a P row, each
    // lane eight float4s. Keep the indices static for register allocation.
    const uint pi = tid / 4u;
    const uint rank = lane & 3u;
    const ushort first = ushort(lane & ~3u);
    const uint col = h * 64u + pi;
    device float4* row_state = ssm + col * 32u + rank;
    float4 tile[8];
    #pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
        tile[t] = row_state[t * 4u];
    }

    // Xp accumulates each RMS in column order. In parallel another SIMD
    // group advances the unreduced angle, owned by this head alone.
    if (tid < 8u) {
        device const float* row = dyn + tid * 128u;
        float ss = 0.0f;
        #pragma unroll 8
        for (uint j = 0u; j < 128u; ++j) {
            ss += row[j] * row[j];
        }
        inv[tid] = 1.0f / sqrt(ss / 128.0f + eps);
    }
    if (sg == 1u) {
        const float dt = softplus(head[128] + dt_bias[h]);
        const uint idx = h * 32u + lane;
        const float value = angle[idx] + tanh(dyn[1024u + lane]) * dt * M_PI_F;
        angle[idx] = value;
        cs[lane] = cos(value);
        sn[lane] = sin(value);
        if (lane == 0u) {
            const float a = min(-softplus(head[129]), -1.0e-4f);
            const float trap = 1.0f / (1.0f + exp(-head[130]));
            const float alpha = exp(a * dt);
            decay = alpha;
            beta = (1.0f - trap) * dt * alpha;
            gamma = trap * dt;
        }
    }
    if (previous && tid >= 128u) {
        old_k[tid - 128u] = k_prev[h * 128u + tid - 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One thread owns both halves of a B/C pair. Keep the unrounded
    // rotated factors in aligned threadgroup storage for the recurrence.
    const uint r = tid / 64u;
    const uint i = tid % 64u;
    const uint lo = r * 128u + i;
    const uint bias = h * 512u + lo;
    const float2 gain_b = 1.0f + float2(b_norm[i], b_norm[i + 64u]);
    const float2 gain_c = 1.0f + float2(c_norm[i], c_norm[i + 64u]);
    float2 k = (float2(dyn[lo], dyn[lo + 64u]) * inv[r]) * gain_b
             + float2(b_bias[bias], b_bias[bias + 64u]);
    float2 q = (float2(dyn[lo + 512u], dyn[lo + 576u]) * inv[r + 4u]) * gain_c
             + float2(c_bias[bias], c_bias[bias + 64u]);
    if (i < 32u) {
        const float c = cs[i], s = sn[i];
        k = float2(k.x * c - k.y * s, k.x * s + k.y * c);
        q = float2(q.x * c - q.y * s, q.x * s + q.y * c);
    }
    threadgroup float* kt = (threadgroup float*)keys;
    threadgroup float* qt = (threadgroup float*)queries;
    kt[lo] = k.x;
    kt[lo + 64u] = k.y;
    qt[lo] = q.x;
    qt[lo + 64u] = q.y;
    k_next[bias] = olala_m_factor(k.x, upstream);
    k_next[bias + 64u] = olala_m_factor(k.y, upstream);

    // Each quartet owns one P row. Its lanes supply the four V factors
    // and later consume the four dots. Do not fold beta/gamma into K.
    const uint weight = (h * 4u + rank) * 64u + pi;
    const float x = head[64u + pi];
    const float mx = mimo_x[weight];
    const float v = x * mx;
    const float vp = previous ? (x_prev[col] * mx) * beta : 0.0f;
    const float vc = v * gamma;
    if (rank == 0u) {
        x_next[col] = olala_m_factor(x, upstream);
    }
    float4 prev_v, curr_v;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        prev_v[j] = simd_shuffle(vp, ushort(first + j));
        curr_v[j] = simd_shuffle(vc, ushort(first + j));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stream sixteen columns at a time through four float4 registers.
    // Exchange the updated columns, never partial sums. Each lane can
    // then accumulate its own rank's dot in exactly the Xp float4 order.
    float hq = 0.0f;
    #pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
        const uint base = t * 4u;
        const uint d = base + rank;
        float4 state = tile[t] * decay;
        if (previous) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                state += prev_v[j] * old_k[j * 32u + d];
            }
        }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            state += curr_v[j] * keys[j * 32u + d];
        }
        row_state[base] = state;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float4 a = simd_shuffle(state, ushort(first + j));
            const float4 b = queries[rank * 32u + base + j];
            hq += a.x * b.x;
            hq += a.y * b.y;
            hq += a.z * b.z;
            hq += a.w * b.w;
        }
    }
    const float o = hq + d_skip[h] * v;
    const float g = head[pi] * mimo_z[weight];
    const float term = mimo_out[weight] * o * (g * (1.0f / (1.0f + exp(-g))));
    float acc = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        acc += simd_shuffle(term, ushort(first + j));
    }
    if (rank == 0u) {
        y[col] = acc;
    }
}
