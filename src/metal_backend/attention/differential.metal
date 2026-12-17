#include <metal_stdlib>
using namespace metal;

// Round to nearest even to bf16 (`bf16_round` of the reference).
static inline float bf16r(float v) {
    uint b = as_type<uint>(v);
    b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    return as_type<float>(b);
}

// Differential combination per group (`signal − σ(λ)·noise`, attention
// outputs rounded to bf16) then gate `silu(g + bias)`, `rows.x` rows.
kernel void attention_differential_gate(
    device const float* ctx [[buffer(0)]],
    device const float* proj [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant uint2& offsets [[buffer(4)]],
    constant float& gate_bias [[buffer(5)]],
    constant uint2& rows [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint group = dims.y;
    const uint d = dims.z;
    if (gid >= rows.x * dims.w) {
        return;
    }
    // dims: (context width, group, D, output width), rows: (rows, projection width).
    const uint t = gid / dims.w;
    const uint idx = gid % dims.w;
    ctx += ulong(t) * dims.x;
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
