// HC combine and optional next-site norm. One threadgroup owns a stream;
// its injection reduction/sigmoid is evaluated once. Up to 4096 columns stay
// local (four values per thread), with the original 1024-thread RMS tree.
// Always materialize the residual: the next branch still needs it.
// dims.w = 0 for no next norm, 1 for full f32, 2 for per-stream inverses.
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
    if (dims.w == 2u && tid == 0u) normed[tg.y * dims.y + tg.x] = inv;
    for (uint col = tid; col < hidden; col += 1024u) {
        const float v = (values[col / 1024u] * inv) * (1.0f + norm[tg.x * hidden + col]);
        if (dims.w == 1u) normed[base + col] = v;
        // Same native bfloat cast as f32_to_bf16, with no residual rounding.
        if (write_mirror != 0u) mirror[base + col] = bfloat(v);
    }
}
