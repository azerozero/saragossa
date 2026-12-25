// Single-token Olala tail. Compiled with the MoE math helpers and fast
// math disabled. Each dispatch uses 8 SIMD groups of 32 threads.
// shape = (hidden, latent, experts, top_k). All matrix offsets count
// elements, including when a losslessly stored bf16 matrix is selected.

struct OlalaRotation {
    alignas(16) float row[2048];
    ff parts[8];
    float projection;
    float radius;
    float tangent;
    float2 cs;
};

// In-place gradient -> residual in group memory. Use the same floors,
// compensated reductions and rounding as olala_geodesic_compensated.
static inline void olala_rotate(
    device const float* x, threadgroup OlalaRotation& r, uint n, float4 geo, uint tid
) {
    ff norm = {0.0f, 0.0f}, product = {0.0f, 0.0f};
    for (uint c = tid; c < n; c += 256u) {
        norm = dot_add(norm, x[c], x[c]);
        product = dot_add(product, x[c], r.row[c]);
    }
    const float norm_sq = tg_dot_sum(norm, r.parts, tid);
    const float xy = tg_dot_sum(product, r.parts, tid);
    if (tid == 0u) {
        r.projection = div_cr(xy, max(norm_sq, 1.0e-12f));
        r.radius = max(sqrt_cr(norm_sq), 1.0e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ff tangent_sq = {0.0f, 0.0f};
    for (uint c = tid; c < n; c += 256u) {
        const float g = r.row[c] - r.projection * x[c];
        r.row[c] = g;
        tangent_sq = dot_add(tangent_sq, g, g);
    }
    const float tsq = tg_dot_sum(tangent_sq, r.parts, tid);
    if (tid == 0u) {
        r.tangent = max(sqrt_cr(tsq), 1.0e-8f);
        const float theta = min(div_cr(r.tangent, r.radius), geo.w);
        r.cs = cos_sin_cr(min(div_cr(theta * geo.x + geo.y, geo.z), geo.w));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < n; c += 256u) {
        r.row[c] = x[c] * r.cs.x + div_cr(r.row[c], r.tangent) * r.radius * r.cs.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline float4 olala_weight4(device const uchar* w, ulong offset, uint bf16) {
    return bf16 ? float4(((device const bfloat4*)w)[offset / 4u])
                : ((device const float4*)w)[offset / 4u];
}

// One SIMD group per output row. Issue independent loads before the FMA
// chain. Four chunks per lane cover the latent width, sixteen the hidden
// width. A final short chunk still participates in the SIMD reduction.
template <uint CHUNKS>
static inline float olala_row_dot(
    device const uchar* w, ulong row, uint bf16, threadgroup const float* x,
    uint width, uint lane
) {
    float4 weights[CHUNKS];
    #pragma unroll
    for (uint i = 0u; i < CHUNKS; ++i) {
        const uint c = lane * 4u + i * 128u;
        if (c < width) {
            weights[i] = olala_weight4(w, row * width + c, bf16);
        }
    }
    float4 acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < CHUNKS; ++i) {
        const uint c = lane * 4u + i * 128u;
        if (c < width) {
            acc = fma(weights[i], ((threadgroup const float4*)x)[c / 4u], acc);
        }
    }
    return simd_sum((acc.x + acc.y) + (acc.z + acc.w));
}

// Each group recomputes the input rotation locally, so the down and gate
// projections can start without a grid barrier. Only group zero exports it.
kernel void olala_decode_project(
    device const float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const uchar* down [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device float* mid [[buffer(4)]],
    device float* latent [[buffer(5)]],
    device float* trace [[buffer(6)]],
    device uint* arrivals [[buffer(7)]],
    constant uint4& shape [[buffer(8)]],
    constant float4& geo [[buffer(9)]],
    constant uint& bf16 [[buffer(10)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup OlalaRotation r;
    const uint n = shape.x;
    for (uint c = tid; c < n; c += 256u) {
        r.row[c] = y[c];
    }
    if (group == 0u && tid == 0u) {
        arrivals[0] = 0u;
    }
    olala_rotate(x, r, n, geo, tid);
    if (group == 0u) {
        for (uint c = tid; c < n; c += 256u) {
            mid[c] = r.row[c];
        }
    }
    const uint row = group * 8u + sg;
    if (row < shape.y) {
        const float v = olala_row_dot<16u>(down, row, bf16, r.row, n, lane);
        if (lane == 0u) {
            latent[row] = v;
        }
    } else if (row < shape.y + shape.z) {
        const uint e = row - shape.y;
        ff v = {0.0f, 0.0f};
        for (uint c = lane; c < n; c += 32u) {
            v = dot_add(v, r.row[c], gate[e * n + c]);
        }
        v = simd_dot_sum(v);
        if (lane == 0u) {
            const float logit = v.hi + v.lo;
            trace[e] = logit;
            trace[shape.z + e] = div_cr(1.0f, 1.0f + exp_cr(-logit));
        }
    }
}

struct OlalaChoice {
    uint expert;
    float weight;
};

// SIMD group zero of each routed slice independently selects its expert.
// Consume unbiased sigmoid values in selection order. Publish sorted IDs,
// paired weights and the biased margin exactly once for the route trace.
static inline void olala_choose(
    device const float* scores, device const float* bias, device uint* ids,
    device float* weights, threadgroup OlalaChoice& route, uint count, uint k,
    float scale, uint slot, bool publish, uint lane
) {
    float candidates[8];
    for (uint i = 0u; i < 8u; ++i) {
        const uint e = i * 32u + lane;
        candidates[i] = e < count ? scores[e] + bias[e] : -INFINITY;
    }
    uint chosen[8];
    float sum = 0.0f;
    float threshold = 0.0f;
    float margin = INFINITY;
    const uint rounds = publish ? min(k + 1u, count) : k;
    for (uint j = 0u; j < rounds; ++j) {
        float best = -INFINITY;
        uint index = 0xffffffffu;
        for (uint i = 0u; i < 8u; ++i) {
            if (candidates[i] > best) {
                best = candidates[i];
                index = i * 32u + lane;
            }
        }
        const float top = simd_max(best);
        const uint winner = simd_min(best == top ? index : 0xffffffffu);
        const uint e = winner < count ? winner : 0u;
        if (j == k) {
            margin = threshold - top;
        } else {
            chosen[j] = e;
            sum += scores[e];
            threshold = top;
            if ((e & 31u) == lane) {
                candidates[e >> 5] = -INFINITY;
            }
        }
    }
    sum += 1.0e-20f;
    if (lane == 0u) {
        route.expert = chosen[slot];
        route.weight = div_cr(scores[chosen[slot]], sum) * scale;
        if (publish) {
            weights[k] = margin;
        }
    }
    if (publish && lane < k) {
        const uint e = chosen[lane];
        uint rank = 0u;
        for (uint j = 0u; j < k; ++j) {
            rank += uint(chosen[j] < e);
        }
        ids[rank] = e;
        weights[rank] = div_cr(scores[e], sum) * scale;
    }
}

// One group owns a slice of the intermediate width. Keep its activation
// local and overwrite a unique row of weighted partials on every decode.
template <uint SLICE, uint CHUNKS>
static inline void olala_expert_slice(
    device const uchar* w_in, device const uchar* w_out, uint in_bf16, uint out_bf16,
    threadgroup const float* x, threadgroup float* h, device float* dst,
    uint width, uint inter, uint expert, float weight, uint start, uint tid, uint sg, uint lane
) {
    const ulong base = ulong(expert) * inter;
    for (uint i = sg; i < SLICE; i += 8u) {
        const float v = olala_row_dot<CHUNKS>(w_in, base + start + i, in_bf16, x, width, lane);
        if (lane == 0u) {
            const float a = max(v, 0.0f);
            h[i] = a * a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < width; c += 256u) {
        const ulong row = (ulong(expert) * width + c) * inter + start;
        float4 v = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < SLICE; i += 4u) {
            v = fma(olala_weight4(w_out, row + i, out_bf16),
                    ((threadgroup const float4*)h)[i / 4u], v);
        }
        const float partial = (v.x + v.y) + (v.z + v.w);
        dst[c] = partial * weight;
    }
}

kernel void olala_decode_experts(
    device const float* mid [[buffer(0)]],
    device const float* latent [[buffer(1)]],
    device const float* trace [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const uchar* w_in [[buffer(4)]],
    device const uchar* w_out [[buffer(5)]],
    device const uchar* fc1 [[buffer(6)]],
    device const uchar* fc2 [[buffer(7)]],
    device float* routed_parts [[buffer(8)]],
    device float* shared_parts [[buffer(9)]],
    device uint* ids [[buffer(10)]],
    device float* weights [[buffer(11)]],
    constant uint4& shape [[buffer(12)]],
    constant uint2& inter [[buffer(13)]],
    constant uint4& bf16 [[buffer(14)]],
    constant float& scale [[buffer(15)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 input4[512];
    threadgroup float4 activation4[8];
    threadgroup OlalaChoice route;
    threadgroup float* x = (threadgroup float*)input4;
    threadgroup float* h = (threadgroup float*)activation4;
    const uint slices = inter.x / 32u;
    const uint routed_groups = slices * shape.w;
    if (group < routed_groups) {
        for (uint c = tid; c < shape.y; c += 256u) {
            x[c] = latent[c];
        }
        if (sg == 0u) {
            olala_choose(trace + shape.z, bias, ids, weights, route, shape.z, shape.w,
                         scale, group / slices, group == 0u, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        olala_expert_slice<32u, 4u>(w_in, w_out, bf16.x, bf16.x, x, h,
                                    routed_parts + ulong(group) * shape.y, shape.y, inter.x,
                                    route.expert, route.weight, (group % slices) * 32u, tid, sg, lane);
    } else {
        for (uint c = tid; c < shape.x; c += 256u) {
            x[c] = mid[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint slice = group - routed_groups;
        olala_expert_slice<16u, 16u>(fc1, fc2, bf16.y, bf16.z, x, h,
                                     shared_parts + ulong(slice) * shape.x, shape.x, inter.y,
                                     0u, 1.0f, slice * 16u, tid, sg, lane);
    }
}

// Each group owns 32 adjacent channels. Rows are in (selection rank, slice)
// order for routed experts and slice order for the shared expert. Each SIMD
// group reads every eighth row, then a fixed tree combines the eight sums.
kernel void olala_decode_reduce(
    device const float* routed_parts [[buffer(0)]],
    device const float* shared_parts [[buffer(1)]],
    device float* routed [[buffer(2)]],
    device float* shared_out [[buffer(3)]],
    constant uint4& shape [[buffer(4)]],
    constant uint2& counts [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sums[8][32];
    const uint split = (shape.y + 31u) / 32u;
    const bool is_routed = group < split;
    const uint c = (is_routed ? group : group - split) * 32u + lane;
    const uint width = is_routed ? shape.y : shape.x;
    const uint count = is_routed ? counts.x : counts.y;
    device const float* parts = is_routed ? routed_parts : shared_parts;
    float sum = 0.0f;
    if (c < width) {
        for (uint i = sg; i < count; i += 8u) {
            sum += parts[ulong(i) * width + c];
        }
    }
    sums[sg][lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && c < width) {
        const float a = (sums[0][lane] + sums[1][lane]) + (sums[2][lane] + sums[3][lane]);
        const float b = (sums[4][lane] + sums[5][lane]) + (sums[6][lane] + sums[7][lane]);
        device float* dst = is_routed ? routed : shared_out;
        dst[c] = a + b;
    }
}

// Each group publishes eight output rows. Only the last arrival reads the
// complete gradient. No group spins or depends on concurrent residency.
kernel void olala_decode_finish(
    device const float* mid [[buffer(0)]],
    device const float* routed [[buffer(1)]],
    device const uchar* up [[buffer(2)]],
    device const float* shared_out [[buffer(3)]],
    coherent(device) device float* grad [[buffer(4)]],
    device atomic_uint* arrivals [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant uint4& shape [[buffer(7)]],
    constant float4& geo [[buffer(8)]],
    constant uint& bf16 [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]],
    uint grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup OlalaRotation r;
    threadgroup uint last;
    for (uint c = tid; c < shape.y; c += 256u) {
        r.row[c] = routed[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = group * 8u + sg;
    if (row < shape.x) {
        const float v = olala_row_dot<4u>(up, row, bf16, r.row, shape.y, lane);
        if (lane == 0u) {
            grad[row] = shared_out[row] + v;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        last = uint(atomic_fetch_add_explicit(arrivals, 1u, memory_order_relaxed) == grid - 1u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (last == 0u) {
        return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (uint c = tid; c < shape.x; c += 256u) {
        r.row[c] = grad[c];
    }
    olala_rotate(mid, r, shape.x, geo, tid);
    for (uint c = tid; c < shape.x; c += 256u) {
        out[c] = r.row[c];
    }
}
