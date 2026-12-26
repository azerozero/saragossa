// NOTE: Compiled after shared_u8.metal with the same math options. The first
// dispatch is the existing dense router. Recompute the rank order per routed
// tile so that selection needs neither a grid barrier nor a separate launch.
inline void pick_route(thread float& best, thread uint& id, float value, uint index) {
    if (value > best || (value == best && index < id)) {
        best = value;
        id = index;
    }
}

inline void reduce_route(thread float& value, thread uint& id) {
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        const float other = simd_shuffle_down(value, offset);
        const uint index = simd_shuffle_down(id, offset);
        pick_route(value, id, other, index);
    }
}

struct Routes {
    float values[8];
    uint ids[8];
    float winners[8];
    uint indices[8];
};

// NOTE: Match qwen4_dec_topk8_par_f32, including empty slots and -FLT_MAX.
// Only tile zero publishes the row. Every other tile reads its own local IDs.
inline uint select_route(device const float* logits, device uint* ids, device float* scores,
                         threadgroup Routes& r, uint sg, uint lane, bool publish) {
    const uint tid = sg * 32u + lane;
    const float sentinel = -3.402823466e38f;
    float mine = sentinel;
    uint id = 0xffffffffu;
    pick_route(mine, id, logits[tid], tid);
    for (uint slot = 0u; slot < 8u; ++slot) {
        float v = mine;
        uint i = id;
        reduce_route(v, i);
        if (lane == 0u) {
            r.values[sg] = v;
            r.ids[sg] = i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            v = lane < 8u ? r.values[lane] : sentinel;
            i = lane < 8u ? r.ids[lane] : 0xffffffffu;
            reduce_route(v, i);
            if (lane == 0u) {
                r.winners[slot] = v;
                r.indices[slot] = i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (id != 0xffffffffu && id == r.indices[slot]) {
            mine = sentinel;
            id = 0xffffffffu;
        }
    }
    if (publish && tid == 0u) {
        const float max_value = r.winners[0];
        float denom = 0.0f;
        for (uint slot = 0u; slot < 8u; ++slot) {
            denom += (r.indices[slot] < 256u) ? exp(r.winners[slot] - max_value) : 0.0f;
        }
        denom = max(denom, 1.0e-20f);
        for (uint slot = 0u; slot < 8u; ++slot) {
            ids[slot] = (r.indices[slot] < 256u) ? r.indices[slot] : 0u;
            scores[slot] = (r.indices[slot] < 256u) ? exp(r.winners[slot] - max_value) / denom : 0.0f;
        }
    }
    return r.indices[sg] < 256u ? r.indices[sg] : 0u;
}

// NOTE: One lane owns sixteen consecutive inputs, four lanes share scale
// and bias. Keep the masked nibbles, explicit FMAs and 512-wide blocks of
// affine_gather_{gate_up_swiglu,qmv}_fast_u4_gs64_f32_body.
inline float dot_u4(thread const float* xt, device const ushort* w) {
    #pragma METAL fp contract(off)
    float acc = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        const uint word = uint(w[i]);
        acc = fma(xt[4u * i], float(word & 0x000fu), acc);
        acc = fma(xt[4u * i + 1u], float(word & 0x00f0u), acc);
        acc = fma(xt[4u * i + 2u], float(word & 0x0f00u), acc);
        acc = fma(xt[4u * i + 3u], float(word & 0xf000u), acc);
    }
    return acc;
}

template <bool PAIR>
inline void project_u4(
    device const float* x, uint base, uint lane, uint K,
    device const ushort* w, device const bfloat* s, device const bfloat* b,
    device const ushort* up, device const bfloat* us, device const bfloat* ub,
    thread float* result, thread float* other
) {
    #pragma METAL fp contract(off)
    x += lane * 16u;
    for (uint k = 0u; k < K; k += 512u) {
        float xt[16];
        float sum = 0.0f;
        for (uint i = 0u; i < 16u; i += 4u) {
            const float x0 = x[i], x1 = x[i + 1u], x2 = x[i + 2u], x3 = x[i + 3u];
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1u] = x1 * 0.0625f;
            xt[i + 2u] = x2 * 0.00390625f;
            xt[i + 3u] = x3 * 0.000244140625f;
        }
        for (uint row = 0u; row < 4u; ++row) {
            const uint start = (base + row) * K + k + lane * 16u;
            const uint group = start / 64u;
            const float dot = dot_u4(xt, w + start / 4u);
            result[row] = fma(float(s[group]), dot, fma(sum, float(b[group]), result[row]));
            if (PAIR) {
                const float u = dot_u4(xt, up + start / 4u);
                other[row] = fma(float(us[group]), u, fma(sum, float(ub[group]), other[row]));
            }
        }
        x += 512u;
    }
}

kernel void moe_select_swiglu(
    device const float* input [[buffer(0)]],
    device const float* logits [[buffer(1)]],
    device const ushort* gate [[buffer(2)]],
    device const bfloat* gs [[buffer(3)]],
    device const bfloat* gb [[buffer(4)]],
    device const ushort* up [[buffer(5)]],
    device const bfloat* us [[buffer(6)]],
    device const bfloat* ub [[buffer(7)]],
    device const uint* shared_gate [[buffer(8)]],
    device const bfloat* sgs [[buffer(9)]],
    device const bfloat* sgb [[buffer(10)]],
    device const uint* shared_up [[buffer(11)]],
    device const bfloat* sus [[buffer(12)]],
    device const bfloat* sub [[buffer(13)]],
    device const float* dense_scalar [[buffer(14)]],
    device uint* ids [[buffer(15)]],
    device float* scores [[buffer(16)]],
    device float* hidden [[buffer(17)]],
    device float* shared_hidden [[buffer(18)]],
    device float* scalar [[buffer(19)]],
    constant uint2& dims [[buffer(20)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint row = tile.x;
    // NOTE: Keep loop bounds uniform, as in the unfused projections.
    const uint n = dims.x;
    const uint k = dims.y;
    const device float* x = input + row * k;
    threadgroup Routes routes;
    threadgroup float projected[8];
    if (tile.y < n / 4u) {
        #pragma METAL fp contract(off)
        // NOTE: Each SIMD group owns one slot, four outputs per slot.
        const uint id = select_route(logits + row * 256u, ids + row * 8u, scores + row * 8u,
                                     routes, sg, lane, tile.y == 0u);
        float g[4] = {0.0f}, u[4] = {0.0f};
        project_u4<true>(x, id * n + tile.y * 4u, lane, k, gate, gs, gb, up, us, ub, g, u);
        for (uint i = 0u; i < 4u; ++i) {
            const float a = simd_sum(g[i]);
            const float b = simd_sum(u[i]);
            if (lane == 0u) {
                // NOTE: The gather selects the f32 activation before multiplying by up.
                // Without its runtime activation branch, fast math can reassociate
                // the multiply with the division even with contraction disabled.
                volatile float activated = a / (1.0f + exp(-a));
                hidden[(row * 8u + sg) * n + tile.y * 4u + i] = activated * b;
            }
        }
    } else if (tile.y == n / 2u) {
        if (sg == 0u) {
            float acc = 0.0f;
            for (uint i = lane; i < k; i += 32u) {
                acc += x[i] * dense_scalar[i];
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                scalar[row] = acc;
            }
        }
    } else {
        // NOTE: Four independent pairs retain the wide shared_u8 grid's
        // scalar loads and f32 rounding before the SwiGLU expression.
        const bool g = (sg & 1u) == 0u;
        const uint col = (tile.y - n / 4u) * 4u + sg / 2u;
        float value[1] = {0.0f};
        shared_u8_qmv<128, 1>(x, g ? shared_gate : shared_up, g ? sgs : sus, g ? sgb : sub,
                              k, n, col, lane, value);
        const float reduced = simd_sum(value[0]);
        if (lane == 0u) {
            projected[sg] = reduced;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g && lane == 0u) {
            const float a = projected[sg];
            shared_hidden[row * n + col] = (a / (1.0f + exp(-a))) * projected[sg + 1u];
        }
    }
}

template <bool VERIFY>
kernel void moe_down_combine_impl(
    device const float* hidden [[buffer(0)]],
    device const float* shared_hidden [[buffer(1)]],
    device const ushort* down [[buffer(2)]],
    device const bfloat* ds [[buffer(3)]],
    device const bfloat* db [[buffer(4)]],
    device const uint* shared_down [[buffer(5)]],
    device const bfloat* sds [[buffer(6)]],
    device const bfloat* sdb [[buffer(7)]],
    device const uint* ids [[buffer(8)]],
    device const float* scores [[buffer(9)]],
    device const float* scalar [[buffer(10)]],
    device const float* residual [[buffer(11)]],
    device float* output [[buffer(12)]],
    constant uint4& dims [[buffer(13)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint row = tile.x;
    const uint col = tile.y * 4u;
    const uint topk = dims.x;
    threadgroup float partial[9][4];
    float value[4] = {0.0f};
    if (sg < topk) {
        const uint slot = row * topk + sg;
        project_u4<false>(hidden + slot * dims.z, ids[slot] * dims.w + col, lane, dims.z,
                          down, ds, db, nullptr, nullptr, nullptr, value, nullptr);
    } else {
        shared_u8_qmv<128, 4>(shared_hidden + row * dims.z, shared_down, sds, sdb,
                              dims.z, dims.w, col, lane, value);
    }
    for (uint i = 0u; i < 4u; ++i) {
        const float reduced = simd_sum(value[i]);
        if (lane == 0u) {
            partial[sg][i] = reduced;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u) {
        // NOTE: Keep the runtime loop bound, the original contraction policy
        // and AR's volatile store. Verify starts at the residual and has no
        // extra store between the weighted sum and the shared add.
        const uint gid = row * dims.w + col + lane;
        float acc = VERIFY ? residual[gid] : 0.0f;
        for (uint slot = 0u; slot < topk; ++slot) {
            acc += partial[slot][lane] * scores[row * topk + slot];
        }
        if (VERIFY) {
            const float scale = 1.0f / (1.0f + fast::exp(-scalar[row]));
            output[gid] = acc + partial[topk][lane] * scale;
        } else {
            volatile float routed = acc;
            const float scale = 1.0f / (1.0f + fast::exp(-scalar[row]));
            output[gid] = routed + partial[topk][lane] * scale;
        }
    }
}

// NOTE: Specialize the initial accumulator so AR starts from literal +0
// even when the compiler may discard the sign of a zero under fast math.
#define MOE_DOWN(NAME, VERIFY) \
    template [[host_name(#NAME)]] kernel void moe_down_combine_impl<VERIFY>( \
        device const float*, device const float*, device const ushort*, device const bfloat*, \
        device const bfloat*, device const uint*, device const bfloat*, device const bfloat*, \
        device const uint*, device const float*, device const float*, device const float*, \
        device float*, constant uint4&, uint, uint, uint2);
MOE_DOWN(moe_down_combine, false)
MOE_DOWN(moe_down_combine_verify, true)
