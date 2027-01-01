// Sparse FAST prefill for 16 Q heads, 2 KV heads and 512 four-token blocks.
// Based on the split-D algorithm in oMLX qsa_nax.py (Apache-2.0). Here only
// eight rows of each tensor tile are live. Keep the f32 reader's arithmetic
// and fragment permutation, but read each pair of K/V fragments in 16 bytes.
// NOTE: Keep the default shader source independent of this experiment.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;

#define UNROLL _Pragma("clang loop unroll(full)")

// A lane owns four columns in each 16-column fragment. Pair adjacent
// float4s across the two fragments, applying the same permutation to Q
// and K, then undoing it on the V side when storing the context.
template <typename Tile>
inline void store_tile(device float4* dst, thread Tile& tile, float inv) {
    UNROLL for (ushort part = 0; part < 2; ++part) {
        float4 result;
        UNROLL for (ushort j = 0; j < 4; ++j) {
            result[j] = tile[8 * part + j] * inv;
        }
        dst[part] = result;
    }
}

// NOTE: A token contains 64 aligned pairs, 32 per KV head. Both halves
// are consumed together, including on the masked causal suffix.
struct alignas(16) KvPair {
    bfloat4 part[2];
};

kernel void flash_next_qsa_onepass_bf16_kv_d256_gqa8(
    device const float4* query [[buffer(0)]],
    device const KvPair* keys [[buffer(1)]],
    device const KvPair* values [[buffer(2)]],
    device const uint* selected [[buffer(3)]],
    device float4* context [[buffer(4)]],
    constant uint& first_visible [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort side [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    // Two SIMD groups own 128 dimensions each. Lanes differing by bits
    // 0 and 3 share a head, each handling one block per 16-key fragment.
    const ushort head = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const ushort block = (lane & 1) | ((lane >> 2) & 2);
    const uint column = side * 32 + block * 2; // float4 units
    const uint q_base = (group.x * 16 + group.y * 8 + head) * 64 + column;
    const uint kv_base = group.y * 32 + column / 2; // KvPair units
    const uint visible = first_visible + group.x;
    const uint tail = visible % 4;
    const device uint* blocks = selected + group.x * 512;
    threadgroup float4 exchange[2][32][2];

    constexpr auto qk_desc = tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true, tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    tensor_ops::matmul2d<qk_desc, execution_simdgroup> qk;
    tensor_ops::matmul2d<pv_desc, execution_simdgroup> pv;
    auto q = qk.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto k = qk.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto p = pv.get_left_input_cooperative_tensor<half, bfloat, float>();
    auto v = pv.get_right_input_cooperative_tensor<half, bfloat, float>();
    using P = metal::remove_addrspace_t<decltype(p)>;
    using V = metal::remove_addrspace_t<decltype(v)>;
    auto o0 = pv.get_destination_cooperative_tensor<P, V, float>();
    auto o1 = pv.get_destination_cooperative_tensor<P, V, float>();
    auto o2 = pv.get_destination_cooperative_tensor<P, V, float>();
    auto o3 = pv.get_destination_cooperative_tensor<P, V, float>();
    UNROLL for (ushort j = 0; j < 16; ++j) {
        o0[j] = 0.0f;
        o1[j] = 0.0f;
        o2[j] = 0.0f;
        o3[j] = 0.0f;
    }
    float peak = -FLT_MAX;
    float mass = 0.0f;

#ifdef QSA_Q_HOIST
    // Keep the 32 live bf16 values per lane out of the register working set.
    // Each lane reads only its own slots, so staging needs no extra barrier.
    threadgroup bfloat4 staged_q[4][2][2][32];
    UNROLL for (ushort d = 0; d < 32; d += 8) {
        UNROLL for (ushort part = 0; part < 2; ++part) {
            staged_q[d / 8][part][side][lane] = bfloat4(query[q_base + d + part]);
        }
    }
#endif

    // Each full step consumes eight selected blocks. The last, optional
    // step sees only the causal suffix, never a 513th selection.
    for (uint start = 0; start < 512 + uint(tail != 0); start += 8) {
        const bool suffix = start == 512;
        uint offsets[4];
        UNROLL for (ushort r = 0; r < 4; ++r) {
            // K and V rows are head + {0, 8, 16, 24} within this tile.
            // Redirect padded rows to a written token even for V (0 * NaN).
            const uint token = suffix
                ? min(visible - tail + head + 8 * r, visible - 1)
                : 4 * blocks[start + 2 * r + head / 4] + head % 4;
            offsets[r] = token * 64 + kv_base;
        }
        auto dots = qk.get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(q)>, metal::remove_addrspace_t<decltype(k)>, float>();
        UNROLL for (ushort j = 0; j < 16; ++j) { dots[j] = 0.0f; }
        UNROLL for (ushort d = 0; d < 32; d += 8) {
            UNROLL for (ushort part = 0; part < 2; ++part) {
#ifdef QSA_Q_HOIST
                const bfloat4 a = staged_q[d / 8][part][side][lane];
#else
                const bfloat4 a = bfloat4(query[q_base + d + part]);
#endif
                UNROLL for (ushort j = 0; j < 4; ++j) {
                    q[8 * part + j] = a[j];
                    q[8 * part + 4 + j] = bfloat(0.0f);
                }
            }
            UNROLL for (ushort r = 0; r < 4; ++r) {
                const KvPair pair = keys[offsets[r] + d / 2];
                UNROLL for (ushort part = 0; part < 2; ++part) {
                    UNROLL for (ushort j = 0; j < 4; ++j) {
                        k[16 * part + 4 * r + j] = pair.part[part][j];
                    }
                }
            }
            qk.run(q, k, dots);
        }

        // Only exchange live rows. Both sides must finish reading before
        // the next step reuses the same 2 KiB.
        float4 scores[2];
        UNROLL for (ushort f = 0; f < 2; ++f) {
            UNROLL for (ushort j = 0; j < 4; ++j) { scores[f][j] = dots[8 * f + j]; }
            exchange[side][lane][f] = scores[f];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (ushort f = 0; f < 2; ++f) {
            scores[f] += exchange[1 - side][lane][f];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax in base 2, including the 1/sqrt(256) scale.
        float next = peak;
        UNROLL for (ushort f = 0; f < 2; ++f) {
            scores[f] *= 1.44269504089f / 16.0f;
            UNROLL for (ushort j = 0; j < 4; ++j) {
                if (suffix && 16 * f + 4 * block + j >= tail) { scores[f][j] = -FLT_MAX; }
                next = max(next, scores[f][j]);
            }
        }
        next = max(next, simd_shuffle_xor(next, ushort(1)));
        next = max(next, simd_shuffle_xor(next, ushort(8)));
        float sum = 0.0f;
        UNROLL for (ushort f = 0; f < 2; ++f) {
            scores[f] = fast::exp2(scores[f] - next);
            sum += dot(scores[f], float4(1.0f));
        }
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        const float rescale = fast::exp2(peak - next);
        mass = mass * rescale + sum;
        if (simd_any(rescale != 1.0f)) {
            UNROLL for (ushort part = 0; part < 2; ++part) {
                UNROLL for (ushort j = 0; j < 4; ++j) {
                    const ushort i = 8 * part + j;
                    o0[i] *= rescale;
                    o1[i] *= rescale;
                    o2[i] *= rescale;
                    o3[i] *= rescale;
                }
            }
        }
        peak = next;

        // Pack the high and residual FP16 pieces of P along K and
        // duplicate V there. The denominator retains the original f32 P.
        UNROLL for (ushort f = 0; f < 2; ++f) {
            UNROLL for (ushort j = 0; j < 4; ++j) {
                const half hi = half(scores[f][j]);
                p[j] = hi;
                p[8 + j] = half(scores[f][j] - float(hi));
                p[4 + j] = half(0.0f);
                p[12 + j] = half(0.0f);
            }
            UNROLL for (ushort d = 0; d < 32; d += 8) {
                UNROLL for (ushort r = 0; r < 2; ++r) {
                    const KvPair pair = values[offsets[2 * f + r] + d / 2];
                    UNROLL for (ushort part = 0; part < 2; ++part) {
                        UNROLL for (ushort j = 0; j < 4; ++j) {
                            const ushort i = 8 * part + 4 * r + j;
                            v[i] = pair.part[part][j];
                            v[16 + i] = pair.part[part][j];
                        }
                    }
                }
                if (d == 0) { pv.run(p, v, o0); }
                else if (d == 8) { pv.run(p, v, o1); }
                else if (d == 16) { pv.run(p, v, o2); }
                else { pv.run(p, v, o3); }
            }
        }
    }
    const float inv = 1.0f / mass;
    store_tile(context + q_base, o0, inv);
    store_tile(context + q_base + 8, o1, inv);
    store_tile(context + q_base + 16, o2, inv);
    store_tile(context + q_base + 24, o3, inv);
}
