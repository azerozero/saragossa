
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

static inline float dot4_u8_affine(uint packed_word, float4 x, float scale, float bias) {
    const float4 lanes = float4(
        float(packed_word & 0x000000ffu),
        float((packed_word >> 8u) & 0x000000ffu),
        float((packed_word >> 16u) & 0x000000ffu),
        float((packed_word >> 24u) & 0x000000ffu)
    );
    return dot(x, lanes * scale + float4(bias));
}

// Reciprocals 8^-i = 2^-3i (i=0..7), all exact in f32 (powers of 2).
// Pre-scaling the activation by 8^-i lets the u3 code be extracted with a plain mask
// `pack & (0x07<<3i)` (= 8^i·code) without the per-value/row `>>3i` shift: the
// product has a mantissa identical to `xt*float((pack>>3i)&7)` (same bits), like
// the /16 pre-scale of the u4 kernel. Amortized over the 4 rows of the simdgroup.
constant float u3_inv_scale[8] = {
    1.0f, 0.125f, 0.015625f, 1.953125e-3f,
    2.44140625e-4f, 3.0517578125e-5f, 3.814697265625e-6f, 4.76837158203125e-7f
};

// A quad covers 4 u3 packs, i.e. exactly 3 aligned u32 words. Each active
// lane loads one word, then register sharing rebuilds its 24 bits.
static inline uint load_u3x8_pack24(const device uint* words, uint simd_lid) {
    const uint quad_lid = simd_lid & 3u;
    const uint quad_word = (simd_lid >> 2u) * 3u + quad_lid;
    const uint word = quad_lid < 3u ? words[quad_word] : 0u;
    const uint previous = quad_shuffle_up(word, 1u);
    uint pack24 = 0u;
    switch (quad_lid) {
        case 0u:
            pack24 = word;
            break;
        case 1u:
            pack24 = (previous >> 24u) | (word << 8u);
            break;
        case 2u:
            pack24 = (previous >> 16u) | (word << 16u);
            break;
        default:
            pack24 = previous >> 8u;
            break;
    }
    return pack24 & 0x00ffffffu;
}

// Both half-blocks keep the historical distribution of 8 values per lane.
// The uint2 shares their shuffle without changing the floating-point order of the products.
static inline uint2 load_u3x16_pack24(
    const device uint* words0,
    const device uint* words1,
    uint simd_lid
) {
    const uint quad_lid = simd_lid & 3u;
    const uint quad_word = (simd_lid >> 2u) * 3u + quad_lid;
    const uint2 words = quad_lid < 3u
        ? uint2(words0[quad_word], words1[quad_word])
        : uint2(0u);
    const uint2 previous = quad_shuffle_up(words, 1u);
    uint2 packs = uint2(0u);
    switch (quad_lid) {
        case 0u:
            packs = words;
            break;
        case 1u:
            packs = (previous >> 24u) | (words << 8u);
            break;
        case 2u:
            packs = (previous >> 16u) | (words << 16u);
            break;
        default:
            packs = previous >> 8u;
            break;
    }
    return packs & uint2(0x00ffffffu);
}

kernel void dense_matmul_rhs_t_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rhs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint batch = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;

    const uint o = tile.x;
    const uint b = tile.y;
    if (b >= batch || o >= out_dim) {
        return;
    }

    float acc = 0.0f;
    for (uint k = lane; k < in_dim; k += 32) {
        acc += lhs[(b * in_dim) + k] * rhs[(o * in_dim) + k];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        out[(b * out_dim) + o] = acc;
    }
}

kernel void dense_qmv_rhs_bf16_f32(
    device const float* lhs [[buffer(0)]],
    device const bfloat* rhs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint batch = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;

    const uint o = tile.x;
    const uint b = tile.y;
    if (b >= batch || o >= out_dim) {
        return;
    }

    float acc = 0.0f;
    for (uint k = lane; k < in_dim; k += 32u) {
        acc += lhs[(b * in_dim) + k] * float(rhs[(o * in_dim) + k]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        out[(b * out_dim) + o] = acc;
    }
}

// Exact bf16 QMV with vectorized reads. `dense_qmv_rhs_bf16_f32` reads 2 bytes
// per lane (64-byte requests per simdgroup) and plateaus around 350-430 GB/s
// in M=1 decode. Here each simdgroup loads a block of 256 weights of its row
// as uint4 (16 bytes per lane), transposes it into threadgroup memory, then
// each lane rereads its elements k = l + 32 i: the accumulation order and
// the expression stay those of the per-row kernel: bit identity by
// construction at the source level, checked by the test
// `dense_bf16_qmv_stage_matches_row_qmv_bitwise` (fast-math on and off).
// Four rows (one per simdgroup) per threadgroup. Requires in_dim % 256 == 0.
kernel void dense_qmv_rhs_bf16_stage_f32(
    device const float* lhs [[buffer(0)]],
    device const bfloat* rhs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // uint4: 16-byte alignment guaranteed for vectorized writes.
    threadgroup uint4 stage[4][32];
    const uint batch = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint b = tile.y;
    const uint row = tile.x * 4u + simd_gid;
    if (b >= batch || row >= out_dim) {
        return;
    }
    const device float* x = lhs + b * in_dim;
    const device uint4* w = (const device uint4*)(rhs + row * in_dim);
    threadgroup const bfloat* mine = (threadgroup const bfloat*)stage[simd_gid];
    float acc = 0.0f;
    for (uint kb = 0u; kb < in_dim; kb += 256u) {
        stage[simd_gid][lane] = w[kb / 8u + lane];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 8u; ++i) {
            acc += x[kb + lane + 32u * i] * float(mine[lane + 32u * i]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        out[b * out_dim + row] = acc;
    }
}

// Row-wise variant of `dense_qmv_rhs_bf16_stage_f32` for speculative
// verification (2 to 63 rows, below the GEMM floor). Each simdgroup carries
// NR weight rows and R activation rows: the block of 256 weights is read once
// (instead of once per row) and each loaded activation serves NR
// outputs. R and NR are compile-time constants: the accumulators
// stay in registers (a dynamic index sent them back to memory). Rows beyond
// `batch` reread the last valid row and are not written. For each
// (row, output) pair, the accumulation order and expression are those of the
// block kernel: bit identity with M=1 decode, checked by
// `dense_bf16_qmv_stage_rows_matches_stage_bitwise`.
// Grid: x = ceil(out_dim / (4 NR)), y = ceil(batch / R). Requires in_dim % 256 == 0.
template <uint R, uint NR>
kernel void dense_qmv_rhs_bf16_rows_f32(
    device const float* lhs [[buffer(0)]],
    device const bfloat* rhs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    threadgroup uint4 stage[4][NR][32];
    const uint batch = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint b0 = tile.y * R;
    const uint row0 = (tile.x * 4u + simd_gid) * NR;
    if (b0 >= batch || row0 >= out_dim) {
        return;
    }
    const device uint4* w[NR];
    for (uint n = 0u; n < NR; ++n) {
        w[n] = (const device uint4*)(rhs + min(row0 + n, out_dim - 1u) * in_dim);
    }
    const device float* x[R];
    for (uint r = 0u; r < R; ++r) {
        x[r] = lhs + min(b0 + r, batch - 1u) * in_dim + lane;
    }
    float acc[NR][R];
    for (uint n = 0u; n < NR; ++n) {
        for (uint r = 0u; r < R; ++r) {
            acc[n][r] = 0.0f;
        }
    }
    for (uint kb = 0u; kb < in_dim; kb += 256u) {
        for (uint n = 0u; n < NR; ++n) {
            stage[simd_gid][n][lane] = w[n][kb / 8u + lane];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float wv[NR][8];
        for (uint n = 0u; n < NR; ++n) {
            threadgroup const bfloat* mine = (threadgroup const bfloat*)stage[simd_gid][n];
            for (uint i = 0u; i < 8u; ++i) {
                wv[n][i] = float(mine[lane + 32u * i]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < R; ++r) {
            float xv[8];
            for (uint i = 0u; i < 8u; ++i) {
                xv[i] = x[r][kb + 32u * i];
            }
            for (uint n = 0u; n < NR; ++n) {
                for (uint i = 0u; i < 8u; ++i) {
                    acc[n][r] += xv[i] * wv[n][i];
                }
            }
        }
    }
    for (uint n = 0u; n < NR; ++n) {
        for (uint r = 0u; r < R; ++r) {
            const float total = simd_sum(acc[n][r]);
            if (lane == 0u && row0 + n < out_dim && b0 + r < batch) {
                out[(b0 + r) * out_dim + row0 + n] = total;
            }
        }
    }
}

#define DENSE_QMV_BF16_ROWS(R, NR) \
    template [[host_name("dense_qmv_rhs_bf16_rows_f32_r" #R "_n" #NR)]] \
    kernel void dense_qmv_rhs_bf16_rows_f32<R, NR>(device const float*, device const bfloat*, \
    device float*, constant uint3&, uint, uint, uint2);
DENSE_QMV_BF16_ROWS(2, 1) DENSE_QMV_BF16_ROWS(3, 1) DENSE_QMV_BF16_ROWS(4, 1)
DENSE_QMV_BF16_ROWS(5, 1) DENSE_QMV_BF16_ROWS(6, 1) DENSE_QMV_BF16_ROWS(7, 1)
DENSE_QMV_BF16_ROWS(8, 1)
#define DENSE_QMV_BF16_ROWS_ALL(R) DENSE_QMV_BF16_ROWS(R, 4)
DENSE_QMV_BF16_ROWS_ALL(5) DENSE_QMV_BF16_ROWS_ALL(6) DENSE_QMV_BF16_ROWS_ALL(7)
DENSE_QMV_BF16_ROWS_ALL(8) DENSE_QMV_BF16_ROWS_ALL(9) DENSE_QMV_BF16_ROWS_ALL(10)
DENSE_QMV_BF16_ROWS_ALL(11) DENSE_QMV_BF16_ROWS_ALL(12) DENSE_QMV_BF16_ROWS_ALL(13)
DENSE_QMV_BF16_ROWS_ALL(14) DENSE_QMV_BF16_ROWS_ALL(15) DENSE_QMV_BF16_ROWS_ALL(16)

// Dense f32 QMV batch>=1, out_dim multiple of 8, in_dim multiple of 512.
// Reuses each activation block for 8 weight rows (2 simdgroups x 4
// rows), useful for the dense MoE routers [256, 2048]. The per-row/lane
// accumulation order stays that of the scalar dense kernel:
// lane, lane+32, lane+64, ...
kernel void dense_qmv_fast_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rhs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint batch = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint b = tile.x;
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    if (b >= batch || row_base >= out_dim) {
        return;
    }

    const uint values_per_thread = 16u;
    const uint values_per_block = values_per_thread * 32u;
    const device float* x = lhs + b * in_dim + simd_lid;
    const device float* row0 = rhs + row_base * in_dim + simd_lid;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint i = 0u; i < values_per_thread; ++i) {
            xt[i] = x[k + i * 32u];
        }
        for (uint row = 0u; row < 4u; ++row) {
            if (row_base + row < out_dim) {
                const device float* w = row0 + row * in_dim;
                float accum = 0.0f;
                for (uint i = 0u; i < values_per_thread; ++i) {
                    accum += xt[i] * w[k + i * 32u];
                }
                result[row] += accum;
            }
        }
    }

    for (uint row = 0u; row < 4u; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[b * out_dim + row_base + row] = reduced;
        }
    }
}

// Card 43 D: widen only the output grid, never split K. Each lane retains
// dense_qmv_fast_f32's 16-term block accumulator, block sum and simd_sum.
kernel void qwen4_dec_router_wide_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rhs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    if (row >= out_dim) {
        return;
    }
    const device float* x = lhs + lane;
    const device float* w = rhs + row * in_dim + lane;
    float result = 0.0f;
    for (uint k = 0u; k < in_dim; k += 512u) {
        float xt[16];
        for (uint i = 0u; i < 16u; ++i) {
            xt[i] = x[k + i * 32u];
        }
        float accum = 0.0f;
        for (uint i = 0u; i < 16u; ++i) {
            accum += xt[i] * w[k + i * 32u];
        }
        result += accum;
    }
    const float reduced = simd_sum(result);
    if (lane == 0u) {
        out[row] = reduced;
    }
}

// Tiled dense GEMM `out[batch,out_dim] = lhs[batch,in_dim] · rhs[out_dim,in_dim]^T`.
// The qmv kernel (`dense_matmul_rhs_t_f32`) rereads the weight row for EACH
// batch row, so it is memory-bound for batch≫1 (Whisper encoder: ~7.5 TB of
// traffic). Here a 64×64 threadgroup tile is computed by 16×16=256 threads,
// each thread holding a 4×4 micro-block in registers: lhs/rhs loaded into
// threadgroup memory in bands of TK=16 and reused 64× (registers): global
// traffic ÷~64 and register reuse. in_dim accumulation in increasing order
// (t→kk), like the sequential CPU `dot`.
kernel void dense_gemm_rhs_t_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rhs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    const uint batch = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    constexpr uint TM = 64u; // batch rows per tile
    constexpr uint TN = 64u; // out columns per tile
    constexpr uint TK = 16u; // in_dim depth per band
    constexpr uint TT = 4u;  // 4×4 micro-block per thread

    threadgroup float lhs_tile[TM][TK];
    threadgroup float rhs_tile[TN][TK];

    const uint row0 = gid.y * TM;
    const uint col0 = gid.x * TN;
    const uint tindex = tid.y * 16u + tid.x;
    const uint tiles = (in_dim + TK - 1u) / TK;

    float acc[TT][TT];
    for (uint i = 0u; i < TT; ++i) {
        for (uint j = 0u; j < TT; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (uint t = 0u; t < tiles; ++t) {
        const uint k0 = t * TK;
        for (uint idx = tindex; idx < TM * TK; idx += 256u) {
            const uint r = idx / TK;
            const uint c = idx - r * TK;
            const uint gr = row0 + r;
            const uint gc = k0 + c;
            lhs_tile[r][c] = (gr < batch && gc < in_dim) ? lhs[gr * in_dim + gc] : 0.0f;
        }
        for (uint idx = tindex; idx < TN * TK; idx += 256u) {
            const uint r = idx / TK;
            const uint c = idx - r * TK;
            const uint gr = col0 + r;
            const uint gc = k0 + c;
            rhs_tile[r][c] = (gr < out_dim && gc < in_dim) ? rhs[gr * in_dim + gc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < TK; ++kk) {
            float a[TT];
            float b[TT];
            for (uint i = 0u; i < TT; ++i) {
                a[i] = lhs_tile[tid.y * TT + i][kk];
            }
            for (uint j = 0u; j < TT; ++j) {
                b[j] = rhs_tile[tid.x * TT + j][kk];
            }
            for (uint i = 0u; i < TT; ++i) {
                for (uint j = 0u; j < TT; ++j) {
                    acc[i][j] += a[i] * b[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < TT; ++i) {
        const uint gr = row0 + tid.y * TT + i;
        if (gr >= batch) {
            continue;
        }
        for (uint j = 0u; j < TT; ++j) {
            const uint gc = col0 + tid.x * TT + j;
            if (gc < out_dim) {
                out[gr * out_dim + gc] = acc[i][j];
            }
        }
    }
}

// Conversion f32 → bf16 (element by element), to feed the NA GEMM in bf16.
kernel void f32_to_bf16(
    device const float* in [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) {
        return;
    }
    out[gid] = bfloat(in[gid]);
}

// Dequantizes an 8-bit gs64 weight `W[out_dim, in_dim]` (packed u8 + bf16 scales/biases)
// into a DENSE TRANSPOSED bf16 `wt[in_dim, out_dim]` (= `W^T`, `[K,N]` row-major
// layout expected by `encode_na_gemm`). One thread per element. For the prefill bf16
// NA GEMM: `w = float(byte)*scale + bias` (same dequant as the qmv),
// bf16 rounding (hardware RTNE) at store.
kernel void dequant_u8_to_bf16_t_gs64(
    device const uint* packed [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device bfloat* wt [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint out_dim = dims.x; // N
    const uint in_dim = dims.y;  // K
    const uint packed_cols = dims.z;
    const uint total = out_dim * in_dim;
    if (gid >= total) {
        return;
    }
    const uint n = gid / in_dim;       // out row
    const uint k = gid - n * in_dim;   // position in_dim
    const uint groups = in_dim / 64u;
    const uint word = packed[n * packed_cols + (k >> 2u)];
    const uint shift = (k & 3u) * 8u;
    const uint q = (word >> shift) & 0x000000ffu;
    const uint group = k / 64u;
    const float scale = scales[n * groups + group];
    const float bias = biases[n * groups + group];
    wt[k * out_dim + n] = bfloat((float(q) * scale) + bias);
}

// Same transposed bf16 contract as u8; LSB-first extraction crossing
// the u32 word for u5/u6. The last code ends in the last word (K % 64 == 0).
template <uint bits>
static inline void dequant_u56_to_bf16_t(
    device const uint* packed, device const bfloat* scales,
    device const bfloat* biases, device bfloat* wt, uint4 dims, uint gid
) {
    if (gid >= dims.x * dims.y) return;
    const uint n = gid / dims.y;
    const uint k = gid % dims.y;
    const uint bit = k * bits;
    const uint word = bit / 32u;
    const uint shift = bit % 32u;
    uint q = packed[n * dims.z + word] >> shift;
    if (shift + bits > 32u) q |= packed[n * dims.z + word + 1u] << (32u - shift);
    q &= (1u << bits) - 1u;
    const uint affine = n * (dims.y / 64u) + k / 64u;
    wt[k * dims.x + n] = bfloat(float(q) * float(scales[affine]) + float(biases[affine]));
}

kernel void dequant_u5_to_bf16_t_gs64(
    device const uint* packed [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device bfloat* wt [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    dequant_u56_to_bf16_t<5u>(packed, scales, biases, wt, dims, gid);
}

kernel void dequant_u6_to_bf16_t_gs64(
    device const uint* packed [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device bfloat* wt [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    dequant_u56_to_bf16_t<6u>(packed, scales, biases, wt, dims, gid);
}

kernel void affine_matmul_rhs_t_u32_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint4& quant [[buffer(6)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint batch = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint group_size = quant.x;
    const uint bits = quant.y;
    const uint groups = quant.z;

    const uint row = tile.x;
    const uint b = tile.y;
    if (b >= batch || row >= out_dim) {
        return;
    }

    const uint mask = (1u << bits) - 1u;
    float acc = 0.0f;

    for (uint col = lane; col < in_dim; col += 32) {
        const uint bit_offset = col * bits;
        const uint word_col = bit_offset / 32u;
        const uint shift = bit_offset - (word_col * 32u);
        const uint row_base = row * packed_cols;
        uint q = packed[row_base + word_col] >> shift;
        if ((shift + bits) > 32u && (word_col + 1u) < packed_cols) {
            q |= packed[row_base + word_col + 1u] << (32u - shift);
        }
        q &= mask;
        const uint group = min(col / group_size, groups - 1u);
        const uint affine_index = (row * groups) + group;
        const float scale = scales[affine_index];
        const float bias = biases[affine_index];
        acc += lhs[(b * in_dim) + col] * ((float(q) * scale) + bias);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        out[(b * out_dim) + row] = acc;
    }
}

kernel void embed_gather_dense_from_u32_f32(
    device const float* table [[buffer(0)]],
    device const uint* token_index [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    constant float& embedding_scale [[buffer(4)]],
    constant uint& recast_bf16 [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint vocab = dims.x;
    const uint dim = dims.y;
    const uint token = token_index[gid.y];
    if (token >= vocab || gid.x >= dim) {
        return;
    }
    const float value = table[token * dim + gid.x] * embedding_scale;
    out[gid.y * dim + gid.x] =
        recast_bf16 != 0u ? float(bfloat(value)) : value;
}

kernel void embed_gather_bf16_from_u32_f32(
    device const bfloat* table [[buffer(0)]],
    device const uint* token_index [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    constant float& embedding_scale [[buffer(4)]],
    constant uint& recast_bf16 [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint vocab = dims.x;
    const uint dim = dims.y;
    const uint token = token_index[gid.y];
    if (token >= vocab || gid.x >= dim) {
        return;
    }
    const float value = float(table[token * dim + gid.x]) * embedding_scale;
    out[gid.y * dim + gid.x] =
        recast_bf16 != 0u ? float(bfloat(value)) : value;
}

kernel void embed_gather_affine_from_u32_f32(
    device const uint* packed [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const uint* token_index [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint4& quant [[buffer(6)]],
    constant float& embedding_scale [[buffer(7)]],
    constant uint& recast_bf16 [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint vocab = dims.x;
    const uint dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint group_size = quant.x;
    const uint bits = quant.y;
    const uint token = token_index[gid.y];
    if (token >= vocab || gid.x >= dim || bits == 0u) {
        return;
    }
    const uint mask = (1u << bits) - 1u;
    uint q = 0u;
    // MLX bitstream as soon as 32 % bits != 0 (u3, u6); otherwise aligned lanes.
    if ((32u % bits) != 0u) {
        const uint bit_offset = gid.x * bits;
        const uint word_col = bit_offset / 32u;
        const uint shift = bit_offset - word_col * 32u;
        const uint row_base = token * packed_cols;
        q = packed[row_base + word_col] >> shift;
        if ((shift + bits) > 32u && (word_col + 1u) < packed_cols) {
            q |= packed[row_base + word_col + 1u] << (32u - shift);
        }
        q &= mask;
    } else {
        const uint values_per_word = 32u / bits;
        const uint word_col = gid.x / values_per_word;
        const uint lane = gid.x % values_per_word;
        const uint word = packed[token * packed_cols + word_col];
        q = (word >> (lane * bits)) & mask;
    }
    const uint group = min(gid.x / group_size, groups - 1u);
    const uint affine_index = token * groups + group;
    const float value =
        (float(q) * scales[affine_index] + biases[affine_index]) * embedding_scale;
    out[gid.y * dim + gid.x] =
        recast_bf16 != 0u ? float(bfloat(value)) : value;
}

kernel void affine_qmv_fast_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact, f32 CPU oracle): explicit
    // fma() products, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // off; solo and row-wise verification return the same bits.
    #pragma METAL fp contract(off)
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    if (row_base >= out_dim) {
        return;
    }

    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* ws = ((const device uchar*)packed) +
        row_base * row_bytes + simd_lid * 8u;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_thread;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        float xt[16];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_thread; i += 4u) {
            const float x0 = x[i];
            const float x1 = x[i + 1u];
            const float x2 = x[i + 2u];
            const float x3 = x[i + 3u];
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1u] = x1 * 0.0625f;
            xt[i + 2u] = x2 * 0.00390625f;
            xt[i + 3u] = x3 * 0.000244140625f;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
                const float scale = scale_base[row * groups];
                const float bias = bias_base[row * groups];
                float accum = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const ushort word = w16[i];
                    accum = fma(xt[4u * i], float(word & 0x000fu), accum);
                    accum = fma(xt[4u * i + 1u], float(word & 0x00f0u), accum);
                    accum = fma(xt[4u * i + 2u], float(word & 0x0f00u), accum);
                    accum = fma(xt[4u * i + 3u], float(word & 0xf000u), accum);
                }
                result[row] = fma(scale, accum, fma(sum, bias, result[row]));
            }
        }

        ws += 256u;
        scale_base += 8u;
        bias_base += 8u;
        x += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qmv_fast_aligned_u2_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / 4u;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / 4u;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_thread;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        const bool lane_active = k + simd_lid * values_per_thread < in_dim;
        if (lane_active) {
            float xt[16];
            float sum = 0.0f;
            for (uint i = 0u; i < values_per_thread; ++i) {
                const float value = x[i];
                xt[i] = value;
                sum += value;
            }

            for (uint row = 0u; row < results_per_simdgroup; ++row) {
                const uint word = ws[row * packed_cols];
                const float scale = scale_base[row * groups];
                const float bias = bias_base[row * groups];
                float accum = 0.0f;
                for (uint i = 0u; i < values_per_thread; ++i) {
                    accum += xt[i] * float((word >> (2u * i)) & 0x03u);
                }
                result[row] += scale * accum + sum * bias;
            }
        }

        ws += 32u;
        scale_base += 8u;
        bias_base += 8u;
        x += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qmv_fast_aligned_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact, f32 CPU oracle): explicit
    // fma() products, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // off; solo and row-wise verification return the same bits.
    #pragma METAL fp contract(off)
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* ws = ((const device uchar*)packed) +
        row_base * row_bytes + simd_lid * 8u;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_thread;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        float xt[16];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_thread; i += 4u) {
            const float x0 = x[i];
            const float x1 = x[i + 1u];
            const float x2 = x[i + 2u];
            const float x3 = x[i + 3u];
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1u] = x1 * 0.0625f;
            xt[i + 2u] = x2 * 0.00390625f;
            xt[i + 3u] = x3 * 0.000244140625f;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
            const float scale = scale_base[row * groups];
            const float bias = bias_base[row * groups];
            float accum = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {
                const ushort word = w16[i];
                accum = fma(xt[4u * i], float(word & 0x000fu), accum);
                accum = fma(xt[4u * i + 1u], float(word & 0x00f0u), accum);
                accum = fma(xt[4u * i + 2u], float(word & 0x0f00u), accum);
                accum = fma(xt[4u * i + 3u], float(word & 0xf000u), accum);
            }
            result[row] = fma(scale, accum, fma(sum, bias, result[row]));
        }

        ws += 256u;
        scale_base += 8u;
        bias_base += 8u;
        x += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

// Residual variant of the aligned u4 qmv: `out = residual + W·x`, equal to qmv +
// `weighted_sum_add_topk` (topk=1, score=1.0): same f32 addition order.
kernel void affine_qmv_fast_aligned_u4_gs64_residual_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    device const float* residual [[buffer(6)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact, f32 CPU oracle): explicit
    // fma() products, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // off; solo and row-wise verification return the same bits.
    #pragma METAL fp contract(off)
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* ws = ((const device uchar*)packed) +
        row_base * row_bytes + simd_lid * 8u;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_thread;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        float xt[16];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_thread; i += 4u) {
            const float x0 = x[i];
            const float x1 = x[i + 1u];
            const float x2 = x[i + 2u];
            const float x3 = x[i + 3u];
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1u] = x1 * 0.0625f;
            xt[i + 2u] = x2 * 0.00390625f;
            xt[i + 3u] = x3 * 0.000244140625f;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
            const float scale = scale_base[row * groups];
            const float bias = bias_base[row * groups];
            float accum = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {
                const ushort word = w16[i];
                accum = fma(xt[4u * i], float(word & 0x000fu), accum);
                accum = fma(xt[4u * i + 1u], float(word & 0x00f0u), accum);
                accum = fma(xt[4u * i + 2u], float(word & 0x0f00u), accum);
                accum = fma(xt[4u * i + 3u], float(word & 0xf000u), accum);
            }
            result[row] = fma(scale, accum, fma(sum, bias, result[row]));
        }

        ws += 256u;
        scale_base += 8u;
        bias_base += 8u;
        x += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u) {
            const uint idx = tile.x * out_dim + row_base + row;
            out[idx] = residual[idx] + reduced;
        }
    }
}

kernel void affine_qmv_fast_aligned_u3_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_pack = 8u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint half_block_size = values_per_pack * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const uint scale_step_per_thread = 8u;
    const device uint* ws = packed + row_base * packed_cols;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    // Keeping this stride of 8 maintains exactly the same simd_sum tree.
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_pack;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint full_blocks = in_dim / block_size;
    for (uint block = 0u; block < full_blocks; ++block) {
        float xt[16];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (uint i = 0u; i < values_per_pack; ++i) {
            const float a0 = x[i];
            const float a1 = x[half_block_size + i];
            sum0 += a0;
            sum1 += a1;
            const float inv = u3_inv_scale[i];
            xt[i] = a0 * inv;
            xt[values_per_pack + i] = a1 * inv;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device uint* row_words = ws + row * packed_cols;
            const uint2 packs = load_u3x16_pack24(row_words, row_words + 24u, simd_lid);
            const uint pack0 = packs.x;
            const uint pack1 = packs.y;
            const float scale0 = scale_base[row * groups];
            const float bias0 = bias_base[row * groups];
            const float scale1 = scale_base[row * groups + 4u];
            const float bias1 = bias_base[row * groups + 4u];
            float accum0 = 0.0f;
            accum0 += xt[0] * float(pack0 & 0x000007u);
            accum0 += xt[1] * float(pack0 & 0x000038u);
            accum0 += xt[2] * float(pack0 & 0x0001C0u);
            accum0 += xt[3] * float(pack0 & 0x000E00u);
            accum0 += xt[4] * float(pack0 & 0x007000u);
            accum0 += xt[5] * float(pack0 & 0x038000u);
            accum0 += xt[6] * float(pack0 & 0x1C0000u);
            accum0 += xt[7] * float(pack0 & 0xE00000u);
            result[row] += scale0 * accum0 + sum0 * bias0;

            float accum1 = 0.0f;
            accum1 += xt[8] * float(pack1 & 0x000007u);
            accum1 += xt[9] * float(pack1 & 0x000038u);
            accum1 += xt[10] * float(pack1 & 0x0001C0u);
            accum1 += xt[11] * float(pack1 & 0x000E00u);
            accum1 += xt[12] * float(pack1 & 0x007000u);
            accum1 += xt[13] * float(pack1 & 0x038000u);
            accum1 += xt[14] * float(pack1 & 0x1C0000u);
            accum1 += xt[15] * float(pack1 & 0xE00000u);
            result[row] += scale1 * accum1 + sum1 * bias1;
        }

        ws += 48u;
        scale_base += 8u;
        bias_base += 8u;
        x += block_size;
    }

    if (full_blocks * block_size < in_dim) {
        float xt[8];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_pack; ++i) {
            const float a = x[i];
            sum += a;
            xt[i] = a * u3_inv_scale[i];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device uint* row_words = ws + row * packed_cols;
            const uint pack24 = load_u3x8_pack24(row_words, simd_lid);
            const float scale = scale_base[row * groups];
            const float bias = bias_base[row * groups];
            float accum = 0.0f;
            accum += xt[0] * float(pack24 & 0x000007u);
            accum += xt[1] * float(pack24 & 0x000038u);
            accum += xt[2] * float(pack24 & 0x0001C0u);
            accum += xt[3] * float(pack24 & 0x000E00u);
            accum += xt[4] * float(pack24 & 0x007000u);
            accum += xt[5] * float(pack24 & 0x038000u);
            accum += xt[6] * float(pack24 & 0x1C0000u);
            accum += xt[7] * float(pack24 & 0xE00000u);
            result[row] += scale * accum + sum * bias;
        }
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

// u3 gs64 qmv in R rows (speculative verification at small M): the packs,
// scales and biases of a block are read once for the R rows instead of
// once per row (replicated qmv). For each (row, output), the sequence
// of floating-point operations is that of `affine_qmv_fast_aligned_u3_gs64_f32`
// (same `xt`, same sums, same order, same simd_sum tree); bit equality
// with the solo qmv is checked by `qmv_rows_match_mono_bitwise`.
template <uint R>
kernel void affine_qmv_rows_u3_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& batch [[buffer(6)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_pack = 8u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint half_block_size = values_per_pack * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    const uint m_base = tile.x * R;
    const uint rows_here = min(R, batch - m_base);

    const uint scale_step_per_thread = 8u;
    const device uint* ws = packed + row_base * packed_cols;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + m_base * in_dim + simd_lid * values_per_pack;

    float result[R][4];
    for (uint m = 0u; m < R; ++m) {
        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            result[m][row] = 0.0f;
        }
    }
    const uint full_blocks = in_dim / block_size;
    for (uint block = 0u; block < full_blocks; ++block) {
        uint2 packs[4];
        float sc0[4], bi0[4], sc1[4], bi1[4];
        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device uint* row_words = ws + row * packed_cols;
            packs[row] = load_u3x16_pack24(row_words, row_words + 24u, simd_lid);
            sc0[row] = scale_base[row * groups];
            bi0[row] = bias_base[row * groups];
            sc1[row] = scale_base[row * groups + 4u];
            bi1[row] = bias_base[row * groups + 4u];
        }
        for (uint m = 0u; m < R; ++m) {
            if (m >= rows_here) {
                break;
            }
            const device float* xm = x + m * in_dim;
            float xt[16];
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            for (uint i = 0u; i < values_per_pack; ++i) {
                const float a0 = xm[i];
                const float a1 = xm[half_block_size + i];
                sum0 += a0;
                sum1 += a1;
                const float inv = u3_inv_scale[i];
                xt[i] = a0 * inv;
                xt[values_per_pack + i] = a1 * inv;
            }
            for (uint row = 0u; row < results_per_simdgroup; ++row) {
                const uint pack0 = packs[row].x;
                const uint pack1 = packs[row].y;
                float accum0 = 0.0f;
                accum0 += xt[0] * float(pack0 & 0x000007u);
                accum0 += xt[1] * float(pack0 & 0x000038u);
                accum0 += xt[2] * float(pack0 & 0x0001C0u);
                accum0 += xt[3] * float(pack0 & 0x000E00u);
                accum0 += xt[4] * float(pack0 & 0x007000u);
                accum0 += xt[5] * float(pack0 & 0x038000u);
                accum0 += xt[6] * float(pack0 & 0x1C0000u);
                accum0 += xt[7] * float(pack0 & 0xE00000u);
                result[m][row] += sc0[row] * accum0 + sum0 * bi0[row];

                float accum1 = 0.0f;
                accum1 += xt[8] * float(pack1 & 0x000007u);
                accum1 += xt[9] * float(pack1 & 0x000038u);
                accum1 += xt[10] * float(pack1 & 0x0001C0u);
                accum1 += xt[11] * float(pack1 & 0x000E00u);
                accum1 += xt[12] * float(pack1 & 0x007000u);
                accum1 += xt[13] * float(pack1 & 0x038000u);
                accum1 += xt[14] * float(pack1 & 0x1C0000u);
                accum1 += xt[15] * float(pack1 & 0xE00000u);
                result[m][row] += sc1[row] * accum1 + sum1 * bi1[row];
            }
        }

        ws += 48u;
        scale_base += 8u;
        bias_base += 8u;
        x += block_size;
    }

    if (full_blocks * block_size < in_dim) {
        uint pk[4];
        float sc[4], bi[4];
        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device uint* row_words = ws + row * packed_cols;
            pk[row] = load_u3x8_pack24(row_words, simd_lid);
            sc[row] = scale_base[row * groups];
            bi[row] = bias_base[row * groups];
        }
        for (uint m = 0u; m < R; ++m) {
            if (m >= rows_here) {
                break;
            }
            const device float* xm = x + m * in_dim;
            float xt[8];
            float sum = 0.0f;
            for (uint i = 0u; i < values_per_pack; ++i) {
                const float a = xm[i];
                sum += a;
                xt[i] = a * u3_inv_scale[i];
            }
            for (uint row = 0u; row < results_per_simdgroup; ++row) {
                const uint pack24 = pk[row];
                float accum = 0.0f;
                accum += xt[0] * float(pack24 & 0x000007u);
                accum += xt[1] * float(pack24 & 0x000038u);
                accum += xt[2] * float(pack24 & 0x0001C0u);
                accum += xt[3] * float(pack24 & 0x000E00u);
                accum += xt[4] * float(pack24 & 0x007000u);
                accum += xt[5] * float(pack24 & 0x038000u);
                accum += xt[6] * float(pack24 & 0x1C0000u);
                accum += xt[7] * float(pack24 & 0xE00000u);
                result[m][row] += sc[row] * accum + sum * bi[row];
            }
        }
    }

    for (uint m = 0u; m < R; ++m) {
        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const float reduced = simd_sum(result[m][row]);
            if (simd_lid == 0u && m < rows_here) {
                out[(m_base + m) * out_dim + row_base + row] = reduced;
            }
        }
    }
}

#define QMV_ROWS_U3(R) template [[host_name("affine_qmv_fast_rows_u3_gs64_f32_r" #R)]] kernel void \
    affine_qmv_rows_u3_gs64_f32<R>(device const float*, device const uint*, device const bfloat*, \
    device const bfloat*, device float*, constant uint4&, constant uint&, uint, uint, uint2);
QMV_ROWS_U3(4) QMV_ROWS_U3(8)

kernel void affine_qmv_fast_u4_gs64_align64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact, f32 CPU oracle): explicit
    // fma() products, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // off; solo and row-wise verification return the same bits.
    #pragma METAL fp contract(off)
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 16u;
    const uint values_per_block = values_per_thread * 32u;
    if (simd_gid >= simdgroups) {
        return;
    }
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    if (row_base >= out_dim) {
        return;
    }

    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* ws = ((const device uchar*)packed) +
        row_base * row_bytes + simd_lid * 8u;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_thread;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint full_blocks = in_dim / values_per_block;
    for (uint block = 0u; block < full_blocks; ++block) {
        float xt[16];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_thread; i += 4u) {
            const float x0 = x[i];
            const float x1 = x[i + 1u];
            const float x2 = x[i + 2u];
            const float x3 = x[i + 3u];
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1u] = x1 * 0.0625f;
            xt[i + 2u] = x2 * 0.00390625f;
            xt[i + 3u] = x3 * 0.000244140625f;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row >= out_dim) {
                continue;
            }
            const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
            const float scale = scale_base[row * groups];
            const float bias = bias_base[row * groups];
            float accum = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {
                const ushort word = w16[i];
                accum = fma(xt[4u * i], float(word & 0x000fu), accum);
                accum = fma(xt[4u * i + 1u], float(word & 0x00f0u), accum);
                accum = fma(xt[4u * i + 2u], float(word & 0x0f00u), accum);
                accum = fma(xt[4u * i + 3u], float(word & 0xf000u), accum);
            }
            result[row] = fma(scale, accum, fma(sum, bias, result[row]));
        }

        ws += 256u;
        scale_base += 8u;
        bias_base += 8u;
        x += values_per_block;
    }

    const uint tail_values = in_dim - full_blocks * values_per_block;
    const uint tail_offset = simd_lid * values_per_thread;
    if (tail_values > 0u && tail_offset < tail_values) {
        float xt[16];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_thread; i += 4u) {
            const float x0 = x[i];
            const float x1 = x[i + 1u];
            const float x2 = x[i + 2u];
            const float x3 = x[i + 3u];
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1u] = x1 * 0.0625f;
            xt[i + 2u] = x2 * 0.00390625f;
            xt[i + 3u] = x3 * 0.000244140625f;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row >= out_dim) {
                continue;
            }
            const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
            const float scale = scale_base[row * groups];
            const float bias = bias_base[row * groups];
            float accum = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {
                const ushort word = w16[i];
                accum = fma(xt[4u * i], float(word & 0x000fu), accum);
                accum = fma(xt[4u * i + 1u], float(word & 0x00f0u), accum);
                accum = fma(xt[4u * i + 2u], float(word & 0x0f00u), accum);
                accum = fma(xt[4u * i + 3u], float(word & 0xf000u), accum);
            }
            result[row] = fma(scale, accum, fma(sum, bias, result[row]));
        }
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

// NOTE: MLX packs eight u5 codes into five bytes LSB-first with no padding.
// Codes straddling two u32 must keep their high-order bits.
static inline uint unpack_u5_affine(device const uint* packed, uint packed_cols, uint row_base, uint col) {
    const uint bit_offset = col * 5u;
    const uint word_col = bit_offset / 32u;
    const uint shift = bit_offset - (word_col * 32u);
    uint q = packed[row_base + word_col] >> shift;
    if ((shift + 5u) > 32u && (word_col + 1u) < packed_cols) {
        q |= packed[row_base + word_col + 1u] << (32u - shift);
    }
    return q & 0x1fu;
}

kernel void affine_qmv_fast_u5_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint row = tile.y * 2u + simd_gid;
    const uint b = tile.x;
    if (row >= out_dim) {
        return;
    }

    const uint row_base = row * packed_cols;
    float acc = 0.0f;
    for (uint col = simd_lid; col < in_dim; col += 32u) {
        const uint q = unpack_u5_affine(packed, packed_cols, row_base, col);
        const uint group = min(col / 64u, groups - 1u);
        const uint affine_index = row * groups + group;
        const float scale = scales[affine_index];
        const float bias = biases[affine_index];
        acc += lhs[b * in_dim + col] * ((float(q) * scale) + bias);
    }
    acc = simd_sum(acc);
    if (simd_lid == 0u) {
        out[b * out_dim + row] = acc;
    }
}

// Four outputs per SIMD, sixteen or thirty-two contiguous codes per lane.
// Packed vectors accept a Metal offset aligned to 4 bytes.
// A group of 64 shares scale/bias between two or four lanes; lhs serves the
// four outputs. The 32-code path uses packed_uint4 aligned to 4.
// Like u4, the codes are summed before the affine: the f32 association differs from the
// scalar path, but stays identical between solo and multi-row.
template <uint bits, uint values>
static inline void affine_qmv_aligned_u56(
    device const float* lhs, device const uint* packed,
    device const bfloat* scales, device const bfloat* biases,
    device float* out, uint4 dims, uint simd_gid, uint simd_lid, uint2 tile
) {
    #pragma METAL fp contract(off)
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    const uint row_bytes = dims.z * 4u;
    const device uchar* ws = (const device uchar*)packed +
        row_base * row_bytes + simd_lid * bits * (values / 8u);
    const device float* x = lhs + tile.x * dims.y + simd_lid * values;
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < dims.y; k += values * 32u) {
        float xt[values];
        float sum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < values / 4u; ++i) {
            const float4 v = float4(*((const device packed_float4*)(x + 4u * i)));
            xt[4u * i] = v.x;
            xt[4u * i + 1u] = v.y;
            xt[4u * i + 2u] = v.z;
            xt[4u * i + 3u] = v.w;
            sum += v.x + v.y + v.z + v.w;
        }
        #pragma unroll
        for (uint row = 0u; row < 4u; ++row) {
            uint words[6];
            if (values == 32u) {
                const device uint* w = (const device uint*)(ws + row * row_bytes);
                const uint4 v = uint4(*((const device packed_uint4*)w));
                words[0] = v.x; words[1] = v.y; words[2] = v.z; words[3] = v.w;
                words[4] = w[4];
                if (bits == 6u) words[5] = w[5];
            } else {
                const device ushort* w = (const device ushort*)(ws + row * row_bytes);
                const ushort4 v = ushort4(*((const device packed_ushort4*)w));
                words[0] = v.x; words[1] = v.y; words[2] = v.z; words[3] = v.w;
                words[4] = w[4];
                if (bits == 6u) words[5] = w[5];
            }
            const uint affine = (row_base + row) * dims.w + k / 64u + simd_lid / (64u / values);
            float scale = 0.0f, bias = 0.0f;
            if ((simd_lid % (64u / values)) == 0u) {
                scale = float(scales[affine]);
                bias = float(biases[affine]);
            }
            scale = simd_shuffle(scale, simd_lid & ~(64u / values - 1u));
            bias = simd_shuffle(bias, simd_lid & ~(64u / values - 1u));
            float accum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < values; ++i) {
                const uint word = i * bits / values;
                const uint shift = i * bits % values;
                uint q = uint(words[word]) >> shift;
                if (shift + bits > values) q |= uint(words[word + 1u]) << (values - shift);
                accum = fma(xt[i], float(q & ((1u << bits) - 1u)), accum);
            }
            result[row] = fma(scale, accum, fma(sum, bias, result[row]));
        }
        ws += 32u * bits * (values / 8u);
        x += values * 32u;
    }
    #pragma unroll
    for (uint row = 0u; row < 4u; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u) out[tile.x * dims.x + row_base + row] = reduced;
    }
}

kernel void affine_qmv_fast_aligned_u5_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    if (dims.y % 1024u == 0u) {
        affine_qmv_aligned_u56<5u, 32u>(lhs, packed, scales, biases, out, dims, simd_gid, simd_lid, tile);
    } else {
        affine_qmv_aligned_u56<5u, 16u>(lhs, packed, scales, biases, out, dims, simd_gid, simd_lid, tile);
    }
}

static inline uint unpack_u6_affine(device const uint* packed, uint packed_cols, uint row_base, uint col) {
    const uint bit_offset = col * 6u;
    const uint word_col = bit_offset / 32u;
    const uint shift = bit_offset - (word_col * 32u);
    uint q = packed[row_base + word_col] >> shift;
    if ((shift + 6u) > 32u && (word_col + 1u) < packed_cols) {
        q |= packed[row_base + word_col + 1u] << (32u - shift);
    }
    return q & 0x3fu;
}

kernel void affine_qmv_fast_u6_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint row = tile.y * 2u + simd_gid;
    const uint b = tile.x;
    if (row >= out_dim) {
        return;
    }

    const uint row_base = row * packed_cols;
    float acc = 0.0f;
    for (uint col = simd_lid; col < in_dim; col += 32u) {
        const uint q = unpack_u6_affine(packed, packed_cols, row_base, col);
        const uint group = min(col / 64u, groups - 1u);
        const uint affine_index = row * groups + group;
        const float scale = scales[affine_index];
        const float bias = biases[affine_index];
        acc += lhs[b * in_dim + col] * ((float(q) * scale) + bias);
    }
    acc = simd_sum(acc);
    if (simd_lid == 0u) {
        out[b * out_dim + row] = acc;
    }
}

kernel void affine_qmv_fast_aligned_u6_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    if (dims.y % 1024u == 0u) {
        affine_qmv_aligned_u56<6u, 32u>(lhs, packed, scales, biases, out, dims, simd_gid, simd_lid, tile);
    } else {
        affine_qmv_aligned_u56<6u, 16u>(lhs, packed, scales, biases, out, dims, simd_gid, simd_lid, tile);
    }
}

// Aligned u5/u6 qmv in R rows (speculative verification at small M): words,
// scales and biases of a step are read once for the R rows. For each
// (row, output), same operations and same order as `affine_qmv_aligned_u56`,
// hence the same bits as the solo qmv (`qmv_rows_match_mono_bitwise`).
template <uint bits, uint values, uint R>
static inline void affine_qmv_rows_u56(
    device const float* lhs, device const uint* packed,
    device const bfloat* scales, device const bfloat* biases,
    device float* out, uint4 dims, uint batch, uint simd_gid, uint simd_lid, uint2 tile
) {
    #pragma METAL fp contract(off)
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    const uint row_bytes = dims.z * 4u;
    const uint m_base = tile.x * R;
    const uint rows_here = min(R, batch - m_base);
    const device uchar* ws = (const device uchar*)packed +
        row_base * row_bytes + simd_lid * bits * (values / 8u);
    const device float* x = lhs + m_base * dims.y + simd_lid * values;
    float result[R][4];
    for (uint m = 0u; m < R; ++m) {
        for (uint row = 0u; row < 4u; ++row) {
            result[m][row] = 0.0f;
        }
    }
    for (uint k = 0u; k < dims.y; k += values * 32u) {
        uint words[4][6];
        float scale[4], bias[4];
        #pragma unroll
        for (uint row = 0u; row < 4u; ++row) {
            if (values == 32u) {
                const device uint* w = (const device uint*)(ws + row * row_bytes);
                const uint4 v = uint4(*((const device packed_uint4*)w));
                words[row][0] = v.x; words[row][1] = v.y; words[row][2] = v.z; words[row][3] = v.w;
                words[row][4] = w[4];
                words[row][5] = bits == 6u ? w[5] : 0u;
            } else {
                const device ushort* w = (const device ushort*)(ws + row * row_bytes);
                const ushort4 v = ushort4(*((const device packed_ushort4*)w));
                words[row][0] = v.x; words[row][1] = v.y; words[row][2] = v.z; words[row][3] = v.w;
                words[row][4] = w[4];
                words[row][5] = bits == 6u ? uint(w[5]) : 0u;
            }
            const uint affine = (row_base + row) * dims.w + k / 64u + simd_lid / (64u / values);
            float sc = 0.0f, bi = 0.0f;
            if ((simd_lid % (64u / values)) == 0u) {
                sc = float(scales[affine]);
                bi = float(biases[affine]);
            }
            scale[row] = simd_shuffle(sc, simd_lid & ~(64u / values - 1u));
            bias[row] = simd_shuffle(bi, simd_lid & ~(64u / values - 1u));
        }
        for (uint m = 0u; m < R; ++m) {
            if (m >= rows_here) {
                break;
            }
            const device float* xm = x + m * dims.y;
            float xt[values];
            float sum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < values / 4u; ++i) {
                const float4 v = float4(*((const device packed_float4*)(xm + 4u * i)));
                xt[4u * i] = v.x;
                xt[4u * i + 1u] = v.y;
                xt[4u * i + 2u] = v.z;
                xt[4u * i + 3u] = v.w;
                sum += v.x + v.y + v.z + v.w;
            }
            #pragma unroll
            for (uint row = 0u; row < 4u; ++row) {
                float accum = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < values; ++i) {
                    const uint word = i * bits / values;
                    const uint shift = i * bits % values;
                    uint q = uint(words[row][word]) >> shift;
                    if (shift + bits > values) q |= uint(words[row][word + 1u]) << (values - shift);
                    accum = fma(xt[i], float(q & ((1u << bits) - 1u)), accum);
                }
                result[m][row] = fma(scale[row], accum, fma(sum, bias[row], result[m][row]));
            }
        }
        ws += 32u * bits * (values / 8u);
        x += values * 32u;
    }
    for (uint m = 0u; m < R; ++m) {
        #pragma unroll
        for (uint row = 0u; row < 4u; ++row) {
            const float reduced = simd_sum(result[m][row]);
            if (simd_lid == 0u && m < rows_here) {
                out[(m_base + m) * dims.x + row_base + row] = reduced;
            }
        }
    }
}

template <uint bits, uint R>
kernel void affine_qmv_rows_u56_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& batch [[buffer(6)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    if (dims.y % 1024u == 0u) {
        affine_qmv_rows_u56<bits, 32u, R>(lhs, packed, scales, biases, out, dims, batch, simd_gid, simd_lid, tile);
    } else {
        affine_qmv_rows_u56<bits, 16u, R>(lhs, packed, scales, biases, out, dims, batch, simd_gid, simd_lid, tile);
    }
}

#define QMV_ROWS_U56(B, R) template [[host_name("affine_qmv_fast_rows_u" #B "_gs64_f32_r" #R)]] kernel void \
    affine_qmv_rows_u56_gs64_f32<B, R>(device const float*, device const uint*, device const bfloat*, \
    device const bfloat*, device float*, constant uint4&, constant uint&, uint, uint, uint2);
QMV_ROWS_U56(5, 4) QMV_ROWS_U56(5, 8) QMV_ROWS_U56(6, 4) QMV_ROWS_U56(6, 8)

// Four reduced rows of the aligned u5/u6 qmv, for the fused epilogues
// of the TTS code predictor. Same loop and same associations as
// `affine_qmv_aligned_u56`: each row equals bit for bit that of the single qmv.
template <uint bits, uint values>
static inline void affine_qmv_aligned_u56_rows4(
    device const float* lhs, device const uint* packed,
    device const bfloat* scales, device const bfloat* biases,
    uint4 dims, uint row_base, uint simd_lid, uint batch, thread float* reduced
) {
    #pragma METAL fp contract(off)
    const uint row_bytes = dims.z * 4u;
    const device uchar* ws = (const device uchar*)packed +
        row_base * row_bytes + simd_lid * bits * (values / 8u);
    const device float* x = lhs + batch * dims.y + simd_lid * values;
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < dims.y; k += values * 32u) {
        float xt[values];
        float sum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < values / 4u; ++i) {
            const float4 v = float4(*((const device packed_float4*)(x + 4u * i)));
            xt[4u * i] = v.x;
            xt[4u * i + 1u] = v.y;
            xt[4u * i + 2u] = v.z;
            xt[4u * i + 3u] = v.w;
            sum += v.x + v.y + v.z + v.w;
        }
        #pragma unroll
        for (uint row = 0u; row < 4u; ++row) {
            uint words[6];
            if (values == 32u) {
                const device uint* w = (const device uint*)(ws + row * row_bytes);
                const uint4 v = uint4(*((const device packed_uint4*)w));
                words[0] = v.x; words[1] = v.y; words[2] = v.z; words[3] = v.w;
                words[4] = w[4];
                if (bits == 6u) words[5] = w[5];
            } else {
                const device ushort* w = (const device ushort*)(ws + row * row_bytes);
                const ushort4 v = ushort4(*((const device packed_ushort4*)w));
                words[0] = v.x; words[1] = v.y; words[2] = v.z; words[3] = v.w;
                words[4] = w[4];
                if (bits == 6u) words[5] = w[5];
            }
            const uint affine = (row_base + row) * dims.w + k / 64u + simd_lid / (64u / values);
            float scale = 0.0f, bias = 0.0f;
            if ((simd_lid % (64u / values)) == 0u) {
                scale = float(scales[affine]);
                bias = float(biases[affine]);
            }
            scale = simd_shuffle(scale, simd_lid & ~(64u / values - 1u));
            bias = simd_shuffle(bias, simd_lid & ~(64u / values - 1u));
            float accum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < values; ++i) {
                const uint word = i * bits / values;
                const uint shift = i * bits % values;
                uint q = uint(words[word]) >> shift;
                if (shift + bits > values) q |= uint(words[word + 1u]) << (values - shift);
                accum = fma(xt[i], float(q & ((1u << bits) - 1u)), accum);
            }
            result[row] = fma(scale, accum, fma(sum, bias, result[row]));
        }
        ws += 32u * bits * (values / 8u);
        x += values * 32u;
    }
    #pragma unroll
    for (uint row = 0u; row < 4u; ++row) {
        reduced[row] = simd_sum(result[row]);
    }
}

// gate + up + SwiGLU in one dispatch (u6 gs64, aligned rows): both qmvs
// are those of `affine_qmv_fast_aligned_u6_gs64_f32` and the activation reuses
// `swiglu_f32` identically.
kernel void affine_gate_up_swiglu_aligned_u6_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* gate_packed [[buffer(1)]],
    device const bfloat* gate_scales [[buffer(2)]],
    device const bfloat* gate_biases [[buffer(3)]],
    device const uint* up_packed [[buffer(4)]],
    device const bfloat* up_scales [[buffer(5)]],
    device const bfloat* up_biases [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant uint4& dims [[buffer(8)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    float gate[4];
    float up[4];
    if (dims.y % 1024u == 0u) {
        affine_qmv_aligned_u56_rows4<6u, 32u>(lhs, gate_packed, gate_scales, gate_biases, dims, row_base, simd_lid, tile.x, gate);
        affine_qmv_aligned_u56_rows4<6u, 32u>(lhs, up_packed, up_scales, up_biases, dims, row_base, simd_lid, tile.x, up);
    } else {
        affine_qmv_aligned_u56_rows4<6u, 16u>(lhs, gate_packed, gate_scales, gate_biases, dims, row_base, simd_lid, tile.x, gate);
        affine_qmv_aligned_u56_rows4<6u, 16u>(lhs, up_packed, up_scales, up_biases, dims, row_base, simd_lid, tile.x, up);
    }
    if (simd_lid == 0u) {
        #pragma unroll
        for (uint row = 0u; row < 4u; ++row) {
            const float g = gate[row];
            out[tile.x * dims.x + row_base + row] = (g / (1.0f + exp(-g))) * up[row];
        }
    }
}

// Aligned u6 gs64 qmv followed by the residual addition: same sum as
// `weighted_sum_add_topk_f32` with a single score of 1.
kernel void affine_qmv_residual_aligned_u6_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    float reduced[4];
    if (dims.y % 1024u == 0u) {
        affine_qmv_aligned_u56_rows4<6u, 32u>(lhs, packed, scales, biases, dims, row_base, simd_lid, tile.x, reduced);
    } else {
        affine_qmv_aligned_u56_rows4<6u, 16u>(lhs, packed, scales, biases, dims, row_base, simd_lid, tile.x, reduced);
    }
    if (simd_lid == 0u) {
        #pragma unroll
        for (uint row = 0u; row < 4u; ++row) {
            const uint index = tile.x * dims.x + row_base + row;
            float acc = residual[index];
            acc += reduced[row] * 1.0f;
            out[index] = acc;
        }
    }
}

// q, k and v in one dispatch (aligned u6 gs64, three non-concatenated weights):
// the `split` bounds are multiples of 8, so each threadgroup belongs to a
// single projection and computes its rows like the single aligned qmv.
kernel void affine_qkv3_aligned_u6_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* q_packed [[buffer(1)]],
    device const bfloat* q_scales [[buffer(2)]],
    device const bfloat* q_biases [[buffer(3)]],
    device const uint* k_packed [[buffer(4)]],
    device const bfloat* k_scales [[buffer(5)]],
    device const bfloat* k_biases [[buffer(6)]],
    device const uint* v_packed [[buffer(7)]],
    device const bfloat* v_scales [[buffer(8)]],
    device const bfloat* v_biases [[buffer(9)]],
    device float* out [[buffer(10)]],
    constant uint4& dims [[buffer(11)]],
    constant uint2& split [[buffer(12)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint row = tile.y * 8u + simd_gid * 4u;
    const bool is_q = row < split.x;
    const bool is_k = !is_q && row < split.y;
    device const uint* packed = is_q ? q_packed : (is_k ? k_packed : v_packed);
    device const bfloat* scales = is_q ? q_scales : (is_k ? k_scales : v_scales);
    device const bfloat* biases = is_q ? q_biases : (is_k ? k_biases : v_biases);
    const uint base = is_q ? 0u : (is_k ? split.x : split.y);
    float reduced[4];
    if (dims.y % 1024u == 0u) {
        affine_qmv_aligned_u56_rows4<6u, 32u>(lhs, packed, scales, biases, dims, row - base, simd_lid, 0u, reduced);
    } else {
        affine_qmv_aligned_u56_rows4<6u, 16u>(lhs, packed, scales, biases, dims, row - base, simd_lid, 0u, reduced);
    }
    if (simd_lid == 0u) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            out[row + r] = reduced[r];
        }
    }
}

// Ported from reti, crates/saragossa/src/kernels.metal (same author).
// u6 gs64 QMM: BATCHED variant of the u6 qmv. The qmv handles one input row per
// dispatch, so a prefill of N rows rereads all weights N times; on the
// Qwen3-TTS talker (dense, u6), that was the dominant cost. Here each thread
// dequantizes a weight ONCE and applies it to all rows of the batch, which
// amortizes the memory read, by far the dominant cost.
//
// The batch is capped at U6_QMM_MAX_BATCH rows per dispatch; the host splits
// beyond that. The accumulation order is identical to the qmv (same columns per
// thread, same simd_sum) of the scalar qmv. The aligned u6 qmv now groups
// sixteen products: in strict verification, the host replicates this aligned qmv.
#define U6_QMM_MAX_BATCH 8u

kernel void affine_qmm_batched_u6_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& batch [[buffer(6)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint row = tile.y * 2u + simd_gid;
    if (row >= out_dim) {
        return;
    }
    const uint batch_base = tile.x * U6_QMM_MAX_BATCH;
    const uint batch_count = min(U6_QMM_MAX_BATCH, batch - batch_base);

    const uint row_base = row * packed_cols;
    // Accumulators in NAMED registers: a dynamically indexed array would go
    // to local memory and cancel the gain.
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const device float* x = lhs + batch_base * in_dim;

    // scale/bias only change every 64 elements; since `col` advances by 32,
    // they are constant over two iterations. Reloading them every round added
    // two reads per weight for two useful flops.
    const device bfloat* row_scales = scales + row * groups;
    const device bfloat* row_biases = biases + row * groups;
    uint cached_group = 0xffffffffu;
    float scale = 0.0f;
    float bias = 0.0f;

    for (uint col = simd_lid; col < in_dim; col += 32u) {
        const uint group = min(col >> 6u, groups - 1u);
        if (group != cached_group) {
            cached_group = group;
            scale = float(row_scales[group]);
            bias = float(row_biases[group]);
        }
        // Dequantization done ONCE, reused by all rows of the batch.
        const uint q = unpack_u6_affine(packed, packed_cols, row_base, col);
        const float w = (float(q) * scale) + bias;
        a0 += x[col] * w;
        if (batch_count > 1u) { a1 += x[in_dim + col] * w; }
        if (batch_count > 2u) { a2 += x[2u * in_dim + col] * w; }
        if (batch_count > 3u) { a3 += x[3u * in_dim + col] * w; }
        if (batch_count > 4u) { a4 += x[4u * in_dim + col] * w; }
        if (batch_count > 5u) { a5 += x[5u * in_dim + col] * w; }
        if (batch_count > 6u) { a6 += x[6u * in_dim + col] * w; }
        if (batch_count > 7u) { a7 += x[7u * in_dim + col] * w; }
    }

    const float s0 = simd_sum(a0);
    const float s1 = simd_sum(a1);
    const float s2 = simd_sum(a2);
    const float s3 = simd_sum(a3);
    const float s4 = simd_sum(a4);
    const float s5 = simd_sum(a5);
    const float s6 = simd_sum(a6);
    const float s7 = simd_sum(a7);
    if (simd_lid == 0u) {
        device float* o = out + batch_base * out_dim + row;
        o[0] = s0;
        if (batch_count > 1u) { o[out_dim] = s1; }
        if (batch_count > 2u) { o[2u * out_dim] = s2; }
        if (batch_count > 3u) { o[3u * out_dim] = s3; }
        if (batch_count > 4u) { o[4u * out_dim] = s4; }
        if (batch_count > 5u) { o[5u * out_dim] = s5; }
        if (batch_count > 6u) { o[6u * out_dim] = s6; }
        if (batch_count > 7u) { o[7u * out_dim] = s7; }
    }
}

kernel void affine_qmv_fast_aligned_u8_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    if (simd_gid >= simdgroups) {
        return;
    }
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    if (row_base >= out_dim) {
        return;
    }

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row >= out_dim) {
                continue;
            }
            const device uint* row_words = ws + row * packed_cols;
            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / 16u;
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
            }
            result[row] += accum;
        }

        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qmv_fast_u8_gs64_align64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    if (simd_gid >= simdgroups) {
        return;
    }
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    if (row_base >= out_dim) {
        return;
    }

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint full_blocks = in_dim / values_per_block;
    for (uint block = 0u; block < full_blocks; ++block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row >= out_dim) {
                continue;
            }
            const device uint* row_words = ws + row * packed_cols;
            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / 16u;
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                const uint base = word * values_per_word;
                accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
            }
            result[row] += accum;
        }

        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x += values_per_block;
    }

    const uint tail_values = in_dim - full_blocks * values_per_block;
    if (tail_values > 0u) {
        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row >= out_dim) {
                continue;
            }
            const device uint* row_words = ws + row * packed_cols;
            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint value_offset = (word * 32u + simd_lid) * values_per_word;
                if (value_offset >= tail_values) {
                    continue;
                }
                const uint packed_word = row_words[word * 32u];
                const uint group = value_offset / 64u;
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                const uint x_offset = word * 32u * values_per_word;
                accum += x[x_offset] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                accum += x[x_offset + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                accum += x[x_offset + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                accum += x[x_offset + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
            }
            result[row] += accum;
        }
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qmv_plus_one_fast_aligned_u8_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* extra_packed [[buffer(4)]],
    device const bfloat* extra_scales [[buffer(5)]],
    device const bfloat* extra_biases [[buffer(6)]],
    device float* out [[buffer(7)]],
    device float* extra_out [[buffer(8)]],
    constant uint4& dims [[buffer(9)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint out_groups = (out_dim + 7u) / 8u;

    if (tile.y == out_groups) {
        if (simd_gid != 0u) {
            return;
        }
        const device uint* ws = extra_packed + simd_lid;
        const device bfloat* scale_base = extra_scales;
        const device bfloat* bias_base = extra_biases;
        const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

        float result = 0.0f;
        for (uint k = 0u; k < in_dim; k += values_per_block) {
            float xt[16];
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint base = word * values_per_word;
                const uint x_offset = word * 32u * values_per_word;
                xt[base] = x[x_offset];
                xt[base + 1u] = x[x_offset + 1u];
                xt[base + 2u] = x[x_offset + 2u];
                xt[base + 3u] = x[x_offset + 3u];
            }

            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = ws[word * 32u];
                const uint group = (simd_lid + word * 32u) / 16u;
                const float scale = scale_base[group];
                const float bias = bias_base[group];
                const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
            }
            result += accum;

            ws += words_per_block;
            scale_base += values_per_block / 64u;
            bias_base += values_per_block / 64u;
            x += values_per_block;
        }

        const float reduced = simd_sum(result);
        if (simd_lid == 0u) {
            extra_out[tile.x] = reduced;
        }
        return;
    }
    if (tile.y > out_groups) {
        return;
    }

    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const uint out_row = row_base + row;
            if (out_row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                float accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint packed_word = row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 16u;
                    const float scale = scale_base[row * groups + group];
                    const float bias = bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
                }
                result[row] += accum;
            }
        }

        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const uint out_row = row_base + row;
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && out_row < out_dim) {
            out[tile.x * out_dim + out_row] = reduced;
        }
    }
}

// oQ Qwen3.6/MoE case: shared_expert_gate = a single u8 gs64 output
// (1x2048). The historical fast u8 qmv requires out_dim % 8 == 0, so this weight
// otherwise falls back to the generic kernel. This one keeps exactly the same
// u8 gs64 dequant as `affine_qmv_fast_aligned_u8_gs64_f32`, but with a single
// simdgroup and a single scalar reduction.
kernel void affine_qmv_one_fast_u8_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;

    const device uint* ws = packed + simd_lid;
    const device bfloat* scale_base = scales;
    const device bfloat* bias_base = biases;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float result = 0.0f;
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        float accum = 0.0f;
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint packed_word = ws[word * 32u];
            const uint group = (simd_lid + word * 32u) / 16u;
            const float scale = scale_base[group];
            const float bias = bias_base[group];
            const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
        }
        result += accum;

        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x += values_per_block;
    }

    const float reduced = simd_sum(result);
    if (simd_lid == 0u) {
        out[tile.x] = reduced;
    }
}

// Small-M (M=2) 8-bit qmm: variant of `affine_qmv_fast_aligned_u8` handling
// TWO activation rows, the weight word being read ONCE and reused for
// the 2 rows (disjoint r0/r1 accumulators, same per-row accumulation order
// as the u8 qmv, bit-identical output to 2 calls). For the light-batch
// duo on DWQ models (attention/LA/lm_head in 8-bit gs64).
// lhs = [2, in_dim]; out = [2, out_dim]; dims = [out_dim, in_dim, packed_cols, groups].
kernel void affine_qmm2_fast_aligned_u8_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    if (simd_gid >= simdgroups) {
        return;
    }
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    if (row_base >= out_dim) {
        return;
    }

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x0 = lhs + simd_lid * values_per_word;
    const device float* x1 = lhs + in_dim + simd_lid * values_per_word;

    float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt0[16];
        float xt1[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt0[base] = x0[x_offset];
            xt0[base + 1u] = x0[x_offset + 1u];
            xt0[base + 2u] = x0[x_offset + 2u];
            xt0[base + 3u] = x0[x_offset + 3u];
            xt1[base] = x1[x_offset];
            xt1[base + 1u] = x1[x_offset + 1u];
            xt1[base + 2u] = x1[x_offset + 2u];
            xt1[base + 3u] = x1[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device uint* row_words = ws + row * packed_cols;
            float ac0 = 0.0f;
            float ac1 = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / 16u;
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                const uint base = word * values_per_word;
                const float w0 = (float(packed_word & 0x000000ffu) * scale) + bias;
                const float w1 = (float((packed_word >> 8u) & 0x000000ffu) * scale) + bias;
                const float w2 = (float((packed_word >> 16u) & 0x000000ffu) * scale) + bias;
                const float w3 = (float((packed_word >> 24u) & 0x000000ffu) * scale) + bias;
                ac0 += xt0[base] * w0;
                ac0 += xt0[base + 1u] * w1;
                ac0 += xt0[base + 2u] * w2;
                ac0 += xt0[base + 3u] * w3;
                ac1 += xt1[base] * w0;
                ac1 += xt1[base + 1u] * w1;
                ac1 += xt1[base + 2u] * w2;
                ac1 += xt1[base + 3u] * w3;
            }
            r0[row] += ac0;
            r1[row] += ac1;
        }

        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x0 += values_per_block;
        x1 += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float v0 = simd_sum(r0[row]);
        const float v1 = simd_sum(r1[row]);
        if (simd_lid == 0u) {
            out[row_base + row] = v0;
            out[out_dim + row_base + row] = v1;
        }
    }
}

// oQ8 gs128 variants: same u8 packing as gs64, but one scale/bias covers
// 128 values instead of 64. The intra-block group becomes position/128, and the
// scales/biases cursor advances by 512/128 groups per block.
kernel void affine_qmv_fast_aligned_u8_gs128_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row >= out_dim) {
                continue;
            }
            const device uint* row_words = ws + row * packed_cols;
            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / 32u;
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
            }
            result[row] += accum;
        }

        ws += words_per_block;
        scale_base += values_per_block / 128u;
        bias_base += values_per_block / 128u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

// Card 43 A: mirror affine_qmv_fast_aligned_u8_gs128_f32, including its
// row guard, per-lane K order, block accumulator and simd_sum. Only loads differ:
// uint4 transactions are shuffled back to simd_lid + word*32; float4 is unpacked
// before the scalar affine products. Keep the reference's contraction policy
// (no local fp pragma); both kernels use the same library/fast-math options.
// Host guards guarantee K%512 == 0, N%8 == 0 and a 16-byte packed offset.
static inline void qwen4_dec_shared_vec_qmv(
    device const float* lhs,
    device const uint* packed,
    device const bfloat* scales,
    device const bfloat* biases,
    device float* out,
    constant uint4& dims,
    uint simd_gid,
    uint simd_lid,
    uint2 tile
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            const float4 v = *((const device float4*)(x + x_offset));
            xt[base] = v.x;
            xt[base + 1u] = v.y;
            xt[base + 2u] = v.z;
            xt[base + 3u] = v.w;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row >= out_dim) {
                continue;
            }
            const device uint* row_words = ws + row * packed_cols;
            const uint4 words = ((const device uint4*)(row_words - simd_lid))[simd_lid];
            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint source_lane = simd_lid / 4u + word * 8u;
                const uint4 shuffled = uint4(
                    simd_shuffle(words.x, source_lane), simd_shuffle(words.y, source_lane),
                    simd_shuffle(words.z, source_lane), simd_shuffle(words.w, source_lane));
                const uint packed_word = shuffled[simd_lid % 4u];
                const uint group = (simd_lid + word * 32u) / 32u;
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                const uint base = word * values_per_word;
                accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
            }
            result[row] += accum;
        }

        ws += words_per_block;
        scale_base += values_per_block / 128u;
        bias_base += values_per_block / 128u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void qwen4_dec_shared_vec_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    qwen4_dec_shared_vec_qmv(lhs, packed, scales, biases, out, dims, simd_gid, lane, tile);
}

// Gate and up share a dispatch (grid.z), retaining their separate f32 stores
// before the existing SwiGLU. No dependent phase is scheduled concurrently.
kernel void qwen4_dec_shared_gate_up_vec_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* gate_packed [[buffer(1)]],
    device const bfloat* gate_scales [[buffer(2)]],
    device const bfloat* gate_biases [[buffer(3)]],
    device float* gate_out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    device const uint* up_packed [[buffer(6)]],
    device const bfloat* up_scales [[buffer(7)]],
    device const bfloat* up_biases [[buffer(8)]],
    device float* up_out [[buffer(9)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tile [[threadgroup_position_in_grid]]
) {
    qwen4_dec_shared_vec_qmv(lhs,
        tile.z == 0u ? gate_packed : up_packed,
        tile.z == 0u ? gate_scales : up_scales,
        tile.z == 0u ? gate_biases : up_biases,
        tile.z == 0u ? gate_out : up_out,
        dims, simd_gid, lane, tile.xy);
}

kernel void affine_qmv_fast_aligned_u8_gs64_dot4_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    if (row_base >= out_dim) {
        return;
    }

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float4 xt[4];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint x_offset = word * 32u * values_per_word;
            xt[word] = float4(x[x_offset], x[x_offset + 1u], x[x_offset + 2u], x[x_offset + 3u]);
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row >= out_dim) {
                continue;
            }
            const device uint* row_words = ws + row * packed_cols;
            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / 16u;
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                accum += dot4_u8_affine(packed_word, xt[word], scale, bias);
            }
            result[row] += accum;
        }

        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qmv_fast_aligned_u8_gs128_dot4_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    if (row_base >= out_dim) {
        return;
    }

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float4 xt[4];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint x_offset = word * 32u * values_per_word;
            xt[word] = float4(x[x_offset], x[x_offset + 1u], x[x_offset + 2u], x[x_offset + 3u]);
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row >= out_dim) {
                continue;
            }
            const device uint* row_words = ws + row * packed_cols;
            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / 32u;
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                accum += dot4_u8_affine(packed_word, xt[word], scale, bias);
            }
            result[row] += accum;
        }

        ws += words_per_block;
        scale_base += values_per_block / 128u;
        bias_base += values_per_block / 128u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qmv_fast_aligned_u8_gs64_tg128_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 4u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    if (simd_gid >= simdgroups) {
        return;
    }
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    // N is a multiple of 8, but a TG128/TG256 tile covers 16/32 rows.
    // Do not read the neighboring blocks when the weight is a view of a concat.
    if (row_base >= out_dim) {
        return;
    }

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device uint* row_words = ws + row * packed_cols;
            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / 16u;
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                const uint base = word * values_per_word;
                accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
            }
            result[row] += accum;
        }

        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qmv_fast_aligned_u8_gs128_tg128_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 4u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    if (simd_gid >= simdgroups) {
        return;
    }
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    // N is a multiple of 8, but a TG128/TG256 tile covers 16/32 rows.
    // Do not read the neighboring blocks when the weight is a view of a concat.
    if (row_base >= out_dim) {
        return;
    }

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device uint* row_words = ws + row * packed_cols;
            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / 32u;
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                const uint base = word * values_per_word;
                accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
            }
            result[row] += accum;
        }

        ws += words_per_block;
        scale_base += values_per_block / 128u;
        bias_base += values_per_block / 128u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qmv_fast_aligned_u8_gs64_tg256_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 8u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    if (simd_gid >= simdgroups) {
        return;
    }
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    // N is a multiple of 8, but a TG128/TG256 tile covers 16/32 rows.
    // Do not read the neighboring blocks when the weight is a view of a concat.
    if (row_base >= out_dim) {
        return;
    }

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device uint* row_words = ws + row * packed_cols;
            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / 16u;
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                const uint base = word * values_per_word;
                accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
            }
            result[row] += accum;
        }

        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qmv_fast_aligned_u8_gs128_tg256_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 8u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    if (simd_gid >= simdgroups) {
        return;
    }
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    // N is a multiple of 8, but a TG128/TG256 tile covers 16/32 rows.
    // Do not read the neighboring blocks when the weight is a view of a concat.
    if (row_base >= out_dim) {
        return;
    }

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device uint* row_words = ws + row * packed_cols;
            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / 32u;
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                const uint base = word * values_per_word;
                accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
            }
            result[row] += accum;
        }

        ws += words_per_block;
        scale_base += values_per_block / 128u;
        bias_base += values_per_block / 128u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qmm2_fast_aligned_u8_gs128_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x0 = lhs + simd_lid * values_per_word;
    const device float* x1 = lhs + in_dim + simd_lid * values_per_word;

    float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt0[16];
        float xt1[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt0[base] = x0[x_offset];
            xt0[base + 1u] = x0[x_offset + 1u];
            xt0[base + 2u] = x0[x_offset + 2u];
            xt0[base + 3u] = x0[x_offset + 3u];
            xt1[base] = x1[x_offset];
            xt1[base + 1u] = x1[x_offset + 1u];
            xt1[base + 2u] = x1[x_offset + 2u];
            xt1[base + 3u] = x1[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device uint* row_words = ws + row * packed_cols;
            float ac0 = 0.0f;
            float ac1 = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / 32u;
                const float scale = scale_base[row * groups + group];
                const float bias = bias_base[row * groups + group];
                const uint base = word * values_per_word;
                const float w0 = (float(packed_word & 0x000000ffu) * scale) + bias;
                const float w1 = (float((packed_word >> 8u) & 0x000000ffu) * scale) + bias;
                const float w2 = (float((packed_word >> 16u) & 0x000000ffu) * scale) + bias;
                const float w3 = (float((packed_word >> 24u) & 0x000000ffu) * scale) + bias;
                ac0 += xt0[base] * w0;
                ac0 += xt0[base + 1u] * w1;
                ac0 += xt0[base + 2u] * w2;
                ac0 += xt0[base + 3u] * w3;
                ac1 += xt1[base] * w0;
                ac1 += xt1[base + 1u] * w1;
                ac1 += xt1[base + 2u] * w2;
                ac1 += xt1[base + 3u] * w3;
            }
            r0[row] += ac0;
            r1[row] += ac1;
        }

        ws += words_per_block;
        scale_base += values_per_block / 128u;
        bias_base += values_per_block / 128u;
        x0 += values_per_block;
        x1 += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float v0 = simd_sum(r0[row]);
        const float v1 = simd_sum(r1[row]);
        if (simd_lid == 0u) {
            out[row_base + row] = v0;
            out[out_dim + row_base + row] = v1;
        }
    }
}

// Small-M (M=2) qmm: variant of `affine_qmv_fast_aligned` handling TWO
// activation rows at a time, the weight being read ONLY ONCE per word and reused
// for the 2 rows → V_batch ≈ 1.1·D (see STEP 1). Output bit-identical to 2
// calls of the aligned one. For MTP speculative verify (depth-1, M=K+1=2).
// lhs = [2, in_dim]; out = [2, out_dim]; dims = [out_dim, in_dim, packed_cols, groups].
kernel void affine_qmm2_fast_aligned_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact, f32 CPU oracle): explicit
    // fma() products, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // off; solo and row-wise verification return the same bits.
    #pragma METAL fp contract(off)
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* ws = ((const device uchar*)packed) +
        row_base * row_bytes + simd_lid * 8u;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x0 = lhs + simd_lid * values_per_thread;
    const device float* x1 = lhs + in_dim + simd_lid * values_per_thread;

    float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        float xt0[16];
        float xt1[16];
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (uint i = 0u; i < values_per_thread; i += 4u) {
            const float a0 = x0[i]; const float a1 = x0[i + 1u];
            const float a2 = x0[i + 2u]; const float a3 = x0[i + 3u];
            s0 += a0 + a1 + a2 + a3;
            xt0[i] = a0; xt0[i + 1u] = a1 * 0.0625f; xt0[i + 2u] = a2 * 0.00390625f; xt0[i + 3u] = a3 * 0.000244140625f;
            const float c0 = x1[i]; const float c1 = x1[i + 1u];
            const float c2 = x1[i + 2u]; const float c3 = x1[i + 3u];
            s1 += c0 + c1 + c2 + c3;
            xt1[i] = c0; xt1[i + 1u] = c1 * 0.0625f; xt1[i + 2u] = c2 * 0.00390625f; xt1[i + 3u] = c3 * 0.000244140625f;
        }
        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
            const float scale = scale_base[row * groups];
            const float bias = bias_base[row * groups];
            float ac0 = 0.0f;
            float ac1 = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {
                const ushort word = w16[i];
                ac0 = fma(xt0[4u * i], float(word & 0x000fu), ac0);
                ac0 = fma(xt0[4u * i + 1u], float(word & 0x00f0u), ac0);
                ac0 = fma(xt0[4u * i + 2u], float(word & 0x0f00u), ac0);
                ac0 = fma(xt0[4u * i + 3u], float(word & 0xf000u), ac0);
                ac1 = fma(xt1[4u * i], float(word & 0x000fu), ac1);
                ac1 = fma(xt1[4u * i + 1u], float(word & 0x00f0u), ac1);
                ac1 = fma(xt1[4u * i + 2u], float(word & 0x0f00u), ac1);
                ac1 = fma(xt1[4u * i + 3u], float(word & 0xf000u), ac1);
            }
            r0[row] = fma(scale, ac0, fma(s0, bias, r0[row]));
            r1[row] = fma(scale, ac1, fma(s1, bias, r1[row]));
        }
        ws += 256u;
        scale_base += 8u;
        bias_base += 8u;
        x0 += block_size;
        x1 += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float v0 = simd_sum(r0[row]);
        const float v1 = simd_sum(r1[row]);
        if (simd_lid == 0u) {
            out[row_base + row] = v0;
            out[out_dim + row_base + row] = v1;
        }
    }
}

// ROWS=8 variant of `affine_qmm2_fast_aligned_u4_gs64_f32`: a
// threadgroup handles 8 lhs rows (tile.x) for 8 weight rows (tile.y),
// the weights of a block are decoded once then applied to the 8 rows. Same
// accumulation order as the qmv, results within a few ULPs. Rows
// beyond `batch` (last partial block) are ignored.
kernel void affine_qmm8_fast_aligned_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& batch [[buffer(6)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact, f32 CPU oracle): explicit
    // fma() products, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // off; solo and row-wise verification return the same bits.
    #pragma METAL fp contract(off)
    constexpr uint ROWS = 8u;
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    const uint m_base = tile.x * ROWS;
    if (m_base >= batch) { return; }
    const uint rows_here = min(ROWS, batch - m_base);

    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* ws = ((const device uchar*)packed) +
        row_base * row_bytes + simd_lid * 8u;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + m_base * in_dim + simd_lid * values_per_thread;

    float acc[4][ROWS];
    for (uint row = 0u; row < 4u; ++row) {
        for (uint m = 0u; m < ROWS; ++m) { acc[row][m] = 0.0f; }
    }
    // The lhs rows beyond `batch` recompute the last valid row
    // (cost of the partial block alone), their results are not written.
    const uint last_row = rows_here - 1u;
    for (uint k = 0u; k < in_dim; k += block_size) {
        // 4 weight rows × 4 16-bit words: read once, kept in registers.
        ushort words[4][4];
        float scale[4];
        float bias[4];
        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
            words[row][0] = w16[0];
            words[row][1] = w16[1];
            words[row][2] = w16[2];
            words[row][3] = w16[3];
            scale[row] = scale_base[row * groups];
            bias[row] = bias_base[row * groups];
        }
        for (uint m = 0u; m < ROWS; ++m) {
            const device float* xm = x + min(m, last_row) * in_dim;
            float xt[16];
            float sum = 0.0f;
            for (uint i = 0u; i < values_per_thread; i += 4u) {
                const float x0 = xm[i];
                const float x1 = xm[i + 1u];
                const float x2 = xm[i + 2u];
                const float x3 = xm[i + 3u];
                sum += x0 + x1 + x2 + x3;
                xt[i] = x0;
                xt[i + 1u] = x1 * 0.0625f;
                xt[i + 2u] = x2 * 0.00390625f;
                xt[i + 3u] = x3 * 0.000244140625f;
            }
            for (uint row = 0u; row < results_per_simdgroup; ++row) {
                float accum = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const ushort word = words[row][i];
                    accum = fma(xt[4u * i], float(word & 0x000fu), accum);
                    accum = fma(xt[4u * i + 1u], float(word & 0x00f0u), accum);
                    accum = fma(xt[4u * i + 2u], float(word & 0x0f00u), accum);
                    accum = fma(xt[4u * i + 3u], float(word & 0xf000u), accum);
                }
                acc[row][m] = fma(scale[row], accum, fma(sum, bias[row], acc[row][m]));
            }
        }
        ws += 256u;
        scale_base += 8u;
        bias_base += 8u;
        x += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        for (uint m = 0u; m < ROWS; ++m) {
            const float reduced = simd_sum(acc[row][m]);
            if (simd_lid == 0u && m < rows_here) {
                out[(m_base + m) * out_dim + row_base + row] = reduced;
            }
        }
    }
}

kernel void affine_qmm2_fast_aligned_u3_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 8u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const uint scale_step_per_thread = 8u;
    const device uint* ws = packed + row_base * packed_cols;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x0 = lhs + simd_lid * values_per_thread;
    const device float* x1 = lhs + in_dim + simd_lid * values_per_thread;

    float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        float xt0[8];
        float xt1[8];
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (uint i = 0u; i < values_per_thread; ++i) {
            xt0[i] = x0[i];
            xt1[i] = x1[i];
            s0 += x0[i];
            s1 += x1[i];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device uint* row_words = ws + row * packed_cols;
            const uint pack24 = load_u3x8_pack24(row_words, simd_lid);
            const float scale = scale_base[row * groups];
            const float bias = bias_base[row * groups];
            float ac0 = 0.0f;
            float ac1 = 0.0f;
            const uint q0 = (pack24 >> 0u) & 0x07u;
            const uint q1 = (pack24 >> 3u) & 0x07u;
            const uint q2 = (pack24 >> 6u) & 0x07u;
            const uint q3 = (pack24 >> 9u) & 0x07u;
            const uint q4 = (pack24 >> 12u) & 0x07u;
            const uint q5 = (pack24 >> 15u) & 0x07u;
            const uint q6 = (pack24 >> 18u) & 0x07u;
            const uint q7 = (pack24 >> 21u) & 0x07u;
            ac0 += xt0[0] * float(q0); ac1 += xt1[0] * float(q0);
            ac0 += xt0[1] * float(q1); ac1 += xt1[1] * float(q1);
            ac0 += xt0[2] * float(q2); ac1 += xt1[2] * float(q2);
            ac0 += xt0[3] * float(q3); ac1 += xt1[3] * float(q3);
            ac0 += xt0[4] * float(q4); ac1 += xt1[4] * float(q4);
            ac0 += xt0[5] * float(q5); ac1 += xt1[5] * float(q5);
            ac0 += xt0[6] * float(q6); ac1 += xt1[6] * float(q6);
            ac0 += xt0[7] * float(q7); ac1 += xt1[7] * float(q7);
            r0[row] += scale * ac0 + s0 * bias;
            r1[row] += scale * ac1 + s1 * bias;
        }
        ws += 24u;
        scale_base += 4u;
        bias_base += 4u;
        x0 += block_size;
        x1 += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float v0 = simd_sum(r0[row]);
        const float v1 = simd_sum(r1[row]);
        if (simd_lid == 0u) {
            out[row_base + row] = v0;
            out[out_dim + row_base + row] = v1;
        }
    }
}

kernel void swiglu_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& len [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) {
        return;
    }
    const float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

kernel void geglu_tanh_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& len [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) {
        return;
    }
    const float g = gate[gid];
    const float inner = 0.7978846f * (g + 0.044715f * g * g * g);
    // NOTE: the fast-math tanh goes through exp(2x) and overflows to NaN as soon as inner≈44
    // (large Gemma activations push inner≈4690). The argument is saturated:
    // tanh(±20)=±1 exactly in f32, like the saturating CPU reference f32::tanh.
    out[gid] = (0.5f * g * (1.0f + tanh(clamp(inner, -20.0f, 20.0f)))) * up[gid];
}

// Deinterleaves the batched q_proj projection `[seq, 2*q_dim]` (per-head layout
// `[q_head | gate_head]`, `start = head*2*head_dim`) into `q [seq, q_dim]` and
// `gate [seq, q_dim]`. BATCHED version (seq rows) of `split_q_gate_f32` (decode).
kernel void split_q_gate_rows_f32(
    device const float* proj [[buffer(0)]],
    device float* q [[buffer(1)]],
    device float* gate [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint seq = dims.x;
    const uint num_heads = dims.y;
    const uint head_dim = dims.z;
    const uint q_dim = num_heads * head_dim;
    const uint total = seq * q_dim;
    if (gid >= total) { return; }
    const uint row = gid / q_dim;
    const uint j = gid % q_dim;
    const uint head = j / head_dim;
    const uint col = j % head_dim;
    const uint row_stride = dims.w == 0u ? 2u * q_dim : dims.w;
    const uint base = row * row_stride + head * 2u * head_dim;
    q[gid] = proj[base + col];
    gate[gid] = proj[base + head_dim + col];
}

// Batched output gate: `out[i] = ctx[i] * sigmoid(gate[i])` over `seq*q_dim`.
kernel void attn_gate_rows_f32(
    device const float* ctx [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) { return; }
    const float g = 1.0f / (1.0f + exp(-gate[gid]));
    out[gid] = ctx[gid] * g;
}

kernel void accumulate_scaled_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    constant uint& len [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) {
        return;
    }
    dst[gid] += src[gid] * scale;
}

kernel void add_scaled_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant uint& len [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) {
        return;
    }
    out[gid] = left[gid] + right[gid] * scale;
}

kernel void linear_attn_conv_silu_f32(
    device const float* qkv [[buffer(0)]],
    device const float* conv_weight [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device float* conv_out [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    uint channel [[thread_position_in_grid]]
) {
    const uint conv_dim = dims.x;
    const uint kernel_width = dims.y;
    if (channel >= conv_dim || kernel_width == 0u) {
        return;
    }

    const uint keep = kernel_width - 1u;
    float acc = 0.0f;
    for (uint k = 0u; k < kernel_width; ++k) {
        const float input = (k < keep) ? conv_state[k * conv_dim + channel] : qkv[channel];
        acc += input * conv_weight[channel * kernel_width + k];
    }
    conv_out[channel] = acc / (1.0f + exp(-acc));

    if (keep > 0u) {
        for (uint row = 0u; row + 1u < keep; ++row) {
            conv_state[row * conv_dim + channel] = conv_state[(row + 1u) * conv_dim + channel];
        }
        conv_state[(keep - 1u) * conv_dim + channel] = qkv[channel];
    }
}

kernel void linear_attn_conv_silu_k4_f32(
    device const float* qkv [[buffer(0)]],
    device const float* conv_weight [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device float* conv_out [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    uint channel [[thread_position_in_grid]]
) {
    const uint conv_dim = dims.x;
    const uint kernel_width = dims.y;
    if (channel >= conv_dim || kernel_width != 4u) {
        return;
    }

    const uint idx0 = channel;
    const uint idx1 = conv_dim + channel;
    const uint idx2 = (2u * conv_dim) + channel;
    const uint w = channel * 4u;
    const float x = qkv[channel];
    float acc = 0.0f;
    acc += conv_state[idx0] * conv_weight[w];
    acc += conv_state[idx1] * conv_weight[w + 1u];
    acc += conv_state[idx2] * conv_weight[w + 2u];
    acc += x * conv_weight[w + 3u];
    conv_out[channel] = acc / (1.0f + exp(-acc));

    conv_state[idx0] = conv_state[idx1];
    conv_state[idx1] = conv_state[idx2];
    conv_state[idx2] = x;
}

kernel void linear_attn_norm_gates_f32(
    device const float* conv_out [[buffer(0)]],
    device const float* beta_input [[buffer(1)]],
    device const float* gate_input [[buffer(2)]],
    device const float* a_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* q_norm [[buffer(5)]],
    device float* k_norm [[buffer(6)]],
    device float* beta [[buffer(7)]],
    device float* decay [[buffer(8)]],
    constant uint4& dims [[buffer(9)]],
    constant float2& scales [[buffer(10)]],
    uint lane [[thread_index_in_threadgroup]],
    uint item [[threadgroup_position_in_grid]]
) {
    const uint key_heads = dims.x;
    const uint value_heads = dims.y;
    const uint key_head_dim = dims.z;
    const uint key_dim = key_heads * key_head_dim;

    if (item < key_heads) {
        const uint base = item * key_head_dim;
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (uint col = lane; col < key_head_dim; col += 32u) {
            const float q = conv_out[base + col];
            const float k = conv_out[key_dim + base + col];
            q_ss += q * q;
            k_ss += k * k;
        }
        const float q_mean = simd_sum(q_ss) / float(key_head_dim);
        const float k_mean = simd_sum(k_ss) / float(key_head_dim);
        const float q_inv = rsqrt(q_mean + 1.0e-6f) * scales.x;
        const float k_inv = rsqrt(k_mean + 1.0e-6f) * scales.y;
        for (uint col = lane; col < key_head_dim; col += 32u) {
            q_norm[base + col] = conv_out[base + col] * q_inv;
            k_norm[base + col] = conv_out[key_dim + base + col] * k_inv;
        }
    }

    if (item < value_heads && lane == 0u) {
        const float b = beta_input[item];
        beta[item] = 1.0f / (1.0f + exp(-b));
        const float dt_arg = gate_input[item] + dt_bias[item];
        const float dt = (dt_arg > 20.0f) ? dt_arg : log(1.0f + exp(dt_arg));
        decay[item] = exp(-exp(a_log[item]) * dt);
    }
}

kernel void linear_attn_norm_gates_dk128_f32(
    device const float* conv_out [[buffer(0)]],
    device const float* beta_input [[buffer(1)]],
    device const float* gate_input [[buffer(2)]],
    device const float* a_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* q_norm [[buffer(5)]],
    device float* k_norm [[buffer(6)]],
    device float* beta [[buffer(7)]],
    device float* decay [[buffer(8)]],
    constant uint4& dims [[buffer(9)]],
    constant float2& scales [[buffer(10)]],
    uint lane [[thread_index_in_threadgroup]],
    uint item [[threadgroup_position_in_grid]]
) {
    const uint key_heads = dims.x;
    const uint value_heads = dims.y;
    const uint key_head_dim = dims.z;
    if (key_head_dim != 128u) {
        return;
    }
    const uint key_dim = key_heads * 128u;

    if (item < key_heads) {
        const uint base = item * 128u;
        const uint idx0 = base + lane;
        const uint idx1 = idx0 + 32u;
        const uint idx2 = idx0 + 64u;
        const uint idx3 = idx0 + 96u;
        const uint kidx0 = key_dim + idx0;
        const uint kidx1 = key_dim + idx1;
        const uint kidx2 = key_dim + idx2;
        const uint kidx3 = key_dim + idx3;
        const float q0 = conv_out[idx0];
        const float q1 = conv_out[idx1];
        const float q2 = conv_out[idx2];
        const float q3 = conv_out[idx3];
        const float k0 = conv_out[kidx0];
        const float k1 = conv_out[kidx1];
        const float k2 = conv_out[kidx2];
        const float k3 = conv_out[kidx3];
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        q_ss += q0 * q0;
        k_ss += k0 * k0;
        q_ss += q1 * q1;
        k_ss += k1 * k1;
        q_ss += q2 * q2;
        k_ss += k2 * k2;
        q_ss += q3 * q3;
        k_ss += k3 * k3;
        const float q_mean = simd_sum(q_ss) / float(key_head_dim);
        const float k_mean = simd_sum(k_ss) / float(key_head_dim);
        const float q_inv = rsqrt(q_mean + 1.0e-6f) * scales.x;
        const float k_inv = rsqrt(k_mean + 1.0e-6f) * scales.y;
        q_norm[idx0] = q0 * q_inv;
        q_norm[idx1] = q1 * q_inv;
        q_norm[idx2] = q2 * q_inv;
        q_norm[idx3] = q3 * q_inv;
        k_norm[idx0] = k0 * k_inv;
        k_norm[idx1] = k1 * k_inv;
        k_norm[idx2] = k2 * k_inv;
        k_norm[idx3] = k3 * k_inv;
    }

    if (item < value_heads && lane == 0u) {
        const float b = beta_input[item];
        beta[item] = 1.0f / (1.0f + exp(-b));
        const float dt_arg = gate_input[item] + dt_bias[item];
        const float dt = (dt_arg > 20.0f) ? dt_arg : log(1.0f + exp(dt_arg));
        decay[item] = exp(-exp(a_log[item]) * dt);
    }
}

// Flash-Next (`qwen4_exp`): l2 normalization of the q/k heads, `x/√(Σx²+ε)`, ε not
// scaled (transformers `l2norm`), instead of the RMS unit `x/√(Σx²/d+ε)`.
// q then receives `scales.x = d^-½`, k `scales.y = 1`. β/decay gates unchanged.
// NOTE: ε is hard-coded to 1e-6, like transformers `l2norm`, and not the `rms_eps`
// of the config: passing it would change the reference value.
kernel void linear_attn_norm_gates_l2_dk128_f32(
    device const float* conv_out [[buffer(0)]],
    device const float* beta_input [[buffer(1)]],
    device const float* gate_input [[buffer(2)]],
    device const float* a_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* q_norm [[buffer(5)]],
    device float* k_norm [[buffer(6)]],
    device float* beta [[buffer(7)]],
    device float* decay [[buffer(8)]],
    constant uint4& dims [[buffer(9)]],
    constant float2& scales [[buffer(10)]],
    uint lane [[thread_index_in_threadgroup]],
    uint item [[threadgroup_position_in_grid]]
) {
    const uint key_heads = dims.x;
    const uint value_heads = dims.y;
    if (dims.z != 128u) {
        return;
    }
    const uint key_dim = key_heads * 128u;
    if (item < key_heads) {
        const uint base = item * 128u;
        float q[4];
        float k[4];
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            q[i] = conv_out[base + lane + 32u * i];
            k[i] = conv_out[key_dim + base + lane + 32u * i];
            q_ss += q[i] * q[i];
            k_ss += k[i] * k[i];
        }
        const float q_inv = rsqrt(simd_sum(q_ss) + 1.0e-6f) * scales.x;
        const float k_inv = rsqrt(simd_sum(k_ss) + 1.0e-6f) * scales.y;
        for (uint i = 0u; i < 4u; ++i) {
            q_norm[base + lane + 32u * i] = q[i] * q_inv;
            k_norm[base + lane + 32u * i] = k[i] * k_inv;
        }
    }
    if (item < value_heads && lane == 0u) {
        const float b = beta_input[item];
        beta[item] = 1.0f / (1.0f + exp(-b));
        const float dt_arg = gate_input[item] + dt_bias[item];
        const float dt = (dt_arg > 20.0f) ? dt_arg : log(1.0f + exp(dt_arg));
        decay[item] = exp(-exp(a_log[item]) * dt);
    }
}

kernel void linear_attn_norm_gates_inv_dk128_f32(
    device const float* conv_out [[buffer(0)]],
    device const float* beta_input [[buffer(1)]],
    device const float* gate_input [[buffer(2)]],
    device const float* a_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* q_inv [[buffer(5)]],
    device float* k_inv [[buffer(6)]],
    device float* beta [[buffer(7)]],
    device float* decay [[buffer(8)]],
    constant uint4& dims [[buffer(9)]],
    constant float2& scales [[buffer(10)]],
    uint lane [[thread_index_in_threadgroup]],
    uint item [[threadgroup_position_in_grid]]
) {
    const uint key_heads = dims.x;
    const uint value_heads = dims.y;
    const uint key_head_dim = dims.z;
    if (key_head_dim != 128u) {
        return;
    }
    const uint key_dim = key_heads * 128u;

    if (item < key_heads) {
        const uint base = item * 128u;
        const uint idx0 = base + lane;
        const uint idx1 = idx0 + 32u;
        const uint idx2 = idx0 + 64u;
        const uint idx3 = idx0 + 96u;
        const uint kidx0 = key_dim + idx0;
        const uint kidx1 = key_dim + idx1;
        const uint kidx2 = key_dim + idx2;
        const uint kidx3 = key_dim + idx3;
        const float q0 = conv_out[idx0];
        const float q1 = conv_out[idx1];
        const float q2 = conv_out[idx2];
        const float q3 = conv_out[idx3];
        const float k0 = conv_out[kidx0];
        const float k1 = conv_out[kidx1];
        const float k2 = conv_out[kidx2];
        const float k3 = conv_out[kidx3];
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        q_ss += q0 * q0;
        k_ss += k0 * k0;
        q_ss += q1 * q1;
        k_ss += k1 * k1;
        q_ss += q2 * q2;
        k_ss += k2 * k2;
        q_ss += q3 * q3;
        k_ss += k3 * k3;
        const float q_mean = simd_sum(q_ss) / float(key_head_dim);
        const float k_mean = simd_sum(k_ss) / float(key_head_dim);
        if (lane == 0u) {
            q_inv[item] = rsqrt(q_mean + 1.0e-6f) * scales.x;
            k_inv[item] = rsqrt(k_mean + 1.0e-6f) * scales.y;
        }
    }

    if (item < value_heads && lane == 0u) {
        const float b = beta_input[item];
        beta[item] = 1.0f / (1.0f + exp(-b));
        const float dt_arg = gate_input[item] + dt_bias[item];
        const float dt = (dt_arg > 20.0f) ? dt_arg : log(1.0f + exp(dt_arg));
        decay[item] = exp(-exp(a_log[item]) * dt);
    }
}

static inline float linear_attn_conv_k4_channel(
    device const float* qkv,
    device const float* conv_weight,
    device float* conv_state,
    uint conv_dim,
    uint channel
) {
    const uint w = channel * 4u;
    const float x = qkv[channel];
    float acc = 0.0f;
    acc += conv_state[channel] * conv_weight[w];
    acc += conv_state[conv_dim + channel] * conv_weight[w + 1u];
    acc += conv_state[(2u * conv_dim) + channel] * conv_weight[w + 2u];
    acc += x * conv_weight[w + 3u];
    conv_state[channel] = conv_state[conv_dim + channel];
    conv_state[conv_dim + channel] = conv_state[(2u * conv_dim) + channel];
    conv_state[(2u * conv_dim) + channel] = x;
    return acc / (1.0f + exp(-acc));
}

kernel void linear_attn_conv_norm_gates_k4_dk128_f32(
    device const float* qkv [[buffer(0)]],
    device const float* beta_input [[buffer(1)]],
    device const float* gate_input [[buffer(2)]],
    device const float* conv_weight [[buffer(3)]],
    device float* conv_state [[buffer(4)]],
    device const float* a_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]],
    device float* conv_out [[buffer(7)]],
    device float* q_norm [[buffer(8)]],
    device float* k_norm [[buffer(9)]],
    device float* beta [[buffer(10)]],
    device float* decay [[buffer(11)]],
    constant uint4& dims [[buffer(12)]],
    constant float2& scales [[buffer(13)]],
    uint lane [[thread_index_in_threadgroup]],
    uint item [[threadgroup_position_in_grid]]
) {
    const uint key_heads = dims.x;
    const uint value_heads = dims.y;
    const uint key_head_dim = dims.z;
    const uint value_head_dim = dims.w;
    if (key_head_dim != 128u || value_head_dim != 128u) {
        return;
    }

    const uint key_dim = key_heads * 128u;
    const uint conv_dim = (2u * key_dim) + (value_heads * 128u);

    if (item < key_heads) {
        const uint base = item * 128u;
        const uint idx0 = base + lane;
        const uint idx1 = idx0 + 32u;
        const uint idx2 = idx0 + 64u;
        const uint idx3 = idx0 + 96u;
        const uint kidx0 = key_dim + idx0;
        const uint kidx1 = key_dim + idx1;
        const uint kidx2 = key_dim + idx2;
        const uint kidx3 = key_dim + idx3;

        const float q0 = linear_attn_conv_k4_channel(qkv, conv_weight, conv_state, conv_dim, idx0);
        const float q1 = linear_attn_conv_k4_channel(qkv, conv_weight, conv_state, conv_dim, idx1);
        const float q2 = linear_attn_conv_k4_channel(qkv, conv_weight, conv_state, conv_dim, idx2);
        const float q3 = linear_attn_conv_k4_channel(qkv, conv_weight, conv_state, conv_dim, idx3);
        const float k0 = linear_attn_conv_k4_channel(qkv, conv_weight, conv_state, conv_dim, kidx0);
        const float k1 = linear_attn_conv_k4_channel(qkv, conv_weight, conv_state, conv_dim, kidx1);
        const float k2 = linear_attn_conv_k4_channel(qkv, conv_weight, conv_state, conv_dim, kidx2);
        const float k3 = linear_attn_conv_k4_channel(qkv, conv_weight, conv_state, conv_dim, kidx3);
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        q_ss += q0 * q0;
        k_ss += k0 * k0;
        q_ss += q1 * q1;
        k_ss += k1 * k1;
        q_ss += q2 * q2;
        k_ss += k2 * k2;
        q_ss += q3 * q3;
        k_ss += k3 * k3;
        const float q_mean = simd_sum(q_ss) / float(key_head_dim);
        const float k_mean = simd_sum(k_ss) / float(key_head_dim);
        const float q_inv = rsqrt(q_mean + 1.0e-6f) * scales.x;
        const float k_inv = rsqrt(k_mean + 1.0e-6f) * scales.y;
        q_norm[idx0] = q0 * q_inv;
        q_norm[idx1] = q1 * q_inv;
        q_norm[idx2] = q2 * q_inv;
        q_norm[idx3] = q3 * q_inv;
        k_norm[idx0] = k0 * k_inv;
        k_norm[idx1] = k1 * k_inv;
        k_norm[idx2] = k2 * k_inv;
        k_norm[idx3] = k3 * k_inv;
    }

    if (item < value_heads) {
        const uint vbase = (2u * key_dim) + (item * 128u);
        const uint idx0 = vbase + lane;
        const uint idx1 = idx0 + 32u;
        const uint idx2 = idx0 + 64u;
        const uint idx3 = idx0 + 96u;

        conv_out[idx0] = linear_attn_conv_k4_channel(qkv, conv_weight, conv_state, conv_dim, idx0);
        conv_out[idx1] = linear_attn_conv_k4_channel(qkv, conv_weight, conv_state, conv_dim, idx1);
        conv_out[idx2] = linear_attn_conv_k4_channel(qkv, conv_weight, conv_state, conv_dim, idx2);
        conv_out[idx3] = linear_attn_conv_k4_channel(qkv, conv_weight, conv_state, conv_dim, idx3);

        if (lane == 0u) {
            const float b = beta_input[item];
            beta[item] = 1.0f / (1.0f + exp(-b));
            const float dt_arg = gate_input[item] + dt_bias[item];
            const float dt = (dt_arg > 20.0f) ? dt_arg : log(1.0f + exp(dt_arg));
            decay[item] = exp(-exp(a_log[item]) * dt);
        }
    }
}

// Prefill brick #8: BATCHED 4-tap causal conv: token t reads its window [t-3..t]
// from the qkv sequence (or the initial conv_state for t<3), without sequential update of
// conv_state. Output byte-identical to per-token. (The conv_state update for the last 3
// tokens is done by linear_attn_conv_state_finalize_f32.)
static inline float linear_attn_conv_k4_batch_channel(
    device const float* qkv,
    device const float* conv_weight,
    device const float* conv_state0,
    uint conv_dim,
    uint qkv_stride,
    uint channel,
    uint token,
    uint batch
) {
    const uint w = channel * 4u;
    float acc = 0.0f;
    for (int k = 0; k < 4; k++) {
        int p = int(token) - 3 + k;
        float x;
        if (p >= 0) {
            x = qkv[uint(p) * qkv_stride + channel];
        } else {
            x = conv_state0[uint(p + 3) * conv_dim + channel];
        }
        acc += x * conv_weight[w + uint(k)];
    }
    return acc / (1.0f + exp(-acc));
}

// Tree variant (DFlash verification): tap `k` reads the ancestor at distance
// `3 − k` of the token (itself, parent, grandparent...); beyond the root,
// the initial conv state as for `token < 3`. `tree` = [parents..., depths...]
// over `batch` rows. A chain (parent = row − 1) rereads `token − 3 + k`:
// same values, same accumulation order.
static inline float linear_attn_conv_k4_tree_channel(
    device const float* qkv,
    device const float* conv_weight,
    device const float* conv_state0,
    uint conv_dim,
    uint qkv_stride,
    uint channel,
    uint token,
    uint batch,
    constant uint* tree
) {
    const uint w = channel * 4u;
    float x[4];
    uint node = token;
    const int depth = int(tree[batch + token]);
    for (int k = 3; k >= 0; k--) {
        const int p = depth - (3 - k);
        if (p >= 0) {
            x[k] = qkv[node * qkv_stride + channel];
            node = tree[node];
        } else {
            x[k] = conv_state0[uint(p + 3) * conv_dim + channel];
        }
    }
    float acc = 0.0f;
    for (int k = 0; k < 4; k++) {
        acc += x[k] * conv_weight[w + uint(k)];
    }
    return acc / (1.0f + exp(-acc));
}

// Batched conv/norms/gates of a verification tree: copy of the kernel
// `linear_attn_conv_norm_gates_k4_dk128_batch_f32` (left intact) except for the
// conv taps, read along the parents.
kernel void linear_attn_conv_norm_gates_k4_dk128_tree_f32(
    device const float* qkv [[buffer(0)]],
    device const float* beta_input [[buffer(1)]],
    device const float* gate_input [[buffer(2)]],
    device const float* conv_weight [[buffer(3)]],
    device const float* conv_state0 [[buffer(4)]],
    device const float* a_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]],
    device float* conv_out [[buffer(7)]],
    device float* q_norm [[buffer(8)]],
    device float* k_norm [[buffer(9)]],
    device float* beta [[buffer(10)]],
    device float* decay [[buffer(11)]],
    constant uint4& dims [[buffer(12)]],
    constant float2& scales [[buffer(13)]],
    constant uint& batch [[buffer(14)]],
    constant uint2& strides [[buffer(15)]],
    constant uint* tree [[buffer(16)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint key_heads = dims.x;
    const uint value_heads = dims.y;
    const uint key_head_dim = dims.z;
    const uint value_head_dim = dims.w;
    if (key_head_dim != 128u || value_head_dim != 128u) {
        return;
    }
    const uint item = tg.x;
    const uint token = tg.y;
    if (token >= batch) {
        return;
    }
    const uint key_dim = key_heads * 128u;
    const uint conv_dim = (2u * key_dim) + (value_heads * 128u);
    const uint qrow = token * key_dim;
    const uint crow = token * conv_dim;
    const uint grow = token * value_heads;
    const uint qkv_stride = strides.x;
    const uint gin = token * strides.y;

    if (item < key_heads) {
        const uint base = item * 128u;
        const uint l0 = base + lane, l1 = l0 + 32u, l2 = l0 + 64u, l3 = l0 + 96u;
        const uint k0c = key_dim + l0, k1c = key_dim + l1, k2c = key_dim + l2, k3c = key_dim + l3;
        const float q0 = linear_attn_conv_k4_tree_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l0, token, batch, tree);
        const float q1 = linear_attn_conv_k4_tree_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l1, token, batch, tree);
        const float q2 = linear_attn_conv_k4_tree_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l2, token, batch, tree);
        const float q3 = linear_attn_conv_k4_tree_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l3, token, batch, tree);
        const float kk0 = linear_attn_conv_k4_tree_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, k0c, token, batch, tree);
        const float kk1 = linear_attn_conv_k4_tree_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, k1c, token, batch, tree);
        const float kk2 = linear_attn_conv_k4_tree_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, k2c, token, batch, tree);
        const float kk3 = linear_attn_conv_k4_tree_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, k3c, token, batch, tree);
        float q_ss = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        float k_ss = kk0 * kk0 + kk1 * kk1 + kk2 * kk2 + kk3 * kk3;
        const float q_inv = rsqrt(simd_sum(q_ss) / float(key_head_dim) + 1.0e-6f) * scales.x;
        const float k_inv = rsqrt(simd_sum(k_ss) / float(key_head_dim) + 1.0e-6f) * scales.y;
        q_norm[qrow + l0] = q0 * q_inv;
        q_norm[qrow + l1] = q1 * q_inv;
        q_norm[qrow + l2] = q2 * q_inv;
        q_norm[qrow + l3] = q3 * q_inv;
        k_norm[qrow + l0] = kk0 * k_inv;
        k_norm[qrow + l1] = kk1 * k_inv;
        k_norm[qrow + l2] = kk2 * k_inv;
        k_norm[qrow + l3] = kk3 * k_inv;
    }

    if (item < value_heads) {
        const uint vbase = (2u * key_dim) + (item * 128u);
        const uint l0 = vbase + lane, l1 = l0 + 32u, l2 = l0 + 64u, l3 = l0 + 96u;
        conv_out[crow + l0] = linear_attn_conv_k4_tree_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l0, token, batch, tree);
        conv_out[crow + l1] = linear_attn_conv_k4_tree_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l1, token, batch, tree);
        conv_out[crow + l2] = linear_attn_conv_k4_tree_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l2, token, batch, tree);
        conv_out[crow + l3] = linear_attn_conv_k4_tree_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l3, token, batch, tree);
        if (lane == 0u) {
            const float b = beta_input[gin + item];
            beta[grow + item] = 1.0f / (1.0f + exp(-b));
            const float dt_arg = gate_input[gin + item] + dt_bias[item];
            const float dt = (dt_arg > 20.0f) ? dt_arg : log(1.0f + exp(dt_arg));
            decay[grow + item] = exp(-exp(a_log[item]) * dt);
        }
    }
}

kernel void linear_attn_conv_norm_gates_k4_dk128_batch_f32(
    device const float* qkv [[buffer(0)]],
    device const float* beta_input [[buffer(1)]],
    device const float* gate_input [[buffer(2)]],
    device const float* conv_weight [[buffer(3)]],
    device const float* conv_state0 [[buffer(4)]],
    device const float* a_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]],
    device float* conv_out [[buffer(7)]],
    device float* q_norm [[buffer(8)]],
    device float* k_norm [[buffer(9)]],
    device float* beta [[buffer(10)]],
    device float* decay [[buffer(11)]],
    constant uint4& dims [[buffer(12)]],
    constant float2& scales [[buffer(13)]],
    constant uint& batch [[buffer(14)]],
    // (stride of the qkv rows, stride of the beta/gate rows): conv_dim and
    // value_heads in prefill, concatenated qkv+z and beta+gate rows in verification.
    constant uint2& strides [[buffer(15)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint key_heads = dims.x;
    const uint value_heads = dims.y;
    const uint key_head_dim = dims.z;
    const uint value_head_dim = dims.w;
    if (key_head_dim != 128u || value_head_dim != 128u) {
        return;
    }
    const uint item = tg.x;
    const uint token = tg.y;
    if (token >= batch) {
        return;
    }
    const uint key_dim = key_heads * 128u;
    const uint conv_dim = (2u * key_dim) + (value_heads * 128u);
    const uint qrow = token * key_dim;
    const uint crow = token * conv_dim;
    const uint grow = token * value_heads;
    const uint qkv_stride = strides.x;
    const uint gin = token * strides.y;

    if (item < key_heads) {
        const uint base = item * 128u;
        const uint l0 = base + lane, l1 = l0 + 32u, l2 = l0 + 64u, l3 = l0 + 96u;
        const uint k0c = key_dim + l0, k1c = key_dim + l1, k2c = key_dim + l2, k3c = key_dim + l3;
        const float q0 = linear_attn_conv_k4_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l0, token, batch);
        const float q1 = linear_attn_conv_k4_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l1, token, batch);
        const float q2 = linear_attn_conv_k4_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l2, token, batch);
        const float q3 = linear_attn_conv_k4_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l3, token, batch);
        const float kk0 = linear_attn_conv_k4_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, k0c, token, batch);
        const float kk1 = linear_attn_conv_k4_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, k1c, token, batch);
        const float kk2 = linear_attn_conv_k4_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, k2c, token, batch);
        const float kk3 = linear_attn_conv_k4_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, k3c, token, batch);
        float q_ss = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        float k_ss = kk0 * kk0 + kk1 * kk1 + kk2 * kk2 + kk3 * kk3;
        const float q_inv = rsqrt(simd_sum(q_ss) / float(key_head_dim) + 1.0e-6f) * scales.x;
        const float k_inv = rsqrt(simd_sum(k_ss) / float(key_head_dim) + 1.0e-6f) * scales.y;
        q_norm[qrow + l0] = q0 * q_inv;
        q_norm[qrow + l1] = q1 * q_inv;
        q_norm[qrow + l2] = q2 * q_inv;
        q_norm[qrow + l3] = q3 * q_inv;
        k_norm[qrow + l0] = kk0 * k_inv;
        k_norm[qrow + l1] = kk1 * k_inv;
        k_norm[qrow + l2] = kk2 * k_inv;
        k_norm[qrow + l3] = kk3 * k_inv;
    }

    if (item < value_heads) {
        const uint vbase = (2u * key_dim) + (item * 128u);
        const uint l0 = vbase + lane, l1 = l0 + 32u, l2 = l0 + 64u, l3 = l0 + 96u;
        conv_out[crow + l0] = linear_attn_conv_k4_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l0, token, batch);
        conv_out[crow + l1] = linear_attn_conv_k4_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l1, token, batch);
        conv_out[crow + l2] = linear_attn_conv_k4_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l2, token, batch);
        conv_out[crow + l3] = linear_attn_conv_k4_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, l3, token, batch);
        if (lane == 0u) {
            const float b = beta_input[gin + item];
            beta[grow + item] = 1.0f / (1.0f + exp(-b));
            const float dt_arg = gate_input[gin + item] + dt_bias[item];
            const float dt = (dt_arg > 20.0f) ? dt_arg : log(1.0f + exp(dt_arg));
            decay[grow + item] = exp(-exp(a_log[item]) * dt);
        }
    }
}

// Flash-Next (`qwen4_exp`) variant of the batched conv + norms + gates: per
// token, the same arithmetic as the single-row sequence `linear_attn_conv_silu_k4_f32`
// then `linear_attn_norm_gates_l2_dk128_f32` (l2 norm `x/√(Σx²+ε)`, ε = 1e-6
// unscaled, q times `scales.x = d^-½`, k times `scales.y = 1`), so a batch of
// rows gives the bits of the replay (rows_exact.rs). The conv taps follow the
// single-row kernel's order: the three state rows, then the token itself.
static inline float linear_attn_conv_k4_l2_batch_channel(
    device const float* qkv,
    device const float* conv_weight,
    device const float* conv_state0,
    uint conv_dim,
    uint qkv_stride,
    uint channel,
    uint token
) {
    const uint w = channel * 4u;
    float tap[4];
    for (int k = 0; k < 4; k++) {
        const int p = int(token) - 3 + k;
        tap[k] = p >= 0 ? qkv[uint(p) * qkv_stride + channel]
                        : conv_state0[uint(p + 3) * conv_dim + channel];
    }
    float acc = 0.0f;
    acc += tap[0] * conv_weight[w];
    acc += tap[1] * conv_weight[w + 1u];
    acc += tap[2] * conv_weight[w + 2u];
    acc += tap[3] * conv_weight[w + 3u];
    return acc / (1.0f + exp(-acc));
}

kernel void linear_attn_conv_norm_gates_k4_dk128_l2_batch_f32(
    device const float* qkv [[buffer(0)]],
    device const float* beta_input [[buffer(1)]],
    device const float* gate_input [[buffer(2)]],
    device const float* conv_weight [[buffer(3)]],
    device const float* conv_state0 [[buffer(4)]],
    device const float* a_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]],
    device float* conv_out [[buffer(7)]],
    device float* q_norm [[buffer(8)]],
    device float* k_norm [[buffer(9)]],
    device float* beta [[buffer(10)]],
    device float* decay [[buffer(11)]],
    constant uint4& dims [[buffer(12)]],
    constant float2& scales [[buffer(13)]],
    constant uint& batch [[buffer(14)]],
    constant uint2& strides [[buffer(15)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint key_heads = dims.x;
    const uint value_heads = dims.y;
    if (dims.z != 128u || dims.w != 128u) {
        return;
    }
    const uint item = tg.x;
    const uint token = tg.y;
    if (token >= batch) {
        return;
    }
    const uint key_dim = key_heads * 128u;
    const uint conv_dim = (2u * key_dim) + (value_heads * 128u);
    const uint qrow = token * key_dim;
    const uint crow = token * conv_dim;
    const uint grow = token * value_heads;
    const uint qkv_stride = strides.x;
    const uint gin = token * strides.y;

    if (item < key_heads) {
        const uint base = item * 128u;
        float q[4];
        float k[4];
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            const uint c = base + lane + 32u * i;
            q[i] = linear_attn_conv_k4_l2_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, c, token);
            k[i] = linear_attn_conv_k4_l2_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, key_dim + c, token);
            q_ss += q[i] * q[i];
            k_ss += k[i] * k[i];
        }
        const float q_inv = rsqrt(simd_sum(q_ss) + 1.0e-6f) * scales.x;
        const float k_inv = rsqrt(simd_sum(k_ss) + 1.0e-6f) * scales.y;
        for (uint i = 0u; i < 4u; ++i) {
            q_norm[qrow + base + lane + 32u * i] = q[i] * q_inv;
            k_norm[qrow + base + lane + 32u * i] = k[i] * k_inv;
        }
    }

    if (item < value_heads) {
        const uint vbase = (2u * key_dim) + (item * 128u) + lane;
        for (uint i = 0u; i < 4u; ++i) {
            const uint c = vbase + 32u * i;
            conv_out[crow + c] = linear_attn_conv_k4_l2_batch_channel(qkv, conv_weight, conv_state0, conv_dim, qkv_stride, c, token);
        }
        if (lane == 0u) {
            const float b = beta_input[gin + item];
            beta[grow + item] = 1.0f / (1.0f + exp(-b));
            const float dt_arg = gate_input[gin + item] + dt_bias[item];
            const float dt = (dt_arg > 20.0f) ? dt_arg : log(1.0f + exp(dt_arg));
            decay[grow + item] = exp(-exp(a_log[item]) * dt);
        }
    }
}

// Slides conv_state by `batch` tokens: window of the last 3 tokens of the
// sequence, negative tokens coming from the input state. `in_place` (dims.w) reads
// the state in state_out itself (each thread reads its three values before writing);
// otherwise state_in is the initial state and state_out a capture (MTP verification).
kernel void linear_attn_conv_state_shift_f32(
    device const float* qkv [[buffer(0)]],
    device const float* state_in [[buffer(1)]],
    device float* state_out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // (conv_dim, batch, qkv_stride, in_place)
    uint gid [[thread_position_in_grid]]
) {
    const uint conv_dim = dims.x;
    const int batch = int(dims.y);
    const uint qkv_stride = dims.z;
    if (gid >= conv_dim) {
        return;
    }
    device const float* src = (dims.w != 0u) ? (device const float*)state_out : state_in;
    float w[3];
    for (int k = 0; k < 3; k++) {
        const int p = batch - 3 + k;
        w[k] = (p >= 0) ? qkv[uint(p) * qkv_stride + gid] : src[uint(p + 3) * conv_dim + gid];
    }
    for (uint k = 0u; k < 3u; k++) {
        state_out[k * conv_dim + gid] = w[k];
    }
}

// Conv window after row `dims.y` of a verification tree: its last three
// taps (grandparent, parent, itself) following the parents, the input state
// beyond the root. `tree` = [parents..., depths...] over `dims.w`
// rows. For a chain: `linear_attn_conv_state_shift_f32` at `batch = row + 1`.
kernel void linear_attn_conv_state_tree_f32(
    device const float* qkv [[buffer(0)]],
    device const float* state_in [[buffer(1)]],
    device float* state_out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // (conv_dim, row, qkv_stride, rows)
    constant uint* tree [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint conv_dim = dims.x;
    const uint qkv_stride = dims.z;
    if (gid >= conv_dim) {
        return;
    }
    uint node = dims.y;
    const int depth = int(tree[dims.w + node]);
    float w[3];
    for (int k = 2; k >= 0; k--) {
        const int p = depth - (2 - k);
        if (p >= 0) {
            w[k] = qkv[node * qkv_stride + gid];
            node = tree[node];
        } else {
            w[k] = state_in[uint(p + 3) * conv_dim + gid];
        }
    }
    for (uint k = 0u; k < 3u; k++) {
        state_out[k * conv_dim + gid] = w[k];
    }
}

kernel void linear_attn_gated_delta_f32(
    device const float* conv_out [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* decay [[buffer(4)]],
    device float* ssm_state [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint4& dims [[buffer(7)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: FMA contraction off: solo and the row-wise or tree variants
    // return the same bits (rows_exact.rs). Under fast-math, the compiler
    // contracts the same source differently depending on the kernel.
    #pragma METAL fp contract(off)
    const uint value_heads = dims.x;
    const uint value_head_dim = dims.y;
    const uint key_head_dim = dims.z;
    const uint repeat = dims.w;
    const uint value_head = tile.y;
    const uint value_col = tile.x;
    if (value_head >= value_heads || value_col >= value_head_dim || repeat == 0u) {
        return;
    }

    const uint key_heads = value_heads / repeat;
    const uint key_dim = key_heads * key_head_dim;
    const uint key_head = value_head / repeat;
    const uint key_base = key_head * key_head_dim;
    const uint value_index = value_head * value_head_dim + value_col;
    const uint state_base = value_index * key_head_dim;
    const float d = decay[value_head];

    float kv_part = 0.0f;
    for (uint col = lane; col < key_head_dim; col += 32u) {
        const uint state_index = state_base + col;
        const float decayed = ssm_state[state_index] * d;
        ssm_state[state_index] = decayed;
        kv_part += decayed * k_norm[key_base + col];
    }
    const float kv_mem = simd_sum(kv_part);
    const float v = conv_out[key_dim * 2u + value_index];
    const float delta = (v - kv_mem) * beta[value_head];

    float y_part = 0.0f;
    for (uint col = lane; col < key_head_dim; col += 32u) {
        const uint state_index = state_base + col;
        const float updated = ssm_state[state_index] + delta * k_norm[key_base + col];
        ssm_state[state_index] = updated;
        y_part += updated * q_norm[key_base + col];
    }
    const float out = simd_sum(y_part);
    if (lane == 0u) {
        y[value_index] = out;
    }
}

kernel void linear_attn_gated_delta_dk128_tg4_f32(
    device const float* conv_out [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* decay [[buffer(4)]],
    device float* ssm_state [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint4& dims [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    // NOTE: FMA contraction off: solo and the row-wise or tree variants
    // return the same bits (rows_exact.rs). Under fast-math, the compiler
    // contracts the same source differently depending on the kernel.
    #pragma METAL fp contract(off)
    const uint value_heads = dims.x;
    const uint value_head_dim = dims.y;
    const uint key_head_dim = dims.z;
    const uint repeat = dims.w;
    const uint lane = tid.x;
    const uint value_col = gid.y;
    const uint value_head = gid.z;
    if (value_head >= value_heads || value_col >= value_head_dim || repeat == 0u || lane >= 32u || key_head_dim != 128u) {
        return;
    }

    const uint key_heads = value_heads / repeat;
    const uint key_dim = key_heads * key_head_dim;
    const uint key_head = value_head / repeat;
    const uint key_base = key_head * key_head_dim;
    const uint value_index = value_head * value_head_dim + value_col;
    const uint state_base = value_index * key_head_dim;
    const float d = decay[value_head];

    const uint idx0 = state_base + lane;
    const uint idx1 = idx0 + 32u;
    const uint idx2 = idx0 + 64u;
    const uint idx3 = idx0 + 96u;
    const uint key0 = key_base + lane;
    const uint key1 = key0 + 32u;
    const uint key2 = key0 + 64u;
    const uint key3 = key0 + 96u;

    float state0 = ssm_state[idx0] * d;
    float state1 = ssm_state[idx1] * d;
    float state2 = ssm_state[idx2] * d;
    float state3 = ssm_state[idx3] * d;

    float kv_part = 0.0f;
    kv_part += state0 * k_norm[key0];
    kv_part += state1 * k_norm[key1];
    kv_part += state2 * k_norm[key2];
    kv_part += state3 * k_norm[key3];
    const float kv_mem = simd_sum(kv_part);
    const float v = conv_out[key_dim * 2u + value_index];
    const float delta = (v - kv_mem) * beta[value_head];

    state0 += delta * k_norm[key0];
    state1 += delta * k_norm[key1];
    state2 += delta * k_norm[key2];
    state3 += delta * k_norm[key3];

    float y_part = 0.0f;
    y_part += state0 * q_norm[key0];
    y_part += state1 * q_norm[key1];
    y_part += state2 * q_norm[key2];
    y_part += state3 * q_norm[key3];
    const float out = simd_sum(y_part);
    if (lane == 0u) {
        y[value_index] = out;
    }

    ssm_state[idx0] = state0;
    ssm_state[idx1] = state1;
    ssm_state[idx2] = state2;
    ssm_state[idx3] = state3;
}

kernel void linear_attn_gated_delta_seq_dk128_tg4_f32(
    device const float* conv_out [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* decay [[buffer(4)]],
    device float* ssm_state [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint4& dims [[buffer(7)]],
    constant uint& steps [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    // NOTE: FMA contraction off: solo and the row-wise or tree variants
    // return the same bits (rows_exact.rs). Under fast-math, the compiler
    // contracts the same source differently depending on the kernel.
    #pragma METAL fp contract(off)
    const uint value_heads = dims.x;
    const uint value_head_dim = dims.y;
    const uint key_head_dim = dims.z;
    const uint repeat = dims.w;
    const uint lane = tid.x;
    const uint value_col = gid.y;
    const uint value_head = gid.z;
    if (value_head >= value_heads || value_col >= value_head_dim || repeat == 0u || lane >= 32u || key_head_dim != 128u) {
        return;
    }

    const uint key_heads = value_heads / repeat;
    const uint key_dim = key_heads * 128u;
    const uint value_dim = value_heads * value_head_dim;
    const uint conv_dim = (2u * key_dim) + value_dim;
    const uint key_head = value_head / repeat;
    const uint key_base = key_head * 128u;
    const uint value_index = value_head * value_head_dim + value_col;
    const uint state_base = value_index * 128u;

    const uint idx0 = state_base + lane;
    const uint idx1 = idx0 + 32u;
    const uint idx2 = idx0 + 64u;
    const uint idx3 = idx0 + 96u;
    const uint key0 = key_base + lane;
    const uint key1 = key0 + 32u;
    const uint key2 = key0 + 64u;
    const uint key3 = key0 + 96u;

    float state0 = ssm_state[idx0];
    float state1 = ssm_state[idx1];
    float state2 = ssm_state[idx2];
    float state3 = ssm_state[idx3];

    for (uint t = 0u; t < steps; ++t) {
        const uint key_offset = t * key_dim;
        const uint value_offset = t * value_dim;
        const uint conv_offset = t * conv_dim;
        const uint gate_offset = t * value_heads;
        const float d = decay[gate_offset + value_head];
        const float beta_v = beta[gate_offset + value_head];

        state0 *= d;
        state1 *= d;
        state2 *= d;
        state3 *= d;

        const float k0 = k_norm[key_offset + key0];
        const float k1 = k_norm[key_offset + key1];
        const float k2 = k_norm[key_offset + key2];
        const float k3 = k_norm[key_offset + key3];
        float kv_part = 0.0f;
        kv_part += state0 * k0;
        kv_part += state1 * k1;
        kv_part += state2 * k2;
        kv_part += state3 * k3;
        const float kv_mem = simd_sum(kv_part);
        const float v = conv_out[conv_offset + (2u * key_dim) + value_index];
        const float delta = (v - kv_mem) * beta_v;

        state0 += delta * k0;
        state1 += delta * k1;
        state2 += delta * k2;
        state3 += delta * k3;

        const float q0 = q_norm[key_offset + key0];
        const float q1 = q_norm[key_offset + key1];
        const float q2 = q_norm[key_offset + key2];
        const float q3 = q_norm[key_offset + key3];
        float y_part = 0.0f;
        y_part += state0 * q0;
        y_part += state1 * q1;
        y_part += state2 * q2;
        y_part += state3 * q3;
        const float out = simd_sum(y_part);
        if (lane == 0u) {
            y[value_offset + value_index] = out;
        }
    }

    ssm_state[idx0] = state0;
    ssm_state[idx1] = state1;
    ssm_state[idx2] = state2;
    ssm_state[idx3] = state3;
}

// Rows reserved in the scan journal: 8 captures + the final row in
// a chain, up to 16 rows of a DFlash verification tree (B ≤ 15).
constant constexpr uint LINEAR_ATTN_JOURNAL_ROWS = 16u;

// Variant of the previous kernel that also writes the SSM state after each step `t <
// capture_count` into `capture_t` (row-wise verification: intermediate states
// for rollback), instead of one delta dispatch per row followed by a state
// copy per capture. Same arithmetic, same order: final y and state identical.
kernel void linear_attn_gated_delta_seq_capture_dk128_tg4_f32(
    device const float* conv_out [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* decay [[buffer(4)]],
    device float* ssm_state [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint4& dims [[buffer(7)]],
    constant uint& steps [[buffer(8)]],
    constant uint& capture_count [[buffer(9)]],
    device float* capture_0 [[buffer(10)]],
    device float* capture_1 [[buffer(11)]],
    device float* capture_2 [[buffer(12)]],
    device float* capture_3 [[buffer(13)]],
    device float* capture_4 [[buffer(14)]],
    device float* capture_5 [[buffer(15)]],
    device float* capture_6 [[buffer(16)]],
    device float* capture_7 [[buffer(17)]],
    constant uint& journal [[buffer(18)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    // NOTE: FMA contraction off: solo and the row-wise or tree variants
    // return the same bits (rows_exact.rs). Under fast-math, the compiler
    // contracts the same source differently depending on the kernel.
    #pragma METAL fp contract(off)
    const uint value_heads = dims.x;
    const uint value_head_dim = dims.y;
    const uint key_head_dim = dims.z;
    const uint repeat = dims.w;
    const uint lane = tid.x;
    const uint value_col = gid.y;
    const uint value_head = gid.z;
    if (value_head >= value_heads || value_col >= value_head_dim || repeat == 0u || lane >= 32u || key_head_dim != 128u) {
        return;
    }

    const uint key_heads = value_heads / repeat;
    const uint key_dim = key_heads * 128u;
    const uint value_dim = value_heads * value_head_dim;
    const uint conv_dim = (2u * key_dim) + value_dim;
    const uint key_head = value_head / repeat;
    const uint key_base = key_head * 128u;
    const uint value_index = value_head * value_head_dim + value_col;
    const uint state_base = value_index * 128u;

    const uint idx0 = state_base + lane;
    const uint idx1 = idx0 + 32u;
    const uint idx2 = idx0 + 64u;
    const uint idx3 = idx0 + 96u;
    const uint key0 = key_base + lane;
    const uint key1 = key0 + 32u;
    const uint key2 = key0 + 64u;
    const uint key3 = key0 + 96u;

    float state0 = ssm_state[idx0];
    float state1 = ssm_state[idx1];
    float state2 = ssm_state[idx2];
    float state3 = ssm_state[idx3];
    // Journal mode: input state in `capture_0`, then delta/k/decay of each step
    // in `capture_1`; `linear_attn_gated_delta_replay_dk128_tg4_f32` rebuilds
    // the state of a step at rollback (2 state writes per layer instead of 8). k is
    // copied per value head: the replay does not need the GQA factor. Fixed-step
    // layout (LINEAR_ATTN_JOURNAL_ROWS rows): the replay does not depend on the number of scan steps.
    const uint journal_keys = LINEAR_ATTN_JOURNAL_ROWS * value_dim;
    const uint journal_decay = journal_keys + LINEAR_ATTN_JOURNAL_ROWS * value_heads * 128u;
    const uint journal_key_base = value_head * 128u + lane;
    if (journal != 0u) {
        capture_0[idx0] = state0;
        capture_0[idx1] = state1;
        capture_0[idx2] = state2;
        capture_0[idx3] = state3;
    }

    for (uint t = 0u; t < steps; ++t) {
        const uint key_offset = t * key_dim;
        const uint value_offset = t * value_dim;
        const uint conv_offset = t * conv_dim;
        const uint gate_offset = t * value_heads;
        const float d = decay[gate_offset + value_head];
        const float beta_v = beta[gate_offset + value_head];

        state0 *= d;
        state1 *= d;
        state2 *= d;
        state3 *= d;

        const float k0 = k_norm[key_offset + key0];
        const float k1 = k_norm[key_offset + key1];
        const float k2 = k_norm[key_offset + key2];
        const float k3 = k_norm[key_offset + key3];
        float kv_part = 0.0f;
        kv_part += state0 * k0;
        kv_part += state1 * k1;
        kv_part += state2 * k2;
        kv_part += state3 * k3;
        const float kv_mem = simd_sum(kv_part);
        const float v = conv_out[conv_offset + (2u * key_dim) + value_index];
        const float delta = (v - kv_mem) * beta_v;

        state0 += delta * k0;
        state1 += delta * k1;
        state2 += delta * k2;
        state3 += delta * k3;

        const float q0 = q_norm[key_offset + key0];
        const float q1 = q_norm[key_offset + key1];
        const float q2 = q_norm[key_offset + key2];
        const float q3 = q_norm[key_offset + key3];
        float y_part = 0.0f;
        y_part += state0 * q0;
        y_part += state1 * q1;
        y_part += state2 * q2;
        y_part += state3 * q3;
        const float out = simd_sum(y_part);
        if (lane == 0u) {
            y[value_offset + value_index] = out;
        }
        if (journal != 0u) {
            if (lane == 0u) {
                capture_1[value_offset + value_index] = delta;
                if (value_col == 0u) {
                    capture_1[journal_decay + gate_offset + value_head] = d;
                }
            }
            if (value_col == 0u) {
                const uint key_slot = journal_keys + t * value_heads * 128u + journal_key_base;
                capture_1[key_slot] = k0;
                capture_1[key_slot + 32u] = k1;
                capture_1[key_slot + 64u] = k2;
                capture_1[key_slot + 96u] = k3;
            }
        } else if (t < capture_count) {
            device float* capture = capture_0;
            switch (t) {
                case 1u: capture = capture_1; break;
                case 2u: capture = capture_2; break;
                case 3u: capture = capture_3; break;
                case 4u: capture = capture_4; break;
                case 5u: capture = capture_5; break;
                case 6u: capture = capture_6; break;
                case 7u: capture = capture_7; break;
                default: break;
            }
            capture[idx0] = state0;
            capture[idx1] = state1;
            capture[idx2] = state2;
            capture[idx3] = state3;
        }
    }

    ssm_state[idx0] = state0;
    ssm_state[idx1] = state1;
    ssm_state[idx2] = state2;
    ssm_state[idx3] = state3;
}

// Gated-delta scan of a verification tree (DFlash): row `t` starts from
// the state of its parent (`parents[t]`, the input state for the root) instead of
// row `t − 1`. Same arithmetic and same order as the previous kernel along
// each path: a chain gives back its `y` and its journal bit for bit.
// Row states in thread memory (`LINEAR_ATTN_JOURNAL_ROWS` × 4 floats).
// Writes `y` and the delta/k/decay journal of each row (same layout);
// the input state stays intact: rollback replays the accepted path from it.
kernel void linear_attn_gated_delta_tree_journal_dk128_tg4_f32(
    device const float* conv_out [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* decay [[buffer(4)]],
    device const float* ssm_state [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint4& dims [[buffer(7)]],
    constant uint& steps [[buffer(8)]],
    device float* journal [[buffer(9)]],
    constant uint* parents [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    // NOTE: FMA contraction off: solo and the row-wise or tree variants
    // return the same bits (rows_exact.rs). Under fast-math, the compiler
    // contracts the same source differently depending on the kernel.
    #pragma METAL fp contract(off)
    const uint value_heads = dims.x;
    const uint value_head_dim = dims.y;
    const uint key_head_dim = dims.z;
    const uint repeat = dims.w;
    const uint lane = tid.x;
    const uint value_col = gid.y;
    const uint value_head = gid.z;
    if (value_head >= value_heads || value_col >= value_head_dim || repeat == 0u || lane >= 32u
        || key_head_dim != 128u || steps > LINEAR_ATTN_JOURNAL_ROWS) {
        return;
    }

    const uint key_heads = value_heads / repeat;
    const uint key_dim = key_heads * 128u;
    const uint value_dim = value_heads * value_head_dim;
    const uint conv_dim = (2u * key_dim) + value_dim;
    const uint key_head = value_head / repeat;
    const uint key_base = key_head * 128u;
    const uint value_index = value_head * value_head_dim + value_col;
    const uint state_base = value_index * 128u;

    const uint idx0 = state_base + lane;
    const uint key0 = key_base + lane;
    const uint key1 = key0 + 32u;
    const uint key2 = key0 + 64u;
    const uint key3 = key0 + 96u;
    const uint journal_keys = LINEAR_ATTN_JOURNAL_ROWS * value_dim;
    const uint journal_decay = journal_keys + LINEAR_ATTN_JOURNAL_ROWS * value_heads * 128u;
    const uint journal_key_base = value_head * 128u + lane;

    float nodes[LINEAR_ATTN_JOURNAL_ROWS][4];
    for (uint t = 0u; t < steps; ++t) {
        float state0;
        float state1;
        float state2;
        float state3;
        if (t == 0u) {
            state0 = ssm_state[idx0];
            state1 = ssm_state[idx0 + 32u];
            state2 = ssm_state[idx0 + 64u];
            state3 = ssm_state[idx0 + 96u];
        } else {
            const uint parent = parents[t];
            state0 = nodes[parent][0];
            state1 = nodes[parent][1];
            state2 = nodes[parent][2];
            state3 = nodes[parent][3];
        }
        const uint key_offset = t * key_dim;
        const uint value_offset = t * value_dim;
        const uint conv_offset = t * conv_dim;
        const uint gate_offset = t * value_heads;
        const float d = decay[gate_offset + value_head];
        const float beta_v = beta[gate_offset + value_head];

        state0 *= d;
        state1 *= d;
        state2 *= d;
        state3 *= d;

        const float k0 = k_norm[key_offset + key0];
        const float k1 = k_norm[key_offset + key1];
        const float k2 = k_norm[key_offset + key2];
        const float k3 = k_norm[key_offset + key3];
        float kv_part = 0.0f;
        kv_part += state0 * k0;
        kv_part += state1 * k1;
        kv_part += state2 * k2;
        kv_part += state3 * k3;
        const float kv_mem = simd_sum(kv_part);
        const float v = conv_out[conv_offset + (2u * key_dim) + value_index];
        const float delta = (v - kv_mem) * beta_v;

        state0 += delta * k0;
        state1 += delta * k1;
        state2 += delta * k2;
        state3 += delta * k3;

        const float q0 = q_norm[key_offset + key0];
        const float q1 = q_norm[key_offset + key1];
        const float q2 = q_norm[key_offset + key2];
        const float q3 = q_norm[key_offset + key3];
        float y_part = 0.0f;
        y_part += state0 * q0;
        y_part += state1 * q1;
        y_part += state2 * q2;
        y_part += state3 * q3;
        const float out = simd_sum(y_part);
        if (lane == 0u) {
            y[value_offset + value_index] = out;
            journal[value_offset + value_index] = delta;
            if (value_col == 0u) {
                journal[journal_decay + gate_offset + value_head] = d;
            }
        }
        if (value_col == 0u) {
            const uint key_slot = journal_keys + t * value_heads * 128u + journal_key_base;
            journal[key_slot] = k0;
            journal[key_slot + 32u] = k1;
            journal[key_slot + 64u] = k2;
            journal[key_slot + 96u] = k3;
        }
        nodes[t][0] = state0;
        nodes[t][1] = state1;
        nodes[t][2] = state2;
        nodes[t][3] = state3;
    }
}

// Journal-mode rollback: starts from the input state (`initial`) and replays
// `S *= d ; S += delta·k` over `steps` steps with the journal of the previous kernel. Same
// arithmetic, same order and same values as the scan: state bit-identical to the
// capture of step `steps - 1`. `rows[t]` gives the journal row of step `t`:
// `0..steps` in a chain, the accepted path (root included) for a tree, whose
// input state is the state itself (`initial` = `ssm_state`, each thread reads
// its four values before writing them).
kernel void linear_attn_gated_delta_replay_dk128_tg4_f32(
    device const float* initial [[buffer(0)]],
    device const float* journal [[buffer(1)]],
    device float* ssm_state [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    constant uint& steps [[buffer(4)]],
    constant uint* rows [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    // NOTE: FMA contraction off: solo and the row-wise or tree variants
    // return the same bits (rows_exact.rs). Under fast-math, the compiler
    // contracts the same source differently depending on the kernel.
    #pragma METAL fp contract(off)
    const uint value_heads = dims.x;
    const uint value_head_dim = dims.y;
    const uint key_head_dim = dims.z;
    const uint lane = tid.x;
    const uint value_col = gid.y;
    const uint value_head = gid.z;
    if (value_head >= value_heads || value_col >= value_head_dim || lane >= 32u || key_head_dim != 128u) {
        return;
    }
    const uint value_dim = value_heads * value_head_dim;
    const uint value_index = value_head * value_head_dim + value_col;
    const uint state_base = value_index * 128u;
    const uint journal_keys = LINEAR_ATTN_JOURNAL_ROWS * value_dim;
    const uint journal_decay = journal_keys + LINEAR_ATTN_JOURNAL_ROWS * value_heads * 128u;
    const uint idx0 = state_base + lane;
    const uint idx1 = idx0 + 32u;
    const uint idx2 = idx0 + 64u;
    const uint idx3 = idx0 + 96u;
    const uint key0 = value_head * 128u + lane;

    float state0 = initial[idx0];
    float state1 = initial[idx1];
    float state2 = initial[idx2];
    float state3 = initial[idx3];
    for (uint step = 0u; step < steps; ++step) {
        const uint t = rows[step];
        const float d = journal[journal_decay + t * value_heads + value_head];
        const float delta = journal[t * value_dim + value_index];
        const uint key_offset = journal_keys + t * value_heads * 128u;
        state0 *= d;
        state1 *= d;
        state2 *= d;
        state3 *= d;
        state0 += delta * journal[key_offset + key0];
        state1 += delta * journal[key_offset + key0 + 32u];
        state2 += delta * journal[key_offset + key0 + 64u];
        state3 += delta * journal[key_offset + key0 + 96u];
    }
    ssm_state[idx0] = state0;
    ssm_state[idx1] = state1;
    ssm_state[idx2] = state2;
    ssm_state[idx3] = state3;
}

kernel void linear_attn_gated_delta_seq_dk128_bf16_tg4_f32(
    device const float* conv_out [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* decay [[buffer(4)]],
    device bfloat* ssm_state [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint4& dims [[buffer(7)]],
    constant uint& steps [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    // NOTE: FMA contraction off: solo and the row-wise or tree variants
    // return the same bits (rows_exact.rs). Under fast-math, the compiler
    // contracts the same source differently depending on the kernel.
    #pragma METAL fp contract(off)
    const uint value_heads = dims.x;
    const uint value_head_dim = dims.y;
    const uint key_head_dim = dims.z;
    const uint repeat = dims.w;
    const uint lane = tid.x;
    const uint value_col = gid.y;
    const uint value_head = gid.z;
    if (value_head >= value_heads || value_col >= value_head_dim || repeat == 0u || lane >= 32u || key_head_dim != 128u) {
        return;
    }

    const uint key_heads = value_heads / repeat;
    const uint key_dim = key_heads * 128u;
    const uint value_dim = value_heads * value_head_dim;
    const uint conv_dim = (2u * key_dim) + value_dim;
    const uint key_head = value_head / repeat;
    const uint key_base = key_head * 128u;
    const uint value_index = value_head * value_head_dim + value_col;
    const uint state_base = value_index * 128u;

    const uint idx0 = state_base + lane;
    const uint idx1 = idx0 + 32u;
    const uint idx2 = idx0 + 64u;
    const uint idx3 = idx0 + 96u;
    const uint key0 = key_base + lane;
    const uint key1 = key0 + 32u;
    const uint key2 = key0 + 64u;
    const uint key3 = key0 + 96u;

    float state0 = float(ssm_state[idx0]);
    float state1 = float(ssm_state[idx1]);
    float state2 = float(ssm_state[idx2]);
    float state3 = float(ssm_state[idx3]);

    for (uint t = 0u; t < steps; ++t) {
        const uint key_offset = t * key_dim;
        const uint value_offset = t * value_dim;
        const uint conv_offset = t * conv_dim;
        const uint gate_offset = t * value_heads;
        const float d = decay[gate_offset + value_head];
        const float beta_v = beta[gate_offset + value_head];

        state0 *= d;
        state1 *= d;
        state2 *= d;
        state3 *= d;

        const float k0 = k_norm[key_offset + key0];
        const float k1 = k_norm[key_offset + key1];
        const float k2 = k_norm[key_offset + key2];
        const float k3 = k_norm[key_offset + key3];
        float kv_part = 0.0f;
        kv_part += state0 * k0;
        kv_part += state1 * k1;
        kv_part += state2 * k2;
        kv_part += state3 * k3;
        const float kv_mem = simd_sum(kv_part);
        const float v = conv_out[conv_offset + (2u * key_dim) + value_index];
        const float delta = (v - kv_mem) * beta_v;

        state0 += delta * k0;
        state1 += delta * k1;
        state2 += delta * k2;
        state3 += delta * k3;

        const float q0 = q_norm[key_offset + key0];
        const float q1 = q_norm[key_offset + key1];
        const float q2 = q_norm[key_offset + key2];
        const float q3 = q_norm[key_offset + key3];
        float y_part = 0.0f;
        y_part += state0 * q0;
        y_part += state1 * q1;
        y_part += state2 * q2;
        y_part += state3 * q3;
        const float out = simd_sum(y_part);
        if (lane == 0u) {
            y[value_offset + value_index] = out;
        }
    }

    ssm_state[idx0] = bfloat(state0);
    ssm_state[idx1] = bfloat(state1);
    ssm_state[idx2] = bfloat(state2);
    ssm_state[idx3] = bfloat(state3);
}

kernel void linear_attn_gated_delta_dk128_bf16_tg4_f32(
    device const float* conv_out [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* decay [[buffer(4)]],
    device bfloat* ssm_state [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint4& dims [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    // NOTE: FMA contraction off: solo and the row-wise or tree variants
    // return the same bits (rows_exact.rs). Under fast-math, the compiler
    // contracts the same source differently depending on the kernel.
    #pragma METAL fp contract(off)
    const uint value_heads = dims.x;
    const uint value_head_dim = dims.y;
    const uint key_head_dim = dims.z;
    const uint repeat = dims.w;
    const uint lane = tid.x;
    const uint value_col = gid.y;
    const uint value_head = gid.z;
    if (value_head >= value_heads || value_col >= value_head_dim || repeat == 0u || lane >= 32u || key_head_dim != 128u) {
        return;
    }

    const uint key_heads = value_heads / repeat;
    const uint key_dim = key_heads * key_head_dim;
    const uint key_head = value_head / repeat;
    const uint key_base = key_head * key_head_dim;
    const uint value_index = value_head * value_head_dim + value_col;
    const uint state_base = value_index * key_head_dim;
    const float d = decay[value_head];

    const uint idx0 = state_base + lane;
    const uint idx1 = idx0 + 32u;
    const uint idx2 = idx0 + 64u;
    const uint idx3 = idx0 + 96u;
    const uint key0 = key_base + lane;
    const uint key1 = key0 + 32u;
    const uint key2 = key0 + 64u;
    const uint key3 = key0 + 96u;

    float state0 = float(ssm_state[idx0]) * d;
    float state1 = float(ssm_state[idx1]) * d;
    float state2 = float(ssm_state[idx2]) * d;
    float state3 = float(ssm_state[idx3]) * d;

    float kv_part = 0.0f;
    kv_part += state0 * k_norm[key0];
    kv_part += state1 * k_norm[key1];
    kv_part += state2 * k_norm[key2];
    kv_part += state3 * k_norm[key3];
    const float kv_mem = simd_sum(kv_part);
    const float v = conv_out[key_dim * 2u + value_index];
    const float delta = (v - kv_mem) * beta[value_head];

    state0 += delta * k_norm[key0];
    state1 += delta * k_norm[key1];
    state2 += delta * k_norm[key2];
    state3 += delta * k_norm[key3];

    float y_part = 0.0f;
    y_part += state0 * q_norm[key0];
    y_part += state1 * q_norm[key1];
    y_part += state2 * q_norm[key2];
    y_part += state3 * q_norm[key3];
    const float out = simd_sum(y_part);
    if (lane == 0u) {
        y[value_index] = out;
    }

    ssm_state[idx0] = bfloat(state0);
    ssm_state[idx1] = bfloat(state1);
    ssm_state[idx2] = bfloat(state2);
    ssm_state[idx3] = bfloat(state3);
}

kernel void linear_attn_gated_delta_inv_dk128_tg4_f32(
    device const float* conv_out [[buffer(0)]],
    device const float* q_inv [[buffer(1)]],
    device const float* k_inv [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* decay [[buffer(4)]],
    device float* ssm_state [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint4& dims [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    // NOTE: FMA contraction off: solo and the row-wise or tree variants
    // return the same bits (rows_exact.rs). Under fast-math, the compiler
    // contracts the same source differently depending on the kernel.
    #pragma METAL fp contract(off)
    const uint value_heads = dims.x;
    const uint value_head_dim = dims.y;
    const uint key_head_dim = dims.z;
    const uint repeat = dims.w;
    const uint lane = tid.x;
    const uint value_col = gid.y;
    const uint value_head = gid.z;
    if (value_head >= value_heads || value_col >= value_head_dim || repeat == 0u || lane >= 32u || key_head_dim != 128u) {
        return;
    }

    const uint key_heads = value_heads / repeat;
    const uint key_dim = key_heads * 128u;
    const uint key_head = value_head / repeat;
    const uint key_base = key_head * 128u;
    const uint value_index = value_head * value_head_dim + value_col;
    const uint state_base = value_index * 128u;
    const float d = decay[value_head];
    const float q_scale = q_inv[key_head];
    const float k_scale = k_inv[key_head];

    const uint idx0 = state_base + lane;
    const uint idx1 = idx0 + 32u;
    const uint idx2 = idx0 + 64u;
    const uint idx3 = idx0 + 96u;
    const uint key0 = key_base + lane;
    const uint key1 = key0 + 32u;
    const uint key2 = key0 + 64u;
    const uint key3 = key0 + 96u;

    const float k0 = conv_out[key_dim + key0] * k_scale;
    const float k1 = conv_out[key_dim + key1] * k_scale;
    const float k2 = conv_out[key_dim + key2] * k_scale;
    const float k3 = conv_out[key_dim + key3] * k_scale;

    float state0 = ssm_state[idx0] * d;
    float state1 = ssm_state[idx1] * d;
    float state2 = ssm_state[idx2] * d;
    float state3 = ssm_state[idx3] * d;

    float kv_part = 0.0f;
    kv_part += state0 * k0;
    kv_part += state1 * k1;
    kv_part += state2 * k2;
    kv_part += state3 * k3;
    const float kv_mem = simd_sum(kv_part);
    const float v = conv_out[key_dim * 2u + value_index];
    const float delta = (v - kv_mem) * beta[value_head];

    state0 += delta * k0;
    state1 += delta * k1;
    state2 += delta * k2;
    state3 += delta * k3;

    const float q0 = conv_out[key0] * q_scale;
    const float q1 = conv_out[key1] * q_scale;
    const float q2 = conv_out[key2] * q_scale;
    const float q3 = conv_out[key3] * q_scale;

    float y_part = 0.0f;
    y_part += state0 * q0;
    y_part += state1 * q1;
    y_part += state2 * q2;
    y_part += state3 * q3;
    const float out = simd_sum(y_part);
    if (lane == 0u) {
        y[value_index] = out;
    }

    ssm_state[idx0] = state0;
    ssm_state[idx1] = state1;
    ssm_state[idx2] = state2;
    ssm_state[idx3] = state3;
}

kernel void linear_attn_rms_gate_f32(
    device const float* y [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* norm_weight [[buffer(2)]],
    device float* gated [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]],
    uint value_head [[threadgroup_position_in_grid]]
) {
    // NOTE: FMA contraction off: solo and the row-wise or tree variants
    // return the same bits (rows_exact.rs). Under fast-math, the compiler
    // contracts the same source differently depending on the kernel.
    #pragma METAL fp contract(off)
    const uint value_heads = dims.x;
    const uint value_head_dim = dims.y;
    if (value_head >= value_heads) {
        return;
    }

    const uint base = value_head * value_head_dim;
    float ss = 0.0f;
    for (uint col = lane; col < value_head_dim; col += 32u) {
        const float v = y[base + col];
        ss += v * v;
    }
    const float mean = simd_sum(ss) / float(value_head_dim);
    const float inv = rsqrt(mean + eps);
    for (uint col = lane; col < value_head_dim; col += 32u) {
        const uint idx = base + col;
        const float zg = z[idx];
        gated[idx] = y[idx] * inv * norm_weight[col] * (zg / (1.0f + exp(-zg)));
    }
}

// Flash-Next (`output_gate_type = sigmoid`): `y·rsqrt(mean(y²)+ε)·w·σ(z)`, gain `w`
// direct like the SiLU variant.
kernel void linear_attn_rms_gate_sigmoid_dv128_f32(
    device const float* y [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* norm_weight [[buffer(2)]],
    device float* gated [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]],
    uint value_head [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    if (value_head >= dims.x || dims.y != 128u) {
        return;
    }
    const uint base = value_head * 128u;
    float v[4];
    float ss = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        v[i] = y[base + lane + 32u * i];
        ss += v[i] * v[i];
    }
    const float inv = rsqrt(simd_sum(ss) / 128.0f + eps);
    for (uint i = 0u; i < 4u; ++i) {
        const uint col = lane + 32u * i;
        const float zg = z[base + col];
        gated[base + col] = v[i] * inv * norm_weight[col] * (1.0f / (1.0f + exp(-zg)));
    }
}

kernel void linear_attn_rms_gate_dv128_f32(
    device const float* y [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* norm_weight [[buffer(2)]],
    device float* gated [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]],
    uint value_head [[threadgroup_position_in_grid]]
) {
    // NOTE: FMA contraction off: solo and the row-wise or tree variants
    // return the same bits (rows_exact.rs). Under fast-math, the compiler
    // contracts the same source differently depending on the kernel.
    #pragma METAL fp contract(off)
    const uint value_heads = dims.x;
    const uint value_head_dim = dims.y;
    if (value_head >= value_heads || value_head_dim != 128u) {
        return;
    }

    const uint base = value_head * 128u;
    const uint idx0 = base + lane;
    const uint idx1 = idx0 + 32u;
    const uint idx2 = idx0 + 64u;
    const uint idx3 = idx0 + 96u;
    const float y0 = y[idx0];
    const float y1 = y[idx1];
    const float y2 = y[idx2];
    const float y3 = y[idx3];
    float ss = 0.0f;
    ss += y0 * y0;
    ss += y1 * y1;
    ss += y2 * y2;
    ss += y3 * y3;
    const float mean = simd_sum(ss) / float(value_head_dim);
    const float inv = rsqrt(mean + eps);

    const float z0 = z[idx0];
    const float z1 = z[idx1];
    const float z2 = z[idx2];
    const float z3 = z[idx3];
    gated[idx0] = y0 * inv * norm_weight[lane] * (z0 / (1.0f + exp(-z0)));
    gated[idx1] = y1 * inv * norm_weight[lane + 32u] * (z1 / (1.0f + exp(-z1)));
    gated[idx2] = y2 * inv * norm_weight[lane + 64u] * (z2 / (1.0f + exp(-z2)));
    gated[idx3] = y3 * inv * norm_weight[lane + 96u] * (z3 / (1.0f + exp(-z3)));
}

// Prefill brick #8: BATCHED variant (grid.y = token) of the dv128 rms-gate. Removes the
// per-token loop of the linear prefill (1 dispatch instead of `batch`). Element-by-
// token independent → output byte-identical to per-token. value_head_dim=128 required.
kernel void linear_attn_rms_gate_batch_dv128_f32(
    device const float* y [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* norm_weight [[buffer(2)]],
    device float* gated [[buffer(3)]],
    constant uint3& dims [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& z_stride [[buffer(6)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    // NOTE: FMA contraction off: solo and the row-wise or tree variants
    // return the same bits (rows_exact.rs). Under fast-math, the compiler
    // contracts the same source differently depending on the kernel.
    #pragma METAL fp contract(off)
    const uint value_heads = dims.x;
    const uint value_head_dim = dims.y;
    const uint batch = dims.z;
    const uint value_head = tg.x;
    const uint token = tg.y;
    if (value_head >= value_heads || token >= batch || value_head_dim != 128u) {
        return;
    }
    const uint base = token * value_heads * 128u + value_head * 128u;
    const uint idx0 = base + lane;
    const uint idx1 = idx0 + 32u;
    const uint idx2 = idx0 + 64u;
    const uint idx3 = idx0 + 96u;
    const float y0 = y[idx0];
    const float y1 = y[idx1];
    const float y2 = y[idx2];
    const float y3 = y[idx3];
    float ss = 0.0f;
    ss += y0 * y0;
    ss += y1 * y1;
    ss += y2 * y2;
    ss += y3 * y3;
    const float mean = simd_sum(ss) / float(value_head_dim);
    const float inv = rsqrt(mean + eps);
    const uint zbase = token * z_stride + value_head * 128u + lane;
    const float z0 = z[zbase];
    const float z1 = z[zbase + 32u];
    const float z2 = z[zbase + 64u];
    const float z3 = z[zbase + 96u];
    gated[idx0] = y0 * inv * norm_weight[lane] * (z0 / (1.0f + exp(-z0)));
    gated[idx1] = y1 * inv * norm_weight[lane + 32u] * (z1 / (1.0f + exp(-z1)));
    gated[idx2] = y2 * inv * norm_weight[lane + 64u] * (z2 / (1.0f + exp(-z2)));
    gated[idx3] = y3 * inv * norm_weight[lane + 96u] * (z3 / (1.0f + exp(-z3)));
}

// Batched (grid.y = token) variant of `linear_attn_rms_gate_sigmoid_dv128_f32`,
// same per-token arithmetic: `y·rsqrt(mean(y²)+ε)·w·σ(z)`.
kernel void linear_attn_rms_gate_sigmoid_batch_dv128_f32(
    device const float* y [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* norm_weight [[buffer(2)]],
    device float* gated [[buffer(3)]],
    constant uint3& dims [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& z_stride [[buffer(6)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint value_head = tg.x;
    const uint token = tg.y;
    if (value_head >= dims.x || token >= dims.z || dims.y != 128u) {
        return;
    }
    const uint base = token * dims.x * 128u + value_head * 128u;
    const uint zbase = token * z_stride + value_head * 128u;
    float v[4];
    float ss = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        v[i] = y[base + lane + 32u * i];
        ss += v[i] * v[i];
    }
    const float inv = rsqrt(simd_sum(ss) / 128.0f + eps);
    for (uint i = 0u; i < 4u; ++i) {
        const uint col = lane + 32u * i;
        const float zg = z[zbase + col];
        gated[base + col] = v[i] * inv * norm_weight[col] * (1.0f / (1.0f + exp(-zg)));
    }
}

kernel void affine_gather_matmul_rhs_t_u32_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* expert_indices [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint4& quant [[buffer(7)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint group_size = quant.x;
    const uint bits = quant.y;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;

    const uint row = tile.x;
    const uint slot = tile.y;
    if (slot >= topk || row >= out_dim) {
        return;
    }

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }
    const uint mask = (1u << bits) - 1u;
    float acc = 0.0f;

    // MLX bitstream as soon as 32 % bits != 0 (u3, u6); otherwise aligned lanes.
    if ((32u % bits) != 0u) {
        const uint packed_row = (expert * out_dim + row) * packed_cols;
        for (uint col = lane; col < in_dim; col += 32u) {
            const uint bit_offset = col * bits;
            const uint word_col = bit_offset / 32u;
            const uint shift = bit_offset - word_col * 32u;
            uint q = packed[packed_row + word_col] >> shift;
            if ((shift + bits) > 32u && (word_col + 1u) < packed_cols) {
                q |= packed[packed_row + word_col + 1u] << (32u - shift);
            }
            q &= mask;
            const uint group = min(col / group_size, groups - 1u);
            const uint affine_index = ((expert * out_dim + row) * groups) + group;
            const float scale = scales[affine_index];
            const float bias = biases[affine_index];
            acc += lhs[(lhs_row * in_dim) + col] * ((float(q) * scale) + bias);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            out[(slot * out_dim) + row] = acc;
        }
        return;
    }

    const uint values_per_word = 32 / bits;
    for (uint word_col = lane; word_col < packed_cols; word_col += 32) {
        const uint col_base = word_col * values_per_word;
        const uint packed_index = ((expert * out_dim + row) * packed_cols) + word_col;
        const uint word = packed[packed_index];
        if ((group_size % values_per_word) == 0u) {
            const uint group = min(col_base / group_size, groups - 1u);
            const uint affine_index = ((expert * out_dim + row) * groups) + group;
            const float scale = scales[affine_index];
            const float bias = biases[affine_index];
            for (uint word_lane = 0u; word_lane < values_per_word; ++word_lane) {
                const uint col = col_base + word_lane;
                if (col < in_dim) {
                    const uint q = (word >> (word_lane * bits)) & mask;
                    acc += lhs[(lhs_row * in_dim) + col] * ((float(q) * scale) + bias);
                }
            }
        } else {
            for (uint word_lane = 0u; word_lane < values_per_word; ++word_lane) {
                const uint col = col_base + word_lane;
                if (col < in_dim) {
                    const uint group = min(col / group_size, groups - 1u);
                    const uint affine_index = ((expert * out_dim + row) * groups) + group;
                    const float scale = scales[affine_index];
                    const float bias = biases[affine_index];
                    const uint q = (word >> (word_lane * bits)) & mask;
                    acc += lhs[(lhs_row * in_dim) + col] * ((float(q) * scale) + bias);
                }
            }
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        out[(slot * out_dim) + row] = acc;
    }
}

kernel void affine_gather_qmv_fast_u3_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* expert_indices [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint4& quant [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot = tile.x;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile.y * 8u + simd_gid * results_per_simdgroup;
    if (slot >= topk || row_base >= out_dim) {
        return;
    }

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }
    const uint values_per_pack = 8u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint half_block_size = values_per_pack * 32u;
    const uint scale_step_per_thread = 8u;
    const device uint* ws = packed + (expert * out_dim + row_base) * packed_cols;
    const device bfloat* scale_base = scales +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device float* x = lhs + lhs_row * in_dim + simd_lid * values_per_pack;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        float xt[16];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (uint i = 0u; i < values_per_pack; ++i) {
            const float a0 = x[i];
            const float a1 = x[half_block_size + i];
            sum0 += a0;
            sum1 += a1;
            const float inv = u3_inv_scale[i];
            xt[i] = a0 * inv;
            xt[values_per_pack + i] = a1 * inv;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                const uint2 packs =
                    load_u3x16_pack24(row_words, row_words + 24u, simd_lid);
                const uint pack0 = packs.x;
                const uint pack1 = packs.y;
                const float scale0 = scale_base[row * groups];
                const float bias0 = bias_base[row * groups];
                const float scale1 = scale_base[row * groups + 4u];
                const float bias1 = bias_base[row * groups + 4u];
                float accum0 = 0.0f;
                accum0 += xt[0] * float(pack0 & 0x000007u);
                accum0 += xt[1] * float(pack0 & 0x000038u);
                accum0 += xt[2] * float(pack0 & 0x0001C0u);
                accum0 += xt[3] * float(pack0 & 0x000E00u);
                accum0 += xt[4] * float(pack0 & 0x007000u);
                accum0 += xt[5] * float(pack0 & 0x038000u);
                accum0 += xt[6] * float(pack0 & 0x1C0000u);
                accum0 += xt[7] * float(pack0 & 0xE00000u);
                result[row] += scale0 * accum0 + sum0 * bias0;

                float accum1 = 0.0f;
                accum1 += xt[8] * float(pack1 & 0x000007u);
                accum1 += xt[9] * float(pack1 & 0x000038u);
                accum1 += xt[10] * float(pack1 & 0x0001C0u);
                accum1 += xt[11] * float(pack1 & 0x000E00u);
                accum1 += xt[12] * float(pack1 & 0x007000u);
                accum1 += xt[13] * float(pack1 & 0x038000u);
                accum1 += xt[14] * float(pack1 & 0x1C0000u);
                accum1 += xt[15] * float(pack1 & 0xE00000u);
                result[row] += scale1 * accum1 + sum1 * bias1;
            }
        }

        ws += 48u;
        scale_base += 8u;
        bias_base += 8u;
        x += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[(slot * out_dim) + row_base + row] = reduced;
        }
    }
}

// Shared by the plain kernel and its `_ordered` twin (slot read from
// `slot_order`): per slot the same lanes and operations, so the same bits.
template <bool ORDERED>
static inline void affine_gather_qmv_fast_u4_gs64_f32_body(
    device const float* lhs,
    device const uint* packed,
    device const bfloat* scales,
    device const bfloat* biases,
    device const uint* expert_indices,
    device float* out,
    constant uint4& dims,
    constant uint4& quant,
    uint simd_gid,
    uint simd_lid,
    uint2 tile,
    device const uint* slot_order
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact, f32 CPU oracle): explicit
    // fma() products, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // off; solo and row-wise verification return the same bits.
    #pragma METAL fp contract(off)
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot_index = tile.x;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile.y * 8u + simd_gid * results_per_simdgroup;
    if (slot_index >= topk || row_base >= out_dim) {
        return;
    }
    const uint slot = ORDERED ? slot_order[slot_index] : slot_index;

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }
    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* ws = ((const device uchar*)packed) +
        ((expert * out_dim + row_base) * row_bytes) + simd_lid * 8u;
    const device bfloat* scale_base = scales +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device float* x = lhs + lhs_row * in_dim + simd_lid * 16u;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += 512u) {
        float xt[16];
        float sum = 0.0f;
        for (uint i = 0u; i < 16u; i += 4u) {
            const float x0 = x[i];
            const float x1 = x[i + 1u];
            const float x2 = x[i + 2u];
            const float x3 = x[i + 3u];
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1u] = x1 * 0.0625f;
            xt[i + 2u] = x2 * 0.00390625f;
            xt[i + 3u] = x3 * 0.000244140625f;
        }

        for (uint row = 0u; row < 4u; ++row) {
            if (row_base + row < out_dim) {
                const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
                const float scale = scale_base[row * groups];
                const float bias = bias_base[row * groups];
                float accum = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const uint word = uint(w16[i]);
                    accum = fma(xt[4u * i], float(word & 0x000fu), accum);
                    accum = fma(xt[4u * i + 1u], float(word & 0x00f0u), accum);
                    accum = fma(xt[4u * i + 2u], float(word & 0x0f00u), accum);
                    accum = fma(xt[4u * i + 3u], float(word & 0xf000u), accum);
                }
                result[row] = fma(scale, accum, fma(sum, bias, result[row]));
            }
        }
        ws += 256u;
        scale_base += 8u;
        bias_base += 8u;
        x += 512u;
    }

    for (uint row = 0u; row < 4u; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[(slot * out_dim) + row_base + row] = reduced;
        }
    }
}

kernel void affine_gather_qmv_fast_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* expert_indices [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint4& quant [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    affine_gather_qmv_fast_u4_gs64_f32_body<false>(lhs, packed, scales, biases, expert_indices, out, dims, quant, simd_gid, simd_lid, tile, nullptr);
}

// Same body with the slots visited in `slot_order` (sorted by expert by the
// caller): threadgroups that run together read the same expert weights.
kernel void affine_gather_qmv_fast_u4_gs64_ordered_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* expert_indices [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint4& quant [[buffer(7)]],
    device const uint* slot_order [[buffer(8)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    affine_gather_qmv_fast_u4_gs64_f32_body<true>(lhs, packed, scales, biases, expert_indices, out, dims, quant, simd_gid, simd_lid, tile, slot_order);
}

// Multi-slot twin of the `_ordered` u4 gs64 gather: one threadgroup per (tile
// of S padded positions of `slot_order`, 8 output rows). A tile never crosses
// two experts (`moe_g_offsets` pads each expert to S positions), so each
// weight word, scale and bias is read once for the S slots. Each slot keeps
// its own `xt`, `sum`, accumulators, FMA order and `simd_sum`: the bits of the
// one-slot kernel. Padding positions hold 0xFFFFFFFF and are skipped.
static inline uint affine_gather_lhs_row(uint slot, uint topk, uint lhs_rows) {
    if (lhs_rows == 1u) {
        return 0u;
    }
    if (lhs_rows == topk) {
        return slot;
    }
    const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
    return min(slot / slots_per_row, lhs_rows - 1u);
}

template <uint S>
static inline void affine_gather_qmv_fast_u4_gs64_multi_f32_body(
    device const float* lhs,
    device const uint* packed,
    device const bfloat* scales,
    device const bfloat* biases,
    device const uint* expert_indices,
    device float* out,
    constant uint4& dims,
    constant uint4& quant,
    uint simd_gid,
    uint simd_lid,
    uint2 tile,
    device const uint* slot_order
) {
    #pragma METAL fp contract(off)
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    const uint first = tile.x * S;
    const uint slot0 = slot_order[first];
    if (slot0 == 0xFFFFFFFFu || row_base >= out_dim) {
        return;
    }
    const uint expert = expert_indices[slot0];
    uint slots[S];
    const device float* xs[S];
    for (uint s = 0u; s < S; ++s) {
        slots[s] = slot_order[first + s];
        const uint read_slot = slots[s] == 0xFFFFFFFFu ? slot0 : slots[s];
        xs[s] = lhs + affine_gather_lhs_row(read_slot, topk, lhs_rows) * in_dim + simd_lid * 16u;
    }
    const uint row_bytes = packed_cols * 4u;
    const device uchar* ws = ((const device uchar*)packed) +
        ((expert * out_dim + row_base) * row_bytes) + simd_lid * 8u;
    const device bfloat* scale_base = scales +
        ((expert * out_dim + row_base) * groups) + simd_lid / 4u;
    const device bfloat* bias_base = biases +
        ((expert * out_dim + row_base) * groups) + simd_lid / 4u;

    float result[S][4];
    for (uint s = 0u; s < S; ++s) {
        for (uint row = 0u; row < 4u; ++row) {
            result[s][row] = 0.0f;
        }
    }
    for (uint k = 0u; k < in_dim; k += 512u) {
        float xt[S][16];
        float sum[S];
        for (uint s = 0u; s < S; ++s) {
            sum[s] = 0.0f;
            for (uint i = 0u; i < 16u; i += 4u) {
                const float x0 = xs[s][i];
                const float x1 = xs[s][i + 1u];
                const float x2 = xs[s][i + 2u];
                const float x3 = xs[s][i + 3u];
                sum[s] += x0 + x1 + x2 + x3;
                xt[s][i] = x0;
                xt[s][i + 1u] = x1 * 0.0625f;
                xt[s][i + 2u] = x2 * 0.00390625f;
                xt[s][i + 3u] = x3 * 0.000244140625f;
            }
        }
        for (uint row = 0u; row < 4u; ++row) {
            if (row_base + row < out_dim) {
                const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
                const float scale = scale_base[row * groups];
                const float bias = bias_base[row * groups];
                uint words[4];
                for (uint i = 0u; i < 4u; ++i) {
                    words[i] = uint(w16[i]);
                }
                for (uint s = 0u; s < S; ++s) {
                    float accum = 0.0f;
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint word = words[i];
                        accum = fma(xt[s][4u * i], float(word & 0x000fu), accum);
                        accum = fma(xt[s][4u * i + 1u], float(word & 0x00f0u), accum);
                        accum = fma(xt[s][4u * i + 2u], float(word & 0x0f00u), accum);
                        accum = fma(xt[s][4u * i + 3u], float(word & 0xf000u), accum);
                    }
                    result[s][row] = fma(scale, accum, fma(sum[s], bias, result[s][row]));
                }
            }
        }
        ws += 256u;
        scale_base += 8u;
        bias_base += 8u;
        for (uint s = 0u; s < S; ++s) {
            xs[s] += 512u;
        }
    }

    for (uint s = 0u; s < S; ++s) {
        if (slots[s] == 0xFFFFFFFFu) {
            continue;
        }
        for (uint row = 0u; row < 4u; ++row) {
            const float reduced = simd_sum(result[s][row]);
            if (simd_lid == 0u && row_base + row < out_dim) {
                out[(slots[s] * out_dim) + row_base + row] = reduced;
            }
        }
    }
}

#define AFFINE_GATHER_QMV_U4_MULTI(S)                                                   \
kernel void affine_gather_qmv_fast_u4_gs64_multi##S##_f32(                             \
    device const float* lhs [[buffer(0)]],                                              \
    device const uint* packed [[buffer(1)]],                                            \
    device const bfloat* scales [[buffer(2)]],                                          \
    device const bfloat* biases [[buffer(3)]],                                          \
    device const uint* expert_indices [[buffer(4)]],                                    \
    device float* out [[buffer(5)]],                                                    \
    constant uint4& dims [[buffer(6)]],                                                 \
    constant uint4& quant [[buffer(7)]],                                                \
    device const uint* slot_order [[buffer(8)]],                                        \
    uint simd_gid [[simdgroup_index_in_threadgroup]],                                   \
    uint simd_lid [[thread_index_in_simdgroup]],                                        \
    uint2 tile [[threadgroup_position_in_grid]]                                         \
) {                                                                                     \
    affine_gather_qmv_fast_u4_gs64_multi_f32_body<S>(lhs, packed, scales, biases,      \
        expert_indices, out, dims, quant, simd_gid, simd_lid, tile, slot_order);        \
}
AFFINE_GATHER_QMV_U4_MULTI(2)

kernel void affine_gather_qmv_fast_u8_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* expert_indices [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint4& quant [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot = tile.x;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    if (slot >= topk || row_base >= out_dim) {
        return;
    }

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }

    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const device uint* ws = packed + ((expert * out_dim + row_base) * packed_cols) + simd_lid;
    const device bfloat* scale_base = scales + ((expert * out_dim + row_base) * groups);
    const device bfloat* bias_base = biases + ((expert * out_dim + row_base) * groups);
    const device float* x = lhs + lhs_row * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                float accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint packed_word = row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 16u;
                    const float scale = scale_base[row * groups + group];
                    const float bias = bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
                }
                result[row] += accum;
            }
        }

        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[(slot * out_dim) + row_base + row] = reduced;
        }
    }
}

kernel void affine_gather_qmv_fast_u8_gs128_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* expert_indices [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint4& quant [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot = tile.x;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    if (slot >= topk || row_base >= out_dim) {
        return;
    }

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }

    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const device uint* ws = packed + ((expert * out_dim + row_base) * packed_cols) + simd_lid;
    const device bfloat* scale_base = scales + ((expert * out_dim + row_base) * groups);
    const device bfloat* bias_base = biases + ((expert * out_dim + row_base) * groups);
    const device float* x = lhs + lhs_row * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                float accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint packed_word = row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 32u;
                    const float scale = scale_base[row * groups + group];
                    const float bias = bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
                }
                result[row] += accum;
            }
        }

        ws += words_per_block;
        scale_base += values_per_block / 128u;
        bias_base += values_per_block / 128u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[(slot * out_dim) + row_base + row] = reduced;
        }
    }
}

kernel void affine_gather_qmv_fast_u8_gs64_tg128_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* expert_indices [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint4& quant [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot = tile.x;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile.y * 16u + simd_gid * 4u;
    if (slot >= topk || row_base >= out_dim) {
        return;
    }

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }

    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const device uint* ws = packed + ((expert * out_dim + row_base) * packed_cols) + simd_lid;
    const device bfloat* scale_base = scales + ((expert * out_dim + row_base) * groups);
    const device bfloat* bias_base = biases + ((expert * out_dim + row_base) * groups);
    const device float* x = lhs + lhs_row * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                float accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint packed_word = row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 16u;
                    const float scale = scale_base[row * groups + group];
                    const float bias = bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
                }
                result[row] += accum;
            }
        }

        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[(slot * out_dim) + row_base + row] = reduced;
        }
    }
}

kernel void affine_gather_qmv_fast_u8_gs128_tg128_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* expert_indices [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint4& quant [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot = tile.x;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile.y * 16u + simd_gid * 4u;
    if (slot >= topk || row_base >= out_dim) {
        return;
    }

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }

    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const device uint* ws = packed + ((expert * out_dim + row_base) * packed_cols) + simd_lid;
    const device bfloat* scale_base = scales + ((expert * out_dim + row_base) * groups);
    const device bfloat* bias_base = biases + ((expert * out_dim + row_base) * groups);
    const device float* x = lhs + lhs_row * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                float accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint packed_word = row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 32u;
                    const float scale = scale_base[row * groups + group];
                    const float bias = bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
                }
                result[row] += accum;
            }
        }

        ws += words_per_block;
        scale_base += values_per_block / 128u;
        bias_base += values_per_block / 128u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[(slot * out_dim) + row_base + row] = reduced;
        }
    }
}

kernel void affine_gather_qmv_fast_u8_gs64_tg256_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* expert_indices [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint4& quant [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot = tile.x;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile.y * 32u + simd_gid * 4u;
    if (slot >= topk || row_base >= out_dim) {
        return;
    }

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }

    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const device uint* ws = packed + ((expert * out_dim + row_base) * packed_cols) + simd_lid;
    const device bfloat* scale_base = scales + ((expert * out_dim + row_base) * groups);
    const device bfloat* bias_base = biases + ((expert * out_dim + row_base) * groups);
    const device float* x = lhs + lhs_row * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                float accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint packed_word = row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 16u;
                    const float scale = scale_base[row * groups + group];
                    const float bias = bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
                }
                result[row] += accum;
            }
        }

        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[(slot * out_dim) + row_base + row] = reduced;
        }
    }
}

kernel void affine_gather_qmv_fast_u8_gs128_tg256_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* expert_indices [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint4& quant [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot = tile.x;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile.y * 32u + simd_gid * 4u;
    if (slot >= topk || row_base >= out_dim) {
        return;
    }

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }

    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const device uint* ws = packed + ((expert * out_dim + row_base) * packed_cols) + simd_lid;
    const device bfloat* scale_base = scales + ((expert * out_dim + row_base) * groups);
    const device bfloat* bias_base = biases + ((expert * out_dim + row_base) * groups);
    const device float* x = lhs + lhs_row * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                float accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint packed_word = row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 32u;
                    const float scale = scale_base[row * groups + group];
                    const float bias = bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
                }
                result[row] += accum;
            }
        }

        ws += words_per_block;
        scale_base += values_per_block / 128u;
        bias_base += values_per_block / 128u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[(slot * out_dim) + row_base + row] = reduced;
        }
    }
}

kernel void affine_gather_qmv_tail_u3_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* expert_indices [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint4& quant [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot = tile.x;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile.y * 8u + simd_gid * results_per_simdgroup;
    if (slot >= topk || row_base >= out_dim) {
        return;
    }

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }
    const uint values_per_pack = 8u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint half_block_size = values_per_pack * 32u;
    const uint scale_step_per_thread = 8u;
    const device uint* ws = packed + (expert * out_dim + row_base) * packed_cols;
    const device bfloat* scale_base = scales +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device float* x = lhs + lhs_row * in_dim + simd_lid * values_per_pack;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint full_blocks = in_dim / block_size;
    for (uint block = 0u; block < full_blocks; ++block) {
        float xt[16];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (uint i = 0u; i < values_per_pack; ++i) {
            const float a0 = x[i];
            const float a1 = x[half_block_size + i];
            sum0 += a0;
            sum1 += a1;
            const float inv = u3_inv_scale[i];
            xt[i] = a0 * inv;
            xt[values_per_pack + i] = a1 * inv;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                const uint2 packs =
                    load_u3x16_pack24(row_words, row_words + 24u, simd_lid);
                const uint pack0 = packs.x;
                const uint pack1 = packs.y;
                const float scale0 = scale_base[row * groups];
                const float bias0 = bias_base[row * groups];
                const float scale1 = scale_base[row * groups + 4u];
                const float bias1 = bias_base[row * groups + 4u];
                float accum0 = 0.0f;
                accum0 += xt[0] * float(pack0 & 0x000007u);
                accum0 += xt[1] * float(pack0 & 0x000038u);
                accum0 += xt[2] * float(pack0 & 0x0001C0u);
                accum0 += xt[3] * float(pack0 & 0x000E00u);
                accum0 += xt[4] * float(pack0 & 0x007000u);
                accum0 += xt[5] * float(pack0 & 0x038000u);
                accum0 += xt[6] * float(pack0 & 0x1C0000u);
                accum0 += xt[7] * float(pack0 & 0xE00000u);
                result[row] += scale0 * accum0 + sum0 * bias0;

                float accum1 = 0.0f;
                accum1 += xt[8] * float(pack1 & 0x000007u);
                accum1 += xt[9] * float(pack1 & 0x000038u);
                accum1 += xt[10] * float(pack1 & 0x0001C0u);
                accum1 += xt[11] * float(pack1 & 0x000E00u);
                accum1 += xt[12] * float(pack1 & 0x007000u);
                accum1 += xt[13] * float(pack1 & 0x038000u);
                accum1 += xt[14] * float(pack1 & 0x1C0000u);
                accum1 += xt[15] * float(pack1 & 0xE00000u);
                result[row] += scale1 * accum1 + sum1 * bias1;
            }
        }

        ws += 48u;
        scale_base += 8u;
        bias_base += 8u;
        x += block_size;
    }

    if (full_blocks * block_size < in_dim) {
        float xt[8];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_pack; ++i) {
            const float a = x[i];
            sum += a;
            xt[i] = a * u3_inv_scale[i];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                const uint pack24 = load_u3x8_pack24(row_words, simd_lid);
                const float scale = scale_base[row * groups];
                const float bias = bias_base[row * groups];
                float accum = 0.0f;
                accum += xt[0] * float(pack24 & 0x000007u);
                accum += xt[1] * float(pack24 & 0x000038u);
                accum += xt[2] * float(pack24 & 0x0001C0u);
                accum += xt[3] * float(pack24 & 0x000E00u);
                accum += xt[4] * float(pack24 & 0x007000u);
                accum += xt[5] * float(pack24 & 0x038000u);
                accum += xt[6] * float(pack24 & 0x1C0000u);
                accum += xt[7] * float(pack24 & 0xE00000u);
                result[row] += scale * accum + sum * bias;
            }
        }
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[(slot * out_dim) + row_base + row] = reduced;
        }
    }
}

kernel void affine_gather_qmv_tail_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* expert_indices [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant uint4& quant [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact, f32 CPU oracle): explicit
    // fma() products, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // off; solo and row-wise verification return the same bits.
    #pragma METAL fp contract(off)
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot = tile.x;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    if (slot >= topk || row_base >= out_dim) {
        return;
    }

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }
    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* ws = ((const device uchar*)packed) +
        ((expert * out_dim + row_base) * row_bytes) + simd_lid * 8u;
    const device bfloat* scale_base = scales +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device float* x = lhs + lhs_row * in_dim + simd_lid * 16u;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += 512u) {
        const bool lane_active = k + simd_lid * 16u < in_dim;
        float xt[16];
        float sum = 0.0f;
        if (lane_active) {
            for (uint i = 0u; i < 16u; i += 4u) {
                const float x0 = x[i];
                const float x1 = x[i + 1u];
                const float x2 = x[i + 2u];
                const float x3 = x[i + 3u];
                sum += x0 + x1 + x2 + x3;
                xt[i] = x0;
                xt[i + 1u] = x1 * 0.0625f;
                xt[i + 2u] = x2 * 0.00390625f;
                xt[i + 3u] = x3 * 0.000244140625f;
            }
        }

        for (uint row = 0u; row < 4u; ++row) {
            if (lane_active && row_base + row < out_dim) {
                const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
                const float scale = scale_base[row * groups];
                const float bias = bias_base[row * groups];
                float accum = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const uint word = uint(w16[i]);
                    accum = fma(xt[4u * i], float(word & 0x000fu), accum);
                    accum = fma(xt[4u * i + 1u], float(word & 0x00f0u), accum);
                    accum = fma(xt[4u * i + 2u], float(word & 0x0f00u), accum);
                    accum = fma(xt[4u * i + 3u], float(word & 0xf000u), accum);
                }
                result[row] = fma(scale, accum, fma(sum, bias, result[row]));
            }
        }
        ws += 256u;
        scale_base += 8u;
        bias_base += 8u;
        x += 512u;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[(slot * out_dim) + row_base + row] = reduced;
        }
    }
}

kernel void affine_gather_gate_up_swiglu_fast_u3_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* gate_packed [[buffer(1)]],
    device const bfloat* gate_scales [[buffer(2)]],
    device const bfloat* gate_biases [[buffer(3)]],
    device const uint* up_packed [[buffer(4)]],
    device const bfloat* up_scales [[buffer(5)]],
    device const bfloat* up_biases [[buffer(6)]],
    device const uint* expert_indices [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant uint4& dims [[buffer(9)]],
    constant uint4& quant [[buffer(10)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot = tile.x;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile.y * 8u + simd_gid * results_per_simdgroup;
    if (slot >= topk || row_base >= out_dim) {
        return;
    }

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }
    const uint values_per_pack = 8u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint half_block_size = values_per_pack * 32u;
    const uint scale_step_per_thread = 8u;
    const device uint* gate_ws =
        gate_packed + (expert * out_dim + row_base) * packed_cols;
    const device uint* up_ws =
        up_packed + (expert * out_dim + row_base) * packed_cols;
    const device bfloat* gate_scale_base = gate_scales +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device bfloat* gate_bias_base = gate_biases +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device bfloat* up_scale_base = up_scales +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device bfloat* up_bias_base = up_biases +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device float* x = lhs + lhs_row * in_dim + simd_lid * values_per_pack;

    float gate_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float up_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint full_blocks = in_dim / block_size;
    for (uint block = 0u; block < full_blocks; ++block) {
        float xt[16];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (uint i = 0u; i < values_per_pack; ++i) {
            const float a0 = x[i];
            const float a1 = x[half_block_size + i];
            sum0 += a0;
            sum1 += a1;
            const float inv = u3_inv_scale[i];
            xt[i] = a0 * inv;
            xt[values_per_pack + i] = a1 * inv;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* gate_row_words = gate_ws + row * packed_cols;
                const device uint* up_row_words = up_ws + row * packed_cols;
                const uint2 gate_packs =
                    load_u3x16_pack24(gate_row_words, gate_row_words + 24u, simd_lid);
                const uint2 up_packs =
                    load_u3x16_pack24(up_row_words, up_row_words + 24u, simd_lid);
                const float gate_scale0 = gate_scale_base[row * groups];
                const float gate_bias0 = gate_bias_base[row * groups];
                const float gate_scale1 = gate_scale_base[row * groups + 4u];
                const float gate_bias1 = gate_bias_base[row * groups + 4u];
                const float up_scale0 = up_scale_base[row * groups];
                const float up_bias0 = up_bias_base[row * groups];
                const float up_scale1 = up_scale_base[row * groups + 4u];
                const float up_bias1 = up_bias_base[row * groups + 4u];

                float gate_accum0 = 0.0f;
                gate_accum0 += xt[0] * float(gate_packs.x & 0x000007u);
                gate_accum0 += xt[1] * float(gate_packs.x & 0x000038u);
                gate_accum0 += xt[2] * float(gate_packs.x & 0x0001C0u);
                gate_accum0 += xt[3] * float(gate_packs.x & 0x000E00u);
                gate_accum0 += xt[4] * float(gate_packs.x & 0x007000u);
                gate_accum0 += xt[5] * float(gate_packs.x & 0x038000u);
                gate_accum0 += xt[6] * float(gate_packs.x & 0x1C0000u);
                gate_accum0 += xt[7] * float(gate_packs.x & 0xE00000u);
                gate_result[row] += gate_scale0 * gate_accum0 + sum0 * gate_bias0;

                float up_accum0 = 0.0f;
                up_accum0 += xt[0] * float(up_packs.x & 0x000007u);
                up_accum0 += xt[1] * float(up_packs.x & 0x000038u);
                up_accum0 += xt[2] * float(up_packs.x & 0x0001C0u);
                up_accum0 += xt[3] * float(up_packs.x & 0x000E00u);
                up_accum0 += xt[4] * float(up_packs.x & 0x007000u);
                up_accum0 += xt[5] * float(up_packs.x & 0x038000u);
                up_accum0 += xt[6] * float(up_packs.x & 0x1C0000u);
                up_accum0 += xt[7] * float(up_packs.x & 0xE00000u);
                up_result[row] += up_scale0 * up_accum0 + sum0 * up_bias0;

                float gate_accum1 = 0.0f;
                gate_accum1 += xt[8] * float(gate_packs.y & 0x000007u);
                gate_accum1 += xt[9] * float(gate_packs.y & 0x000038u);
                gate_accum1 += xt[10] * float(gate_packs.y & 0x0001C0u);
                gate_accum1 += xt[11] * float(gate_packs.y & 0x000E00u);
                gate_accum1 += xt[12] * float(gate_packs.y & 0x007000u);
                gate_accum1 += xt[13] * float(gate_packs.y & 0x038000u);
                gate_accum1 += xt[14] * float(gate_packs.y & 0x1C0000u);
                gate_accum1 += xt[15] * float(gate_packs.y & 0xE00000u);
                gate_result[row] += gate_scale1 * gate_accum1 + sum1 * gate_bias1;

                float up_accum1 = 0.0f;
                up_accum1 += xt[8] * float(up_packs.y & 0x000007u);
                up_accum1 += xt[9] * float(up_packs.y & 0x000038u);
                up_accum1 += xt[10] * float(up_packs.y & 0x0001C0u);
                up_accum1 += xt[11] * float(up_packs.y & 0x000E00u);
                up_accum1 += xt[12] * float(up_packs.y & 0x007000u);
                up_accum1 += xt[13] * float(up_packs.y & 0x038000u);
                up_accum1 += xt[14] * float(up_packs.y & 0x1C0000u);
                up_accum1 += xt[15] * float(up_packs.y & 0xE00000u);
                up_result[row] += up_scale1 * up_accum1 + sum1 * up_bias1;
            }
        }

        gate_ws += 48u;
        up_ws += 48u;
        gate_scale_base += 8u;
        gate_bias_base += 8u;
        up_scale_base += 8u;
        up_bias_base += 8u;
        x += block_size;
    }

    if (full_blocks * block_size < in_dim) {
        float xt[8];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_pack; ++i) {
            const float a = x[i];
            sum += a;
            xt[i] = a * u3_inv_scale[i];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* gate_row_words = gate_ws + row * packed_cols;
                const device uint* up_row_words = up_ws + row * packed_cols;
                const uint gate_pack = load_u3x8_pack24(gate_row_words, simd_lid);
                const uint up_pack = load_u3x8_pack24(up_row_words, simd_lid);
                const float gate_scale = gate_scale_base[row * groups];
                const float gate_bias = gate_bias_base[row * groups];
                const float up_scale = up_scale_base[row * groups];
                const float up_bias = up_bias_base[row * groups];

                float gate_accum = 0.0f;
                gate_accum += xt[0] * float(gate_pack & 0x000007u);
                gate_accum += xt[1] * float(gate_pack & 0x000038u);
                gate_accum += xt[2] * float(gate_pack & 0x0001C0u);
                gate_accum += xt[3] * float(gate_pack & 0x000E00u);
                gate_accum += xt[4] * float(gate_pack & 0x007000u);
                gate_accum += xt[5] * float(gate_pack & 0x038000u);
                gate_accum += xt[6] * float(gate_pack & 0x1C0000u);
                gate_accum += xt[7] * float(gate_pack & 0xE00000u);
                gate_result[row] += gate_scale * gate_accum + sum * gate_bias;

                float up_accum = 0.0f;
                up_accum += xt[0] * float(up_pack & 0x000007u);
                up_accum += xt[1] * float(up_pack & 0x000038u);
                up_accum += xt[2] * float(up_pack & 0x0001C0u);
                up_accum += xt[3] * float(up_pack & 0x000E00u);
                up_accum += xt[4] * float(up_pack & 0x007000u);
                up_accum += xt[5] * float(up_pack & 0x038000u);
                up_accum += xt[6] * float(up_pack & 0x1C0000u);
                up_accum += xt[7] * float(up_pack & 0xE00000u);
                up_result[row] += up_scale * up_accum + sum * up_bias;
            }
        }
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float gate = simd_sum(gate_result[row]);
        const float up = simd_sum(up_result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[(slot * out_dim) + row_base + row] =
                (gate / (1.0f + exp(-gate))) * up;
        }
    }
}

// Shared by the plain kernel and its `_ordered` twin (slot read from
// `slot_order`): per slot the same lanes and operations, so the same bits.
template <bool ORDERED>
static inline void affine_gather_gate_up_swiglu_fast_u4_gs64_f32_body(
    device const float* lhs,
    device const uint* gate_packed,
    device const bfloat* gate_scales,
    device const bfloat* gate_biases,
    device const uint* up_packed,
    device const bfloat* up_scales,
    device const bfloat* up_biases,
    device const uint* expert_indices,
    device float* out,
    constant uint4& dims,
    constant uint4& quant,
    constant uint& activation,
    uint simd_gid,
    uint simd_lid,
    uint2 tile,
    device const uint* slot_order
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact, f32 CPU oracle): explicit
    // fma() products, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // off; solo and row-wise verification return the same bits.
    #pragma METAL fp contract(off)
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot_index = tile.x;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile.y * 8u + simd_gid * results_per_simdgroup;
    if (slot_index >= topk || row_base >= out_dim) {
        return;
    }
    const uint slot = ORDERED ? slot_order[slot_index] : slot_index;

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }
    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* gate_ws = ((const device uchar*)gate_packed) +
        ((expert * out_dim + row_base) * row_bytes) + simd_lid * 8u;
    const device uchar* up_ws = ((const device uchar*)up_packed) +
        ((expert * out_dim + row_base) * row_bytes) + simd_lid * 8u;
    const device bfloat* gate_scale_base = gate_scales +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device bfloat* gate_bias_base = gate_biases +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device bfloat* up_scale_base = up_scales +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device bfloat* up_bias_base = up_biases +
        ((expert * out_dim + row_base) * groups) + simd_lid / scale_step_per_thread;
    const device float* x = lhs + lhs_row * in_dim + simd_lid * 16u;

    float gate_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float up_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += 512u) {
        const bool lane_active = k + simd_lid * 16u < in_dim;
        float xt[16];
        float sum = 0.0f;
        if (lane_active) {
            for (uint i = 0u; i < 16u; i += 4u) {
                const float x0 = x[i];
                const float x1 = x[i + 1u];
                const float x2 = x[i + 2u];
                const float x3 = x[i + 3u];
                sum += x0 + x1 + x2 + x3;
                xt[i] = x0;
                xt[i + 1u] = x1 * 0.0625f;
                xt[i + 2u] = x2 * 0.00390625f;
                xt[i + 3u] = x3 * 0.000244140625f;
            }
        }

        for (uint row = 0u; row < 4u; ++row) {
            if (lane_active && row_base + row < out_dim) {
                const device ushort* gate_w16 = (const device ushort*)(gate_ws + row * row_bytes);
                const device ushort* up_w16 = (const device ushort*)(up_ws + row * row_bytes);
                const float gate_scale = gate_scale_base[row * groups];
                const float gate_bias = gate_bias_base[row * groups];
                const float up_scale = up_scale_base[row * groups];
                const float up_bias = up_bias_base[row * groups];
                float gate_accum = 0.0f;
                float up_accum = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const uint gate_word = uint(gate_w16[i]);
                    const uint up_word = uint(up_w16[i]);
                    gate_accum = fma(xt[4u * i], float(gate_word & 0x000fu), gate_accum);
                    gate_accum = fma(xt[4u * i + 1u], float(gate_word & 0x00f0u), gate_accum);
                    gate_accum = fma(xt[4u * i + 2u], float(gate_word & 0x0f00u), gate_accum);
                    gate_accum = fma(xt[4u * i + 3u], float(gate_word & 0xf000u), gate_accum);
                    up_accum = fma(xt[4u * i], float(up_word & 0x000fu), up_accum);
                    up_accum = fma(xt[4u * i + 1u], float(up_word & 0x00f0u), up_accum);
                    up_accum = fma(xt[4u * i + 2u], float(up_word & 0x0f00u), up_accum);
                    up_accum = fma(xt[4u * i + 3u], float(up_word & 0xf000u), up_accum);
                }
                gate_result[row] = fma(gate_scale, gate_accum, fma(sum, gate_bias, gate_result[row]));
                up_result[row] = fma(up_scale, up_accum, fma(sum, up_bias, up_result[row]));
            }
        }
        gate_ws += 256u;
        up_ws += 256u;
        gate_scale_base += 8u;
        gate_bias_base += 8u;
        up_scale_base += 8u;
        up_bias_base += 8u;
        x += 512u;
    }

    for (uint row = 0u; row < 4u; ++row) {
        const float gate = simd_sum(gate_result[row]);
        const float up = simd_sum(up_result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            float activated;
            if (activation == 1u) {
                const float inner = 0.7978846f * (gate + 0.044715f * gate * gate * gate);
                activated = 0.5f * gate *
                    (1.0f + tanh(clamp(inner, -20.0f, 20.0f)));
            } else {
                activated = gate / (1.0f + exp(-gate));
            }
            out[(slot * out_dim) + row_base + row] = activated * up;
        }
    }
}

kernel void affine_gather_gate_up_swiglu_fast_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* gate_packed [[buffer(1)]],
    device const bfloat* gate_scales [[buffer(2)]],
    device const bfloat* gate_biases [[buffer(3)]],
    device const uint* up_packed [[buffer(4)]],
    device const bfloat* up_scales [[buffer(5)]],
    device const bfloat* up_biases [[buffer(6)]],
    device const uint* expert_indices [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant uint4& dims [[buffer(9)]],
    constant uint4& quant [[buffer(10)]],
    constant uint& activation [[buffer(11)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    affine_gather_gate_up_swiglu_fast_u4_gs64_f32_body<false>(lhs, gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases, expert_indices, out, dims, quant, activation, simd_gid, simd_lid, tile, nullptr);
}

// Same body with the slots visited in `slot_order` (sorted by expert by the
// caller): threadgroups that run together read the same expert weights.
kernel void affine_gather_gate_up_swiglu_fast_u4_gs64_ordered_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* gate_packed [[buffer(1)]],
    device const bfloat* gate_scales [[buffer(2)]],
    device const bfloat* gate_biases [[buffer(3)]],
    device const uint* up_packed [[buffer(4)]],
    device const bfloat* up_scales [[buffer(5)]],
    device const bfloat* up_biases [[buffer(6)]],
    device const uint* expert_indices [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant uint4& dims [[buffer(9)]],
    constant uint4& quant [[buffer(10)]],
    constant uint& activation [[buffer(11)]],
    device const uint* slot_order [[buffer(12)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    affine_gather_gate_up_swiglu_fast_u4_gs64_f32_body<true>(lhs, gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases, expert_indices, out, dims, quant, activation, simd_gid, simd_lid, tile, slot_order);
}

// Multi-slot twin of the `_ordered` fused u4 gs64 gate/up + SwiGLU gather
// (see `affine_gather_qmv_fast_u4_gs64_multi_f32_body`): gate and up words,
// scales and biases read once per tile of S slots of one expert, each slot
// with the one-slot kernel's operations and order.
template <uint S>
static inline void affine_gather_gate_up_swiglu_fast_u4_gs64_multi_f32_body(
    device const float* lhs,
    device const uint* gate_packed,
    device const bfloat* gate_scales,
    device const bfloat* gate_biases,
    device const uint* up_packed,
    device const bfloat* up_scales,
    device const bfloat* up_biases,
    device const uint* expert_indices,
    device float* out,
    constant uint4& dims,
    constant uint4& quant,
    constant uint& activation,
    uint simd_gid,
    uint simd_lid,
    uint2 tile,
    device const uint* slot_order
) {
    #pragma METAL fp contract(off)
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    const uint first = tile.x * S;
    const uint slot0 = slot_order[first];
    if (slot0 == 0xFFFFFFFFu || row_base >= out_dim) {
        return;
    }
    const uint expert = expert_indices[slot0];
    uint slots[S];
    const device float* xs[S];
    for (uint s = 0u; s < S; ++s) {
        slots[s] = slot_order[first + s];
        const uint read_slot = slots[s] == 0xFFFFFFFFu ? slot0 : slots[s];
        xs[s] = lhs + affine_gather_lhs_row(read_slot, topk, lhs_rows) * in_dim + simd_lid * 16u;
    }
    const uint row_bytes = packed_cols * 4u;
    const uint weight_offset = (expert * out_dim + row_base) * row_bytes + simd_lid * 8u;
    const uint scale_offset = (expert * out_dim + row_base) * groups + simd_lid / 4u;
    const device uchar* gate_ws = ((const device uchar*)gate_packed) + weight_offset;
    const device uchar* up_ws = ((const device uchar*)up_packed) + weight_offset;
    const device bfloat* gate_scale_base = gate_scales + scale_offset;
    const device bfloat* gate_bias_base = gate_biases + scale_offset;
    const device bfloat* up_scale_base = up_scales + scale_offset;
    const device bfloat* up_bias_base = up_biases + scale_offset;

    float gate_result[S][4];
    float up_result[S][4];
    for (uint s = 0u; s < S; ++s) {
        for (uint row = 0u; row < 4u; ++row) {
            gate_result[s][row] = 0.0f;
            up_result[s][row] = 0.0f;
        }
    }
    for (uint k = 0u; k < in_dim; k += 512u) {
        const bool lane_active = k + simd_lid * 16u < in_dim;
        float xt[S][16];
        float sum[S];
        for (uint s = 0u; s < S; ++s) {
            sum[s] = 0.0f;
            if (lane_active) {
                for (uint i = 0u; i < 16u; i += 4u) {
                    const float x0 = xs[s][i];
                    const float x1 = xs[s][i + 1u];
                    const float x2 = xs[s][i + 2u];
                    const float x3 = xs[s][i + 3u];
                    sum[s] += x0 + x1 + x2 + x3;
                    xt[s][i] = x0;
                    xt[s][i + 1u] = x1 * 0.0625f;
                    xt[s][i + 2u] = x2 * 0.00390625f;
                    xt[s][i + 3u] = x3 * 0.000244140625f;
                }
            }
        }
        for (uint row = 0u; row < 4u; ++row) {
            if (lane_active && row_base + row < out_dim) {
                const device ushort* gate_w16 = (const device ushort*)(gate_ws + row * row_bytes);
                const device ushort* up_w16 = (const device ushort*)(up_ws + row * row_bytes);
                const float gate_scale = gate_scale_base[row * groups];
                const float gate_bias = gate_bias_base[row * groups];
                const float up_scale = up_scale_base[row * groups];
                const float up_bias = up_bias_base[row * groups];
                uint gate_words[4];
                uint up_words[4];
                for (uint i = 0u; i < 4u; ++i) {
                    gate_words[i] = uint(gate_w16[i]);
                    up_words[i] = uint(up_w16[i]);
                }
                for (uint s = 0u; s < S; ++s) {
                    float gate_accum = 0.0f;
                    float up_accum = 0.0f;
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint gate_word = gate_words[i];
                        const uint up_word = up_words[i];
                        gate_accum = fma(xt[s][4u * i], float(gate_word & 0x000fu), gate_accum);
                        gate_accum = fma(xt[s][4u * i + 1u], float(gate_word & 0x00f0u), gate_accum);
                        gate_accum = fma(xt[s][4u * i + 2u], float(gate_word & 0x0f00u), gate_accum);
                        gate_accum = fma(xt[s][4u * i + 3u], float(gate_word & 0xf000u), gate_accum);
                        up_accum = fma(xt[s][4u * i], float(up_word & 0x000fu), up_accum);
                        up_accum = fma(xt[s][4u * i + 1u], float(up_word & 0x00f0u), up_accum);
                        up_accum = fma(xt[s][4u * i + 2u], float(up_word & 0x0f00u), up_accum);
                        up_accum = fma(xt[s][4u * i + 3u], float(up_word & 0xf000u), up_accum);
                    }
                    gate_result[s][row] =
                        fma(gate_scale, gate_accum, fma(sum[s], gate_bias, gate_result[s][row]));
                    up_result[s][row] =
                        fma(up_scale, up_accum, fma(sum[s], up_bias, up_result[s][row]));
                }
            }
        }
        gate_ws += 256u;
        up_ws += 256u;
        gate_scale_base += 8u;
        gate_bias_base += 8u;
        up_scale_base += 8u;
        up_bias_base += 8u;
        for (uint s = 0u; s < S; ++s) {
            xs[s] += 512u;
        }
    }

    for (uint s = 0u; s < S; ++s) {
        if (slots[s] == 0xFFFFFFFFu) {
            continue;
        }
        for (uint row = 0u; row < 4u; ++row) {
            const float gate = simd_sum(gate_result[s][row]);
            const float up = simd_sum(up_result[s][row]);
            if (simd_lid == 0u && row_base + row < out_dim) {
                float activated;
                if (activation == 1u) {
                    const float inner = 0.7978846f * (gate + 0.044715f * gate * gate * gate);
                    activated = 0.5f * gate *
                        (1.0f + tanh(clamp(inner, -20.0f, 20.0f)));
                } else {
                    activated = gate / (1.0f + exp(-gate));
                }
                out[(slots[s] * out_dim) + row_base + row] = activated * up;
            }
        }
    }
}

#define AFFINE_GATHER_GATE_UP_U4_MULTI(S)                                               \
kernel void affine_gather_gate_up_swiglu_fast_u4_gs64_multi##S##_f32(                  \
    device const float* lhs [[buffer(0)]],                                              \
    device const uint* gate_packed [[buffer(1)]],                                       \
    device const bfloat* gate_scales [[buffer(2)]],                                     \
    device const bfloat* gate_biases [[buffer(3)]],                                     \
    device const uint* up_packed [[buffer(4)]],                                         \
    device const bfloat* up_scales [[buffer(5)]],                                       \
    device const bfloat* up_biases [[buffer(6)]],                                       \
    device const uint* expert_indices [[buffer(7)]],                                    \
    device float* out [[buffer(8)]],                                                    \
    constant uint4& dims [[buffer(9)]],                                                 \
    constant uint4& quant [[buffer(10)]],                                               \
    constant uint& activation [[buffer(11)]],                                           \
    device const uint* slot_order [[buffer(12)]],                                       \
    uint simd_gid [[simdgroup_index_in_threadgroup]],                                   \
    uint simd_lid [[thread_index_in_simdgroup]],                                        \
    uint2 tile [[threadgroup_position_in_grid]]                                         \
) {                                                                                     \
    affine_gather_gate_up_swiglu_fast_u4_gs64_multi_f32_body<S>(lhs, gate_packed,      \
        gate_scales, gate_biases, up_packed, up_scales, up_biases, expert_indices, out, \
        dims, quant, activation, simd_gid, simd_lid, tile, slot_order);                 \
}
AFFINE_GATHER_GATE_UP_U4_MULTI(2)

kernel void affine_gather_gate_up_swiglu_fast_u8_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* gate_packed [[buffer(1)]],
    device const bfloat* gate_scales [[buffer(2)]],
    device const bfloat* gate_biases [[buffer(3)]],
    device const uint* up_packed [[buffer(4)]],
    device const bfloat* up_scales [[buffer(5)]],
    device const bfloat* up_biases [[buffer(6)]],
    device const uint* expert_indices [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant uint4& dims [[buffer(9)]],
    constant uint4& quant [[buffer(10)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot = tile.x;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    if (slot >= topk || row_base >= out_dim) {
        return;
    }

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }

    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const device uint* gate_ws =
        gate_packed + ((expert * out_dim + row_base) * packed_cols) + simd_lid;
    const device uint* up_ws =
        up_packed + ((expert * out_dim + row_base) * packed_cols) + simd_lid;
    const device bfloat* gate_scale_base =
        gate_scales + ((expert * out_dim + row_base) * groups);
    const device bfloat* gate_bias_base =
        gate_biases + ((expert * out_dim + row_base) * groups);
    const device bfloat* up_scale_base =
        up_scales + ((expert * out_dim + row_base) * groups);
    const device bfloat* up_bias_base =
        up_biases + ((expert * out_dim + row_base) * groups);
    const device float* x = lhs + lhs_row * in_dim + simd_lid * values_per_word;

    float gate_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float up_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* gate_row_words = gate_ws + row * packed_cols;
                const device uint* up_row_words = up_ws + row * packed_cols;
                float gate_accum = 0.0f;
                float up_accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint gate_word = gate_row_words[word * 32u];
                    const uint up_word = up_row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 16u;
                    const float gate_scale = gate_scale_base[row * groups + group];
                    const float gate_bias = gate_bias_base[row * groups + group];
                    const float up_scale = up_scale_base[row * groups + group];
                    const float up_bias = up_bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                    gate_accum += xt[base] * ((float(gate_word & 0x000000ffu) * gate_scale) + gate_bias);
                    gate_accum += xt[base + 1u] * ((float((gate_word >> 8u) & 0x000000ffu) * gate_scale) + gate_bias);
                    gate_accum += xt[base + 2u] * ((float((gate_word >> 16u) & 0x000000ffu) * gate_scale) + gate_bias);
                    gate_accum += xt[base + 3u] * ((float((gate_word >> 24u) & 0x000000ffu) * gate_scale) + gate_bias);
                    up_accum += xt[base] * ((float(up_word & 0x000000ffu) * up_scale) + up_bias);
                    up_accum += xt[base + 1u] * ((float((up_word >> 8u) & 0x000000ffu) * up_scale) + up_bias);
                    up_accum += xt[base + 2u] * ((float((up_word >> 16u) & 0x000000ffu) * up_scale) + up_bias);
                    up_accum += xt[base + 3u] * ((float((up_word >> 24u) & 0x000000ffu) * up_scale) + up_bias);
                }
                gate_result[row] += gate_accum;
                up_result[row] += up_accum;
            }
        }

        gate_ws += words_per_block;
        up_ws += words_per_block;
        gate_scale_base += values_per_block / 64u;
        gate_bias_base += values_per_block / 64u;
        up_scale_base += values_per_block / 64u;
        up_bias_base += values_per_block / 64u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float gate = simd_sum(gate_result[row]);
        const float up = simd_sum(up_result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[(slot * out_dim) + row_base + row] = (gate / (1.0f + exp(-gate))) * up;
        }
    }
}

kernel void affine_gather_gate_up_swiglu_fast_u8_gs128_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* gate_packed [[buffer(1)]],
    device const bfloat* gate_scales [[buffer(2)]],
    device const bfloat* gate_biases [[buffer(3)]],
    device const uint* up_packed [[buffer(4)]],
    device const bfloat* up_scales [[buffer(5)]],
    device const bfloat* up_biases [[buffer(6)]],
    device const uint* expert_indices [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant uint4& dims [[buffer(9)]],
    constant uint4& quant [[buffer(10)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint groups = quant.z;
    const uint lhs_rows = quant.w;
    const uint slot = tile.x;
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    if (slot >= topk || row_base >= out_dim) {
        return;
    }

    const uint expert = expert_indices[slot];
    uint lhs_row = 0u;
    if (lhs_rows == 1u) {
        lhs_row = 0u;
    } else if (lhs_rows == topk) {
        lhs_row = slot;
    } else {
        const uint slots_per_row = (topk > lhs_rows) ? (topk / lhs_rows) : 1u;
        lhs_row = min(slot / slots_per_row, lhs_rows - 1u);
    }

    const uint results_per_simdgroup = 4u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const device uint* gate_ws =
        gate_packed + ((expert * out_dim + row_base) * packed_cols) + simd_lid;
    const device uint* up_ws =
        up_packed + ((expert * out_dim + row_base) * packed_cols) + simd_lid;
    const device bfloat* gate_scale_base =
        gate_scales + ((expert * out_dim + row_base) * groups);
    const device bfloat* gate_bias_base =
        gate_biases + ((expert * out_dim + row_base) * groups);
    const device bfloat* up_scale_base =
        up_scales + ((expert * out_dim + row_base) * groups);
    const device bfloat* up_bias_base =
        up_biases + ((expert * out_dim + row_base) * groups);
    const device float* x = lhs + lhs_row * in_dim + simd_lid * values_per_word;

    float gate_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float up_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* gate_row_words = gate_ws + row * packed_cols;
                const device uint* up_row_words = up_ws + row * packed_cols;
                float gate_accum = 0.0f;
                float up_accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint gate_word = gate_row_words[word * 32u];
                    const uint up_word = up_row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 32u;
                    const float gate_scale = gate_scale_base[row * groups + group];
                    const float gate_bias = gate_bias_base[row * groups + group];
                    const float up_scale = up_scale_base[row * groups + group];
                    const float up_bias = up_bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                    gate_accum += xt[base] * ((float(gate_word & 0x000000ffu) * gate_scale) + gate_bias);
                    gate_accum += xt[base + 1u] * ((float((gate_word >> 8u) & 0x000000ffu) * gate_scale) + gate_bias);
                    gate_accum += xt[base + 2u] * ((float((gate_word >> 16u) & 0x000000ffu) * gate_scale) + gate_bias);
                    gate_accum += xt[base + 3u] * ((float((gate_word >> 24u) & 0x000000ffu) * gate_scale) + gate_bias);
                    up_accum += xt[base] * ((float(up_word & 0x000000ffu) * up_scale) + up_bias);
                    up_accum += xt[base + 1u] * ((float((up_word >> 8u) & 0x000000ffu) * up_scale) + up_bias);
                    up_accum += xt[base + 2u] * ((float((up_word >> 16u) & 0x000000ffu) * up_scale) + up_bias);
                    up_accum += xt[base + 3u] * ((float((up_word >> 24u) & 0x000000ffu) * up_scale) + up_bias);
                }
                gate_result[row] += gate_accum;
                up_result[row] += up_accum;
            }
        }

        gate_ws += words_per_block;
        up_ws += words_per_block;
        gate_scale_base += values_per_block / 128u;
        gate_bias_base += values_per_block / 128u;
        up_scale_base += values_per_block / 128u;
        up_bias_base += values_per_block / 128u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float gate = simd_sum(gate_result[row]);
        const float up = simd_sum(up_result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[(slot * out_dim) + row_base + row] = (gate / (1.0f + exp(-gate))) * up;
        }
    }
}

// NON-gather, batch=1 variant of the fused gate+up+swiglu: fuses the two QMVs
// (gate_proj, up_proj) of the SHARED expert and the swiglu into ONE dispatch. Exact
// copy of `affine_qmv_fast_u4_gs64_f32` (single-row, 2 simdgroups × 4 rows) but with
// two 4-bit gs64 weights and the swiglu fusion at the output. Requires in_dim % 512 == 0.
kernel void affine_gate_up_swiglu_fast_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* gate_packed [[buffer(1)]],
    device const bfloat* gate_scales [[buffer(2)]],
    device const bfloat* gate_biases [[buffer(3)]],
    device const uint* up_packed [[buffer(4)]],
    device const bfloat* up_scales [[buffer(5)]],
    device const bfloat* up_biases [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant uint4& dims [[buffer(8)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact, f32 CPU oracle): explicit
    // fma() products, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // off; solo and row-wise verification return the same bits.
    #pragma METAL fp contract(off)
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    if (row_base >= out_dim) {
        return;
    }

    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* gate_ws = ((const device uchar*)gate_packed) +
        row_base * row_bytes + simd_lid * 8u;
    const device uchar* up_ws = ((const device uchar*)up_packed) +
        row_base * row_bytes + simd_lid * 8u;
    const device bfloat* gate_scale_base =
        gate_scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* gate_bias_base =
        gate_biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* up_scale_base =
        up_scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* up_bias_base =
        up_biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_thread;

    float gate_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float up_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        float xt[16];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_thread; i += 4u) {
            const float x0 = x[i];
            const float x1 = x[i + 1u];
            const float x2 = x[i + 2u];
            const float x3 = x[i + 3u];
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1u] = x1 * 0.0625f;
            xt[i + 2u] = x2 * 0.00390625f;
            xt[i + 3u] = x3 * 0.000244140625f;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device ushort* gate_w16 = (const device ushort*)(gate_ws + row * row_bytes);
                const device ushort* up_w16 = (const device ushort*)(up_ws + row * row_bytes);
                const float gate_scale = gate_scale_base[row * groups];
                const float gate_bias = gate_bias_base[row * groups];
                const float up_scale = up_scale_base[row * groups];
                const float up_bias = up_bias_base[row * groups];
                float gate_accum = 0.0f;
                float up_accum = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const ushort gate_word = gate_w16[i];
                    const ushort up_word = up_w16[i];
                    gate_accum = fma(xt[4u * i], float(gate_word & 0x000fu), gate_accum);
                    gate_accum = fma(xt[4u * i + 1u], float(gate_word & 0x00f0u), gate_accum);
                    gate_accum = fma(xt[4u * i + 2u], float(gate_word & 0x0f00u), gate_accum);
                    gate_accum = fma(xt[4u * i + 3u], float(gate_word & 0xf000u), gate_accum);
                    up_accum = fma(xt[4u * i], float(up_word & 0x000fu), up_accum);
                    up_accum = fma(xt[4u * i + 1u], float(up_word & 0x00f0u), up_accum);
                    up_accum = fma(xt[4u * i + 2u], float(up_word & 0x0f00u), up_accum);
                    up_accum = fma(xt[4u * i + 3u], float(up_word & 0xf000u), up_accum);
                }
                gate_result[row] = fma(gate_scale, gate_accum, fma(sum, gate_bias, gate_result[row]));
                up_result[row] = fma(up_scale, up_accum, fma(sum, up_bias, up_result[row]));
            }
        }

        gate_ws += 256u;
        up_ws += 256u;
        gate_scale_base += 8u;
        gate_bias_base += 8u;
        up_scale_base += 8u;
        up_bias_base += 8u;
        x += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float gate = simd_sum(gate_result[row]);
        const float up = simd_sum(up_result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = (gate / (1.0f + exp(-gate))) * up;
        }
    }
}

kernel void affine_gate_up_swiglu_fast_u8_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* gate_packed [[buffer(1)]],
    device const bfloat* gate_scales [[buffer(2)]],
    device const bfloat* gate_biases [[buffer(3)]],
    device const uint* up_packed [[buffer(4)]],
    device const bfloat* up_scales [[buffer(5)]],
    device const bfloat* up_biases [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant uint4& dims [[buffer(8)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const device uint* gate_ws = gate_packed + row_base * packed_cols + simd_lid;
    const device uint* up_ws = up_packed + row_base * packed_cols + simd_lid;
    const device bfloat* gate_scale_base = gate_scales + row_base * groups;
    const device bfloat* gate_bias_base = gate_biases + row_base * groups;
    const device bfloat* up_scale_base = up_scales + row_base * groups;
    const device bfloat* up_bias_base = up_biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float gate_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float up_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device uint* gate_row_words = gate_ws + row * packed_cols;
            const device uint* up_row_words = up_ws + row * packed_cols;
            float gate_accum = 0.0f;
            float up_accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint gate_word = gate_row_words[word * 32u];
                const uint up_word = up_row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / 16u;
                const float gate_scale = gate_scale_base[row * groups + group];
                const float gate_bias = gate_bias_base[row * groups + group];
                const float up_scale = up_scale_base[row * groups + group];
                const float up_bias = up_bias_base[row * groups + group];
                const uint base = word * values_per_word;
                gate_accum += xt[base] * ((float(gate_word & 0x000000ffu) * gate_scale) + gate_bias);
                gate_accum += xt[base + 1u] * ((float((gate_word >> 8u) & 0x000000ffu) * gate_scale) + gate_bias);
                gate_accum += xt[base + 2u] * ((float((gate_word >> 16u) & 0x000000ffu) * gate_scale) + gate_bias);
                gate_accum += xt[base + 3u] * ((float((gate_word >> 24u) & 0x000000ffu) * gate_scale) + gate_bias);
                up_accum += xt[base] * ((float(up_word & 0x000000ffu) * up_scale) + up_bias);
                up_accum += xt[base + 1u] * ((float((up_word >> 8u) & 0x000000ffu) * up_scale) + up_bias);
                up_accum += xt[base + 2u] * ((float((up_word >> 16u) & 0x000000ffu) * up_scale) + up_bias);
                up_accum += xt[base + 3u] * ((float((up_word >> 24u) & 0x000000ffu) * up_scale) + up_bias);
            }
            gate_result[row] += gate_accum;
            up_result[row] += up_accum;
        }

        gate_ws += words_per_block;
        up_ws += words_per_block;
        gate_scale_base += values_per_block / 64u;
        gate_bias_base += values_per_block / 64u;
        up_scale_base += values_per_block / 64u;
        up_bias_base += values_per_block / 64u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float gate = simd_sum(gate_result[row]);
        const float up = simd_sum(up_result[row]);
        if (simd_lid == 0u) {
            out[tile.x * out_dim + row_base + row] = (gate / (1.0f + exp(-gate))) * up;
        }
    }
}

kernel void affine_gate_up_swiglu_gate_fast_u8_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* gate_packed [[buffer(1)]],
    device const bfloat* gate_scales [[buffer(2)]],
    device const bfloat* gate_biases [[buffer(3)]],
    device const uint* up_packed [[buffer(4)]],
    device const bfloat* up_scales [[buffer(5)]],
    device const bfloat* up_biases [[buffer(6)]],
    device const uint* shared_gate_packed [[buffer(7)]],
    device const bfloat* shared_gate_scales [[buffer(8)]],
    device const bfloat* shared_gate_biases [[buffer(9)]],
    device float* out [[buffer(10)]],
    device float* shared_gate_out [[buffer(11)]],
    constant uint4& dims [[buffer(12)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint out_groups = (out_dim + 7u) / 8u;

    if (tile.y == out_groups) {
        if (simd_gid != 0u) {
            return;
        }
        const device uint* ws = shared_gate_packed + simd_lid;
        const device bfloat* scale_base = shared_gate_scales;
        const device bfloat* bias_base = shared_gate_biases;
        const device float* x = lhs + simd_lid * values_per_word;

        float result = 0.0f;
        for (uint k = 0u; k < in_dim; k += values_per_block) {
            float xt[16];
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint base = word * values_per_word;
                const uint x_offset = word * 32u * values_per_word;
                xt[base] = x[x_offset];
                xt[base + 1u] = x[x_offset + 1u];
                xt[base + 2u] = x[x_offset + 2u];
                xt[base + 3u] = x[x_offset + 3u];
            }

            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = ws[word * 32u];
                const uint group = (simd_lid + word * 32u) / 16u;
                const float scale = scale_base[group];
                const float bias = bias_base[group];
                const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
            }
            result += accum;

            ws += words_per_block;
            scale_base += values_per_block / 64u;
            bias_base += values_per_block / 64u;
            x += values_per_block;
        }

        const float reduced = simd_sum(result);
        if (simd_lid == 0u) {
            shared_gate_out[0] = reduced;
        }
        return;
    }
    if (tile.y > out_groups) {
        return;
    }

    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const device uint* gate_ws = gate_packed + row_base * packed_cols + simd_lid;
    const device uint* up_ws = up_packed + row_base * packed_cols + simd_lid;
    const device bfloat* gate_scale_base = gate_scales + row_base * groups;
    const device bfloat* gate_bias_base = gate_biases + row_base * groups;
    const device bfloat* up_scale_base = up_scales + row_base * groups;
    const device bfloat* up_bias_base = up_biases + row_base * groups;
    const device float* x = lhs + simd_lid * values_per_word;

    float gate_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float up_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const uint out_row = row_base + row;
            if (out_row < out_dim) {
                const device uint* gate_row_words = gate_ws + row * packed_cols;
                const device uint* up_row_words = up_ws + row * packed_cols;
                float gate_accum = 0.0f;
                float up_accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint gate_word = gate_row_words[word * 32u];
                    const uint up_word = up_row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 16u;
                    const float gate_scale = gate_scale_base[row * groups + group];
                    const float gate_bias = gate_bias_base[row * groups + group];
                    const float up_scale = up_scale_base[row * groups + group];
                    const float up_bias = up_bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                    gate_accum += xt[base] * ((float(gate_word & 0x000000ffu) * gate_scale) + gate_bias);
                    gate_accum += xt[base + 1u] * ((float((gate_word >> 8u) & 0x000000ffu) * gate_scale) + gate_bias);
                    gate_accum += xt[base + 2u] * ((float((gate_word >> 16u) & 0x000000ffu) * gate_scale) + gate_bias);
                    gate_accum += xt[base + 3u] * ((float((gate_word >> 24u) & 0x000000ffu) * gate_scale) + gate_bias);
                    up_accum += xt[base] * ((float(up_word & 0x000000ffu) * up_scale) + up_bias);
                    up_accum += xt[base + 1u] * ((float((up_word >> 8u) & 0x000000ffu) * up_scale) + up_bias);
                    up_accum += xt[base + 2u] * ((float((up_word >> 16u) & 0x000000ffu) * up_scale) + up_bias);
                    up_accum += xt[base + 3u] * ((float((up_word >> 24u) & 0x000000ffu) * up_scale) + up_bias);
                }
                gate_result[row] += gate_accum;
                up_result[row] += up_accum;
            }
        }

        gate_ws += words_per_block;
        up_ws += words_per_block;
        gate_scale_base += values_per_block / 64u;
        gate_bias_base += values_per_block / 64u;
        up_scale_base += values_per_block / 64u;
        up_bias_base += values_per_block / 64u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const uint out_row = row_base + row;
        const float gate = simd_sum(gate_result[row]);
        const float up = simd_sum(up_result[row]);
        if (simd_lid == 0u && out_row < out_dim) {
            out[out_row] = (gate / (1.0f + exp(-gate))) * up;
        }
    }
}

kernel void affine_gate_up_swiglu_gate_fast_u8_gs128_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* gate_packed [[buffer(1)]],
    device const bfloat* gate_scales [[buffer(2)]],
    device const bfloat* gate_biases [[buffer(3)]],
    device const uint* up_packed [[buffer(4)]],
    device const bfloat* up_scales [[buffer(5)]],
    device const bfloat* up_biases [[buffer(6)]],
    device const uint* shared_gate_packed [[buffer(7)]],
    device const bfloat* shared_gate_scales [[buffer(8)]],
    device const bfloat* shared_gate_biases [[buffer(9)]],
    device float* out [[buffer(10)]],
    device float* shared_gate_out [[buffer(11)]],
    constant uint4& dims [[buffer(12)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint out_groups = (out_dim + 7u) / 8u;

    if (tile.y == out_groups) {
        if (simd_gid != 0u) {
            return;
        }
        const device uint* ws = shared_gate_packed + simd_lid;
        const device bfloat* scale_base = shared_gate_scales;
        const device bfloat* bias_base = shared_gate_biases;
        const device float* x = lhs + simd_lid * values_per_word;

        float result = 0.0f;
        for (uint k = 0u; k < in_dim; k += values_per_block) {
            float xt[16];
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint base = word * values_per_word;
                const uint x_offset = word * 32u * values_per_word;
                xt[base] = x[x_offset];
                xt[base + 1u] = x[x_offset + 1u];
                xt[base + 2u] = x[x_offset + 2u];
                xt[base + 3u] = x[x_offset + 3u];
            }

            float accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint packed_word = ws[word * 32u];
                const uint group = (simd_lid + word * 32u) / 32u;
                const float scale = scale_base[group];
                const float bias = bias_base[group];
                const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
            }
            result += accum;

            ws += words_per_block;
            scale_base += values_per_block / 128u;
            bias_base += values_per_block / 128u;
            x += values_per_block;
        }

        const float reduced = simd_sum(result);
        if (simd_lid == 0u) {
            shared_gate_out[0] = reduced;
        }
        return;
    }
    if (tile.y > out_groups || simd_gid >= simdgroups) {
        return;
    }

    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const device uint* gate_ws = gate_packed + row_base * packed_cols + simd_lid;
    const device uint* up_ws = up_packed + row_base * packed_cols + simd_lid;
    const device bfloat* gate_scale_base = gate_scales + row_base * groups;
    const device bfloat* gate_bias_base = gate_biases + row_base * groups;
    const device bfloat* up_scale_base = up_scales + row_base * groups;
    const device bfloat* up_bias_base = up_biases + row_base * groups;
    const device float* x = lhs + simd_lid * values_per_word;

    float gate_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float up_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const uint out_row = row_base + row;
            if (out_row < out_dim) {
                const device uint* gate_row_words = gate_ws + row * packed_cols;
                const device uint* up_row_words = up_ws + row * packed_cols;
                float gate_accum = 0.0f;
                float up_accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint gate_word = gate_row_words[word * 32u];
                    const uint up_word = up_row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 32u;
                    const float gate_scale = gate_scale_base[row * groups + group];
                    const float gate_bias = gate_bias_base[row * groups + group];
                    const float up_scale = up_scale_base[row * groups + group];
                    const float up_bias = up_bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                    gate_accum += xt[base] * ((float(gate_word & 0x000000ffu) * gate_scale) + gate_bias);
                    gate_accum += xt[base + 1u] * ((float((gate_word >> 8u) & 0x000000ffu) * gate_scale) + gate_bias);
                    gate_accum += xt[base + 2u] * ((float((gate_word >> 16u) & 0x000000ffu) * gate_scale) + gate_bias);
                    gate_accum += xt[base + 3u] * ((float((gate_word >> 24u) & 0x000000ffu) * gate_scale) + gate_bias);
                    up_accum += xt[base] * ((float(up_word & 0x000000ffu) * up_scale) + up_bias);
                    up_accum += xt[base + 1u] * ((float((up_word >> 8u) & 0x000000ffu) * up_scale) + up_bias);
                    up_accum += xt[base + 2u] * ((float((up_word >> 16u) & 0x000000ffu) * up_scale) + up_bias);
                    up_accum += xt[base + 3u] * ((float((up_word >> 24u) & 0x000000ffu) * up_scale) + up_bias);
                }
                gate_result[row] += gate_accum;
                up_result[row] += up_accum;
            }
        }

        gate_ws += words_per_block;
        up_ws += words_per_block;
        gate_scale_base += values_per_block / 128u;
        gate_bias_base += values_per_block / 128u;
        up_scale_base += values_per_block / 128u;
        up_bias_base += values_per_block / 128u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const uint out_row = row_base + row;
        const float gate = simd_sum(gate_result[row]);
        const float up = simd_sum(up_result[row]);
        if (simd_lid == 0u && out_row < out_dim) {
            out[out_row] = (gate / (1.0f + exp(-gate))) * up;
        }
    }
}

kernel void affine_gate_up_swiglu_fast_u8_gs128_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* gate_packed [[buffer(1)]],
    device const bfloat* gate_scales [[buffer(2)]],
    device const bfloat* gate_biases [[buffer(3)]],
    device const uint* up_packed [[buffer(4)]],
    device const bfloat* up_scales [[buffer(5)]],
    device const bfloat* up_biases [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant uint4& dims [[buffer(8)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const device uint* gate_ws = gate_packed + row_base * packed_cols + simd_lid;
    const device uint* up_ws = up_packed + row_base * packed_cols + simd_lid;
    const device bfloat* gate_scale_base = gate_scales + row_base * groups;
    const device bfloat* gate_bias_base = gate_biases + row_base * groups;
    const device bfloat* up_scale_base = up_scales + row_base * groups;
    const device bfloat* up_bias_base = up_biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;

    float gate_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float up_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset];
            xt[base + 1u] = x[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const device uint* gate_row_words = gate_ws + row * packed_cols;
            const device uint* up_row_words = up_ws + row * packed_cols;
            float gate_accum = 0.0f;
            float up_accum = 0.0f;
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint gate_word = gate_row_words[word * 32u];
                const uint up_word = up_row_words[word * 32u];
                const uint group = (simd_lid + word * 32u) / 32u;
                const float gate_scale = gate_scale_base[row * groups + group];
                const float gate_bias = gate_bias_base[row * groups + group];
                const float up_scale = up_scale_base[row * groups + group];
                const float up_bias = up_bias_base[row * groups + group];
                const uint base = word * values_per_word;
                gate_accum += xt[base] * ((float(gate_word & 0x000000ffu) * gate_scale) + gate_bias);
                gate_accum += xt[base + 1u] * ((float((gate_word >> 8u) & 0x000000ffu) * gate_scale) + gate_bias);
                gate_accum += xt[base + 2u] * ((float((gate_word >> 16u) & 0x000000ffu) * gate_scale) + gate_bias);
                gate_accum += xt[base + 3u] * ((float((gate_word >> 24u) & 0x000000ffu) * gate_scale) + gate_bias);
                up_accum += xt[base] * ((float(up_word & 0x000000ffu) * up_scale) + up_bias);
                up_accum += xt[base + 1u] * ((float((up_word >> 8u) & 0x000000ffu) * up_scale) + up_bias);
                up_accum += xt[base + 2u] * ((float((up_word >> 16u) & 0x000000ffu) * up_scale) + up_bias);
                up_accum += xt[base + 3u] * ((float((up_word >> 24u) & 0x000000ffu) * up_scale) + up_bias);
            }
            gate_result[row] += gate_accum;
            up_result[row] += up_accum;
        }

        gate_ws += words_per_block;
        up_ws += words_per_block;
        gate_scale_base += values_per_block / 128u;
        gate_bias_base += values_per_block / 128u;
        up_scale_base += values_per_block / 128u;
        up_bias_base += values_per_block / 128u;
        x += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float gate = simd_sum(gate_result[row]);
        const float up = simd_sum(up_result[row]);
        if (simd_lid == 0u) {
            out[tile.x * out_dim + row_base + row] = (gate / (1.0f + exp(-gate))) * up;
        }
    }
}

kernel void affine_qkv_split_qmv_fast_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    device float* q_out [[buffer(5)]],
    device float* gate_out [[buffer(6)]],
    constant uint4& dims [[buffer(7)]],
    constant uint2& q_dims [[buffer(8)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact, f32 CPU oracle): explicit
    // fma() products, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // off; solo and row-wise verification return the same bits.
    #pragma METAL fp contract(off)
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint q_heads = q_dims.x;
    const uint head_dim = q_dims.y;
    const uint q_gate_dim = q_heads * head_dim * 2u;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    if (row_base >= out_dim) {
        return;
    }

    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* ws = ((const device uchar*)packed) +
        row_base * row_bytes + simd_lid * 8u;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_thread;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        float xt[16];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_thread; i += 4u) {
            const float x0 = x[i];
            const float x1 = x[i + 1u];
            const float x2 = x[i + 2u];
            const float x3 = x[i + 3u];
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1u] = x1 * 0.0625f;
            xt[i + 2u] = x2 * 0.00390625f;
            xt[i + 3u] = x3 * 0.000244140625f;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
                const float scale = scale_base[row * groups];
                const float bias = bias_base[row * groups];
                float accum = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const ushort word = w16[i];
                    accum = fma(xt[4u * i], float(word & 0x000fu), accum);
                    accum = fma(xt[4u * i + 1u], float(word & 0x00f0u), accum);
                    accum = fma(xt[4u * i + 2u], float(word & 0x0f00u), accum);
                    accum = fma(xt[4u * i + 3u], float(word & 0xf000u), accum);
                }
                result[row] = fma(scale, accum, fma(sum, bias, result[row]));
            }
        }
        ws += block_size / 2u;
        scale_base += 32u / scale_step_per_thread;
        bias_base += 32u / scale_step_per_thread;
        x += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const uint out_row = row_base + row;
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && out_row < out_dim) {
            if (out_row < q_gate_dim) {
                const uint pair = out_row / (2u * head_dim);
                const uint col = out_row - pair * 2u * head_dim;
                if (col < head_dim) {
                    q_out[pair * head_dim + col] = reduced;
                } else {
                    gate_out[pair * head_dim + (col - head_dim)] = reduced;
                }
            } else {
                out[tile.x * out_dim + out_row] = reduced;
            }
        }
    }
}

kernel void affine_qkv_split_qmv_fast_u3_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    device float* q_out [[buffer(5)]],
    device float* gate_out [[buffer(6)]],
    constant uint4& dims [[buffer(7)]],
    constant uint2& q_dims [[buffer(8)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint q_heads = q_dims.x;
    const uint head_dim = q_dims.y;
    const uint q_gate_dim = q_heads * head_dim * 2u;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 8u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    if (row_base >= out_dim) {
        return;
    }

    const uint scale_step_per_thread = 8u;
    const device uint* ws = packed + row_base * packed_cols;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_thread;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        float xt[8];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_thread; ++i) {
            xt[i] = x[i];
            sum += x[i];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                const uint pack24 = load_u3x8_pack24(row_words, simd_lid);
                const float scale = scale_base[row * groups];
                const float bias = bias_base[row * groups];
                float accum = 0.0f;
                accum += xt[0] * float((pack24 >> 0u) & 0x07u);
                accum += xt[1] * float((pack24 >> 3u) & 0x07u);
                accum += xt[2] * float((pack24 >> 6u) & 0x07u);
                accum += xt[3] * float((pack24 >> 9u) & 0x07u);
                accum += xt[4] * float((pack24 >> 12u) & 0x07u);
                accum += xt[5] * float((pack24 >> 15u) & 0x07u);
                accum += xt[6] * float((pack24 >> 18u) & 0x07u);
                accum += xt[7] * float((pack24 >> 21u) & 0x07u);
                result[row] += scale * accum + sum * bias;
            }
        }
        ws += 24u;
        scale_base += 4u;
        bias_base += 4u;
        x += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const uint out_row = row_base + row;
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && out_row < out_dim) {
            if (out_row < q_gate_dim) {
                const uint pair = out_row / (2u * head_dim);
                const uint col = out_row - pair * 2u * head_dim;
                if (col < head_dim) {
                    q_out[pair * head_dim + col] = reduced;
                } else {
                    gate_out[pair * head_dim + (col - head_dim)] = reduced;
                }
            } else {
                out[tile.x * out_dim + out_row] = reduced;
            }
        }
    }
}

kernel void affine_qmv_rms_fast_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rms_weight [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const bfloat* scales [[buffer(3)]],
    device const bfloat* biases [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact): contraction off, like
    // the qmv and the `rms_norm_simd_rows_f32` mirror of row-wise verification.
    #pragma METAL fp contract(off)
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    // All simdgroups take part in the barrier, even without a valid row.
    // Weight reads and writes are masked by out_dim.

    threadgroup float inv_rms_shared;
    float sumsq = 0.0f;
    if (simd_gid == 0u) {
        const device float* norm_x = lhs + tile.x * in_dim + simd_lid * values_per_thread;
        for (uint k = 0u; k < in_dim; k += block_size) {
            for (uint i = 0u; i < values_per_thread; ++i) {
                const float value = norm_x[i];
                sumsq = fma(value, value, sumsq);
            }
            norm_x += block_size;
        }
        const float reduced_sumsq = simd_sum(sumsq);
        if (simd_lid == 0u) {
            inv_rms_shared = rsqrt((reduced_sumsq / float(in_dim)) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = inv_rms_shared;

    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* ws = ((const device uchar*)packed) +
        row_base * row_bytes + simd_lid * 8u;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_thread;
    const device float* gamma = rms_weight + simd_lid * values_per_thread;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        float xt[16];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_thread; i += 4u) {
            const float x0 = x[i] * inv_rms * gamma[i];
            const float x1 = x[i + 1u] * inv_rms * gamma[i + 1u];
            const float x2 = x[i + 2u] * inv_rms * gamma[i + 2u];
            const float x3 = x[i + 3u] * inv_rms * gamma[i + 3u];
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1u] = x1 * 0.0625f;
            xt[i + 2u] = x2 * 0.00390625f;
            xt[i + 3u] = x3 * 0.000244140625f;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
                const float scale = scale_base[row * groups];
                const float bias = bias_base[row * groups];
                float accum = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const ushort word = w16[i];
                    accum = fma(xt[4u * i], float(word & 0x000fu), accum);
                    accum = fma(xt[4u * i + 1u], float(word & 0x00f0u), accum);
                    accum = fma(xt[4u * i + 2u], float(word & 0x0f00u), accum);
                    accum = fma(xt[4u * i + 3u], float(word & 0xf000u), accum);
                }
                result[row] = fma(scale, accum, fma(sum, bias, result[row]));
            }
        }
        ws += block_size / 2u;
        scale_base += 32u / scale_step_per_thread;
        bias_base += 32u / scale_step_per_thread;
        x += block_size;
        gamma += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qmv_rms_fast_u8_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rms_weight [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const bfloat* scales [[buffer(3)]],
    device const bfloat* biases [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    threadgroup float inv_rms_shared;
    float sumsq = 0.0f;
    if (simd_gid == 0u) {
        // NOTE: rms prologue alone under contraction off, like its row-wise mirror
        // (`rms_norm_simd*_rows_f32`): `sumsq` and `sumsq / dim + eps` return the
        // same bits there. The quantized loop keeps its implicit contraction.
        #pragma METAL fp contract(off)
        const device float* norm_x = lhs + tile.x * in_dim + simd_lid * values_per_thread;
        for (uint k = 0u; k < in_dim; k += values_per_block) {
            for (uint i = 0u; i < values_per_thread; ++i) {
                const float value = norm_x[i];
                sumsq = fma(value, value, sumsq);
            }
            norm_x += values_per_block;
        }
        const float reduced_sumsq = simd_sum(sumsq);
        if (simd_lid == 0u) {
            inv_rms_shared = rsqrt((reduced_sumsq / float(in_dim)) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = inv_rms_shared;

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;
    const device float* gamma = rms_weight + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset] * inv_rms * gamma[x_offset];
            xt[base + 1u] = x[x_offset + 1u] * inv_rms * gamma[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u] * inv_rms * gamma[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u] * inv_rms * gamma[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                float accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint packed_word = row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 16u;
                    const float scale = scale_base[row * groups + group];
                    const float bias = bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                        accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                        accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                        accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                        accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
                }
                result[row] += accum;
            }
        }

        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x += values_per_block;
        gamma += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qmv_rms_fast_u8_gs128_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rms_weight [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const bfloat* scales [[buffer(3)]],
    device const bfloat* biases [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    threadgroup float inv_rms_shared;
    float sumsq = 0.0f;
    if (simd_gid == 0u) {
        // NOTE: rms prologue alone under contraction off, like its row-wise mirror
        // (`rms_norm_simd*_rows_f32`): `sumsq` and `sumsq / dim + eps` return the
        // same bits there. The quantized loop keeps its implicit contraction.
        #pragma METAL fp contract(off)
        const device float* norm_x = lhs + tile.x * in_dim + simd_lid * values_per_thread;
        for (uint k = 0u; k < in_dim; k += values_per_block) {
            for (uint i = 0u; i < values_per_thread; ++i) {
                const float value = norm_x[i];
                sumsq = fma(value, value, sumsq);
            }
            norm_x += values_per_block;
        }
        const float reduced_sumsq = simd_sum(sumsq);
        if (simd_lid == 0u) {
            inv_rms_shared = rsqrt((reduced_sumsq / float(in_dim)) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = inv_rms_shared;

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;
    const device float* gamma = rms_weight + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset] * inv_rms * gamma[x_offset];
            xt[base + 1u] = x[x_offset + 1u] * inv_rms * gamma[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u] * inv_rms * gamma[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u] * inv_rms * gamma[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                float accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint packed_word = row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 32u;
                    const float scale = scale_base[row * groups + group];
                    const float bias = bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                        accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                        accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                        accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                        accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
                }
                result[row] += accum;
            }
        }

        ws += words_per_block;
        scale_base += values_per_block / 128u;
        bias_base += values_per_block / 128u;
        x += values_per_block;
        gamma += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qkv_split_rms_qmv_fast_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rms_weight [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const bfloat* scales [[buffer(3)]],
    device const bfloat* biases [[buffer(4)]],
    device float* out [[buffer(5)]],
    device float* q_out [[buffer(6)]],
    device float* gate_out [[buffer(7)]],
    constant uint4& dims [[buffer(8)]],
    constant uint2& q_dims [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact): contraction off, like
    // the qmv and the `rms_norm_simd_rows_f32` mirror of row-wise verification.
    #pragma METAL fp contract(off)
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint q_heads = q_dims.x;
    const uint head_dim = q_dims.y;
    const uint q_gate_dim = q_heads * head_dim * 2u;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    // All simdgroups take part in the barrier, even without a valid row.
    // Weight reads and writes are masked by out_dim.

    threadgroup float inv_rms_shared;
    float sumsq = 0.0f;
    if (simd_gid == 0u) {
        const device float* norm_x = lhs + tile.x * in_dim + simd_lid * values_per_thread;
        for (uint k = 0u; k < in_dim; k += block_size) {
            for (uint i = 0u; i < values_per_thread; ++i) {
                const float value = norm_x[i];
                sumsq = fma(value, value, sumsq);
            }
            norm_x += block_size;
        }
        const float reduced_sumsq = simd_sum(sumsq);
        if (simd_lid == 0u) {
            inv_rms_shared = rsqrt((reduced_sumsq / float(in_dim)) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = inv_rms_shared;

    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* ws = ((const device uchar*)packed) +
        row_base * row_bytes + simd_lid * 8u;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_thread;
    const device float* gamma = rms_weight + simd_lid * values_per_thread;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        float xt[16];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_thread; i += 4u) {
            const float x0 = x[i] * inv_rms * gamma[i];
            const float x1 = x[i + 1u] * inv_rms * gamma[i + 1u];
            const float x2 = x[i + 2u] * inv_rms * gamma[i + 2u];
            const float x3 = x[i + 3u] * inv_rms * gamma[i + 3u];
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1u] = x1 * 0.0625f;
            xt[i + 2u] = x2 * 0.00390625f;
            xt[i + 3u] = x3 * 0.000244140625f;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
                const float scale = scale_base[row * groups];
                const float bias = bias_base[row * groups];
                float accum = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const ushort word = w16[i];
                    accum = fma(xt[4u * i], float(word & 0x000fu), accum);
                    accum = fma(xt[4u * i + 1u], float(word & 0x00f0u), accum);
                    accum = fma(xt[4u * i + 2u], float(word & 0x0f00u), accum);
                    accum = fma(xt[4u * i + 3u], float(word & 0xf000u), accum);
                }
                result[row] = fma(scale, accum, fma(sum, bias, result[row]));
            }
        }
        ws += block_size / 2u;
        scale_base += 32u / scale_step_per_thread;
        bias_base += 32u / scale_step_per_thread;
        x += block_size;
        gamma += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const uint out_row = row_base + row;
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && out_row < out_dim) {
            if (out_row < q_gate_dim) {
                const uint pair = out_row / (2u * head_dim);
                const uint col = out_row - pair * 2u * head_dim;
                if (col < head_dim) {
                    q_out[pair * head_dim + col] = reduced;
                } else {
                    gate_out[pair * head_dim + (col - head_dim)] = reduced;
                }
            } else {
                out[tile.x * out_dim + out_row] = reduced;
            }
        }
    }
}

kernel void affine_qkv_split_rms_qmv_fast_u3_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rms_weight [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const bfloat* scales [[buffer(3)]],
    device const bfloat* biases [[buffer(4)]],
    device float* out [[buffer(5)]],
    device float* q_out [[buffer(6)]],
    device float* gate_out [[buffer(7)]],
    constant uint4& dims [[buffer(8)]],
    constant uint2& q_dims [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint q_heads = q_dims.x;
    const uint head_dim = q_dims.y;
    const uint q_gate_dim = q_heads * head_dim * 2u;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 8u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    // All simdgroups take part in the barrier, even without a valid row.
    // Weight reads and writes are masked by out_dim.

    threadgroup float inv_rms_shared;
    float sumsq = 0.0f;
    if (simd_gid == 0u) {
        // NOTE: rms prologue alone under contraction off, like its row-wise mirror
        // (`rms_norm_simd*_rows_f32`): `sumsq` and `sumsq / dim + eps` return the
        // same bits there. The quantized loop keeps its implicit contraction.
        #pragma METAL fp contract(off)
        const device float* norm_x = lhs + tile.x * in_dim + simd_lid * values_per_thread;
        for (uint k = 0u; k < in_dim; k += block_size) {
            for (uint i = 0u; i < values_per_thread; ++i) {
                const float value = norm_x[i];
                sumsq = fma(value, value, sumsq);
            }
            norm_x += block_size;
        }
        const float reduced_sumsq = simd_sum(sumsq);
        if (simd_lid == 0u) {
            inv_rms_shared = rsqrt((reduced_sumsq / float(in_dim)) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = inv_rms_shared;

    const uint scale_step_per_thread = 8u;
    const device uint* ws = packed + row_base * packed_cols;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_thread;
    const device float* gamma = rms_weight + simd_lid * values_per_thread;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        float xt[8];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_thread; ++i) {
            const float value = x[i] * inv_rms * gamma[i];
            xt[i] = value;
            sum += value;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                const uint pack24 = load_u3x8_pack24(row_words, simd_lid);
                const float scale = scale_base[row * groups];
                const float bias = bias_base[row * groups];
                float accum = 0.0f;
                accum += xt[0] * float((pack24 >> 0u) & 0x07u);
                accum += xt[1] * float((pack24 >> 3u) & 0x07u);
                accum += xt[2] * float((pack24 >> 6u) & 0x07u);
                accum += xt[3] * float((pack24 >> 9u) & 0x07u);
                accum += xt[4] * float((pack24 >> 12u) & 0x07u);
                accum += xt[5] * float((pack24 >> 15u) & 0x07u);
                accum += xt[6] * float((pack24 >> 18u) & 0x07u);
                accum += xt[7] * float((pack24 >> 21u) & 0x07u);
                result[row] += scale * accum + sum * bias;
            }
        }
        ws += 24u;
        scale_base += 4u;
        bias_base += 4u;
        x += block_size;
        gamma += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const uint out_row = row_base + row;
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && out_row < out_dim) {
            if (out_row < q_gate_dim) {
                const uint pair = out_row / (2u * head_dim);
                const uint col = out_row - pair * 2u * head_dim;
                if (col < head_dim) {
                    q_out[pair * head_dim + col] = reduced;
                } else {
                    gate_out[pair * head_dim + (col - head_dim)] = reduced;
                }
            } else {
                out[tile.x * out_dim + out_row] = reduced;
            }
        }
    }
}

kernel void affine_qkv_split_rms_qmv_fast_u8_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rms_weight [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const bfloat* scales [[buffer(3)]],
    device const bfloat* biases [[buffer(4)]],
    device float* out [[buffer(5)]],
    device float* q_out [[buffer(6)]],
    device float* gate_out [[buffer(7)]],
    constant uint4& dims [[buffer(8)]],
    constant uint2& q_dims [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint q_heads = q_dims.x;
    const uint head_dim = q_dims.y;
    const uint q_gate_dim = q_heads * head_dim * 2u;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    threadgroup float inv_rms_shared;
    float sumsq = 0.0f;
    if (simd_gid == 0u) {
        // NOTE: rms prologue alone under contraction off, like its row-wise mirror
        // (`rms_norm_simd*_rows_f32`): `sumsq` and `sumsq / dim + eps` return the
        // same bits there. The quantized loop keeps its implicit contraction.
        #pragma METAL fp contract(off)
        const device float* norm_x = lhs + tile.x * in_dim + simd_lid * values_per_thread;
        for (uint k = 0u; k < in_dim; k += values_per_block) {
            for (uint i = 0u; i < values_per_thread; ++i) {
                const float value = norm_x[i];
                sumsq = fma(value, value, sumsq);
            }
            norm_x += values_per_block;
        }
        const float reduced_sumsq = simd_sum(sumsq);
        if (simd_lid == 0u) {
            inv_rms_shared = rsqrt((reduced_sumsq / float(in_dim)) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = inv_rms_shared;

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;
    const device float* gamma = rms_weight + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset] * inv_rms * gamma[x_offset];
            xt[base + 1u] = x[x_offset + 1u] * inv_rms * gamma[x_offset + 1u];
            xt[base + 2u] = x[x_offset + 2u] * inv_rms * gamma[x_offset + 2u];
            xt[base + 3u] = x[x_offset + 3u] * inv_rms * gamma[x_offset + 3u];
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const uint out_row = row_base + row;
            if (out_row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                float accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint packed_word = row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 16u;
                    const float scale = scale_base[row * groups + group];
                    const float bias = bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
                }
                result[row] += accum;
            }
        }

        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x += values_per_block;
        gamma += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const uint out_row = row_base + row;
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && out_row < out_dim) {
            if (out_row < q_gate_dim) {
                const uint pair = out_row / (2u * head_dim);
                const uint col = out_row - pair * 2u * head_dim;
                if (col < head_dim) {
                    q_out[pair * head_dim + col] = reduced;
                } else {
                    gate_out[pair * head_dim + (col - head_dim)] = reduced;
                }
            } else {
                out[tile.x * out_dim + out_row] = reduced;
            }
        }
    }
}

kernel void affine_qmv_gated_input_fast_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const bfloat* scales [[buffer(3)]],
    device const bfloat* biases [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact): contraction off, like
    // the qmv and the `rms_norm_simd_rows_f32` mirror of row-wise verification.
    #pragma METAL fp contract(off)
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;
    if (row_base >= out_dim) {
        return;
    }

    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* ws = ((const device uchar*)packed) +
        row_base * row_bytes + simd_lid * 8u;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_thread;
    const device float* g = gate + tile.x * in_dim + simd_lid * values_per_thread;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += block_size) {
        float xt[16];
        float sum = 0.0f;
        for (uint i = 0u; i < values_per_thread; i += 4u) {
            const float x0 = x[i] * (1.0f / (1.0f + exp(-g[i])));
            const float x1 = x[i + 1u] * (1.0f / (1.0f + exp(-g[i + 1u])));
            const float x2 = x[i + 2u] * (1.0f / (1.0f + exp(-g[i + 2u])));
            const float x3 = x[i + 3u] * (1.0f / (1.0f + exp(-g[i + 3u])));
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1u] = x1 * 0.0625f;
            xt[i + 2u] = x2 * 0.00390625f;
            xt[i + 3u] = x3 * 0.000244140625f;
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            if (row_base + row < out_dim) {
                const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
                const float scale = scale_base[row * groups];
                const float bias = bias_base[row * groups];
                float accum = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const ushort word = w16[i];
                    accum = fma(xt[4u * i], float(word & 0x000fu), accum);
                    accum = fma(xt[4u * i + 1u], float(word & 0x00f0u), accum);
                    accum = fma(xt[4u * i + 2u], float(word & 0x0f00u), accum);
                    accum = fma(xt[4u * i + 3u], float(word & 0xf000u), accum);
                }
                result[row] = fma(scale, accum, fma(sum, bias, result[row]));
            }
        }
        ws += block_size / 2u;
        scale_base += 32u / scale_step_per_thread;
        bias_base += 32u / scale_step_per_thread;
        x += block_size;
        g += block_size;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && row_base + row < out_dim) {
            out[tile.x * out_dim + row_base + row] = reduced;
        }
    }
}

kernel void affine_qmv_gated_input_fast_u8_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const bfloat* scales [[buffer(3)]],
    device const bfloat* biases [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint simdgroups = 2u;
    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;
    const uint row_base = tile.y * (simdgroups * results_per_simdgroup) +
        simd_gid * results_per_simdgroup;

    const device uint* ws = packed + row_base * packed_cols + simd_lid;
    const device bfloat* scale_base = scales + row_base * groups;
    const device bfloat* bias_base = biases + row_base * groups;
    const device float* x = lhs + tile.x * in_dim + simd_lid * values_per_word;
    const device float* g = gate + tile.x * in_dim + simd_lid * values_per_word;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += values_per_block) {
        float xt[16];
        for (uint word = 0u; word < words_per_thread; ++word) {
            const uint base = word * values_per_word;
            const uint x_offset = word * 32u * values_per_word;
            xt[base] = x[x_offset] * (1.0f / (1.0f + exp(-g[x_offset])));
            xt[base + 1u] = x[x_offset + 1u] * (1.0f / (1.0f + exp(-g[x_offset + 1u])));
            xt[base + 2u] = x[x_offset + 2u] * (1.0f / (1.0f + exp(-g[x_offset + 2u])));
            xt[base + 3u] = x[x_offset + 3u] * (1.0f / (1.0f + exp(-g[x_offset + 3u])));
        }

        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const uint out_row = row_base + row;
            if (out_row < out_dim) {
                const device uint* row_words = ws + row * packed_cols;
                float accum = 0.0f;
                for (uint word = 0u; word < words_per_thread; ++word) {
                    const uint packed_word = row_words[word * 32u];
                    const uint group = (simd_lid + word * 32u) / 16u;
                    const float scale = scale_base[row * groups + group];
                    const float bias = bias_base[row * groups + group];
                    const uint base = word * values_per_word;
                    accum += xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 1u] * ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 2u] * ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                    accum += xt[base + 3u] * ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
                }
                result[row] += accum;
            }
        }
        ws += words_per_block;
        scale_base += values_per_block / 64u;
        bias_base += values_per_block / 64u;
        x += values_per_block;
        g += values_per_block;
    }

    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const uint out_row = row_base + row;
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u && out_row < out_dim) {
            out[tile.x * out_dim + out_row] = reduced;
        }
    }
}

kernel void affine_argmax_qmv_fast_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* partial_values [[buffer(4)]],
    device uint* partial_indices [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: contract of the u4 gs64 qmv (O1 rows_exact, f32 CPU oracle): explicit
    // fma() products, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // off; solo and row-wise verification return the same bits.
    #pragma METAL fp contract(off)
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    // All simdgroups take part in the barrier, even without a valid row.
    // Weight reads and writes are masked by out_dim.

    const uint row_bytes = packed_cols * 4u;
    const uint scale_step_per_thread = 4u;
    const device uchar* ws = ((const device uchar*)packed) + row_base * row_bytes + simd_lid * 8u;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / scale_step_per_thread;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / scale_step_per_thread;
    const device float* x = lhs + tile.x * in_dim + simd_lid * 16u;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < in_dim; k += 512u) {
        float xt[16];
        float sum = 0.0f;
        for (uint i = 0u; i < 16u; i += 4u) {
            const float x0 = x[i];
            const float x1 = x[i + 1u];
            const float x2 = x[i + 2u];
            const float x3 = x[i + 3u];
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1u] = x1 * 0.0625f;
            xt[i + 2u] = x2 * 0.00390625f;
            xt[i + 3u] = x3 * 0.000244140625f;
        }

        for (uint row = 0u; row < 4u; ++row) {
            if (row_base + row < out_dim) {
                const device ushort* w16 = (const device ushort*)(ws + row * row_bytes);
                const float scale = scale_base[row * groups];
                const float bias = bias_base[row * groups];
                float accum = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const uint word = uint(w16[i]);
                    accum = fma(xt[4u * i], float(word & 0x000fu), accum);
                    accum = fma(xt[4u * i + 1u], float(word & 0x00f0u), accum);
                    accum = fma(xt[4u * i + 2u], float(word & 0x0f00u), accum);
                    accum = fma(xt[4u * i + 3u], float(word & 0xf000u), accum);
                }
                result[row] = fma(scale, accum, fma(sum, bias, result[row]));
            }
        }

        ws += 256u;
        scale_base += 8u;
        bias_base += 8u;
        x += 512u;
    }

    threadgroup float group_values[8];
    threadgroup uint group_indices[8];
    for (uint row = 0u; row < 4u; ++row) {
        const uint index = simd_gid * 4u + row;
        const uint out_row = row_base + row;
        const float reduced = simd_sum(result[row]);
        if (simd_lid == 0u) {
            group_values[index] = (out_row < out_dim) ? reduced : -INFINITY;
            group_indices[index] = out_row;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u && simd_lid == 0u) {
        float best_value = group_values[0];
        uint best_index = group_indices[0];
        for (uint idx = 1u; idx < 8u; ++idx) {
            const float value = group_values[idx];
            const uint index = group_indices[idx];
            if (value > best_value || (value == best_value && index < best_index)) {
                best_value = value;
                best_index = index;
            }
        }
        partial_values[tile.y] = best_value;
        partial_indices[tile.y] = best_index;
    }
}

kernel void weighted_sum_topk_f32(
    device const float* src [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    if (gid >= out_dim) {
        return;
    }
    float acc = 0.0f;
    for (uint slot = 0; slot < topk; ++slot) {
        acc += src[(slot * out_dim) + gid] * scores[slot];
    }
    out[gid] = acc;
}

// Card 43 C: the volatile f32 retains the former device-store rounding
// boundary. The slot loop and the sigmoid expression match both old kernels;
// contraction within either expression retains the library's existing policy.
kernel void qwen4_dec_combine_f32(
    device const float* src [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device const float* shared [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint2& dims [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    if (gid >= out_dim) {
        return;
    }
    float acc = 0.0f;
    for (uint slot = 0; slot < topk; ++slot) {
        acc += src[(slot * out_dim) + gid] * scores[slot];
    }
    volatile float routed = acc;
    const float scale = 1.0f / (1.0f + fast::exp(-gate[0]));
    out[gid] = routed + shared[gid] * scale;
}

kernel void scale_topk_scores_f32(
    device const uint* indices [[buffer(0)]],
    device float* scores [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        scores[gid] *= scales[indices[gid]];
    }
}

kernel void weighted_sum_grouped_topk_f32(
    device const float* src [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint rows = dims.x;
    const uint topk_per_row = dims.y;
    const uint out_dim = dims.z;
    const uint total = rows * out_dim;
    if (gid >= total) {
        return;
    }
    const uint row = gid / out_dim;
    const uint col = gid - row * out_dim;
    const uint slot_base = row * topk_per_row;
    float acc = 0.0f;
    for (uint slot = 0; slot < topk_per_row; ++slot) {
        const uint source_slot = slot_base + slot;
        acc += src[(source_slot * out_dim) + col] * scores[source_slot];
    }
    out[gid] = acc;
}

kernel void weighted_sum_add_grouped_topk_f32(
    device const float* src [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device const float* residual [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    device const float* shared [[buffer(5)]],
    device const float* shared_gate [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint rows = dims.x;
    const uint topk_per_row = dims.y;
    const uint out_dim = dims.z;
    const uint total = rows * out_dim;
    if (gid >= total) {
        return;
    }
    const uint row = gid / out_dim;
    const uint col = gid - row * out_dim;
    const uint slot_base = row * topk_per_row;
    float acc = residual[gid];
    for (uint slot = 0; slot < topk_per_row; ++slot) {
        const uint source_slot = slot_base + slot;
        acc += src[(source_slot * out_dim) + col] * scores[source_slot];
    }
    if (dims.w != 0u) {
        // Fused shared expert (row-wise verification): same expression
        // as `weighted_sum_add_shared_topk_f32`, row by row, for a
        // single dispatch instead of sum + `add_sigmoid_scaled_rows`.
        const float shared_scale = 1.0f / (1.0f + fast::exp(-shared_gate[row]));
        out[gid] = acc + shared[gid] * shared_scale;
        return;
    }
    out[gid] = acc;
}

kernel void weighted_sum_add_topk_f32(
    device const float* src [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device const float* residual [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    if (gid >= out_dim) {
        return;
    }
    float acc = residual[gid];
    for (uint slot = 0; slot < topk; ++slot) {
        acc += src[(slot * out_dim) + gid] * scores[slot];
    }
    out[gid] = acc;
}

kernel void weighted_sum_add_shared_topk_f32(
    device const float* src [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device const float* residual [[buffer(2)]],
    device const float* shared [[buffer(3)]],
    device const float* shared_gate [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint2& dims [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    if (gid >= out_dim) {
        return;
    }
    float acc = residual[gid];
    for (uint slot = 0; slot < topk; ++slot) {
        acc += src[(slot * out_dim) + gid] * scores[slot];
    }
    const float shared_scale = 1.0f / (1.0f + fast::exp(-shared_gate[0]));
    out[gid] = acc + shared[gid] * shared_scale;
}

kernel void affine_gather_down_weighted_shared_fast_u8_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const uint* expert_indices [[buffer(4)]],
    device const float* scores [[buffer(5)]],
    device const float* residual [[buffer(6)]],
    device const float* shared [[buffer(7)]],
    device const float* shared_gate [[buffer(8)]],
    device float* out [[buffer(9)]],
    constant uint4& dims [[buffer(10)]],
    constant uint& groups [[buffer(11)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint tile [[threadgroup_position_in_grid]]
) {
    const uint topk = dims.x;
    const uint out_dim = dims.y;
    const uint in_dim = dims.z;
    const uint packed_cols = dims.w;
    const uint results_per_simdgroup = 4u;
    const uint row_base = tile * 8u + simd_gid * results_per_simdgroup;
    if (row_base >= out_dim) {
        return;
    }

    float acc[4];
    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const uint out_row = row_base + row;
        acc[row] = (out_row < out_dim) ? residual[out_row] : 0.0f;
    }

    const uint values_per_word = 4u;
    const uint words_per_thread = 4u;
    const uint values_per_thread = values_per_word * words_per_thread;
    const uint values_per_block = values_per_thread * 32u;
    const uint words_per_block = values_per_block / values_per_word;

    for (uint slot = 0u; slot < topk; ++slot) {
        const uint expert = expert_indices[slot];
        const device uint* ws =
            packed + ((expert * out_dim + row_base) * packed_cols) + simd_lid;
        const device bfloat* scale_base = scales + ((expert * out_dim + row_base) * groups);
        const device bfloat* bias_base = biases + ((expert * out_dim + row_base) * groups);
        const device float* x = lhs + slot * in_dim + simd_lid * values_per_word;

        float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0u; k < in_dim; k += values_per_block) {
            float xt[16];
            for (uint word = 0u; word < words_per_thread; ++word) {
                const uint base = word * values_per_word;
                const uint x_offset = word * 32u * values_per_word;
                xt[base] = x[x_offset];
                xt[base + 1u] = x[x_offset + 1u];
                xt[base + 2u] = x[x_offset + 2u];
                xt[base + 3u] = x[x_offset + 3u];
            }

            for (uint row = 0u; row < results_per_simdgroup; ++row) {
                if (row_base + row < out_dim) {
                    const device uint* row_words = ws + row * packed_cols;
                    float partial = 0.0f;
                    for (uint word = 0u; word < words_per_thread; ++word) {
                        const uint packed_word = row_words[word * 32u];
                        const uint group = (simd_lid + word * 32u) / 16u;
                        const float scale = scale_base[row * groups + group];
                        const float bias = bias_base[row * groups + group];
                        const uint base = word * values_per_word;
                        partial +=
                            xt[base] * ((float(packed_word & 0x000000ffu) * scale) + bias);
                        partial += xt[base + 1u] *
                            ((float((packed_word >> 8u) & 0x000000ffu) * scale) + bias);
                        partial += xt[base + 2u] *
                            ((float((packed_word >> 16u) & 0x000000ffu) * scale) + bias);
                        partial += xt[base + 3u] *
                            ((float((packed_word >> 24u) & 0x000000ffu) * scale) + bias);
                    }
                    result[row] += partial;
                }
            }

            ws += words_per_block;
            scale_base += values_per_block / 64u;
            bias_base += values_per_block / 64u;
            x += values_per_block;
        }

        const float score = scores[slot];
        for (uint row = 0u; row < results_per_simdgroup; ++row) {
            const float reduced = simd_sum(result[row]);
            if (simd_lid == 0u && row_base + row < out_dim) {
                acc[row] += reduced * score;
            }
        }
    }

    const float shared_scale = 1.0f / (1.0f + fast::exp(-shared_gate[0]));
    for (uint row = 0u; row < results_per_simdgroup; ++row) {
        const uint out_row = row_base + row;
        if (simd_lid == 0u && out_row < out_dim) {
            out[out_row] = acc[row] + shared[out_row] * shared_scale;
        }
    }
}

kernel void add_sigmoid_scaled_f32(
    device const float* src [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& len [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) {
        return;
    }
    const float scale = 1.0f / (1.0f + fast::exp(-gate[0]));
    dst[gid] += src[gid] * scale;
}

kernel void add_sigmoid_scaled_rows_f32(
    device const float* src [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint rows = dims.x;
    const uint row_dim = dims.y;
    const uint len = rows * row_dim;
    if (gid >= len || row_dim == 0u) {
        return;
    }
    const uint row = gid / row_dim;
    const float scale = 1.0f / (1.0f + fast::exp(-gate[row]));
    dst[gid] += src[gid] * scale;
}

kernel void copy_f32(
    device const float* src [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& len [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) {
        return;
    }
    out[gid] = src[gid];
}

// Copies `cols` columns of each row of a matrix at stride `src_stride`
// into a contiguous matrix: splits the blocks of an output of concatenated
// projections (K|V of the MTP seed).
kernel void copy_cols_f32(
    device const float* src [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& cols [[buffer(2)]],
    constant uint& src_stride [[buffer(3)]],
    constant uint& len [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) {
        return;
    }
    out[gid] = src[(gid / cols) * src_stride + gid % cols];
}

kernel void copy_u16(
    device const ushort* src [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant uint& len [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) {
        return;
    }
    out[gid] = src[gid];
}

// Multi-row rms_norm reproducing BIT FOR BIT the rms prologue of the fused
// kernels (`affine_qmv_rms_fast`, `affine_qkv_split_rms_qmv_fast`): same
// partition (1 simdgroup, 16 consecutive values per thread, blocks of 512),
// same sequential per-thread accumulation order, same `simd_sum`, same
// normalization expression `x * inv_rms * gamma`. Allows unfusing
// rms+qmv into rms_simd → qmm2 without changing a bit (light-batch duo path).
// Preconditions: `dim % 512 == 0` (same gates as the fused kernels),
// threadgroup of 32 threads, 1 threadgroup per row.
kernel void rms_norm_simd_rows_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    // NOTE: row-wise mirror of the fused rms prologues, under the same contraction
    // off as they are: `sumsq` and `sumsq / dim + eps` are the only candidates for
    // contraction (the product `x * inv_rms * gamma` has no addition).
    #pragma METAL fp contract(off)
    const uint values_per_thread = 16u;
    const uint block_size = values_per_thread * 32u;
    const uint offset = row * dim;

    const device float* norm_x = input + offset + simd_lid * values_per_thread;
    float sumsq = 0.0f;
    for (uint k = 0u; k < dim; k += block_size) {
        for (uint i = 0u; i < values_per_thread; ++i) {
            const float value = norm_x[i];
            sumsq = fma(value, value, sumsq);
        }
        norm_x += block_size;
    }
    const float reduced_sumsq = simd_sum(sumsq);
    const float inv_rms = rsqrt((reduced_sumsq / float(dim)) + eps);

    const device float* x = input + offset + simd_lid * values_per_thread;
    const device float* gamma = weight + simd_lid * values_per_thread;
    device float* o = out + offset + simd_lid * values_per_thread;
    for (uint k = 0u; k < dim; k += block_size) {
        for (uint i = 0u; i < values_per_thread; ++i) {
            o[i] = x[i] * inv_rms * gamma[i];
        }
        x += block_size;
        gamma += block_size;
        o += block_size;
    }
}

kernel void rms_norm_simd_u3_rows_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    // NOTE: row-wise mirror of the fused rms prologues, under the same contraction
    // off as they are: `sumsq` and `sumsq / dim + eps` are the only candidates for
    // contraction (the product `x * inv_rms * gamma` has no addition).
    #pragma METAL fp contract(off)
    const uint values_per_thread = 8u;
    const uint block_size = values_per_thread * 32u;
    const uint offset = row * dim;

    const device float* norm_x = input + offset + simd_lid * values_per_thread;
    float sumsq = 0.0f;
    for (uint k = 0u; k < dim; k += block_size) {
        for (uint i = 0u; i < values_per_thread; ++i) {
            const float value = norm_x[i];
            sumsq = fma(value, value, sumsq);
        }
        norm_x += block_size;
    }
    const float reduced_sumsq = simd_sum(sumsq);
    const float inv_rms = rsqrt((reduced_sumsq / float(dim)) + eps);

    const device float* x = input + offset + simd_lid * values_per_thread;
    const device float* gamma = weight + simd_lid * values_per_thread;
    device float* o = out + offset + simd_lid * values_per_thread;
    for (uint k = 0u; k < dim; k += block_size) {
        for (uint i = 0u; i < values_per_thread; ++i) {
            o[i] = x[i] * inv_rms * gamma[i];
        }
        x += block_size;
        gamma += block_size;
        o += block_size;
    }
}

// `out_stride` (= `dim` in general) lets two calls fill the two
// halves of a row-wise concatenation (MTP seed) without a copy.
kernel void rms_norm_rows_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& out_stride [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[256];
    float sumsq = 0.0f;
    const uint offset = row * dim;
    for (uint col = tid; col < dim; col += 256u) {
        const float value = input[offset + col];
        sumsq += value * value;
    }
    partial[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_rms = rsqrt((partial[0] / float(dim)) + eps);
    const uint out_offset = row * out_stride;
    for (uint col = tid; col < dim; col += 256u) {
        out[out_offset + col] = input[offset + col] * inv_rms * weight[col];
    }
}

kernel void add_rms_norm_rows_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float* summed [[buffer(3)]],
    device float* normed [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[256];
    float sumsq = 0.0f;
    const uint offset = row * dim;
    for (uint col = tid; col < dim; col += 256u) {
        const float value = left[offset + col] + right[offset + col];
        summed[offset + col] = value;
        sumsq += value * value;
    }
    partial[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_rms = rsqrt((partial[0] / float(dim)) + eps);
    for (uint col = tid; col < dim; col += 256u) {
        normed[offset + col] = summed[offset + col] * inv_rms * weight[col];
    }
}

// Whisper LayerNorm (mean + variance + weight + bias), one row per
// threadgroup. Reproduces `norm.rs::layer_norm` (two reductions: mean then
// variance; `1/sqrt(var+eps)`, NOT rsqrt, to match the CPU). The only possible
// gap vs CPU = the reduction order (tree vs sequential) ≈ 1e-7.
kernel void layer_norm_rows_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[256];
    const uint offset = row * dim;

    float sum = 0.0f;
    for (uint col = tid; col < dim; col += 256u) {
        sum += input[offset + col];
    }
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mean = partial[0] / float(dim);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sumsq = 0.0f;
    for (uint col = tid; col < dim; col += 256u) {
        const float d = input[offset + col] - mean;
        sumsq += d * d;
    }
    partial[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_std = 1.0f / sqrt(partial[0] / float(dim) + eps);

    for (uint col = tid; col < dim; col += 256u) {
        out[offset + col] = (input[offset + col] - mean) * inv_std * weight[col] + bias[col];
    }
}

kernel void layer_norm_rows_f32_bf16out(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[256];
    const uint offset = row * dim;

    float sum = 0.0f;
    for (uint col = tid; col < dim; col += 256u) {
        sum += input[offset + col];
    }
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mean = partial[0] / float(dim);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sumsq = 0.0f;
    for (uint col = tid; col < dim; col += 256u) {
        const float d = input[offset + col] - mean;
        sumsq += d * d;
    }
    partial[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_std = 1.0f / sqrt(partial[0] / float(dim) + eps);

    for (uint col = tid; col < dim; col += 256u) {
        const uint index = offset + col;
        const float value = (input[index] - mean) * inv_std * weight[col] + bias[col];
        out[index] = value;
        out_bf16[index] = bfloat(value);
    }
}

// Residual + LayerNorm fusion: `summed = left + right` (new h) then
// `normed = LayerNorm(summed)`. Avoids a round trip in the resident path.
kernel void add_layer_norm_rows_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* summed [[buffer(4)]],
    device float* normed [[buffer(5)]],
    constant uint& dim [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[256];
    const uint offset = row * dim;

    float sum = 0.0f;
    for (uint col = tid; col < dim; col += 256u) {
        const float value = left[offset + col] + right[offset + col];
        summed[offset + col] = value;
        sum += value;
    }
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mean = partial[0] / float(dim);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sumsq = 0.0f;
    for (uint col = tid; col < dim; col += 256u) {
        const float d = summed[offset + col] - mean;
        sumsq += d * d;
    }
    partial[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_std = 1.0f / sqrt(partial[0] / float(dim) + eps);

    for (uint col = tid; col < dim; col += 256u) {
        normed[offset + col] = (summed[offset + col] - mean) * inv_std * weight[col] + bias[col];
    }
}

kernel void add_layer_norm_rows_f32_bf16out(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* summed [[buffer(4)]],
    device float* normed [[buffer(5)]],
    device bfloat* normed_bf16 [[buffer(6)]],
    constant uint& dim [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    threadgroup float partial[256];
    const uint offset = row * dim;

    float sum = 0.0f;
    for (uint col = tid; col < dim; col += 256u) {
        const float value = left[offset + col] + right[offset + col];
        summed[offset + col] = value;
        sum += value;
    }
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mean = partial[0] / float(dim);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sumsq = 0.0f;
    for (uint col = tid; col < dim; col += 256u) {
        const float d = summed[offset + col] - mean;
        sumsq += d * d;
    }
    partial[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_std = 1.0f / sqrt(partial[0] / float(dim) + eps);

    for (uint col = tid; col < dim; col += 256u) {
        const uint index = offset + col;
        const float value = (summed[index] - mean) * inv_std * weight[col] + bias[col];
        normed[index] = value;
        normed_bf16[index] = bfloat(value);
    }
}

// Exact Whisper/HF GELU: `0.5·x·(1+erf(x/√2))`, erf approximated by the SAME
// Abramowitz-Stegun 7.1.26 polynomial as `activation.rs::gelu_scalar` (element by
// element ⇒ no reduction; only Metal vs Rust `exp`/`sqrt` may differ
// in the last ULP).
kernel void gelu_f32(
    device const float* input [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& len [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) {
        return;
    }
    const float x = input[gid];
    const float a = x * 0.7071067811865476f;
    const float s = a < 0.0f ? -1.0f : 1.0f;
    const float ax = fabs(a);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly =
        ((((1.0614054f * t - 1.4531521f) * t + 1.4214138f) * t - 0.28449672f) * t + 0.2548296f) * t;
    const float erf = s * (1.0f - poly * exp(-ax * ax));
    out[gid] = 0.5f * x * (1.0f + erf);
}

kernel void gelu_f32_bf16out(
    device const float* input [[buffer(0)]],
    device float* out [[buffer(1)]],
    device bfloat* out_bf16 [[buffer(2)]],
    constant uint& len [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) {
        return;
    }
    const float x = input[gid];
    const float a = x * 0.7071067811865476f;
    const float s = a < 0.0f ? -1.0f : 1.0f;
    const float ax = fabs(a);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly =
        ((((1.0614054f * t - 1.4531521f) * t + 1.4214138f) * t - 0.28449672f) * t + 0.2548296f) * t;
    const float erf = s * (1.0f - poly * exp(-ax * ax));
    const float value = 0.5f * x * (1.0f + erf);
    out[gid] = value;
    out_bf16[gid] = bfloat(value);
}

// Adds the bias row by row (epilogue of the Whisper projections), in place.
kernel void add_row_bias_f32(
    device float* data [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = dims.x * dims.y;
    if (gid >= total) {
        return;
    }
    data[gid] += bias[gid % dims.y];
}

// Whisper conv1d im2col: unfolds `input [frames, in_ch]` (frames-major) into
// `output [out_frames, in_ch·kernel]` (column = in_ch·kernel + k, aligned with the
// weight layout `[out, in_ch, k]`), zero padding. The tiled GEMM that follows
// then computes the conv1d exactly. `t_in = t_out·stride + k − padding`.
kernel void im2col_f32(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint4& dims [[buffer(2)]],
    constant uint2& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint out_frames = dims.x;
    const uint in_ch = dims.y;
    const uint kernel_size = dims.z;
    const uint frames = dims.w;
    const uint stride = params.x;
    const uint padding = params.y;
    const uint cols = in_ch * kernel_size;
    if (gid >= out_frames * cols) {
        return;
    }
    const uint t_out = gid / cols;
    const uint col = gid - t_out * cols;
    const uint ich = col / kernel_size;
    const uint k = col - ich * kernel_size;
    const int t_in = int(t_out * stride + k) - int(padding);
    float value = 0.0f;
    if (t_in >= 0 && t_in < int(frames)) {
        value = input[uint(t_in) * in_ch + ich];
    }
    output[gid] = value;
}

// Whisper single-query attention (decode): the query `q [dim]` attends the whole
// KV `[len, dim]` (cached self OR static cross), one head per threadgroup.
// Reproduces `whisper/decoder.rs::single_query_attention` as closely as possible: sequential
// per-key dot (= CPU), EXACT max (order-independent), context summed
// per key sequentially with `/denom` per term (= CPU). Only `denom` (tree
// reduction) and `exp` (Metal ULP) differ ≈ 1e-7.
kernel void whisper_attn_decode_f32(
    device const float* q [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    const uint heads = dims.x;
    const uint head_dim = dims.y;
    const uint len = dims.z;
    if (head >= heads || len == 0u || len > 2048u) {
        return;
    }
    const uint dim = heads * head_dim;
    const uint head_base = head * head_dim;
    const float scale = 1.0f / sqrt(float(head_dim));

    threadgroup float sc[2048];
    threadgroup float partial[256];

    for (uint r = tid; r < len; r += 256u) {
        const uint k_base = r * dim + head_base;
        float dot = 0.0f;
        for (uint c = 0u; c < head_dim; ++c) {
            dot += q[head_base + c] * keys[k_base + c];
        }
        sc[r] = dot * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -INFINITY;
    for (uint r = tid; r < len; r += 256u) {
        local_max = max(local_max, sc[r]);
    }
    partial[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] = max(partial[tid], partial[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float max_score = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint r = tid; r < len; r += 256u) {
        const float e = exp(sc[r] - max_score);
        sc[r] = e;
        local_sum += e;
    }
    partial[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float denom = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = tid; c < head_dim; c += 256u) {
        float acc = 0.0f;
        for (uint r = 0u; r < len; ++r) {
            acc += (sc[r] / denom) * values[r * dim + head_base + c];
        }
        out[head_base + c] = acc;
    }
}

// Whisper single-query attention, vector/online softmax variant for the large
// cross decode of large-v3-turbo (`head_dim=64`). Adapted from the MLX
// `sdpa_vector` algorithm (MIT) to the reti layout `[len, heads*64]`.
kernel void whisper_attn_decode_vec64_f32(
    device const float* q [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 32u;
    constexpr uint D = 64u;
    constexpr uint EPT = 2u;

    const uint heads = dims.x;
    const uint len = dims.z;
    if (head >= heads || len == 0u || len > 2048u) {
        return;
    }
    const uint dim = heads * D;
    const uint head_base = head * D;
    const uint lane_col = simd_lid * EPT;
    const float scale = 0.125f; // 1/sqrt(64)

    threadgroup float outputs[BN * BN];
    threadgroup float max_scores[BN];
    threadgroup float sum_exp_scores[BN];

    const float q0 = q[head_base + lane_col] * scale;
    const float q1 = q[head_base + lane_col + 1u] * scale;
    float o0 = 0.0f;
    float o1 = 0.0f;
    float max_score = -INFINITY;
    float sum_exp_score = 0.0f;

    for (uint row = simd_gid; row < len; row += BN) {
        const uint kv_base = row * dim + head_base + lane_col;
        float score = q0 * keys[kv_base] + q1 * keys[kv_base + 1u];
        score = simd_sum(score);

        const float new_max = max(max_score, score);
        const float old_factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * old_factor + exp_score;
        o0 = o0 * old_factor + exp_score * values[kv_base];
        o1 = o1 * old_factor + exp_score * values[kv_base + 1u];
    }

    if (simd_lid == 0u) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float source_max = max_scores[simd_lid];
    const float final_max = simd_max(source_max);
    const float source_factor = fast::exp(source_max - final_max);
    const float denom = simd_sum(sum_exp_scores[simd_lid] * source_factor);

    outputs[simd_lid * BN + simd_gid] = o0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float acc0 = simd_sum(outputs[simd_gid * BN + simd_lid] * source_factor);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    outputs[simd_lid * BN + simd_gid] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float acc1 = simd_sum(outputs[simd_gid * BN + simd_lid] * source_factor);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_lid == 0u) {
        const uint out_base = head_base + simd_gid * EPT;
        const float inv = denom == 0.0f ? 0.0f : 1.0f / denom;
        out[out_base] = acc0 * inv;
        out[out_base + 1u] = acc1 * inv;
    }
}

// In-place rotate-half RoPE on `[seq, heads * head_dim]`, without normalization
// (Nemotron diarization encoder). One thread per pair (i, i + head_dim/2):
// each thread reads then writes its two coordinates, so the in-place write is safe.
kernel void rope_heads_inplace_f32(
    device float* x [[buffer(0)]],
    constant uint3& dims [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint seq = dims.x;
    const uint heads = dims.y;
    const uint head_dim = dims.z;
    const uint half_dim = head_dim / 2u;
    const uint pair = gid.x;
    const uint head = gid.y;
    const uint pos = gid.z;
    if (pair >= half_dim || head >= heads || pos >= seq) {
        return;
    }
    const uint base = pos * heads * head_dim + head * head_dim;
    const float angle = float(pos) * inv_freq[pair];
    const float c = precise::cos(angle);
    const float s = precise::sin(angle);
    const float first = x[base + pair];
    const float second = x[base + pair + half_dim];
    x[base + pair] = first * c - second * s;
    x[base + pair + half_dim] = second * c + first * s;
}

kernel void rms_norm_rope_heads_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant float4& params [[buffer(4)]],
    device const float* inv_freq [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint seq = dims.x;
    const uint heads = dims.y;
    const uint head_dim = dims.z;
    const uint rope_dims = dims.w;
    const float eps = params.x;
    const uint head = tile.x;
    const uint pos = tile.y;
    if (head >= heads || pos >= seq) {
        return;
    }

    threadgroup float partial[256];
    const uint dim = heads * head_dim;
    const uint start = pos * dim + head * head_dim;
    float sumsq = 0.0f;
    for (uint col = tid; col < head_dim; col += 256u) {
        const float value = input[start + col];
        sumsq += value * value;
    }
    partial[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_rms = rsqrt((partial[0] / float(head_dim)) + eps);
    const uint pairs = rope_dims / 2u;
    // Gemma proportional separates the partners over the whole head;
    // partial Qwen keeps the rotating half-slice.
    const uint pair_offset = uint(params.z) / 2u;
    for (uint col = tid; col < head_dim; col += 256u) {
        float value = input[start + col] * inv_rms * weight[col];
        if (col < pairs || (col >= pair_offset && col < pair_offset + pairs)) {
            // Host frequencies share the f32 roundings of the CPU reference.
            const uint pair = (col < pair_offset) ? col : (col - pair_offset);
            // params.w: absolute position of the first row (chunked prefill).
            // pos + offset < 2^24 keeps the identity of f32 positions with decode.
            const float angle = (float(pos) + params.w) * inv_freq[pair];
            const float c = precise::cos(angle);
            const float s = precise::sin(angle);
            const float first = input[start + pair] * inv_rms * weight[pair];
            const float second = input[start + pair + pair_offset] * inv_rms * weight[pair + pair_offset];
            // Fast-math may contract first*c - second*s into an FMA;
            // this gap is accepted under the CPU gate of 1e-5.
            value = (col < pair_offset) ? (first * c - second * s) : (first * s + second * c);
        }
        out[start + col] = value;
    }
}

kernel void rms_norm_mrope_heads_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant float4& params [[buffer(4)]],
    device const float* inv_freq [[buffer(5)]],
    device const uint* positions [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint seq = dims.x;
    const uint heads = dims.y;
    const uint head_dim = dims.z;
    const uint rope_dims = dims.w;
    const float eps = params.x;
    const uint head = tile.x;
    const uint pos = tile.y;
    if (head >= heads || pos >= seq) {
        return;
    }

    threadgroup float partial[256];
    threadgroup float normalized[256];
    const uint dim = heads * head_dim;
    const uint start = pos * dim + head * head_dim;
    float sumsq = 0.0f;
    for (uint col = tid; col < head_dim; col += 256u) {
        const float value = input[start + col];
        sumsq += value * value;
    }
    partial[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_rms = rsqrt((partial[0] / float(head_dim)) + eps);
    const uint pairs = rope_dims / 2u;
    // Qwen host contract: 64 rotating dimensions, partners at +32.
    const uint pair_offset = uint(params.z) / 2u;
    // input and out may be the same buffer. Freeze both partners
    // before any write, including when they are in two SIMD-groups.
    normalized[tid] = input[start + tid] * inv_rms * weight[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col = tid; col < head_dim; col += 256u) {
        float value = normalized[col];
        if (col < pairs || (col >= pair_offset && col < pair_offset + pairs)) {
            // Host frequencies share the f32 roundings of the CPU reference.
            const uint pair = (col < pair_offset) ? col : (col - pair_offset);
            // The binding is already shifted to the first row of the chunk.
            const uint axis = (pair % 3u == 1u && pair < 33u) ? 1u :
                ((pair % 3u == 2u && pair < 30u) ? 2u : 0u);
            const float angle = float(positions[3u * pos + axis]) * inv_freq[pair];
            const float c = precise::cos(angle);
            const float s = precise::sin(angle);
            const float first = normalized[pair];
            const float second = normalized[pair + pair_offset];
            // Fast-math may contract first*c - second*s into an FMA;
            // this gap is accepted under the CPU gate of 1e-5.
            value = (col < pair_offset) ? (first * c - second * s) : (first * s + second * c);
        }
        out[start + col] = value;
    }
}

kernel void rms_norm_heads_no_scale_f32(
    device const float* input [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint3& dims [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint seq = dims.x;
    const uint heads = dims.y;
    const uint head_dim = dims.z;
    const uint head = tile.x;
    const uint pos = tile.y;
    if (head >= heads || pos >= seq) {
        return;
    }

    threadgroup float partial[256];
    const uint dim = heads * head_dim;
    const uint start = pos * dim + head * head_dim;
    float sumsq = 0.0f;
    for (uint col = tid; col < head_dim; col += 256u) {
        const float value = input[start + col];
        sumsq += value * value;
    }
    partial[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_rms = rsqrt((partial[0] / float(head_dim)) + eps);
    for (uint col = tid; col < head_dim; col += 256u) {
        out[start + col] = input[start + col] * inv_rms;
    }
}

kernel void causal_attention_prefill_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant float2& scale_params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint seq = dims.x;
    const uint q_heads = dims.y;
    const uint kv_heads = dims.z;
    const uint head_dim = dims.w;
    const uint q_head = tile.x;
    const uint pos = tile.y;
    if (q_head >= q_heads || pos >= seq || seq > 256u) {
        return;
    }

    threadgroup float partial[256];
    threadgroup float scores[256];
    const uint kv_group = q_heads / kv_heads;
    const uint kv_head = q_head / kv_group;
    const uint q_dim = q_heads * head_dim;
    const uint kv_dim = kv_heads * head_dim;
    const uint q_start = pos * q_dim + q_head * head_dim;
    const uint kv_head_start = kv_head * head_dim;
    const float scale = scale_params.y > 0.0f ? scale_params.x : rsqrt(float(head_dim));

    for (uint row = 0u; row <= pos; ++row) {
        float dot = 0.0f;
        const uint k_start = row * kv_dim + kv_head_start;
        for (uint col = tid; col < head_dim; col += 256u) {
            dot += q[q_start + col] * k[k_start + col];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            scores[row] = partial[0] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float max_score = scores[0];
        for (uint row = 1u; row <= pos; ++row) {
            max_score = max(max_score, scores[row]);
        }
        float sum = 0.0f;
        for (uint row = 0u; row <= pos; ++row) {
            const float value = exp(scores[row] - max_score);
            scores[row] = value;
            sum += value;
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (uint row = 0u; row <= pos; ++row) {
            scores[row] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_start = pos * q_dim + q_head * head_dim;
    for (uint col = tid; col < head_dim; col += 256u) {
        float acc = 0.0f;
        for (uint row = 0u; row <= pos; ++row) {
            const uint v_start = row * kv_dim + kv_head_start;
            acc += scores[row] * v[v_start + col];
        }
        out[out_start + col] = acc;
    }
}

// "Medium" variant of the causal prefill: same arithmetic as the short kernel
// but scores[2048] in threadgroup memory. It covers the usual prompts without
// the three recompute passes of the long kernel, while keeping the exact order:
// dot reduced as a tree, sequential max/sum 0..=pos, normalization before V.
kernel void causal_attention_prefill_mid_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant float2& scale_params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint seq = dims.x;
    const uint q_heads = dims.y;
    const uint kv_heads = dims.z;
    const uint head_dim = dims.w;
    const uint q_head = tile.x;
    const uint pos = tile.y;
    if (q_head >= q_heads || pos >= seq || seq > 2048u) {
        return;
    }

    threadgroup float partial[256];
    threadgroup float scores[2048];
    const uint kv_group = q_heads / kv_heads;
    const uint kv_head = q_head / kv_group;
    const uint q_dim = q_heads * head_dim;
    const uint kv_dim = kv_heads * head_dim;
    const uint q_start = pos * q_dim + q_head * head_dim;
    const uint kv_head_start = kv_head * head_dim;
    const float scale = scale_params.y > 0.0f ? scale_params.x : rsqrt(float(head_dim));

    for (uint row = 0u; row <= pos; ++row) {
        float dot = 0.0f;
        const uint k_start = row * kv_dim + kv_head_start;
        for (uint col = tid; col < head_dim; col += 256u) {
            dot += q[q_start + col] * k[k_start + col];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            scores[row] = partial[0] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float max_score = scores[0];
        for (uint row = 1u; row <= pos; ++row) {
            max_score = max(max_score, scores[row]);
        }
        float sum = 0.0f;
        for (uint row = 0u; row <= pos; ++row) {
            const float value = exp(scores[row] - max_score);
            scores[row] = value;
            sum += value;
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (uint row = 0u; row <= pos; ++row) {
            scores[row] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_start = pos * q_dim + q_head * head_dim;
    for (uint col = tid; col < head_dim; col += 256u) {
        float acc = 0.0f;
        for (uint row = 0u; row <= pos; ++row) {
            const uint v_start = row * kv_dim + kv_head_start;
            acc += scores[row] * v[v_start + col];
        }
        out[out_start + col] = acc;
    }
}

// "Long" variant of the causal prefill: lifts the seq > 256 cap of
// `causal_attention_prefill_f32` (which returned WITHOUT writing, leaving attention at
// zero/garbage beyond 256 positions) while staying BYTE-IDENTICAL. The score
// of each row is RECOMPUTED at each pass (max, sum, output) instead of being
// stored in a `scores[256]`: arithmetic unchanged (dot reduced as a tree,
// sequential max/sum in order 0..=pos, normalization before the V product),
// but threadgroup memory in O(head_dim) → unbounded seq. Requires head_dim <= 256
// (true for all resident models: head_dim = 128).
kernel void causal_attention_prefill_long_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant float2& scale_params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint seq = dims.x;
    const uint q_heads = dims.y;
    const uint kv_heads = dims.z;
    const uint head_dim = dims.w;
    const uint q_head = tile.x;
    const uint pos = tile.y;
    if (q_head >= q_heads || pos >= seq || head_dim > 256u) {
        return;
    }

    threadgroup float partial[256];
    const uint kv_group = q_heads / kv_heads;
    const uint kv_head = q_head / kv_group;
    const uint q_dim = q_heads * head_dim;
    const uint kv_dim = kv_heads * head_dim;
    const uint q_start = pos * q_dim + q_head * head_dim;
    const uint kv_head_start = kv_head * head_dim;
    const float scale = scale_params.y > 0.0f ? scale_params.x : rsqrt(float(head_dim));

    // Pass 1: maximum of the scores (order 0..=pos), score recomputed as a tree.
    float max_score = -INFINITY;
    for (uint row = 0u; row <= pos; ++row) {
        const uint k_start = row * kv_dim + kv_head_start;
        float dot = 0.0f;
        for (uint col = tid; col < head_dim; col += 256u) {
            dot += q[q_start + col] * k[k_start + col];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        max_score = max(max_score, partial[0] * scale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 2: sum of the exponentials (same order), score recomputed.
    float sum = 0.0f;
    for (uint row = 0u; row <= pos; ++row) {
        const uint k_start = row * kv_dim + kv_head_start;
        float dot = 0.0f;
        for (uint col = tid; col < head_dim; col += 256u) {
            dot += q[q_start + col] * k[k_start + col];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        sum += exp(partial[0] * scale - max_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    // Pass 3: output = Σ (exp(score-max) * inv_sum) * v, one column per thread.
    const uint out_start = pos * q_dim + q_head * head_dim;
    const uint my_col = tid;
    float acc = 0.0f;
    for (uint row = 0u; row <= pos; ++row) {
        const uint k_start = row * kv_dim + kv_head_start;
        float dot = 0.0f;
        for (uint col = tid; col < head_dim; col += 256u) {
            dot += q[q_start + col] * k[k_start + col];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float weight = exp(partial[0] * scale - max_score) * inv_sum;
        if (my_col < head_dim) {
            const uint v_start = row * kv_dim + kv_head_start;
            acc += weight * v[v_start + my_col];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (my_col < head_dim) {
        out[out_start + my_col] = acc;
    }
}

// Isolated d512 extension: preserve the historical kernel for d <= 256.
// Two columns per thread, scores rounded as in the mid kernel.
kernel void causal_attention_prefill_long_d512_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant float2& scale_params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint seq = dims.x;
    const uint q_heads = dims.y;
    const uint kv_heads = dims.z;
    const uint head_dim = dims.w;
    const uint q_head = tile.x;
    const uint pos = tile.y;
    if (q_head >= q_heads || pos >= seq || head_dim > 512u) {
        return;
    }

    threadgroup float partial[256];
    const uint kv_group = q_heads / kv_heads;
    const uint kv_head = q_head / kv_group;
    const uint q_dim = q_heads * head_dim;
    const uint kv_dim = kv_heads * head_dim;
    const uint q_start = pos * q_dim + q_head * head_dim;
    const uint kv_head_start = kv_head * head_dim;
    const float scale = scale_params.y > 0.0f ? scale_params.x : rsqrt(float(head_dim));

    // Pass 1: maximum of the scores (order 0..=pos), score recomputed as a tree.
    float max_score = -INFINITY;
    for (uint row = 0u; row <= pos; ++row) {
        const uint k_start = row * kv_dim + kv_head_start;
        float dot = 0.0f;
        for (uint col = tid; col < head_dim; col += 256u) {
            dot += q[q_start + col] * k[k_start + col];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        max_score = max(max_score, partial[0] * scale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 2: sum of the exponentials (same order), score recomputed.
    float sum = 0.0f;
    for (uint row = 0u; row <= pos; ++row) {
        const uint k_start = row * kv_dim + kv_head_start;
        float dot = 0.0f;
        for (uint col = tid; col < head_dim; col += 256u) {
            dot += q[q_start + col] * k[k_start + col];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // The mid stores the score before the subtraction: do not contract
        // score - max_score into an FMA.
        volatile float score = partial[0] * scale;
        sum += exp(score - max_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    // Pass 3: two independent columns per thread for the d512 heads.
    const uint out_start = pos * q_dim + q_head * head_dim;
    const uint my_col = tid;
    float acc = 0.0f;
    float acc_hi = 0.0f;
    for (uint row = 0u; row <= pos; ++row) {
        const uint k_start = row * kv_dim + kv_head_start;
        float dot = 0.0f;
        for (uint col = tid; col < head_dim; col += 256u) {
            dot += q[q_start + col] * k[k_start + col];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        volatile float score = partial[0] * scale;
        // Same rounding boundary as the normalized weight stored by mid.
        volatile float weight = exp(score - max_score) * inv_sum;
        if (my_col < head_dim) {
            const uint v_start = row * kv_dim + kv_head_start;
            acc += weight * v[v_start + my_col];
        }
        if (my_col + 256u < head_dim) {
            const uint v_start = row * kv_dim + kv_head_start;
            acc_hi += weight * v[v_start + my_col + 256u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (my_col < head_dim) {
        out[out_start + my_col] = acc;
    }
    if (my_col + 256u < head_dim) {
        out[out_start + my_col + 256u] = acc_hi;
    }
}

// Sliding-window variants of the causal prefill. They stay separate from the
// historical kernels so that the global Qwen and Gemma paths strictly keep
// their code and their arithmetic order.
kernel void windowed_attention_prefill_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    constant float2& scale_params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint seq = dims[0];
    const uint q_heads = dims[1];
    const uint kv_heads = dims[2];
    const uint head_dim = dims[3];
    const uint window = dims[4];
    const uint q_head = tile.x;
    const uint pos = tile.y;
    if (q_head >= q_heads || pos >= seq || seq > 256u) {
        return;
    }

    threadgroup float partial[256];
    threadgroup float scores[256];
    const uint kv_group = q_heads / kv_heads;
    const uint kv_head = q_head / kv_group;
    const uint q_dim = q_heads * head_dim;
    const uint kv_dim = kv_heads * head_dim;
    const uint q_start = pos * q_dim + q_head * head_dim;
    const uint kv_head_start = kv_head * head_dim;
    const uint row_start = (pos + 1u > window) ? (pos + 1u - window) : 0u;
    const float scale = scale_params.y > 0.0f ? scale_params.x : rsqrt(float(head_dim));

    for (uint row = row_start; row <= pos; ++row) {
        float dot = 0.0f;
        const uint k_start = row * kv_dim + kv_head_start;
        for (uint col = tid; col < head_dim; col += 256u) {
            dot += q[q_start + col] * k[k_start + col];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            scores[row] = partial[0] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float max_score = scores[row_start];
        for (uint row = row_start + 1u; row <= pos; ++row) {
            max_score = max(max_score, scores[row]);
        }
        float sum = 0.0f;
        for (uint row = row_start; row <= pos; ++row) {
            const float value = exp(scores[row] - max_score);
            scores[row] = value;
            sum += value;
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (uint row = row_start; row <= pos; ++row) {
            scores[row] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_start = pos * q_dim + q_head * head_dim;
    for (uint col = tid; col < head_dim; col += 256u) {
        float acc = 0.0f;
        for (uint row = row_start; row <= pos; ++row) {
            const uint v_start = row * kv_dim + kv_head_start;
            acc += scores[row] * v[v_start + col];
        }
        out[out_start + col] = acc;
    }
}

kernel void windowed_attention_prefill_mid_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    constant float2& scale_params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint seq = dims[0];
    const uint q_heads = dims[1];
    const uint kv_heads = dims[2];
    const uint head_dim = dims[3];
    const uint window = dims[4];
    const uint q_head = tile.x;
    const uint pos = tile.y;
    if (q_head >= q_heads || pos >= seq || seq > 2048u) {
        return;
    }

    threadgroup float partial[256];
    threadgroup float scores[2048];
    const uint kv_group = q_heads / kv_heads;
    const uint kv_head = q_head / kv_group;
    const uint q_dim = q_heads * head_dim;
    const uint kv_dim = kv_heads * head_dim;
    const uint q_start = pos * q_dim + q_head * head_dim;
    const uint kv_head_start = kv_head * head_dim;
    const uint row_start = (pos + 1u > window) ? (pos + 1u - window) : 0u;
    const float scale = scale_params.y > 0.0f ? scale_params.x : rsqrt(float(head_dim));

    for (uint row = row_start; row <= pos; ++row) {
        float dot = 0.0f;
        const uint k_start = row * kv_dim + kv_head_start;
        for (uint col = tid; col < head_dim; col += 256u) {
            dot += q[q_start + col] * k[k_start + col];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            scores[row] = partial[0] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float max_score = scores[row_start];
        for (uint row = row_start + 1u; row <= pos; ++row) {
            max_score = max(max_score, scores[row]);
        }
        float sum = 0.0f;
        for (uint row = row_start; row <= pos; ++row) {
            const float value = exp(scores[row] - max_score);
            scores[row] = value;
            sum += value;
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (uint row = row_start; row <= pos; ++row) {
            scores[row] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_start = pos * q_dim + q_head * head_dim;
    for (uint col = tid; col < head_dim; col += 256u) {
        float acc = 0.0f;
        for (uint row = row_start; row <= pos; ++row) {
            const uint v_start = row * kv_dim + kv_head_start;
            acc += scores[row] * v[v_start + col];
        }
        out[out_start + col] = acc;
    }
}

kernel void windowed_attention_prefill_long_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    constant float2& scale_params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint seq = dims[0];
    const uint q_heads = dims[1];
    const uint kv_heads = dims[2];
    const uint head_dim = dims[3];
    const uint window = dims[4];
    const uint q_head = tile.x;
    const uint pos = tile.y;
    if (q_head >= q_heads || pos >= seq || head_dim > 256u) {
        return;
    }

    threadgroup float partial[256];
    const uint kv_group = q_heads / kv_heads;
    const uint kv_head = q_head / kv_group;
    const uint q_dim = q_heads * head_dim;
    const uint kv_dim = kv_heads * head_dim;
    const uint q_start = pos * q_dim + q_head * head_dim;
    const uint kv_head_start = kv_head * head_dim;
    const uint row_start = (pos + 1u > window) ? (pos + 1u - window) : 0u;
    const float scale = scale_params.y > 0.0f ? scale_params.x : rsqrt(float(head_dim));

    float max_score = -INFINITY;
    for (uint row = row_start; row <= pos; ++row) {
        const uint k_start = row * kv_dim + kv_head_start;
        float dot = 0.0f;
        for (uint col = tid; col < head_dim; col += 256u) {
            dot += q[q_start + col] * k[k_start + col];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        max_score = max(max_score, partial[0] * scale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float sum = 0.0f;
    for (uint row = row_start; row <= pos; ++row) {
        const uint k_start = row * kv_dim + kv_head_start;
        float dot = 0.0f;
        for (uint col = tid; col < head_dim; col += 256u) {
            dot += q[q_start + col] * k[k_start + col];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        sum += exp(partial[0] * scale - max_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    const uint out_start = pos * q_dim + q_head * head_dim;
    const uint my_col = tid;
    float acc = 0.0f;
    for (uint row = row_start; row <= pos; ++row) {
        const uint k_start = row * kv_dim + kv_head_start;
        float dot = 0.0f;
        for (uint col = tid; col < head_dim; col += 256u) {
            dot += q[q_start + col] * k[k_start + col];
        }
        partial[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float weight = exp(partial[0] * scale - max_score) * inv_sum;
        if (my_col < head_dim) {
            const uint v_start = row * kv_dim + kv_head_start;
            acc += weight * v[v_start + my_col];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (my_col < head_dim) {
        out[out_start + my_col] = acc;
    }
}

// D-PLONG-B: opt-in long variant for the 27B/30B models. One simdgroup
// computes a full causal query (position, q_head) with online softmax:
// Q/K/V have already received RMSNorm+RoPE on the Rust encoder side. The reduction order
// changes relative to the byte-identical long fallback, so the dispatch stays
// strictly gated by SARAGOSSA_RUST_PREFILL_ATTN_BATCH_LONG.
kernel void causal_attention_prefill_batch_long_d128_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant float2& scale_params [[buffer(5)]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    constexpr uint BD = 32u;
    constexpr uint D = 128u;
    constexpr uint QK = D / BD;
    const uint seq = dims.x;
    const uint q_heads = dims.y;
    const uint kv_heads = dims.z;
    const uint head_dim = dims.w;
    const uint q_head = tile.x;
    const uint pos = tile.y;
    if (head_dim != D || q_heads == 0u || kv_heads == 0u || (q_heads % kv_heads) != 0u ||
        q_head >= q_heads || pos >= seq) {
        return;
    }

    const uint kv_group = q_heads / kv_heads;
    const uint kv_head = q_head / kv_group;
    const uint q_dim = q_heads * D;
    const uint kv_dim = kv_heads * D;
    const uint lane_base = simd_lid * QK;
    const float scale = scale_params.y > 0.0f ? scale_params.x : rsqrt(float(D));

    float ql[QK];
    const device float* q_ptr = q + pos * q_dim + q_head * D + lane_base;
    for (uint j = 0u; j < QK; ++j) {
        ql[j] = q_ptr[j] * scale;
    }

    float o[QK];
    for (uint j = 0u; j < QK; ++j) {
        o[j] = 0.0f;
    }
    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint row = 0u; row <= pos; ++row) {
        const device float* k_ptr = k + row * kv_dim + kv_head * D + lane_base;
        const device float* v_ptr = v + row * kv_dim + kv_head * D + lane_base;
        float score = 0.0f;
        for (uint j = 0u; j < QK; ++j) {
            score += ql[j] * k_ptr[j];
        }
        score = simd_sum(score);
        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_score;
        for (uint j = 0u; j < QK; ++j) {
            o[j] = o[j] * factor + exp_score * v_ptr[j];
        }
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    device float* out_ptr = out + pos * q_dim + q_head * D + lane_base;
    for (uint j = 0u; j < QK; ++j) {
        out_ptr[j] = o[j] * inv_sum;
    }
}

// Prefill attention with learned sinks (flint, `softmax_offset`). Distinct
// kernel: the prefill attentions without sink (Qwen, Gemma) stay unchanged.
// One simdgroup computes one query (position, Q head) with online softmax,
// primed by the sink (max = sink, sum = e^0 = 1): the sink counts in the
// max and ONCE in the denominator, with no value, like `attention_probs_in_place`.
// `dims[4]` = window: 0 for the full causal mask, otherwise the last `window`
// positions, current included. `dims[5]` = query offset
// (chunk or extended prefix): the local query `pos` is at the absolute
// position `q_off + pos`, which indexes K/V, causality and window; Q and the output
// stay locally indexed. The body takes the arithmetic of
// `causal_attention_prefill_batch_long_d128_f32` (constant QK, fast::exp,
// multiplied inverse): a neutral sink without window returns its bytes in d128, which
// a test checks.
// `KV`: `float`, or `bfloat` for a prefill K/V stored in bf16; the
// `float(bfloat)` conversion is exact and the computation stays in f32.
template <uint QK, typename KV>
inline void attention_prefill_sink_body(
    device const float* q,
    device const KV* k,
    device const KV* v,
    device float* out,
    const uint q_heads,
    const uint kv_heads,
    const uint window,
    const float scale,
    const float sink,
    const uint simd_lid,
    const uint q_head,
    const uint pos,
    const uint q_off
) {
    constexpr uint D = QK * 32u;
    const uint kv_group = q_heads / kv_heads;
    const uint kv_head = q_head / kv_group;
    const uint q_dim = q_heads * D;
    const uint kv_dim = kv_heads * D;
    const uint lane_base = simd_lid * QK;

    float ql[QK];
    const device float* q_ptr = q + pos * q_dim + q_head * D + lane_base;
    for (uint j = 0u; j < QK; ++j) {
        ql[j] = q_ptr[j] * scale;
    }

    float o[QK];
    for (uint j = 0u; j < QK; ++j) {
        o[j] = 0.0f;
    }
    float max_score = sink;
    float sum_exp = 1.0f;
    const uint abs_pos = q_off + pos;
    const uint row_start =
        (window > 0u && abs_pos + 1u > window) ? (abs_pos + 1u - window) : 0u;

    for (uint row = row_start; row <= abs_pos; ++row) {
        const device KV* k_ptr = k + row * kv_dim + kv_head * D + lane_base;
        const device KV* v_ptr = v + row * kv_dim + kv_head * D + lane_base;
        float score = 0.0f;
        for (uint j = 0u; j < QK; ++j) {
            score += ql[j] * float(k_ptr[j]);
        }
        score = simd_sum(score);
        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_score;
        for (uint j = 0u; j < QK; ++j) {
            o[j] = o[j] * factor + exp_score * float(v_ptr[j]);
        }
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    device float* out_ptr = out + pos * q_dim + q_head * D + lane_base;
    for (uint j = 0u; j < QK; ++j) {
        out_ptr[j] = o[j] * inv_sum;
    }
}

template <typename KV>
inline void attention_prefill_sink_dispatch(
    device const float* q,
    device const KV* k,
    device const KV* v,
    device float* out,
    constant uint* dims,
    constant float2& scale_params,
    device const float* sinks,
    uint simd_lid,
    uint2 tile
) {
    const uint seq = dims[0];
    const uint q_heads = dims[1];
    const uint kv_heads = dims[2];
    const uint head_dim = dims[3];
    const uint window = dims[4];
    const uint q_off = dims[5];
    const uint q_head = tile.x;
    const uint pos = tile.y;
    if (q_heads == 0u || kv_heads == 0u || (q_heads % kv_heads) != 0u || q_head >= q_heads ||
        pos >= seq) {
        return;
    }
    const float scale = scale_params.y > 0.0f ? scale_params.x : rsqrt(float(head_dim));
    const float sink = sinks[q_head];
    switch (head_dim) {
        case 32u:
            attention_prefill_sink_body<1u, KV>(
                q, k, v, out, q_heads, kv_heads, window, scale, sink, simd_lid, q_head, pos, q_off);
            break;
        case 64u:
            attention_prefill_sink_body<2u, KV>(
                q, k, v, out, q_heads, kv_heads, window, scale, sink, simd_lid, q_head, pos, q_off);
            break;
        case 128u:
            attention_prefill_sink_body<4u, KV>(
                q, k, v, out, q_heads, kv_heads, window, scale, sink, simd_lid, q_head, pos, q_off);
            break;
        case 256u:
            attention_prefill_sink_body<8u, KV>(
                q, k, v, out, q_heads, kv_heads, window, scale, sink, simd_lid, q_head, pos, q_off);
            break;
        default:
            break;
    }
}

kernel void attention_prefill_sink_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    constant float2& scale_params [[buffer(5)]],
    device const float* sinks [[buffer(6)]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    attention_prefill_sink_dispatch<float>(
        q, k, v, out, dims, scale_params, sinks, simd_lid, tile);
}

// Twin of the previous one for a prefill K/V stored in bf16 (flint beyond the
// storage threshold): Q, output and sinks stay f32.
kernel void attention_prefill_sink_bf16(
    device const float* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    constant float2& scale_params [[buffer(5)]],
    device const float* sinks [[buffer(6)]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    attention_prefill_sink_dispatch<bfloat>(
        q, k, v, out, dims, scale_params, sinks, simd_lid, tile);
}

kernel void causal_attention_prefill_batch_long_d256_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant float2& scale_params [[buffer(5)]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    constexpr uint BD = 32u;
    constexpr uint D = 256u;
    constexpr uint QK = D / BD;
    const uint seq = dims.x;
    const uint q_heads = dims.y;
    const uint kv_heads = dims.z;
    const uint head_dim = dims.w;
    const uint q_head = tile.x;
    const uint pos = tile.y;
    if (head_dim != D || q_heads == 0u || kv_heads == 0u || (q_heads % kv_heads) != 0u ||
        q_head >= q_heads || pos >= seq) {
        return;
    }

    const uint kv_group = q_heads / kv_heads;
    const uint kv_head = q_head / kv_group;
    const uint q_dim = q_heads * D;
    const uint kv_dim = kv_heads * D;
    const uint lane_base = simd_lid * QK;
    const float scale = scale_params.y > 0.0f ? scale_params.x : rsqrt(float(D));

    float ql[QK];
    const device float* q_ptr = q + pos * q_dim + q_head * D + lane_base;
    for (uint j = 0u; j < QK; ++j) {
        ql[j] = q_ptr[j] * scale;
    }

    float o[QK];
    for (uint j = 0u; j < QK; ++j) {
        o[j] = 0.0f;
    }
    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint row = 0u; row <= pos; ++row) {
        const device float* k_ptr = k + row * kv_dim + kv_head * D + lane_base;
        const device float* v_ptr = v + row * kv_dim + kv_head * D + lane_base;
        float score = 0.0f;
        for (uint j = 0u; j < QK; ++j) {
            score += ql[j] * k_ptr[j];
        }
        score = simd_sum(score);
        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_score;
        for (uint j = 0u; j < QK; ++j) {
            o[j] = o[j] * factor + exp_score * v_ptr[j];
        }
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    device float* out_ptr = out + pos * q_dim + q_head * D + lane_base;
    for (uint j = 0u; j < QK; ++j) {
        out_ptr[j] = o[j] * inv_sum;
    }
}

// 35B d256 GQA8x4 variant: same per-query online-softmax order as
// the previous d256 kernel, but one threadgroup computes 4 consecutive
// positions. Each K/V row is loaded once for 8 Q heads and
// 4 Q positions.
kernel void causal_attention_prefill_batch_gqa8x4_d256_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant float2& scale_params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    constexpr uint D = 256u;
    constexpr uint QK = 8u;
    constexpr uint GQA = 8u;
    constexpr uint BQ = 4u;
    const uint seq = dims.x;
    const uint q_heads = dims.y;
    const uint kv_heads = dims.z;
    const uint head_dim = dims.w;
    const uint kv_head = tile.x;
    const uint base_pos = tile.y * BQ;
    if (head_dim != D || kv_heads == 0u || q_heads != kv_heads * GQA ||
        kv_head >= kv_heads || base_pos >= seq || simd_gid >= GQA) {
        return;
    }

    threadgroup float k_tile[D];
    threadgroup float v_tile[D];
    const uint q_head = kv_head * GQA + simd_gid;
    const uint q_dim = q_heads * D;
    const uint kv_dim = kv_heads * D;
    const uint lane_base = simd_lid * QK;
    const float scale = scale_params.y > 0.0f ? scale_params.x : rsqrt(float(D));

    float q0[QK], q1[QK], q2[QK], q3[QK];
    float o0[QK], o1[QK], o2[QK], o3[QK];
    for (uint j = 0u; j < QK; ++j) {
        q0[j] = q[(base_pos + 0u) * q_dim + q_head * D + lane_base + j] * scale;
        q1[j] = (base_pos + 1u < seq)
            ? q[(base_pos + 1u) * q_dim + q_head * D + lane_base + j] * scale
            : 0.0f;
        q2[j] = (base_pos + 2u < seq)
            ? q[(base_pos + 2u) * q_dim + q_head * D + lane_base + j] * scale
            : 0.0f;
        q3[j] = (base_pos + 3u < seq)
            ? q[(base_pos + 3u) * q_dim + q_head * D + lane_base + j] * scale
            : 0.0f;
        o0[j] = 0.0f;
        o1[j] = 0.0f;
        o2[j] = 0.0f;
        o3[j] = 0.0f;
    }
    float max0 = -INFINITY, max1 = -INFINITY, max2 = -INFINITY, max3 = -INFINITY;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const uint last_pos = min(seq - 1u, base_pos + BQ - 1u);

    for (uint row = 0u; row <= last_pos; ++row) {
        const uint kv_base = row * kv_dim + kv_head * D;
        if (tid < D) {
            k_tile[tid] = k[kv_base + tid];
            v_tile[tid] = v[kv_base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row <= base_pos + 0u) {
            float score = 0.0f;
            for (uint j = 0u; j < QK; ++j) score += q0[j] * k_tile[lane_base + j];
            score = simd_sum(score);
            const float new_max = max(max0, score);
            const float factor = fast::exp(max0 - new_max);
            const float exp_score = fast::exp(score - new_max);
            max0 = new_max;
            sum0 = sum0 * factor + exp_score;
            for (uint j = 0u; j < QK; ++j) o0[j] = o0[j] * factor + exp_score * v_tile[lane_base + j];
        }
        if (base_pos + 1u < seq && row <= base_pos + 1u) {
            float score = 0.0f;
            for (uint j = 0u; j < QK; ++j) score += q1[j] * k_tile[lane_base + j];
            score = simd_sum(score);
            const float new_max = max(max1, score);
            const float factor = fast::exp(max1 - new_max);
            const float exp_score = fast::exp(score - new_max);
            max1 = new_max;
            sum1 = sum1 * factor + exp_score;
            for (uint j = 0u; j < QK; ++j) o1[j] = o1[j] * factor + exp_score * v_tile[lane_base + j];
        }
        if (base_pos + 2u < seq && row <= base_pos + 2u) {
            float score = 0.0f;
            for (uint j = 0u; j < QK; ++j) score += q2[j] * k_tile[lane_base + j];
            score = simd_sum(score);
            const float new_max = max(max2, score);
            const float factor = fast::exp(max2 - new_max);
            const float exp_score = fast::exp(score - new_max);
            max2 = new_max;
            sum2 = sum2 * factor + exp_score;
            for (uint j = 0u; j < QK; ++j) o2[j] = o2[j] * factor + exp_score * v_tile[lane_base + j];
        }
        if (base_pos + 3u < seq && row <= base_pos + 3u) {
            float score = 0.0f;
            for (uint j = 0u; j < QK; ++j) score += q3[j] * k_tile[lane_base + j];
            score = simd_sum(score);
            const float new_max = max(max3, score);
            const float factor = fast::exp(max3 - new_max);
            const float exp_score = fast::exp(score - new_max);
            max3 = new_max;
            sum3 = sum3 * factor + exp_score;
            for (uint j = 0u; j < QK; ++j) o3[j] = o3[j] * factor + exp_score * v_tile[lane_base + j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv0 = (sum0 > 0.0f) ? (1.0f / sum0) : 0.0f;
    device float* out0 = out + (base_pos + 0u) * q_dim + q_head * D + lane_base;
    for (uint j = 0u; j < QK; ++j) out0[j] = o0[j] * inv0;
    if (base_pos + 1u < seq) {
        const float inv1 = (sum1 > 0.0f) ? (1.0f / sum1) : 0.0f;
        device float* out1 = out + (base_pos + 1u) * q_dim + q_head * D + lane_base;
        for (uint j = 0u; j < QK; ++j) out1[j] = o1[j] * inv1;
    }
    if (base_pos + 2u < seq) {
        const float inv2 = (sum2 > 0.0f) ? (1.0f / sum2) : 0.0f;
        device float* out2 = out + (base_pos + 2u) * q_dim + q_head * D + lane_base;
        for (uint j = 0u; j < QK; ++j) out2[j] = o2[j] * inv2;
    }
    if (base_pos + 3u < seq) {
        const float inv3 = (sum3 > 0.0f) ? (1.0f / sum3) : 0.0f;
        device float* out3 = out + (base_pos + 3u) * q_dim + q_head * D + lane_base;
        for (uint j = 0u; j < QK; ++j) out3[j] = o3[j] * inv3;
    }
}

kernel void noncausal_attention_prefill_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    const uint seq = dims.x;
    const uint q_heads = dims.y;
    const uint kv_heads = dims.z;
    const uint head_dim = dims.w;
    const uint q_head = tile.x;
    const uint pos = tile.y;
    if (q_head >= q_heads || pos >= seq || seq > 2048u || head_dim > 256u) {
        return;
    }

    // Row-parallel score: each thread handles a subset of KV rows and
    // computes the FULL dot (head_dim) without a barrier. The old kernel reduced
    // each score over 256 threads (8 barriers) × seq rows → ~12k barriers
    // per threadgroup (30k threadgroups × 32 layers). Softmax max/sum = ONE
    // parallel reduction each (not a serial loop over seq).
    threadgroup float partial[256];
    threadgroup float scores[2048];
    threadgroup float q_tile[256];
    const uint kv_group = q_heads / kv_heads;
    const uint kv_head = q_head / kv_group;
    const uint q_dim = q_heads * head_dim;
    const uint kv_dim = kv_heads * head_dim;
    const uint q_start = pos * q_dim + q_head * head_dim;
    const uint kv_head_start = kv_head * head_dim;
    const float scale = rsqrt(float(head_dim));

    for (uint col = tid; col < head_dim; col += 256u) {
        q_tile[col] = q[q_start + col];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row = tid; row < seq; row += 256u) {
        const uint k_start = row * kv_dim + kv_head_start;
        float dot = 0.0f;
        for (uint col = 0u; col < head_dim; ++col) {
            dot += q_tile[col] * k[k_start + col];
        }
        scores[row] = dot * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -INFINITY;
    for (uint row = tid; row < seq; row += 256u) {
        local_max = max(local_max, scores[row]);
    }
    partial[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] = max(partial[tid], partial[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float max_score = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint row = tid; row < seq; row += 256u) {
        const float value = exp(scores[row] - max_score);
        scores[row] = value;
        local_sum += value;
    }
    partial[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sum = partial[0];
    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_start = pos * q_dim + q_head * head_dim;
    for (uint col = tid; col < head_dim; col += 256u) {
        float acc = 0.0f;
        for (uint row = 0u; row < seq; ++row) {
            const uint v_start = row * kv_dim + kv_head_start;
            acc += scores[row] * v[v_start + col];
        }
        out[out_start + col] = acc * inv_sum;
    }
}

kernel void rms_norm_row_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float partial[256];
    float sum = 0.0f;
    for (uint col = tid; col < dim; col += 256u) {
        const float value = input[col];
        sum += value * value;
    }
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_rms = rsqrt((partial[0] / float(dim)) + eps);
    for (uint col = tid; col < dim; col += 256u) {
        out[col] = input[col] * inv_rms * weight[col];
    }
}

kernel void add_rms_norm_row_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float* summed [[buffer(3)]],
    device float* normed [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float partial[256];
    float sumsq = 0.0f;
    for (uint col = tid; col < dim; col += 256u) {
        const float value = left[col] + right[col];
        summed[col] = value;
        sumsq += value * value;
    }
    partial[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_rms = rsqrt((partial[0] / float(dim)) + eps);
    for (uint col = tid; col < dim; col += 256u) {
        normed[col] = summed[col] * inv_rms * weight[col];
    }
}

static inline bool topk_better(float value, uint index, float best_value, uint best_index) {
    return (value > best_value) || ((value == best_value) && (index < best_index));
}

kernel void topk_softmax_serial_f32(
    device const float* logits [[buffer(0)]],
    device uint* indices [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint count = dims.x;
    const uint topk = dims.y;
    if (gid != 0u) {
        return;
    }

    float best_values[16];
    uint best_indices[16];
    for (uint slot = 0u; slot < topk; ++slot) {
        best_values[slot] = -3.402823466e38f;
        best_indices[slot] = 0xffffffffu;
    }

    for (uint idx = 0u; idx < count; ++idx) {
        const float value = logits[idx];
        for (uint slot = 0u; slot < topk; ++slot) {
            if (value > best_values[slot]) {
                for (uint shift = topk - 1u; shift > slot; --shift) {
                    best_values[shift] = best_values[shift - 1u];
                    best_indices[shift] = best_indices[shift - 1u];
                }
                best_values[slot] = value;
                best_indices[slot] = idx;
                break;
            }
        }
    }

    const float max_value = best_values[0];
    float denom = 0.0f;
    for (uint slot = 0u; slot < topk; ++slot) {
        denom += (best_indices[slot] < count) ? exp(best_values[slot] - max_value) : 0.0f;
    }
    denom = max(denom, 1.0e-20f);
    for (uint slot = 0u; slot < topk; ++slot) {
        // An empty slot must never become an out-of-bounds gather index.
        indices[slot] = (best_indices[slot] < count) ? best_indices[slot] : 0u;
        scores[slot] = (best_indices[slot] < count) ? exp(best_values[slot] - max_value) / denom : 0.0f;
    }
}

kernel void topk_softmax_f32(
    device const float* logits [[buffer(0)]],
    device uint* indices [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint count = dims.x;
    const uint topk = dims.y;
    const uint width = 32u;
    const uint max_topk = 16u;
    threadgroup float partial_values[32u * 16u];
    threadgroup uint partial_indices[32u * 16u];

    float best_values[16];
    uint best_indices[16];
    for (uint slot = 0u; slot < max_topk; ++slot) {
        best_values[slot] = -3.402823466e38f;
        best_indices[slot] = 0xffffffffu;
    }

    for (uint idx = tid; idx < count; idx += width) {
        const float value = logits[idx];
        for (uint slot = 0u; slot < topk; ++slot) {
            if (topk_better(value, idx, best_values[slot], best_indices[slot])) {
                for (uint shift = topk - 1u; shift > slot; --shift) {
                    best_values[shift] = best_values[shift - 1u];
                    best_indices[shift] = best_indices[shift - 1u];
                }
                best_values[slot] = value;
                best_indices[slot] = idx;
                break;
            }
        }
    }

    const uint local_base = tid * max_topk;
    for (uint slot = 0u; slot < max_topk; ++slot) {
        partial_values[local_base + slot] = best_values[slot];
        partial_indices[local_base + slot] = best_indices[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = width >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const uint left_base = tid * max_topk;
            const uint right_base = (tid + stride) * max_topk;
            float merged_values[16];
            uint merged_indices[16];
            for (uint slot = 0u; slot < max_topk; ++slot) {
                merged_values[slot] = partial_values[left_base + slot];
                merged_indices[slot] = partial_indices[left_base + slot];
            }
            for (uint src = 0u; src < topk; ++src) {
                const float value = partial_values[right_base + src];
                const uint index = partial_indices[right_base + src];
                for (uint slot = 0u; slot < topk; ++slot) {
                    if (topk_better(value, index, merged_values[slot], merged_indices[slot])) {
                        for (uint shift = topk - 1u; shift > slot; --shift) {
                            merged_values[shift] = merged_values[shift - 1u];
                            merged_indices[shift] = merged_indices[shift - 1u];
                        }
                        merged_values[slot] = value;
                        merged_indices[slot] = index;
                        break;
                    }
                }
            }
            for (uint slot = 0u; slot < topk; ++slot) {
                partial_values[left_base + slot] = merged_values[slot];
                partial_indices[left_base + slot] = merged_indices[slot];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float max_value = partial_values[0];
        float denom = 0.0f;
        for (uint slot = 0u; slot < topk; ++slot) {
            denom += (partial_indices[slot] < count) ? exp(partial_values[slot] - max_value) : 0.0f;
        }
        denom = max(denom, 1.0e-20f);
        for (uint slot = 0u; slot < topk; ++slot) {
            // An empty slot must never become an out-of-bounds gather index.
            indices[slot] = (partial_indices[slot] < count) ? partial_indices[slot] : 0u;
            scores[slot] = (partial_indices[slot] < count) ? exp(partial_values[slot] - max_value) / denom : 0.0f;
        }
    }
}

// Flint sigmoid routing: twin of `topk_softmax_f32`. Selection is made
// on `sigmoid(logit)` and not on the logit, to break ties like the CPU oracle
// (`sigmoid_top_weights`) for scores saturated at 1.0 in f32; the weight is the
// score divided by the sum of the kept scores (+1e-20, SGLang reference).
kernel void topk_sigmoid_f32(
    device const float* logits [[buffer(0)]],
    device uint* indices [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint count = dims.x;
    const uint topk = dims.y;
    const uint width = 32u;
    const uint max_topk = 16u;
    threadgroup float partial_values[32u * 16u];
    threadgroup uint partial_indices[32u * 16u];

    float best_values[16];
    uint best_indices[16];
    for (uint slot = 0u; slot < max_topk; ++slot) {
        best_values[slot] = -3.402823466e38f;
        best_indices[slot] = 0xffffffffu;
    }

    for (uint idx = tid; idx < count; idx += width) {
        const float value = 1.0f / (1.0f + exp(-logits[idx]));
        for (uint slot = 0u; slot < topk; ++slot) {
            if (topk_better(value, idx, best_values[slot], best_indices[slot])) {
                for (uint shift = topk - 1u; shift > slot; --shift) {
                    best_values[shift] = best_values[shift - 1u];
                    best_indices[shift] = best_indices[shift - 1u];
                }
                best_values[slot] = value;
                best_indices[slot] = idx;
                break;
            }
        }
    }

    const uint local_base = tid * max_topk;
    for (uint slot = 0u; slot < max_topk; ++slot) {
        partial_values[local_base + slot] = best_values[slot];
        partial_indices[local_base + slot] = best_indices[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = width >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const uint left_base = tid * max_topk;
            const uint right_base = (tid + stride) * max_topk;
            float merged_values[16];
            uint merged_indices[16];
            for (uint slot = 0u; slot < max_topk; ++slot) {
                merged_values[slot] = partial_values[left_base + slot];
                merged_indices[slot] = partial_indices[left_base + slot];
            }
            for (uint src = 0u; src < topk; ++src) {
                const float value = partial_values[right_base + src];
                const uint index = partial_indices[right_base + src];
                for (uint slot = 0u; slot < topk; ++slot) {
                    if (topk_better(value, index, merged_values[slot], merged_indices[slot])) {
                        for (uint shift = topk - 1u; shift > slot; --shift) {
                            merged_values[shift] = merged_values[shift - 1u];
                            merged_indices[shift] = merged_indices[shift - 1u];
                        }
                        merged_values[slot] = value;
                        merged_indices[slot] = index;
                        break;
                    }
                }
            }
            for (uint slot = 0u; slot < topk; ++slot) {
                partial_values[left_base + slot] = merged_values[slot];
                partial_indices[left_base + slot] = merged_indices[slot];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float denom = 0.0f;
        for (uint slot = 0u; slot < topk; ++slot) {
            denom += (partial_indices[slot] < count) ? partial_values[slot] : 0.0f;
        }
        denom += 1.0e-20f;
        for (uint slot = 0u; slot < topk; ++slot) {
            // An empty slot must never become an out-of-bounds gather index.
            indices[slot] = (partial_indices[slot] < count) ? partial_indices[slot] : 0u;
            scores[slot] = (partial_indices[slot] < count) ? partial_values[slot] / denom : 0.0f;
        }
    }
}

// Top-k softmax for 256 < experts ≤ 1024 and top-k ≤ 16 (Flash-Next: 512 /
// top-10): one thread per logit, `topk` argmax rounds by simd then
// threadgroup reductions. Same selection, same order (decreasing logit, increasing
// index) and same restricted softmax as `topk_softmax_f32`: bit-for-bit
// identical outputs (test `topk_softmax_wide_matches_parallel_bitwise`).
// NOTE: assumes 1024 threads per threadgroup and 32-lane simdgroups
// (`tg_values[32]`); the encoder checks the pipeline capacity before dispatch.
static inline void topk_wide_pick(thread float& value, thread uint& index, float other_value, uint other_index) {
    if (topk_better(other_value, other_index, value, index)) {
        value = other_value;
        index = other_index;
    }
}

kernel void topk_softmax_wide_f32(
    device const float* logits [[buffer(0)]],
    device uint* indices [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    const uint count = dims.x;
    const uint topk = dims.y;
    threadgroup float tg_values[32];
    threadgroup uint tg_indices[32];
    threadgroup float chosen_values[16];
    threadgroup uint chosen_indices[16];
    // Sentinel of `topk_softmax_f32`: a logit that does not beat it is never kept.
    float mine = -3.402823466e38f;
    uint mine_index = 0xffffffffu;
    if (tid < count) {
        const float value = logits[tid];
        if (topk_better(value, tid, mine, mine_index)) {
            mine = value;
            mine_index = tid;
        }
    }
    for (uint slot = 0u; slot < topk; ++slot) {
        float best = mine;
        uint best_index = mine_index;
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            topk_wide_pick(best, best_index, simd_shuffle_down(best, offset), simd_shuffle_down(best_index, offset));
        }
        if (lane == 0u) {
            tg_values[simd] = best;
            tg_indices[simd] = best_index;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float v = tg_values[lane];
            uint i = tg_indices[lane];
            for (uint offset = 16u; offset > 0u; offset >>= 1u) {
                topk_wide_pick(v, i, simd_shuffle_down(v, offset), simd_shuffle_down(i, offset));
            }
            if (lane == 0u) {
                chosen_values[slot] = v;
                chosen_indices[slot] = i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mine_index != 0xffffffffu && mine_index == chosen_indices[slot]) {
            mine = -3.402823466e38f;
            mine_index = 0xffffffffu;
        }
    }
    if (tid == 0u) {
        const float max_value = chosen_values[0];
        float denom = 0.0f;
        for (uint slot = 0u; slot < topk; ++slot) {
            denom += (chosen_indices[slot] < count) ? exp(chosen_values[slot] - max_value) : 0.0f;
        }
        denom = max(denom, 1.0e-20f);
        for (uint slot = 0u; slot < topk; ++slot) {
            // An empty slot must never become an out-of-bounds gather index.
            indices[slot] = (chosen_indices[slot] < count) ? chosen_indices[slot] : 0u;
            scores[slot] = (chosen_indices[slot] < count) ? exp(chosen_values[slot] - max_value) / denom : 0.0f;
        }
    }
}

// Card 43 B: eight parallel argmax selections, one logit per thread. Keep
// the insertion kernel's sentinel and comparator, including rejection of NaN
// and -infinity, signed-zero ties and valid -FLT_MAX values. Softmax stays
// serial in sorted slot order, with exactly the original f32 expressions.
kernel void qwen4_dec_topk8_par_f32(
    device const float* logits [[buffer(0)]],
    device uint* indices [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    const uint count = dims.x;
    if (count != 256u || dims.y != 8u) {
        return;
    }
    threadgroup float tg_values[8];
    threadgroup uint tg_indices[8];
    threadgroup float chosen_values[8];
    threadgroup uint chosen_indices[8];
    float mine = -3.402823466e38f;
    uint mine_index = 0xffffffffu;
    const float value = logits[tid];
    if (topk_better(value, tid, mine, mine_index)) {
        mine = value;
        mine_index = tid;
    }
    for (uint slot = 0u; slot < 8u; ++slot) {
        float best = mine;
        uint best_index = mine_index;
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            topk_wide_pick(best, best_index, simd_shuffle_down(best, offset), simd_shuffle_down(best_index, offset));
        }
        if (lane == 0u) {
            tg_values[simd] = best;
            tg_indices[simd] = best_index;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float v = lane < 8u ? tg_values[lane] : -3.402823466e38f;
            uint i = lane < 8u ? tg_indices[lane] : 0xffffffffu;
            for (uint offset = 16u; offset > 0u; offset >>= 1u) {
                topk_wide_pick(v, i, simd_shuffle_down(v, offset), simd_shuffle_down(i, offset));
            }
            if (lane == 0u) {
                chosen_values[slot] = v;
                chosen_indices[slot] = i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mine_index != 0xffffffffu && mine_index == chosen_indices[slot]) {
            mine = -3.402823466e38f;
            mine_index = 0xffffffffu;
        }
    }
    if (tid == 0u) {
        const float max_value = chosen_values[0];
        float denom = 0.0f;
        for (uint slot = 0u; slot < 8u; ++slot) {
            denom += (chosen_indices[slot] < count) ? exp(chosen_values[slot] - max_value) : 0.0f;
        }
        denom = max(denom, 1.0e-20f);
        for (uint slot = 0u; slot < 8u; ++slot) {
            indices[slot] = (chosen_indices[slot] < count) ? chosen_indices[slot] : 0u;
            scores[slot] = (chosen_indices[slot] < count) ? exp(chosen_values[slot] - max_value) / denom : 0.0f;
        }
    }
}

kernel void topk8_softmax_256_f32(
    device const float* logits [[buffer(0)]],
    device uint* indices [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint count = dims.x;
    const uint topk = dims.y;
    if (count != 256u || topk != 8u) {
        return;
    }
    threadgroup float partial_values[32u * 8u];
    threadgroup uint partial_indices[32u * 8u];

    float best_values[8];
    uint best_indices[8];
    for (uint slot = 0u; slot < 8u; ++slot) {
        best_values[slot] = -3.402823466e38f;
        best_indices[slot] = 0xffffffffu;
    }

    for (uint idx = tid; idx < 256u; idx += 32u) {
        const float value = logits[idx];
        for (uint slot = 0u; slot < 8u; ++slot) {
            if (topk_better(value, idx, best_values[slot], best_indices[slot])) {
                for (uint shift = 7u; shift > slot; --shift) {
                    best_values[shift] = best_values[shift - 1u];
                    best_indices[shift] = best_indices[shift - 1u];
                }
                best_values[slot] = value;
                best_indices[slot] = idx;
                break;
            }
        }
    }

    const uint local_base = tid * 8u;
    for (uint slot = 0u; slot < 8u; ++slot) {
        partial_values[local_base + slot] = best_values[slot];
        partial_indices[local_base + slot] = best_indices[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 16u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const uint left_base = tid * 8u;
            const uint right_base = (tid + stride) * 8u;
            float merged_values[8];
            uint merged_indices[8];
            for (uint slot = 0u; slot < 8u; ++slot) {
                merged_values[slot] = partial_values[left_base + slot];
                merged_indices[slot] = partial_indices[left_base + slot];
            }
            for (uint src = 0u; src < 8u; ++src) {
                const float value = partial_values[right_base + src];
                const uint index = partial_indices[right_base + src];
                for (uint slot = 0u; slot < 8u; ++slot) {
                    if (topk_better(value, index, merged_values[slot], merged_indices[slot])) {
                        for (uint shift = 7u; shift > slot; --shift) {
                            merged_values[shift] = merged_values[shift - 1u];
                            merged_indices[shift] = merged_indices[shift - 1u];
                        }
                        merged_values[slot] = value;
                        merged_indices[slot] = index;
                        break;
                    }
                }
            }
            for (uint slot = 0u; slot < 8u; ++slot) {
                partial_values[left_base + slot] = merged_values[slot];
                partial_indices[left_base + slot] = merged_indices[slot];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float max_value = partial_values[0];
        float denom = 0.0f;
        for (uint slot = 0u; slot < 8u; ++slot) {
            denom += (partial_indices[slot] < count) ? exp(partial_values[slot] - max_value) : 0.0f;
        }
        denom = max(denom, 1.0e-20f);
        for (uint slot = 0u; slot < 8u; ++slot) {
            // An empty slot must never become an out-of-bounds gather index.
            indices[slot] = (partial_indices[slot] < count) ? partial_indices[slot] : 0u;
            scores[slot] = (partial_indices[slot] < count) ? exp(partial_values[slot] - max_value) / denom : 0.0f;
        }
    }
}

// Top-k 8 out of 256 for row-wise MoE verification: one row per
// threadgroup, body identical to `topk8_softmax_256_f32` (same tie-break
// `topk_better`, same softmax) so that each row reproduces the
// single-row step. NOTE: deliberate copy, the solo kernel stays untouched; any
// change to one must be mirrored in the other (bit-for-bit test
// `topk8_rows_matches_mono_bitwise`).
kernel void topk8_softmax_256_rows_f32(
    device const float* logits [[buffer(0)]],
    device uint* indices [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    const uint count = dims.x;
    const uint topk = dims.y;
    if (count != 256u || topk != 8u) {
        return;
    }
    logits += row * 256u;
    indices += row * 8u;
    scores += row * 8u;
    threadgroup float partial_values[32u * 8u];
    threadgroup uint partial_indices[32u * 8u];

    float best_values[8];
    uint best_indices[8];
    for (uint slot = 0u; slot < 8u; ++slot) {
        best_values[slot] = -3.402823466e38f;
        best_indices[slot] = 0xffffffffu;
    }

    for (uint idx = tid; idx < 256u; idx += 32u) {
        const float value = logits[idx];
        for (uint slot = 0u; slot < 8u; ++slot) {
            if (topk_better(value, idx, best_values[slot], best_indices[slot])) {
                for (uint shift = 7u; shift > slot; --shift) {
                    best_values[shift] = best_values[shift - 1u];
                    best_indices[shift] = best_indices[shift - 1u];
                }
                best_values[slot] = value;
                best_indices[slot] = idx;
                break;
            }
        }
    }

    const uint local_base = tid * 8u;
    for (uint slot = 0u; slot < 8u; ++slot) {
        partial_values[local_base + slot] = best_values[slot];
        partial_indices[local_base + slot] = best_indices[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 16u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const uint left_base = tid * 8u;
            const uint right_base = (tid + stride) * 8u;
            float merged_values[8];
            uint merged_indices[8];
            for (uint slot = 0u; slot < 8u; ++slot) {
                merged_values[slot] = partial_values[left_base + slot];
                merged_indices[slot] = partial_indices[left_base + slot];
            }
            for (uint src = 0u; src < 8u; ++src) {
                const float value = partial_values[right_base + src];
                const uint index = partial_indices[right_base + src];
                for (uint slot = 0u; slot < 8u; ++slot) {
                    if (topk_better(value, index, merged_values[slot], merged_indices[slot])) {
                        for (uint shift = 7u; shift > slot; --shift) {
                            merged_values[shift] = merged_values[shift - 1u];
                            merged_indices[shift] = merged_indices[shift - 1u];
                        }
                        merged_values[slot] = value;
                        merged_indices[slot] = index;
                        break;
                    }
                }
            }
            for (uint slot = 0u; slot < 8u; ++slot) {
                partial_values[left_base + slot] = merged_values[slot];
                partial_indices[left_base + slot] = merged_indices[slot];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float max_value = partial_values[0];
        float denom = 0.0f;
        for (uint slot = 0u; slot < 8u; ++slot) {
            denom += (partial_indices[slot] < count) ? exp(partial_values[slot] - max_value) : 0.0f;
        }
        denom = max(denom, 1.0e-20f);
        for (uint slot = 0u; slot < 8u; ++slot) {
            // An empty slot must never become an out-of-bounds gather index.
            indices[slot] = (partial_indices[slot] < count) ? partial_indices[slot] : 0u;
            scores[slot] = (partial_indices[slot] < count) ? exp(partial_values[slot] - max_value) / denom : 0.0f;
        }
    }
}

kernel void topk_softmax_rows_f32(
    device const float* logits [[buffer(0)]],
    device uint* indices [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint row [[thread_position_in_grid]]
) {
    const uint rows = dims.x;
    const uint count = dims.y;
    const uint topk = dims.z;
    if (row >= rows) {
        return;
    }
    const uint row_logits = row * count;
    const uint row_topk = row * topk;

    float best_values[16];
    uint best_indices[16];
    for (uint slot = 0u; slot < topk; ++slot) {
        best_values[slot] = -3.402823466e38f;
        best_indices[slot] = 0xffffffffu;
    }

    for (uint idx = 0u; idx < count; ++idx) {
        const float value = logits[row_logits + idx];
        for (uint slot = 0u; slot < topk; ++slot) {
            if (value > best_values[slot]) {
                for (uint shift = topk - 1u; shift > slot; --shift) {
                    best_values[shift] = best_values[shift - 1u];
                    best_indices[shift] = best_indices[shift - 1u];
                }
                best_values[slot] = value;
                best_indices[slot] = idx;
                break;
            }
        }
    }

    const float max_value = best_values[0];
    float denom = 0.0f;
    for (uint slot = 0u; slot < topk; ++slot) {
        denom += (best_indices[slot] < count) ? exp(best_values[slot] - max_value) : 0.0f;
    }
    denom = max(denom, 1.0e-20f);
    for (uint slot = 0u; slot < topk; ++slot) {
        // An empty slot must never become an out-of-bounds gather index.
        indices[row_topk + slot] = (best_indices[slot] < count) ? best_indices[slot] : 0u;
        scores[row_topk + slot] = (best_indices[slot] < count) ? exp(best_values[slot] - max_value) / denom : 0.0f;
    }
}

// Row-wise flint sigmoid routing (prefill): twin of `topk_softmax_rows_f32`.
// Selection on `sigmoid(logit)`, ties broken by the smallest index
// like the stable sort of the CPU oracle (`sigmoid_top_weights`); weight =
// score / (sum of kept scores + 1e-20).
// NOTE: the library is compiled in fast-math: `exp` there differs from
// `f32::exp` by a few ulps, so two nearly tied experts may
// swap relative to the CPU (accepted drift, see the real flint test).
kernel void topk_sigmoid_rows_f32(
    device const float* logits [[buffer(0)]],
    device uint* indices [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint row [[thread_position_in_grid]]
) {
    const uint rows = dims.x;
    const uint count = dims.y;
    const uint topk = dims.z;
    if (row >= rows) {
        return;
    }
    const uint row_logits = row * count;
    const uint row_topk = row * topk;

    float best_values[16];
    uint best_indices[16];
    for (uint slot = 0u; slot < topk; ++slot) {
        best_values[slot] = -3.402823466e38f;
        best_indices[slot] = 0xffffffffu;
    }

    for (uint idx = 0u; idx < count; ++idx) {
        const float value = 1.0f / (1.0f + exp(-logits[row_logits + idx]));
        for (uint slot = 0u; slot < topk; ++slot) {
            if (value > best_values[slot]) {
                for (uint shift = topk - 1u; shift > slot; --shift) {
                    best_values[shift] = best_values[shift - 1u];
                    best_indices[shift] = best_indices[shift - 1u];
                }
                best_values[slot] = value;
                best_indices[slot] = idx;
                break;
            }
        }
    }

    float denom = 0.0f;
    for (uint slot = 0u; slot < topk; ++slot) {
        denom += (best_indices[slot] < count) ? best_values[slot] : 0.0f;
    }
    denom += 1.0e-20f;
    for (uint slot = 0u; slot < topk; ++slot) {
        // An empty slot must never become an out-of-bounds gather index.
        indices[row_topk + slot] = (best_indices[slot] < count) ? best_indices[slot] : 0u;
        scores[row_topk + slot] = (best_indices[slot] < count) ? best_values[slot] / denom : 0.0f;
    }
}

static inline float splitmix_unit_f32(ulong state) {
    state += 0x9E3779B97F4A7C15ul;
    ulong z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31);
    const uint mantissa = uint(z >> 40) & 0x00ffffffu;
    return float(mantissa) / 16777216.0f;
}

static inline float splitmix_gumbel_f32(ulong rng_state, uint index) {
    const ulong mixed = rng_state ^ (ulong(index) * 0xD1B54A32D192ED03ul);
    float u = splitmix_unit_f32(mixed);
    u = fmin(fmax(u, 5.960464477539063e-8f), 0.9999999403953552f);
    return -log(-log(u));
}

// Match finalize_logits before temperature, truncation or random noise. Fusing
// at the initial load caps each logit once without another dispatch/readback.
static inline float sample_softcap_f32(float logit, float cap) {
    return cap > 0.0f ? cap * precise::tanh(logit / cap) : logit;
}

kernel void sample_gumbel_blocks_f32(
    device const float* logits [[buffer(0)]],
    device float* partial_values [[buffer(1)]],
    device uint* partial_indices [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant float& temperature_in [[buffer(4)]],
    constant ulong& rng_state [[buffer(5)]],
    constant float& softcap [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    threadgroup float values[256];
    threadgroup uint indices[256];

    const uint idx = group * 256u + tid;
    const float temperature = max(temperature_in, 0.0001f);
    float value = -3.402823466e38f;
    uint best_idx = 0u;
    if (idx < count) {
        value = sample_softcap_f32(logits[idx], softcap) / temperature + splitmix_gumbel_f32(rng_state, idx);
        best_idx = idx;
    }
    values[tid] = value;
    indices[tid] = best_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const float other_value = values[tid + stride];
            const uint other_index = indices[tid + stride];
            if (topk_better(other_value, other_index, values[tid], indices[tid])) {
                values[tid] = other_value;
                indices[tid] = other_index;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        partial_values[group] = values[0];
        partial_indices[group] = indices[0];
    }
}

kernel void sample_topk_blocks_f32(
    device const float* logits [[buffer(0)]],
    device float* partial_values [[buffer(1)]],
    device uint* partial_indices [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    constant float& softcap [[buffer(4)]],
    constant uint& run [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    // Fallback of `sample_topk_scan_*`: 0 when the scan has already sampled.
    if (run == 0u) {
        return;
    }
    const uint count = dims.x;
    const uint topk = dims.y;
    threadgroup float values[256];
    threadgroup uint indices[256];
    threadgroup float best_values[256];
    threadgroup uint best_indices[256];

    const uint idx = group * 256u + tid;
    values[tid] = (idx < count) ? sample_softcap_f32(logits[idx], softcap) : -3.402823466e38f;
    indices[tid] = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_base = group * topk;
    for (uint slot = 0u; slot < topk; ++slot) {
        best_values[tid] = values[tid];
        best_indices[tid] = indices[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                const float other_value = best_values[tid + stride];
                const uint other_index = best_indices[tid + stride];
                if (topk_better(other_value, other_index, best_values[tid], best_indices[tid])) {
                    best_values[tid] = other_value;
                    best_indices[tid] = other_index;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint selected = best_indices[0];
        if (tid == 0u) {
            partial_values[out_base + slot] = best_values[0];
            partial_indices[out_base + slot] = selected;
        }
        if (indices[tid] == selected) {
            values[tid] = -3.402823466e38f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sample_topk_finalize_f32(
    device const float* partial_values [[buffer(0)]],
    device const uint* partial_indices [[buffer(1)]],
    device uint* out_index [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    constant float2& params [[buffer(4)]],
    constant ulong& rng_state [[buffer(5)]],
    constant uint& run [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (run == 0u) {
        return;
    }
    const uint count = dims.x;
    const uint topk = dims.y;
    const float temperature = max(params.x, 0.0001f);
    const float top_p = params.y;
    const uint width = 128u;
    const uint max_topk = 32u;
    threadgroup float merged_partial_values[128u * 32u];
    threadgroup uint merged_partial_indices[128u * 32u];

    float best_values[32];
    uint best_indices[32];
    for (uint slot = 0u; slot < max_topk; ++slot) {
        best_values[slot] = -3.402823466e38f;
        best_indices[slot] = 0xffffffffu;
    }

    for (uint idx = tid; idx < count; idx += width) {
        const float value = partial_values[idx];
        const uint index = partial_indices[idx];
        for (uint slot = 0u; slot < topk; ++slot) {
            if (topk_better(value, index, best_values[slot], best_indices[slot])) {
                for (uint shift = topk - 1u; shift > slot; --shift) {
                    best_values[shift] = best_values[shift - 1u];
                    best_indices[shift] = best_indices[shift - 1u];
                }
                best_values[slot] = value;
                best_indices[slot] = index;
                break;
            }
        }
    }

    const uint local_base = tid * max_topk;
    for (uint slot = 0u; slot < max_topk; ++slot) {
        merged_partial_values[local_base + slot] = best_values[slot];
        merged_partial_indices[local_base + slot] = best_indices[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = width >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const uint left_base = tid * max_topk;
            const uint right_base = (tid + stride) * max_topk;
            float merged_values[32];
            uint merged_indices[32];
            for (uint slot = 0u; slot < max_topk; ++slot) {
                merged_values[slot] = merged_partial_values[left_base + slot];
                merged_indices[slot] = merged_partial_indices[left_base + slot];
            }
            for (uint src = 0u; src < topk; ++src) {
                const float value = merged_partial_values[right_base + src];
                const uint index = merged_partial_indices[right_base + src];
                for (uint slot = 0u; slot < topk; ++slot) {
                    if (topk_better(value, index, merged_values[slot], merged_indices[slot])) {
                        for (uint shift = topk - 1u; shift > slot; --shift) {
                            merged_values[shift] = merged_values[shift - 1u];
                            merged_indices[shift] = merged_indices[shift - 1u];
                        }
                        merged_values[slot] = value;
                        merged_indices[slot] = index;
                        break;
                    }
                }
            }
            for (uint slot = 0u; slot < topk; ++slot) {
                merged_partial_values[left_base + slot] = merged_values[slot];
                merged_partial_indices[left_base + slot] = merged_indices[slot];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float max_value = merged_partial_values[0];
        float probs[32];
        float denom = 0.0f;
        for (uint slot = 0u; slot < topk; ++slot) {
            const float value = exp((merged_partial_values[slot] - max_value) / temperature);
            probs[slot] = value;
            denom += value;
        }
        denom = max(denom, 1.0e-20f);

        float kept_sum = 0.0f;
        float cumulative = 0.0f;
        uint kept = 0u;
        for (uint slot = 0u; slot < topk; ++slot) {
            kept = slot + 1u;
            kept_sum += probs[slot];
            cumulative += probs[slot] / denom;
            if (slot > 0u && top_p < 1.0f && cumulative >= top_p) {
                break;
            }
        }

        const float roll = splitmix_unit_f32(rng_state) * max(kept_sum, 1.0e-20f);
        float acc = 0.0f;
        uint chosen = merged_partial_indices[0];
        for (uint slot = 0u; slot < kept; ++slot) {
            acc += probs[slot];
            if (roll <= acc) {
                chosen = merged_partial_indices[slot];
                break;
            }
        }
        out_index[0] = chosen;
    }
}

// Top-k selection by simdgroup scan, same result as
// `sample_topk_blocks_f32` + `sample_topk_finalize_f32` when each logit
// (after softcap) is finite and > -FLT_MAX: `topk_better` is then a strict
// total order, and the sorted global top-k is unique. Otherwise (NaN, ±inf,
// -FLT_MAX), a flag hands control back to the historical path, whose
// -FLT_MAX sentinels and NaN comparisons fix the result.
// Bit tests: fast-math may assume the absence of NaN and infinities.
static inline bool sample_scan_irregular(float value) {
    const uint bits = as_type<uint>(value);
    return (bits & 0x7fffffffu) >= 0x7f800000u || bits == 0xff7fffffu;
}

// Best pair of the simdgroup according to `topk_better`, exact value of the
// winner (signed zero included) and its lane.
static inline void sample_scan_pick(
    float value, uint index, uint lane,
    thread float& win_value, thread uint& win_index, thread uint& win_lane
) {
    const float best = simd_max(value);
    win_index = simd_min(value == best ? index : 0xffffffffu);
    win_lane = simd_min((value == best && index == win_index) ? lane : 32u);
    win_value = simd_shuffle(value, ushort(min(win_lane, 31u)));
}

// 1024 threads, 8 logits each: sorted top-k per simdgroup (256 logits),
// then merge of the 32 lists in simdgroup 0. Output: `topk` pairs
// per group, one irregularity flag per simdgroup.
kernel void sample_topk_scan_blocks_f32(
    device const float* logits [[buffer(0)]],
    device float* out_values [[buffer(1)]],
    device uint* out_indices [[buffer(2)]],
    device uint* flags [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    constant float& softcap [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    const uint count = dims.x;
    const uint topk = dims.y;
    const uint lane = tid % 32u;
    const uint simd = tid / 32u;
    threadgroup float lists_v[32u * 32u];
    threadgroup uint lists_i[32u * 32u];

    float v[8];
    uint ix[8];
    bool irregular = false;
    const uint base = group * 8192u + simd * 256u + lane;
    for (uint j = 0u; j < 8u; ++j) {
        const uint idx = base + j * 32u;
        v[j] = -3.402823466e38f;
        ix[j] = 0xffffffffu;
        if (idx < count) {
            const float value = sample_softcap_f32(logits[idx], softcap);
            irregular = irregular || sample_scan_irregular(value);
            v[j] = value;
            ix[j] = idx;
        }
    }
    irregular = simd_any(irregular);
    if (lane == 0u) {
        flags[group * 32u + simd] = irregular ? 1u : 0u;
    }

    for (uint slot = 0u; slot < topk; ++slot) {
        float bv = v[0];
        uint bi = ix[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (topk_better(v[j], ix[j], bv, bi)) {
                bv = v[j];
                bi = ix[j];
            }
        }
        float wv;
        uint wi;
        uint wl;
        sample_scan_pick(bv, bi, lane, wv, wi, wl);
        if (lane == wl) {
            for (uint j = 0u; j < 8u; ++j) {
                if (ix[j] == wi) {
                    v[j] = -3.402823466e38f;
                    ix[j] = 0xffffffffu;
                }
            }
        }
        if (lane == 0u) {
            lists_v[simd * 32u + slot] = wv;
            lists_i[simd * 32u + slot] = wi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) {
        return;
    }
    uint head = 0u;
    for (uint slot = 0u; slot < topk; ++slot) {
        const float bv = head < topk ? lists_v[lane * 32u + head] : -3.402823466e38f;
        const uint bi = head < topk ? lists_i[lane * 32u + head] : 0xffffffffu;
        float wv;
        uint wi;
        uint wl;
        sample_scan_pick(bv, bi, lane, wv, wi, wl);
        if (lane == wl) {
            head += 1u;
        }
        if (lane == 0u) {
            out_values[group * topk + slot] = wv;
            out_indices[group * topk + slot] = wi;
        }
    }
}

// One simdgroup: merge of the group lists then sampling, same tail as
// `sample_topk_finalize_f32`. `run_fallback[0]` is 1 if a logit is
// irregular: sampling then goes back to the historical kernels.
kernel void sample_topk_scan_finalize_f32(
    device const float* group_values [[buffer(0)]],
    device const uint* group_indices [[buffer(1)]],
    device const uint* flags [[buffer(2)]],
    device uint* out_index [[buffer(3)]],
    device uint* run_fallback [[buffer(4)]],
    constant uint2& dims [[buffer(5)]],
    constant float2& params [[buffer(6)]],
    constant ulong& rng_state [[buffer(7)]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint groups = dims.x;
    const uint topk = dims.y;
    const float temperature = max(params.x, 0.0001f);
    const float top_p = params.y;
    threadgroup float merged_partial_values[32];
    threadgroup uint merged_partial_indices[32];
    threadgroup uint heads[1024];

    bool irregular = false;
    for (uint f = lane; f < groups * 32u; f += 32u) {
        irregular = irregular || flags[f] != 0u;
    }
    irregular = simd_any(irregular);
    if (lane == 0u) {
        run_fallback[0] = irregular ? 1u : 0u;
    }
    if (irregular) {
        return;
    }
    for (uint list = lane; list < groups; list += 32u) {
        heads[list] = 0u;
    }
    for (uint slot = 0u; slot < topk; ++slot) {
        float bv = -3.402823466e38f;
        uint bi = 0xffffffffu;
        uint bl = 0u;
        for (uint list = lane; list < groups; list += 32u) {
            const uint head = heads[list];
            if (head < topk) {
                const float value = group_values[list * topk + head];
                const uint index = group_indices[list * topk + head];
                if (topk_better(value, index, bv, bi)) {
                    bv = value;
                    bi = index;
                    bl = list;
                }
            }
        }
        float wv;
        uint wi;
        uint wl;
        sample_scan_pick(bv, bi, lane, wv, wi, wl);
        if (lane == wl) {
            heads[bl] += 1u;
        }
        if (lane == 0u) {
            merged_partial_values[slot] = wv;
            merged_partial_indices[slot] = wi;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        const float max_value = merged_partial_values[0];
        float probs[32];
        float denom = 0.0f;
        for (uint slot = 0u; slot < topk; ++slot) {
            const float value = exp((merged_partial_values[slot] - max_value) / temperature);
            probs[slot] = value;
            denom += value;
        }
        denom = max(denom, 1.0e-20f);

        float kept_sum = 0.0f;
        float cumulative = 0.0f;
        uint kept = 0u;
        for (uint slot = 0u; slot < topk; ++slot) {
            kept = slot + 1u;
            kept_sum += probs[slot];
            cumulative += probs[slot] / denom;
            if (slot > 0u && top_p < 1.0f && cumulative >= top_p) {
                break;
            }
        }

        const float roll = splitmix_unit_f32(rng_state) * max(kept_sum, 1.0e-20f);
        float acc = 0.0f;
        uint chosen = merged_partial_indices[0];
        for (uint slot = 0u; slot < kept; ++slot) {
            acc += probs[slot];
            if (roll <= acc) {
                chosen = merged_partial_indices[slot];
                break;
            }
        }
        out_index[0] = chosen;
    }
}

kernel void sample_topk_topp_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_index [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    constant float2& params [[buffer(3)]],
    constant ulong& rng_state [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint count = dims.x;
    const uint topk = dims.y;
    const float temperature = max(params.x, 0.0001f);
    const float top_p = params.y;
    const uint width = 32u;
    const uint max_topk = 32u;
    threadgroup float partial_values[32u * 32u];
    threadgroup uint partial_indices[32u * 32u];

    float best_values[32];
    uint best_indices[32];
    for (uint slot = 0u; slot < max_topk; ++slot) {
        best_values[slot] = -3.402823466e38f;
        best_indices[slot] = 0xffffffffu;
    }

    for (uint idx = tid; idx < count; idx += width) {
        const float value = logits[idx];
        for (uint slot = 0u; slot < topk; ++slot) {
            if (topk_better(value, idx, best_values[slot], best_indices[slot])) {
                for (uint shift = topk - 1u; shift > slot; --shift) {
                    best_values[shift] = best_values[shift - 1u];
                    best_indices[shift] = best_indices[shift - 1u];
                }
                best_values[slot] = value;
                best_indices[slot] = idx;
                break;
            }
        }
    }

    const uint local_base = tid * max_topk;
    for (uint slot = 0u; slot < max_topk; ++slot) {
        partial_values[local_base + slot] = best_values[slot];
        partial_indices[local_base + slot] = best_indices[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = width >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const uint left_base = tid * max_topk;
            const uint right_base = (tid + stride) * max_topk;
            float merged_values[32];
            uint merged_indices[32];
            for (uint slot = 0u; slot < max_topk; ++slot) {
                merged_values[slot] = partial_values[left_base + slot];
                merged_indices[slot] = partial_indices[left_base + slot];
            }
            for (uint src = 0u; src < topk; ++src) {
                const float value = partial_values[right_base + src];
                const uint index = partial_indices[right_base + src];
                for (uint slot = 0u; slot < topk; ++slot) {
                    if (topk_better(value, index, merged_values[slot], merged_indices[slot])) {
                        for (uint shift = topk - 1u; shift > slot; --shift) {
                            merged_values[shift] = merged_values[shift - 1u];
                            merged_indices[shift] = merged_indices[shift - 1u];
                        }
                        merged_values[slot] = value;
                        merged_indices[slot] = index;
                        break;
                    }
                }
            }
            for (uint slot = 0u; slot < topk; ++slot) {
                partial_values[left_base + slot] = merged_values[slot];
                partial_indices[left_base + slot] = merged_indices[slot];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float max_value = partial_values[0];
        float probs[32];
        float denom = 0.0f;
        for (uint slot = 0u; slot < topk; ++slot) {
            const float value = exp((partial_values[slot] - max_value) / temperature);
            probs[slot] = value;
            denom += value;
        }
        denom = max(denom, 1.0e-20f);

        float kept_sum = 0.0f;
        float cumulative = 0.0f;
        uint kept = 0u;
        for (uint slot = 0u; slot < topk; ++slot) {
            kept = slot + 1u;
            kept_sum += probs[slot];
            cumulative += probs[slot] / denom;
            if (slot > 0u && top_p < 1.0f && cumulative >= top_p) {
                break;
            }
        }

        const float roll = splitmix_unit_f32(rng_state) * max(kept_sum, 1.0e-20f);
        float acc = 0.0f;
        uint chosen = partial_indices[0];
        for (uint slot = 0u; slot < kept; ++slot) {
            acc += probs[slot];
            if (roll <= acc) {
                chosen = partial_indices[slot];
                break;
            }
        }
        out_index[0] = chosen;
    }
}

kernel void argmax_blocks_f32(
    device const float* logits [[buffer(0)]],
    device float* partial_values [[buffer(1)]],
    device uint* partial_indices [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    threadgroup float values[256];
    threadgroup uint indices[256];

    const uint idx = group * 256u + tid;
    float value = -3.402823466e38f;
    uint best_idx = 0u;
    if (idx < count) {
        value = logits[idx];
        best_idx = idx;
    }
    values[tid] = value;
    indices[tid] = best_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const float other_value = values[tid + stride];
            const uint other_index = indices[tid + stride];
            if (other_value > values[tid] ||
                (other_value == values[tid] && other_index < indices[tid])) {
                values[tid] = other_value;
                indices[tid] = other_index;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        partial_values[group] = values[0];
        partial_indices[group] = indices[0];
    }
}

kernel void argmax_finalize_f32(
    device const float* partial_values [[buffer(0)]],
    device const uint* partial_indices [[buffer(1)]],
    device uint* out_index [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float values[256];
    threadgroup uint indices[256];

    float best_value = -3.402823466e38f;
    uint best_index = 0u;
    for (uint idx = tid; idx < count; idx += 256u) {
        const float value = partial_values[idx];
        const uint index = partial_indices[idx];
        if (value > best_value || (value == best_value && index < best_index)) {
            best_value = value;
            best_index = index;
        }
    }
    values[tid] = best_value;
    indices[tid] = best_index;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const float other_value = values[tid + stride];
            const uint other_index = indices[tid + stride];
            if (other_value > values[tid] ||
                (other_value == values[tid] && other_index < indices[tid])) {
                values[tid] = other_value;
                indices[tid] = other_index;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_index[0] = indices[0];
    }
}

// Greedy argmax of the TTS talker (cb0). EXACTLY replicates `greedy_talker_token`
// (CPU): (1) suppresses the range [suppress_start, count) EXCEPT `eos`; (2) quantizes
// finite values by floor(x*4)/4 (MLX tie-break granularity, `mlx_greedy_logit`)
// and leaves non-finite ones as is; (3) argmax with lowest-index tie-break.
// A single threadgroup (talker vocab = 3072), grid-stride over 256 threads. `floor`
// and the scale by 4/0.25 are exact in IEEE754 → bit-identical to the CPU.
kernel void talker_greedy_argmax_f32(
    device const float* logits [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    constant uint& suppress_start [[buffer(2)]],
    constant uint& eos [[buffer(3)]],
    device uint* out_index [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float values[256];
    threadgroup uint indices[256];

    float best_value = -3.402823466e38f;
    uint best_index = 0u;
    for (uint idx = tid; idx < count; idx += 256u) {
        if (idx >= suppress_start && idx != eos) {
            continue;
        }
        float value = logits[idx];
        if (isfinite(value)) {
            value = floor(value * 4.0f) * 0.25f;
        }
        if (value > best_value || (value == best_value && idx < best_index)) {
            best_value = value;
            best_index = idx;
        }
    }
    values[tid] = best_value;
    indices[tid] = best_index;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const float other_value = values[tid + stride];
            const uint other_index = indices[tid + stride];
            if (other_value > values[tid] ||
                (other_value == values[tid] && other_index < indices[tid])) {
                values[tid] = other_value;
                indices[tid] = other_index;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_index[0] = indices[0];
    }
}

// ---------------------------------------------------------------------------
// u4 gs64 qmv-T: exact R-row verification, strict mode opt-in.
// Each row follows the contract of the solo qmv (`affine_qmv_fast_aligned_u4_gs64_f32`):
// `xt` (x, x/16, x/256, x/4096) and `sum` per lane and per block of 512, chain of
// 16 fma per output, `r = fma(scale, accum, fma(sum, bias, r))`, `simd_sum`.
// `xt` and `sum` are computed once per row and per block instead of once
// per output; the weights are masked and converted once for the R rows.
// Two outputs per simdgroup. `xt` is stored as float4 `[row][block][quarter][lane]`
// for contiguous reads across lanes.
// ---------------------------------------------------------------------------

// Device prep: one task = (row, lane of a block) -> 4 float4 of `xt` and its sum.
kernel void affine_qmvt_prep_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device float4* xt_out [[buffer(1)]],
    device float* sum_out [[buffer(2)]],
    constant uint2& shape [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    // NOTE: same contract as the solo qmv (O1 rows_exact): contraction off.
    #pragma METAL fp contract(off)
    const uint in_dim = shape.x;
    const uint lanes = in_dim / 16u;
    if (gid >= shape.y * lanes) {
        return;
    }
    const uint m = gid / lanes;
    const uint c = gid - m * lanes;
    const uint block = c / 32u;
    const uint lane = c - block * 32u;
    const device float* x = lhs + m * in_dim + c * 16u;
    float sum = 0.0f;
    for (uint i = 0u; i < 16u; i += 4u) {
        const float x0 = x[i];
        const float x1 = x[i + 1u];
        const float x2 = x[i + 2u];
        const float x3 = x[i + 3u];
        sum += x0 + x1 + x2 + x3;
        xt_out[((m * (in_dim / 512u) + block) * 4u + i / 4u) * 32u + lane] =
            float4(x0, x1 * 0.0625f, x2 * 0.00390625f, x3 * 0.000244140625f);
    }
    sum_out[gid] = sum;
}

// Device variant: reads `xt`/`sum` prepared by `affine_qmvt_prep_u4_gs64_f32`.
// Two simdgroups per threadgroup, two outputs each.
template <uint R>
kernel void affine_qmvt_dev_u4_gs64_f32(
    device const float4* xt [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    device const float* sums [[buffer(6)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: same contract as the solo qmv (O1 rows_exact): contraction off.
    #pragma METAL fp contract(off)
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint blocks = in_dim / 512u;
    const uint row_base = (tile.y * 2u + simd_gid) * 2u;
    const uint row_bytes = packed_cols * 4u;
    const device uchar* ws = ((const device uchar*)packed) + row_base * row_bytes + simd_lid * 8u;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / 4u;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / 4u;
    float result[2][R];
    for (uint o = 0u; o < 2u; ++o) {
        for (uint m = 0u; m < R; ++m) {
            result[o][m] = 0.0f;
        }
    }
    for (uint b = 0u; b < blocks; ++b) {
        float accum[2][R];
        for (uint o = 0u; o < 2u; ++o) {
            for (uint m = 0u; m < R; ++m) {
                accum[o][m] = 0.0f;
            }
        }
        for (uint i = 0u; i < 4u; ++i) {
            float w[2][4];
            for (uint o = 0u; o < 2u; ++o) {
                const ushort word = ((const device ushort*)(ws + o * row_bytes))[i];
                w[o][0] = float(word & 0x000fu);
                w[o][1] = float(word & 0x00f0u);
                w[o][2] = float(word & 0x0f00u);
                w[o][3] = float(word & 0xf000u);
            }
            for (uint m = 0u; m < R; ++m) {
                const float4 t = xt[((m * blocks + b) * 4u + i) * 32u + simd_lid];
                for (uint o = 0u; o < 2u; ++o) {
                    accum[o][m] = fma(t.x, w[o][0], accum[o][m]);
                    accum[o][m] = fma(t.y, w[o][1], accum[o][m]);
                    accum[o][m] = fma(t.z, w[o][2], accum[o][m]);
                    accum[o][m] = fma(t.w, w[o][3], accum[o][m]);
                }
            }
        }
        for (uint o = 0u; o < 2u; ++o) {
            const float sc = scale_base[o * groups];
            const float bi = bias_base[o * groups];
            for (uint m = 0u; m < R; ++m) {
                const float s = sums[(m * blocks + b) * 32u + simd_lid];
                result[o][m] = fma(sc, accum[o][m], fma(s, bi, result[o][m]));
            }
        }
        ws += 256u;
        scale_base += 8u;
        bias_base += 8u;
    }
    for (uint o = 0u; o < 2u; ++o) {
        for (uint m = 0u; m < R; ++m) {
            const float reduced = simd_sum(result[o][m]);
            if (simd_lid == 0u) {
                out[m * out_dim + row_base + o] = reduced;
            }
        }
    }
}

// Threadgroup variant: `xt`/`sum` prepared cooperatively by the S
// simdgroups in threadgroup memory, block by block, without early return.
template <uint R, uint S>
kernel void affine_qmvt_tg_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // NOTE: same contract as the solo qmv (O1 rows_exact): contraction off.
    #pragma METAL fp contract(off)
    threadgroup float4 txt[R * 4u * 32u];
    threadgroup float tsum[R * 32u];
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint row_base = (tile.y * S + simd_gid) * 2u;
    const uint row_bytes = packed_cols * 4u;
    const device uchar* ws = ((const device uchar*)packed) + row_base * row_bytes + simd_lid * 8u;
    const device bfloat* scale_base = scales + row_base * groups + simd_lid / 4u;
    const device bfloat* bias_base = biases + row_base * groups + simd_lid / 4u;
    float result[2][R];
    for (uint o = 0u; o < 2u; ++o) {
        for (uint m = 0u; m < R; ++m) {
            result[o][m] = 0.0f;
        }
    }
    for (uint k = 0u; k < in_dim; k += 512u) {
        for (uint task = tid; task < R * 32u; task += S * 32u) {
            const uint m = task / 32u;
            const uint lane = task - m * 32u;
            const device float* x = lhs + m * in_dim + k + lane * 16u;
            float sum = 0.0f;
            for (uint i = 0u; i < 16u; i += 4u) {
                const float x0 = x[i];
                const float x1 = x[i + 1u];
                const float x2 = x[i + 2u];
                const float x3 = x[i + 3u];
                sum += x0 + x1 + x2 + x3;
                txt[(m * 4u + i / 4u) * 32u + lane] =
                    float4(x0, x1 * 0.0625f, x2 * 0.00390625f, x3 * 0.000244140625f);
            }
            tsum[task] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float accum[2][R];
        for (uint o = 0u; o < 2u; ++o) {
            for (uint m = 0u; m < R; ++m) {
                accum[o][m] = 0.0f;
            }
        }
        for (uint i = 0u; i < 4u; ++i) {
            float w[2][4];
            for (uint o = 0u; o < 2u; ++o) {
                const ushort word = ((const device ushort*)(ws + o * row_bytes))[i];
                w[o][0] = float(word & 0x000fu);
                w[o][1] = float(word & 0x00f0u);
                w[o][2] = float(word & 0x0f00u);
                w[o][3] = float(word & 0xf000u);
            }
            for (uint m = 0u; m < R; ++m) {
                const float4 t = txt[(m * 4u + i) * 32u + simd_lid];
                for (uint o = 0u; o < 2u; ++o) {
                    accum[o][m] = fma(t.x, w[o][0], accum[o][m]);
                    accum[o][m] = fma(t.y, w[o][1], accum[o][m]);
                    accum[o][m] = fma(t.z, w[o][2], accum[o][m]);
                    accum[o][m] = fma(t.w, w[o][3], accum[o][m]);
                }
            }
        }
        for (uint o = 0u; o < 2u; ++o) {
            const float sc = scale_base[o * groups];
            const float bi = bias_base[o * groups];
            for (uint m = 0u; m < R; ++m) {
                result[o][m] = fma(sc, accum[o][m], fma(tsum[m * 32u + simd_lid], bi, result[o][m]));
            }
        }
        // Synchronization before the next block rewrites `txt`.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ws += 256u;
        scale_base += 8u;
        bias_base += 8u;
    }
    for (uint o = 0u; o < 2u; ++o) {
        for (uint m = 0u; m < R; ++m) {
            const float reduced = simd_sum(result[o][m]);
            if (simd_lid == 0u) {
                out[m * out_dim + row_base + o] = reduced;
            }
        }
    }
}

#define QMVT_DEV(R) template [[host_name("affine_qmvt_dev_u4_gs64_f32_r" #R)]] kernel void \
    affine_qmvt_dev_u4_gs64_f32<R>(device const float4*, device const uint*, device const bfloat*, \
    device const bfloat*, device float*, constant uint4&, device const float*, uint, uint, uint2);
#define QMVT_TG(R, S) template [[host_name("affine_qmvt_tg_u4_gs64_f32_r" #R "_s" #S)]] kernel void \
    affine_qmvt_tg_u4_gs64_f32<R, S>(device const float*, device const uint*, device const bfloat*, \
    device const bfloat*, device float*, constant uint4&, uint, uint, uint, uint2);
#define QMVT_ALL(R) QMVT_DEV(R) QMVT_TG(R, 8) QMVT_TG(R, 16)
QMVT_ALL(3) QMVT_ALL(4) QMVT_ALL(5) QMVT_ALL(6) QMVT_ALL(7) QMVT_ALL(8) QMVT_ALL(9)
QMVT_ALL(10) QMVT_ALL(11) QMVT_ALL(12) QMVT_ALL(13) QMVT_ALL(14) QMVT_ALL(15)
// R = 16: device-only variant; threadgroup `txt` (R × 2176 bytes) would exceed 32 KB.
QMVT_DEV(16)

// Splits `[seq, 3 * d]` (q, k, v side by side per row, output of the fused
// `[3d, d]` GEMM) into three `[seq, d]` buffers. One thread per output element: exact
// copy, so no numeric gap relative to the separate projections.
kernel void split_qkv_rows_f32(
    device const float* qkv [[buffer(0)]],
    device float* q [[buffer(1)]],
    device float* k [[buffer(2)]],
    device float* v [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = dims.y;
    if (gid.x >= d || gid.y >= dims.x) {
        return;
    }
    const uint src = gid.y * 3u * d + gid.x;
    const uint dst = gid.y * d + gid.x;
    q[dst] = qkv[src];
    k[dst] = qkv[src + d];
    v[dst] = qkv[src + 2u * d];
}
