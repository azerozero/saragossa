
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

// Reciproques 8^-i = 2^-3i (i=0..7), toutes exactes en f32 (puissances de 2).
// Pre-scaler l'activation par 8^-i permet d'extraire le code u3 par simple masque
// `pack & (0x07<<3i)` (= 8^i·code) sans le shift `>>3i` par valeur/ligne : le
// produit a une mantisse identique a `xt*float((pack>>3i)&7)` (memes bits), comme
// le pre-scale /16 du kernel u4. Amorti sur les 4 lignes du simdgroup.
constant float u3_inv_scale[8] = {
    1.0f, 0.125f, 0.015625f, 1.953125e-3f,
    2.44140625e-4f, 3.0517578125e-5f, 3.814697265625e-6f, 4.76837158203125e-7f
};

// Un quad couvre 4 packs u3, soit exactement 3 mots u32 alignés. Chaque lane
// active charge un mot, puis le partage de registre recompose ses 24 bits.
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

// Les deux demi-blocs gardent la distribution historique de 8 valeurs par lane.
// Le uint2 mutualise leur shuffle sans modifier l'ordre flottant des produits.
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

// QMV bf16 exact à lectures vectorisées. `dense_qmv_rhs_bf16_f32` lit 2 octets
// par lane (requêtes de 64 octets par simdgroup) et plafonne vers 350-430 Go/s
// en decode M=1. Ici chaque simdgroup charge un bloc de 256 poids de sa ligne
// en uint4 (16 octets par lane), le transpose en mémoire threadgroup, puis
// chaque lane relit ses éléments k = l + 32 i : l'ordre d'accumulation et
// l'expression restent ceux du noyau par ligne : identité au bit par
// construction au niveau source, vérifiée par le test
// `dense_bf16_qmv_stage_matches_row_qmv_bitwise` (fast-math actif et coupé).
// Quatre lignes (une par simdgroup) par threadgroup. Exige in_dim % 256 == 0.
kernel void dense_qmv_rhs_bf16_stage_f32(
    device const float* lhs [[buffer(0)]],
    device const bfloat* rhs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    // uint4 : alignement de 16 octets garanti pour les écritures vectorisées.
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

// Variante en lignes de `dense_qmv_rhs_bf16_stage_f32` pour la vérification
// spéculative (2 à 63 lignes, sous le plancher du GEMM). Chaque simdgroup porte
// NR lignes de poids et R lignes d'activation : le bloc de 256 poids est lu une
// fois (au lieu d'une fois par ligne) et chaque activation chargée sert NR
// sorties. R et NR sont des constantes de compilation : les accumulateurs
// restent en registres (un indice dynamique les renvoyait en mémoire). Les lignes au-delà
// de `batch` relisent la dernière ligne valide et ne sont pas écrites. Par
// couple (ligne, sortie), l'ordre d'accumulation et l'expression sont ceux du
// noyau à blocs : identité au bit avec le decode M=1, vérifiée par
// `dense_bf16_qmv_stage_rows_matches_stage_bitwise`.
// Grille : x = ceil(out_dim / (4 NR)), y = ceil(batch / R). Exige in_dim % 256 == 0.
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

// QMV dense f32 batch>=1, out_dim multiple de 8, in_dim multiple de 512.
// Reutilise chaque bloc d'activation pour 8 lignes de poids (2 simdgroups x 4
// lignes), utile pour les routeurs MoE denses [256, 2048]. L'ordre
// d'accumulation par ligne/lane reste celui du kernel dense scalaire:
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

// GEMM dense tuilé `out[batch,out_dim] = lhs[batch,in_dim] · rhs[out_dim,in_dim]^T`.
// Le kernel qmv (`dense_matmul_rhs_t_f32`) re-lit la ligne de poids pour CHAQUE
// ligne de batch → memory-bound pour batch≫1 (encodeur Whisper : ~7,5 To de
// trafic). Ici une tuile threadgroup 64×64 est calculée par 16×16=256 threads,
// chaque thread tenant un micro-bloc 4×4 en registres : lhs/rhs chargés en
// mémoire threadgroup par bandes de TK=16 et réutilisés 64× (registres) → trafic
// global ÷~64 et réutilisation registre. Accumulation in_dim en ordre croissant
// (t→kk), comme le `dot` CPU séquentiel.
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
    constexpr uint TM = 64u; // lignes batch par tuile
    constexpr uint TN = 64u; // colonnes out par tuile
    constexpr uint TK = 16u; // profondeur in_dim par bande
    constexpr uint TT = 4u;  // micro-bloc 4×4 par thread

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

// Conversion f32 → bf16 (élément par élément), pour alimenter le GEMM NA en bf16.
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

// Dé-quantifie un poids 8-bit gs64 `W[out_dim, in_dim]` (packed u8 + scales/biases
// bf16) en bf16 DENSE TRANSPOSÉ `wt[in_dim, out_dim]` (= `W^T`, layout `[K,N]`
// row-major attendu par `encode_na_gemm`). Un thread par élément. Pour le GEMM NA
// bf16 du prefill : `w = float(octet)*scale + bias` (même dé-quant que le qmv),
// arrondi bf16 (RTNE matériel) au stockage.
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
    const uint n = gid / in_dim;       // ligne out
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

// Même contrat bf16 transposé que u8 ; extraction LSB-first avec franchissement
// de mot u32 pour u5/u6. Le dernier code finit dans le dernier mot (K % 64 == 0).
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
    // Bitstream MLX dès que 32 % bits != 0 (u3, u6) ; sinon lanes alignées.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact, oracle CPU f32) : produits en
    // fma() explicites, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // coupée ; le mono et la vérification en lignes rendent les mêmes bits.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact, oracle CPU f32) : produits en
    // fma() explicites, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // coupée ; le mono et la vérification en lignes rendent les mêmes bits.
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

// Variante résiduelle du qmv u4 aligné : `out = residual + W·x`, égale à qmv +
// `weighted_sum_add_topk` (topk=1, score=1.0) : même ordre d'addition f32.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact, oracle CPU f32) : produits en
    // fma() explicites, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // coupée ; le mono et la vérification en lignes rendent les mêmes bits.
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
    // Conserver ce stride de 8 maintient exactement le même arbre simd_sum.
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

// qmv u3 gs64 en R lignes (vérification spéculative à M petit) : les packs, les
// échelles et les biais d'un bloc sont lus une fois pour les R lignes au lieu
// d'une fois par ligne (qmv répliqué). Pour chaque (ligne, sortie), la suite
// d'opérations flottantes est celle de `affine_qmv_fast_aligned_u3_gs64_f32`
// (mêmes `xt`, mêmes sommes, même ordre, même arbre simd_sum) ; l'égalité au bit
// avec le qmv mono est vérifiée par `qmv_rows_match_mono_bitwise`.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact, oracle CPU f32) : produits en
    // fma() explicites, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // coupée ; le mono et la vérification en lignes rendent les mêmes bits.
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

// NOTE: MLX compacte huit codes u5 sur cinq octets LSB-first sans padding.
// Les codes à cheval sur deux u32 doivent conserver leurs bits de poids fort.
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

// Quatre sorties par SIMD, seize ou trente-deux codes contigus par lane.
// Les vecteurs packed acceptent un offset Metal aligné sur 4 octets.
// Un groupe de 64 partage scale/bias entre deux ou quatre lanes ; lhs sert aux
// quatre sorties. Le chemin 32 codes utilise des packed_uint4 alignés sur 4.
// Comme u4, on somme les codes avant l'affine : l'association f32 diffère du
// chemin scalaire, mais reste identique entre mono et multi-lignes.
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

// qmv aligné u5/u6 en R lignes (vérification spéculative à M petit) : mots,
// échelles et biais d'un pas sont lus une fois pour les R lignes. Pour chaque
// (ligne, sortie), mêmes opérations et même ordre que `affine_qmv_aligned_u56`,
// d'où les mêmes bits que le qmv mono (`qmv_rows_match_mono_bitwise`).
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

// Quatre lignes du qmv aligné u5/u6 réduites, pour les épilogues fusionnés
// du code predictor TTS. Même boucle et mêmes associations que
// `affine_qmv_aligned_u56` : chaque ligne vaut au bit près celle du qmv seul.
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

// gate + up + SwiGLU en un dispatch (u6 gs64, lignes alignées) : les deux qmv
// sont ceux de `affine_qmv_fast_aligned_u6_gs64_f32` et l'activation reprend
// `swiglu_f32` à l'identique.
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

// qmv u6 gs64 aligné suivi de l'addition résiduelle : même somme que
// `weighted_sum_add_topk_f32` avec un score unique de 1.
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

// q, k et v en un dispatch (u6 gs64 aligné, trois poids non concaténés) :
// les bornes `split` sont multiples de 8, chaque threadgroup relève donc d'une
// seule projection et calcule ses lignes comme le qmv aligné seul.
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

// Porté depuis reti, crates/saragossa/src/kernels.metal (même auteur).
// QMM u6 gs64 : variante BATCHÉE du qmv u6. Le qmv traite une ligne d'entrée par
// dispatch, donc un prefill de N lignes relit N fois tous les poids — sur le
// talker Qwen3-TTS (dense, u6), c'était le poste dominant. Ici chaque thread
// déquantifie un poids UNE fois et l'applique à toutes les lignes du lot, ce qui
// amortit la lecture mémoire, de loin le coût dominant.
//
// Le lot est plafonné à U6_QMM_MAX_BATCH lignes par dispatch ; l'hôte découpe
// au-delà. L'ordre d'accumulation est identique au qmv (mêmes colonnes par
// thread, même simd_sum) du qmv scalaire. Le qmv aligné u6 regroupe désormais
// seize produits : en vérification stricte, l'hôte réplique ce qmv aligné.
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
    // Accumulateurs en registres NOMMÉS : un tableau indexé dynamiquement partirait
    // en mémoire locale et annulerait le gain.
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const device float* x = lhs + batch_base * in_dim;

    // scale/bias ne changent que tous les 64 éléments ; comme `col` avance de 32,
    // ils sont constants sur deux itérations. Les recharger à chaque tour ajoutait
    // deux lectures par poids pour deux flops utiles.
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
        // Déquantification faite UNE fois, réutilisée par toutes les lignes du lot.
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

// Cas oQ Qwen3.6/MoE : shared_expert_gate = une seule sortie u8 gs64
// (1x2048). Le qmv u8 rapide historique exige out_dim % 8 == 0, donc ce poids
// retombe sinon sur le kernel generique. Celui-ci garde exactement le meme
// dequant u8 gs64 que `affine_qmv_fast_aligned_u8_gs64_f32`, mais avec un seul
// simdgroup et une seule reduction scalaire.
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

// qmm petit-M (M=2) 8-bit : variante de `affine_qmv_fast_aligned_u8` traitant
// DEUX lignes d'activation, le mot de poids étant lu UNE fois et réutilisé pour
// les 2 lignes (accumulateurs r0/r1 disjoints, même ordre d'accumulation par
// ligne que le qmv u8 → sortie bit-identique à 2 appels). Pour le duo
// light-batch sur les modèles DWQ (attention/LA/lm_head en 8-bit gs64).
// lhs = [2, in_dim] ; out = [2, out_dim] ; dims = [out_dim, in_dim, packed_cols, groups].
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

// Variantes oQ8 gs128 : meme packing u8 que gs64, mais une scale/bias couvre
// 128 valeurs au lieu de 64. Le groupe intra-bloc devient position/128, et le
// curseur scales/biases avance de 512/128 groupes par bloc.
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
    // N est multiple de 8, mais une tuile TG128/TG256 couvre 16/32 lignes.
    // Ne pas lire les blocs voisins quand le poids est une vue d'un concat.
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
    // N est multiple de 8, mais une tuile TG128/TG256 couvre 16/32 lignes.
    // Ne pas lire les blocs voisins quand le poids est une vue d'un concat.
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
    // N est multiple de 8, mais une tuile TG128/TG256 couvre 16/32 lignes.
    // Ne pas lire les blocs voisins quand le poids est une vue d'un concat.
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
    // N est multiple de 8, mais une tuile TG128/TG256 couvre 16/32 lignes.
    // Ne pas lire les blocs voisins quand le poids est une vue d'un concat.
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

// qmm petit-M (M=2) : variante de `affine_qmv_fast_aligned` traitant DEUX lignes
// d'activation à la fois, le poids étant lu UNE SEULE FOIS par mot et réutilisé
// pour les 2 lignes → V_batch ≈ 1.1·D (cf. ÉTAPE 1). Sortie bit-identique à 2
// appels de l'aligned. Pour le verify spéculatif MTP (depth-1, M=K+1=2).
// lhs = [2, in_dim] ; out = [2, out_dim] ; dims = [out_dim, in_dim, packed_cols, groups].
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact, oracle CPU f32) : produits en
    // fma() explicites, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // coupée ; le mono et la vérification en lignes rendent les mêmes bits.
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

// Variante à ROWS=8 lignes de `affine_qmm2_fast_aligned_u4_gs64_f32` : un
// threadgroup traite 8 lignes de lhs (tile.x) pour 8 lignes de poids (tile.y),
// les poids d'un bloc sont décodés une fois puis appliqués aux 8 lignes. Même
// ordre d'accumulation que le qmv, résultats à quelques ULP près. Les
// lignes au-delà de `batch` (dernier bloc partiel) sont ignorées.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact, oracle CPU f32) : produits en
    // fma() explicites, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // coupée ; le mono et la vérification en lignes rendent les mêmes bits.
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
    // Les lignes de lhs au-delà de `batch` recalculent la dernière ligne valide
    // (coût du seul bloc partiel), leurs résultats ne sont pas écrits.
    const uint last_row = rows_here - 1u;
    for (uint k = 0u; k < in_dim; k += block_size) {
        // 4 lignes de poids × 4 mots de 16 bits : lus une fois, gardés en registres.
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
    // NOTE: le tanh fast-math passe par exp(2x) et déborde en NaN dès inner≈44
    // (les grosses activations Gemma poussent inner≈4690). On sature l'argument :
    // tanh(±20)=±1 exactement en f32, comme la référence CPU f32::tanh saturante.
    out[gid] = (0.5f * g * (1.0f + tanh(clamp(inner, -20.0f, 20.0f)))) * up[gid];
}

// Désinterleave la projection q_proj batchée `[seq, 2*q_dim]` (layout par tête
// `[q_head | gate_head]`, `start = head*2*head_dim`) en `q [seq, q_dim]` et
// `gate [seq, q_dim]`. Version BATCHÉE (seq rows) de `split_q_gate_f32` (decode).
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

// Gate de sortie batché : `out[i] = ctx[i] * sigmoid(gate[i])` sur `seq*q_dim`.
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

// Flash-Next (`qwen4_exp`) : normalisation l2 des têtes q/k, `x/√(Σx²+ε)`, ε non
// mis à l'échelle (transformers `l2norm`), au lieu de l'unité RMS `x/√(Σx²/d+ε)`.
// q reçoit ensuite `scales.x = d^-½`, k `scales.y = 1`. Gates β/decay inchangées.
// NOTE: ε vaut 1e-6 en dur, comme `l2norm` de transformers, et non `rms_eps`
// de la config : le transmettre changerait la valeur de référence.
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

// Brick #8 prefill : conv causale 4-tap BATCHÉE — token t lit sa fenêtre [t-3..t]
// depuis la séquence qkv (ou conv_state initial pour t<3), sans update séquentiel de
// conv_state. Sortie byte-identique au per-token. (L'update de conv_state aux 3
// derniers tokens est fait par linear_attn_conv_state_finalize_f32.)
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

// Variante arbre (vérification DFlash) : le tap `k` lit l'ancêtre à distance
// `3 − k` du token (lui-même, parent, grand-parent…) ; au-delà de la racine,
// l'état conv initial comme pour `token < 3`. `tree` = [parents…, profondeurs…]
// sur `batch` lignes. Une chaîne (parent = ligne − 1) relit `token − 3 + k` :
// mêmes valeurs, même ordre d'accumulation.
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

// Conv/normes/gates batchés d'un arbre de vérification : copie du kernel
// `linear_attn_conv_norm_gates_k4_dk128_batch_f32` (laissé intact) aux taps
// conv près, lus le long des parents.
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
    // (foulée des lignes qkv, foulée des lignes beta/gate) : conv_dim et
    // value_heads en prefill, lignes concaténées qkv+z et beta+gate en vérification.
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

// Fait glisser conv_state de `batch` tokens : fenêtre des 3 derniers tokens de la
// séquence, les tokens négatifs venant de l'état d'entrée. `in_place` (dims.w) lit
// l'état dans state_out même (chaque thread lit ses trois valeurs avant d'écrire) ;
// sinon state_in est l'état initial et state_out une capture (vérification MTP).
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

// Fenêtre conv après la ligne `dims.y` d'un arbre de vérification : ses trois
// derniers taps (grand-parent, parent, elle-même) en suivant les parents, l'état
// d'entrée au-delà de la racine. `tree` = [parents…, profondeurs…] sur `dims.w`
// lignes. Pour une chaîne : `linear_attn_conv_state_shift_f32` à `batch = ligne + 1`.
kernel void linear_attn_conv_state_tree_f32(
    device const float* qkv [[buffer(0)]],
    device const float* state_in [[buffer(1)]],
    device float* state_out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // (conv_dim, ligne, qkv_stride, lignes)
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
    // NOTE: contraction FMA coupée : mono et variantes en lignes ou en arbre
    // rendent les mêmes bits (rows_exact.rs). En fast-math, le compilateur
    // contracte différemment le même source selon le kernel.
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
    // NOTE: contraction FMA coupée : mono et variantes en lignes ou en arbre
    // rendent les mêmes bits (rows_exact.rs). En fast-math, le compilateur
    // contracte différemment le même source selon le kernel.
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
    // NOTE: contraction FMA coupée : mono et variantes en lignes ou en arbre
    // rendent les mêmes bits (rows_exact.rs). En fast-math, le compilateur
    // contracte différemment le même source selon le kernel.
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

// Lignes réservées dans le journal du scan : 8 captures + la ligne finale en
// chaîne, jusqu'à 16 lignes d'un arbre de vérification DFlash (B ≤ 15).
constant constexpr uint LINEAR_ATTN_JOURNAL_ROWS = 16u;

// Variante du kernel précédent qui écrit aussi l'état SSM après chaque pas `t <
// capture_count` dans `capture_t` (vérification en lignes : états intermédiaires
// pour le rollback), au lieu d'un dispatch delta par ligne suivi d'une copie
// d'état par capture. Même arithmétique, même ordre : y et état finaux identiques.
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
    // NOTE: contraction FMA coupée : mono et variantes en lignes ou en arbre
    // rendent les mêmes bits (rows_exact.rs). En fast-math, le compilateur
    // contracte différemment le même source selon le kernel.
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
    // Mode journal : état d'entrée dans `capture_0`, puis delta/k/decay de chaque pas
    // dans `capture_1` ; `linear_attn_gated_delta_replay_dk128_tg4_f32` reconstruit
    // l'état d'un pas au rollback (2 écritures d'état par couche au lieu de 8). k est
    // recopié par tête de valeur : le replay n'a pas besoin du facteur GQA. Disposition
    // à pas fixe (LINEAR_ATTN_JOURNAL_ROWS lignes) : le replay ne dépend pas du nombre de pas du scan.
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

// Scan gated-delta d'un arbre de vérification (DFlash) : la ligne `t` part de
// l'état de son parent (`parents[t]`, l'état d'entrée pour la racine) au lieu de
// la ligne `t − 1`. Même arithmétique et même ordre que le kernel précédent le
// long de chaque chemin : une chaîne redonne ses `y` et son journal bit à bit.
// États des lignes en mémoire thread (`LINEAR_ATTN_JOURNAL_ROWS` × 4 floats).
// Écrit `y` et le journal delta/k/decay de chaque ligne (même disposition) ;
// l'état d'entrée reste intact : le rollback rejoue le chemin accepté depuis lui.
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
    // NOTE: contraction FMA coupée : mono et variantes en lignes ou en arbre
    // rendent les mêmes bits (rows_exact.rs). En fast-math, le compilateur
    // contracte différemment le même source selon le kernel.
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

// Rollback du mode journal : repart de l'état d'entrée (`initial`) et rejoue
// `S *= d ; S += delta·k` sur `steps` pas avec le journal du kernel précédent. Même
// arithmétique, même ordre et mêmes valeurs que le scan : état bit-identique à la
// capture du pas `steps - 1`. `rows[t]` donne la ligne du journal du pas `t` :
// `0..steps` en chaîne, le chemin accepté (racine comprise) pour un arbre, dont
// l'état d'entrée est l'état lui-même (`initial` = `ssm_state`, chaque thread lit
// ses quatre valeurs avant de les écrire).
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
    // NOTE: contraction FMA coupée : mono et variantes en lignes ou en arbre
    // rendent les mêmes bits (rows_exact.rs). En fast-math, le compilateur
    // contracte différemment le même source selon le kernel.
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
    // NOTE: contraction FMA coupée : mono et variantes en lignes ou en arbre
    // rendent les mêmes bits (rows_exact.rs). En fast-math, le compilateur
    // contracte différemment le même source selon le kernel.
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
    // NOTE: contraction FMA coupée : mono et variantes en lignes ou en arbre
    // rendent les mêmes bits (rows_exact.rs). En fast-math, le compilateur
    // contracte différemment le même source selon le kernel.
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
    // NOTE: contraction FMA coupée : mono et variantes en lignes ou en arbre
    // rendent les mêmes bits (rows_exact.rs). En fast-math, le compilateur
    // contracte différemment le même source selon le kernel.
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
    // NOTE: contraction FMA coupée : mono et variantes en lignes ou en arbre
    // rendent les mêmes bits (rows_exact.rs). En fast-math, le compilateur
    // contracte différemment le même source selon le kernel.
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

// Flash-Next (`output_gate_type = sigmoid`) : `y·rsqrt(mean(y²)+ε)·w·σ(z)`, gain `w`
// direct comme la variante SiLU.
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
    // NOTE: contraction FMA coupée : mono et variantes en lignes ou en arbre
    // rendent les mêmes bits (rows_exact.rs). En fast-math, le compilateur
    // contracte différemment le même source selon le kernel.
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

// Brick #8 prefill : variante BATCHÉE (grid.y = token) du rms-gate dv128. Élimine la
// boucle per-token du prefill linéaire (1 dispatch au lieu de `batch`). Élément-par-
// token indépendant → sortie byte-identique au per-token. value_head_dim=128 requis.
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
    // NOTE: contraction FMA coupée : mono et variantes en lignes ou en arbre
    // rendent les mêmes bits (rows_exact.rs). En fast-math, le compilateur
    // contracte différemment le même source selon le kernel.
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

    // Bitstream MLX dès que 32 % bits != 0 (u3, u6) ; sinon lanes alignées.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact, oracle CPU f32) : produits en
    // fma() explicites, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // coupée ; le mono et la vérification en lignes rendent les mêmes bits.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact, oracle CPU f32) : produits en
    // fma() explicites, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // coupée ; le mono et la vérification en lignes rendent les mêmes bits.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact, oracle CPU f32) : produits en
    // fma() explicites, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // coupée ; le mono et la vérification en lignes rendent les mêmes bits.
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

// Variante NON-gather, batch=1 du fusé gate+up+swiglu : fond les deux QMV
// (gate_proj, up_proj) du SHARED-expert et le swiglu en UN dispatch. Calque exact
// de `affine_qmv_fast_u4_gs64_f32` (single-row, 2 simdgroups × 4 lignes) mais avec
// deux poids 4-bit gs64 et la fusion swiglu en sortie. Exige in_dim % 512 == 0.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact, oracle CPU f32) : produits en
    // fma() explicites, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // coupée ; le mono et la vérification en lignes rendent les mêmes bits.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact, oracle CPU f32) : produits en
    // fma() explicites, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // coupée ; le mono et la vérification en lignes rendent les mêmes bits.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact) : contraction coupée, comme
    // le qmv et le miroir `rms_norm_simd_rows_f32` de la vérification en lignes.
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
    // Tous les simdgroups participent à la barrière, même sans ligne valide.
    // Les lectures de poids et les écritures sont masquées par out_dim.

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
        // NOTE: prologue rms seul sous contraction coupée, comme son miroir en lignes
        // (`rms_norm_simd*_rows_f32`) : `sumsq` et `sumsq / dim + eps` y rendent les
        // mêmes bits. La boucle quantifiée garde sa contraction implicite.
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
        // NOTE: prologue rms seul sous contraction coupée, comme son miroir en lignes
        // (`rms_norm_simd*_rows_f32`) : `sumsq` et `sumsq / dim + eps` y rendent les
        // mêmes bits. La boucle quantifiée garde sa contraction implicite.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact) : contraction coupée, comme
    // le qmv et le miroir `rms_norm_simd_rows_f32` de la vérification en lignes.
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
    // Tous les simdgroups participent à la barrière, même sans ligne valide.
    // Les lectures de poids et les écritures sont masquées par out_dim.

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
    // Tous les simdgroups participent à la barrière, même sans ligne valide.
    // Les lectures de poids et les écritures sont masquées par out_dim.

    threadgroup float inv_rms_shared;
    float sumsq = 0.0f;
    if (simd_gid == 0u) {
        // NOTE: prologue rms seul sous contraction coupée, comme son miroir en lignes
        // (`rms_norm_simd*_rows_f32`) : `sumsq` et `sumsq / dim + eps` y rendent les
        // mêmes bits. La boucle quantifiée garde sa contraction implicite.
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
        // NOTE: prologue rms seul sous contraction coupée, comme son miroir en lignes
        // (`rms_norm_simd*_rows_f32`) : `sumsq` et `sumsq / dim + eps` y rendent les
        // mêmes bits. La boucle quantifiée garde sa contraction implicite.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact) : contraction coupée, comme
    // le qmv et le miroir `rms_norm_simd_rows_f32` de la vérification en lignes.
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
    // NOTE: contrat du qmv u4 gs64 (O1 rows_exact, oracle CPU f32) : produits en
    // fma() explicites, `r = fma(scale, accum, fma(sum, bias, r))`, contraction
    // coupée ; le mono et la vérification en lignes rendent les mêmes bits.
    #pragma METAL fp contract(off)
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint row_base = tile.y * 8u + simd_gid * 4u;
    // Tous les simdgroups participent à la barrière, même sans ligne valide.
    // Les lectures de poids et les écritures sont masquées par out_dim.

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
        // Expert partagé fusionné (vérification en lignes) : même expression
        // que `weighted_sum_add_shared_topk_f32`, ligne par ligne, pour un
        // seul dispatch au lieu de somme + `add_sigmoid_scaled_rows`.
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

// Copie `cols` colonnes de chaque ligne d'une matrice au pas `src_stride`
// vers une matrice contiguë : sépare les blocs d'une sortie de projections
// concaténées (K|V du semis MTP).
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

// rms_norm multi-rows reproduisant BIT-À-BIT le prologue rms des kernels
// fusionnés (`affine_qmv_rms_fast`, `affine_qkv_split_rms_qmv_fast`) : même
// partition (1 simdgroup, 16 valeurs consécutives par thread, blocs de 512),
// même ordre d'accumulation séquentiel par thread, même `simd_sum`, même
// expression de normalisation `x * inv_rms * gamma`. Permet de dé-fusionner
// rms+qmv en rms_simd → qmm2 sans changer un bit (chemin duo light-batch).
// Préconditions : `dim % 512 == 0` (mêmes gates que les kernels fusionnés),
// threadgroup de 32 threads, 1 threadgroup par row.
kernel void rms_norm_simd_rows_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    // NOTE: miroir en lignes des prologues rms fusionnés, sous la même contraction
    // coupée qu'eux : `sumsq` et `sumsq / dim + eps` sont les seuls candidats à une
    // contraction (le produit `x * inv_rms * gamma` n'a pas d'addition).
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
    // NOTE: miroir en lignes des prologues rms fusionnés, sous la même contraction
    // coupée qu'eux : `sumsq` et `sumsq / dim + eps` sont les seuls candidats à une
    // contraction (le produit `x * inv_rms * gamma` n'a pas d'addition).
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

// `out_stride` (= `dim` en général) laisse deux appels remplir les deux
// moitiés d'une concaténation par lignes (semis MTP) sans copie.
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

// LayerNorm Whisper (moyenne + variance + weight + biais), une ligne par
// threadgroup. Reproduit `norm.rs::layer_norm` (deux réductions : moyenne puis
// variance ; `1/sqrt(var+eps)`, PAS rsqrt, pour coller à la CPU). Le seul écart
// possible vs CPU = l'ordre de réduction (arbre vs séquentiel) ≈ 1e-7.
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

// Fusion résiduel + LayerNorm : `summed = left + right` (nouveau h) puis
// `normed = LayerNorm(summed)`. Évite un aller-retour dans le chemin résident.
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

// GELU exact Whisper/HF : `0.5·x·(1+erf(x/√2))`, erf approximé par le MÊME
// polynôme Abramowitz-Stegun 7.1.26 que `activation.rs::gelu_scalar` (élément par
// élément ⇒ pas de réduction ; seuls `exp`/`sqrt` Metal vs Rust peuvent différer
// au dernier ULP).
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

// Ajoute le biais ligne à ligne (épilogue des projections Whisper), in-place.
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

// im2col conv1d Whisper : déplie `input [frames, in_ch]` (frames-major) en
// `output [out_frames, in_ch·kernel]` (colonne = in_ch·kernel + k, alignée sur le
// layout poids `[out, in_ch, k]`), padding zéro. Le GEMM tuilé qui suit calcule
// alors le conv1d exactement. `t_in = t_out·stride + k − padding`.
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

// Attention single-query Whisper (decode) : la requête `q [dim]` attend tout le
// KV `[len, dim]` (self caché OU cross statique), une tête par threadgroup.
// Reproduit `whisper/decoder.rs::single_query_attention` au plus près : dot
// par-clé séquentiel (= CPU), max EXACT (ordre-indépendant), contexte sommé
// par-clé séquentiel avec `/denom` par terme (= CPU). Seuls le `denom` (réduction
// arbre) et `exp` (ULP Metal) diffèrent ≈ 1e-7.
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

// Attention single-query Whisper, variante vector/online softmax pour le cross
// decode large-v3-turbo (`head_dim=64`). Adaptée de l'algorithme MLX
// `sdpa_vector` (MIT) au layout reti `[len, heads*64]`.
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

// RoPE rotate-half en place sur `[seq, heads * head_dim]`, sans normalisation
// (encodeur de diarisation Nemotron). Un thread par paire (i, i + head_dim/2) :
// chaque thread lit puis écrit ses deux coordonnées, d'où l'écriture en place sûre.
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
    // Gemma proportional sépare les partenaires sur la tête entière ;
    // Qwen partiel conserve la demi-tranche rotative.
    const uint pair_offset = uint(params.z) / 2u;
    for (uint col = tid; col < head_dim; col += 256u) {
        float value = input[start + col] * inv_rms * weight[col];
        if (col < pairs || (col >= pair_offset && col < pair_offset + pairs)) {
            // Les fréquences hôte partagent les arrondis f32 de la référence CPU.
            const uint pair = (col < pair_offset) ? col : (col - pair_offset);
            // params.w : position absolue de la première ligne (prefill par morceaux).
            // pos + offset < 2^24 conserve l’identité des positions f32 avec le decode.
            const float angle = (float(pos) + params.w) * inv_freq[pair];
            const float c = precise::cos(angle);
            const float s = precise::sin(angle);
            const float first = input[start + pair] * inv_rms * weight[pair];
            const float second = input[start + pair + pair_offset] * inv_rms * weight[pair + pair_offset];
            // Fast-math peut contracter first*c - second*s en FMA ;
            // cet écart est admis sous la porte CPU de 1e-5.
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
    // Contrat hôte Qwen : 64 dimensions rotatives, partenaires à +32.
    const uint pair_offset = uint(params.z) / 2u;
    // input et out peuvent être le même buffer. Figer les deux partenaires
    // avant toute écriture, y compris lorsqu'ils sont dans deux SIMD-groups.
    normalized[tid] = input[start + tid] * inv_rms * weight[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col = tid; col < head_dim; col += 256u) {
        float value = normalized[col];
        if (col < pairs || (col >= pair_offset && col < pair_offset + pairs)) {
            // Les fréquences hôte partagent les arrondis f32 de la référence CPU.
            const uint pair = (col < pair_offset) ? col : (col - pair_offset);
            // Le binding est déjà décalé au premier rang du morceau.
            const uint axis = (pair % 3u == 1u && pair < 33u) ? 1u :
                ((pair % 3u == 2u && pair < 30u) ? 2u : 0u);
            const float angle = float(positions[3u * pos + axis]) * inv_freq[pair];
            const float c = precise::cos(angle);
            const float s = precise::sin(angle);
            const float first = normalized[pair];
            const float second = normalized[pair + pair_offset];
            // Fast-math peut contracter first*c - second*s en FMA ;
            // cet écart est admis sous la porte CPU de 1e-5.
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

// Variante « moyenne » du prefill causal : même arithmétique que le kernel court
// mais scores[2048] en mémoire threadgroup. Elle couvre les prompts usuels sans
// les trois passes de recalcul du kernel long, tout en gardant l'ordre exact :
// dot réduit en arbre, max/somme séquentiels 0..=pos, normalisation avant V.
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

// Variante « longue » du prefill causal : lève le plafond seq > 256 de
// `causal_attention_prefill_f32` (qui sortait SANS écrire, laissant l'attention à
// zéro/déchet au-delà de 256 positions) tout en restant BYTE-IDENTIQUE. Le score
// de chaque ligne est RECALCULÉ à chaque passe (max, somme, sortie) au lieu d'être
// stocké dans un `scores[256]` : arithmétique inchangée (dot réduit en arbre,
// max/somme séquentiels dans l'ordre 0..=pos, normalisation avant le produit V),
// mais mémoire threadgroup en O(head_dim) → seq non borné. Exige head_dim <= 256
// (vrai pour tous les modèles résidents : head_dim = 128).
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

    // Passe 1 : maximum des scores (ordre 0..=pos), score recalculé en arbre.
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

    // Passe 2 : somme des exponentielles (même ordre), score recalculé.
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

    // Passe 3 : sortie = Σ (exp(score-max) * inv_sum) * v, une colonne par thread.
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

// Extension d512 isolée : préserver le kernel historique pour d <= 256.
// Deux colonnes par thread, scores arrondis comme dans le kernel mid.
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

    // Passe 1 : maximum des scores (ordre 0..=pos), score recalculé en arbre.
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

    // Passe 2 : somme des exponentielles (même ordre), score recalculé.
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
        // Le mid stocke le score avant la soustraction : ne pas contracter
        // score - max_score en FMA.
        volatile float score = partial[0] * scale;
        sum += exp(score - max_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    // Passe 3 : deux colonnes indépendantes par thread pour les têtes d512.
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
        // Même frontière d’arrondi que le poids normalisé stocké par mid.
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

// Variantes sliding-window du prefill causal. Elles restent séparées des
// kernels historiques afin que les chemins Qwen et Gemma globaux conservent
// strictement leur code et leur ordre arithmétique.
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

// D-PLONG-B : variante longue opt-in pour les modèles 27B/30B. Une simdgroup
// calcule une requête causale complète (position, q_head) avec online-softmax :
// Q/K/V ont déjà reçu RMSNorm+RoPE côté encodeur Rust. L'ordre de réduction
// change par rapport au fallback long byte-identique, donc le dispatch reste
// strictement gaté par SARAGOSSA_RUST_PREFILL_ATTN_BATCH_LONG.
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

// Attention prefill avec sinks appris (flint, `softmax_offset`). Kernel
// distinct : les attentions prefill sans sink (Qwen, Gemma) restent inchangées.
// Une simdgroup calcule une requête (position, tête Q) en softmax en ligne,
// amorcé par le sink (max = sink, somme = e^0 = 1) : le sink compte dans le
// max et UNE fois au dénominateur, sans valeur, comme `attention_probs_in_place`.
// `dims[4]` = fenêtre : 0 pour le masque causal plein, sinon les `window`
// dernières positions, courante comprise. `dims[5]` = décalage des requêtes
// (morceau ou préfixe prolongé) : la requête locale `pos` est à la position
// absolue `q_off + pos`, qui indexe K/V, causalité et fenêtre ; Q et la sortie
// restent indexés localement. Le corps reprend l'arithmétique de
// `causal_attention_prefill_batch_long_d128_f32` (QK constant, fast::exp,
// inverse multiplié) : un sink neutre sans fenêtre rend ses octets en d128, ce
// que vérifie un test.
// `KV` : `float`, ou `bfloat` pour un K/V de prefill stocké en bf16 ; la
// conversion `float(bfloat)` est exacte et le calcul reste en f32.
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

// Jumeau du précédent pour un K/V de prefill stocké en bf16 (flint au-delà du
// seuil de stockage) : Q, sortie et sinks restent f32.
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

// Variante 35B d256 GQA8x4 : meme ordre online-softmax par requete que
// le kernel d256 precedent, mais un threadgroup calcule 4 positions
// consecutives. Chaque ligne K/V est chargee une fois pour 8 tetes Q et
// 4 positions Q.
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

    // Score row-parallèle : chaque thread traite un sous-ensemble de lignes KV et
    // calcule le dot COMPLET (head_dim) sans barrière. L'ancien kernel réduisait
    // chaque score sur 256 threads (8 barrières) × seq lignes → ~12 k barrières
    // par threadgroup (30 k threadgroups × 32 couches). Max/sum du softmax = UNE
    // réduction parallèle chacune (et non une boucle sérielle de seq).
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
        // Un slot vide ne doit jamais devenir un indice de gather hors bornes.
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
            // Un slot vide ne doit jamais devenir un indice de gather hors bornes.
            indices[slot] = (partial_indices[slot] < count) ? partial_indices[slot] : 0u;
            scores[slot] = (partial_indices[slot] < count) ? exp(partial_values[slot] - max_value) / denom : 0.0f;
        }
    }
}

// Routage sigmoïde flint : jumeau de `topk_softmax_f32`. La sélection porte
// sur `sigmoid(logit)` et non sur le logit, pour départager comme l'oracle CPU
// (`sigmoid_top_weights`) les scores saturés à 1,0 en f32 ; le poids est le
// score divisé par la somme des scores retenus (+1e-20, référence SGLang).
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
            // Un slot vide ne doit jamais devenir un indice de gather hors bornes.
            indices[slot] = (partial_indices[slot] < count) ? partial_indices[slot] : 0u;
            scores[slot] = (partial_indices[slot] < count) ? partial_values[slot] / denom : 0.0f;
        }
    }
}

// Top-k softmax pour 256 < experts ≤ 1024 et top-k ≤ 16 (Flash-Next : 512 /
// top-10) : un thread par logit, `topk` tours d'argmax par réductions simd puis
// threadgroup. Même sélection, même ordre (logit décroissant, indice
// croissant) et même softmax restreint que `topk_softmax_f32` : sorties
// identiques bit à bit (test `topk_softmax_wide_matches_parallel_bitwise`).
// NOTE: suppose 1024 threads par threadgroup et des simdgroups de 32 lanes
// (`tg_values[32]`) ; l'encodeur vérifie la capacité du pipeline avant dispatch.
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
    // Sentinelle de `topk_softmax_f32` : un logit qui ne la bat pas n'est jamais retenu.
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
            // Un slot vide ne doit jamais devenir un indice de gather hors bornes.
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
            // Un slot vide ne doit jamais devenir un indice de gather hors bornes.
            indices[slot] = (partial_indices[slot] < count) ? partial_indices[slot] : 0u;
            scores[slot] = (partial_indices[slot] < count) ? exp(partial_values[slot] - max_value) / denom : 0.0f;
        }
    }
}

// Top-k 8 parmi 256 en lignes de la vérification MoE : une ligne par
// threadgroup, corps identique à `topk8_softmax_256_f32` (même départage
// `topk_better`, même softmax) pour que chaque ligne reproduise le pas
// mono-ligne. NOTE: copie volontaire, le kernel mono reste intouché ; toute
// modification de l'un doit être reportée sur l'autre (test bit à bit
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
            // Un slot vide ne doit jamais devenir un indice de gather hors bornes.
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
        // Un slot vide ne doit jamais devenir un indice de gather hors bornes.
        indices[row_topk + slot] = (best_indices[slot] < count) ? best_indices[slot] : 0u;
        scores[row_topk + slot] = (best_indices[slot] < count) ? exp(best_values[slot] - max_value) / denom : 0.0f;
    }
}

// Routage sigmoïde flint en lignes (prefill) : jumeau de `topk_softmax_rows_f32`.
// Sélection sur `sigmoid(logit)`, égalités départagées par l'indice le plus
// petit comme le tri stable de l'oracle CPU (`sigmoid_top_weights`) ; poids =
// score / (somme des scores retenus + 1e-20).
// NOTE: la bibliothèque est compilée en fast-math : `exp` y diffère de
// quelques ulp de `f32::exp`, donc deux experts quasi à égalité peuvent
// s'inverser par rapport au CPU (dérive acceptée, cf. le test réel flint).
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
        // Un slot vide ne doit jamais devenir un indice de gather hors bornes.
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
    // Repli de `sample_topk_scan_*` : 0 quand le balayage a déjà tiré.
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

// Sélection top-k par balayage simdgroup, même résultat que
// `sample_topk_blocks_f32` + `sample_topk_finalize_f32` quand chaque logit
// (après softcap) est fini et > -FLT_MAX : `topk_better` est alors un ordre
// strict total, et le top-k global trié est unique. Sinon (NaN, ±inf,
// -FLT_MAX), un drapeau rend la main au chemin historique, dont les
// sentinelles -FLT_MAX et les comparaisons NaN fixent le résultat.
// Tests en bits : fast-math peut supposer l'absence de NaN et d'infinis.
static inline bool sample_scan_irregular(float value) {
    const uint bits = as_type<uint>(value);
    return (bits & 0x7fffffffu) >= 0x7f800000u || bits == 0xff7fffffu;
}

// Meilleur couple de la simdgroup selon `topk_better`, valeur exacte du
// gagnant (zéro signé compris) et sa voie.
static inline void sample_scan_pick(
    float value, uint index, uint lane,
    thread float& win_value, thread uint& win_index, thread uint& win_lane
) {
    const float best = simd_max(value);
    win_index = simd_min(value == best ? index : 0xffffffffu);
    win_lane = simd_min((value == best && index == win_index) ? lane : 32u);
    win_value = simd_shuffle(value, ushort(min(win_lane, 31u)));
}

// 1024 threads, 8 logits chacun : top-k trié par simdgroup (256 logits),
// puis fusion des 32 listes dans la simdgroup 0. Sortie : `topk` couples
// par groupe, un drapeau d'irrégularité par simdgroup.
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

// Une simdgroup : fusion des listes de groupes puis tirage, même queue que
// `sample_topk_finalize_f32`. `run_fallback[0]` vaut 1 si un logit est
// irrégulier : le tirage revient alors aux kernels historiques.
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

// Argmax greedy du talker TTS (cb0). Réplique EXACTEMENT `greedy_talker_token`
// (CPU) : (1) supprime la plage [suppress_start, count) SAUF `eos` ; (2) quantifie
// les valeurs finies par floor(x*4)/4 (granularité tie-break MLX, `mlx_greedy_logit`)
// et laisse les non-finies telles quelles ; (3) argmax tie-break index le plus bas.
// Un seul threadgroup (vocab talker = 3072), grid-stride sur 256 threads. `floor`
// et le scale par 4/0.25 sont exacts en IEEE754 → bit-identique au CPU.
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
// qmv-T u4 gs64 : vérification en R lignes exacte, mode strict opt-in.
// Chaque ligne suit le contrat du qmv mono (`affine_qmv_fast_aligned_u4_gs64_f32`) :
// `xt` (x, x/16, x/256, x/4096) et `sum` par voie et par bloc de 512, chaîne de
// 16 fma par sortie, `r = fma(scale, accum, fma(sum, bias, r))`, `simd_sum`.
// `xt` et `sum` sont calculés une fois par ligne et par bloc au lieu d'une fois
// par sortie ; les poids sont masqués et convertis une fois pour les R lignes.
// Deux sorties par simdgroup. `xt` est rangé en float4 `[ligne][bloc][quart][voie]`
// pour des lectures contiguës entre voies.
// ---------------------------------------------------------------------------

// Prep device : une tâche = (ligne, voie d'un bloc) -> 4 float4 de `xt` et sa somme.
kernel void affine_qmvt_prep_u4_gs64_f32(
    device const float* lhs [[buffer(0)]],
    device float4* xt_out [[buffer(1)]],
    device float* sum_out [[buffer(2)]],
    constant uint2& shape [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    // NOTE: même contrat que le qmv mono (O1 rows_exact) : contraction coupée.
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

// Variante device : lit `xt`/`sum` préparés par `affine_qmvt_prep_u4_gs64_f32`.
// Deux simdgroups par threadgroup, deux sorties chacun.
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
    // NOTE: même contrat que le qmv mono (O1 rows_exact) : contraction coupée.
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

// Variante threadgroup : `xt`/`sum` préparés en coopération par les S
// simdgroups dans la mémoire threadgroup, bloc par bloc, sans retour anticipé.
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
    // NOTE: même contrat que le qmv mono (O1 rows_exact) : contraction coupée.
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
        // Synchronisation avant que le bloc suivant réécrive `txt`.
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
// R = 16 : variante device seule ; `txt` threadgroup (R × 2176 octets) dépasserait 32 Ko.
QMVT_DEV(16)

// Sépare `[seq, 3 * d]` (q, k, v côte à côte par ligne, sortie du GEMM `[3d, d]`
// fusionné) en trois buffers `[seq, d]`. Un thread par élément de sortie : copie
// exacte, donc aucun écart numérique par rapport aux projections séparées.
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
