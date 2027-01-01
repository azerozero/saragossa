// NOTE: OB = 4 output rows per simdgroup lets each weight word column's
// RB x 4 activations be loaded once and reused for OB output rows. Each
// (output row, input row) keeps the same lanes, words, FMA sequence
// (`acc += x·((q·scale)+bias)`) and simd_sum as rows8, hence the same bits.
// RB = 4, OB = 4 measured fastest among 4x2, 2x4, 8x2 and 4x4; none spilled.
// Each threadgroup has 8 simdgroups and covers 8·OB output rows, with grid
// (chunks, ⌈out/(8·OB)⌉, ⌈rows/RB⌉).
template <uint RB, uint OB, typename Input>
static inline void hc_down_rows(
    Input lhs, device const uint* packed, device const bfloat* scales,
    device const bfloat* biases, device float* partial, uint4 dims,
    uint chunks, uint rows, uint simd_gid, uint lane, uint3 tile
) {
    const uint out_dim = dims.x;
    const uint in_dim = dims.y;
    const uint packed_cols = dims.z;
    const uint groups = dims.w;
    const uint row0 = (tile.y * 8u + simd_gid) * OB;
    if (row0 >= out_dim) {
        return;
    }
    const uint r0 = tile.z * RB;
    const uint words = packed_cols / chunks;
    const uint first = tile.x * words;
    float acc[OB][RB];
    for (uint o = 0u; o < OB; ++o) {
        for (uint r = 0u; r < RB; ++r) {
            acc[o][r] = 0.0f;
        }
    }
    for (uint w = first + lane; w < first + words; w += 32u) {
        const uint col = w * 4u;
        float x[RB][4];
        for (uint r = 0u; r < RB; ++r) {
            for (uint k = 0u; k < 4u; ++k) {
                x[r][k] = r0 + r < rows ? lhs[(r0 + r) * in_dim + col + k] : 0.0f;
            }
        }
        for (uint o = 0u; o < OB; ++o) {
            const uint row = row0 + o;
            if (row < out_dim) {
                const uint word = packed[row * packed_cols + w];
                const uint affine_index = row * groups + min(col / 64u, groups - 1u);
                const float scale = scales[affine_index];
                const float bias = biases[affine_index];
                for (uint r = 0u; r < RB; ++r) {
                    if (r0 + r < rows) {
                        for (uint k = 0u; k < 4u; ++k) {
                            const float q = float((word >> (8u * k)) & 0xffu);
                            acc[o][r] += x[r][k] * ((q * scale) + bias);
                        }
                    }
                }
            }
        }
    }
    for (uint o = 0u; o < OB; ++o) {
        const uint row = row0 + o;
        for (uint r = 0u; r < RB; ++r) {
            const float total = simd_sum(acc[o][r]);
            if (lane == 0u && row < out_dim && r0 + r < rows) {
                partial[(r0 + r) * out_dim * chunks + row * chunks + tile.x] = total;
            }
        }
    }
}
