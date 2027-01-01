// Appended to the executor's NAX source in a separate, precise library.
// The packed N tile is [stream, 16 columns]. Each SIMD group owns 16 rows
// and all four streams, so matching outputs meet in the same lane.
kernel void flash_next_hc_up_mix(
    device const bfloat* low [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device const float* normed [[buffer(4)]],
    device float* x [[buffer(5)]],
    constant uint2& batch [[buffer(6)]],
    device const float* inv [[buffer(7)]],
    device const float* gain [[buffer(8)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint K = 256u, H = 2048u, STRIDE = 72u;
    const uint rows = batch.x;
    const HcInvNorm input = {normed, inv, gain};
    const uint m = tile.y * 64u + sg * 16u;
    threadgroup metal::vec<bfloat,8> storage[64u * STRIDE / 8u];
    threadgroup bfloat* weights = (threadgroup bfloat*)storage;
    metal::vec<float,8> c0 = float(0), c1 = float(0), c2 = float(0), c3 = float(0);
    for (uint k = 0; k < K; k += 64u) {
        float s[1], b[1];
        load_b_tile_u8_fast<64u, 64u, 128u, true>(
            weights, packed, scales, biases, tile.x * 64u, k, K, lid, true, s, b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Same bf16 operands and ascending K16 chain as gemm_nax_u8_unroll.
        NAX_KK_UNROLL
        for (uint kk = 0; kk < 64u; kk += 16u) {
            metal::vec<bfloat,8> a, b0, b1;
            if (m + 16u <= rows) {
                NaxFrag::load_a(a, low + m * K + k + kk, int(K));
            } else {
                NaxFrag::load_a_masked(a, low, m, k + kk, K, rows);
            }
            NaxFrag::load_a_tg(b0, weights + kk, int(STRIDE));
            NaxFrag::load_a_tg(b1, weights + 16u * STRIDE + kk, int(STRIDE));
            NaxFrag::mma(c0, c1, a, b0, b1);
            NaxFrag::load_a_tg(b0, weights + 32u * STRIDE + kk, int(STRIDE));
            NaxFrag::load_a_tg(b1, weights + 48u * STRIDE + kk, int(STRIDE));
            NaxFrag::mma(c2, c3, a, b0, b1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Mirror store_c_masked's lane map and flash_next_hc_mix_rows_local_f32's
    // scalar expression. Do not round the accumulators or sum streams in pairs.
    const short2 coord = NaxFrag::get_coord();
    for (uint i = 0; i < 2u; ++i) {
        const uint row = m + uint(coord.y) + i * 8u;
        if (row >= rows) continue;
        for (uint j = 0; j < 4u; ++j) {
            const uint d = tile.x * 16u + uint(coord.x) + j;
            const uint index = i * 4u + j;
            // Keep the four stream loads explicit. A dynamically indexed
            // array introduces an inner loop even for the full-row path.
            const uint col = row * (4u * H) + d;
            const float4 n = batch.y != 0u
                ? float4(input[col], input[col + H], input[col + 2u * H], input[col + 3u * H])
                : float4(normed[col], normed[col + H], normed[col + 2u * H], normed[col + 3u * H]);
            float acc = 0.0f;
            acc += (1.0f / (1.0f + exp(-c0[index]))) * n[0];
            acc += (1.0f / (1.0f + exp(-c1[index]))) * n[1];
            acc += (1.0f / (1.0f + exp(-c2[index]))) * n[2];
            acc += (1.0f / (1.0f + exp(-c3[index]))) * n[3];
            x[row * H + d] = acc / 4.0f;
        }
    }
}
