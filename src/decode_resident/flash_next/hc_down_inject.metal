// Both projections read the same normalized row. Append the injection tiles
// to the split-K grid, keeping each original 256-thread group intact.
kernel void flash_next_hc_down_inject_f32(
    device const float* lhs [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device float* down [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint& chunks [[buffer(6)]],
    device const float* inject_w [[buffer(7)]],
    device float* inject [[buffer(8)]],
    constant uint& inject_chunks [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    threadgroup float shared[8];
    const uint down_tiles = (dims.x + 7u) / 8u;
    if (tile.y < down_tiles) {
        hc_down_partial(lhs, packed, scales, biases, down, dims, chunks, simd, lane, tile);
    } else {
        // Uniform across the threadgroup, including the barrier in the helper.
        const uint i = (tile.y - down_tiles) * chunks + tile.x;
        const uint2 tg = uint2(i % inject_chunks, i / inject_chunks);
        hc_inject_partial(lhs, inject_w, inject, uint2(dims.y, inject_chunks),
                          tid, lane, simd, tg, shared);
    }
}
