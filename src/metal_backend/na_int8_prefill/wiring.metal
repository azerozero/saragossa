// Compiled only by the test-only wiring capture scope. Snapshot original f32
// inputs and GEMM outputs before any scratch buffer is recycled or overwritten.
#include <metal_stdlib>
using namespace metal;

kernel void int8_wiring_snapshot(
    device const float* input [[buffer(0)]],
    device const float* output [[buffer(1)]],
    device const uint* indices [[buffer(2)]],
    device const uint* perm [[buffer(3)]],
    device const uint* tile_expert [[buffer(4)]],
    device float* values [[buffer(5)]],
    device uint4* routes [[buffer(6)]],
    constant uint* dims [[buffer(7)]],
    device const uint* sink [[buffer(8)]],
    uint sample [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  const uint total = dims[0], padded = dims[1], K = dims[2], N = dims[3];
  const uint count = dims[4], top_k = dims[5], kind = dims[6];
  threadgroup uint slot, grouped;
  if (lid == 0) {
    uint eligible = 0;
    for (uint row = 0; row < total; ++row) {
      eligible += dims[7] == 0 || sink[row / top_k] == 0;
    }
    const uint samples = min(count, eligible);
    slot = 0xffffffffu;
    if (sample < samples) {
      const uint ordinal = samples == 1 ? 0 : sample * (eligible - 1) / (samples - 1);
      uint seen = 0;
      for (uint row = 0; row < total; ++row) {
        if (dims[7] == 0 || sink[row / top_k] == 0) {
          if (seen++ == ordinal) { slot = row; break; }
        }
      }
    }
    grouped = slot;
    if (slot == 0xffffffffu) {
      routes[sample] = uint4(0xffffffffu);
    } else if (kind != 0) {
      // Sample logical slots, never padding. Check the actual GPU permutation
      // and the expert used by the grouped GEMM against the original route.
      uint matches = 0;
      for (uint row = 0; row < padded; ++row) {
        if (perm[row] == slot) { grouped = row; ++matches; }
      }
      if (matches != 1) { grouped = 0xffffffffu; }
      routes[sample] = uint4(slot, grouped, indices[slot],
          grouped == 0xffffffffu ? 0xffffffffu : tile_expert[grouped / 64]);
    } else {
      routes[sample] = uint4(slot, slot, 0xffffffffu, 0xffffffffu);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (grouped == 0xffffffffu) { return; }
  const uint in_row = kind == 2 ? grouped : slot / top_k;
  const uint out_row = kind == 1 ? grouped : slot;
  const uint dst = sample * (K + N);
  for (uint j = lid; j < K; j += 256) { values[dst + j] = input[in_row * K + j]; }
  for (uint j = lid; j < N; j += 256) { values[dst + K + j] = output[out_row * N + j]; }
}
