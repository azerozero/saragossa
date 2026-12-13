// Compiled with precise math. One group per original token, before any gather.
kernel void na_int8_sink_mask(
    device const float* input [[buffer(0)]],
    device uint* mask [[buffer(1)]],
    constant uint4& dims [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= dims.x) { return; }
  const float theta = as_type<float>(dims.w);
  if (row < dims.z || isinf(theta)) {
    if (lid == 0) { mask[row] = row < dims.z; }
    return;
  }
  threadgroup float partial[8];
  float mx = 0.0f;
  for (uint j = lid; j < dims.y; j += 256) {
    mx = max(mx, fabs(input[ulong(row) * dims.y + j]));
  }
  mx = simd_max(mx);
  if (lane == 0) { partial[sg] = mx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = partial[0];
  for (uint i = 1; i < 8; ++i) { mx = max(mx, partial[i]); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ss = 0.0f;
  if (mx > 0.0f) {
    for (uint j = lid; j < dims.y; j += 256) {
      const float x = input[ulong(row) * dims.y + j] / mx;
      ss += x * x;
    }
  }
  ss = simd_sum(ss);
  if (lane == 0) { partial[sg] = ss; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    ss = partial[0];
    for (uint i = 1; i < 8; ++i) { ss += partial[i]; }
    // rms = mx * sqrt(mean((x / mx)^2)); cancel mx in absmax/rms
    // to avoid overflowing squares or underflowing the RMS of tiny rows.
    // A zero row has ratio zero and is selected only by its position.
    const float ratio = mx == 0.0f ? 0.0f : 1.0f / sqrt(ss / float(dims.y));
    mask[row] = ratio > theta;
  }
}

kernel void na_int8_sink_select(
    device const uint* mask [[buffer(0)]],
    device const uint* original [[buffer(1)]],
    device uint* output [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  if (row >= dims.x || mask[row] == 0) { return; }
  // Copy bits, including signed zeros and NaN payloads; leave int8 rows alone.
  for (uint col = lid; col < dims.y; col += 256) {
    const ulong index = ulong(row) * dims.y + col;
    output[index] = original[index];
  }
}
