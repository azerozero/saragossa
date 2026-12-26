// NOTE: Appended to a private copy of na_gemm.metal for NaxFrag and NAX_KK_UNROLL.
// Each lane owns half a row of B. Keep the next 32 codes packed in registers
// while the SIMD groups consume the current bf16 tile.
template <bool FOUR_BY_ONE>
kernel void dn_u8_gemm(device const bfloat* A [[buffer(0)]],
                       device const uint4* packed [[buffer(1)]],
                       device const bfloat* scales [[buffer(2)]],
                       device const bfloat* biases [[buffer(3)]],
                       device float* C [[buffer(4)]],
                       constant uint4& dims [[buffer(5)]],
                       uint3 tile [[threadgroup_position_in_grid]],
                       uint lid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BK = 64u, STRIDE = 72u, BANK = 64u * STRIDE / 8u;
  constexpr uint SM = FOUR_BY_ONE ? 16u : 32u;
  const uint M = dims.x, N = dims.y, K = dims.z;
  const uint m = tile.y * 64u + (FOUR_BY_ONE ? sg : sg / 2u) * SM;
  const uint n = tile.x * 64u, ns = FOUR_BY_ONE ? 0u : (sg & 1u) * 32u;
  const uint row = lid / 2u, half_row = (lid & 1u) * 32u;
  const uint group = (n + row) * (K / BK);
  const device uint4* src = packed + group * 4u + half_row / 16u;
  uint4 lo = src[0], hi = src[1];
  float scale = float(scales[group]), bias = float(biases[group]);
  threadgroup metal::vec<bfloat,8> banks[2u * BANK];
  metal::vec<float,8> c0 = float(0), c1 = float(0), c2 = float(0), c3 = float(0);

  for (uint k = 0; k < K; k += BK) {
    threadgroup metal::vec<bfloat,8>* bank = banks + ((k / BK) & 1u) * BANK;
    threadgroup metal::vec<bfloat,8>* dst = bank + (row * STRIDE + half_row) / 8u;
    _Pragma("clang loop unroll(full)")
    for (uint v = 0; v < 4u; ++v) {
      uint4 words = v < 2u ? lo : hi;
      metal::vec<bfloat,8> out;
      for (uint j = 0; j < 8u; ++j) {
        uint word = words[(v & 1u) * 2u + j / 4u];
        uint q = (word >> ((j & 3u) * 8u)) & 0xffu;
        out[j] = bfloat(float(q) * scale + bias);
      }
      dst[v] = out;
    }

    // NOTE: No speculative read past the final group. The barrier publishes
    // this bank and retires all readers of the bank reused on the next turn.
    if (k + BK < K) {
      src += 4;
      lo = src[0];
      hi = src[1];
      scale = float(scales[group + k / BK + 1u]);
      bias = float(biases[group + k / BK + 1u]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup bfloat* B = (const threadgroup bfloat*)bank + ns * STRIDE;
    NAX_KK_UNROLL
    for (uint kk = 0; kk < BK; kk += 16u) {
      metal::vec<bfloat,8> a0, a1, b0, b1;
      if (m + SM <= M) {
        NaxFrag::load_a(a0, A + m * K + k + kk, int(K));
        if (!FOUR_BY_ONE) NaxFrag::load_a(a1, A + (m + 16u) * K + k + kk, int(K));
      } else {
        NaxFrag::load_a_masked(a0, A, m, k + kk, K, M);
        if (!FOUR_BY_ONE) NaxFrag::load_a_masked(a1, A, m + 16u, k + kk, K, M);
      }
      NaxFrag::load_a_tg(b0, B + kk, int(STRIDE));
      NaxFrag::load_a_tg(b1, B + 16u * STRIDE + kk, int(STRIDE));
      NaxFrag::mma(c0, c1, a0, b0, b1);
      if (FOUR_BY_ONE) {
        NaxFrag::load_a_tg(b0, B + 32u * STRIDE + kk, int(STRIDE));
        NaxFrag::load_a_tg(b1, B + 48u * STRIDE + kk, int(STRIDE));
        NaxFrag::mma(c2, c3, a0, b0, b1);
      } else {
        NaxFrag::mma(c2, c3, a1, b0, b1);
      }
    }
  }
  const uint m1 = FOUR_BY_ONE ? m : m + 16u;
  const uint n1 = FOUR_BY_ONE ? n + 32u : n + ns;
  NaxFrag::store_c_masked(c0, C, m, n + ns, N, M);
  NaxFrag::store_c_masked(c1, C, m, n + ns + 16u, N, M);
  NaxFrag::store_c_masked(c2, C, m1, n1, N, M);
  NaxFrag::store_c_masked(c3, C, m1, n1 + 16u, N, M);
}

template [[host_name("dn_u8_gemm_4x1")]] kernel void dn_u8_gemm<true>(
    device const bfloat*, device const uint4*, device const bfloat*, device const bfloat*,
    device float*, constant uint4&, uint3, uint, uint);
template [[host_name("dn_u8_gemm_2x2")]] kernel void dn_u8_gemm<false>(
    device const bfloat*, device const uint4*, device const bfloat*, device const bfloat*,
    device float*, constant uint4&, uint3, uint, uint);
