// This frozen kernel keeps the pre-vectorization loader and MMA schedule as an
// independent oracle, so a change to the production kernel cannot update both.
kernel void gemm_nax_coop_qb_tiled_u8_scalar(device const bfloat* A [[buffer(0)]],
                                   device const uint* Bp   [[buffer(1)]],
                                   device const bfloat* Bs [[buffer(2)]],
                                   device const bfloat* Bb [[buffer(3)]],
                                   device float* C         [[buffer(4)]],
                                   constant uint3& mnk     [[buffer(5)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint lid [[thread_index_in_threadgroup]],
                                   uint sgid [[simdgroup_index_in_threadgroup]]) {
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  constexpr uint BN = 64, BK = 64, WM = 2, WN = 2;
  threadgroup bfloat Ws[BN * BK];
  uint sg_m = sgid / WN;
  uint sg_n = sgid - sg_m * WN;
  uint m0 = tgid.x * 64u + sg_m * 32u;
  uint n0 = tgid.y * BN;
  uint ns = sg_n * 32u;
  metal::vec<float,8> c0a = float(0), c0b = float(0), c1a = float(0), c1b = float(0);
  for (uint k = 0; k < K; k += BK) {
    load_b_tile_quant_gs64_scalar(Ws, Bp, Bs, Bb, n0, k, N, K, lid, WM * WN * 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 16u) {
      metal::vec<bfloat,8> af0, af1, b0, b1;
      NaxFrag::load_a_masked(af0, A, m0, k + kk, K, M);
      NaxFrag::load_a_masked(af1, A, m0 + 16u, k + kk, K, M);
      NaxFrag::load_a_tg(b0, Ws + ns * BK + kk, int(BK));
      NaxFrag::load_a_tg(b1, Ws + (ns + 16u) * BK + kk, int(BK));
      NaxFrag::mma(c0a, c0b, af0, b0, b1);
      NaxFrag::mma(c1a, c1b, af1, b0, b1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  NaxFrag::store_c_masked(c0a, C, m0, n0 + ns, N, M);
  NaxFrag::store_c_masked(c0b, C, m0, n0 + ns + 16u, N, M);
  NaxFrag::store_c_masked(c1a, C, m0 + 16u, n0 + ns, N, M);
  NaxFrag::store_c_masked(c1b, C, m0 + 16u, n0 + ns + 16u, N, M);
}
// Production eligibility excludes K/N tails. These harnesses mask only A and C
// to exercise the two B loaders without the old kernel's out-of-bounds accesses.
// The legacy K/4 and K/64 weight strides remain part of the loader contract.
template <bool SCALAR>
kernel void gemm_nax_coop_qb_tiled_u8_tail(device const bfloat* A [[buffer(0)]],
                                   device const uint* Bp   [[buffer(1)]],
                                   device const bfloat* Bs [[buffer(2)]],
                                   device const bfloat* Bb [[buffer(3)]],
                                   device float* C         [[buffer(4)]],
                                   constant uint3& mnk     [[buffer(5)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint lid [[thread_index_in_threadgroup]],
                                   uint sgid [[simdgroup_index_in_threadgroup]]) {
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  constexpr uint BN = 64, BK = 64, WM = 2, WN = 2;
  threadgroup metal::vec<bfloat,8> Ws8[BN * BK / 8];
  threadgroup bfloat* Ws = (threadgroup bfloat*)Ws8;
  uint sg_m = sgid / WN;
  uint sg_n = sgid - sg_m * WN;
  uint m0 = tgid.x * 64u + sg_m * 32u;
  uint n0 = tgid.y * BN;
  uint ns = sg_n * 32u;
  metal::vec<float,8> c0a = float(0), c0b = float(0), c1a = float(0), c1b = float(0);
  for (uint k = 0; k < K; k += BK) {
    if (SCALAR) {
      load_b_tile_quant_gs64_scalar(Ws, Bp, Bs, Bb, n0, k, N, K, lid, WM * WN * 32u);
    } else {
      load_b_tile_quant_gs64(Ws, Bp, Bs, Bb, n0, k, N, K, lid, WM * WN * 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 16u) {
      metal::vec<bfloat,8> af0, af1, b0, b1;
      NaxFrag::load_a_masked_mk(af0, A, m0, k + kk, K, M);
      NaxFrag::load_a_masked_mk(af1, A, m0 + 16u, k + kk, K, M);
      NaxFrag::load_a_tg(b0, Ws + ns * BK + kk, int(BK));
      NaxFrag::load_a_tg(b1, Ws + (ns + 16u) * BK + kk, int(BK));
      NaxFrag::mma(c0a, c0b, af0, b0, b1);
      NaxFrag::mma(c1a, c1b, af1, b0, b1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  NaxFrag::store_c_masked_mn(c0a, C, m0, n0 + ns, N, M);
  NaxFrag::store_c_masked_mn(c0b, C, m0, n0 + ns + 16u, N, M);
  NaxFrag::store_c_masked_mn(c1a, C, m0 + 16u, n0 + ns, N, M);
  NaxFrag::store_c_masked_mn(c1b, C, m0 + 16u, n0 + ns + 16u, N, M);
}
#define U8_TAIL_ORACLE(NAME, SCALAR) template [[host_name(#NAME)]] kernel void \
    gemm_nax_coop_qb_tiled_u8_tail<SCALAR>(device const bfloat*, device const uint*, \
    device const bfloat*, device const bfloat*, device float*, constant uint3&, uint2, uint, uint);
U8_TAIL_ORACLE(gemm_nax_coop_qb_tiled_u8_tail_scalar, true)
U8_TAIL_ORACLE(gemm_nax_coop_qb_tiled_u8_tail_vector, false)
#undef U8_TAIL_ORACLE

// Checking the tile itself exposes bf16 differences that could cancel in C.
template <bool SCALAR>
kernel void load_u8_tile(const device uint* Bp [[buffer(0)]],
                        const device bfloat* Bs [[buffer(1)]],
                        const device bfloat* Bb [[buffer(2)]],
                        device bfloat* out [[buffer(3)]],
                        constant uint4& dims [[buffer(4)]],
                        uint lid [[thread_index_in_threadgroup]]) {
  threadgroup metal::vec<bfloat,8> Ws8[64u * 64u / 8u];
  threadgroup bfloat* Ws = (threadgroup bfloat*)Ws8;
  if (SCALAR) {
    load_b_tile_quant_gs64_scalar(Ws, Bp, Bs, Bb, dims.z, dims.w, dims.x, dims.y, lid, 128u);
  } else {
    load_b_tile_quant_gs64(Ws, Bp, Bs, Bb, dims.z, dims.w, dims.x, dims.y, lid, 128u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = lid; idx < 64u * 64u; idx += 128u) {
    out[idx] = Ws[idx];
  }
}
#define U8_TILE_ORACLE(NAME, SCALAR) template [[host_name(#NAME)]] kernel void \
    load_u8_tile<SCALAR>(const device uint*, const device bfloat*, const device bfloat*, \
    device bfloat*, constant uint4&, uint);
U8_TILE_ORACLE(load_u8_tile_scalar, true)
U8_TILE_ORACLE(load_u8_tile_vector, false)
#undef U8_TILE_ORACLE
