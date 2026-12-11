// Exact-weight NA GEMM (measurement stage, not wired into any model path).
//
// The affine weight w = s·q + b is never materialized: the integer codes q
// (exact in bfloat and half for q <= 255) go through the MMA, and per
// quantization group the f32 epilogue applies
//   C[m, n] += s[n,g] · Σ_{k∈g} q[n,k]·x̂[m,k] + b[n,g] · Σ_{k∈g} x̂[m,k].
// x̂ is the activation split into P residual pieces of type T (bf16 or f16),
// x̂ = Σ_i p_i, one MMA per piece into its own f32 accumulator, the pieces
// combined in f32 at the group end. The bias uses the same x̂ as the MMAs, so
// s·Σq·x̂ and b·Σx̂ still cancel when s·q + b ≈ 0. NOTE: this is not bit-equal
// to multiplying by fl32(s·q + b) (other cancellation and reduction order);
// the oracle is the f32 path under the frozen K criterion.
//
// f16 pieces need the exponent range: each row is prescaled by 2^e so that
// max|x|·2^e < 2^15, and the epilogue multiplies by 2^-e (exact).
//
// The split and the group sums are computed once per activation row by
// `na_exact_split`, then reused by every output tile of the GEMM.

template <typename T> struct NaxExactT {
  static void mma(thread metal::vec<float,8>& Cn0, thread metal::vec<float,8>& Cn1,
                  const thread metal::vec<T,8>& A,
                  const thread metal::vec<T,8>& Bn0, const thread metal::vec<T,8>& Bn1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<T, T, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<T, T, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    for (short i = 0; i < 8; i++) ct_a[i] = A[i];
    for (short i = 0; i < 8; i++) { ct_b[i] = Bn0[i]; ct_b[8 + i] = Bn1[i]; }
    for (short i = 0; i < 8; i++) { ct_c[i] = Cn0[i]; ct_c[8 + i] = Cn1[i]; }
    op.run(ct_a, ct_b, ct_c);
    for (short i = 0; i < 8; i++) { Cn0[i] = ct_c[i]; Cn1[i] = ct_c[8 + i]; }
  }
  static void load_a(thread metal::vec<T,8>& dst, const device T* src,
                     uint m_base, uint k_base, uint K, uint M) {
    short2 sc = NaxFrag::get_coord();
    if (m_base + 16u <= M) {
      const device T* p = src + (m_base + uint(sc.y)) * K + k_base + uint(sc.x);
      for (short i = 0; i < 2; i++)
        for (short j = 0; j < 4; j++)
          dst[i * 4 + j] = p[(i * 8) * K + j];
      return;
    }
    for (short i = 0; i < 2; i++) {
      uint row = m_base + uint(sc.y) + uint(i) * 8u;
      const device T* p = src + row * K + k_base + uint(sc.x);
      for (short j = 0; j < 4; j++) { dst[i * 4 + j] = row < M ? p[j] : T(0.0f); }
    }
  }
  static void load_b_tg(thread metal::vec<T,8>& dst, const threadgroup T* src, int str_x) {
    short2 sc = NaxFrag::get_coord();
    src += sc.y * str_x + sc.x;
    for (short i = 0; i < 2; i++)
      for (short j = 0; j < 4; j++)
        dst[i * 4 + j] = src[(i * 8) * str_x + j];
  }
};

// Row split: one threadgroup of 256 threads per row. Writes pieces
// [P][M][K], group sums of x̂ [M][K/GS] (unscaled) and the row factor 2^-e.
template <typename T, uint P, uint GS>
kernel void na_exact_split(device const float* X  [[buffer(0)]],
                           device T* pieces       [[buffer(1)]],
                           device float* sums     [[buffer(2)]],
                           device float* rscale   [[buffer(3)]],
                           constant uint2& mk     [[buffer(4)]],
                           uint row  [[threadgroup_position_in_grid]],
                           uint lid  [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg   [[simdgroup_index_in_threadgroup]]) {
  static_assert(GS % 32u == 0u && P >= 1u && P <= 3u, "exact NA split shape");
  uint M = mk.x, K = mk.y;
  if (row >= M) { return; }
  const device float* x = X + row * K;
  threadgroup float part[8];
  int e = 0;
  if (metal::is_same<T, half>::value) {
    float mx = 0.0f;
    for (uint k = lid; k < K; k += 256u) { mx = max(mx, fabs(x[k])); }
    mx = simd_max(mx);
    if (lane == 0u) { part[sg] = mx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = part[0];
    for (uint i = 1; i < 8u; i++) { mx = max(mx, part[i]); }
    if (mx > 0.0f) {
      int ex;
      frexp(mx, ex);  // mx < 2^ex
      // Clamped so 2^e stays finite for rows below 2^-112 (2^-127 is still exact).
      e = min(15 - ex, 127);
    }
  }
  float up = ldexp(1.0f, e), down = ldexp(1.0f, -e);
  if (lid == 0u) { rscale[row] = down; }
  uint groups = K / GS;
  for (uint g = sg; g < groups; g += 8u) {
    float acc = 0.0f;
    for (uint j = lane; j < GS; j += 32u) {
      uint k = g * GS + j;
      float r = x[k] * up;
      float recon = 0.0f;
      for (uint i = 0; i < P; i++) {
        T p = T(r);
        pieces[(i * M + row) * K + k] = p;
        recon += float(p);
        r -= float(p);
      }
      acc += recon;
    }
    acc = simd_sum(acc);
    if (lane == 0u) { sums[row * groups + g] = acc * down; }
  }
}

// B tile of raw codes q as T, LSB-first bitstream per row (MLX packing).
template <typename T, uint BITS>
static void na_exact_load_codes(threadgroup T* Ws, const device uint* Bp, uint n0, uint k0,
                                uint N, uint K, uint lid) {
  constexpr uint BKP = 64u + 8u;
  uint nl = lid >> 1u;
  uint kl0 = (lid & 1u) * 32u;
  uint nn = n0 + nl;
  threadgroup metal::vec<T,8>* dst = (threadgroup metal::vec<T,8>*)(Ws + nl * BKP + kl0);
  if (nn >= N) {
    for (uint w = 0; w < 4u; w++) { dst[w] = metal::vec<T,8>(T(0.0f)); }
    return;
  }
  // 32 codes = BITS whole words (k0 + kl0 is a multiple of 32).
  const device uint* src = Bp + nn * (K * BITS / 32u) + (k0 + kl0) * BITS / 32u;
  uint words[BITS];
  for (uint i = 0; i < BITS; i++) { words[i] = src[i]; }
  _Pragma("clang loop unroll(full)")
  for (uint w = 0; w < 4u; w++) {
    metal::vec<T,8> out;
    _Pragma("clang loop unroll(full)")
    for (uint j = 0; j < 8u; j++) {
      uint bit = (w * 8u + j) * BITS;
      uint word = bit / 32u, shift = bit % 32u;
      uint q = words[word] >> shift;
      if (shift + BITS > 32u) { q |= words[word + 1u] << (32u - shift); }
      out[j] = T(float(q & ((1u << BITS) - 1u)));
    }
    dst[w] = out;
  }
}

// C += s·(P·2^-e) + b·S for the two rows a lane holds in one fragment.
static void na_exact_affine(thread metal::vec<float,8>& C, const thread metal::vec<float,8>& Pv,
                            const device float* sums, const device float* rscale,
                            const device bfloat* Bs, const device bfloat* Bb,
                            uint m_base, uint n_base, uint M, uint N, uint g, uint groups) {
  short2 sc = NaxFrag::get_coord();
  for (short i = 0; i < 2; i++) {
    uint row = min(m_base + uint(sc.y) + uint(i) * 8u, M - 1u);
    float sx = sums[row * groups + g], r = rscale[row];
    for (short j = 0; j < 4; j++) {
      uint nn = min(n_base + uint(sc.x) + uint(j), N - 1u);
      float s = float(Bs[nn * groups + g]), b = float(Bb[nn * groups + g]);
      C[i * 4 + j] += fma(s, Pv[i * 4 + j] * r, b * sx);
    }
  }
}

// Same geometry as `gemm_nax_coop_qb_tiled_ub`: BM = BN = BK = 64, four
// simdgroups of 32×32. Grid (ceil(M/64), N/64), 128 threads.
template <typename T, uint BITS, uint GS, uint P>
kernel void gemm_nax_qb_exact(device const T* X         [[buffer(0)]],
                              device const uint* Bp     [[buffer(1)]],
                              device const bfloat* Bs   [[buffer(2)]],
                              device const bfloat* Bb   [[buffer(3)]],
                              device float* C           [[buffer(4)]],
                              constant uint3& mnk       [[buffer(5)]],
                              device const float* sums  [[buffer(6)]],
                              device const float* rscale [[buffer(7)]],
                              uint2 tgid [[threadgroup_position_in_grid]],
                              uint lid [[thread_index_in_threadgroup]],
                              uint sgid [[simdgroup_index_in_threadgroup]]) {
  static_assert(BITS <= 8u && GS % 32u == 0u && P >= 1u && P <= 3u, "exact NA shape");
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  constexpr uint BN = 64, BK = 64, BKP = BK + 8, WN = 2;
  // vec<T,8> storage: the code loader writes 16-byte vectors.
  threadgroup metal::vec<T,8> Ws8[BN * BKP / 8];
  threadgroup T* Ws = (threadgroup T*)Ws8;
  uint sg_m = sgid / WN;
  uint sg_n = sgid - sg_m * WN;
  uint m0 = tgid.x * 64u + sg_m * 32u;
  uint n0 = tgid.y * BN;
  uint ns = sg_n * 32u;
  uint groups = K / GS;
  metal::vec<float,8> c[4];
  metal::vec<float,8> pa[P][4];
  _Pragma("clang loop unroll(full)")
  for (uint f = 0; f < 4u; f++) {
    c[f] = float(0);
    for (uint i = 0; i < P; i++) { pa[i][f] = float(0); }
  }
  for (uint k = 0; k < K; k += BK) {
    na_exact_load_codes<T, BITS>(Ws, Bp, n0, k, N, K, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)")
    for (uint kk = 0; kk < BK; kk += 16u) {
      metal::vec<T,8> b0, b1;
      NaxExactT<T>::load_b_tg(b0, Ws + ns * BKP + kk, int(BKP));
      NaxExactT<T>::load_b_tg(b1, Ws + (ns + 16u) * BKP + kk, int(BKP));
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < P; i++) {
        const device T* Xi = X + i * M * K;
        metal::vec<T,8> a0, a1;
        NaxExactT<T>::load_a(a0, Xi, m0, k + kk, K, M);
        NaxExactT<T>::load_a(a1, Xi, m0 + 16u, k + kk, K, M);
        NaxExactT<T>::mma(pa[i][0], pa[i][1], a0, b0, b1);
        NaxExactT<T>::mma(pa[i][2], pa[i][3], a1, b0, b1);
      }
      uint end = k + kk + 16u;
      if (end % GS == 0u) {
        uint g = end / GS - 1u;
        _Pragma("clang loop unroll(full)")
        for (uint f = 0; f < 4u; f++) {
          // Smallest piece first.
          metal::vec<float,8> sum = pa[P - 1u][f];
          _Pragma("clang loop unroll(full)")
          for (int i = int(P) - 2; i >= 0; i--) { sum += pa[i][f]; }
          uint mb = m0 + (f >> 1u) * 16u, nb = n0 + ns + (f & 1u) * 16u;
          na_exact_affine(c[f], sum, sums, rscale, Bs, Bb, mb, nb, M, N, g, groups);
          _Pragma("clang loop unroll(full)")
          for (uint i = 0; i < P; i++) { pa[i][f] = float(0); }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  NaxFrag::store_c_masked(c[0], C, m0, n0 + ns, N, M);
  NaxFrag::store_c_masked(c[1], C, m0, n0 + ns + 16u, N, M);
  NaxFrag::store_c_masked(c[2], C, m0 + 16u, n0 + ns, N, M);
  NaxFrag::store_c_masked(c[3], C, m0 + 16u, n0 + ns + 16u, N, M);
}

#define NA_EXACT_SPLIT(NAME, T, P, GS) template [[host_name(#NAME)]] kernel void \
    na_exact_split<T, P, GS>(device const float*, device T*, device float*, device float*, \
    constant uint2&, uint, uint, uint, uint);
#define NA_EXACT_GEMM(NAME, T, BITS, GS, P) template [[host_name(#NAME)]] kernel void \
    gemm_nax_qb_exact<T, BITS, GS, P>(device const T*, device const uint*, device const bfloat*, \
    device const bfloat*, device float*, constant uint3&, device const float*, \
    device const float*, uint2, uint, uint);
// Variants: a = 3 bf16 pieces, b = 2 f16 pieces (prescaled), c = 2 bf16 pieces,
// d = 1 bf16 piece (cost of the factored epilogue alone, not an exact path).
#define NA_EXACT_GS(GS) \
  NA_EXACT_SPLIT(na_exact_split_a_gs##GS, bfloat, 3, GS) \
  NA_EXACT_SPLIT(na_exact_split_b_gs##GS, half, 2, GS) \
  NA_EXACT_SPLIT(na_exact_split_c_gs##GS, bfloat, 2, GS) \
  NA_EXACT_SPLIT(na_exact_split_d_gs##GS, bfloat, 1, GS)
NA_EXACT_GS(32)
NA_EXACT_GS(64)
NA_EXACT_GS(128)
#define NA_EXACT_BITS_GS(BITS, GS) \
  NA_EXACT_GEMM(gemm_nax_qb_exact_a_u##BITS##_gs##GS, bfloat, BITS, GS, 3) \
  NA_EXACT_GEMM(gemm_nax_qb_exact_b_u##BITS##_gs##GS, half, BITS, GS, 2) \
  NA_EXACT_GEMM(gemm_nax_qb_exact_c_u##BITS##_gs##GS, bfloat, BITS, GS, 2) \
  NA_EXACT_GEMM(gemm_nax_qb_exact_d_u##BITS##_gs##GS, bfloat, BITS, GS, 1)
#define NA_EXACT_BITS(BITS) NA_EXACT_BITS_GS(BITS, 32) NA_EXACT_BITS_GS(BITS, 64) \
  NA_EXACT_BITS_GS(BITS, 128)
NA_EXACT_BITS(3)
NA_EXACT_BITS(4)
NA_EXACT_BITS(5)
NA_EXACT_BITS(6)
NA_EXACT_BITS(8)
