// Int8 prefill kernels. Compile with the NA prelude and precise math.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
using NaInt8Vec8 = metal::vec<int8_t, 8>;

// Host allocations use usize; promote before multiplying any device row stride.
inline ulong na_int8_row_offset(uint row, uint width) {
  return ulong(row) * ulong(width);
}

// One 256-thread group per row. K%64==0, finite f32 input.
// Xsum uses ORIGINAL f32 values, sequential ascending j=0..63 in one lane
// per group, with fast math disabled. This fixed order matches the CPU oracle
// and is independent of simd_sum's implementation and of activation rounding.
kernel void na_int8_quant_act_gs64(
    device const float* X [[buffer(0)]], device int8_t* Q [[buffer(1)]],
    device float* sa [[buffer(2)]], device float* Xsum [[buffer(3)]],
    constant uint2& mk [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= mk.x) { return; }
  const uint K = mk.y;
  threadgroup float maxima[8];
  float mx = 0.0f;
  for (uint j = lid; j < K; j += 256u) { mx = max(mx, fabs(X[na_int8_row_offset(row, K) + j])); }
  mx = simd_max(mx);
  if (lane == 0u) { maxima[sg] = mx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = maxima[0];
  for (uint j = 1u; j < 8u; ++j) { mx = max(mx, maxima[j]); }
  const float scale = mx / 127.0f;
  if (lid == 0u) { sa[row] = scale; }
  for (uint j = lid; j < K; j += 256u) {
    // rint is round-to-nearest-even; round() is not the required tie rule.
    Q[na_int8_row_offset(row, K) + j] = scale == 0.0f ? int8_t(0)
        : int8_t(clamp(rint(X[na_int8_row_offset(row, K) + j] / scale), -127.0f, 127.0f));
  }
  for (uint g = lid; g < K / 64u; g += 256u) {
    float sum = 0.0f;
    // Do not unroll/reassociate this reduction.
    _Pragma("clang loop unroll(disable)")
    for (uint j = 0; j < 64u; ++j) { sum += X[na_int8_row_offset(row, K) + g * 64u + j]; }
    Xsum[ulong(row) * (K / 64u) + g] = sum;
  }
}

// Signed group scales share decode's original bf16 biases. The zero is
// implicit in k's sign, so no additional metadata is stored.
inline float na_int8_w4_bias(device const ushort* biases, device const int8_t* kg,
    device const float* Xsum, float scale, uint n, uint m, uint G) {
  float bias = 0.0f;
  for (uint g = 0; g < G; ++g) {
    const float sum = Xsum[ulong(m) * G + g];
    const float b = as_type<float>(uint(biases[ulong(n) * G + g]) << 16u);
    const float c = kg[ulong(n) * G + g] < 0 ? 127.0f : -128.0f;
    bias = fma(fma(-scale, c, b), sum, bias);
  }
  return bias;
}

kernel void na_int8_add_bias_gs64(
    device float* C [[buffer(0)]], device const ushort* biases [[buffer(1)]],
    device const float* Xsum [[buffer(2)]], device const float* S [[buffer(3)]],
    constant uint3& mnk [[buffer(4)]], device const int8_t* kg [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
  if (ulong(i) < ulong(mnk.x) * mnk.y) {
    C[i] += na_int8_w4_bias(biases, kg, Xsum, S[i % mnk.y], i % mnk.y, i / mnk.y, mnk.z / 64u);
  }
}

// Iteration-1 reference: both A and B staged, BK=64, two barriers/stage.
// The group zero is derived from the signed scale.
// Codes stay packed in device memory; no global int8 weight copy is made.
// K<=8192, |A|<=127, |B|<=128 imply |acc|<=133169152 < 2^31.
// Explicit TG bytes=(BM+BN)*64, SG*32 threads.
template <int BM, int BN, int SG, bool BIAS, bool DEBUG>
kernel void na_int8_w4(
    device const int8_t* X [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const int8_t* kg [[buffer(2)]], device const float* S [[buffer(3)]],
    device const ushort* biases [[buffer(4)]], device const float* sa [[buffer(5)]],
    device const float* Xsum [[buffer(6)]], device float* C [[buffer(7)]],
    constant uint3& mnk [[buffer(8)]], device int32_t* core [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  const uint M = mnk.x, N = mnk.y, K = mnk.z, G = K / 64u;
  const uint m0 = tgid.y * BM, n0 = tgid.x * BN;
  // Vector declarations guarantee the alignment of the vector stores below.
  threadgroup NaInt8Vec8 At8[BM * 8];
  threadgroup NaInt8Vec8 Bt8[BN * 8];
  threadgroup int8_t* At = (threadgroup int8_t*)At8;
  threadgroup int8_t* Bt = (threadgroup int8_t*)Bt8;
  auto A = tensor<threadgroup int8_t, dextents<int32_t,2>, tensor_inline>(At, dextents<int32_t,2>(64, BM));
  auto B = tensor<threadgroup int8_t, dextents<int32_t,2>, tensor_inline>(Bt, dextents<int32_t,2>(64, BN));
  constexpr auto desc = tensor_ops::matmul2d_descriptor(BM, BN, 64, false, true, false,
      tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  tensor_ops::matmul2d<desc, execution_simdgroups<SG>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), int32_t>();
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) { acc[i] = 0; }
  for (uint g = 0; g < G; ++g) {
    for (uint v = lid; v < BM * 8u; v += SG * 32u) {
      const uint m = m0 + v / 8u;
      At8[v] = m < M ? *((device const NaInt8Vec8*)(X + ulong(m) * K + g * 64u + (v % 8u) * 8u)) : NaInt8Vec8(0);
    }
    for (uint v = lid; v < BN * 8u; v += SG * 32u) {
      const uint n = n0 + v / 8u;
      NaInt8Vec8 values(0);
      if (n < N) {
        const uint word = packed[ulong(n) * (K / 8u) + g * 8u + v % 8u];
        const int mult = int(kg[ulong(n) * G + g]);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 8u; ++j) {
          values[j] = int8_t(mult * int((word >> (4u * j)) & 15u) + (mult < 0 ? 127 : -128));
        }
      }
      Bt8[v] = values;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(A, B, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Read the cooperative destination only after all K stages. Mask both
  // ragged dimensions for the f32 result and the integer debug result.
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) { continue; }
    auto ij = acc.get_multidimensional_index(i);
    const uint n = n0 + uint(ij[0]), m = m0 + uint(ij[1]);
    if (m >= M || n >= N) { continue; }
    if (DEBUG) { core[ulong(m) * N + n] = acc[i]; }
    else {
      float bias = 0.0f;
      if (BIAS) { bias = na_int8_w4_bias(biases, kg, Xsum, S[n], n, m, G); }
      C[ulong(m) * N + n] = fma(S[n] * sa[m], float(acc[i]), bias);
    }
  }
}

#define W4(NAME, BM, BN, SG, BIAS, DEBUG) \
  template [[host_name(#NAME)]] kernel void na_int8_w4<BM, BN, SG, BIAS, DEBUG>( \
    device const int8_t*, device const uint*, device const int8_t*, device const float*, \
    device const ushort*, device const float*, device const float*, device float*, \
    constant uint3&, device int32_t*, uint2, uint);
W4(gemm_nax_w4a8_gs64, 64, 128, 8, true, false)
W4(gemm_nax_w4a8_gs64_core, 64, 128, 8, true, true)
W4(gemm_nax_w4a8_gs64_128x128, 128, 128, 8, true, false)
W4(gemm_nax_w4a8_gs64_128x128_core, 128, 128, 8, true, true)
W4(gemm_nax_w4a8_gs64_64x64, 64, 64, 4, true, false)
W4(gemm_nax_w4a8_gs64_64x64_core, 64, 64, 4, true, true)
W4(gemm_nax_w4a8_gs64_separate_bias, 64, 128, 8, false, false)
W4(gemm_nax_w4a8_gs64_separate_bias_core, 64, 128, 8, false, true)

// Device A variants: only B is staged. BK is 64/128/256, combining 1/2/4
// affine groups per barrier pair. K must be divisible by BK (all S1 shapes).
// matmul2d uses a fixed BK with a strided slice of the full device A tensor;
// the source extent keeps ragged M reads bounded, as in the W8A8 kernel.
// WORDS=4 loads one aligned uint4 (32 codes) per worker, sharing one k load;
// each quartet stays within its 64-code affine group. WORDS=1 is the control.
// Explicit TG bytes=BN*BK; no A stage and no int32 flush between stages.
template <int BM, int BN, int SG, int BK, int WORDS, bool DEBUG, bool GROUPED = false, bool SCATTER = false>
kernel void na_int8_w4_device_a(
    device const int8_t* X [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const int8_t* kg [[buffer(2)]], device const float* S [[buffer(3)]],
    device const ushort* biases [[buffer(4)]], device const float* sa [[buffer(5)]],
    device const float* Xsum [[buffer(6)]], device float* C [[buffer(7)]],
    constant uint3& mnk [[buffer(8)]], device int32_t* core [[buffer(9)]],
    device const uint* tile_expert [[buffer(10)]], device const uint* perm [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  const uint M = mnk.x, N = mnk.y, K = mnk.z, G = K / 64u;
  const uint m0 = tgid.y * BM, n0 = tgid.x * BN;
  if constexpr (GROUPED) {
    const uint expert = tile_expert[tgid.y];
    if (expert == 0xffffffffu) { return; }
    packed += ulong(expert) * N * (K / 8u);
    kg += ulong(expert) * N * G;
    S += ulong(expert) * N;
    biases += ulong(expert) * N * G;
  }
  constexpr bool BIAS = true;
  static_assert(BK % 64 == 0 && (WORDS == 1 || WORDS == 4));
  threadgroup NaInt8Vec8 Bt8[BN * BK / 8];
  threadgroup int8_t* Bt = (threadgroup int8_t*)Bt8;
  auto A = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>((device int8_t*)X, dextents<int32_t,2>(int32_t(K), int32_t(M)));
  auto B = tensor<threadgroup int8_t, dextents<int32_t,2>, tensor_inline>(Bt, dextents<int32_t,2>(BK, BN));
  auto first = A.slice(0, int32_t(m0));
  constexpr auto desc = tensor_ops::matmul2d_descriptor(BM, BN, BK, false, true, false,
      tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  tensor_ops::matmul2d<desc, execution_simdgroups<SG>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(first), decltype(B), int32_t>();
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) { acc[i] = 0; }
  for (uint k0 = 0; k0 < K; k0 += BK) {
    for (uint v = lid; v < BN * BK / (8u * WORDS); v += SG * 32u) {
      const uint first_word = v * WORDS;
      const uint n = n0 + first_word / (BK / 8u);
      const uint j0 = (first_word % (BK / 8u)) * 8u;
      if constexpr (WORDS == 4) {
        uint4 words(0);
        int mult = 0;
        if (n < N) {
          // K and k0 are multiples of 64, j0 of 32: uint4 loads are aligned.
          words = *((device const uint4*)(packed + ulong(n) * (K / 8u) + (k0 + j0) / 8u));
          mult = int(kg[ulong(n) * G + (k0 + j0) / 64u]);
        }
        _Pragma("clang loop unroll(full)")
        for (uint word = 0; word < 4u; ++word) {
          NaInt8Vec8 values(0);
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 8u; ++j) {
            values[j] = n < N ? int8_t(mult * int((words[word] >> (4u * j)) & 15u) + (mult < 0 ? 127 : -128)) : int8_t(0);
          }
          Bt8[first_word + word] = values;
        }
      } else {
        NaInt8Vec8 values(0);
        if (n < N) {
          const uint word = packed[ulong(n) * (K / 8u) + (k0 + j0) / 8u];
          const int mult = int(kg[ulong(n) * G + (k0 + j0) / 64u]);
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 8u; ++j) {
            values[j] = int8_t(mult * int((word >> (4u * j)) & 15u) + (mult < 0 ? 127 : -128));
          }
        }
        Bt8[first_word] = values;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a = A.slice(int32_t(k0), int32_t(m0));
    op.run(a, B, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Read the cooperative destination only after all K stages. Mask both
  // ragged dimensions for the f32 result and the integer debug result.
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) { continue; }
    auto ij = acc.get_multidimensional_index(i);
    const uint n = n0 + uint(ij[0]), m = m0 + uint(ij[1]);
    if (m >= M || n >= N) { continue; }
    const uint out_row = SCATTER ? perm[m] : m;
    if (out_row == 0xffffffffu) { continue; }
    if (DEBUG) { core[ulong(out_row) * N + n] = acc[i]; }
    else {
      float bias = 0.0f;
      if (BIAS) { bias = na_int8_w4_bias(biases, kg, Xsum, S[n], n, m, G); }
      C[ulong(out_row) * N + n] = fma(S[n] * sa[m], float(acc[i]), bias);
    }
  }
}

#define W4_DEVICE(NAME, BM, BN, SG, BK, WORDS, DEBUG) \
  template [[host_name(#NAME)]] kernel void na_int8_w4_device_a<BM, BN, SG, BK, WORDS, DEBUG>( \
    device const int8_t*, device const uint*, device const int8_t*, device const float*, \
    device const ushort*, device const float*, device const float*, device float*, \
    constant uint3&, device int32_t*, device const uint*, device const uint*, uint2, uint);
W4_DEVICE(gemm_nax_w4a8_gs64_device_a_bk64, 64, 128, 8, 64, 1, false)
W4_DEVICE(gemm_nax_w4a8_gs64_device_a_bk64_core, 64, 128, 8, 64, 1, true)
W4_DEVICE(gemm_nax_w4a8_gs64_device_a_bk128, 64, 128, 8, 128, 1, false)
W4_DEVICE(gemm_nax_w4a8_gs64_device_a_bk128_core, 64, 128, 8, 128, 1, true)
W4_DEVICE(gemm_nax_w4a8_gs64_device_a_bk128_vec4, 64, 128, 8, 128, 4, false)
W4_DEVICE(gemm_nax_w4a8_gs64_device_a_bk128_vec4_core, 64, 128, 8, 128, 4, true)
W4_DEVICE(gemm_nax_w4a8_gs64_device_a_64x64_bk256, 64, 64, 8, 256, 1, false)
W4_DEVICE(gemm_nax_w4a8_gs64_device_a_64x64_bk256_core, 64, 64, 8, 256, 1, true)
W4_DEVICE(gemm_nax_w4a8_gs64_device_a_32x128_bk128, 32, 128, 8, 128, 1, false)
W4_DEVICE(gemm_nax_w4a8_gs64_device_a_32x128_bk128_core, 32, 128, 8, 128, 1, true)

// W8A8 follows the fast probe: device tensor_inline operands, NT, full-K
// matmul2d, int32 accumulator, one final f32 scale. No explicit TG memory.

#define W4_GROUPED(NAME, SCATTER, DEBUG) \
  template [[host_name(#NAME)]] kernel void na_int8_w4_device_a<64, 128, 8, 128, 4, DEBUG, true, SCATTER>( \
    device const int8_t*, device const uint*, device const int8_t*, device const float*, \
    device const ushort*, device const float*, device const float*, device float*, \
    constant uint3&, device int32_t*, device const uint*, device const uint*, uint2, uint);
W4_GROUPED(gemm_nax_w4a8_grouped, false, false)
W4_GROUPED(gemm_nax_w4a8_grouped_scatter, true, false)
W4_GROUPED(gemm_nax_w4a8_grouped_core, false, true)
W4_GROUPED(gemm_nax_w4a8_grouped_scatter_core, true, true)

// C-a: original u4 gs64 affine weights, no conversion or resident metadata.
// w = s*(q-8) + (b+8*s), including signed and zero bf16 s.
// Device A and aligned uint4 unpack follow the S1 BK128/vec4 winner.
// Each MMA covers exactly 64 K values, |P_g| <= 64*8*127 = 65024.
// BK128 issues TWO independent integer destinations before reading either.
// Both variants flush directly into per-thread float fragments, never a TG
// integer round trip; sa is applied once, outside the group loop.
// Explicit TG bytes = BN*BK + 4*BN*(BK/64) (codes and expanded exact scales).
// Debug layout is [M][N][K/64], retaining EVERY P_g before reset. It uses
// the same MMA path and masks ragged M/N, empty experts and scatter sentinels.
template <int BK, bool DEBUG, bool GROUPED = false, bool SCATTER = false>
kernel void na_int8_w4_exact_device_a(
    device const int8_t* X [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* reserved [[buffer(3)]],
    device const ushort* biases [[buffer(4)]], device const float* sa [[buffer(5)]],
    device const float* Xsum [[buffer(6)]], device float* C [[buffer(7)]],
    constant uint3& mnk [[buffer(8)]], device int32_t* core [[buffer(9)]],
    device const uint* tile_expert [[buffer(10)]], device const uint* perm [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  constexpr uint BM = 64, BN = 128, SG = 8, GROUPS = BK / 64;
  static_assert(BK == 64 || BK == 128);
  const uint M = mnk.x, N = mnk.y, K = mnk.z, G = K / 64u;
  const uint m0 = tgid.y * BM, n0 = tgid.x * BN;
  if constexpr (GROUPED) {
    const uint expert = tile_expert[tgid.y];
    if (expert == 0xffffffffu) { return; }
    packed += ulong(expert) * N * (K / 8u);
    scales += ulong(expert) * N * G;
    biases += ulong(expert) * N * G;
  }
  threadgroup NaInt8Vec8 Bt8[BN * BK / 8];
  threadgroup float St[BN * GROUPS];
  threadgroup int8_t* Bt = (threadgroup int8_t*)Bt8;
  auto A = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>((device int8_t*)X, dextents<int32_t,2>(int32_t(K), int32_t(M)));
  auto B = tensor<threadgroup int8_t, dextents<int32_t,2>, tensor_inline>(Bt, dextents<int32_t,2>(BK, BN));
  auto first = A.slice(0, int32_t(m0));
  auto b0 = B.slice(0, 0);
  constexpr auto desc = tensor_ops::matmul2d_descriptor(BM, BN, 64, false, true, false,
      tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  tensor_ops::matmul2d<desc, execution_simdgroups<SG>> op;
  auto p0 = op.template get_destination_cooperative_tensor<decltype(first), decltype(b0), int32_t>();
  auto p1 = op.template get_destination_cooperative_tensor<decltype(first), decltype(b0), int32_t>();
  // Store float bits in the SAME cooperative layout as p0. A float MMA
  // destination for int8 operands need not have that layout (or be supported).
  // This tensor never enters op.run; as_type is a register bitcast, not a
  // numeric conversion, and all accumulation below is f32.
  auto acc_bits = op.template get_destination_cooperative_tensor<decltype(first), decltype(b0), int32_t>();
  for (uint16_t i = 0; i < p0.get_capacity(); ++i) {
    p0[i] = 0;
    if constexpr (GROUPS == 2) { p1[i] = 0; }
    acc_bits[i] = as_type<int32_t>(0.0f);
  }
  for (uint k0 = 0; k0 < K; k0 += BK) {
    for (uint v = lid; v < BN * BK / 32u; v += SG * 32u) {
      const uint first_word = v * 4u;
      const uint n = n0 + first_word / (BK / 8u);
      const uint j0 = (first_word % (BK / 8u)) * 8u;
      uint4 words(0);
      if (n < N) {
        words = *((device const uint4*)(packed + ulong(n) * (K / 8u) + (k0 + j0) / 8u));
      }
      _Pragma("clang loop unroll(full)")
      for (uint word = 0; word < 4u; ++word) {
        NaInt8Vec8 values(0);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 8u; ++j) {
          values[j] = n < N ? int8_t(int((words[word] >> (4u * j)) & 15u) - 8) : int8_t(0);
        }
        Bt8[first_word + word] = values;
      }
    }
    for (uint v = lid; v < BN * GROUPS; v += SG * 32u) {
      const uint n = n0 + v / GROUPS, g = k0 / 64u + v % GROUPS;
      St[v] = n < N ? as_type<float>(uint(scales[ulong(n) * G + g]) << 16u) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a0 = A.slice(int32_t(k0), int32_t(m0));
    op.run(a0, b0, p0);
    if constexpr (GROUPS == 2) {
      auto a1 = A.slice(int32_t(k0 + 64u), int32_t(m0));
      auto b1 = B.slice(64, 0);
      op.run(a1, b1, p1);
    }
    for (uint16_t i = 0; i < p0.get_capacity(); ++i) {
      if (p0.is_valid_element(i)) {
        auto ij = p0.get_multidimensional_index(i);
        const uint col = uint(ij[0]), n = n0 + col, m = m0 + uint(ij[1]);
        if constexpr (DEBUG) {
          if (m < M && n < N) {
            const uint out_row = SCATTER ? perm[m] : m;
            if (out_row != 0xffffffffu) {
              core[(ulong(out_row) * N + n) * G + k0 / 64u] = p0[i];
              if constexpr (GROUPS == 2) {
                core[(ulong(out_row) * N + n) * G + k0 / 64u + 1u] = p1[i];
              }
            }
          }
        } else if (m < M && n < N) {
          // Apply the activation scale before the weight scale multiplies the
          // integer dot. The unscaled intermediate can overflow for a finite dot.
          // A zero integer dot contributes exactly zero even if s * sa overflows.
          const float activation_scale = sa[m];
          const float scale0 = p0[i] == 0 ? 0.0f : St[col * GROUPS] * activation_scale;
          float acc_f32 = fma(scale0, float(p0[i]), as_type<float>(acc_bits[i]));
          if constexpr (GROUPS == 2) {
            const float scale1 = p1[i] == 0 ? 0.0f : St[col * GROUPS + 1u] * activation_scale;
            acc_f32 = fma(scale1, float(p1[i]), acc_f32);
          }
          acc_bits[i] = as_type<int32_t>(acc_f32);
        }
      }
      p0[i] = 0;
      if constexpr (GROUPS == 2) { p1[i] = 0; }
    }
    // All groups have consumed B and St before either stage is overwritten.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if constexpr (!DEBUG) {
    for (uint16_t i = 0; i < p0.get_capacity(); ++i) {
      if (!p0.is_valid_element(i)) { continue; }
      auto ij = p0.get_multidimensional_index(i);
      const uint n = n0 + uint(ij[0]), m = m0 + uint(ij[1]);
      if (m >= M || n >= N) { continue; }
      const uint out_row = SCATTER ? perm[m] : m;
      if (out_row == 0xffffffffu) { continue; }
      float bias = 0.0f;
      for (uint g = 0; g < G; ++g) {
        const float s = as_type<float>(uint(scales[ulong(n) * G + g]) << 16u);
        const float b = as_type<float>(uint(biases[ulong(n) * G + g]) << 16u);
        bias = fma(fma(8.0f, s, b), Xsum[ulong(m) * G + g], bias);
      }
      C[ulong(out_row) * N + n] = as_type<float>(acc_bits[i]) + bias;
    }
  }
}

#define W4_EXACT(NAME, BK, DEBUG, GROUPED, SCATTER) \
  template [[host_name(#NAME)]] kernel void na_int8_w4_exact_device_a<BK, DEBUG, GROUPED, SCATTER>( \
    device const int8_t*, device const uint*, device const ushort*, device const ushort*, \
    device const ushort*, device const float*, device const float*, device float*, \
    constant uint3&, device int32_t*, device const uint*, device const uint*, uint2, uint);
W4_EXACT(gemm_nax_w4a8_exact_gs64_device_a_bk64_vec4, 64, false, false, false)
W4_EXACT(gemm_nax_w4a8_exact_gs64_device_a_bk64_vec4_core, 64, true, false, false)
W4_EXACT(gemm_nax_w4a8_exact_gs64_device_a_bk128_vec4, 128, false, false, false)
W4_EXACT(gemm_nax_w4a8_exact_gs64_device_a_bk128_vec4_core, 128, true, false, false)
W4_EXACT(gemm_nax_w4a8_exact_grouped, 128, false, true, false)
W4_EXACT(gemm_nax_w4a8_exact_grouped_scatter, 128, false, true, true)
W4_EXACT(gemm_nax_w4a8_exact_grouped_core, 128, true, true, false)
W4_EXACT(gemm_nax_w4a8_exact_grouped_scatter_core, 128, true, true, true)

template <int BM, int BN, int SG, bool DEBUG>
kernel void na_int8_w8(
    device const int8_t* X [[buffer(0)]], device const int8_t* W [[buffer(1)]],
    device const float* S [[buffer(2)]], device const float* sa [[buffer(3)]],
    device float* C [[buffer(4)]], constant uint3& mnk [[buffer(5)]],
    device int32_t* core [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(mnk.x), N = int(mnk.y), K = int(mnk.z);
  const int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
  auto A = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>((device int8_t*)X, dextents<int32_t,2>(K, M));
  auto B = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>((device int8_t*)W, dextents<int32_t,2>(K, N));
  auto a = A.slice(0, m0); auto b = B.slice(0, n0);
  constexpr auto desc = tensor_ops::matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
  tensor_ops::matmul2d<desc, execution_simdgroups<SG>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
  op.run(a, b, acc);
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) { continue; }
    auto ij = acc.get_multidimensional_index(i);
    const int n = n0 + int(ij[0]), m = m0 + int(ij[1]);
    if (m >= M || n >= N) { continue; }
    if (DEBUG) { core[ulong(m) * N + n] = acc[i]; }
    else { C[ulong(m) * N + n] = (S[n] * sa[m]) * float(acc[i]); }
  }
}
#define W8(NAME, BM, BN, SG, DEBUG) \
  template [[host_name(#NAME)]] kernel void na_int8_w8<BM, BN, SG, DEBUG>( \
    device const int8_t*, device const int8_t*, device const float*, device const float*, \
    device float*, constant uint3&, device int32_t*, uint2);
W8(gemm_nax_w8a8,                64, 128, 8, false)
W8(gemm_nax_w8a8_128x128,       128, 128, 8, false)
W8(gemm_nax_w8a8_64x64,          64,  64, 4, false)
W8(gemm_nax_w8a8_core,           64, 128, 8, true)
W8(gemm_nax_w8a8_128x128_core,  128, 128, 8, true)
W8(gemm_nax_w8a8_64x64_core,     64,  64, 4, true)

// Production quantizer: kind 0 is contiguous, 1 gathers token rows from
// routing slots, 2 reads already padded SwiGLU rows. Sentinel rows are zero.
// Every row writes Xsum from the original f32 values and Xtot in group order.
kernel void na_int8_quant_rows(
    device const float* X [[buffer(0)]], device int8_t* Q [[buffer(1)]],
    device float* sa [[buffer(2)]], device float* Xsum [[buffer(3)]],
    device float* Xtot [[buffer(4)]], device const uint* perm [[buffer(5)]],
    constant uint4& dims [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint K = dims.y, G = K / 64u;
  const uint slot = dims.w == 0u ? row : perm[row];
  const bool valid = slot != 0xffffffffu;
  const uint source = dims.w == 1u && valid ? slot / dims.z : row;
  threadgroup float maxima[8];
  threadgroup float sums[128]; // K <= 8192, checked by the host.
  float mx = 0.0f;
  for (uint j = lid; j < K; j += 256u) {
    if (valid) { mx = max(mx, fabs(X[na_int8_row_offset(source, K) + j])); }
  }
  mx = simd_max(mx);
  if (lane == 0u) { maxima[sg] = mx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = maxima[0];
  for (uint j = 1u; j < 8u; ++j) { mx = max(mx, maxima[j]); }
  const float scale = mx / 127.0f;
  if (lid == 0u) { sa[row] = scale; }
  for (uint j = lid; j < K; j += 256u) {
    Q[na_int8_row_offset(row, K) + j] = !valid || scale == 0.0f ? int8_t(0)
        : int8_t(clamp(rint(X[na_int8_row_offset(source, K) + j] / scale), -127.0f, 127.0f));
  }
  for (uint g = lid; g < G; g += 256u) {
    float sum = 0.0f;
    if (valid) {
      _Pragma("clang loop unroll(disable)")
      for (uint j = 0u; j < 64u; ++j) { sum += X[na_int8_row_offset(source, K) + g * 64u + j]; }
    }
    sums[g] = sum;
    Xsum[ulong(row) * G + g] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0u) {
    float total = 0.0f;
    for (uint g = 0u; g < G; ++g) { total += sums[g]; }
    Xtot[row] = total;
  }
}

// Amendment 8: separate specializations preserve the existing per-token kernels.
// C-a weights and bias correction are unchanged; sa is now [M][K/64].
template <int BK, bool DEBUG, bool GROUPED = false, bool SCATTER = false>
kernel void na_int8_w4_exact_g64_device_a(
    device const int8_t* X [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* reserved [[buffer(3)]],
    device const ushort* biases [[buffer(4)]], device const float* sa [[buffer(5)]],
    device const float* Xsum [[buffer(6)]], device float* C [[buffer(7)]],
    constant uint3& mnk [[buffer(8)]], device int32_t* core [[buffer(9)]],
    device const uint* tile_expert [[buffer(10)]], device const uint* perm [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  constexpr uint BM = 64, BN = 128, SG = 8, GROUPS = BK / 64;
  static_assert(BK == 64 || BK == 128);
  const uint M = mnk.x, N = mnk.y, K = mnk.z, G = K / 64u;
  const uint m0 = tgid.y * BM, n0 = tgid.x * BN;
  if constexpr (GROUPED) {
    const uint expert = tile_expert[tgid.y];
    if (expert == 0xffffffffu) { return; }
    packed += ulong(expert) * N * (K / 8u);
    scales += ulong(expert) * N * G;
    biases += ulong(expert) * N * G;
  }
  threadgroup NaInt8Vec8 Bt8[BN * BK / 8];
  threadgroup float St[BN * GROUPS];
  threadgroup int8_t* Bt = (threadgroup int8_t*)Bt8;
  auto A = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>((device int8_t*)X, dextents<int32_t,2>(int32_t(K), int32_t(M)));
  auto B = tensor<threadgroup int8_t, dextents<int32_t,2>, tensor_inline>(Bt, dextents<int32_t,2>(BK, BN));
  auto first = A.slice(0, int32_t(m0));
  auto b0 = B.slice(0, 0);
  constexpr auto desc = tensor_ops::matmul2d_descriptor(BM, BN, 64, false, true, false,
      tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  tensor_ops::matmul2d<desc, execution_simdgroups<SG>> op;
  auto p0 = op.template get_destination_cooperative_tensor<decltype(first), decltype(b0), int32_t>();
  auto p1 = op.template get_destination_cooperative_tensor<decltype(first), decltype(b0), int32_t>();
  // Store float bits in the SAME cooperative layout as p0. A float MMA
  // destination for int8 operands need not have that layout (or be supported).
  // This tensor never enters op.run; as_type is a register bitcast, not a
  // numeric conversion, and all accumulation below is f32.
  auto acc_bits = op.template get_destination_cooperative_tensor<decltype(first), decltype(b0), int32_t>();
  for (uint16_t i = 0; i < p0.get_capacity(); ++i) {
    p0[i] = 0;
    if constexpr (GROUPS == 2) { p1[i] = 0; }
    acc_bits[i] = as_type<int32_t>(0.0f);
  }
  for (uint k0 = 0; k0 < K; k0 += BK) {
    for (uint v = lid; v < BN * BK / 32u; v += SG * 32u) {
      const uint first_word = v * 4u;
      const uint n = n0 + first_word / (BK / 8u);
      const uint j0 = (first_word % (BK / 8u)) * 8u;
      uint4 words(0);
      if (n < N) {
        words = *((device const uint4*)(packed + ulong(n) * (K / 8u) + (k0 + j0) / 8u));
      }
      _Pragma("clang loop unroll(full)")
      for (uint word = 0; word < 4u; ++word) {
        NaInt8Vec8 values(0);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 8u; ++j) {
          values[j] = n < N ? int8_t(int((words[word] >> (4u * j)) & 15u) - 8) : int8_t(0);
        }
        Bt8[first_word + word] = values;
      }
    }
    for (uint v = lid; v < BN * GROUPS; v += SG * 32u) {
      const uint n = n0 + v / GROUPS, g = k0 / 64u + v % GROUPS;
      St[v] = n < N ? as_type<float>(uint(scales[ulong(n) * G + g]) << 16u) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a0 = A.slice(int32_t(k0), int32_t(m0));
    op.run(a0, b0, p0);
    if constexpr (GROUPS == 2) {
      auto a1 = A.slice(int32_t(k0 + 64u), int32_t(m0));
      auto b1 = B.slice(64, 0);
      op.run(a1, b1, p1);
    }
    for (uint16_t i = 0; i < p0.get_capacity(); ++i) {
      if (p0.is_valid_element(i)) {
        auto ij = p0.get_multidimensional_index(i);
        const uint col = uint(ij[0]), n = n0 + col, m = m0 + uint(ij[1]);
        if constexpr (DEBUG) {
          if (m < M && n < N) {
            const uint out_row = SCATTER ? perm[m] : m;
            if (out_row != 0xffffffffu) {
              core[(ulong(out_row) * N + n) * G + k0 / 64u] = p0[i];
              if constexpr (GROUPS == 2) {
                core[(ulong(out_row) * N + n) * G + k0 / 64u + 1u] = p1[i];
              }
            }
          }
        } else {
          // Ragged fragments have no activation scale row to read.
          if (m < M && n < N) {
            const uint g = k0 / 64u;
            float acc_f32 = as_type<float>(acc_bits[i]);
            const float scale0 = St[col * GROUPS] * sa[ulong(m) * G + g];
            // A zero dot contributes nothing when the scale product overflows.
            // Retain every finite FMA, including its signed-zero behavior.
            if (p0[i] != 0 || isfinite(scale0)) {
              acc_f32 = fma(scale0, float(p0[i]), acc_f32);
            }
            if constexpr (GROUPS == 2) {
              const float scale1 = St[col * GROUPS + 1u] * sa[ulong(m) * G + g + 1u];
              if (p1[i] != 0 || isfinite(scale1)) {
                acc_f32 = fma(scale1, float(p1[i]), acc_f32);
              }
            }
            acc_bits[i] = as_type<int32_t>(acc_f32);
          }
        }
      }
      p0[i] = 0;
      if constexpr (GROUPS == 2) { p1[i] = 0; }
    }
    // All groups have consumed B and St before either stage is overwritten.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if constexpr (!DEBUG) {
    for (uint16_t i = 0; i < p0.get_capacity(); ++i) {
      if (!p0.is_valid_element(i)) { continue; }
      auto ij = p0.get_multidimensional_index(i);
      const uint n = n0 + uint(ij[0]), m = m0 + uint(ij[1]);
      if (m >= M || n >= N) { continue; }
      const uint out_row = SCATTER ? perm[m] : m;
      if (out_row == 0xffffffffu) { continue; }
      float bias = 0.0f;
      for (uint g = 0; g < G; ++g) {
        const float s = as_type<float>(uint(scales[ulong(n) * G + g]) << 16u);
        const float b = as_type<float>(uint(biases[ulong(n) * G + g]) << 16u);
        bias = fma(fma(8.0f, s, b), Xsum[ulong(m) * G + g], bias);
      }
      C[ulong(out_row) * N + n] = as_type<float>(acc_bits[i]) + bias;
    }
  }
}

#define W4_EXACT_G64(NAME, BK, DEBUG, GROUPED, SCATTER) \
  template [[host_name(#NAME)]] kernel void na_int8_w4_exact_g64_device_a<BK, DEBUG, GROUPED, SCATTER>( \
    device const int8_t*, device const uint*, device const ushort*, device const ushort*, \
    device const ushort*, device const float*, device const float*, device float*, \
    constant uint3&, device int32_t*, device const uint*, device const uint*, uint2, uint);
W4_EXACT_G64(gemm_nax_w4a8_exact_g64_device_a_bk64_vec4, 64, false, false, false)
W4_EXACT_G64(gemm_nax_w4a8_exact_g64_device_a_bk64_vec4_core, 64, true, false, false)
W4_EXACT_G64(gemm_nax_w4a8_exact_g64_device_a_bk128_vec4, 128, false, false, false)
W4_EXACT_G64(gemm_nax_w4a8_exact_g64_device_a_bk128_vec4_core, 128, true, false, false)
W4_EXACT_G64(gemm_nax_w4a8_exact_g64_grouped, 128, false, true, false)
W4_EXACT_G64(gemm_nax_w4a8_exact_g64_grouped_scatter, 128, false, true, true)
W4_EXACT_G64(gemm_nax_w4a8_exact_g64_grouped_core, 128, true, true, false)
W4_EXACT_G64(gemm_nax_w4a8_exact_g64_grouped_scatter_core, 128, true, true, true)

// Dense W8A8 with one exact int32 dot per 64 K values. Float fragments
// reuse the C-a integer cooperative layout; only the final channel scale S
// lies outside the group loop. Debug stores every P_g as [M][N][K/64].
template <bool DEBUG>
kernel void na_int8_w8_g64(
    device const int8_t* X [[buffer(0)]], device const int8_t* W [[buffer(1)]],
    device const float* S [[buffer(2)]], device const float* sa [[buffer(3)]],
    device float* C [[buffer(4)]], constant uint3& mnk [[buffer(5)]],
    device int32_t* core [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BM = 64, BN = 128, SG = 8;
  const int M = int(mnk.x), N = int(mnk.y), K = int(mnk.z), G = K / 64;
  const int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
  auto A = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>((device int8_t*)X, dextents<int32_t,2>(K, M));
  auto B = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>((device int8_t*)W, dextents<int32_t,2>(K, N));
  auto first_a = A.slice(0, m0); auto first_b = B.slice(0, n0);
  constexpr auto desc = tensor_ops::matmul2d_descriptor(BM, BN, 64, false, true, false,
      tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  tensor_ops::matmul2d<desc, execution_simdgroups<SG>> op;
  auto p = op.template get_destination_cooperative_tensor<decltype(first_a), decltype(first_b), int32_t>();
  auto acc_bits = op.template get_destination_cooperative_tensor<decltype(first_a), decltype(first_b), int32_t>();
  for (uint16_t i = 0; i < p.get_capacity(); ++i) {
    p[i] = 0;
    acc_bits[i] = as_type<int32_t>(0.0f);
  }
  for (int g = 0; g < G; ++g) {
    auto a = A.slice(g * 64, m0); auto b = B.slice(g * 64, n0);
    op.run(a, b, p);
    for (uint16_t i = 0; i < p.get_capacity(); ++i) {
      if (p.is_valid_element(i)) {
        auto ij = p.get_multidimensional_index(i);
        const int n = n0 + int(ij[0]), m = m0 + int(ij[1]);
        if (m < M && n < N) {
          if constexpr (DEBUG) { core[(ulong(m) * N + n) * G + g] = p[i]; }
          else { acc_bits[i] = as_type<int32_t>(fma(sa[ulong(m) * G + g], float(p[i]), as_type<float>(acc_bits[i]))); }
        }
      }
      p[i] = 0;
    }
  }
  if constexpr (!DEBUG) {
    for (uint16_t i = 0; i < p.get_capacity(); ++i) {
      if (!p.is_valid_element(i)) { continue; }
      auto ij = p.get_multidimensional_index(i);
      const int n = n0 + int(ij[0]), m = m0 + int(ij[1]);
      if (m < M && n < N) { C[ulong(m) * N + n] = S[n] * as_type<float>(acc_bits[i]); }
    }
  }
}
#define W8_G64(NAME, DEBUG) \
  template [[host_name(#NAME)]] kernel void na_int8_w8_g64<DEBUG>( \
    device const int8_t*, device const int8_t*, device const float*, device const float*, \
    device float*, constant uint3&, device int32_t*, uint2);
W8_G64(gemm_nax_w8a8_g64, false)
W8_G64(gemm_nax_w8a8_g64_core, true)

// One SIMD-group quantizes 64 consecutive K elements. Xsum uses the same
// ascending f32 additions as the per-token kernel, without reassociation.
// Gathering, padded SwiGLU rows and invalid routing slots keep the same ABI.
kernel void na_int8_quant_rows_gs64(
    device const float* X [[buffer(0)]], device int8_t* Q [[buffer(1)]],
    device float* sa [[buffer(2)]], device float* Xsum [[buffer(3)]],
    device float* Xtot [[buffer(4)]], device const uint* perm [[buffer(5)]],
    constant uint4& dims [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint K = dims.y, G = K / 64u;
  const uint slot = dims.w == 0u ? row : perm[row];
  const bool valid = slot != 0xffffffffu;
  const uint source = dims.w == 1u && valid ? slot / dims.z : row;
  threadgroup float sums[128];
  for (uint g = sg; g < G; g += 8u) {
    const uint j = g * 64u + lane;
    const float x0 = valid ? X[na_int8_row_offset(source, K) + j] : 0.0f;
    const float x1 = valid ? X[na_int8_row_offset(source, K) + j + 32u] : 0.0f;
    const float scale = simd_max(max(fabs(x0), fabs(x1))) / 127.0f;
    Q[na_int8_row_offset(row, K) + j] = scale == 0.0f ? int8_t(0) : int8_t(clamp(rint(x0 / scale), -127.0f, 127.0f));
    Q[na_int8_row_offset(row, K) + j + 32u] = scale == 0.0f ? int8_t(0) : int8_t(clamp(rint(x1 / scale), -127.0f, 127.0f));
    if (lane == 0u) {
      sa[ulong(row) * G + g] = scale;
      float sum = 0.0f;
      if (valid) {
        _Pragma("clang loop unroll(disable)")
        for (uint t = 0u; t < 64u; ++t) { sum += X[na_int8_row_offset(source, K) + g * 64u + t]; }
      }
      sums[g] = sum;
      Xsum[ulong(row) * G + g] = sum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0u) {
    float total = 0.0f;
    for (uint g = 0u; g < G; ++g) { total += sums[g]; }
    Xtot[row] = total;
  }
}

// Amendment 9 dense-exact: resident MLX u8 and bf16 metadata. GS128 reuses
// each weight scale for both 64-K activation groups. Output stride permits
// mixed decode aliases to read resident and prefill-owned sources separately.
template <int GS, int BK, bool DEBUG>
kernel void na_int8_w8_exact_g64_device_a(
    device const int8_t* X [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* reserved [[buffer(3)]],
    device const ushort* biases [[buffer(4)]], device const float* sa [[buffer(5)]],
    device const float* Xsum [[buffer(6)]], device float* C [[buffer(7)]],
    constant uint4& mnk [[buffer(8)]], device int32_t* core [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  constexpr uint BM = 64, BN = 128, SG = 8, GROUPS = BK / 64;
  static_assert(BK == 64 || BK == 128);
  static_assert(GS == 64 || GS == 128);
  const uint M = mnk.x, N = mnk.y, K = mnk.z, G = K / 64u;
  const uint WG = K / GS, ldc = mnk.w == 0u ? N : mnk.w;
  const uint m0 = tgid.y * BM, n0 = tgid.x * BN;
  threadgroup NaInt8Vec8 Bt8[BN * BK / 8];
  threadgroup float St[BN * GROUPS];
  threadgroup int8_t* Bt = (threadgroup int8_t*)Bt8;
  auto A = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>((device int8_t*)X, dextents<int32_t,2>(int32_t(K), int32_t(M)));
  auto B = tensor<threadgroup int8_t, dextents<int32_t,2>, tensor_inline>(Bt, dextents<int32_t,2>(BK, BN));
  auto first = A.slice(0, int32_t(m0));
  auto b0 = B.slice(0, 0);
  constexpr auto desc = tensor_ops::matmul2d_descriptor(BM, BN, 64, false, true, false,
      tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  tensor_ops::matmul2d<desc, execution_simdgroups<SG>> op;
  auto p0 = op.template get_destination_cooperative_tensor<decltype(first), decltype(b0), int32_t>();
  auto p1 = op.template get_destination_cooperative_tensor<decltype(first), decltype(b0), int32_t>();
  // Store float bits in the SAME cooperative layout as p0. A float MMA
  // destination for int8 operands need not have that layout (or be supported).
  // This tensor never enters op.run; as_type is a register bitcast, not a
  // numeric conversion, and all accumulation below is f32.
  auto acc_bits = op.template get_destination_cooperative_tensor<decltype(first), decltype(b0), int32_t>();
  for (uint16_t i = 0; i < p0.get_capacity(); ++i) {
    p0[i] = 0;
    if constexpr (GROUPS == 2) { p1[i] = 0; }
    acc_bits[i] = as_type<int32_t>(0.0f);
  }
  for (uint k0 = 0; k0 < K; k0 += BK) {
    // One uint4 holds sixteen u8 codes. Stage two signed eight-byte vectors
    // per load; subtracting 128 maps every code exactly to [-128, 127].
    for (uint v = lid; v < BN * BK / 16u; v += SG * 32u) {
      const uint first_word = v * 4u;
      const uint n = n0 + first_word / (BK / 4u);
      const uint j0 = (first_word % (BK / 4u)) * 4u;
      uint4 words(0);
      if (n < N) {
        words = *((device const uint4*)(packed + ulong(n) * (K / 4u) + (k0 + j0) / 4u));
      }
      _Pragma("clang loop unroll(full)")
      for (uint pair = 0; pair < 2u; ++pair) {
        NaInt8Vec8 values(0);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 8u; ++j) {
          values[j] = n < N ? int8_t(int((words[pair * 2u + j / 4u] >> (8u * (j % 4u))) & 255u) - 128) : int8_t(0);
        }
        Bt8[first_word / 2u + pair] = values;
      }
    }
    for (uint v = lid; v < BN * GROUPS; v += SG * 32u) {
      const uint n = n0 + v / GROUPS, g = k0 / 64u + v % GROUPS;
      St[v] = n < N ? as_type<float>(uint(scales[ulong(n) * WG + g * 64u / GS]) << 16u) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a0 = A.slice(int32_t(k0), int32_t(m0));
    op.run(a0, b0, p0);
    if constexpr (GROUPS == 2) {
      auto a1 = A.slice(int32_t(k0 + 64u), int32_t(m0));
      auto b1 = B.slice(64, 0);
      op.run(a1, b1, p1);
    }
    for (uint16_t i = 0; i < p0.get_capacity(); ++i) {
      if (p0.is_valid_element(i)) {
        auto ij = p0.get_multidimensional_index(i);
        const uint col = uint(ij[0]), n = n0 + col, m = m0 + uint(ij[1]);
        if constexpr (DEBUG) {
          if (m < M && n < N) {
            core[(ulong(m) * N + n) * G + k0 / 64u] = p0[i];
            if constexpr (GROUPS == 2) {
              core[(ulong(m) * N + n) * G + k0 / 64u + 1u] = p1[i];
            }
          }
        } else {
          // Ragged fragments have no activation scale row to read.
          if (m < M && n < N) {
            const uint g = k0 / 64u;
            float acc_f32 = as_type<float>(acc_bits[i]);
            const float scale0 = St[col * GROUPS] * sa[ulong(m) * G + g];
            // A zero dot contributes nothing when the scale product overflows.
            // Retain every finite FMA, including its signed-zero behavior.
            if (p0[i] != 0 || isfinite(scale0)) {
              acc_f32 = fma(scale0, float(p0[i]), acc_f32);
            }
            if constexpr (GROUPS == 2) {
              const float scale1 = St[col * GROUPS + 1u] * sa[ulong(m) * G + g + 1u];
              if (p1[i] != 0 || isfinite(scale1)) {
                acc_f32 = fma(scale1, float(p1[i]), acc_f32);
              }
            }
            acc_bits[i] = as_type<int32_t>(acc_f32);
          }
        }
      }
      p0[i] = 0;
      if constexpr (GROUPS == 2) { p1[i] = 0; }
    }
    // All groups have consumed B and St before either stage is overwritten.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if constexpr (!DEBUG) {
    for (uint16_t i = 0; i < p0.get_capacity(); ++i) {
      if (!p0.is_valid_element(i)) { continue; }
      auto ij = p0.get_multidimensional_index(i);
      const uint n = n0 + uint(ij[0]), m = m0 + uint(ij[1]);
      if (m >= M || n >= N) { continue; }
      float bias = 0.0f;
      for (uint g = 0; g < G; ++g) {
        const float s = as_type<float>(uint(scales[ulong(n) * WG + g * 64u / GS]) << 16u);
        const float b = as_type<float>(uint(biases[ulong(n) * WG + g * 64u / GS]) << 16u);
        bias = fma(fma(128.0f, s, b), Xsum[ulong(m) * G + g], bias);
      }
      C[ulong(m) * ldc + n] = as_type<float>(acc_bits[i]) + bias;
    }
  }
}

#define W8_EXACT_G64(NAME, GS, BK, DEBUG) \
  template [[host_name(#NAME)]] kernel void na_int8_w8_exact_g64_device_a<GS, BK, DEBUG>( \
    device const int8_t*, device const uint*, device const ushort*, device const ushort*, \
    device const ushort*, device const float*, device const float*, device float*, \
    constant uint4&, device int32_t*, uint2, uint);
W8_EXACT_G64(gemm_nax_w8a8_exact_g64_gs64_bk64, 64, 64, false)
W8_EXACT_G64(gemm_nax_w8a8_exact_g64_gs64_bk64_core, 64, 64, true)
W8_EXACT_G64(gemm_nax_w8a8_exact_g64_gs64_bk128, 64, 128, false)
W8_EXACT_G64(gemm_nax_w8a8_exact_g64_gs64_bk128_core, 64, 128, true)
W8_EXACT_G64(gemm_nax_w8a8_exact_g64_gs128_bk128, 128, 128, false)
W8_EXACT_G64(gemm_nax_w8a8_exact_g64_gs128_bk128_core, 128, 128, true)
