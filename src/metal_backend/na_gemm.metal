
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
// Full unrolling of the steps of 16 over K in the tiled NAX GEMMs: the
// compiler does not do it on its own, and the u4 GEMM [1024, 5120] × [17408]ᵀ goes
// from 50 to 57 TFLOP/s (from 43 to 55 on the down_proj). Same sequence of operations,
// bit-identical results. Kill-switch `SARAGOSSA_RUST_NAX_KK_UNROLL=0`, which
// defines the macro empty before this source. NOTE: only the single-B-tile GEMMs
// use it (`gemm_nax_coop_qb_tiled_u4`, `gemm_nax_u8_unroll`, `micro_gemm_*`).
// It slows the fused gate+up and the bf16×3 by 20 to 28 % (register pressure, probe
// `nax_kk_unroll_probe`); u8, gs128, align64 and grouped MoE are not measured.
#ifndef NAX_KK_UNROLL
#define NAX_KK_UNROLL _Pragma("clang loop unroll(full)")
#endif
// Unrolling of the fused gate+up, empty by default (the full unrolling
// slows it down); the `nax_kk_unroll_probe` probe tries a partial unrolling.
#ifndef NAX_KK_UNROLL_GU
#define NAX_KK_UNROLL_GU
#endif
kernel void gemm_nax(device const bfloat* Ap [[buffer(0)]],
                     device const bfloat* Bp [[buffer(1)]],
                     device float* Cp         [[buffer(2)]],
                     constant uint3& mnk       [[buffer(3)]],
                     uint2 tgid [[threadgroup_position_in_grid]]) {
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  auto A = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>((device bfloat*)Ap, dextents<int32_t,2>(int32_t(K), int32_t(M)));
  auto B = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>((device bfloat*)Bp, dextents<int32_t,2>(int32_t(N), int32_t(K)));
  auto C = tensor<device float,  dextents<int32_t,2>, tensor_inline>(Cp, dextents<int32_t,2>(int32_t(N), int32_t(M)));
  constexpr auto desc = tensor_ops::matmul2d_descriptor(
      64, 32, static_cast<int>(dynamic_extent), false, false, false);
  tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
  uint m0 = tgid.x * 64, n0 = tgid.y * 32;
  auto mA = A.slice(0, m0);
  auto mB = B.slice(n0, 0);
  auto mC = C.slice(n0, m0);
  op.run(mA, mB, mC);
}
// NOTE: The same bounded tensors as gemm_nax accept row-major B[N,K].
// A 32-column tile also covers narrow linear projections without padding the
// resident weight or changing the output stride (notably a four-column gate).
kernel void gemm_nax_bf16_nt(device const bfloat* Ap [[buffer(0)]],
                            device const bfloat* Bp [[buffer(1)]],
                            device float* Cp [[buffer(2)]],
                            constant uint3& mnk [[buffer(3)]],
                            uint2 tgid [[threadgroup_position_in_grid]]) {
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  auto A = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>((device bfloat*)Ap, dextents<int32_t,2>(int32_t(K), int32_t(M)));
  auto B = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>((device bfloat*)Bp, dextents<int32_t,2>(int32_t(K), int32_t(N)));
  auto C = tensor<device float, dextents<int32_t,2>, tensor_inline>(Cp, dextents<int32_t,2>(int32_t(N), int32_t(M)));
  constexpr auto desc = tensor_ops::matmul2d_descriptor(
      64, 32, static_cast<int>(dynamic_extent), false, true, false);
  tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
  uint m0 = tgid.x * 64, n0 = tgid.y * 32;
  auto mA = A.slice(0, m0);
  auto mB = B.slice(0, n0);
  auto mC = C.slice(n0, m0);
  op.run(mA, mB, mC);
}
kernel void gemm_nax_bf16_bn128(device const bfloat* Ap [[buffer(0)]],
                                device const bfloat* Bp [[buffer(1)]],
                                device float* Cp         [[buffer(2)]],
                                constant uint3& mnk       [[buffer(3)]],
                                uint2 tgid [[threadgroup_position_in_grid]]) {
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  auto A = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>((device bfloat*)Ap, dextents<int32_t,2>(int32_t(K), int32_t(M)));
  auto B = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>((device bfloat*)Bp, dextents<int32_t,2>(int32_t(N), int32_t(K)));
  auto C = tensor<device float,  dextents<int32_t,2>, tensor_inline>(Cp, dextents<int32_t,2>(int32_t(N), int32_t(M)));
  constexpr auto desc = tensor_ops::matmul2d_descriptor(
      64, 128, static_cast<int>(dynamic_extent), false, false, false);
  tensor_ops::matmul2d<desc, execution_simdgroups<8>> op;
  uint m0 = tgid.x * 64, n0 = tgid.y * 128;
  auto mA = A.slice(0, m0);
  auto mB = B.slice(n0, 0);
  auto mC = C.slice(n0, m0);
  op.run(mA, mB, mC);
}
// C[M,N] = A[M,K]·B[N,K]^T, A and B bf16 (dense non-transposed weight), f32 accumulation.
// matmul2d MPP 64×128 tiles on 8 simdgroups; requires N%128=0. Serves the
// decision models and the prefill of the dense bf16 Qwen LLMs (scope
// `DenseBf16X1Scope`): the activation is rounded to bf16 there, gap measured
// by KL in docs/perf/prefill-bf16.md.
// N grid in x: neighboring groups share the same A tile (64×K); at
// M=2048, N=12288, K=4096, 64 TFLOP/s against 26 with M in x, with identical results.
kernel void gemm_nax_bf16_nt_bn128(device const bfloat* Ap [[buffer(0)]],
                                   device const bfloat* Bp [[buffer(1)]],
                                   device float* Cp         [[buffer(2)]],
                                   constant uint3& mnk       [[buffer(3)]],
                                   uint2 tgid [[threadgroup_position_in_grid]]) {
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  auto A = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>((device bfloat*)Ap, dextents<int32_t,2>(int32_t(K), int32_t(M)));
  auto B = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>((device bfloat*)Bp, dextents<int32_t,2>(int32_t(K), int32_t(N)));
  auto C = tensor<device float,  dextents<int32_t,2>, tensor_inline>(Cp, dextents<int32_t,2>(int32_t(N), int32_t(M)));
  constexpr auto desc = tensor_ops::matmul2d_descriptor(
      64, 128, static_cast<int>(dynamic_extent), false, true, false);
  tensor_ops::matmul2d<desc, execution_simdgroups<8>> op;
  uint m0 = tgid.y * 64, n0 = tgid.x * 128;
  auto mA = A.slice(0, m0);
  auto mB = B.slice(0, n0);
  auto mC = C.slice(n0, m0);
  op.run(mA, mB, mC);
}
// Fused dense bf16 MLP of the prefill: the 64×128 tile of gate and that of up
// go through the same matmul2d as `gemm_nax_bf16_nt_bn128`, in cooperative
// tensors, then H = bf16(silu(g)·u) is written directly. Same expression
// as `swiglu_f32` followed by `f32_to_bf16`: bit-identical to the three-pass
// path, without the f32 gate, up and hidden buffers. Requires N%128=0.
kernel void gemm_nax_bf16_nt_gate_up_swiglu(device const bfloat* Ap [[buffer(0)]],
                                            device const bfloat* Gp [[buffer(1)]],
                                            device const bfloat* Up [[buffer(2)]],
                                            device bfloat* Hp       [[buffer(3)]],
                                            constant uint3& mnk     [[buffer(4)]],
                                            uint2 tgid [[threadgroup_position_in_grid]]) {
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  auto A = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>((device bfloat*)Ap, dextents<int32_t,2>(int32_t(K), int32_t(M)));
  auto G = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>((device bfloat*)Gp, dextents<int32_t,2>(int32_t(K), int32_t(N)));
  auto U = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>((device bfloat*)Up, dextents<int32_t,2>(int32_t(K), int32_t(N)));
  auto H = tensor<device bfloat, dextents<int32_t,2>, tensor_inline>(Hp, dextents<int32_t,2>(int32_t(N), int32_t(M)));
  constexpr auto desc = tensor_ops::matmul2d_descriptor(
      64, 128, static_cast<int>(dynamic_extent), false, true, false);
  tensor_ops::matmul2d<desc, execution_simdgroups<8>> op;
  uint m0 = tgid.y * 64, n0 = tgid.x * 128;
  auto mA = A.slice(0, m0);
  auto mG = G.slice(0, n0);
  auto mU = U.slice(0, n0);
  auto mH = H.slice(n0, m0);
  auto cG = op.get_destination_cooperative_tensor<decltype(mA), decltype(mG), float>();
  auto cU = op.get_destination_cooperative_tensor<decltype(mA), decltype(mU), float>();
  auto cH = op.get_destination_cooperative_tensor<decltype(mA), decltype(mG), bfloat>();
  op.run(mA, mG, cG);
  op.run(mA, mU, cU);
  _Pragma("clang loop unroll(full)")
  for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
    if (cG.is_valid_element(i)) {
      float g = cG[i];
      cH[i] = bfloat((g / (1.0f + exp(-g))) * cU[i]);
    }
  }
  cH.store(mH);
}
// ===== Port of qmm_t_nax brick 1: cooperative_tensor primitive with register fragments.
// Transcription of BaseNAXFrag (mlx steel/gemm/nax.h:27): 16x16 fragment, 8 elts/thread
// (2 rows x 4 cols, rows 8 apart), lane->coord mapping by bit-twiddling, 16x32x16
// MMA through mpp cooperative_tensor in registers. Probe = GEMM C[M,N]=A[M,K]·B[N,K]^T.
struct NaxFrag {
  static short2 get_coord() {
    ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
    short qid = lane >> 2;
    short fm = (qid & 4) | ((lane >> 1) & 3);
    short fn = ((qid & 2) | (lane & 1)) * 4;
    return short2(fn, fm);
  }
  static void load_a(thread metal::vec<bfloat,8>& dst, const device bfloat* src, int str_x) {
    short2 sc = get_coord();
    src += sc.y * str_x + sc.x;
    for (short i = 0; i < 2; i++)
      for (short j = 0; j < 4; j++)
        dst[i * 4 + j] = src[(i * 8) * str_x + j];
  }
  static void load_a_masked(thread metal::vec<bfloat,8>& dst, const device bfloat* src,
                            uint m_base, uint k_base, uint K, uint M) {
    short2 sc = get_coord();
    for (short i = 0; i < 2; i++) {
      uint row = m_base + uint(sc.y) + uint(i) * 8u;
      for (short j = 0; j < 4; j++) {
        uint col = k_base + uint(sc.x) + uint(j);
        dst[i * 4 + j] = (row < M) ? src[row * K + col] : bfloat(0.0f);
      }
    }
  }
  static void load_a_masked_mk(thread metal::vec<bfloat,8>& dst, const device bfloat* src,
                               uint m_base, uint k_base, uint K, uint M) {
    short2 sc = get_coord();
    for (short i = 0; i < 2; i++) {
      uint row = m_base + uint(sc.y) + uint(i) * 8u;
      for (short j = 0; j < 4; j++) {
        uint col = k_base + uint(sc.x) + uint(j);
        dst[i * 4 + j] = (row < M && col < K)
            ? src[row * K + col]
            : bfloat(0.0f);
      }
    }
  }
  static void store_c(const thread metal::vec<float,8>& src, device float* dst, int str_x) {
    short2 sc = get_coord();
    dst += sc.y * str_x + sc.x;
    for (short i = 0; i < 2; i++)
      for (short j = 0; j < 4; j++)
        dst[(i * 8) * str_x + j] = src[i * 4 + j];
  }
  static void store_c_masked_mn(const thread metal::vec<float,8>& src, device float* dst,
                                uint m_base, uint n_base, uint N, uint M) {
    short2 sc = get_coord();
    for (short i = 0; i < 2; i++) {
      uint row = m_base + uint(sc.y) + uint(i) * 8u;
      if (row < M) {
        for (short j = 0; j < 4; j++) {
          uint col = n_base + uint(sc.x) + uint(j);
          if (col < N) { dst[row * N + col] = src[i * 4 + j]; }
        }
      }
    }
  }
  static void store_c_masked(const thread metal::vec<float,8>& src, device float* dst,
                             uint m_base, uint n_base, uint N, uint M) {
    short2 sc = get_coord();
    for (short i = 0; i < 2; i++) {
      uint row = m_base + uint(sc.y) + uint(i) * 8u;
      if (row < M) {
        device float* row_dst = dst + row * N + n_base + uint(sc.x);
        for (short j = 0; j < 4; j++) { row_dst[j] = src[i * 4 + j]; }
      }
    }
  }
  // f32 SwiGLU on the gate/up accumulators then bf16 output, rows >= M ignored.
  // Same expression as `swiglu_f32` then `f32_to_bf16` (bfloat() rounding):
  // the dense gate+up+SwiGLU fusion stays bit-identical to the three separate passes.
  static void store_swiglu_bf16_masked(const thread metal::vec<float,8>& gate,
                                       const thread metal::vec<float,8>& up,
                                       device bfloat* dst, uint m_base, uint n_base, uint N, uint M) {
    short2 sc = get_coord();
    for (short i = 0; i < 2; i++) {
      uint row = m_base + uint(sc.y) + uint(i) * 8u;
      if (row < M) {
        device bfloat* row_dst = dst + row * N + n_base + uint(sc.x);
        for (short j = 0; j < 4; j++) {
          float g = gate[i * 4 + j];
          row_dst[j] = bfloat((g / (1.0f + exp(-g))) * up[i * 4 + j]);
        }
      }
    }
  }
  static void load_a_tg(thread metal::vec<bfloat,8>& dst, const threadgroup bfloat* src, int str_x) {
    short2 sc = get_coord();
    src += sc.y * str_x + sc.x;
    for (short i = 0; i < 2; i++)
      for (short j = 0; j < 4; j++)
        dst[i * 4 + j] = src[(i * 8) * str_x + j];
  }
  // Loads a 16×16 fragment of quantized u8 gs64 weights B[N,K] while dequantizing it
  // (packed u32 4-per-word, bf16 scales/biases per group of 64). n_base=row N, k_base=col K.
  static void load_b_quant(thread metal::vec<bfloat,8>& dst,
                           const device uint* packed, const device bfloat* scales,
                           const device bfloat* biases, uint n_base, uint k_base, uint K) {
    short2 sc = get_coord();
    uint groups = K / 64u;
    uint packed_cols = K / 4u;
    for (short i = 0; i < 2; i++) {
      uint nn = n_base + uint(sc.y) + uint(i) * 8u;
      for (short j = 0; j < 4; j++) {
        uint kk = k_base + uint(sc.x) + uint(j);
        uint word = packed[nn * packed_cols + (kk >> 2)];
        uint q = (word >> ((kk & 3u) * 8u)) & 0xffu;
        uint g = kk / 64u;
        float s = float(scales[nn * groups + g]);
        float b = float(biases[nn * groups + g]);
        dst[i * 4 + j] = bfloat(float(q) * s + b);
      }
    }
  }
  // u4 gs64 variant: 8 weights per u32 word.
  static void load_b_quant_u4(thread metal::vec<bfloat,8>& dst,
                              const device uint* packed, const device bfloat* scales,
                              const device bfloat* biases, uint n_base, uint k_base, uint K) {
    short2 sc = get_coord();
    uint groups = K / 64u;
    uint packed_cols = K / 8u;
    for (short i = 0; i < 2; i++) {
      uint nn = n_base + uint(sc.y) + uint(i) * 8u;
      for (short j = 0; j < 4; j++) {
        uint kk = k_base + uint(sc.x) + uint(j);
        uint word = packed[nn * packed_cols + (kk >> 3)];
        uint q = (word >> ((kk & 7u) * 4u)) & 0x0fu;
        uint g = kk / 64u;
        float s = float(scales[nn * groups + g]);
        float b = float(biases[nn * groups + g]);
        dst[i * 4 + j] = bfloat(float(q) * s + b);
      }
    }
  }
  // Dense gs128 variant: same packed layout, but one scale/bias covers 128 K columns.
  static void load_b_quant_gs128(thread metal::vec<bfloat,8>& dst,
                                 const device uint* packed, const device bfloat* scales,
                                 const device bfloat* biases, uint n_base, uint k_base, uint K) {
    short2 sc = get_coord();
    uint groups = K / 128u;
    uint packed_cols = K / 4u;
    for (short i = 0; i < 2; i++) {
      uint nn = n_base + uint(sc.y) + uint(i) * 8u;
      for (short j = 0; j < 4; j++) {
        uint kk = k_base + uint(sc.x) + uint(j);
        uint word = packed[nn * packed_cols + (kk >> 2)];
        uint q = (word >> ((kk & 3u) * 8u)) & 0xffu;
        uint g = kk / 128u;
        float s = float(scales[nn * groups + g]);
        float b = float(biases[nn * groups + g]);
        dst[i * 4 + j] = bfloat(float(q) * s + b);
      }
    }
  }
  // A 16×16 fragment from an f32 lhs (speculative verification), rows ≥ M zeroed.
  // SPLIT: hi = bf16(x), lo = bf16(x - hi) for a "bf16×3" product close to f32.
  template <bool SPLIT>
  static void load_a_f32_masked(thread metal::vec<bfloat,8>& hi, thread metal::vec<bfloat,8>& lo,
                                const device float* src, uint m_base, uint k_base, uint K, uint M) {
    short2 sc = get_coord();
    for (short i = 0; i < 2; i++) {
      uint row = m_base + uint(sc.y) + uint(i) * 8u;
      const device float* p = src + row * K + k_base + uint(sc.x);
      for (short j = 0; j < 4; j++) {
        float x = (row < M) ? p[j] : 0.0f;
        bfloat h = bfloat(x);
        hi[i * 4 + j] = h;
        if (SPLIT) { lo[i * 4 + j] = bfloat(x - float(h)); }
      }
    }
  }
  // u4 gs64 B 16×16 fragment: one u32 word (8 weights) and one scale/bias per row.
  template <bool SPLIT>
  static void load_b_u4_split(thread metal::vec<bfloat,8>& hi, thread metal::vec<bfloat,8>& lo,
                              const device uint* packed, const device bfloat* scales,
                              const device bfloat* biases, uint n_base, uint k_base, uint K) {
    short2 sc = get_coord();
    uint groups = K / 64u;
    uint packed_cols = K / 8u;
    uint kk = k_base + uint(sc.x);
    uint shift = (kk & 7u) * 4u;
    for (short i = 0; i < 2; i++) {
      uint nn = n_base + uint(sc.y) + uint(i) * 8u;
      uint word = packed[nn * packed_cols + (kk >> 3)] >> shift;
      float s = float(scales[nn * groups + (kk >> 6)]);
      float b = float(biases[nn * groups + (kk >> 6)]);
      for (short j = 0; j < 4; j++) {
        float w = float((word >> (4u * uint(j))) & 0x0fu) * s + b;
        bfloat h = bfloat(w);
        hi[i * 4 + j] = h;
        if (SPLIT) { lo[i * 4 + j] = bfloat(w - float(h)); }
      }
    }
  }
  static void store_c_tg(const thread metal::vec<float,8>& src, threadgroup float* dst, int str_x) {
    short2 sc = get_coord();
    dst += sc.y * str_x + sc.x;
    for (short i = 0; i < 2; i++)
      for (short j = 0; j < 4; j++)
        dst[(i * 8) * str_x + j] = src[i * 4 + j];
  }
  // Loads a 16×16 A fragment by GATHERING from input[token] (token=perm[row]/top_k),
  // f32→bf16. Padding (perm sentinel) → 0. Fuses the gather INTO the GEMM (zero buffer).
  static void load_a_gathered(thread metal::vec<bfloat,8>& dst, const device float* input,
                              const device uint* perm, uint m0, uint k_base, uint K, uint top_k) {
    short2 sc = get_coord();
    for (short i = 0; i < 2; i++) {
      uint row = m0 + uint(sc.y) + uint(i) * 8u;
      uint slot = perm[row];
      if (slot == 0xFFFFFFFFu) {
        for (short j = 0; j < 4; j++) { dst[i * 4 + j] = bfloat(0.0f); }
      } else {
        const device float* src = input + (slot / top_k) * K + k_base + uint(sc.x);
        for (short j = 0; j < 4; j++) { dst[i * 4 + j] = bfloat(src[j]); }
      }
    }
  }
  // Writes the 16×32 C fragment by SCATTERING to C[slot] (slot=perm[row]). Padding ignored.
  static void store_c_scattered(const thread metal::vec<float,8>& src, device float* C,
                                const device uint* perm, uint m0, uint n0, uint N) {
    short2 sc = get_coord();
    for (short i = 0; i < 2; i++) {
      uint row = m0 + uint(sc.y) + uint(i) * 8u;
      uint slot = perm[row];
      if (slot != 0xFFFFFFFFu) {
        device float* dst = C + slot * N + n0 + uint(sc.x);
        for (short j = 0; j < 4; j++) { dst[j] = src[i * 4 + j]; }
      }
    }
  }
  static void store_swiglu_bf16(const thread metal::vec<float,8>& gate,
                                const thread metal::vec<float,8>& up,
#ifdef SARAGOSSA_TEST_SWIGLU
                                device bfloat* dst, int str_x,
                                device float4* trace = nullptr, device const uint* slots = nullptr) {
#else
                                device bfloat* dst, int str_x) {
#endif
    short2 sc = get_coord();
    dst += sc.y * str_x + sc.x;
    for (short i = 0; i < 2; i++) {
      for (short j = 0; j < 4; j++) {
        short idx = i * 4 + j;
        float g = gate[idx];
#ifdef SARAGOSSA_TEST_SWIGLU
        float pre = (g / (1.0f + exp(-g))) * up[idx];
        bfloat post = bfloat(pre);
        dst[(i * 8) * str_x + j] = post;
        // Scatter only live rows, in the same slot order as the down projection.
        if (trace != nullptr) {
          uint slot = slots[sc.y + i * 8];
          if (slot != 0xFFFFFFFFu) {
            trace[slot * uint(str_x) + uint(sc.x + j)] = float4(g, up[idx], pre, float(post));
          }
        }
#else
        dst[(i * 8) * str_x + j] = bfloat((g / (1.0f + exp(-g))) * up[idx]);
#endif
      }
    }
  }
  static void mma(thread metal::vec<float,8>& Cn0, thread metal::vec<float,8>& Cn1,
                  const thread metal::vec<bfloat,8>& A,
                  const thread metal::vec<bfloat,8>& Bn0, const thread metal::vec<bfloat,8>& Bn1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    for (short i = 0; i < 8; i++) ct_a[i] = A[i];
    for (short i = 0; i < 8; i++) { ct_b[i] = Bn0[i]; ct_b[8 + i] = Bn1[i]; }
    for (short i = 0; i < 8; i++) { ct_c[i] = Cn0[i]; ct_c[8 + i] = Cn1[i]; }
    op.run(ct_a, ct_b, ct_c);
    for (short i = 0; i < 8; i++) { Cn0[i] = ct_c[i]; Cn1[i] = ct_c[8 + i]; }
  }
};
// Port of qmm_t_nax brick 3: naive GEMM (fastest measured) + B dequantization IN the kernel.
// A bf16 [M,K], B u8 gs64 weights (packed/scales/biases) [N,K], C f32 [M,N]. C=A·deq(B)^T.
// Zero bf16 materialization (the weight stays packed, dequantized per fragment). Grid (M/16,N/32).
kernel void gemm_nax_coop_qb(device const bfloat* A [[buffer(0)]],
                             device const uint* Bp   [[buffer(1)]],
                             device const bfloat* Bs [[buffer(2)]],
                             device const bfloat* Bb [[buffer(3)]],
                             device float* C         [[buffer(4)]],
                             constant uint3& mnk     [[buffer(5)]],
                             uint2 tgid [[threadgroup_position_in_grid]]) {
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  uint m0 = tgid.x * 16u, n0 = tgid.y * 32u;
  metal::vec<float,8> Cn0 = float(0), Cn1 = float(0);
  for (uint k = 0; k < K; k += 16u) {
    metal::vec<bfloat,8> Af, Bn0, Bn1;
    NaxFrag::load_a_masked(Af, A, m0, k, K, M);
    NaxFrag::load_b_quant(Bn0, Bp, Bs, Bb, n0, k, K);
    NaxFrag::load_b_quant(Bn1, Bp, Bs, Bb, n0 + 16u, k, K);
    NaxFrag::mma(Cn0, Cn1, Af, Bn0, Bn1);
  }
  NaxFrag::store_c_masked(Cn0, C, m0, n0, N, M);
  NaxFrag::store_c_masked(Cn1, C, m0, n0 + 16u, N, M);
}
// Dense gs128 variant. M and N must be aligned to 16×32 on the Rust gate side.
kernel void gemm_nax_coop_qb_gs128(device const bfloat* A [[buffer(0)]],
                                   device const uint* Bp   [[buffer(1)]],
                                   device const bfloat* Bs [[buffer(2)]],
                                   device const bfloat* Bb [[buffer(3)]],
                                   device float* C         [[buffer(4)]],
                                   constant uint3& mnk     [[buffer(5)]],
                                   uint2 tgid [[threadgroup_position_in_grid]]) {
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  uint m0 = tgid.x * 16u, n0 = tgid.y * 32u;
  metal::vec<float,8> Cn0 = float(0), Cn1 = float(0);
  for (uint k = 0; k < K; k += 16u) {
    metal::vec<bfloat,8> Af, Bn0, Bn1;
    NaxFrag::load_a_masked(Af, A, m0, k, K, M);
    NaxFrag::load_b_quant_gs128(Bn0, Bp, Bs, Bb, n0, k, K);
    NaxFrag::load_b_quant_gs128(Bn1, Bp, Bs, Bb, n0 + 16u, k, K);
    NaxFrag::mma(Cn0, Cn1, Af, Bn0, Bn1);
  }
  NaxFrag::store_c_masked(Cn0, C, m0, n0, N, M);
  NaxFrag::store_c_masked(Cn1, C, m0, n0 + 16u, N, M);
}
static void load_b_tile_quant_gs64_scalar(threadgroup bfloat* Ws,
                                   const device uint* Bp,
                                   const device bfloat* Bs,
                                   const device bfloat* Bb,
                                   uint n0,
                                   uint k0,
                                   uint N,
                                   uint K,
                                   uint lid,
                                   uint threads) {
  constexpr uint BN = 64, BK = 64;
  uint packed_cols = K / 4u;
  uint groups = K / 64u;
  for (uint idx = lid; idx < BN * BK; idx += threads) {
    uint nl = idx / BK, kl = idx - nl * BK;
    uint nn = n0 + nl, kk = k0 + kl;
    bfloat w = bfloat(0.0f);
    if (nn < N && kk < K) {
      uint word = Bp[nn * packed_cols + (kk >> 2u)];
      uint q = (word >> ((kk & 3u) * 8u)) & 0xffu;
      uint g = kk / 64u;
      float s = float(Bs[nn * groups + g]);
      float b = float(Bb[nn * groups + g]);
      w = bfloat(float(q) * s + b);
    }
    Ws[idx] = w;
  }
}
// Half a gs64 row per thread amortizes the affine reads over 32 weights. Keep
// scalar uint fetches: legal buffer offsets need only four-byte alignment, not
// the sixteen-byte alignment of uint4. The destination keeps the original BK
// stride; padding it would change the layout consumed by the MMA.
static void load_b_tile_quant_gs64(threadgroup bfloat* Ws,
                                   const device uint* Bp,
                                   const device bfloat* Bs,
                                   const device bfloat* Bb,
                                   uint n0,
                                   uint k0,
                                   uint N,
                                   uint K,
                                   uint lid,
                                   uint threads) {
  constexpr uint BN = 64, BK = 64;
  // Preserve the scalar indexing for partial rows/groups and offset K tiles.
  // In particular, do not round the legacy packed/group row strides upward.
  if (threads != 128u || K % BK != 0u || k0 % BK != 0u ||
      k0 + BK > K || n0 + BN > N) {
    load_b_tile_quant_gs64_scalar(Ws, Bp, Bs, Bb, n0, k0, N, K, lid, threads);
    return;
  }
  uint nl = lid >> 1u;
  uint kl0 = (lid & 1u) * 32u;
  uint nn = n0 + nl;
  uint g = nn * (K / 64u) + k0 / 64u;
  float s = float(Bs[g]);
  float b = float(Bb[g]);
  const device uint* src = Bp + nn * (K / 4u) + (k0 + kl0) / 4u;
  uint words[8];
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 8u; i++) {
    words[i] = src[i];
  }
  // Callers allocate vec<bfloat,8>; BK and kl0 preserve its 16-byte alignment.
  threadgroup metal::vec<bfloat,8>* dst =
      (threadgroup metal::vec<bfloat,8>*)(Ws + nl * BK + kl0);
  _Pragma("clang loop unroll(full)")
  for (uint v = 0; v < 4u; v++) {
    metal::vec<bfloat,8> out;
    _Pragma("clang loop unroll(full)")
    for (uint j = 0; j < 8u; j++) {
      uint q = (words[v * 2u + j / 4u] >> ((j & 3u) * 8u)) & 0xffu;
      // Keep the scalar float expression and its single bf16 rounding, including
      // the compiler's existing contraction policy; bf16 affine math would drift.
      out[j] = bfloat(float(q) * s + b);
    }
    dst[v] = out;
  }
}
// Vectorized variant of the u4 gs64 loader for BK = 64 = group_size: each thread
// (128 per threadgroup) dequantizes half a row of the tile (32 weights = 4 u32
// words) with ONE scale and ONE bias read once, against one word + scale + bias
// re-read per weight in the scalar version (16 times fewer device reads).
// Ws is padded to BKP = BK + 8 columns to spread the fragments over the banks.
// Precondition: K % 64 == 0 and k0 + 64 <= K (no mask on K).
// SPLIT: Wl additionally receives lo = bf16(w - hi), the dequantized f32 weight being
// w = q·s + b; hi + lo carries ~16 mantissa bits instead of 8.
template <bool SPLIT>
static void load_b_tile_quant_u4_gs64_split(threadgroup bfloat* Ws,
                                            threadgroup bfloat* Wl,
                                            const device uint* Bp,
                                          const device bfloat* Bs,
                                          const device bfloat* Bb,
                                          uint n0,
                                          uint k0,
                                          uint N,
                                          uint K,
                                          uint lid) {
  constexpr uint BKP = 64u + 8u;
  uint nl = lid >> 1u;
  uint kl0 = (lid & 1u) * 32u;
  uint nn = n0 + nl;
  // Ws is declared as vec<bfloat,8> by the callers: the stores of 8 weights
  // are 16-byte aligned (row stride 144 bytes, offsets multiples of 16).
  threadgroup metal::vec<bfloat,8>* dst =
      (threadgroup metal::vec<bfloat,8>*)(Ws + nl * BKP + kl0);
  threadgroup metal::vec<bfloat,8>* dst_lo =
      (threadgroup metal::vec<bfloat,8>*)(Wl + nl * BKP + kl0);
  if (nn >= N) {
    for (uint w = 0; w < 4u; w++) {
      dst[w] = metal::vec<bfloat,8>(bfloat(0.0f));
      if (SPLIT) { dst_lo[w] = metal::vec<bfloat,8>(bfloat(0.0f)); }
    }
    return;
  }
  uint packed_cols = K / 8u;
  uint groups = K / 64u;
  uint g = k0 / 64u;
  float s = float(Bs[nn * groups + g]);
  float b = float(Bb[nn * groups + g]);
  const device metal::vec<uint,4>* src =
      (const device metal::vec<uint,4>*)(Bp + nn * packed_cols + ((k0 + kl0) >> 3u));
  metal::vec<uint,4> words = *src;
  for (uint w = 0; w < 4u; w++) {
    uint word = words[w];
    metal::vec<bfloat,8> out, out_lo;
    for (uint j = 0; j < 8u; j++) {
      float v = float((word >> (4u * j)) & 0x0fu) * s + b;
      out[j] = bfloat(v);
      if (SPLIT) { out_lo[j] = bfloat(v - float(out[j])); }
    }
    dst[w] = out;
    if (SPLIT) { dst_lo[w] = out_lo; }
  }
}
static void load_b_tile_quant_u4_gs64_vec(threadgroup bfloat* Ws,
                                          const device uint* Bp,
                                          const device bfloat* Bs,
                                          const device bfloat* Bb,
                                          uint n0,
                                          uint k0,
                                          uint N,
                                          uint K,
                                          uint lid) {
  load_b_tile_quant_u4_gs64_split<false>(Ws, Ws, Bp, Bs, Bb, n0, k0, N, K, lid);
}
// u3/u5/u6 gs64 loader of the same geometry: the half row of 32 weights occupies
// 32·BITS bits, i.e. BITS aligned u32 words (k0 % 64 == 0, kl0 ∈ {0, 32}).
// Codes extracted LSB-first like the qmv, a code possibly crossing a word.
template <uint BITS>
static void load_b_tile_quant_ub_gs64_vec(threadgroup bfloat* Ws,
                                          const device uint* Bp,
                                          const device bfloat* Bs,
                                          const device bfloat* Bb,
                                          uint n0,
                                          uint k0,
                                          uint N,
                                          uint K,
                                          uint lid) {
  constexpr uint BKP = 64u + 8u;
  uint nl = lid >> 1u;
  uint kl0 = (lid & 1u) * 32u;
  uint nn = n0 + nl;
  threadgroup metal::vec<bfloat,8>* dst =
      (threadgroup metal::vec<bfloat,8>*)(Ws + nl * BKP + kl0);
  if (nn >= N) {
    for (uint w = 0; w < 4u; w++) {
      dst[w] = metal::vec<bfloat,8>(bfloat(0.0f));
    }
    return;
  }
  uint packed_cols = K * BITS / 32u;
  uint groups = K / 64u;
  uint g = k0 / 64u;
  float s = float(Bs[nn * groups + g]);
  float b = float(Bb[nn * groups + g]);
  const device uint* src = Bp + nn * packed_cols + (k0 + kl0) * BITS / 32u;
  uint words[BITS];
  for (uint i = 0; i < BITS; i++) {
    words[i] = src[i];
  }
  for (uint w = 0; w < 4u; w++) {
    metal::vec<bfloat,8> out;
    for (uint j = 0; j < 8u; j++) {
      uint bit = (w * 8u + j) * BITS;
      uint word = bit / 32u;
      uint shift = bit % 32u;
      uint q = words[word] >> shift;
      if (shift + BITS > 32u) {
        q |= words[word + 1u] << (32u - shift);
      }
      out[j] = bfloat(float(q & ((1u << BITS) - 1u)) * s + b);
    }
    dst[w] = out;
  }
}
static void load_b_tile_quant_gs128(threadgroup bfloat* Ws,
                                    const device uint* Bp,
                                    const device bfloat* Bs,
                                    const device bfloat* Bb,
                                    uint n0,
                                    uint k0,
                                    uint N,
                                    uint K,
                                    uint lid,
                                    uint threads) {
  constexpr uint BN = 64, BK = 64;
  uint packed_cols = K / 4u;
  uint groups = K / 128u;
  for (uint idx = lid; idx < BN * BK; idx += threads) {
    uint nl = idx / BK, kl = idx - nl * BK;
    uint nn = n0 + nl, kk = k0 + kl;
    bfloat w = bfloat(0.0f);
    if (nn < N && kk < K) {
      uint word = Bp[nn * packed_cols + (kk >> 2u)];
      uint q = (word >> ((kk & 3u) * 8u)) & 0xffu;
      uint g = kk / 128u;
      float s = float(Bs[nn * groups + g]);
      float b = float(Bb[nn * groups + g]);
      w = bfloat(float(q) * s + b);
    }
    Ws[idx] = w;
  }
}
// Tiled quantized NA GEMM: BM=BN=BK=64, WM=WN=2. Each threadgroup dequantizes
// a B u8→bf16 tile into threadgroup memory, then 4 simdgroups each compute
// 32x32 of C with two M fragments. Zero materialization of the global bf16 weight.
kernel void gemm_nax_coop_qb_tiled(device const bfloat* A [[buffer(0)]],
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
    load_b_tile_quant_gs64(Ws, Bp, Bs, Bb, n0, k, N, K, lid, WM * WN * 32u);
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
// Card 37: FAST-only u8 family. The Rust gate guarantees whole K groups,
// whole N tiles, and 16-byte packed offsets for VECTOR. Keep the legacy
// kernels above/below intact for flag-off and ineligible views.
template <uint GS, uint BN, uint THREADS, bool VECTOR>
static void load_b_tile_u8_fast(threadgroup bfloat* Ws,
                              const device uint* Bp,
                              const device bfloat* Bs,
                              const device bfloat* Bb,
                              uint n0, uint k0, uint K, uint lid,
                              bool reload_affine,
                              thread float* scales, thread float* biases) {
  constexpr uint STRIDE = VECTOR ? 72u : 64u;
  for (uint segment = lid, slot = 0; segment < BN * 2u; segment += THREADS, slot++) {
    uint nl = segment / 2u, kl = (segment & 1u) * 32u;
    uint nn = n0 + nl;
    if (reload_affine) {
      uint group = nn * (K / GS) + k0 / GS;
      scales[slot] = float(Bs[group]);
      biases[slot] = float(Bb[group]);
    }
    float s = scales[slot], b = biases[slot];
    const device uint* src = Bp + nn * (K / 4u) + (k0 + kl) / 4u;
    uint words[8];
    if (VECTOR) {
      // K%GS == 0, GS in {64,128}, k0%64 == 0, kl in {0,32}.
      // Together with the host's offset guard every uint4 is 16-byte aligned.
      const device uint4* src4 = (const device uint4*)src;
      uint4 lo = src4[0], hi = src4[1];
      for (uint i = 0; i < 4u; i++) {
        words[i] = lo[i];
        words[i + 4u] = hi[i];
      }
    } else {
      for (uint i = 0; i < 8u; i++) { words[i] = src[i]; }
    }
    threadgroup metal::vec<bfloat,8>* dst =
        (threadgroup metal::vec<bfloat,8>*)(Ws + nl * STRIDE + kl);
    for (uint v = 0; v < 4u; v++) {
      metal::vec<bfloat,8> out;
      for (uint j = 0; j < 8u; j++) {
        uint q = (words[v * 2u + j / 4u] >> ((j & 3u) * 8u)) & 0xffu;
        // Same f32 affine expression, contraction policy and bf16 rounding
        // as T. Padding changes addresses, never operand values or MMA order.
        out[j] = bfloat(float(q) * s + b);
      }
      dst[v] = out;
    }
  }
}

template <uint GS, uint BM, uint BN, bool VECTOR>
kernel void gemm_nax_u8_fast(device const bfloat* A [[buffer(0)]],
                            device const uint* Bp [[buffer(1)]],
                            device const bfloat* Bs [[buffer(2)]],
                            device const bfloat* Bb [[buffer(3)]],
                            device float* C [[buffer(4)]],
                            constant uint4& dims [[buffer(5)]],
                            uint3 tile [[threadgroup_position_in_grid]],
                            uint lid [[thread_index_in_threadgroup]],
                            uint sgid [[simdgroup_index_in_threadgroup]]) {
  uint M = dims.x, N = dims.y, K = dims.z, splits = dims.w;
  constexpr uint BK = 64u, STRIDE = VECTOR ? 72u : 64u;
  constexpr uint WN = BN / 32u, THREADS = (BM / 32u) * WN * 32u;
  constexpr uint SLOTS = BN * 2u / THREADS;
  threadgroup metal::vec<bfloat,8> Ws8[BN * STRIDE / 8u];
  threadgroup bfloat* Ws = (threadgroup bfloat*)Ws8;
  float scales[SLOTS], biases[SLOTS];
  // N-first grid improves contiguous weight-tile scheduling. Each z plane
  // owns one f32 partial matrix; no two threadgroups write the same element.
  uint n0 = tile.x * BN, ns = (sgid % WN) * 32u;
  uint m0 = tile.y * BM + (sgid / WN) * 32u;
  uint begin = ((K / BK) * tile.z / splits) * BK;
  uint end = ((K / BK) * (tile.z + 1u) / splits) * BK;
  device float* out = C + size_t(tile.z) * M * N;
  metal::vec<float,8> c0a = float(0), c0b = float(0), c1a = float(0), c1b = float(0);
  for (uint k = begin; k < end; k += BK) {
    // gs128 reuses the same affine pair across both BK64 tiles.
    load_b_tile_u8_fast<GS, BN, THREADS, VECTOR>(
        Ws, Bp, Bs, Bb, n0, k, K, lid, k == begin || k % GS == 0u, scales, biases);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 16u) {
      metal::vec<bfloat,8> af0, af1, b0, b1;
      NaxFrag::load_a_masked(af0, A, m0, k + kk, K, M);
      NaxFrag::load_a_masked(af1, A, m0 + 16u, k + kk, K, M);
      NaxFrag::load_a_tg(b0, Ws + ns * STRIDE + kk, int(STRIDE));
      NaxFrag::load_a_tg(b1, Ws + (ns + 16u) * STRIDE + kk, int(STRIDE));
      NaxFrag::mma(c0a, c0b, af0, b0, b1);
      NaxFrag::mma(c1a, c1b, af1, b0, b1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  NaxFrag::store_c_masked(c0a, out, m0, n0 + ns, N, M);
  NaxFrag::store_c_masked(c0b, out, m0, n0 + ns + 16u, N, M);
  NaxFrag::store_c_masked(c1a, out, m0 + 16u, n0 + ns, N, M);
  NaxFrag::store_c_masked(c1b, out, m0 + 16u, n0 + ns + 16u, N, M);
}
#define U8_FAST(NAME, GS, BM, BN, VECTOR) template [[host_name(#NAME)]] kernel void \
    gemm_nax_u8_fast<GS, BM, BN, VECTOR>(device const bfloat*, device const uint*, \
    device const bfloat*, device const bfloat*, device float*, constant uint4&, uint3, uint, uint);
U8_FAST(gemm_nax_u8_gs64_m32n32, 64u, 32u, 32u, false)
U8_FAST(gemm_nax_u8_gs64_m32n32_vec, 64u, 32u, 32u, true)
U8_FAST(gemm_nax_u8_gs64_m32n64, 64u, 32u, 64u, false)
U8_FAST(gemm_nax_u8_gs64_m32n64_vec, 64u, 32u, 64u, true)
U8_FAST(gemm_nax_u8_gs64_m64n64, 64u, 64u, 64u, false)
U8_FAST(gemm_nax_u8_gs64_m64n64_vec, 64u, 64u, 64u, true)
U8_FAST(gemm_nax_u8_gs128_m32n32, 128u, 32u, 32u, false)
U8_FAST(gemm_nax_u8_gs128_m32n32_vec, 128u, 32u, 32u, true)
U8_FAST(gemm_nax_u8_gs128_m32n64, 128u, 32u, 64u, false)
U8_FAST(gemm_nax_u8_gs128_m32n64_vec, 128u, 32u, 64u, true)
U8_FAST(gemm_nax_u8_gs128_m64n64, 128u, 64u, 64u, false)
U8_FAST(gemm_nax_u8_gs128_m64n64_vec, 128u, 64u, 64u, true)
// HC down: WN=1 gives both SIMD groups the same B tile. Each of the 64
// threads stages one 32-weight segment, retaining the 32x32 K16 loop.
U8_FAST(gemm_nax_u8_gs64_m64n32, 64u, 64u, 32u, false)
U8_FAST(gemm_nax_u8_gs64_m64n32_vec, 64u, 64u, 32u, true)
#undef U8_FAST

// Card 39: keep the card 37 vec pipelines above as the A/B reference. Reuse
// their affine loader and f32 stores; only the K16 loop and full A loads change.
template <uint GS, uint BM>
kernel void gemm_nax_u8_unroll(device const bfloat* A [[buffer(0)]],
                              device const uint* Bp [[buffer(1)]],
                              device const bfloat* Bs [[buffer(2)]],
                              device const bfloat* Bb [[buffer(3)]],
                              device float* C [[buffer(4)]],
                              constant uint4& dims [[buffer(5)]],
                              uint3 tile [[threadgroup_position_in_grid]],
                              uint lid [[thread_index_in_threadgroup]],
                              uint sgid [[simdgroup_index_in_threadgroup]]) {
  uint M = dims.x, N = dims.y, K = dims.z, splits = dims.w;
  constexpr uint BN = 64u, BK = 64u, STRIDE = 72u;
  constexpr uint WM = BM / 32u, WN = 2u, THREADS = WM * WN * 32u;
  // At BM128 half the threads have no dequant segment. Keep a valid
  // register array for those lanes, even when the ratio is below one.
  constexpr uint SLOTS = (BN * 2u + THREADS - 1u) / THREADS;
  threadgroup metal::vec<bfloat,8> Ws8[BN * STRIDE / 8u];
  threadgroup bfloat* Ws = (threadgroup bfloat*)Ws8;
  float scales[SLOTS], biases[SLOTS];
  uint n0 = tile.x * BN, ns = (sgid % WN) * 32u;
  uint m0 = tile.y * BM + (sgid / WN) * 32u;
  uint begin = ((K / BK) * tile.z / splits) * BK;
  uint end = ((K / BK) * (tile.z + 1u) / splits) * BK;
  device float* out = C + size_t(tile.z) * M * N;
  metal::vec<float,8> c0a = float(0), c0b = float(0), c1a = float(0), c1b = float(0);
  for (uint k = begin; k < end; k += BK) {
    load_b_tile_u8_fast<GS, BN, THREADS, true>(
        Ws, Bp, Bs, Bb, n0, k, K, lid, k == begin || k % GS == 0u, scales, biases);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Keep the accumulation order kk=0,16,32,48, as in the rolled vec kernel.
    NAX_KK_UNROLL
    for (uint kk = 0; kk < BK; kk += 16u) {
      metal::vec<bfloat,8> af0, af1, b0, b1;
      // The host guarantees K%GS == 0; only the final M fragments need masks.
      if (m0 + 32u <= M) {
        NaxFrag::load_a(af0, A + m0 * K + k + kk, int(K));
        NaxFrag::load_a(af1, A + (m0 + 16u) * K + k + kk, int(K));
      } else {
        NaxFrag::load_a_masked(af0, A, m0, k + kk, K, M);
        NaxFrag::load_a_masked(af1, A, m0 + 16u, k + kk, K, M);
      }
      NaxFrag::load_a_tg(b0, Ws + ns * STRIDE + kk, int(STRIDE));
      NaxFrag::load_a_tg(b1, Ws + (ns + 16u) * STRIDE + kk, int(STRIDE));
      NaxFrag::mma(c0a, c0b, af0, b0, b1);
      NaxFrag::mma(c1a, c1b, af1, b0, b1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  NaxFrag::store_c_masked(c0a, out, m0, n0 + ns, N, M);
  NaxFrag::store_c_masked(c0b, out, m0, n0 + ns + 16u, N, M);
  NaxFrag::store_c_masked(c1a, out, m0 + 16u, n0 + ns, N, M);
  NaxFrag::store_c_masked(c1b, out, m0 + 16u, n0 + ns + 16u, N, M);
}
#define U8_UNROLL(NAME, GS) template [[host_name(#NAME)]] kernel void \
    gemm_nax_u8_unroll<GS, 64u>(device const bfloat*, device const uint*, \
    device const bfloat*, device const bfloat*, device float*, constant uint4&, uint3, uint, uint);
U8_UNROLL(gemm_nax_u8_gs64_m64n64_vec_unroll, 64u)
U8_UNROLL(gemm_nax_u8_gs128_m64n64_vec_unroll, 128u)
#undef U8_UNROLL
#ifdef DN_TILE_PROBE
template [[host_name("dn_m128n64")]] kernel void gemm_nax_u8_unroll<64u, 128u>(
    device const bfloat*, device const uint*, device const bfloat*, device const bfloat*,
    device float*, constant uint4&, uint3, uint, uint);
#endif

kernel void gemm_nax_u8_reduce(device const float* partials [[buffer(0)]],
                              device float* out [[buffer(1)]],
                              constant uint2& dims [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
  if (i >= dims.x) { return; }
  float sum = partials[i];
  // Fixed partition order, f32 throughout, no atomics or cross-group races.
  for (uint part = 1u; part < dims.y; part++) {
    sum += partials[size_t(part) * dims.x + i];
  }
  out[i] = sum;
}

// BITS = 3, 4, 5 or 6: only the B tile loader changes.
template <uint BITS>
kernel void gemm_nax_coop_qb_tiled_ub(device const bfloat* A [[buffer(0)]],
                                      device const uint* Bp   [[buffer(1)]],
                                      device const bfloat* Bs [[buffer(2)]],
                                      device const bfloat* Bb [[buffer(3)]],
                                      device float* C         [[buffer(4)]],
                                      constant uint3& mnk     [[buffer(5)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint lid [[thread_index_in_threadgroup]],
                                      uint sgid [[simdgroup_index_in_threadgroup]]) {
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  constexpr uint BN = 64, BK = 64, BKP = BK + 8, WM = 2, WN = 2;
  threadgroup metal::vec<bfloat,8> Ws8[BN * BKP / 8];
  threadgroup bfloat* Ws = (threadgroup bfloat*)Ws8;
  uint sg_m = sgid / WN;
  uint sg_n = sgid - sg_m * WN;
  uint m0 = tgid.x * 64u + sg_m * 32u;
  uint n0 = tgid.y * BN;
  uint ns = sg_n * 32u;
  metal::vec<float,8> c0a = float(0), c0b = float(0), c1a = float(0), c1b = float(0);
  for (uint k = 0; k < K; k += BK) {
    if (BITS == 4) {
      load_b_tile_quant_u4_gs64_vec(Ws, Bp, Bs, Bb, n0, k, N, K, lid);
    } else {
      load_b_tile_quant_ub_gs64_vec<BITS>(Ws, Bp, Bs, Bb, n0, k, N, K, lid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    NAX_KK_UNROLL
    for (uint kk = 0; kk < BK; kk += 16u) {
      metal::vec<bfloat,8> af0, af1, b0, b1;
      if (m0 + 32u <= M) {
        NaxFrag::load_a(af0, A + m0 * K + k + kk, int(K));
        NaxFrag::load_a(af1, A + (m0 + 16u) * K + k + kk, int(K));
      } else {
        NaxFrag::load_a_masked(af0, A, m0, k + kk, K, M);
        NaxFrag::load_a_masked(af1, A, m0 + 16u, k + kk, K, M);
      }
      NaxFrag::load_a_tg(b0, Ws + ns * BKP + kk, int(BKP));
      NaxFrag::load_a_tg(b1, Ws + (ns + 16u) * BKP + kk, int(BKP));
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
#define QB_TILED_UB(NAME, BITS) template [[host_name(#NAME)]] kernel void \
    gemm_nax_coop_qb_tiled_ub<BITS>(device const bfloat*, device const uint*, \
    device const bfloat*, device const bfloat*, device float*, constant uint3&, uint2, uint, uint);
QB_TILED_UB(gemm_nax_coop_qb_tiled_u4, 4u)
QB_TILED_UB(gemm_nax_coop_qb_tiled_u3, 3u)
QB_TILED_UB(gemm_nax_coop_qb_tiled_u5, 5u)
QB_TILED_UB(gemm_nax_coop_qb_tiled_u6, 6u)
// "bf16×3" variant of `gemm_nax_coop_qb_tiled_u4` for the small
// flint projections: A is read in f32 and split into hi + lo, the dequantized
// B tile too, and each step does hi·hi + hi·lo + lo·hi (lo·lo, of order
// 2⁻¹⁶, is dropped). The two bf16 roundings of the tiled GEMM (activations and
// dequantized weights, unit 2⁻⁸ each) made flint's greedy diverge;
// here the relative error drops towards 2⁻¹⁶ for 3× the MMAs. Two B tiles
// (hi, lo): 18 KB of threadgroup memory, which rules out a fused gate+up variant
// (four tiles, beyond 32 KB).
// X4 adds lo·lo (SARAGOSSA_RUST_QWEN_SMALL_NAX_GEMM=x4): the error is then only
// the residual of the hi + lo split, for 4× the MMAs instead of 3×.
template <bool X4>
static void qb_tiled_u4_split(const device float* A,
                              const device uint* Bp,
                              const device bfloat* Bs,
                              const device bfloat* Bb,
                              device float* C,
                              uint3 mnk,
                              threadgroup bfloat* Wh,
                              threadgroup bfloat* Wl,
                              uint2 tgid,
                              uint lid,
                              uint sgid) {
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  constexpr uint BN = 64, BK = 64, BKP = BK + 8, WN = 2;
  uint sg_m = sgid / WN;
  uint sg_n = sgid - sg_m * WN;
  uint m0 = tgid.x * 64u + sg_m * 32u;
  uint n0 = tgid.y * BN;
  uint ns = sg_n * 32u;
  metal::vec<float,8> c0a = float(0), c0b = float(0), c1a = float(0), c1b = float(0);
  for (uint k = 0; k < K; k += BK) {
    load_b_tile_quant_u4_gs64_split<true>(Wh, Wl, Bp, Bs, Bb, n0, k, N, K, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 16u) {
      metal::vec<bfloat,8> a0h, a0l, a1h, a1l, b0h, b1h, b0l, b1l;
      NaxFrag::load_a_f32_masked<true>(a0h, a0l, A, m0, k + kk, K, M);
      NaxFrag::load_a_f32_masked<true>(a1h, a1l, A, m0 + 16u, k + kk, K, M);
      NaxFrag::load_a_tg(b0h, Wh + ns * BKP + kk, int(BKP));
      NaxFrag::load_a_tg(b1h, Wh + (ns + 16u) * BKP + kk, int(BKP));
      NaxFrag::load_a_tg(b0l, Wl + ns * BKP + kk, int(BKP));
      NaxFrag::load_a_tg(b1l, Wl + (ns + 16u) * BKP + kk, int(BKP));
      NaxFrag::mma(c0a, c0b, a0h, b0h, b1h);
      NaxFrag::mma(c0a, c0b, a0h, b0l, b1l);
      NaxFrag::mma(c0a, c0b, a0l, b0h, b1h);
      NaxFrag::mma(c1a, c1b, a1h, b0h, b1h);
      NaxFrag::mma(c1a, c1b, a1h, b0l, b1l);
      NaxFrag::mma(c1a, c1b, a1l, b0h, b1h);
      if (X4) {
        NaxFrag::mma(c0a, c0b, a0l, b0l, b1l);
        NaxFrag::mma(c1a, c1b, a1l, b0l, b1l);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  NaxFrag::store_c_masked(c0a, C, m0, n0 + ns, N, M);
  NaxFrag::store_c_masked(c0b, C, m0, n0 + ns + 16u, N, M);
  NaxFrag::store_c_masked(c1a, C, m0 + 16u, n0 + ns, N, M);
  NaxFrag::store_c_masked(c1b, C, m0 + 16u, n0 + ns + 16u, N, M);
}
#define QB_TILED_U4_SPLIT_KERNEL(NAME, X4)                                        \
kernel void NAME(device const float* A [[buffer(0)]],                            \
                 device const uint* Bp   [[buffer(1)]],                          \
                 device const bfloat* Bs [[buffer(2)]],                          \
                 device const bfloat* Bb [[buffer(3)]],                          \
                 device float* C         [[buffer(4)]],                          \
                 constant uint3& mnk     [[buffer(5)]],                          \
                 uint2 tgid [[threadgroup_position_in_grid]],                    \
                 uint lid [[thread_index_in_threadgroup]],                       \
                 uint sgid [[simdgroup_index_in_threadgroup]]) {                 \
  threadgroup metal::vec<bfloat,8> Wh8[64u * 72u / 8u];                         \
  threadgroup metal::vec<bfloat,8> Wl8[64u * 72u / 8u];                         \
  qb_tiled_u4_split<X4>(A, Bp, Bs, Bb, C, mnk, (threadgroup bfloat*)Wh8,        \
                        (threadgroup bfloat*)Wl8, tgid, lid, sgid);              \
}
QB_TILED_U4_SPLIT_KERNEL(gemm_nax_coop_qb_tiled_u4_x3, false)
QB_TILED_U4_SPLIT_KERNEL(gemm_nax_coop_qb_tiled_u4_x4, true)
// NA GEMM with dense bf16 weights B[N,K] (unquantized BF16 models), same
// 64×64×64 tiling as `gemm_nax_coop_qb_tiled_u4_x3`. The f32 A is split into
// bf16 hi + lo and each step does hi·B + lo·B: the weight is exact in bf16,
// only the activation loses its mantissa, brought back towards 2⁻¹⁶ like the f32 qmv
// it replaces in the prefill. Requires K%64=0 and N%64=0.
// MASK_N: rows of B beyond N read as zero and columns of C beyond N
// never written, for the small projections (N%64≠0); the full
// tiles do exactly the same operations.
template <bool MASK_N>
inline void gemm_nax_bf16_nt_tiled_x2_body(device const float* A, device const bfloat* B,
                                           device float* C, uint3 mnk, uint2 tgid,
                                           uint lid, uint sgid,
                                           threadgroup metal::vec<bfloat,8>* Ws8) {
  uint M = mnk.x, K = mnk.z;
  constexpr uint BN = 64, BK = 64, BKP = BK + 8, WN = 2;
  threadgroup bfloat* Ws = (threadgroup bfloat*)Ws8;
  uint sg_m = sgid / WN;
  uint sg_n = sgid - sg_m * WN;
  uint m0 = tgid.x * 64u + sg_m * 32u;
  uint n0 = tgid.y * BN;
  uint ns = sg_n * 32u;
  metal::vec<float,8> c0a = float(0), c0b = float(0), c1a = float(0), c1b = float(0);
  for (uint k = 0; k < K; k += BK) {
    // 64 rows × 8 vectors of 8 bf16 = 512 vectors for 128 threads.
    for (uint idx = lid; idx < BN * (BK / 8u); idx += 128u) {
      uint nl = idx >> 3u, kv = idx & 7u;
      Ws8[nl * (BKP / 8u) + kv] = (!MASK_N || n0 + nl < mnk.y)
          ? *((const device metal::vec<bfloat,8>*)(B + (n0 + nl) * K + k) + kv)
          : metal::vec<bfloat,8>(bfloat(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 16u) {
      metal::vec<bfloat,8> a0h, a0l, a1h, a1l, b0, b1;
      NaxFrag::load_a_f32_masked<true>(a0h, a0l, A, m0, k + kk, K, M);
      NaxFrag::load_a_f32_masked<true>(a1h, a1l, A, m0 + 16u, k + kk, K, M);
      NaxFrag::load_a_tg(b0, Ws + ns * BKP + kk, int(BKP));
      NaxFrag::load_a_tg(b1, Ws + (ns + 16u) * BKP + kk, int(BKP));
      NaxFrag::mma(c0a, c0b, a0h, b0, b1);
      NaxFrag::mma(c0a, c0b, a0l, b0, b1);
      NaxFrag::mma(c1a, c1b, a1h, b0, b1);
      NaxFrag::mma(c1a, c1b, a1l, b0, b1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint N = mnk.y;
  if (MASK_N) {
    NaxFrag::store_c_masked_mn(c0a, C, m0, n0 + ns, N, M);
    NaxFrag::store_c_masked_mn(c0b, C, m0, n0 + ns + 16u, N, M);
    NaxFrag::store_c_masked_mn(c1a, C, m0 + 16u, n0 + ns, N, M);
    NaxFrag::store_c_masked_mn(c1b, C, m0 + 16u, n0 + ns + 16u, N, M);
  } else {
    NaxFrag::store_c_masked(c0a, C, m0, n0 + ns, N, M);
    NaxFrag::store_c_masked(c0b, C, m0, n0 + ns + 16u, N, M);
    NaxFrag::store_c_masked(c1a, C, m0 + 16u, n0 + ns, N, M);
    NaxFrag::store_c_masked(c1b, C, m0 + 16u, n0 + ns + 16u, N, M);
  }
}
kernel void gemm_nax_bf16_nt_tiled_x2(device const float* A  [[buffer(0)]],
                                      device const bfloat* B [[buffer(1)]],
                                      device float* C        [[buffer(2)]],
                                      constant uint3& mnk    [[buffer(3)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint lid [[thread_index_in_threadgroup]],
                                      uint sgid [[simdgroup_index_in_threadgroup]]) {
  threadgroup metal::vec<bfloat,8> Ws8[64 * 72 / 8];
  gemm_nax_bf16_nt_tiled_x2_body<false>(A, B, C, mnk, tgid, lid, sgid, Ws8);
}
// Same hi + lo GEMM for any N (b/a projections of the linear attention,
// N = 2·48): replaces the per-row qmv in the prefill, opt-in.
kernel void gemm_nax_bf16_nt_tiled_x2_maskn(device const float* A  [[buffer(0)]],
                                            device const bfloat* B [[buffer(1)]],
                                            device float* C        [[buffer(2)]],
                                            constant uint3& mnk    [[buffer(3)]],
                                            uint2 tgid [[threadgroup_position_in_grid]],
                                            uint lid [[thread_index_in_threadgroup]],
                                            uint sgid [[simdgroup_index_in_threadgroup]]) {
  threadgroup metal::vec<bfloat,8> Ws8[64 * 72 / 8];
  gemm_nax_bf16_nt_tiled_x2_body<true>(A, B, C, mnk, tgid, lid, sgid, Ws8);
}
// Fused dense gate+up+SwiGLU MLP (prefill): same 64×64×64 tiles and
// fragments as `gemm_nax_coop_qb_tiled_u4`, two B tiles (gate, up) per step
// of K, f32 SwiGLU on the accumulators and bf16 output H [M, N] ready for
// the down_proj. Avoids two f32 outputs [M, N], the swiglu pass and the bf16
// conversion of H; bit-identical to the separate passes (oracle in the tests).
kernel void gemm_nax_coop_qb_tiled_u4_gate_up_swiglu(
    device const bfloat* A [[buffer(0)]],
    device const uint* Gp   [[buffer(1)]],
    device const bfloat* Gs [[buffer(2)]],
    device const bfloat* Gb [[buffer(3)]],
    device const uint* Up   [[buffer(4)]],
    device const bfloat* Us [[buffer(5)]],
    device const bfloat* Ub [[buffer(6)]],
    device bfloat* H        [[buffer(7)]],
    constant uint3& mnk     [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  constexpr uint BN = 64, BK = 64, BKP = BK + 8, WN = 2;
  threadgroup metal::vec<bfloat,8> Wg8[BN * BKP / 8];
  threadgroup metal::vec<bfloat,8> Wu8[BN * BKP / 8];
  threadgroup bfloat* Wg = (threadgroup bfloat*)Wg8;
  threadgroup bfloat* Wu = (threadgroup bfloat*)Wu8;
  uint sg_m = sgid / WN;
  uint sg_n = sgid - sg_m * WN;
  uint m0 = tgid.x * 64u + sg_m * 32u;
  uint n0 = tgid.y * BN;
  uint ns = sg_n * 32u;
  metal::vec<float,8> g0a = float(0), g0b = float(0), g1a = float(0), g1b = float(0);
  metal::vec<float,8> u0a = float(0), u0b = float(0), u1a = float(0), u1b = float(0);
  for (uint k = 0; k < K; k += BK) {
    load_b_tile_quant_u4_gs64_vec(Wg, Gp, Gs, Gb, n0, k, N, K, lid);
    load_b_tile_quant_u4_gs64_vec(Wu, Up, Us, Ub, n0, k, N, K, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    NAX_KK_UNROLL_GU
    for (uint kk = 0; kk < BK; kk += 16u) {
      metal::vec<bfloat,8> af0, af1, b0, b1;
      if (m0 + 32u <= M) {
        NaxFrag::load_a(af0, A + m0 * K + k + kk, int(K));
        NaxFrag::load_a(af1, A + (m0 + 16u) * K + k + kk, int(K));
      } else {
        NaxFrag::load_a_masked(af0, A, m0, k + kk, K, M);
        NaxFrag::load_a_masked(af1, A, m0 + 16u, k + kk, K, M);
      }
      NaxFrag::load_a_tg(b0, Wg + ns * BKP + kk, int(BKP));
      NaxFrag::load_a_tg(b1, Wg + (ns + 16u) * BKP + kk, int(BKP));
      NaxFrag::mma(g0a, g0b, af0, b0, b1);
      NaxFrag::mma(g1a, g1b, af1, b0, b1);
      NaxFrag::load_a_tg(b0, Wu + ns * BKP + kk, int(BKP));
      NaxFrag::load_a_tg(b1, Wu + (ns + 16u) * BKP + kk, int(BKP));
      NaxFrag::mma(u0a, u0b, af0, b0, b1);
      NaxFrag::mma(u1a, u1b, af1, b0, b1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  NaxFrag::store_swiglu_bf16_masked(g0a, u0a, H, m0, n0 + ns, N, M);
  NaxFrag::store_swiglu_bf16_masked(g0b, u0b, H, m0, n0 + ns + 16u, N, M);
  NaxFrag::store_swiglu_bf16_masked(g1a, u1a, H, m0 + 16u, n0 + ns, N, M);
  NaxFrag::store_swiglu_bf16_masked(g1b, u1b, H, m0 + 16u, n0 + ns + 16u, N, M);
}
// gs64 variant for K aligned to 64 but not to 512. The reduction keeps
// windows of 512 to preserve the nominal path; the last window is
// bounded and the loaders inject zero for any lane beyond K.
kernel void gemm_nax_coop_qb_tiled_u4_align64(
    device const bfloat* A [[buffer(0)]],
    device const uint* Bp   [[buffer(1)]],
    device const bfloat* Bs [[buffer(2)]],
    device const bfloat* Bb [[buffer(3)]],
    device float* C         [[buffer(4)]],
    constant uint3& mnk     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  uint M = mnk.x, N = mnk.y, K = mnk.z;
  constexpr uint BN = 64, BK = 64, BKP = BK + 8, REDUCTION_BLOCK = 512, WM = 2, WN = 2;
  threadgroup metal::vec<bfloat,8> Ws8[BN * BKP / 8];
  threadgroup bfloat* Ws = (threadgroup bfloat*)Ws8;
  uint sg_m = sgid / WN;
  uint sg_n = sgid - sg_m * WN;
  uint m0 = tgid.x * 64u + sg_m * 32u;
  uint n0 = tgid.y * BN;
  uint ns = sg_n * 32u;
  metal::vec<float,8> c0a = float(0), c0b = float(0), c1a = float(0), c1b = float(0);
  for (uint kb = 0; kb < K; kb += REDUCTION_BLOCK) {
    uint kend = min(kb + REDUCTION_BLOCK, K);
    for (uint k = kb; k < kend; k += BK) {
      load_b_tile_quant_u4_gs64_vec(Ws, Bp, Bs, Bb, n0, k, N, K, lid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint kk = 0; kk < BK; kk += 16u) {
        metal::vec<bfloat,8> af0, af1, b0, b1;
        NaxFrag::load_a_masked_mk(af0, A, m0, k + kk, K, M);
        NaxFrag::load_a_masked_mk(af1, A, m0 + 16u, k + kk, K, M);
        NaxFrag::load_a_tg(b0, Ws + ns * BKP + kk, int(BKP));
        NaxFrag::load_a_tg(b1, Ws + (ns + 16u) * BKP + kk, int(BKP));
        NaxFrag::mma(c0a, c0b, af0, b0, b1);
        NaxFrag::mma(c1a, c1b, af1, b0, b1);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  NaxFrag::store_c_masked(c0a, C, m0, n0 + ns, N, M);
  NaxFrag::store_c_masked(c0b, C, m0, n0 + ns + 16u, N, M);
  NaxFrag::store_c_masked(c1a, C, m0 + 16u, n0 + ns, N, M);
  NaxFrag::store_c_masked(c1b, C, m0 + 16u, n0 + ns + 16u, N, M);
}
// u4 gs64 "skinny" GEMM for the speculative verification (M ≤ 16 per tile):
// C[M,N] = A[M,K]·deq(B[N,K])ᵀ with f32 A read directly. Grid (N/32, ceil(M/16)),
// threadgroup = 4 simdgroups that share K (split-K, K % 512 == 0), each
// accumulating one 16×32 fragment; reduction in threadgroup memory, write of the
// rows < M only. X3: A and B split into bf16 hi + lo and three MMAs
// (hi·hi + hi·lo + lo·hi), precision close to f32 for the greedy sort.
template <bool X3>
static inline void gemm_nax_skinny_u4_body(device const float* A, device const uint* Bp,
                                           device const bfloat* Bs, device const bfloat* Bb,
                                           device float* C, uint M, uint N, uint K,
                                           uint2 tgid, uint sgid, uint lid,
                                           threadgroup float* red) {
  constexpr uint SG = 4u;
  uint m0 = tgid.y * 16u, n0 = tgid.x * 32u;
  uint span = K / SG;
  uint kb = sgid * span, ke = kb + span;
  metal::vec<float,8> Cn0 = float(0), Cn1 = float(0);
  for (uint k = kb; k < ke; k += 16u) {
    metal::vec<bfloat,8> Ah, Al, Bh0, Bl0, Bh1, Bl1;
    NaxFrag::load_a_f32_masked<X3>(Ah, Al, A, m0, k, K, M);
    NaxFrag::load_b_u4_split<X3>(Bh0, Bl0, Bp, Bs, Bb, n0, k, K);
    NaxFrag::load_b_u4_split<X3>(Bh1, Bl1, Bp, Bs, Bb, n0 + 16u, k, K);
    NaxFrag::mma(Cn0, Cn1, Ah, Bh0, Bh1);
    if (X3) {
      NaxFrag::mma(Cn0, Cn1, Ah, Bl0, Bl1);
      NaxFrag::mma(Cn0, Cn1, Al, Bh0, Bh1);
    }
  }
  threadgroup float* mine = red + sgid * 512u;
  NaxFrag::store_c_tg(Cn0, mine, 32);
  NaxFrag::store_c_tg(Cn1, mine + 16u, 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint tid = sgid * 32u + lid;
  for (uint idx = tid; idx < 512u; idx += SG * 32u) {
    uint m = idx >> 5u, nn = idx & 31u;
    if (m0 + m < M) {
      C[(m0 + m) * N + n0 + nn] = red[idx] + red[512u + idx] + red[1024u + idx] + red[1536u + idx];
    }
  }
}
kernel void gemm_nax_skinny_u4(device const float* A [[buffer(0)]],
                               device const uint* Bp   [[buffer(1)]],
                               device const bfloat* Bs [[buffer(2)]],
                               device const bfloat* Bb [[buffer(3)]],
                               device float* C         [[buffer(4)]],
                               constant uint4& dims    [[buffer(5)]],
                               constant uint& batch    [[buffer(6)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint sgid [[simdgroup_index_in_threadgroup]],
                               uint lid [[thread_index_in_simdgroup]]) {
  threadgroup float red[4u * 512u];
  gemm_nax_skinny_u4_body<false>(A, Bp, Bs, Bb, C, batch, dims.x, dims.y, tgid, sgid, lid, red);
}
kernel void gemm_nax_skinny_u4_x3(device const float* A [[buffer(0)]],
                                  device const uint* Bp   [[buffer(1)]],
                                  device const bfloat* Bs [[buffer(2)]],
                                  device const bfloat* Bb [[buffer(3)]],
                                  device float* C         [[buffer(4)]],
                                  constant uint4& dims    [[buffer(5)]],
                                  constant uint& batch    [[buffer(6)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint sgid [[simdgroup_index_in_threadgroup]],
                                  uint lid [[thread_index_in_simdgroup]]) {
  threadgroup float red[4u * 512u];
  gemm_nax_skinny_u4_body<true>(A, Bp, Bs, Bb, C, batch, dims.x, dims.y, tgid, sgid, lid, red);
}
// "×2" variant of the u4 gs64 skinny: the integer q ∈ [0, 15] is exact in bf16, so
// the MMA works on raw q and only the activation is split (hi + lo, two MMAs
// instead of three, no dequantization or split of B). The scale and bias
// change every 64 of K: each group accumulates P = Σ Â·q (Â = A_hi + A_lo)
// in its own fragments, then the f32 epilogue adds s·P + b·Σ_g Â, i.e.
// Σ (s·q + b)·Â. Σ_g Â is reduced by shuffles: the lanes of the same fragment row
// differ only in bits 0 and 3 (see `get_coord`). The products
// A_hi·q and A_lo·q are exact in f32; the error comes from Â − A (2⁻¹⁶ relative) and
// from the f32 sums, against 2⁻¹⁶ on A **and** on B for the ×3.
// Split-K: span = K/4 multiple of 128 (K % 512 == 0), no group is cut.
// BITS ∈ {2, 3, 4}: q stays an exact integer in bf16. The 4 codes of a lane
// start at bit 4·BITS·(kk/4); in u3 (12 bits) they may straddle two
// words, read only in that case. In u4 the extraction is the original one.
template <uint BITS>
static inline void gemm_nax_skinny_x2_body(device const float* A, device const uint* Bp,
                                              device const bfloat* Bs, device const bfloat* Bb,
                                              device float* C, uint M, uint N, uint K,
                                              uint2 tgid, uint sgid, uint lid,
                                              threadgroup float* red) {
  constexpr uint SG = 4u;
  uint m0 = tgid.y * 16u, n0 = tgid.x * 32u;
  uint span = K / SG;
  uint kb = sgid * span, ke = kb + span;
  uint groups = K / 64u;
  uint packed_cols = K * BITS / 32u;
  short2 sc = NaxFrag::get_coord();
  // A rows of this thread (A fragment and C fragment share the lane→row mapping).
  uint row0 = m0 + uint(sc.y), row1 = row0 + 8u;
  // C columns of this thread: n0 + sc.x + j (Cn0) and + 16 (Cn1).
  uint nc = n0 + uint(sc.x);
  // B rows (weights) loaded by this thread: n + sc.y + i·8, fragments 0 and 1.
  uint nb = n0 + uint(sc.y);
  metal::vec<float,8> Cn0 = float(0), Cn1 = float(0);
  for (uint g0 = kb; g0 < ke; g0 += 64u) {
    metal::vec<float,8> P0 = float(0), P1 = float(0);
    float sa0 = 0.0f, sa1 = 0.0f;
    for (uint k = g0; k < g0 + 64u; k += 16u) {
      metal::vec<bfloat,8> Ah, Al, Q0, Q1;
      uint kk = k + uint(sc.x);
      for (short i = 0; i < 2; i++) {
        uint row = i == 0 ? row0 : row1;
        const device float* pa = A + row * K + kk;
        float rs = 0.0f;
        for (short j = 0; j < 4; j++) {
          float x = (row < M) ? pa[j] : 0.0f;
          bfloat h = bfloat(x);
          Ah[i * 4 + j] = h;
          bfloat l = bfloat(x - float(h));
          Al[i * 4 + j] = l;
          // Σ_g Â and not Σ_g A: the bias must apply to the same activation as
          // the MMA, otherwise s·Σ q(Â − A) no longer cancels with b (3 % error
          // when s·q + b ≈ 0). h + l is exact in f32 (two 8-bit mantissas).
          rs += float(h) + float(l);
        }
        if (i == 0) { sa0 += rs; } else { sa1 += rs; }
      }
      uint bit = kk * BITS;
      uint word = bit >> 5u, shift = bit & 31u;
      bool straddle = shift + 4u * BITS > 32u;
      for (short i = 0; i < 2; i++) {
        const device uint* p0 = Bp + (nb + uint(i) * 8u) * packed_cols + word;
        const device uint* p1 = Bp + (nb + 16u + uint(i) * 8u) * packed_cols + word;
        uint w0 = p0[0] >> shift;
        uint w1 = p1[0] >> shift;
        if (straddle) {
          w0 |= p0[1] << (32u - shift);
          w1 |= p1[1] << (32u - shift);
        }
        for (short j = 0; j < 4; j++) {
          Q0[i * 4 + j] = bfloat(float((w0 >> (BITS * uint(j))) & ((1u << BITS) - 1u)));
          Q1[i * 4 + j] = bfloat(float((w1 >> (BITS * uint(j))) & ((1u << BITS) - 1u)));
        }
      }
      NaxFrag::mma(P0, P1, Ah, Q0, Q1);
      NaxFrag::mma(P0, P1, Al, Q0, Q1);
    }
    sa0 += simd_shuffle_xor(sa0, ushort(1));
    sa0 += simd_shuffle_xor(sa0, ushort(8));
    sa1 += simd_shuffle_xor(sa1, ushort(1));
    sa1 += simd_shuffle_xor(sa1, ushort(8));
    uint g = g0 >> 6u;
    for (short j = 0; j < 4; j++) {
      uint i0 = (nc + uint(j)) * groups + g;
      uint i1 = (nc + 16u + uint(j)) * groups + g;
      float s0 = float(Bs[i0]), b0 = float(Bb[i0]);
      float s1 = float(Bs[i1]), b1 = float(Bb[i1]);
      Cn0[j] += fma(s0, P0[j], b0 * sa0);
      Cn0[4 + j] += fma(s0, P0[4 + j], b0 * sa1);
      Cn1[j] += fma(s1, P1[j], b1 * sa0);
      Cn1[4 + j] += fma(s1, P1[4 + j], b1 * sa1);
    }
  }
  threadgroup float* mine = red + sgid * 512u;
  NaxFrag::store_c_tg(Cn0, mine, 32);
  NaxFrag::store_c_tg(Cn1, mine + 16u, 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint tid = sgid * 32u + lid;
  for (uint idx = tid; idx < 512u; idx += SG * 32u) {
    uint m = idx >> 5u, nn = idx & 31u;
    if (m0 + m < M) {
      C[(m0 + m) * N + n0 + nn] = red[idx] + red[512u + idx] + red[1024u + idx] + red[1536u + idx];
    }
  }
}
kernel void gemm_nax_skinny_u4_x2(device const float* A [[buffer(0)]],
                                  device const uint* Bp   [[buffer(1)]],
                                  device const bfloat* Bs [[buffer(2)]],
                                  device const bfloat* Bb [[buffer(3)]],
                                  device float* C         [[buffer(4)]],
                                  constant uint4& dims    [[buffer(5)]],
                                  constant uint& batch    [[buffer(6)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint sgid [[simdgroup_index_in_threadgroup]],
                                  uint lid [[thread_index_in_simdgroup]]) {
  threadgroup float red[4u * 512u];
  gemm_nax_skinny_x2_body<4u>(A, Bp, Bs, Bb, C, batch, dims.x, dims.y, tgid, sgid, lid, red);
}
#define GEMM_NAX_SKINNY_X2(NAME, BITS)                                                   \
  kernel void NAME(device const float* A [[buffer(0)]], device const uint* Bp [[buffer(1)]], \
                   device const bfloat* Bs [[buffer(2)]], device const bfloat* Bb [[buffer(3)]], \
                   device float* C [[buffer(4)]], constant uint4& dims [[buffer(5)]],      \
                   constant uint& batch [[buffer(6)]],                                     \
                   uint2 tgid [[threadgroup_position_in_grid]],                            \
                   uint sgid [[simdgroup_index_in_threadgroup]],                           \
                   uint lid [[thread_index_in_simdgroup]]) {                               \
    threadgroup float red[4u * 512u];                                                      \
    gemm_nax_skinny_x2_body<BITS>(A, Bp, Bs, Bb, C, batch, dims.x, dims.y, tgid, sgid, lid, red); \
  }
GEMM_NAX_SKINNY_X2(gemm_nax_skinny_u3_x2, 3u)
GEMM_NAX_SKINNY_X2(gemm_nax_skinny_u2_x2, 2u)
kernel void gemm_nax_coop_qb_tiled_gs128(device const bfloat* A [[buffer(0)]],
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
    load_b_tile_quant_gs128(Ws, Bp, Bs, Bb, n0, k, N, K, lid, WM * WN * 32u);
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
// One SIMD group per 16 slots of one expert and 32 output channels. The GPU
// prefix scan emits a tile count then (expert, begin, end) triples into plan.
// Both products use the same compact row p in H. Only the registers are
// padded: repeat a valid input row for the tail and suppress its stores.
// Precise keeps ReLU² in the existing f32 H allocation. Split both the
// gathered latent and the compact hidden row before their respective dots.
template <typename X, typename Y, bool GATHER, bool PRECISE>
kernel void gemm_nax_grouped_bf16(
    device const X* input [[buffer(0)]],
    device const bfloat* weights [[buffer(1)]],
    device const uint* plan [[buffer(2)]],
    device const uint* slots [[buffer(3)]],
    device Y* output [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= plan[0]) { return; }
  const device uint* tile = plan + 1u + 3u * tg.y;
  uint e = tile[0], begin = tile[1], end = tile[2];
  uint K = dims.x, N = dims.y, top_k = dims.z, n0 = tg.x * 32u;
  const device bfloat* B = weights + (ulong(e) * N + n0) * K;
  short2 sc = NaxFrag::get_coord();
  uint src[2], dst[2];
  for (short i = 0; i < 2; ++i) {
    uint p = min(begin + uint(sc.y) + uint(i) * 8u, end - 1u);
    uint slot = slots[p];
    src[i] = (GATHER ? slot / top_k : p) * K + uint(sc.x);
    dst[i] = (GATHER ? p : slot) * N + n0 + uint(sc.x);
  }
  metal::vec<float,8> c0 = float(0), c1 = float(0);
  for (uint k = 0; k < K; k += 16u) {
    metal::vec<bfloat,8> a, residual, b0, b1;
    for (short i = 0; i < 2; ++i) {
      for (short j = 0; j < 4; ++j) {
        float x = float(input[src[i] + k + uint(j)]);
        bfloat hi = bfloat(x);
        a[i * 4 + j] = hi;
        if (PRECISE) { residual[i * 4 + j] = bfloat(x - float(hi)); }
      }
    }
    NaxFrag::load_a(b0, B + k, int(K));
    NaxFrag::load_a(b1, B + 16u * K + k, int(K));
    NaxFrag::mma(c0, c1, a, b0, b1);
    if (PRECISE) { NaxFrag::mma(c0, c1, residual, b0, b1); }
  }
  for (short i = 0; i < 2; ++i) {
    if (begin + uint(sc.y) + uint(i) * 8u >= end) { continue; }
    for (short j = 0; j < 4; ++j) {
      float x = c0[i * 4 + j], y = c1[i * 4 + j];
      if (GATHER) {
        x = max(x, 0.0f);
        y = max(y, 0.0f);
        x *= x;
        y *= y;
      }
      output[dst[i] + uint(j)] = Y(x);
      output[dst[i] + 16u + uint(j)] = Y(y);
    }
  }
}
template [[host_name("gemm_nax_grouped_bf16_relu2")]]
kernel void gemm_nax_grouped_bf16<float, bfloat, true, false>(
    device const float*, device const bfloat*, device const uint*, device const uint*,
    device bfloat*, constant uint4&, uint2);
template [[host_name("gemm_nax_grouped_bf16_scatter")]]
kernel void gemm_nax_grouped_bf16<bfloat, float, false, false>(
    device const bfloat*, device const bfloat*, device const uint*, device const uint*,
    device float*, constant uint4&, uint2);

template [[host_name("gemm_nax_grouped_bf16_relu2_precise")]]
kernel void gemm_nax_grouped_bf16<float, float, true, true>(
    device const float*, device const bfloat*, device const uint*, device const uint*,
    device float*, constant uint4&, uint2);
template [[host_name("gemm_nax_grouped_bf16_scatter_precise")]]
kernel void gemm_nax_grouped_bf16<float, float, false, true>(
    device const float*, device const bfloat*, device const uint*, device const uint*,
    device float*, constant uint4&, uint2);

// Port of qmm_t_nax brick 7: grouped GEMM + FUSED GATHER (gate/up). Reads A directly
// from input[token] f32 through perm (zero a_padded buffer). mnkt=(max_m,N,K,top_k).
kernel void gemm_nax_coop_qb_grouped_gather(device const float* input [[buffer(0)]],
                                            device const uint* Bp    [[buffer(1)]],
                                            device const bfloat* Bs  [[buffer(2)]],
                                            device const bfloat* Bb  [[buffer(3)]],
                                            device float* C          [[buffer(4)]],
                                            device const uint* tile_expert [[buffer(5)]],
                                            device const uint* perm  [[buffer(6)]],
                                            constant uint4& mnkt     [[buffer(7)]],
                                            uint2 tgid [[threadgroup_position_in_grid]]) {
  uint N = mnkt.y, K = mnkt.z, top_k = mnkt.w;
  uint e = tile_expert[tgid.x];
  if (e == 0xFFFFFFFFu) { return; }
  uint m0 = tgid.x * 16u, n0 = tgid.y * 32u;
  uint pe = e * N * (K / 4u);
  uint ge = e * N * (K / 64u);
  metal::vec<float,8> Cn0 = float(0), Cn1 = float(0);
  for (uint k = 0; k < K; k += 16u) {
    metal::vec<bfloat,8> Af, Bn0, Bn1;
    NaxFrag::load_a_gathered(Af, input, perm, m0, k, K, top_k);
    NaxFrag::load_b_quant(Bn0, Bp + pe, Bs + ge, Bb + ge, n0, k, K);
    NaxFrag::load_b_quant(Bn1, Bp + pe, Bs + ge, Bb + ge, n0 + 16u, k, K);
    NaxFrag::mma(Cn0, Cn1, Af, Bn0, Bn1);
  }
  NaxFrag::store_c(Cn0, C + m0 * N + n0, int(N));
  NaxFrag::store_c(Cn1, C + m0 * N + n0 + 16u, int(N));
}
// F2: gate GEMM + up GEMM in the same dispatch, then f32 -> bf16 SwiGLU
// directly in the epilogue. mnkt=(max_m,N,K,top_k).
kernel void gemm_nax_coop_qb_grouped_gate_up_swiglu(
                                            device const float* input [[buffer(0)]],
                                            device const uint* Gp    [[buffer(1)]],
                                            device const bfloat* Gs  [[buffer(2)]],
                                            device const bfloat* Gb  [[buffer(3)]],
                                            device const uint* Up    [[buffer(4)]],
                                            device const bfloat* Us  [[buffer(5)]],
                                            device const bfloat* Ub  [[buffer(6)]],
                                            device bfloat* H         [[buffer(7)]],
                                            device const uint* tile_expert [[buffer(8)]],
                                            device const uint* perm  [[buffer(9)]],
                                            constant uint4& mnkt     [[buffer(10)]],
                                            uint2 tgid [[threadgroup_position_in_grid]]) {
  uint N = mnkt.y, K = mnkt.z, top_k = mnkt.w;
  uint e = tile_expert[tgid.x];
  if (e == 0xFFFFFFFFu) { return; }
  uint m0 = tgid.x * 16u, n0 = tgid.y * 32u;
  uint pe = e * N * (K / 4u);
  uint ge = e * N * (K / 64u);
  metal::vec<float,8> Gn0 = float(0), Gn1 = float(0);
  metal::vec<float,8> Un0 = float(0), Un1 = float(0);
  for (uint k = 0; k < K; k += 16u) {
    metal::vec<bfloat,8> Af, Bn0, Bn1;
    NaxFrag::load_a_gathered(Af, input, perm, m0, k, K, top_k);
    NaxFrag::load_b_quant(Bn0, Gp + pe, Gs + ge, Gb + ge, n0, k, K);
    NaxFrag::load_b_quant(Bn1, Gp + pe, Gs + ge, Gb + ge, n0 + 16u, k, K);
    NaxFrag::mma(Gn0, Gn1, Af, Bn0, Bn1);
    NaxFrag::load_b_quant(Bn0, Up + pe, Us + ge, Ub + ge, n0, k, K);
    NaxFrag::load_b_quant(Bn1, Up + pe, Us + ge, Ub + ge, n0 + 16u, k, K);
    NaxFrag::mma(Un0, Un1, Af, Bn0, Bn1);
  }
  NaxFrag::store_swiglu_bf16(Gn0, Un0, H + m0 * N + n0, int(N));
  NaxFrag::store_swiglu_bf16(Gn1, Un1, H + m0 * N + n0 + 16u, int(N));
}
kernel void gemm_nax_coop_qb_grouped_gate_up_swiglu_u4(
#ifdef SARAGOSSA_TEST_SWIGLU
                                            device float4* trace     [[buffer(11)]],
#endif
                                            device const float* input [[buffer(0)]],
                                            device const uint* Gp    [[buffer(1)]],
                                            device const bfloat* Gs  [[buffer(2)]],
                                            device const bfloat* Gb  [[buffer(3)]],
                                            device const uint* Up    [[buffer(4)]],
                                            device const bfloat* Us  [[buffer(5)]],
                                            device const bfloat* Ub  [[buffer(6)]],
                                            device bfloat* H         [[buffer(7)]],
                                            device const uint* tile_expert [[buffer(8)]],
                                            device const uint* perm  [[buffer(9)]],
                                            constant uint4& mnkt     [[buffer(10)]],
                                            uint2 tgid [[threadgroup_position_in_grid]]) {
  uint N = mnkt.y, K = mnkt.z, top_k = mnkt.w;
  uint e = tile_expert[tgid.x];
  if (e == 0xFFFFFFFFu) { return; }
  uint m0 = tgid.x * 16u, n0 = tgid.y * 32u;
  uint pe = e * N * (K / 8u);
  uint ge = e * N * (K / 64u);
  metal::vec<float,8> Gn0 = float(0), Gn1 = float(0);
  metal::vec<float,8> Un0 = float(0), Un1 = float(0);
  for (uint k = 0; k < K; k += 16u) {
    metal::vec<bfloat,8> Af, Bn0, Bn1;
    NaxFrag::load_a_gathered(Af, input, perm, m0, k, K, top_k);
    NaxFrag::load_b_quant_u4(Bn0, Gp + pe, Gs + ge, Gb + ge, n0, k, K);
    NaxFrag::load_b_quant_u4(Bn1, Gp + pe, Gs + ge, Gb + ge, n0 + 16u, k, K);
    NaxFrag::mma(Gn0, Gn1, Af, Bn0, Bn1);
    NaxFrag::load_b_quant_u4(Bn0, Up + pe, Us + ge, Ub + ge, n0, k, K);
    NaxFrag::load_b_quant_u4(Bn1, Up + pe, Us + ge, Ub + ge, n0 + 16u, k, K);
    NaxFrag::mma(Un0, Un1, Af, Bn0, Bn1);
  }
#ifdef SARAGOSSA_TEST_SWIGLU
  NaxFrag::store_swiglu_bf16(Gn0, Un0, H + m0 * N + n0, int(N), trace + n0, perm + m0);
  NaxFrag::store_swiglu_bf16(Gn1, Un1, H + m0 * N + n0 + 16u, int(N), trace + n0 + 16u, perm + m0);
#else
  NaxFrag::store_swiglu_bf16(Gn0, Un0, H + m0 * N + n0, int(N));
  NaxFrag::store_swiglu_bf16(Gn1, Un1, H + m0 * N + n0 + 16u, int(N));
#endif
}
// Port of qmm_t_nax brick 7: grouped GEMM + FUSED SCATTER (down). A=contiguous padded hidden2,
// writes C[slot] through perm (zero down_res buffer, zero scatter pass). C=scratch.down per slot.
kernel void gemm_nax_coop_qb_grouped_scatter(device const bfloat* A   [[buffer(0)]],
                                             device const uint* Bp    [[buffer(1)]],
                                             device const bfloat* Bs  [[buffer(2)]],
                                             device const bfloat* Bb  [[buffer(3)]],
                                             device float* C          [[buffer(4)]],
                                             device const uint* tile_expert [[buffer(5)]],
                                             device const uint* perm  [[buffer(6)]],
                                             constant uint3& mnk      [[buffer(7)]],
                                             uint2 tgid [[threadgroup_position_in_grid]]) {
  uint N = mnk.y, K = mnk.z;
  uint e = tile_expert[tgid.x];
  if (e == 0xFFFFFFFFu) { return; }
  uint m0 = tgid.x * 16u, n0 = tgid.y * 32u;
  uint pe = e * N * (K / 4u);
  uint ge = e * N * (K / 64u);
  metal::vec<float,8> Cn0 = float(0), Cn1 = float(0);
  for (uint k = 0; k < K; k += 16u) {
    metal::vec<bfloat,8> Af, Bn0, Bn1;
    NaxFrag::load_a(Af, A + m0 * K + k, int(K));
    NaxFrag::load_b_quant(Bn0, Bp + pe, Bs + ge, Bb + ge, n0, k, K);
    NaxFrag::load_b_quant(Bn1, Bp + pe, Bs + ge, Bb + ge, n0 + 16u, k, K);
    NaxFrag::mma(Cn0, Cn1, Af, Bn0, Bn1);
  }
  NaxFrag::store_c_scattered(Cn0, C, perm, m0, n0, N);
  NaxFrag::store_c_scattered(Cn1, C, perm, m0, n0 + 16u, N);
}
kernel void gemm_nax_coop_qb_grouped_scatter_u4(device const bfloat* A   [[buffer(0)]],
                                             device const uint* Bp    [[buffer(1)]],
                                             device const bfloat* Bs  [[buffer(2)]],
                                             device const bfloat* Bb  [[buffer(3)]],
                                             device float* C          [[buffer(4)]],
                                             device const uint* tile_expert [[buffer(5)]],
                                             device const uint* perm  [[buffer(6)]],
                                             constant uint3& mnk      [[buffer(7)]],
                                             uint2 tgid [[threadgroup_position_in_grid]]) {
  uint N = mnk.y, K = mnk.z;
  uint e = tile_expert[tgid.x];
  if (e == 0xFFFFFFFFu) { return; }
  uint m0 = tgid.x * 16u, n0 = tgid.y * 32u;
  uint pe = e * N * (K / 8u);
  uint ge = e * N * (K / 64u);
  metal::vec<float,8> Cn0 = float(0), Cn1 = float(0);
  for (uint k = 0; k < K; k += 16u) {
    metal::vec<bfloat,8> Af, Bn0, Bn1;
    NaxFrag::load_a(Af, A + m0 * K + k, int(K));
    NaxFrag::load_b_quant_u4(Bn0, Bp + pe, Bs + ge, Bb + ge, n0, k, K);
    NaxFrag::load_b_quant_u4(Bn1, Bp + pe, Bs + ge, Bb + ge, n0 + 16u, k, K);
    NaxFrag::mma(Cn0, Cn1, Af, Bn0, Bn1);
  }
  NaxFrag::store_c_scattered(Cn0, C, perm, m0, n0, N);
  NaxFrag::store_c_scattered(Cn1, C, perm, m0, n0 + 16u, N);
}
// TILED u4 grouped MoE (flint): the kernels above use one simdgroup per
// 16×32 tile and re-dequantize the expert weight every 16 rows,
// also re-reading A for each N tile: memory/L2 bound. Here a tile of BM
// rows (a single expert, `moe_g_offsets` pads each expert to BM) × 64
// columns per threadgroup of 4 simdgroups (2×2): the weight is dequantized
// once per BM rows into threadgroup memory (vectorized u4 loader), A once
// per tile. Same arithmetic as the 16×32 kernels (bfloat(x),
// bfloat(q·s+b), 16×32×16 MMA in the same K order): identical outputs.
// Preconditions on the Rust side: N % 64 == 0, K % 64 == 0.
constexpr constant uint MOE_TILED_BN = 64u, MOE_TILED_BK = 64u, MOE_TILED_BKP = 72u;
// fused gate+up + SwiGLU. A is gathered (perm/top_k) f32→bf16 into threadgroup
// memory: BM×72 bf16 + two 64×72 weight tiles (22.5 KB for BM = 32).
template <uint BM>
static void moe_grouped_gate_up_swiglu_u4_tiled(
    device const float* input, device const uint* Gp, device const bfloat* Gs,
    device const bfloat* Gb, device const uint* Up, device const bfloat* Us,
    device const bfloat* Ub, device bfloat* H, device const uint* tile_expert,
    device const uint* perm, uint4 mnkt, uint2 tgid, uint lid, uint sgid,
    threadgroup bfloat* As, threadgroup bfloat* Wg, threadgroup bfloat* Wu) {
  constexpr uint BN = MOE_TILED_BN, BK = MOE_TILED_BK, BKP = MOE_TILED_BKP;
  constexpr uint FM = BM / 32u;          // M fragments per simdgroup
  constexpr uint TPR = 128u / BM;        // threads per row of A
  constexpr uint CPT = BK / TPR;         // A columns per thread (16 or 32)
  uint N = mnkt.y, K = mnkt.z, top_k = mnkt.w;
  uint e = tile_expert[tgid.x];
  // Sentinel tile: the whole threadgroup exits before any barrier.
  if (e == 0xFFFFFFFFu) { return; }
  uint m0 = tgid.x * BM, n0 = tgid.y * BN;
  uint pe = e * N * (K / 8u);
  uint ge = e * N * (K / 64u);
  uint sg_m = sgid >> 1u, sg_n = sgid & 1u;
  uint ms = sg_m * 16u * FM, ns = sg_n * 32u;
  // A row loaded by this thread: perm read once, padding → zeros.
  uint arow = lid / TPR, acol = (lid % TPR) * CPT;
  uint slot = perm[m0 + arow];
  bool avalid = slot != 0xFFFFFFFFu;
  const device float* asrc = input + (avalid ? (slot / top_k) * K + acol : 0u);
  threadgroup metal::vec<bfloat,8>* adst =
      (threadgroup metal::vec<bfloat,8>*)(As + arow * BKP + acol);
  metal::vec<float,8> g[FM][2], u[FM][2];
  for (uint f = 0; f < FM; f++) {
    g[f][0] = float(0); g[f][1] = float(0); u[f][0] = float(0); u[f][1] = float(0);
  }
  for (uint k = 0; k < K; k += BK) {
    for (uint v = 0; v < CPT / 8u; v++) {
      metal::vec<bfloat,8> out = bfloat(0.0f);
      if (avalid) {
        const device float4* s4 = (const device float4*)(asrc + k + v * 8u);
        float4 lo = s4[0], hi = s4[1];
        out = metal::vec<bfloat,8>(bfloat(lo.x), bfloat(lo.y), bfloat(lo.z), bfloat(lo.w),
                                   bfloat(hi.x), bfloat(hi.y), bfloat(hi.z), bfloat(hi.w));
      }
      adst[v] = out;
    }
    load_b_tile_quant_u4_gs64_vec(Wg, Gp + pe, Gs + ge, Gb + ge, n0, k, N, K, lid);
    load_b_tile_quant_u4_gs64_vec(Wu, Up + pe, Us + ge, Ub + ge, n0, k, N, K, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 16u) {
      metal::vec<bfloat,8> af[FM], b0, b1;
      for (uint f = 0; f < FM; f++) {
        NaxFrag::load_a_tg(af[f], As + (ms + 16u * f) * BKP + kk, int(BKP));
      }
      NaxFrag::load_a_tg(b0, Wg + ns * BKP + kk, int(BKP));
      NaxFrag::load_a_tg(b1, Wg + (ns + 16u) * BKP + kk, int(BKP));
      for (uint f = 0; f < FM; f++) { NaxFrag::mma(g[f][0], g[f][1], af[f], b0, b1); }
      NaxFrag::load_a_tg(b0, Wu + ns * BKP + kk, int(BKP));
      NaxFrag::load_a_tg(b1, Wu + (ns + 16u) * BKP + kk, int(BKP));
      for (uint f = 0; f < FM; f++) { NaxFrag::mma(u[f][0], u[f][1], af[f], b0, b1); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint f = 0; f < FM; f++) {
    device bfloat* dst = H + (m0 + ms + 16u * f) * N + n0 + ns;
    NaxFrag::store_swiglu_bf16(g[f][0], u[f][0], dst, int(N));
    NaxFrag::store_swiglu_bf16(g[f][1], u[f][1], dst + 16u, int(N));
  }
}
// down + scatter per slot: A = contiguous bf16 hidden2 [max_m, K], read in
// fragments directly (no gather), one shared 64×72 weight tile.
template <uint BM>
static void moe_grouped_scatter_u4_tiled(
    device const bfloat* A, device const uint* Bp, device const bfloat* Bs,
    device const bfloat* Bb, device float* C, device const uint* tile_expert,
    device const uint* perm, uint3 mnk, uint2 tgid, uint lid, uint sgid,
    threadgroup bfloat* Ws) {
  constexpr uint BN = MOE_TILED_BN, BK = MOE_TILED_BK, BKP = MOE_TILED_BKP;
  constexpr uint FM = BM / 32u;
  uint N = mnk.y, K = mnk.z;
  uint e = tile_expert[tgid.x];
  if (e == 0xFFFFFFFFu) { return; }
  uint m0 = tgid.x * BM, n0 = tgid.y * BN;
  uint pe = e * N * (K / 8u);
  uint ge = e * N * (K / 64u);
  uint sg_m = sgid >> 1u, sg_n = sgid & 1u;
  uint ms = m0 + sg_m * 16u * FM, ns = sg_n * 32u;
  metal::vec<float,8> c[FM][2];
  for (uint f = 0; f < FM; f++) { c[f][0] = float(0); c[f][1] = float(0); }
  for (uint k = 0; k < K; k += BK) {
    load_b_tile_quant_u4_gs64_vec(Ws, Bp + pe, Bs + ge, Bb + ge, n0, k, N, K, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 16u) {
      metal::vec<bfloat,8> b0, b1;
      NaxFrag::load_a_tg(b0, Ws + ns * BKP + kk, int(BKP));
      NaxFrag::load_a_tg(b1, Ws + (ns + 16u) * BKP + kk, int(BKP));
      for (uint f = 0; f < FM; f++) {
        metal::vec<bfloat,8> af;
        NaxFrag::load_a(af, A + (ms + 16u * f) * K + k + kk, int(K));
        NaxFrag::mma(c[f][0], c[f][1], af, b0, b1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint f = 0; f < FM; f++) {
    NaxFrag::store_c_scattered(c[f][0], C, perm, ms + 16u * f, n0 + ns, N);
    NaxFrag::store_c_scattered(c[f][1], C, perm, ms + 16u * f, n0 + ns + 16u, N);
  }
}
#define MOE_TILED_KERNELS(BM)                                                              \
kernel void gemm_nax_coop_qb_grouped_gate_up_swiglu_u4_bm##BM(                             \
    device const float* input [[buffer(0)]], device const uint* Gp [[buffer(1)]],          \
    device const bfloat* Gs [[buffer(2)]], device const bfloat* Gb [[buffer(3)]],          \
    device const uint* Up [[buffer(4)]], device const bfloat* Us [[buffer(5)]],            \
    device const bfloat* Ub [[buffer(6)]], device bfloat* H [[buffer(7)]],                 \
    device const uint* tile_expert [[buffer(8)]], device const uint* perm [[buffer(9)]],   \
    constant uint4& mnkt [[buffer(10)]], uint2 tgid [[threadgroup_position_in_grid]],      \
    uint lid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]]) { \
  threadgroup metal::vec<bfloat,8> As8[BM * MOE_TILED_BKP / 8];                            \
  threadgroup metal::vec<bfloat,8> Wg8[MOE_TILED_BN * MOE_TILED_BKP / 8];                  \
  threadgroup metal::vec<bfloat,8> Wu8[MOE_TILED_BN * MOE_TILED_BKP / 8];                  \
  moe_grouped_gate_up_swiglu_u4_tiled<BM>(input, Gp, Gs, Gb, Up, Us, Ub, H, tile_expert,   \
      perm, mnkt, tgid, lid, sgid, (threadgroup bfloat*)As8, (threadgroup bfloat*)Wg8,     \
      (threadgroup bfloat*)Wu8);                                                           \
}                                                                                          \
kernel void gemm_nax_coop_qb_grouped_scatter_u4_bm##BM(                                    \
    device const bfloat* A [[buffer(0)]], device const uint* Bp [[buffer(1)]],             \
    device const bfloat* Bs [[buffer(2)]], device const bfloat* Bb [[buffer(3)]],          \
    device float* C [[buffer(4)]], device const uint* tile_expert [[buffer(5)]],           \
    device const uint* perm [[buffer(6)]], constant uint3& mnk [[buffer(7)]],              \
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], \
    uint sgid [[simdgroup_index_in_threadgroup]]) {                                        \
  threadgroup metal::vec<bfloat,8> Ws8[MOE_TILED_BN * MOE_TILED_BKP / 8];                  \
  moe_grouped_scatter_u4_tiled<BM>(A, Bp, Bs, Bb, C, tile_expert, perm, mnk, tgid, lid,    \
      sgid, (threadgroup bfloat*)Ws8);                                                     \
}
// NOTE: BM = 64 measured 3.4× slower than BM = 32 on flint-int4 (routed MoE at
// 32k 4.5 s in 16×32, 3.2 s in BM 32, 15 s in BM 64): only BM = 32 is instantiated.
MOE_TILED_KERNELS(32)
// Port of qmm_t_nax brick 6: GROUPING ON GPU (zero readback). atomic histogram →
// scan of 16-aligned offsets + fills tile_expert (sentinel 0xFFFFFFFF) → build atomic
// perm. All in 1 command buffer, like MLX's adjust_matrix_offsets.
kernel void moe_g_fill_u32(device uint* buf [[buffer(0)]],
                           constant uint2& nv [[buffer(1)]], // (n, value)
                           uint gid [[thread_position_in_grid]]) {
  if (gid >= nv.x) { return; }
  buf[gid] = nv.y;
}
kernel void moe_g_histogram(device const uint* indices [[buffer(0)]],
                            device atomic_uint* counts [[buffer(1)]],
                            constant uint& total [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
  if (gid >= total) { return; }
  atomic_fetch_add_explicit(&counts[indices[gid]], 1u, memory_order_relaxed);
}
// 1 threadgroup, 1 thread: exclusive scan of the counts padded to `tile_m` rows
// (16 for the 16×32 kernels, BM for the tiled ones: a tile never crosses
// two experts) → padded_offset + fills tile_expert + cursor=
// padded_offset. Few experts (256).
kernel void moe_g_offsets(device const uint* counts [[buffer(0)]],
                          device uint* padded_offset [[buffer(1)]],
                          device uint* tile_expert [[buffer(2)]],
                          device atomic_uint* cursor [[buffer(3)]],
                          constant uint2& experts_tile [[buffer(4)]], // (experts, tile_m)
                          uint gid [[thread_position_in_grid]]) {
  if (gid != 0) { return; }
  uint experts = experts_tile.x, tile_m = experts_tile.y;
  uint moff = 0u, toff = 0u;
  for (uint e = 0; e < experts; e++) {
    padded_offset[e] = moff;
    atomic_store_explicit(&cursor[e], moff, memory_order_relaxed);
    uint tiles = (counts[e] + tile_m - 1u) / tile_m;
    for (uint t = 0; t < tiles; t++) { tile_expert[toff + t] = e; }
    moff += tiles * tile_m;
    toff += tiles;
  }
}
kernel void moe_g_perm(device const uint* indices [[buffer(0)]],
                       device atomic_uint* cursor [[buffer(1)]],
                       device uint* perm [[buffer(2)]],
                       constant uint& total [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
  if (gid >= total) { return; }
  uint pos = atomic_fetch_add_explicit(&cursor[indices[gid]], 1u, memory_order_relaxed);
  perm[pos] = gid;
}
// Port of qmm_t_nax brick 5: padded gather/scatter (MoE orchestration). perm[p]=valid
// slot (token*top_k+k), 0xFFFFFFFF = padding. Each expert padded to 16 rows.
kernel void moe_coop_gather_padded(device const float* input [[buffer(0)]],
                                   device const uint* perm   [[buffer(1)]],
                                   device bfloat* out        [[buffer(2)]],
                                   constant uint4& dims      [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
  uint mpad = dims.x, hidden = dims.y, top_k = dims.z;
  uint total = mpad * hidden;
  if (gid >= total) { return; }
  uint p = gid / hidden, h = gid - p * hidden;
  uint slot = perm[p];
  out[gid] = (slot == 0xFFFFFFFFu) ? bfloat(0.0f) : bfloat(input[(slot / top_k) * hidden + h]);
}
kernel void moe_coop_scatter_padded(device const float* result [[buffer(0)]],
                                    device const uint* perm    [[buffer(1)]],
                                    device float* scratch      [[buffer(2)]],
                                    constant uint4& dims       [[buffer(3)]],
                                    uint gid [[thread_position_in_grid]]) {
  uint mpad = dims.x, out_dim = dims.y;
  uint total = mpad * out_dim;
  if (gid >= total) { return; }
  uint p = gid / out_dim, o = gid - p * out_dim;
  uint slot = perm[p];
  if (slot == 0xFFFFFFFFu) { return; }
  scratch[slot * out_dim + o] = result[gid];
}
// Port of qmm_t_nax brick 4: GROUPED quantized GEMM (MoE). ONE dispatch for all experts.
// A bf16 [M_padded,K] = activations sorted+padded by expert (16-aligned). Bp/Bs/Bb
// = stacked weights [experts,N,K]. tile_expert[M tile] → expert (packed/scales/
// biases offsets). C=A·deq(B_e)^T. Grid (M_padded/16, N/32). This is the mlx gather_qmm technique.
kernel void gemm_nax_coop_qb_grouped(device const bfloat* A [[buffer(0)]],
                                     device const uint* Bp   [[buffer(1)]],
                                     device const bfloat* Bs [[buffer(2)]],
                                     device const bfloat* Bb [[buffer(3)]],
                                     device float* C         [[buffer(4)]],
                                     device const uint* tile_expert [[buffer(5)]],
                                     constant uint3& mnk     [[buffer(6)]],
                                     uint2 tgid [[threadgroup_position_in_grid]]) {
  uint N = mnk.y, K = mnk.z;
  uint e = tile_expert[tgid.x];
  if (e == 0xFFFFFFFFu) { return; } // unused padding tile (GPU grouping)
  uint m0 = tgid.x * 16u, n0 = tgid.y * 32u;
  uint pe = e * N * (K / 4u);
  uint ge = e * N * (K / 64u);
  metal::vec<float,8> Cn0 = float(0), Cn1 = float(0);
  for (uint k = 0; k < K; k += 16u) {
    metal::vec<bfloat,8> Af, Bn0, Bn1;
    NaxFrag::load_a(Af, A + m0 * K + k, int(K));
    NaxFrag::load_b_quant(Bn0, Bp + pe, Bs + ge, Bb + ge, n0, k, K);
    NaxFrag::load_b_quant(Bn1, Bp + pe, Bs + ge, Bb + ge, n0 + 16u, k, K);
    NaxFrag::mma(Cn0, Cn1, Af, Bn0, Bn1);
  }
  NaxFrag::store_c(Cn0, C + m0 * N + n0, int(N));
  NaxFrag::store_c(Cn1, C + m0 * N + n0 + 16u, int(N));
}
