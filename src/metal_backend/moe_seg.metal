// Qwen4 u4/gs64 FAST prefill. Compiled with the NaxFrag primitives in na_gemm.
// One thread per expert. Scan both tile counts along with the compact row
// count so gate/up and down can use different heights over the same rows.
kernel void moe_seg_offsets(
    device const uint* counts [[buffer(0)]], device atomic_uint* cursor [[buffer(1)]],
    device uint4* tiles [[buffer(2)]], constant uint2& bm [[buffer(3)]],
    uint e [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint3 sums[8];
  uint rows = counts[e];
  uint2 n = (uint2(rows) + bm - 1u) / bm;
  uint3 base = uint3(simd_prefix_exclusive_sum(rows),
                     simd_prefix_exclusive_sum(n.x), simd_prefix_exclusive_sum(n.y));
  if (lane == 31u) { sums[sg] = base + uint3(rows, n); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint3 total = 0u;
  for (uint s = 0; s < 8u; ++s) {
    if (s < sg) { base += sums[s]; }
    total += sums[s];
  }
  if (e == 0u) { tiles[0] = uint4(total.y, total.z, 0u, 0u); }
  atomic_store_explicit(cursor + e, base.x, memory_order_relaxed);
  for (uint t = 0; t < n.x; ++t) {
    uint m = t * bm.x;
    tiles[1u + base.y + t] = uint4(base.x + m, e, min(bm.x, rows - m), 0u);
  }
  for (uint t = 0; t < n.y; ++t) {
    uint m = t * bm.y;
    tiles[1u + total.y + base.z + t] = uint4(base.x + m, e, min(bm.y, rows - m), 0u);
  }
}

// Counting sort. Within an expert the order is immaterial: both maps are
// emitted from the same atomic reservation, and combine visits ranks in order.
kernel void moe_seg_perm(
    device const uint* ids [[buffer(0)]], device atomic_uint* cursor [[buffer(1)]],
    device uint* map [[buffer(2)]], device uint* inverse [[buffer(3)]],
    uint slot [[thread_position_in_grid]]) {
  uint row = atomic_fetch_add_explicit(cursor + ids[slot], 1u, memory_order_relaxed);
  map[row] = slot / 8u;
  inverse[slot] = row;
}

namespace moe_seg {
using BF4 = metal::vec<bfloat, 4>;
using BF8 = metal::vec<bfloat, 8>;
using F8 = metal::vec<float, 8>;

// A loader owns 32 adjacent codes, never straddling a quantization group.
// Each pair of 16-column fragments is [gate, up] for the same output lanes.
struct Packed {
  uint4 words;
  float scale, bias;
};

template <uint K>
static inline Packed fetch(device const uint* packed, device const bfloat* scales,
                           device const bfloat* biases, uint row, uint k) {
  uint g = row * (K / 64u) + k / 64u;
  uint4 words = *((device const uint4*)(packed + row * (K / 8u) + k / 8u));
  return Packed{words, float(scales[g]), float(biases[g])};
}

static inline void unpack(threadgroup bfloat* dst, const thread Packed& w) {
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 4u; ++i) {
    BF8 v;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j) {
      v[j] = bfloat(float((w.words[i] >> (j * 4u)) & 15u) * w.scale + w.bias);
    }
    ((threadgroup BF8*)dst)[i] = v;
  }
}

// No activation tile in threadgroup memory. Resolve the four lane offsets
// once, then reuse them through K. Clamp only the unobserved tail lanes.
template <bool GATE, uint BK>
static inline void project(
    device const bfloat* x, device const uint* packed, device const bfloat* scales,
    device const bfloat* biases, device const uint* up, device const bfloat* us,
    device const bfloat* ub, device bfloat* y, device const uint* map,
    uint4 tile, uint col, uint lid, uint sg, threadgroup bfloat* ws) {
  constexpr uint K = GATE ? 2048u : 512u;
  constexpr uint N = GATE ? 512u : 2048u;
  constexpr uint stride = BK + 8u;
  constexpr bool db = BK == 64u;
  uint sm = (sg / 2u) * 32u;
  uint sn = (sg % 2u) * 32u;
  uint live = min(32u, tile.z - min(tile.z, sm));
  uint n0 = col * (GATE ? 32u : 64u);
  short2 sc = NaxFrag::get_coord();
  uint offsets[2][2];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 2u; ++i) {
    #pragma clang loop unroll(full)
    for (uint h = 0; h < 2u; ++h) {
      uint r = tile.x + min(tile.z - 1u, sm + i * 16u + h * 8u + uint(sc.y));
      offsets[i][h] = (GATE ? map[r] : r) * K + uint(sc.x);
    }
  }

  // At BM96 four simdgroups load the weights and all six do tensor work.
  constexpr uint loaders = GATE && !db ? 256u : 128u;
  constexpr uint parts = 64u * BK / (32u * loaders);
  uint wr = lid / (loaders / 64u);
  uint wk = (lid % (loaders / 64u)) * (parts * 32u);
  bool second = GATE && (wr & 16u) != 0u;
  uint nr = GATE ? ((wr / 32u) * 16u + wr % 16u) : wr;
  uint row = tile.y * N + n0 + nr;
  device const uint* wp = second ? up : packed;
  device const bfloat* sp = second ? us : scales;
  device const bfloat* bp = second ? ub : biases;

  F8 a0[2], a1[2];
  a0[0] = a0[1] = a1[0] = a1[1] = float(0);
  Packed next;
  if (db && lid < loaders) {
    next = fetch<K>(wp, sp, bp, row, wk);
    unpack(ws + wr * stride + wk, next);
  }
  for (uint k = 0; k < K; k += BK) {
    uint bank = db ? ((k / BK) & 1u) * (64u * stride) : 0u;
    if (!db) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lid < loaders) {
        #pragma clang loop unroll(full)
        for (uint part = 0; part < parts; ++part) {
          uint off = wk + part * 32u;
          Packed value = fetch<K>(wp, sp, bp, row, k + off);
          unpack(ws + wr * stride + off, value);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool more = db && k + BK < K && lid < loaders;
    if (more) { next = fetch<K>(wp, sp, bp, row, k + BK + wk); }
    if (live > 0u) {
      // DB unrolls both 32-deep substeps. SEG keeps the four substeps
      // in a loop to bound register pressure on a 128-deep weight tile.
      constexpr uint step = db ? 64u : 32u;
      #pragma clang loop unroll(disable)
      for (uint group = 0; group < BK; group += step) {
        #pragma clang loop unroll(full)
        for (uint part = 0; part < step; part += 32u) {
          uint kk = group + part;
          BF8 b0[2], b1[2];
          #pragma clang loop unroll(full)
          for (uint j = 0; j < 2u; ++j) {
            threadgroup bfloat* b = ws + bank + sn * stride + kk + j * 16u;
            NaxFrag::load_a_tg(b0[j], b, int(stride));
            NaxFrag::load_a_tg(b1[j], b + 16u * stride, int(stride));
          }
          #pragma clang loop unroll(full)
          for (uint i = 0; i < 2u; ++i) {
            if (live > i * 16u) {
              #pragma clang loop unroll(full)
              for (uint j = 0; j < 2u; ++j) {
                BF8 a;
                #pragma clang loop unroll(full)
                for (uint h = 0; h < 2u; ++h) {
                  device const bfloat* src = x + offsets[i][h] + k + kk + j * 16u;
                  BF4 v = *((device const BF4*)src);
                  for (uint c = 0; c < 4u; ++c) { a[h * 4u + c] = v[c]; }
                }
                NaxFrag::mma(a0[i], a1[i], a, b0[j], b1[j]);
              }
            }
          }
        }
      }
    }
    // A DB step writes the other bank. The next iteration's barrier
    // publishes it and also retires all reads of the current bank.
    if (more) { unpack(ws + (64u * stride - bank) + wr * stride + wk, next); }
  }
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 2u; ++i) {
    for (uint h = 0; h < 2u; ++h) {
      uint r = i * 16u + h * 8u + uint(sc.y);
      if (r >= live) { continue; }
      uint n = n0 + (GATE ? sn / 2u : sn) + uint(sc.x);
      device bfloat* dst = y + (tile.x + sm + r) * N + n;
      BF4 v, w;
      for (uint c = 0; c < 4u; ++c) {
        uint j = h * 4u + c;
        float g = a0[i][j], u = a1[i][j];
        if (GATE) {
          // Match the rounded projections and bf16 SwiGLU intermediates.
          bfloat gate = bfloat(g);
          bfloat sigmoid = bfloat(1.0f / (1.0f + exp(-float(gate))));
          v[c] = bfloat(gate * sigmoid) * bfloat(u);
        } else {
          v[c] = bfloat(g);
          w[c] = bfloat(u);
        }
      }
      *((device BF4*)dst) = v;
      if (!GATE) { *((device BF4*)(dst + 16u)) = w; }
    }
  }
}

template <bool GATE, bool GX, uint BK>
static inline void run(
    device const bfloat* x, device const uint* packed, device const bfloat* scales,
    device const bfloat* biases, device const uint* up, device const bfloat* us,
    device const bfloat* ub, device bfloat* y, device const uint4* tiles, device const uint* map,
    uint2 tg, uint lid, uint sg, threadgroup bfloat* ws) {
  constexpr uint columns = GATE ? 16u : 32u;
  uint t = GX ? (tg.y / columns) * 32u + tg.x : tg.y;
  uint col = GX ? tg.y % columns : tg.x;
  uint4 header = tiles[0];
  if (t >= (GATE ? header.x : header.y)) { return; }
  uint4 tile = tiles[1u + (GATE ? 0u : header.x) + t];
  project<GATE, BK>(x, packed, scales, biases, up, us, ub, y, map, tile, col, lid, sg, ws);
}
} // namespace moe_seg

// The DB kernels alternate two BK64 tiles. The BK128 gate tile reserves
// another 8 KiB to match the large-chunk occupancy plan.
#define SEG_GATE(NAME, GX, BK, WORDS)                                                     \
kernel void NAME(                                                                         \
    device const bfloat* x [[buffer(0)]], device const uint* gp [[buffer(1)]],             \
    device const bfloat* gs [[buffer(2)]], device const bfloat* gb [[buffer(3)]],          \
    device const uint* up [[buffer(4)]], device const bfloat* us [[buffer(5)]],            \
    device const bfloat* ub [[buffer(6)]], device bfloat* y [[buffer(7)]],                 \
    device const uint4* tiles [[buffer(8)]], device const uint* map [[buffer(9)]],         \
    uint2 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],   \
    uint sg [[simdgroup_index_in_threadgroup]]) {                                         \
  threadgroup moe_seg::BF8 ws[(WORDS) / 8];                                               \
  moe_seg::run<true, GX, BK>(x, gp, gs, gb, up, us, ub, y, tiles, map, tg, lid, sg,        \
                              (threadgroup bfloat*)ws);                                   \
}
SEG_GATE(moe_seg_gate_db64,   false, 64,  2 * 64 * 72)
SEG_GATE(moe_seg_gate_db64_x, true,  64,  2 * 64 * 72)
SEG_GATE(moe_seg_gate_db96_x, true,  64,  2 * 64 * 72)
SEG_GATE(moe_seg_gate_128_x,  true,  128, 64 * 136 + 4096)
#undef SEG_GATE

#define SEG_DOWN(NAME, GX, BK, WORDS)                                                     \
kernel void NAME(                                                                         \
    device const bfloat* x [[buffer(0)]], device const uint* wp [[buffer(1)]],             \
    device const bfloat* s [[buffer(2)]], device const bfloat* b [[buffer(3)]],            \
    device bfloat* y [[buffer(4)]], device const uint4* tiles [[buffer(5)]],               \
    uint2 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],   \
    uint sg [[simdgroup_index_in_threadgroup]]) {                                         \
  threadgroup moe_seg::BF8 ws[(WORDS) / 8];                                               \
  moe_seg::run<false, GX, BK>(x, wp, s, b, nullptr, nullptr, nullptr, y, tiles, nullptr,   \
                               tg, lid, sg, (threadgroup bfloat*)ws);                     \
}
SEG_DOWN(moe_seg_down_db64, false, 64,  2 * 64 * 72)
SEG_DOWN(moe_seg_down_96_x, true,  128, 64 * 136)
#undef SEG_DOWN

// One group per token. Only this read uses the inverse permutation.
kernel void moe_seg_weighted_sum(
    device const moe_seg::BF4* sorted [[buffer(0)]], device const uint* inverse [[buffer(1)]],
    device const float* scores [[buffer(2)]], device float4* output [[buffer(3)]],
    uint token [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  threadgroup uint rows[8];
  threadgroup float weights[8];
  if (lid < 8u) {
    rows[lid] = inverse[token * 8u + lid];
    weights[lid] = scores[token * 8u + lid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = lid; d < 512u; d += 256u) {
    float4 sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 8u; ++r) {
      sum += float4(sorted[rows[r] * 512u + d]) * weights[r];
    }
    output[token * 512u + d] = sum;
  }
}
