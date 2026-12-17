// Compensated dot products for MoE gates and norms. Compile without fast
// math. Reassociation or implicit contraction would erase the residuals.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

struct ff { float hi; float lo; };
static inline ff two_sum(float a, float b) {
    const float s = a + b;
    const float bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}
static inline ff quick_sum(float a, float b) {
    const float s = a + b;
    return {s, b - (s - a)};
}
static inline ff ff_add(ff a, ff b) {
    const ff s = two_sum(a.hi, b.hi);
    return quick_sum(s.hi, s.lo + (a.lo + b.lo));
}

// Keep both the product and addition residuals in each lane.
static inline ff dot_add(ff acc, float x, float y) {
    const float p = x * y;
    const ff s = two_sum(acc.hi, p);
    return {s.hi, acc.lo + (s.lo + fma(x, y, -p))};
}

// Only lane zero consumes the result. Combine both words at every level,
// including when the high words of two partials cancel.
static inline ff simd_dot_sum(ff v) {
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        const ff other = {simd_shuffle_down(v.hi, offset), simd_shuffle_down(v.lo, offset)};
        v = ff_add(v, other);
    }
    return v;
}

// One 256-thread group, eight 32-lane SIMD groups. Only thread zero
// consumes the result. Protect the shared partials before reuse.
static inline float tg_dot_sum(ff v, threadgroup ff* part, uint tid) {
    v = simd_dot_sum(v);
    if ((tid & 31u) == 0u) {
        part[tid >> 5] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        v = part[0];
        for (uint i = 1u; i < 8u; ++i) {
            v = ff_add(v, part[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v.hi + v.lo;
}
