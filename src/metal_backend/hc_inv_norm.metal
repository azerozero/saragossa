// Flat [row, 4 streams, 2048 columns] view shared by the FAST f32 readers.
// Keep the rounding boundary of the old device store. Only the reconstruction
// forbids contraction. The consuming dot products keep their original FMAs.
struct HcInvNorm {
    device const float* h;
    device const float* inv;
    device const float* w;

    float operator[](uint i) const thread {
#pragma METAL fp contract(off)
        return (h[i] * inv[i / 2048u]) * (1.0f + w[i % 8192u]);
    }
};
