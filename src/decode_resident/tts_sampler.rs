//! GPU top-k/top-p sampling of the Qwen3-TTS code predictor codebooks.
//!
//! One threadgroup reproduces `token_distribution_top_k_top_p` then
//! `sample_from_token_distribution` (`crate::sampling`) on a vocabulary of at
//! most [`TTS_SAMPLER_MAX_VOCAB`] logits: softmax with temperature over the
//! whole vocabulary, full sort by (probability descending, index ascending),
//! top-k truncation, top-p nucleus, renormalization, then cumulative draw.
//! The uniform is `splitmix_unit_f32` on the draw's SplitMix64 state, the
//! same as `DeterministicSampler::next_unit_f32`.
//!
//! Only rounding differs: the softmax maximum and sum are tree-reduced
//! instead of accumulated sequentially, and `exp` comes from Metal. Draws can
//! therefore flip on a near-tie. The oracle `fused_codebooks_match_cpu_oracle`
//! measures the gap on probabilities and draws. The kernel is compiled
//! without fast-math.
//!
//! There is no repetition penalty here: the reference applies it only to
//! cb0 (talker history), never to the code predictor codebooks.

use super::kernels::compile_kernels;
use super::*;

/// Maximum vocabulary sorted in one threadgroup (2 elements per thread).
pub(crate) const TTS_SAMPLER_MAX_VOCAB: usize = 2048;
/// (probability, index) pairs written per draw in the oracle trace.
pub(crate) const TTS_SAMPLER_TRACE_K: usize = 64;
const THREADS: usize = TTS_SAMPLER_MAX_VOCAB / 2;

const TTS_SAMPLER_KERNEL: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant uint SORT_N = 2048u;
constant uint THREADS = 1024u;
constant uint TRACE_K = 64u;
constant uint PARTIAL_K = 64u;

static inline float tts_splitmix_unit_f32(ulong state) {
    state += 0x9E3779B97F4A7C15ul;
    ulong z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31);
    const uint mantissa = uint(z >> 40) & 0x00ffffffu;
    return float(mantissa) / 16777216.0f;
}

// CPU `by_rank` order: probability descending, then index ascending.
static inline bool tts_ranks_before(float pa, uint ia, float pb, uint ib) {
    return pa > pb || (pa == pb && ia < ib);
}

// dims = (count, top_k, slot, flags: bit 0 trace, bit 1 partial
// selection), params = (temperature, top_p).
// `rng_state` is the state BEFORE the draw (DeterministicSampler::state()).
kernel void tts_sample_codebook_f32(
    device const float* logits [[buffer(0)]],
    device uint* codes [[buffer(1)]],
    device float* trace [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant float2& params [[buffer(4)]],
    constant ulong& rng_state [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float probs[SORT_N];
    threadgroup uint ids[SORT_N];
    threadgroup float reduce[THREADS];

    const uint count = dims.x;
    const float temperature = max(params.x, 0.0001f);
    const float top_p = params.y;

    float local_max = -INFINITY;
    for (uint i = tid; i < count; i += THREADS) {
        local_max = fmax(local_max, logits[i]);
    }
    reduce[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = THREADS / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            reduce[tid] = fmax(reduce[tid], reduce[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float max_value = reduce[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint i = tid; i < SORT_N; i += THREADS) {
        float value = -1.0f;
        if (i < count) {
            value = precise::exp((logits[i] - max_value) / temperature);
            local_sum += value;
        }
        probs[i] = value;
        ids[i] = i;
    }
    reduce[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = THREADS / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            reduce[tid] += reduce[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float total = reduce[0];
    for (uint i = tid; i < count; i += THREADS) {
        probs[i] = probs[i] / total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((dims.w & 2u) != 0u && dims.y <= PARTIAL_K) {
        // Exact partial selection of the first PARTIAL_K ranks: each simdgroup
        // sorts its block of 64, then five levels merge two blocks keeping the
        // best 64. The (probability, index) order is strict: these ranks are
        // those of the full sort, bit for bit.
        const uint lane = tid % 32u;
        const uint simd = tid / 32u;
        for (uint k = 2u; k <= PARTIAL_K; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                const uint a = (tid / j) * 2u * j + (tid % j);
                const uint b = a + j;
                const float pa = probs[a];
                const float pb = probs[b];
                const uint ia = ids[a];
                const uint ib = ids[b];
                const bool descending = k == PARTIAL_K || (a & k) == 0u;
                if (descending != tts_ranks_before(pa, ia, pb, ib)) {
                    probs[a] = pb;
                    probs[b] = pa;
                    ids[a] = ib;
                    ids[b] = ia;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint span = 1u; span < SORT_N / PARTIAL_K; span <<= 1u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint block = simd * 2u * span;
            if (block < SORT_N / PARTIAL_K) {
                const uint base_a = block * PARTIAL_K;
                const uint base_b = (block + span) * PARTIAL_K;
                // Block A descending against reversed B: the better of each pair
                // forms a bitonic sequence of the top 64 of A ∪ B.
                for (uint r = lane; r < PARTIAL_K; r += 32u) {
                    const float pa = probs[base_a + r];
                    const uint ia = ids[base_a + r];
                    const float pb = probs[base_b + PARTIAL_K - 1u - r];
                    const uint ib = ids[base_b + PARTIAL_K - 1u - r];
                    if (!tts_ranks_before(pa, ia, pb, ib)) {
                        probs[base_a + r] = pb;
                        ids[base_a + r] = ib;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = PARTIAL_K >> 1u; j > 0u; j >>= 1u) {
                    const uint a = base_a + (lane / j) * 2u * j + (lane % j);
                    const uint b = a + j;
                    const float pa = probs[a];
                    const float pb = probs[b];
                    const uint ia = ids[a];
                    const uint ib = ids[b];
                    if (!tts_ranks_before(pa, ia, pb, ib)) {
                        probs[a] = pb;
                        probs[b] = pa;
                        ids[a] = ib;
                        ids[b] = ia;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
    // Full bitonic sort, descending by rank. The padding (-1) ends up last.
    for (uint k = 2u; k <= SORT_N; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const uint a = (tid / j) * 2u * j + (tid % j);
            const uint b = a + j;
            const float pa = probs[a];
            const float pb = probs[b];
            const uint ia = ids[a];
            const uint ib = ids[b];
            const bool a_first = tts_ranks_before(pa, ia, pb, ib);
            if (((a & k) == 0u) != a_first) {
                probs[a] = pb;
                probs[b] = pa;
                ids[a] = ib;
                ids[b] = ia;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    }

    if (tid != 0u) {
        return;
    }
    const uint top_k = min(dims.y, count);
    float top_sum = 0.0f;
    for (uint r = 0u; r < top_k; ++r) {
        top_sum += probs[r];
    }
    uint kept = 1u;
    if (top_sum > FLT_EPSILON) {
        float cumulative = 0.0f;
        for (uint r = 0u; r < top_k; ++r) {
            cumulative += probs[r] / top_sum;
            kept = r + 1u;
            if (r == 0u || cumulative < top_p) {
                continue;
            }
            break;
        }
    }
    float kept_sum = 0.0f;
    for (uint r = 0u; r < kept; ++r) {
        kept_sum += probs[r];
    }
    // CPU fallback on a degenerate mass: argmax, here the first rank.
    const bool degenerate = top_sum <= FLT_EPSILON || kept_sum <= FLT_EPSILON;
    if (degenerate) {
        kept = 1u;
    }
    float normalized_sum = 0.0f;
    for (uint r = 0u; r < kept; ++r) {
        normalized_sum += degenerate ? 1.0f : probs[r] / kept_sum;
    }
    const float roll = tts_splitmix_unit_f32(rng_state) * normalized_sum;
    float acc = 0.0f;
    uint chosen = ids[kept - 1u];
    for (uint r = 0u; r < kept; ++r) {
        const float prob = degenerate ? 1.0f : probs[r] / kept_sum;
        if (prob <= 0.0f) {
            continue;
        }
        acc += prob;
        if (roll <= acc) {
            chosen = ids[r];
            break;
        }
    }
    const uint slot = dims.z;
    codes[slot] = chosen;
    if ((dims.w & 1u) != 0u) {
        device float* row = trace + slot * 2u * TRACE_K;
        for (uint r = 0u; r < TRACE_K; ++r) {
            const bool live = r < kept;
            row[r] = live ? (degenerate ? 1.0f : probs[r] / kept_sum) : 0.0f;
            row[TRACE_K + r] = as_type<float>(live ? ids[r] : 0xffffffffu);
        }
    }
}
"#;

/// Parameters of one codebook draw; `top_k` in `1..count`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TtsCodebookSample {
    pub(crate) temperature: f32,
    pub(crate) top_k: usize,
    pub(crate) top_p: f32,
}

pub(crate) struct TtsSamplerKernel {
    pipeline: ComputePipelineState,
}

impl std::fmt::Debug for TtsSamplerKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TtsSamplerKernel").finish_non_exhaustive()
    }
}

impl DecodeResidentState {
    fn tts_sampler_kernel(&self) -> Result<&TtsSamplerKernel> {
        if let Some(kernel) = self.tts_sampler_kernel.get() {
            return Ok(kernel);
        }
        let pipeline = compile_kernels(
            &self.device,
            TTS_SAMPLER_KERNEL,
            &["tts_sample_codebook_f32"],
            false,
        )?
        .pop()
        .ok_or_else(|| InferError::Metal("pipeline tts_sample_codebook_f32 missing".into()))?;
        if (pipeline.max_total_threads_per_threadgroup() as usize) < THREADS {
            return Err(InferError::Metal(format!(
                "TTS sampling: {THREADS} threads per threadgroup required"
            )));
        }
        Ok(self
            .tts_sampler_kernel
            .get_or_init(|| TtsSamplerKernel { pipeline }))
    }

    /// Encodes one codebook draw: reads `count` logits, writes the drawn index
    /// into `codes[slot]` and, if `trace`, the kept distribution into
    /// `trace_buffer[slot]` (64 probabilities then 64 indices as f32 bits).
    ///
    /// # Errors
    ///
    /// Returns an error if `count` exceeds [`TTS_SAMPLER_MAX_VOCAB`], if
    /// `top_k` is outside `1..count` or if the kernel does not compile.
    #[expect(
        clippy::too_many_arguments,
        reason = "input, output and trace buffers, slot and draw parameters"
    )]
    pub(crate) fn encode_tts_codebook_sample(
        &self,
        encoder: &ComputeCommandEncoderRef,
        logits: &BufferRef,
        count: usize,
        codes: &BufferRef,
        slot: usize,
        trace: Option<&BufferRef>,
        sample: TtsCodebookSample,
        rng_state: u64,
    ) -> Result<()> {
        if count == 0 || count > TTS_SAMPLER_MAX_VOCAB || sample.top_k == 0 || sample.top_k >= count
        {
            return Err(InferError::Config(format!(
                "GPU TTS sampling: vocab={count}, top_k={} out of range",
                sample.top_k
            )));
        }
        let to_u32 = |value: usize, label: &str| {
            u32::try_from(value)
                .map_err(|_| InferError::Dimension(format!("{label} out of u32 range")))
        };
        let dims = [
            to_u32(count, "TTS sampling vocab")?,
            to_u32(sample.top_k, "TTS sampling top_k")?,
            to_u32(slot, "TTS sampling slot")?,
            u32::from(trace.is_some())
                | (u32::from(crate::runtime_flags::tts_sampler_partial_topk_enabled()) << 1),
        ];
        let params = [sample.temperature, sample.top_p];
        let kernel = self.tts_sampler_kernel()?;
        encoder.set_compute_pipeline_state(&kernel.pipeline);
        encoder.set_buffer(0, Some(logits), 0);
        encoder.set_buffer(1, Some(codes), 0);
        // Without a trace, the kernel never writes argument 2. It stays bound.
        encoder.set_buffer(2, Some(trace.unwrap_or(codes)), 0);
        set_bytes(encoder, 3, &dims);
        set_bytes(encoder, 4, &params);
        set_bytes(encoder, 5, &[rng_state]);
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(THREADS as u64, 1, 1));
        crate::metal_backend::post_dispatch_barrier(encoder);
        Ok(())
    }
}

fn set_bytes<T: Copy>(encoder: &ComputeCommandEncoderRef, index: u64, values: &[T]) {
    encoder.set_bytes(
        index,
        std::mem::size_of_val(values) as u64,
        values.as_ptr().cast::<c_void>(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Partial selection against full sort: same codes and same traces bit for
    /// bit, with random logits including ties and partial vocabularies.
    #[test]
    fn partial_topk_matches_full_sort() -> Result<()> {
        let Some(state) = super::super::tests::try_state()? else {
            return Ok(());
        };
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..48_usize {
            let count = [2048, 2048, 1931, 777][case % 4];
            let top_k = [50, 64, 1, 17][case / 4 % 4];
            // Repeated integer values: many exact ties.
            let logits = (0..count)
                .map(|_| {
                    let raw = next();
                    if case % 3 == 0 {
                        (raw % 7) as f32
                    } else {
                        (raw % 20_000) as f32 / 1000.0 - 10.0
                    }
                })
                .collect::<Vec<_>>();
            let sample = TtsCodebookSample {
                temperature: [0.9, 1.0, 0.3][case % 3],
                top_k,
                top_p: [1.0, 0.8, 0.95][case / 3 % 3],
            };
            let rng = next();
            let run = |partial: bool| -> Result<(Vec<u32>, Vec<u32>)> {
                crate::runtime_flags::with_tts_sampler_partial_topk(partial, || {
                    let input = super::super::tests::lease_with(&state, &logits)?;
                    let codes = state.scratch().lease(1, GpuElement::U32)?;
                    let trace = state
                        .scratch()
                        .lease(2 * TTS_SAMPLER_TRACE_K, GpuElement::F32)?;
                    let command_buffer = state.queue().new_command_buffer();
                    let encoder = command_buffer.new_compute_command_encoder();
                    state.encode_tts_codebook_sample(
                        encoder,
                        input.tensor().buffer(),
                        count,
                        codes.tensor().buffer(),
                        0,
                        Some(trace.tensor().buffer()),
                        sample,
                        rng,
                    )?;
                    encoder.end_encoding();
                    crate::metal_backend::commit_and_wait(command_buffer)?;
                    let codes = crate::metal_backend::read_u32_buffer(codes.tensor().buffer(), 1)?;
                    let trace = crate::metal_backend::read_f32_buffer(
                        trace.tensor().buffer(),
                        2 * TTS_SAMPLER_TRACE_K,
                    )?;
                    Ok((codes, trace.iter().map(|value| value.to_bits()).collect()))
                })
            };
            assert_eq!(run(true)?, run(false)?, "case {case}");
        }
        Ok(())
    }
    /// GPU measurement of the draw: 150 draws (10 frames of 15 heads) in one
    /// command buffer, partial top-64 against full sort.
    /// `cargo test --release --all-features tts_sampler_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "GPU bench, run under the lock"]
    fn tts_sampler_bench() -> Result<()> {
        let Some(state) = super::super::tests::try_state()? else {
            return Ok(());
        };
        let logits = (0..2048_u32)
            .map(|i| ((i.wrapping_mul(2_654_435_761) >> 8) % 20_000) as f32 / 1000.0 - 10.0)
            .collect::<Vec<_>>();
        let sample = TtsCodebookSample {
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
        };
        let input = super::super::tests::lease_with(&state, &logits)?;
        let codes = state.scratch().lease(15, GpuElement::U32)?;
        for partial in [true, false, true, false] {
            let mut best = f64::MAX;
            for _ in 0..20 {
                let elapsed = crate::runtime_flags::with_tts_sampler_partial_topk(partial, || {
                    let command_buffer = state.queue().new_command_buffer();
                    let encoder = command_buffer.new_compute_command_encoder();
                    for draw in 0..150_usize {
                        state.encode_tts_codebook_sample(
                            encoder,
                            input.tensor().buffer(),
                            2048,
                            codes.tensor().buffer(),
                            draw % 15,
                            None,
                            sample,
                            draw as u64,
                        )?;
                    }
                    encoder.end_encoding();
                    let started = std::time::Instant::now();
                    crate::metal_backend::commit_and_wait(command_buffer)?;
                    Ok::<_, InferError>(started.elapsed().as_secs_f64())
                })?;
                best = best.min(elapsed);
            }
            println!(
                "tts_sampler partial={partial} us_per_draw={:.2} us_per_frame={:.1}",
                best * 1e6 / 150.0,
                best * 1e6 / 10.0
            );
        }
        Ok(())
    }
}
