# QMV u5/u6 and NAX prefill

The aligned u5/u6 kernels compute four outputs per SIMD group, eight per
threadgroup. Each lane reads 32 codes when K is a multiple of 1024, otherwise
16 codes when K is a multiple of 512. The packed words are loaded as
`packed_uint4` or `packed_ushort4` vectors; the packed offset stays aligned to
4 bytes. The activations serve all four outputs and scale/bias are read once
per group of 64, then shared by shuffle.

The aligned path requires N to be a multiple of 8 and K a multiple of 512. The
other gs64 shapes keep the bounded scalar kernel. The affine is applied after
the products, as in the aligned u4: this association changes the f32 roundings.
Comparisons against the generic kernel use the absolute epsilon `1e-3` of the
u4 align64 oracles. The existing CPU bounds are unchanged. Offsets and mono/batch
identity are still tested bit for bit. Under strict greedy verification, the
batched u6 opt-in is dropped: its scalar order does not reproduce the bits of
the new aligned qmv.

`SARAGOSSA_RUST_QMV_U5=0` disables the aligned and tail QMV u5 kernels in
favor of the generic one, as `SARAGOSSA_RUST_QMV_U6=0` does for u6. Both flags
are ON by default and read at first use. The NA prefill keeps its independent
switch `SARAGOSSA_RUST_QMM_NA`.

## Prefill

The owned selector uses `QmmNaDequant` for u5/u6 gs64 from
`SARAGOSSA_RUST_QMM_NA_MIN_BATCH` (32 by default), with K a multiple of 512,
if the NAX pipeline is available and `SARAGOSSA_RUST_QMM_NA` is active.
Strict verification excludes this path. The TTS talker and code_predictor also
exclude it through a thread-local scope, unless opted in with
`SARAGOSSA_TTS_QMM_NA_DEQUANT=1` (default OFF). The LLM keeps its default
selection. The opt-in
`SARAGOSSA_RUST_QMM_U6=1` keeps the priority of the batched u6 qmm.

As with the old u8 path, the weight is dequantized to transposed bf16,
the activations are rounded to bf16 and the GEMM accumulates in f32.
`private_bf16_buffer` uses the scratch cache, indexed by
`(label, len, element, namespace)`: the transposed weight takes `2*N*K`
bytes per distinct size (`N*K`) and namespace, and the activations `2*M*K`
bytes per distinct size (`M*K`). Calls with the same key reuse the allocation
and rewrite its contents; different sizes accumulate.
The `owned_buffers` references are therefore not the only ones holding these
buffers: the end of the command buffer does not free the dense scratch cache.

Entries stay in the cache until `release_scratch_namespace`: on scope exit,
they become purgeable, then the cache is reduced by LRU eviction to
`SARAGOSSA_RUST_SCRATCH_CAP_GB` (4 GiB by default).
Entries that are not evicted can stay in the cache after this exit. This
shared mechanism already applies to u5/u6 as to u8; the cap is not a bound on
the peak during encoding. Without a scope exit, the cache stays held until the
executor is destroyed.
The `lm_head` 248320×5120 thus needs 2,542,796,800 bytes, about 2.54 GB for
the transposed weight alone, if it takes this owned path with M ≥ 32 at the
default threshold. The resident encoders without scratch and the standalone
Tensor API keep their historical routes, as for u8.

## TTS u6 oracles with real weights

`src/tts/tests/golden.rs` contains five ignored tests against the frozen MLX
fixtures: VoiceDesign logits and audio, ICL inputs, first cb0 code and audio
of the Base clone. They load the HF snapshots
`mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit` and
`mlx-community/Qwen3-TTS-12Hz-1.7B-Base-6bit`. The measurement on real weights
shows a failure of the clone's first cb0 code with `QmmNaDequant` u6,
while all five goldens pass with `SARAGOSSA_RUST_QMM_NA=0`.
The bf16 rounding before GEMM is therefore opt-in for TTS; the vectorized QMVs
stay active and no golden or tolerance is modified.

From the repository root, run the five oracles (no benchmark):

```sh
rtk proxy env -u SARAGOSSA_TTS_QMM_NA_DEQUANT -u RETI_TTS_QMM_NA_DEQUANT \
  SARAGOSSA_REQUIRE_REAL_MODELS=1 SARAGOSSA_REQUIRE_METAL=1 \
  SARAGOSSA_RUST_QMM_NA=1 SARAGOSSA_RUST_QMM_NA_MIN_BATCH=32 \
  SARAGOSSA_RUST_QMM_U6=0 \
  cargo test --lib --features metal tts::tests::golden::golden_ \
  -- --ignored --nocapture --test-threads=1
```

To reproduce the drift with NA, add `SARAGOSSA_TTS_QMM_NA_DEQUANT=1`
before `cargo`. Resolution uses the configured HF cache;
`SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR` and `SARAGOSSA_QWEN3_TTS_BASE_DIR`
let you name a snapshot explicitly. The mode
`SARAGOSSA_REQUIRE_REAL_MODELS=1` makes missing preconditions fail
instead of silently skipping the tests. No dedicated CustomVoice talker golden
is present. These tests do not check the NAX dispatch: a pass without an
available NAX pipeline only qualifies the fallback.
Add `SARAGOSSA_RUST_TRACE_DISPATCH_PATH=1` to check in the output
the `dequant_u6_to_bf16_t_gs64` and `gemm_nax` dispatches of the opt-in prefill.

## Short probe of 14 November 2026

Apple M5 Max, `qmv_aligned_bandwidth_probe`, M=1, synthetic weights, no model.
Two warmups then seven A/B scalar/aligned measurements, alternating order, 32
dispatches per command buffer. `commit`/`wait` time included; throughput
computed on the packed bytes only, excluding scales/biases. Total duration:
7.92 s. This local check is not a sustained-throughput qualification nor an
inference benchmark.

| Bits | N × K | Scalar, GB/s | Aligned, GB/s | Aligned median, ms | Aligned p95, ms |
|---|---|---:|---:|---:|---:|
| 5 | 5120 × 17408 | 109 | 426 | 0.131 | 0.136 |
| 5 | 17408 × 5120 | 141 | 433 | 0.129 | 0.133 |
| 5 | 248320 × 5120 | 153 | 458 | 1.735 | 1.802 |
| 6 | 5120 × 17408 | 123 | 425 | 0.157 | 0.163 |
| 6 | 17408 × 5120 | 157 | 442 | 0.151 | 0.158 |
| 6 | 248320 × 5120 | 155 | 418 | 2.283 | 2.335 |

The 400 GB/s threshold is reached on these six local medians. Replay on an
idle GPU to confirm the margin and compare against the initial profile with
the same protocol:

```sh
cargo test --lib qmv_aligned_bandwidth_probe -- --ignored --nocapture --test-threads=1
cargo test --lib affine_qmv_u -- --include-ignored --test-threads=1
cargo test --lib u56 -- --ignored --test-threads=1
cargo test --lib affine_offsets_fast_kernels_bit_exact -- --ignored --test-threads=1
cargo test --lib affine_qmm_u6_matches_qmv_bitwise_and_routes -- --ignored --test-threads=1
```

For the prefill, measure M=32 and M=524 on the three shapes: total time of the
dequantization, activation conversion and GEMM, memory peak, then real prefill
latency. Compare the default u6 with `SARAGOSSA_RUST_QMM_U6=1`; no winner
between these two paths is established by the M=1 probe. The prefill oracles
cover odd N, M=32/33/524, bf16 rounding and offsets, without loading the large
matrices of a model.
