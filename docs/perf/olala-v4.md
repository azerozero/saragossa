# Olala Xp defaults and v4 replay

## Serving decision

On 2026-12-21 the maintainer enabled `moe_decode` and `mamba_decode` in
Xp for unpacked bf16 checkpoints in `run` and `serve`. The fixed-order MoE
reduction (#542) gave four bit-identical replays per prompt. Its different
sum order can change logits and generated tokens.

The MoE-only run of `olala_session_moe_decode_determinism_kl_real`
(#542, `A-detkl.log`, 1024-row chunks) measured mean KL(unfused Xp ‖
fused MoE) of **2.153e-8** after 512 prompt tokens and **7.215e-7**
after 4096. Each mean covers 16 forced decode tokens, excluding prefill.
The largest single-token KL was 8.426e-6. The Mamba-3 mixer (#543)
separately matched the unfused path bit for bit. The
[current determinism test](#single-token-moe-decode) enables both fusions.

The original Xp became the bf16 default on 2026-12-19. The following
sealed v4 results cover that unfused arm. The primary analysis
confirmed non-inferiority. Mean excess KL for X over E was **−4 × 10⁻⁶**
against a margin of **1 × 10⁻³** (rounded), with **z = 3.2**.

The per-prompt 2× guards failed in both directions. Each column counts
prompts exceeding that guard. A prompt can fail both.

| Direction | Mean KL | p99 KL |
|---|---:|---:|
| X against E | 7 | 3 |
| E against X | 5 | 1 |

Under the null, the estimated probability of at least one guard failure
was about 99.99%. Diagnostics identified no faulty lever. The guard
failures stand and the full v4 criteria remain unmet. V5 was not run.
It would have required an estimated 8.6 GPU days. Long-chat coverage
was 19/44.

## Select the kernel path

With the Olala flags unset, unpacked bf16 sessions use the levers in `xp` below.
Set `model` to the Olala checkpoint directory before running the example.
Projection GEMM, grouped expert GEMM and tiled attention use `precise`.
The legacy `reductions` bundle remains off.

If the default tiled scan cannot initialize, prefill uses the E scan.
If default tiled attention cannot initialize, prefill uses the same online
attention as decode. If a default decode kernel cannot initialize, only
that part of decode falls back to its staged kernels. The engine warns
once per affected lever. Requesting that lever explicitly by list or
switch makes the error fatal. Both fusions require SIMD width 32 and
support for 256 threads per threadgroup in every pipeline.

The profile report previews `moe_decode` and `mamba_decode` in
`acceleration.olala_fast` before device and layer checks. Checkpoint
quantization is unknown at this point. A converted u4/u8 checkpoint
uses the packed defaults even when `SARAGOSSA_OLALA_QUANT` is unset.
The row shows both bf16 and packed selections when they differ, or the
requested packed selection for load-time quantization (`4` or `8`).
Only session setup warns about unrecognized levers.

```sh
v4_x=weights,reorg,linear,attention,geodesic,router,experts,scan,grouped_experts,attention_tiled
xp="$v4_x,moe_decode,mamba_decode"
# Keep the other fusion and the default prefill fallbacks.
SARAGOSSA_OLALA_FAST=-moe_decode saragossa run "$model"
SARAGOSSA_OLALA_FAST=-mamba_decode saragossa run "$model"
# Restore the previous bf16 default.
SARAGOSSA_OLALA_FAST=-moe_decode,-mamba_decode saragossa run "$model"
# Request the same levers explicitly, with strict tiled kernels.
SARAGOSSA_OLALA_FAST="$v4_x" saragossa run "$model"
```

- For the exact kernel oracle, use `--profile exact` on `run` or `serve`,
  or set `SARAGOSSA_OLALA_EXACT=1`. The preset sets
  `acceleration.olala_exact=true`. For that key, `--set` wins over the
  environment, which wins over the preset. When true it overrides the
  list and all individual switches. The upstream cache rounding policy
  and checkpoint quantization are separate from this kernel choice.
- A list containing only `-moe_decode`, `-mamba_decode` or both removes
  those fusions from the checkpoint default. The other levers and their
  fallback policy stay intact. Only these two entries accept a minus
  prefix. Other minus entries trigger a warning.
- A positive `SARAGOSSA_OLALA_FAST` list **replaces** the entire list.
  Omitted fusions stay off. In a mixed list a minus entry disables its
  fusion regardless of order. For example, `moe_decode,-moe_decode`
  leaves no levers enabled before individual switches apply.
  An empty list (`SARAGOSSA_OLALA_FAST=`) resolves to `OlalaFast::EXACT`
  when the individual switches are unset. Individual switches can still
  add levers to that empty list. Unsetting the list restores the checkpoint
  defaults.
  `SARAGOSSA_OLALA_FAST=weights,reorg` selects E.
  Packed u4/u8 checkpoints retain E by default because their expert
  kernels require exact-order reductions.
- Individual `SARAGOSSA_OLALA_FAST_*` switches add to the selected list.
  `ATTENTION`, `GEODESIC`, `ROUTER`, `EXPERTS` and `SCAN` are booleans.
  `LINEAR`, `GROUPED_EXPERTS` and `ATTENTION_TILED` accept `fast` or
  `precise` and override precision. A true switch selects `precise`.
  On packed u4/u8 checkpoints, `linear` always selects the `fast` path
  because split projections require bf16 weights.
  False or empty switches leave the list unchanged. To remove another lever,
  set the full list without it and unset its switch. Restart the process
  after changing these settings.

## Prefill chunk size

`run` and `serve` process up to **1024 tokens** per Olala prefill command
buffer by default. Set `SARAGOSSA_OLALA_PREFILL_CHUNK=256` to restore the
previous size or use `1` for token-by-token replay. The runtime clamps
numeric overrides to 1–1024. The embedding IDs and the query log positions
each need four bytes per token in separate 4 KiB Metal inline bindings.

On Olala-v1.0-mini-7A1B with bf16 Xp, moving from 256 to 1024 rows adds
about 323 MiB of buffer capacity per session, including 31.5 MiB for the
seven KV rings. The mixers reuse projection and query scratch across
layers. Tiled attention reads the rings directly. It does not allocate
a full score matrix. The memory guard already budgets 1024 rows even
when a smaller chunk is requested.

### Check the 1024-row default

The bit-exact test compares logits and session state after 1025 and 2049
prompt tokens, each followed by two decode calls. Exact keeps the native
window. E uses a test-only 1024-token lookback so token 2049 wraps the
2048-row KV ring. Both arms split ordered attention across multiple
passes. E also compares 256-row Direct and 1024-row GroupedSeq expert
products against token-by-token replay.

The Xp smoke measures mean KL(exact‖Xp) separately for each prompt, using
the same chunk size for exact and Xp. Each mean includes the last prefill
row and eight forced decode calls. Both Xp replays must use the expected
number of precise linear and grouped expert products. The target is
**mean KL ≤ 1e-3**. The isolated precise linear and grouped expert smokes
already reached 1.2e-3 and 5.7e-3 at 256 rows. Above the target, the
1024-row mean must be at most 1.10 times the 256-row Xp mean.

Export `SARAGOSSA_OLALA_DIR` (bf16 checkpoint) and `SARAGOSSA_OLALA_GREEDY`
(the four-prompt `greedy.json`). Run from the checkout root on a NAX Mac
with the other Olala overrides unset. The smoke now runs fused Xp by
default. Its fingerprints will be remeasured on the next GPU run.

```sh
session=decode_resident::olala::session_tests
rtk proxy python3 -I -B tools/gpulock.py run --owner olala-chunk --prio 25 -- \
  nice -n 10 env CARGO_BUILD_JOBS=2 SARAGOSSA_OLALA_QUANT=0 \
  SARAGOSSA_OLALA_PREFILL_CHUNK=1024 \
  cargo test --locked --release --all-features --lib -- \
  --ignored --exact --nocapture --test-threads=1 \
  "${session}::olala_session_chunked_prefill_1024_matches_token_by_token_real" \
  "${session}::olala_session_xp_chunk_smoke_real"
```

To reproduce the **unfused** Xp figures below, select the registered v4 X
list explicitly. The smoke checks the decode dispatch counts for both arms.

```sh
v4_x=weights,reorg,linear,attention,geodesic,router,experts,scan,grouped_experts,attention_tiled
rtk proxy python3 -I -B tools/gpulock.py run --owner olala-chunk --prio 25 -- \
  nice -n 10 env CARGO_BUILD_JOBS=2 SARAGOSSA_OLALA_QUANT=0 \
  SARAGOSSA_OLALA_FAST="$v4_x" SARAGOSSA_OLALA_PREFILL_CHUNK=1024 \
  cargo test --locked --release --all-features --lib -- \
  --ignored --exact --nocapture --test-threads=1 \
  decode_resident::olala::session_tests::olala_session_xp_chunk_smoke_real
```

On an M5 (bf16 checkpoint, 2a578a79), unfused Xp repeated at each
chunk size and gave identical bits at 256 and 1024 rows for both prompts.

| Prompt tokens | Chunk rows | Mean KL(exact‖Xp) | Logits/state | Routes |
|---:|---:|---:|---|---|
| 600 | 256 | 5.085e-6 | `8d7f532761d3974c` | `b7ae6826250c619a` |
| 600 | 1024 | 5.085e-6 | `8d7f532761d3974c` | `b7ae6826250c619a` |
| 1025 | 256 | 2.053e-7 | `875e2d1a3a7853bf` | `e2611250d2b01c36` |
| 1025 | 1024 | 2.053e-7 | `875e2d1a3a7853bf` | `e2611250d2b01c36` |

Prefill at 4096 context with `olala_session_decode_throughput_real`, two
crossed passes per size: 128 rows 1985 tok/s, 256 rows 2746 tok/s, 512 rows
3392 tok/s, 1024 rows 3710 tok/s. Decode stays at about 92 tok/s.

## Replay files

One invocation per case, as in the Qwen4 teacher-forcing harness. Export
`seq.ids` as decimal IDs separated by commas. Hash the canonical ASCII
comma-join without whitespace or newline (SHA-256, lowercase hex).
For P prompt tokens and R scored positions, feed the prompt followed by
R−1 forced tokens. Row i predicts the next token after P+i inputs.

Use headerless little-endian finite float32 logits in C order [R, vocab],
without softmax or truncation. T writes `torch-tf-logits.f32`, Metal
writes `metal-tf-logits.f32` and CPU writes `cpu-tf-logits.f32`, each
with a JSON sidecar named by appending `.json`. Required keys are
`ids_sha256`, `ids_len`, `rows`, `vocab`, `sha256` (raw logits),
`compute_dtype` (`f32`) and `source`. For T set `source` to `pytorch`,
`revision` to `94836be2ae9bfd5c7c7e7f68f481c9f14f2ee6ea`, `tf32` to
false and `prefill_tokens` to P. Require P ≥ 2 and P+R−1 ≤ 32,768.
Start with an empty cache and consume the entire prompt in one forward.
Save the returned cache for the R−1 single-token calls, even past EOS.

## PyTorch prefill

The manifest field `prefill` is the plain eager cutoff, fixed at 4,096.
The protocol, calibration plan and long PyTorch sidecars also pin
`torch_prefill` to
`{"mode":"full","plain_through":4096,"query_block":512,"decode":1}`.
Short prompts retain the original eager code and sidecar fields. The
compatibility check for two retired prefill schedules covers only short
pilots with unchanged unrelated scripts. It cannot carry an earlier
downstream protocol into a new pilot.

Above 4,096 tokens, the exporter replaces only the pinned module's
`eager_attention_forward` during prefill. The V mixer still projects and
shifts K/V, scales queries by position, updates the cache once and casts
Q/K/V to bf16 even for f32 T. Each block uses 512 absolute query rows and
all keys. The window covers the entire context, so mask j > i before the
f32 softmax. Keep the upstream scale, tanh softcap, f32 value product and
output cast. Overlap the last block and copy only new rows to avoid a
one-row product at 31,745. This keeps the softmax reduction width fixed.
The arithmetic cost remains quadratic.

At 32,768 tokens a 48-head f32 score tensor takes 3 GiB per block
(192 GiB unblocked), with up to three live during softcap. The boolean
mask takes 16 MiB and expanded K/V take 1.5 GiB together. These figures
exclude weights, cache and other activations. The pinned M/V stack has
no indexer and builds no other prompt-wide square mask. The PyTorch
Mamba-3 scan already bounds its pairwise tensors to 64 × 64 positions.
Its expanded Q and K are linear in length, 3 GiB each at 32k. One prompt
forms one segment. The scan exports the final angle, SSM, rotated K and
raw V. A cached one-token call reads and replaces all four. A second
multi-token call would start that scan from zero.

### Why the cached tail was retired

The 256-token hybrid stepped every Mamba mixer once per token. The code
uses absolute positions, shifts the raw previous K/V across calls and
offsets causal rows by the cached key count. No reset or mask offset error
was apparent. Batching changed the shapes of dense, router and per-expert
products and the width of attention reductions. Small rounding changes
can cross bf16 rounding boundaries or change the top-six experts. The
observed KL reached 4.87e−4 and the largest logit difference reached
0.344 at 4,608 tokens. The aggregate measurements cannot identify the
first diverging layer. A full scan also groups Mamba reductions and
accumulates rotary angles differently from repeated decode steps.

Use the development probe in [CALIBRATION.md](../../scripts/olala_v4/CALIBRATION.md)
to isolate attention blocking from the change in call boundaries.

On four CPU threads, a synthetic attention check used bf16 Q/K/V with
48 query heads, 12 KV heads and width 128. At 6,144 tokens all output
bits matched the pinned eager function (2.84 s blocked, 3.92 s eager).
At 32,768 tokens a fresh process ran one blocked attention call in 74.13 s
with peak RSS of 12.74 GiB. These measurements cover random tensors in a
single attention call. Full-model KL, time and memory require the probe.

## Replay and qualification

Set `SARAGOSSA_OLALA_DIR` to the checkpoint, `SARAGOSSA_OLALA_DIAG_IDS`
to seq.ids, `SARAGOSSA_OLALA_DIAG_ROWS` to R and `SARAGOSSA_OLALA_DIAG_OUT`
to a fresh output directory for each case and arm.

Run the ignored CPU test `olala_v4_qualify_t` with T and its sidecar next
to `seq.ids`. It matches T's call boundaries with f32 Mamba k/x and reduces
angles only after prefill. `olala_v4_qualify_chunks` also compares 256-row
chunks to a different partition of the same call, checking every expert set,
biased top-k margin and final residual. Use 255, 256 and 257-token prompts.
The CPU sidecar reports KL(T || CPU), top IDs, T margin and CPU routes per
scored row. `min_route` covers inputs since the preceding scored row.
The existing N2 checks require KL < 1e-4, relative L2 error < 0.05 and
identical top IDs at every row. Inspect `failed_rows` even if a dump exists.
These checks do not calibrate the paired v4 judge.

The ignored test `olala_v4_teacher_forced_logits` takes the whole prompt
in one session call. Its sidecar adds `source` ("saragossa"), `fast`
(comma-separated `SARAGOSSA_OLALA_FAST`), `resolved`, `chunk` (1024 when unset),
`state_mode` ("upstream"), `quant` (0) and `dispatches`. The replay rejects
out-of-range overrides. The registered v4 scripts explicitly set 256.

## Registered arms

For the migration switches and the same-device PR checks, see the
[Olala operations migration](olala-ops.md).

All splits use upstream state, 256-token chunks, unquantized weights and
`reductions` off. E keeps the previous default `weights,reorg`. X is the
pilot's original, unfused Xp and adds
`linear,attention,geodesic,router,experts,scan,grouped_experts,attention_tiled`.
The three precision fields in `resolved` are `null` for E and `"precise"`
for X. The other fields are booleans. The registered E and X lists omit
both fusions, so their manifests omit both fields. The current serving
Xp serializes `"moe_decode": true` and `"mamba_decode": true`. For v4
replay, supply an explicit positive list instead of the opt-out shorthand.

`olala_session_bits_digest_real` keeps the historical chunks of 1 and 256.
The [Xp smoke](#check-the-1024-row-default) always compares 256 and 1024
rows in one process. A different `SARAGOSSA_OLALA_PREFILL_CHUNK` adds a
third replay for fingerprints. Pin each pair by prompt length and chunk
size because Xp can change reduction order.

Both GEMMs in Xp use split bf16 activations. A true switch or a lever
list entry selects that same precision. Explicit `fast` selects a
single plane. At 4096 tokens the two precise GEMMs together reduced
measured prefill throughput from 3030 to 2748 tok/s (about 9%).

`build_v4.py` runs `olala_v4_check_levers --ignored --nocapture` in a fresh
process per arm without opening a device. It checks the resolved precision,
chunk and quantization and records the actual script, replay and server
SHA-256 hashes. Apart from the short-pilot exception above, build a fresh
pilot and rerun E and X after changing any of these files. Earlier
manifests can still be supplied to `--exclude`.
The pilot labels Xp, X1p and X2p are development-only. Sealed manifests
use X for the original Xp configuration. All launches
discard inherited `SARAGOSSA_*` and `RETI_*` flags before setting the arm.

## Exact projection order and fingerprints

With the `weights` lever off, all six dense projections per layer use
`dense_matmul_rhs_t_f32` in prefill and decode unless an explicitly
requested NAX projection succeeds. Exact, `reorg` alone and
`grouped_experts` alone therefore keep the same f32 accumulation order.
The same rule applies when NAX declines a projection or a chunk has one row.
With fast QMV enabled, this replaces `dense_qmv_fast_f32` where K is a
multiple of 512 and N a multiple of 8. On Olala-v1.0-mini-7A1B that changes
173 of 216 dispatches per pass without NAX. Dimensions below are [N, K].

| Projection | Shape | Changed per pass |
|---|---|---:|
| Mamba fused input and mixer output | [7344, 1536], [1536, 3072] | 58 |
| Attention mixer output | [1536, 4608] | 7 |
| MoE down projection | [384, 1536] | 36 |
| Shared expert fc_1 and fc_2 | [1536, 1536] each | 72 |

The attention input [11908, 1536] and MoE up projection [1536, 384]
already use this kernel. The bf16 head, routing and routed expert products
are separate. The f32 reference paths trade row reuse for reproducibility.
E, Xp and the bf16 and packed serving defaults all enable `weights` and
keep their existing selectors.

The blocked kernel starts a new subtotal every 16 products per lane.
Exact and lossless bf16 QMV instead accumulate columns `lane + 32*i` in
order across the whole row, then call `simd_sum` once. This removes a
source of drift when fast math is off. As in the
[CPU comparisons](../../src/decode_resident/olala/tests.rs), the final
SIMD reduction can still round differently from a scalar CPU dot product.

On the reference M5, `olala_session_bits_digest_real` requires one pair
for exact, E, grouped E and weights on the pinned bf16 inputs. Logits and
state hash to `a69ace60dacc1a50`, routes to `f125a04f196fbc4f`. Metal
compiles the shared library at runtime. The macOS build and its Metal
compiler can affect contraction and reassociation. Rust's `DefaultHasher`
can also change with the toolchain.

### Recheck a fingerprint after a toolchain change

1. Record the revision, GPU, `sw_vers`, Xcode and Metal compiler versions
   where available, and `rustc -Vv`. Verify config, greedy fixture and
   checkpoint against `BF16_INPUTS_SHA256` in
   [session_tests.rs](../../src/decode_resident/olala/session_tests.rs).
   Set `SARAGOSSA_OLALA_QUANT=0` and use the original 113-case v3 corpus.
2. Run `olala_projection_routing_golden_real`, `olala_session_reorg_matches_bits_real`,
   `olala_session_bits_digest_real` and `olala_corpus_v3_real` with
   (`SARAGOSSA_RUST_METAL_FAST_MATH`, `SARAGOSSA_RUST_DENSE_QMV_FAST`)
   set to (1, 1), (0, 1) and (0, 0). Start a fresh process for each pair.
   A `OnceLock` caches the QMV selector and built Metal pipelines retain
   their compilation options. The thread-local math override applies to
   new compilations on that thread. Check for zero reorganization gaps
   with both f32 and bf16 weights at chunk sizes 256 and 1.
3. Repeat on the same inputs and compare the same revision on the old
   and new toolchains. Investigate any split by arm, chunk or mode and
   any routing or v3 failure. Only after explaining a reproducible common
   shift, update `BF16_EXACT` and `BF16_ROUTES` together with the recorded
   evidence and rerun the matrix. Keep the bit comparisons and v3 limits.

## Single-token Mamba-3 decode

Xp uses `mamba_decode` for heads with P=64, N=128, rank 4 and 32 angles.
Each head normalizes and rotates B/C, updates its state, applies
the skip and gate, and saves the next factors in one dispatch between
the two projections. Four lanes share each state row and accumulate
the four output dots in column order. Upstream mode rounds only the
outgoing K/X to bf16. The angle stays unreduced during decode.

Multi-token requests keep the existing prefill and cache kernels,
including one-row tails. Other head shapes and the legacy `reductions`
bundle keep their original scan. Exact mode overrides the list.

Run the ignored `olala_mamba_decode_oracle_synthetic` and
`olala_mamba_decode_identity_real` tests before measuring throughput.
The latter toggles only Mamba with fused MoE enabled and checks logits,
states and expert routes after a 1025-token prompt and 16 forced steps.
The `olala_mamba_decode_kl_real` diagnostic measures KL against the staged
mixer over 32 forced steps at 512 and 4096 tokens.
The throughput test checks every requested Mamba dispatch.

## Single-token MoE decode

Xp uses `moe_decode` on eligible unpacked layers. Multi-token prompts
keep their original kernels even when the last chunk contains one token.

On eligible dense layers the first dispatch rotates the mixer residual and
computes the latent projection and compensated gate logits. The second
selects the experts and writes one weighted f32 row per ReLU² slice into
the idle activation buffers. Routed rows follow selection rank and slice
index. Shared rows follow slice index. The third dispatch assigns each
group 32 channels and combines eight strided sums in a fixed binary tree.
The fourth projects back to hidden width and rotates the final residual.
Its integer counter elects the group that applies the rotation. Arrival
order no longer determines any floating-point sum.

The reduction order differs from v4 X. Run the ignored `olala_moe_decode_`
synthetic tests for route, relative L2 and bitwise replay checks. On a
bf16 checkpoint, `olala_session_moe_decode_determinism_kl_real` repeats
each prompt four times, compares logits, state and routes bitwise, and
reports KL(v4 X ‖ Xp) over 16 forced decode tokens at 512 and 4096.
Packed experts and unsupported shapes retain the existing path. The
throughput test checks that every requested layer used the fusion.

### Check the fused default

Run on a NAX Mac with the Olala overrides unset. Export only
`SARAGOSSA_OLALA_DIR` (unpacked bf16) and `SARAGOSSA_OLALA_GREEDY`
(the four-prompt `greedy.json`). The projection golden expects two
standalone projections per layer in fused decode and six in v4 X.
The digest and chunk tests check repeatability at each chunk size.

```sh
rtk proxy python3 -I -B tools/gpulock.py run --owner olala-decode --prio 25 -- \
  nice -n 10 env CARGO_BUILD_JOBS=2 \
  cargo test --locked --release --all-features --lib -- \
  --ignored --nocapture --test-threads=1 \
  olala_moe_decode_ olala_mamba_decode_ olala_projection_routing_golden_real \
  olala_session_moe_decode_determinism_kl_real olala_session_bits_digest_real \
  olala_session_xp_chunk_smoke_real olala_session_fast_matches_exact_ \
  olala_session_greedy_matches_llamacpp_real olala_session_decode_throughput_real \
  olala_session_profile_reconciles_synthetic olala_session_scratch_reuse_synthetic \
  olala_session_exact_matches_cpu_reference_synthetic \
  olala_session_upstream_matches_cpu_reference_synthetic \
  olala_session_generate_reuses_prefix_synthetic \
  olala_session_rejects_before_dispatch_and_resets_after_failure_synthetic
```

## Local NAX checks

Run these synthetic tests from the checkout root on a NAX-capable Mac.
The macOS 15 job exercises the grouping plan and fallback. Both precise
products need a local run. Keep the two linear relative L2 lines (N = 64
and 68) and the grouped relative L2 line with the PR results.

```sh
nax_tests() {
  test "$#" -gt 0 || return 2
  rtk proxy python3 -I -B tools/gpulock.py run --owner quality --prio 25 -- \
    nice -n 10 env CARGO_BUILD_JOBS=2 SARAGOSSA_RUST_GPU_TIMESTAMPS=0 \
    SARAGOSSA_RUST_PREFILL_LINEAR_NAX=1 SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=1 \
    SARAGOSSA_RUST_PREFIX_ALIGN=64 \
    cargo test --locked --release --all-features --lib -- \
    --exact --include-ignored --nocapture --test-threads=1 "$@"
}

nax_tests \
  decode_resident::olala::tests::olala_linear_precision_synthetic \
  decode_resident::olala::moe::tests::olala_grouped_experts_synthetic

nax_tests \
  decode_resident::olala::mamba::scan_tests::olala_mamba_tiled_scan_synthetic \
  decode_resident::olala::session_tests::olala_session_reorg_matches_bits_synthetic \
  metal_backend::tests::attention_online::tiled_attention_ring_window_and_softcap_synthetic
```

Check the shared linear-attention backend separately. The Qwen prefill
oracle must print maximum gaps for both hv32 and hv48. The alignment test
must run without a skip message. MTP verification exercises the sequential
capture, replay and tree paths.

```sh
nax_tests \
  metal_backend::tests::gated_delta_nax_matches_naive_oracle \
  metal_backend::tests::gated_delta_nax_unsupported_shape_or_pipeline_falls_back \
  metal_backend::prefill::tests::prefill_resident_aligned_prefix_matches_cold_nax_linear \
  metal_backend::tests::linear_attn_gated_delta_dk128_tg4_matches_scalar_threadgroups \
  metal_backend::tests::linear_attn_gated_delta_seq_dk128_matches_step_loop \
  metal_backend::tests::linear_attn_gated_delta_seq_capture_dk128_matches_step_loop_states \
  metal_backend::tests::linear_attn_tree_kernels_match_chain_per_path \
  metal_backend::tests::rows_exact_linear_block \
  metal_backend::tests::rows_exact_linear_stages \
  decoder::tests::mtp_fixed_depths_match_ar_synthetic
```

## Development before sealing

Freeze `reasoning_effort="medium"`, greedy temperature zero, seed zero,
non-streaming output and a **1,024-token** completion budget. The manifest
and per-task request digest record the explicit effort. On the wire omit
`chat_template_kwargs` because this version of serve rejects explicit
`medium` and renders medium with an open analysis channel by default.
The server hash and a request-to-template test pin this behaviour.
Disabling reasoning led to repeated answers and self-corrections in the
final channel. Read only the parsed final content and structured calls.
Never parse or save `reasoning_content`.

A fixed developer instruction specifies the non-tool answer format.
Arithmetic and code require the exact decimal string. Extraction requires
the exact eight-character hexadecimal value. Strip outer whitespace only,
require a normal stop and reject any calls. Tools require one `reserve`
call, matching typed arguments, no visible text and a `tool_calls` finish.
Truncation always fails, even for an otherwise exact answer. With the pinned tokenizer, the longest expected
replies in the 200-task pilot took 10, 7, 13 and 58 tokens respectively,
including channel framing, formatted tool XML and end of turn.
The medium arithmetic probe used about 120 completion tokens. A budget of
1,024 allows over eight times that example and leaves room for longer code
traces and tool syntax. This is a proposed allowance, not a measured p99.
Inspect `by_kind` for each arm before sealing. Check correct counts,
finish histograms, length rates and mean, nearest-rank p50/p95/p99 and
maximum of `usage.completion_tokens` (analysis plus answer). A p99 at
the cap is censored. With 50 cases per kind the empirical p99 is the
maximum. Revisit the budget on development data if the tail is censored.
At 90 decode tokens/s, 3,200 tasks × two arms take 2 h 22 min at a mean
of 120 tokens, 5 h 03 min at 256, or 20 h 14 min at the cap. Add server
startup, prefill and request overhead. Use the measured pilot means for
the operational estimate.
Changing request options or the developer instruction preserves exclusions
by the underlying user task.

Use a fresh pilot manifest and downstream directory. Usually export T,
replay E and X, judge with the frozen calibration and run the
[long development run](../../scripts/olala_v4/CALIBRATION.md#long-context-paired-variance).
For the immediately preceding protocol only, `power_v4.py --kl-pilot OLD`
can reuse its short and long KL summaries. It verifies the old protocol
digest, unchanged numerical scripts, identical binaries, prompts, task
identities and answers. It records both pilot digests. Only the new
manifest can supply downstream scores. No shard is relabelled. Retain the
frozen calibration, including its exclusion manifest.

## Sealed sequential protocol

Run `sequential_v4.py` for sealed inference and judging. It calls the
unchanged T exporter with an ordered `--case` list, then runs the upstream
bf16 control, CPU fork control, E and X with that same list. Complete each
tier and seal its cumulative analysis before starting the next. Within a
tier sort by descending prompt length, then case name. No partial look,
row-level look or extra look on restart is allowed.

| Look | New prompt lengths | New prompts | Cumulative prompts at N = 256 |
|---|---|---:|---:|
| 1 | 31,745 (last scored prefix 32,768) | 8 | 8 |
| 2 | 8,192 | 8 | 16 |
| 3 | 4,096 | 16 | 32 |
| 4 | 2,048 and shorter | N − 32 | 256 |

Use one difference per prompt, mean KL(T ‖ X) minus mean KL(T ‖ E).
Each tier is balanced across the eight domain × continuation strata,
so the pooled mean D equals the equal-stratum mean. Use the frozen
planning SD σ of paired differences (maximum of the registered floor
and applicable development estimates). The first look has one observation
per stratum. A within-stratum bootstrap there would have zero variance.
Set M = log(1.001), SE = σ/√n, Z = (M − D)/SE and information time t = n/N.

- **Binding futility** ends the run if D − Φ⁻¹(.95) SE > M at an interim.
  The one-sided lower bound is nominal. Futility spends no efficacy alpha.
- **Efficacy** uses one-sided α = .05 and the
  [Lan–DeMets O’Brien–Fleming spending function](https://keaven.github.io/gsd-tech-manual/spendfn.html)
  A(t) = 2 Φ(−Φ⁻¹(.975)/√t). For each look solve for b such that the
  null probability of a **first** upper crossing there is A(t) − A(t_prev).
  Integrate the surviving canonical normal density with 96-point
  Gauss–Legendre quadrature, correlation √(t_prev/t). Ignore futility
  during efficacy calibration. For extreme tails (incremental marginal
  z ≥ 10) use the conservative marginal cut, disabling a crossing when
  spending underflows. Cross when D + b SE ≤ M. Each report includes
  the index, tier, information, cumulative and incremental spend, z cuts,
  observed bounds and decision.
- The canonical calculation assumes independent Gaussian prompt
  differences, common drift and the planning variance. Alpha control
  is model-based. Length order can change the mean or variance. An early
  efficacy stop describes the observed prefix and never clears the full
  protocol. For qualification, continue with `--complete-gates` and require
  the final adjusted upper bound **and** the original full-mix stratified
  bootstrap upper bound to clear M. Even after an early crossing all
  subsequent futility rules bind. Only look 4 evaluates absolute KL,
  decisive flips and per-prompt mean/p99 guards. Only a passing look 4
  with both controls and the intact report chain unlocks downstream.

Power planning solves for the standardised final drift d giving 80%
probability of surviving all three lower boundaries and passing the
final adjusted z cut under the same Gaussian model. The primary inflation
is [d/(Φ⁻¹(.95) + Φ⁻¹(.80))]². Recompute information times and inflation
at the rounded N until the design fits. This targets the sequential
primary statistic. The additional bootstrap safeguard and other gates can
reduce the probability of overall qualification. Absolute KL and downstream
retain their fixed-look sizing. For σ = .005 and expected D = .0002 the
inflation is about 1.054, giving 255 primary prompts instead of 242 and
256 after balancing, provided the absolute gate fits. At discordance .05
and zero expected loss the downstream design remains 3,200 tasks.

From `scripts/olala_v4`, under the campaign lock, run the following after
freezing the powered corpus `$C`. Keep the output directory outside the
checkout. At N = 256 the five raw logit streams require about 113 GiB.

```sh
python -I -B sequential_v4.py "$C" "$R" "$OUT" --lib "$CPU_BUILD/bin"
python -I -B downstream_v4.py "$C" "$SERVE" "$OUT/downstream" --kl "$OUT/look-4.json"
```

Run downstream only on status 0. Status 1 denotes futility, a failed final
gate or an execution error. Check the last sealed report and stderr.
Status 2 with an efficacy report pauses before the next tier. Repeat the
first command with `--complete-gates` to qualify the full corpus. On
interruption repeat the same command. Completed reports are immutable,
unfinished tiers verify existing shards, and the final judge checks the
earlier prompt hashes and paired means. A standalone `judge_v4.py`
report cannot authorise sealed downstream.

## Dispatch checks

The judge checks all seven counters in `dispatches`, `prefill_dispatches`
and `decode_dispatches`. E and every decode have zero accelerated dispatches.
For each chunk of X prefill the expected counts are

| Counter | 1 row | 2–31 rows | 32–1024 rows |
|---|---:|---:|---:|
| `linear_nax` and `linear_precise`, each | 0 | 0 | 216 |
| `grouped_products` and `grouped_precise`, each | 0 | 72 | 72 |
| `tiled_scan` | 0 | 29 | 29 |
| `tiled_attention_nax` | 0 | 7 | 7 |
| `tiled_attention_steel` | 0 | 0 | 0 |

The registered judge still uses 256-row chunks. The same counts per chunk
apply to the 1024-row serving default. A 4096-token prompt now has four
full chunks, giving 864 dispatches per linear counter, 288 per grouped
counter, 116 scans and 28 NAX attention dispatches.

The sealed prompts fit the 32768-token KV window. Pilot runs can split
the seven attention dispatches between Steel and NAX. `projection_paths`
records kernel and shape selections, including fallbacks.
