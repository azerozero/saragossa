# Qwen4-35B Flash-Next: exact NA GEMM by default in the row prefill

With FAST off, the Flash-Next trunk runs `prefill_with_rows` in the
row-exact matmul scope. Before #448 every quantized projection there went
through the one-row QMV kernels, so a chunk gave the bits of the
token-by-token replay. The exact-weight
NA GEMM variant `b` (#448: integer codes through the MMA, two f16 activation
pieces with a power-of-two row prescale, affine factor per group in f32) is now
the default inside that scope, from 32 rows and when the NA library is
available (`metal_tensor`).

FAST now starts at 2048 rows and uses compact BM32 MoE on eligible chunks.
With FAST off, the default is 1024 rows. The historical NA measurements
below predate FAST. See [Flash-Next controls](../acceleration-defaults.md#flash-next-controls)
for current defaults and the 1024-row campaign control.

## Switches

| `SARAGOSSA_RUST_NA_EXACT` | row prefill | other paths |
|---|---|---|
| unset | `b` | off |
| `off` or `0` | Off. Replay bits require FAST, cooperative MoE and dense Steel off too. | off |
| `b` or `1`, `a`, `c` | that variant | that variant |

`SARAGOSSA_RUST_NA_EXACT=off` disables exact NA. Dense Steel defaults on
and `SARAGOSSA_QWEN4_QSA_DENSE_STEEL=0` disables it. Use `--profile exact`
without overrides for reference arithmetic. The replay identity test
(`qwen4_prefill_rows_match_replay`) disables FAST, dense Steel and exact NA.

## Shared Metal operations in row prefill

Flash-Next resolves these switches once per process. Both default to off,
independently of the [Olala operations](olala-ops.md). The common arena still
has its own compilation setting.

| Switch | Flash-Next scope |
|---|---|
| `SARAGOSSA_QWEN4_OPS_LINEAR=1` | Plan HC down, injection and up, QSA and DeltaNet projections, and batched FAST PLE products. Keep each site's conversion, offsets and fallback. The final HC mixer stays on its original path. |
| `SARAGOSSA_QWEN4_OPS_SCAN=1` | Check and bind the f32 DeltaNet sequence. The existing policy still chooses the pipelined or reference kernel. |

Only trunk batches of at least two rows qualify, including the trunk part
of MTP prefill and DFlash tap collection. Single-row decode, MTP history
writes and speculative verification retain their own paths. Verification
owns its state captures and rollback journal. The opt-in plans reject short
views, aliased scan state or output, and unsupported scan geometry before
dispatch. The resident loader requires the L2/sigmoid variant.

### Reproduce the identity checks

On one Metal host, run the synthetic comparison from the candidate checkout.
Use a fresh directory for the logs. The script compares the same mini fixture
at the frozen revision and the candidate, with FAST off and on, both Metal
math modes, and both settings of the Olala switches.

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/before" 68f9abdcdd0d0e7bbd4104f8c657421e73d1fa45
bash scripts/check_flash_next_ops.sh "$tmp/before" "$tmp/logs"
```

For the real checks, use an Apple GPU that supports the grouped path and a
full 40-layer oQ4e checkpoint with MTP. Start with a clean environment and
set `SARAGOSSA_QWEN4EXP_DIR` to that directory. Run each tuple in a fresh
process. Keep HC up and mix separate in both arms. The linear plan reads
the intermediate HC up tensor. Pin packed DeltaNet u8 GEMM off as well
because the frozen witness includes dispatch paths.

```sh
export SARAGOSSA_REQUIRE_METAL=1 SARAGOSSA_REQUIRE_REAL_MODELS=1
export SARAGOSSA_RUST_GPU_TIMESTAMPS=0
export SARAGOSSA_QWEN4_HC_UP_MIX=0
export SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM=0
export OPS6_PROFILE=F OPS6_MASK=111111 SARAGOSSA_RUST_METAL_FAST_MATH=0
export OPS6_ROUTE=both SARAGOSSA_QWEN4_OPS_LINEAR=1 SARAGOSSA_QWEN4_OPS_SCAN=1
op=decode_resident::flash_next::tests::ops
cargo test --locked --release --lib --features metal,devtools -- \
  --ignored --exact "${op}::flash_next_ops_shadow_real" --test-threads=1 --nocapture
```

Repeat with math `1` and with `OPS6_PROFILE=exact OPS6_MASK=000000` for both
math modes. The mask asserts the resolved settings in order of one-pass QSA,
DeltaNet pipeline, segmented MoE, indexed AR, shared u8 and HC boundary.
`OPS6_ROUTE` asserts the expected selection. Use `unset` with both switches
absent, `zero` with both set to 0, `linear` or `scan` with only that switch
set to 1, and `both` as above. The real shadow test takes the three enabled
arms. It checks per-layer visits and dispatches, taps, verification encoders,
every acceptance length and continuations. For `both`, also run
`${op}::composition::flash_next_ops_composition_real` with
`SARAGOSSA_QWEN4_DFLASH_DIR` pointing to the resident DFlash2 checkpoint.
This checks long routed IDs and scores, matched FAST AR and MTP partitions,
and resident DFlash continuation with tap readback disabled.

The real `${op}::flash_next_prefill_witness_real` comparison requires all 18
lines to agree within each tuple. At eight rows the grouped MoE scheduler
uses an atomic increment to place slots within each expert. The scatter
restores original slot order. After readback the test validates each slot
against its expert, checks coverage and padding, then sorts only the live
slot numbers within each expert. All numerical words and dispatches remain
bit-exact. For the historical real run, the campaign script attaches that
same validation to the test trace reader in a disposable archive, checks
the frozen witness file's blob ID and records the reader checksums. The
synthetic CI comparison uses the unmodified checkout.

To diagnose the eight-row case, keep F, mask 111111 and math 0 from the
example, then run two independent sessions in one test.

```sh
unset SARAGOSSA_QWEN4_OPS_LINEAR SARAGOSSA_QWEN4_OPS_SCAN
export OPS6_ROUTE=unset
cargo test --locked --release --lib --features metal,devtools -- \
  --ignored --exact "${op}::det8::flash_next_det8" --test-threads=1 --nocapture
```

Each pass prints the raw and validated trunk hashes and 15 tensor hashes per
layer. A change in the raw permutation alone is allowed. A failed slot check,
a missing dispatch or a single changed numerical bit blocks activation.

## Numerical gate: K2

The exact NA default was originally judged by the frozen K2 criterion of the
campaign (closeness to the accepted baselines, four prompts, 128 teacher-forced
rows each, f32 logits over the 248,320-token vocabulary). A configuration
passed only if, on every prompt:

- `KL(mlxf32-b || X) <= max(KL(mlxf32-b || mlx-b), KL(mlxf32-b || metal))`;
- `agree(X, mlxf32-b) >= min(agree(mlx-b, mlxf32-b), agree(metal, mlxf32-b))`;
- `KL(metal || X) <= floor`, `floor = min(KL(mlxf32-b || metal), KL(mlxf32-b || mlxf32-i))`.

`mlxf32-b` is MLX in f32 on the whole sequence, `mlxf32-i` the same token by
token, `mlx-b` mlx-vlm in bf16 and `metal` the bit-exact saragossa replay.

Run on main 16a06644, rows 256, `SARAGOSSA_RUST_NA_EXACT=b`, Apple M5 Max
(11 Dec 2026). Control: rows 16 with the flag off gives the `metal` bytes on
the four prompts.

| prompt | KL(f32b‖X) | bound | agree X | bound | KL(metal‖X) | floor | max \|X − metal\| |
|---|---|---|---|---|---|---|---|
| court | 0.0038396 | 0.0578207 | 127 | 120 | 0 | 0.0038396 | 0 |
| moyen | 0.0199322371 | 0.0199322375 | 118 | 118 | 1.8e-12 | 0.0199322 | 3.7e-5 |
| code | 0.0058145 | 0.0303695 | 126 | 121 | 2.8e-12 | 0.0048770 | 4.3e-5 |
| long | 0.0035759 | 0.0152938 | 125 | 125 | 1.0e-4 | 0.0036529 | 2.2 |

All three inequalities hold on the four prompts. Greedy agreement with
`metal` is 128/128 on each. On `court` the prefill has fewer than 32 ids, the minimum
of the exact NA, so `X` is `metal`.

## Cost

Per-brick GPU profile of the 4k and 32k prefill with
`SARAGOSSA_QWEN4_PREFILL_ROWS=256` (`profile_qwen4_row_prefill`, same stack;
before the default chunk became 1024, these numbers needed that setting):

| | 4k off | 4k b | 32k off | 32k b |
|---|---|---|---|---|
| GPU ms/token | 2.063 | 1.512 | 2.415 | 1.574 |
| wall (s) | 8.51 | 6.27 | 79.50 | 52.03 |

DeltaNet drops from 0.648 to 0.292 ms/token and the hyper-connections from
0.381 to 0.235 at 4k; the routed MoE gather is not affected.

## Chunk size

Pre-registered comparison of 512, 1024 and 2048 rows against 256, on main
f79d0637 with b by default (11-12 Dec 2026, M5 Max).

- Identity with the NA and dense Steel off (`qwen4_prefill_rows_match_replay`,
  256 to 2048 rows, `long` and `code` prompts): 0 differing state words, logits diff 0.
- K2 with b: the teacher-forced logits of the four prompts are byte-equal at
  256, 512, 1024 and 2048 rows, so the K2 table above holds at each size.
  On `moyen`, `code` and `long` every chunk has at least 32 rows; `court`
  stays under 32 and takes the row kernels at every size. In general a tail chunk under 32
  rows takes the row kernels, so b is not bit-identical across chunk sizes.
- Screening, one ABBA block each (prefill speed against 256 at 4096 / 32768
  tokens): 512 1.044 / 1.056, 1024 1.050 / 1.060, 2048 1.028 / 1.060.
- Paired bench, 1024 against 256 (frozen ABBA protocol, 6 blocks at 4096 and
  4 at 32768, fresh runs):

| | 4096 | 32768 |
|---|---|---|
| prefill s, 256 rows | 6.346 | 51.738 |
| prefill s, 1024 rows | 6.053 | 48.758 |
| speed (median of blocks) | 1.049 | 1.060 |
| block range | 1.046-1.086 | 1.059-1.071 |
| peak footprint, 256 → 1024 rows (GB) | 23.58 → 24.27 | 24.80 → 25.52 |
| generated ids | identical | identical |

Against the previous default (16 rows, no exact NA), one paired bench at 4096
tokens (6 blocks): prefill 10.594 → 6.062 s, 1.75x (block range 1.742-1.759),
peak footprint 23.34 → 24.27 GB, generated ids identical.

Decode is unchanged within noise (0.9997 and 0.995). The prefill checks its
row buffers and the executor's row scratch against the process memory guard
first; if they do not fit, the chunk halves down to 16 rows, then the prefill
fails with a memory guard error. The row buffers grow
with the chunk; the QSA block scores are `rows × capacity / 4` f32, about
268 MB at 1024 rows for a 256k context.

## Cooperative prefill and the grouped bf16 MoE fallback

Cooperative MoE follows FAST unless `SARAGOSSA_QWEN4_PREFILL_COOP` overrides
it. Set the switch to `0` to disable both compact and grouped kernels.
With compact routing disabled or ineligible, the grouped bf16 NAX kernels
sort rows by expert and dequantize u4 weights to bf16 per tile. The shared
expert keeps its usual matmul. Without MPP the row gather stays in use.
The measurements below cover grouped MoE alone.

K2 at 1024 rows with the flag on (main d3e18108 + flag, M5 Max, 12 Dec 2026).
Bounds as in the K2 table above:

| prompt | KL(f32b‖X) | bound | agree X | bound | KL(metal‖X) | floor | K2 |
|---|---|---|---|---|---|---|---|
| court | 0.004417 | 0.057821 | 125 | 120 | 0.006021 | 0.003840 | fail |
| moyen | 0.019406 | 0.019932 | 118 | 118 | 0.016430 | 0.019932 | pass |
| code | 0.009694 | 0.030370 | 125 | 121 | 0.010617 | 0.004877 | fail |
| long | 0.004094 | 0.015294 | 126 | 125 | 0.004615 | 0.003653 | fail |

The mode stays within the accepted baselines on distance to the f32 target
and on argmax agreement on all four prompts. It fails the closeness check to
the exact path (`KL(metal‖X) <= floor`) on `court`, `code` and `long`. At 256
rows on an earlier stack (bcb76e89) it also failed `moyen` on
`KL(f32b‖X)` (0.02062 > 0.01993).

Speed: paired bench with the flag on (A) against off (B), same binary, 1024
rows, 3 ABBA blocks per size:

| | 4096 | 32768 |
|---|---|---|
| prefill s, exact (off) | 6.056 | 48.975 |
| prefill s, coop (on) | 4.285 | 32.929 |
| speed (median of blocks) | 1.41x | 1.50x |
| block range | 1.412-1.412 | 1.490-1.502 |
| peak footprint (GB) | 24.25 → 24.26 | 25.42 → 25.42 |

The 128 greedy ids after the prompt were identical with the flag on and off,
at both sizes.

For prefill chunks of at least two rows FAST uses ordinary matmul
selection for the DeltaNet input and output projections and the QSA q/gate,
k, v, indexer qk and output projections. When FAST first became the default
on card 46, its KL to the f32 reference on a fresh held-out set was 0.51
times that of MLX bf16 (one-sided 95% bound 0.56, exact path 0.47), with
no degenerate greedy continuation.

### Compact routing

FAST cooperative prefill defaults to compact BM32 routing on the Qwen4 35B
u4/gs64 shape with 256 experts, top-8, hidden width 2048 and expert width
512. Set `SARAGOSSA_QWEN4_PREFILL_MOE_SEG=0` to restore grouped routing.
Other shapes, chunks below 1024 rows, exact mode, verification and decode
keep their existing kernels. A failed optional compilation also falls back.

The GPU histogram gives each expert a contiguous range in the sorted output.
Gate/up reads the router's bf16 token mirror through a row map and writes
SwiGLU directly. Down writes sorted bf16 rows. The f32 weighted sum reads
those rows in rank order through the inverse map. Extra bf16 rounding in
SwiGLU and down can change logits relative to grouped routing.

| Mean routes per expert in the current chunk | Gate/up BM × BK | Down BM × BK |
|---|---|---|
| Below 36 | 64 × 64 | 64 × 64 |
| 36 to <48 | 64 × 64, tile on x | 64 × 64 |
| 48 to <96 | 96 × 64, tile on x | 64 × 64 |
| 96 to <120 | 128 × 128, tile on x | 64 × 64 |
| 120 and above | 128 × 128, tile on x | 96 × 128, tile on x |

The table describes the `base` schedule. Each tile has 64 columns,
counting both projections for gate/up.
BK64 double-buffers the weights. BK128 uses one tile and two barriers.
At 2048 rows the mean is 64. Use 8192 as the row limit to exercise both
BK128 projections at 4k and 32k. Compare equal limits in both arms of
`qwen4_moe_seg_ttft_abba`. Run `profile_qwen4_row_prefill` separately
with stage profiling enabled to check the dispatch count and per-block time.

Set `SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT` before creating the first
executor. The process caches the schedule. An unset selector uses `bm32`.
An unrecognized environment value retains the previous `base` fallback.
The chosen shader joins the Flash-Next executor's NA source and compile
options. An explicit request that falls back at 1024 rows or more emits
one diagnostic.

| Schedule | Projection tiles | Trade-off | Combine |
|---|---|---|---|
| `base` | Use the table above | Larger tiles amortize weight loads across more rows | Two passes |
| `single` | One BK64 weight bank, same row heights and grid order as `base` | 9 KiB per group, two barriers per K step | Two passes |
| `bm32` | Four simdgroups, each covering 16 × 32, at both projections | Fewer idle rows on short tiles, more weight loads | Routed sum and shared add in one pass |
| `staged` | Share one bf16 input tile across 64 gate and 64 up columns, keep the BM32 down kernel | Eight gate groups per row tile, 22.5 KiB per group | Two passes |

Run `qwen4_moe_seg_matches_grouped` for each schedule before measuring.

#### BM32 shared combine

BM32 computes the shared gate sigmoid once per token. The same dispatch
adds the scaled shared output to the weighted sum of the eight routed
experts. The sum is rounded to f32 before the add, preserving the previous
store boundary under fast math. Skipping the shared expert still runs the
routed sum alone.

On 23 December 2026, Qwen4-35B-A3B oQ4e ran with FAST, cooperative MoE
and a 2048-row cap in both arms. The table gives median time to first
token (TTFT) for a warm engine with no prefix reuse. Speedup is grouped
TTFT divided by fused BM32 TTFT.

| Prompt tokens | Grouped (control) | Fused BM32 | Speedup | Earlier two-pass BM32 vs grouped | `p_block` for fused BM32 |
|---|---|---|---|---|---|
| 4096 | 1.570773 s | 1.483888 s | 1.0586× | 1.043× | 0.00049 |
| 32768 | 13.546148 s | 12.914469 s | 1.0489× | 1.042× | 0.00049 |

The earlier two-pass ratios came from separate runs. Both arms of the
fused comparison produced the same first token at each length. Run
`qwen4_moe_seg_ttft_abba` with profiling off. After warming both arms,
the test alternates ABBA and BAAB. Set `SARAGOSSA_QWEN4_MOE_ABBA_CONFIRM=1`
for 12 blocks and 24 samples per arm. The two-sided permutation test
swaps whole blocks and uses the mean difference. The default three
blocks are a sanity check only.

All ten trial schedules passed the grouped oracle through 8192 rows.
Changing grid order, specializing down alone or fusing only the combine
preserved the previous BM32 bits. Specializing gate/up changed bits both
alone and together with down and combine. The latter reached 1.050× at
32k and was dropped. Only the shared combine was folded into BM32.

With `SARAGOSSA_QWEN4_PREFILL_MOE_SEG=1` and
`SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT=bm32`, run both synthetic tests
with `metal,devtools` on an MPP-capable device.

- `qwen4_moe_seg_matches_grouped` checks the grouped fallback at 1023 rows,
  routing, tile boundaries and a 1153-row tail after 8192 rows. The compact
  path must stay within 1% relative L2 error and 5% of the reference RMS
  for the largest absolute error.
- `qwen4_moe_seg_dump_bits` replays the original BM32 weighted sum and
  sigmoid add on the same buffers and checks every output bit. Both tests
  use zero and u8/gs128 shared weights. Optionally set
  `SARAGOSSA_QWEN4_MOE_SEG_DUMP` to a new file to save the native f32
  outputs in fixture order for comparison across revisions.

Mode 2 also prints `moe_windows` for complete gate/up, down and shared
encoder triples. Their intervals can overlap. Use `union` for the time
covered by at least one of the three. `shared_outside` measures shared
encoder time outside both routed intervals. Neither measure isolates
kernel execution from resource waits. Check `skipped` before comparing.

## Default: dense QSA rows on the Steel kernel

On by default; `SARAGOSSA_QWEN4_QSA_DENSE_STEEL=0` disables it. It is **not
bit-identical** to the token replay because of another f32 summation order,
but it passed the K2 v2 tier-1 criterion against the default at the time.
For changes declared numerically equivalent to the shipped default, K2 v2
tier 1 requires, on each of the four prompts, zero argmax differences from the
default, mean per-row `KL(default || candidate)` below a bound derived from
the default's KL to the f32 target with `eta = 1e-3`, and candidate KL to the
target at most 0.1 % above the default's.
In the batched QSA core, the rows that still see every complete block
(the first ~2051 tokens of a prompt) run the
causal attention through the existing Steel f32 d256 prefill kernel instead
of the row attention of the MTP verify. Only Steel f32 is used, never the
NAX bf16 variant. Out of the Steel scope, the flag falls back to the row
attention. Sparse rows and decode are unchanged. Because only the start of a
prompt is dense, the gain shrinks with prompt length.

Historical K2 results at 1024 rows with the flag on (6e41901d, M5 Max,
12 Dec 2026), before the K2 v2 tier-1 gate. Bounds as in the K2 table above:

| prompt | KL(f32b‖X) | bound | agree X | bound | KL(metal‖X) | floor | K2 |
|---|---|---|---|---|---|---|---|
| court | 0.003840 | 0.057821 | 127 | 120 | 1.2e-12 | 0.003840 | pass |
| moyen | 0.0199322774 | 0.0199322375 | 118 | 118 | 1.9e-12 | 0.019932 | fail |
| code | 0.005814 | 0.030370 | 126 | 121 | 3.3e-12 | 0.004877 | pass |
| long | 0.003576 | 0.015294 | 125 | 125 | 9.95e-5 | 0.003653 | pass |

It failed the original K2 criterion on `moyen` by 4.0e-8 on `KL(f32b‖X)`;
the then-default exact path set that bound itself and passed it with 4e-10
to spare. The default-on decision uses the K2 v2 tier-1 criterion above.

K2 v2 (first preregistered run, e05cf22b with the flag on, 1024 rows): tier 1
on the four prompts, 0 argmax flips against the default, mean KL(D‖X)
1.2e-12 / 1.8e-12 / 2.7e-12 / 5.5e-10 (court / moyen / code / long) against
the bounds 9.6e-10 / 5.0e-9 / 1.5e-9 / 8.9e-10.

Speed: paired bench with the flag on (A) against off (B), same binary
(e05cf22b, after the whole-run flash rows of #467), 1024 rows, 6 ABBA blocks
at 4096 and 4 at 32768:

| | 4096 | 32768 |
|---|---|---|
| prefill s, row attention (off) | 5.535 | 46.231 |
| prefill s, Steel dense (on) | 5.299 | 46.001 |
| speed (median of blocks) | 1.044x | 1.005x |
| block range | 1.044-1.047 | 0.997-1.006 |
| peak footprint (GB) | 24.26 → 24.26 | 25.45 → 25.38 |

The 128 greedy ids after the prompt were identical with the flag on and off,
at both sizes.

## Routed gather in expert order

The routed experts of the row prefill stay on the row-exact u4 gather, which
was 0.514 ms/token at 4096 tokens (36 % of GPU time, rows 1024 with b). From
256 rows per batch, the slots are sorted by expert on the GPU (histogram,
offsets, permutation) and the fused gate/up and the down gather visit them in
that order. Fewer distinct experts are in flight at once, and each output keeps
its slot, lanes and operation order. `SARAGOSSA_RUST_MOE_SLOT_ORDER=0` keeps
the plain slot order.

Bits: the unit test `moe_slot_order_gather_keeps_the_plain_bits` compares
against the plain order. On real weights, the K2 teacher-forced logits of the
four prompts at 1024 rows are byte-equal to the plain order, and the replay
identity test (NA and dense Steel off, 16 and 1024 rows) shows 0 differing words.

Paired bench against the plain order (frozen ABBA protocol, 1024 rows, 6
blocks at 4096, 4 at 32768, M5 Max, 12 Dec 2026):

| | 4096 | 32768 |
|---|---|---|
| prefill s, plain → expert order | 6.067 → 5.885 | 48.81 → 46.67 |
| speed (median of blocks) | 1.032 | 1.046 |
| block range | 1.030-1.033 | 1.039-1.049 |
| peak footprint (GB) | 24.28 → 24.18 | 25.52 → 25.50 |
| generated ids | identical | identical |

At 256 rows it gave 1.028 / 1.040 (11 Dec). Below 256 rows (MTP and DFlash
verify batches) the plain order stays: the sort costs five dispatches by default
with two slots per tile (count initialization, padding initialization, histogram,
offsets, permutation), or four with `SARAGOSSA_RUST_MOE_GATHER_SLOTS=1`, and
small batches gain little reuse from it.
Without the grouping pipelines (no NA library), the plain order stays too.

## Two slots per routed gather threadgroup

The expert-ordered gather now runs two slots of one expert per threadgroup
(S = 2) by default, reading each weight word, scale and bias once for both.
It is bit-identical to the one-slot gather: each slot keeps its lanes and
operation order. S = 4 and 8 spill registers and are excluded.
`SARAGOSSA_RUST_MOE_GATHER_SLOTS=1` restores the one-slot gather in expert
order; only 1 and 2 are accepted, and any invalid value warns once on stderr
and falls back to 2. The unit test above covers both tile widths against the
plain order.

Paired bench against the one-slot gather (main 6b0afd24, frozen ABBA protocol,
1024 rows, 6 blocks at 4096, 4 at 32768, M5 Max, 12 Dec 2026):

| | 4096 | 32768 |
|---|---|---|
| prefill s, one slot → two slots | 5.114 → 4.925 | 44.35 → 42.77 |
| speed (median of blocks) | 1.038 | 1.038 |
| block range | 1.037-1.047 | 1.017-1.042 |
| peak footprint (GB) | 24.26 → 24.24 | 25.50 → 25.46 |
| generated ids | identical | identical |

Gate 2: the replay identity test shows 0 differing words at 16 and 1024 rows,
and the teacher-forced logits of the four prompts at 1024 rows are byte-equal
to the one-slot gather.

## HC Down with four output rows per simdgroup

On by default in the row prefill, the u8 gs64 split-K HC Down uses RB = 4
input rows and OB = 4 output rows per simdgroup. Each weight word column's
activations are loaded once and reused across the four output rows. The lanes,
words, FMA sequence and `simd_sum` per (output row, input row) stay the same as
rows8, so the result is bit-identical. The 4x4 layout measured fastest among
4x2, 2x4, 8x2 and 4x4, with no spilling in any variant.

`SARAGOSSA_QWEN4_HC_DOWN_OB=0` restores the existing rows8 kernel and its
dispatch grid. The unit test `hc_down_output_rows_layouts_keep_the_rows8_bits`
compares every partial sum bit for bit at 37 output rows, 2048 input columns
and 13 input rows, including incomplete tiles in both row dimensions.

Paired bench against rows8 (main 6b0afd24, frozen ABBA protocol, 1024 rows,
6 blocks at 4096, 4 at 32768, M5 Max, 13 Dec 2026):

| | 4096 | 32768 |
|---|---|---|
| prefill s, rows8 → 4x4 | 5.126 → 4.805 | 44.78 → 42.45 |
| speed (median of blocks) | 1.067 | 1.056 |
| block range | 1.065-1.068 | 1.051-1.081 |
| peak footprint (GB) | 24.26 → 24.21 | 25.50 → 25.48 |
| generated ids | identical | identical |

Gate 2: the replay identity test shows 0 differing words at 16 and 1024 rows,
and the teacher-forced logits of the four prompts at 1024 rows are byte-equal
to rows8.
