# Pairwise screening of MTP optimizations

Model Qwen3.8-27B 4-bit, Apple M5 Max, greedy decoding of 64 tokens.
Production reference at the time of the screening: MTP D1 committed,
`SARAGOSSA_RUST_MTP_FRESH_CACHE=0`. This document publishes the screening.

Since 2026-10-15, the default is PW04 (`adaptive_fresh`, depth 2, p1 fusions
already active): n24 Holm15 confirmation +5.8% on T0 and +17.0% on T1,
non-inferiority at -2% on T2 (n96, median +0.2%). The factorial isolation
(n48, V5 harness) found no gain ≥2% from GPU hidden states, GPU embedding,
overlap or QMV-u4+residual fusion on top of the mode alone; these paths stay in
the code, disabled outside the harness. Back to D1:
`SARAGOSSA_RUST_MTP_MAX_DRAFT=1 SARAGOSSA_RUST_MTP_FRESH_CACHE=0
SARAGOSSA_RUST_MTP_ADAPTIVE_DEPTH=0`.

Since 2026-10-16, the MTP history follows the prompt length: fresh cache up to
`SARAGOSSA_RUST_MTP_FRESH_MAX_PROMPT` tokens (default 128), committed history
beyond, at equal adaptive depth. Paired measurement PW03 against PW04 (n48 per
length, Holm6 at +2%, A/A +0.3%): committed loses -5.5% at 26 tokens, is
neutral at 33 and 556 tokens, and gains +3.3% at 204, +6.7% at 380 and +6.8% at
732 tokens. Mechanism: in fresh mode the MTP head attends only to itself; on a
long prompt the history gives it context back and raises the acceptance at
position 2. `SARAGOSSA_RUST_MTP_FRESH_MAX_PROMPT=0` forces committed everywhere;
`SARAGOSSA_RUST_MTP_FRESH_CACHE=0` still takes priority.

Since 2026-11-21, dense greedy with committed history keeps a fixed depth of 2
(fused D2 cycle) instead of the adaptive one, which stayed at D1 on 70 to 80%
of steps there; the fresh cache, sampled decoding and MoE stay adaptive. On a
bf16 target, the drafts read a u4 gs64 head quantized at load time from the
lm_head (0.64 GB instead of 2.5 GB on the 27B), while verification stays in
bf16 (not applicable in 4-bit, where the lm_head is already quantized). 2×2
ABBA in serve, Qwen3.8-27B, 256 greedy tokens, medians in tok/s, md5 identical
to AR in all arms:

| Model | Prompt | main | D2 fixed | D2 fixed + u4 head |
|---|---:|---:|---:|---:|
| 4-bit | 512 | 51.5 | 53.4 (+3.7%) | n/a |
| 4-bit | 4096 | 49.3 | 51.7 (+4.8%) | n/a |
| 4-bit | 16384 | 43.6 | 45.6 (+4.5%) | n/a |
| BF16 | 512 | 15.8 | 16.6 (+5.1%) | 17.8 (+12.3%) |
| BF16 | 4096 | 16.0 | 16.9 (+5.8%) | 17.7 (+10.5%) |
| BF16 | 16384 | 14.4 | 14.6 (+0.9%) | 15.0 (+4.3%) |

Fixed D3 (generalized fused cycle, measured then removed): +1.8/+5.7/+5.8% in
4-bit, less than 3% above D2; in BF16, −5% below D2; D4 loses everywhere.
Fallbacks: `SARAGOSSA_RUST_MTP_ADAPTIVE_DEPTH=1` and
`SARAGOSSA_RUST_MTP_DRAFT_LM_HEAD_U4=0`.

Norms of the embedded head (2026-11-21): the MTP head of the BF16 shard (`mtp.*`
keys, transformers layout) stores its norms centered on zero. Before the fix,
the mean heuristic missed q_norm, k_norm and the final norm there (means 0.78 to
1.25): BF16 acceptance stayed at 0.97 drafts per turn against 1.37 in 4-bit. A
head embedded in the shards of a trunk whose loader applied the transformers
offset (conv1d `[channels, 1, kernel]`) now receives the same `1 + weight`, as in
`sanitize` of mlx-vlm. Path and provenance travel together
(`CausalDecoder::with_mtp_weights(&assets.mtp)`); a separate sidecar (4-bit,
OptiQ, mixed mount) keeps the heuristic, whatever its prefix. 2×2 ABBA, serve,
fixed D2, u4 head, load < 2; all md5 are identical to AR:

| Prompt | heuristic | 1 + w | accepted drafts |
|---:|---:|---:|---:|
| 512 | 17.8 | 21.1 (+18.5%) | 126 → 148 |
| 4096 | 17.7 | 22.1 (+25.0%) | 130 → 156 |
| 16384 | 15.1 | 19.6 (+29.6%) | 113 → 147 |

mlx-vlm 0.8.0 (block 3, output not identical): 20.0/19.9/18.5. The cost of a
turn was already at the mlx-vlm level (110 to 120 ms against 108 to 118): the
whole gap came from acceptance. Fallback: `SARAGOSSA_RUST_MTP_HF_NORM_OFFSET=0`.

## Protocol

- 19 effective configurations, each on three inputs: T0 (26 tokens),
  T1 (33 tokens) and T2 (732 tokens).
- Each cell compares the D1 control and the candidate over 6 pairs, with
  warm-up and alternating order (3 control first, 3 candidate first).
- Throughput: generated tokens divided by the duration of the decode loop,
  prefill excluded. No instrumentation during these measurements.
- Each generation is compared token by token with an AR oracle from the same
  process. The 756 generations of the screening (342 D1 pairs and 36 AR pairs)
  are exact.
- The real activations of each path were checked separately: 129 active factor
  pairs per input. Nine pairs of the initial plan remain unexercisable, because
  scalar p3 is never reached in MTP: batch fusion is already enforced there.
  They are not counted as passed.
- Harness: T0 in v3; T1 in v3 for PW02/PW04 and v4 elsewhere; T2 in v4. v4 only
  adds the inversion of batch order, without changing the computation. The
  versions are never merged.

## Factors

| Code | Meaning |
|---|---|
| d1, d2 | fixed draft depth 1 or 2 |
| adaptive | adaptive depth |
| fresh | recomputed MTP cache (`FRESH_CACHE=1`) |
| block2 | block of two cycles decided on the GPU |
| ar | autoregressive decoding, no MTP |
| H/E/O | resident hidden states / GPU embedding / streaming overlap |
| p1/p2/p3 | kernel fusions 1, 2 and 3 |

## Results against D1

Medians control → candidate in tokens/s, gap between medians.
† : abnormally slow control in this group; cause not measured, batch kept.

| ID | Mode | H/E/O | p1/p2/p3 | T0 | T1 | T2 |
|---|---|---|---|---|---|---|
| PW00 | d1 (A/A) | 0/0/0 | 1/0/0 | 47.26 → 47.53 (+0.6%) | 47.29 → 47.25 (−0.1%) | 37.46 → 37.69 (+0.6%) |
| PW01 | fresh | 0/0/0 | 1/0/0 | 47.18 → 43.57 (−7.7%) | 47.10 → 44.79 (−4.9%) | 37.71 → 37.22 (−1.3%) |
| PW02 | d2 | 0/0/0 | 1/0/0 | 47.29 → 50.89 (+7.6%) | 47.19 → 55.97 (+18.6%) | 37.40 → 37.00 (−1.1%) |
| PW03 | adaptive | 0/0/0 | 1/0/0 | 47.13 → 46.89 (−0.5%) | 32.03 → 33.75 (+5.4%) † | 35.97 → 37.70 (+4.8%) † |
| PW04 | adaptive_fresh | 0/0/0 | 1/0/0 | 47.12 → 50.01 (+6.1%) | 47.23 → 55.78 (+18.1%) | 37.69 → 37.31 (−1.0%) |
| PW05 | block2 | 0/1/0 | 1/0/0 | 47.02 → 39.52 (−16.0%) | 47.31 → 41.97 (−11.3%) | 36.87 → 34.61 (−6.1%) |
| PW06 | ar | 0/0/0 | 1/0/0 | 35.21 → 27.19 (−22.8%) † | 47.07 → 32.86 (−30.2%) | 37.83 → 32.51 (−14.1%) |
| PW07 | d1 | 1/0/0 | 1/0/0 | 47.15 → 47.11 (−0.1%) | 41.32 → 41.43 (+0.3%) † | 37.63 → 37.63 (±0.0%) |
| PW08 | d1 | 0/1/0 | 1/0/0 | 46.49 → 46.25 (−0.5%) | 42.00 → 42.14 (+0.3%) † | 37.70 → 37.72 (±0.0%) |
| PW09 | d1 | 0/0/1 | 1/0/0 | 47.06 → 47.00 (−0.1%) | 47.33 → 47.31 (±0.0%) | 37.71 → 37.85 (+0.4%) |
| PW10 | d1 | 0/0/0 | 0/0/0 | 46.47 → 46.21 (−0.6%) | 47.28 → 47.36 (+0.2%) | 37.66 → 37.77 (+0.3%) |
| PW11 | d1 | 0/0/0 | 1/1/0 | 47.33 → 47.34 (±0.0%) | 47.29 → 47.31 (±0.0%) | 37.73 → 37.54 (−0.5%) |
| PW18 | ar | 0/0/0 | 0/1/1 | 47.30 → 32.93 (−30.4%) | 47.23 → 32.80 (−30.6%) | 37.65 → 32.24 (−14.4%) |
| EX13 | fresh | 1/1/1 | 0/1/0 | 47.49 → 43.87 (−7.6%) | 47.21 → 45.07 (−4.5%) | 36.86 → 36.92 (+0.2%) |
| EX14 | d2 | 1/1/1 | 0/1/0 | 47.37 → 51.51 (+8.7%) | 47.27 → 55.95 (+18.4%) | 37.44 → 37.54 (+0.3%) |
| EX15 | adaptive | 1/1/1 | 0/1/0 | 47.42 → 47.69 (+0.6%) | 47.26 → 56.06 (+18.6%) | 37.62 → 39.99 (+6.3%) |
| EX16 | adaptive_fresh | 1/1/1 | 0/1/0 | 47.48 → 50.46 (+6.3%) | 47.26 → 55.95 (+18.4%) | 37.72 → 37.79 (+0.2%) |
| EX17 | block2 | 0/1/0 | 0/1/0 | 47.38 → 39.73 (−16.2%) | 47.04 → 41.88 (−11.0%) | 37.66 → 35.09 (−6.8%) |
| EX18 | ar | 0/0/0 | 1/0/1 | 47.21 → 32.95 (−30.2%) | 47.28 → 32.77 (−30.7%) | 37.71 → 32.30 (−14.3%) |

## AR fusions against an AR control

Secondary control, reserved for AR rows, v4 harness.

| ID | T0 | T1 | T2 |
|---|---|---|---|
| PW18 | 33.26 → 32.94 (−0.9%) | 33.23 → 32.94 (−0.9%) | 32.23 → 31.80 (−1.3%) |
| EX18 | 33.25 → 33.17 (−0.2%) | 33.12 → 33.19 (+0.2%) | 32.54 → 32.25 (−0.9%) |

## Reading

- **Measurement noise.** The PW00 A/A varies by +0.6% with no change to the
  computation. Gaps of that size prove nothing.
- **Isolated factors.** H, E, O, p1 disabled and p2 stay within the noise, at
  ±0.6%. No gain demonstrated.
- **Clear regressions.** `fresh` costs 4.5 to 8% on T0/T1. `block2` costs 6 to
  16% on all three inputs. AR fusions bring nothing against AR.
- **Signals to confirm.** D2 and the adaptive modes (PW02, PW04, EX14, EX15,
  EX16) gain about 18% on T1. On T0, PW02, PW04, EX14 and EX16 gain 6 to 9%, EX15
  only +0.6%. On T2, the gap disappears, except EX15 (+6.3%). These modes
  already existed. The EX rows combine several factors: they attribute no gain
  to H, E, O or p2.
- **Long input.** The control drops to about 37.5 tokens/s on T2, against 47.3
  on T0. This is the effect of the 732-token context, not a regression.

Six pairs make a screening, not a proof. The exploratory p-values do not go
below 1/32 at this sample size and are not corrected.

## Confirmation in progress

Plan validated before measurement: PW02, PW04, EX14, EX15 and EX16 on T0, T1 and
T2, 24 new pairs per cell (360 in total), one fresh process per pair.

- Hypothesis per cell: median paired gain above 2%, exact sign test, Holm
  correction over the 15 comparisons.
- No regression: lower bound of the confidence interval of the median at least
  zero on all three inputs.
- No verdict before the 360 pairs. The screening pairs do not enter.

## Broad verification

CLI measurements of October 16 (M5 Max, Qwen3.8-27B-4bit, identical outputs)
outside the pairwise protocol: they do not touch the fused D2 default (3 rows).

- "Skinny" u4 kernel on matrix units (`gemm_nax_skinny_u4_x3`) for verifications
  of 5 to 31 rows: T0 at fixed draft 8 goes from 28.5 to 37.8 tok/s, one
  verification call at 9 rows from 140 to 75 ms. Variant
  `SARAGOSSA_RUST_QMM_SKINNY_KERNEL=bf16` (42.6 tok/s, gap 5e-3) and removal
  `SARAGOSSA_RUST_QMM_SKINNY=0`. Since October 31, the default variant is
  `gemm_nax_skinny_u4_x2` (exact raw q, hi+lo activation, scale and bias per
  group in f32): verification at 8 rows from 66-72 to 61-62 ms at 4k, identical
  greedy outputs; `SARAGOSSA_RUST_QMM_SKINNY_KERNEL=x3` restores the old one.
- Linear-attention layers batched over the draft rows
  (`SARAGOSSA_RUST_LINEAR_ROWS_BATCHED=0` for the per-row loop): about 5 ms less
  per verification at 9 rows.
- N-gram lookup (`SARAGOSSA_RUST_MTP_LOOKUP_DRAFT=n`) and the `lookup` field of
  the pairwise cases: measured in phase 6, below.

## Phase 6: n-gram lookup and adaptive cap of 4

V5 protocol (control = matrix row, harness in the tree), October 16,
`models/pairwise/lookup-plan.md`. Two isolated factors against the default by
length (PW04 fresh on T0 and T1, PW03 committed on T6 and T2), 48 pairs per cell,
12 A/A, sign test against +2%, Holm8.

| Factor | T0 (26) | T1 (33) | T6 (424, code) | T2 (732, prose) |
|---|---:|---:|---:|---:|
| lookup 8 | −0.1% | −4.2% | **+21.2%** [19.9; 23.0] | −0.2% |
| cap 4 | −9.9% | −23.0% | −16.2% | −16.4% |

- Lookup 8: on T6 the output copies the prompt, 9 steps instead of 21, all
  accepted. On T2 and T0 it never proposes, zero cost. On T1 a two-token
  proposal at the last step is worth less than the MTP head and costs one
  verification. Decision: active by default when the MTP history is committed
  (prompt beyond `SARAGOSSA_RUST_MTP_FRESH_MAX_PROMPT`, 128 tokens), inactive in
  fresh; the variable forces the value in both cases.
- Cap 4: loses everywhere, even adaptive. Stays at 2.
- Skinny bf16 kernel against x3 (eight prompts, 200 tokens, fixed draft 8,
  outside the protocol): three outputs out of eight diverge (T0, T1, T5). bf16
  stays opt-in.
- Phase 6b (October 17, after the fix of the primary's KV row, HEAD `133e47d`,
  `models/pairwise/lookup-b/`): lookup 8 against PW03, 48 pairs per cell, 6 A/A:
  T6 **+21.4%** [20.6; 22.6], 48/48 wins; T2 −0.1% [−0.5; 0.4]; A/A +0.2%. The
  default on long prompts is confirmed.

## Segmented fused D2 cycle and long context

`SARAGOSSA_RUST_GPU_COUNTERS=1` now splits the fused D2 cycle into command
buffers timed on the CPU (deferred append, MTP head, each verification layer,
tail); same kernels, same GPU state, identical output. The split adds ~0.2 ms of
submission per segment, or ~13 ms per cycle: the segmented totals exceed the
unsegmented cycle (63 against 49 ms on T0), the shares stay readable. Profiles of
October 17, 64 tokens, fixed draft 2 (25 cycles):

| Segment | T0 (26 tokens) | T7 (8297 tokens) |
|---|---:|---:|
| deferred append | 1.0 ms | 1.0 ms |
| MTP head (2 drafts) | 3.9 ms | 8.5 ms |
| verification, 16 full-attn layers | 13.3 ms (0.83 ms/layer) | 22.6 ms (1.41 ms/layer) |
| verification, 48 linear-attn layers | 43.1 ms (0.90 ms/layer) | 47.6 ms (0.99 ms/layer) |
| tail (norm, lm_head, copies) | 2.1 ms | 2.1 ms |
| cycle | 63.4 ms | 81.8 ms |

- Overhead at 8k: +9 ms of trunk attention over 3 rows. Each row rereads the
  whole f32 K and V (8297 × 1024 × 4 B × 2 = 68 MB per row, 204 MB per layer) in
  0.58 ms, or ~350 GB/s: the 2-pass kernel is close to the bandwidth, the lever
  is the per-row reread (see "Fused row-wise full-attn path" below). +4.6 ms of
  MTP head (attention over its 8k committed history), +4.5 ms on the linear-attn
  layers (to confirm, independent of context in theory).
- Independently of context, the 48 linear-attn layers take 43 of the 63 ms of the
  cycle for only 3 rows. Per-site counters (`SARAGOSSA_RUST_DECODE_PROFILE_SITES`):
  per linear layer, 3 delta dispatches per row and 3 conv state shifts; per full
  layer, 6 KV copies and 6 norm/rope per row; ~1000 dispatches per cycle.
- Matmuls at M=3 (microbench `small_m_qmm_microbench`, hot weights): the
  replicated qmv costs 1.6 to 1.9 times the M=1 (gate/up 0.175 against 0.091 ms,
  down 0.139 against 0.078), or ~18 ms per D2 cycle over 64 layers. Three "R rows
  per thread" kernels (one weight read for R rows, addition order kept) were
  measured slower in real decode (0.96 to 1.05 ms per linear layer against 0.85)
  and removed: at small M the qmv is bound by per-thread latency, and the 3×
  threadgroups of the replicated qmv hide it better.
- Per-sequence linear-attn delta with captures
  (`linear_attn_gated_delta_seq_capture_dk128_tg4_f32`,
  `SARAGOSSA_RUST_LINEAR_ROWS_SEQ_DELTA=0` for the loop): one dispatch instead of
  3 delta + 2 state copies per layer at M=3; linear layer 0.806 against 0.850 ms
  (−2 ms per D2 cycle), T0 and T6 outputs byte-identical.

### Fused row-wise full-attn path (`src/decode_resident/rows.rs`)

For the `rows` rows of a verification (host position, full window, no V norm,
f32 or bf16 KV), the per-row loop (RoPE q, RoPE k, K copy, V copy, attention,
context copy: 6 dispatches per row, KV reread per row) is replaced by five
dispatches for all rows: `rms_norm_rope_heads_decode_rows_f32` (heads × rows
grid, position `base + row`) for Q then K, `copy_rows_at_{f32,bf16}` for K then V
(contiguous KV rows, source stride of the concatenated qkv projection), then
`attention_decode_flash_rows_*` (q_heads × rows grid, length `base + row + 1`)
or, past the 2-pass threshold, `attention_decode_2pass_1_rows_d128_*`:
threadgroup (32, gqa, rows) per (kv_head, block), each KV block read once for
`gqa × rows` simdgroups, pass 2 unchanged over `q_heads × rows`, direct write
into `ctx[row]`. The rows are split into chunks bounded by the threadgroup (5
rows at gqa 6 in d256). The kernels exist in d128 and d256 (the model has 24 q
heads, 4 kv heads, `head_dim` 256): a first attempt limited to d128 fell back to
the generic row-wise flash at 8k, 2.4 ms per layer against 1.4 for the loop,
hence the d256 variants. Kill-switch `SARAGOSSA_RUST_FULL_ROWS_FUSED=0`,
diagnostic `SARAGOSSA_RUST_FULL_ROWS_GROUP=n` (rows per threadgroup of the
2-pass). The kernels reuse the arithmetic of the single-row kernels in the same
order; when the rows straddle a partition boundary (flash/2-pass threshold at
2048, number of split-K blocks every 4096 tokens), the path switches to
one-row chunks with the choice and blocks of each row.
`full_attn_rows_fused_matches_row_loop` checks bit-for-bit equality (contexts
and KV) in flash and in 2-pass, d128 and d256, f32 and bf16, one-row chunks and
boundaries included. Since 2026-11-02, on dense bf16 KV (d128/d256, real GQA),
from 2 rows and 16k of context (`SARAGOSSA_RUST_VERIFY_ROWS_NAX_MIN_LEN`), the
prefix goes through the prefill NAX (Q in bf16, `verify_rows_nax_matches_cpu_oracle`):
DFlash verification at 32k 86 → 68 ms per turn, MTP serve 115k 21.6 → 24.0
tok/s; this path is no longer bit-identical. Kill-switch
`SARAGOSSA_RUST_VERIFY_ROWS_NAX=0`.

Measurements of October 17 (64 tokens, fixed draft 2, segmented D2 profile,
alternating OFF/ON runs, outputs byte-identical by hash on T0, T6, T7 and T6 with
lookup):

| | per-row loop | fused row-wise |
|---|---:|---:|
| T0 (26 tokens), full-attn per layer | 0.77-0.79 ms | 0.74 ms |
| T0, D2 cycle | 57.4-59.2 ms | 56.4-56.7 ms |
| T0, dispatches per run | 36,311 | 31,207 |
| T7 (8297 tokens), full-attn per layer | 1.56 ms | 1.34-1.36 ms |
| T7, D2 cycle | 87.7 ms | 84.1-85.4 ms |
| T6 with lookup, 200 tokens | 72.2 tok/s | 72.9-73.1 tok/s |

At 8k the per-layer gain (−0.2 ms) stays below the estimate (−0.4 ms): the KV is
no longer reread per row, but the 18 simdgroups per block (gqa 6 × 3 rows)
progress less well than 3 dispatches of 6. On T6 with lookup, the 9-row
verification (generic path) costs 68 ms per call against 58-60 ms for the 3-row
D2 cycle: six more rows cost only 10 ms, which sets the condition for the
external drafter. The runs where all segments slow down together (linear layers
included) are external GPU contention, not an effect of the path: they were
replayed.

## DFlash 2 drafter (CPU prototype, devtools)

Published drafter `z-lab/Qwen3.8-27B-DFlash2` (bf16, 3.8 GB, 5 layers, block 8,
targets 5/19/33/47/61, dynamic causal 2-tap convolution in groups of 16 around
each sublayer, rank-256 candidate selector on the top 16 of the logits). Loaded
through `SARAGOSSA_RUST_DFLASH_DRAFT_DIR`, harness
`SARAGOSSA_RUST_DFLASH_ACCEPTANCE=1`, semantics from `z-lab/dflash`
(`model.py`, MIT). Lossless greedy: outputs identical to AR on the four inputs,
64 tokens, 8 drafts per turn.

| Input | turns | accepted tokens | tokens per turn (bonus included) | MTP D2 today |
|---|---:|---:|---:|---:|
| T0 (short prose) | 17 | 46 | 3.8 | ~2.8 |
| T1 (short code) | 11 | 53 | 5.8 | ~2.8 |
| T2 (long prose) | 20 | 44 | 3.2 | ~2.2 |
| T6 (code that copies) | 7 | 56 | 9.1 | 9 (lookup) |

Decision: a GPU drafter only pays off with a 9-row verification much cheaper than
the current 75 ms (an AR step costs ~35 ms): at 95 ms per turn, T1 and T6 win, T0
and T2 lose. Prerequisite: fuse the row-wise path of the linear-attn layers, then
measure. The CPU prototype (~11 tok/s) serves as the oracle.

### Resident drafter (October 18-19, measured)

Work measured on an idle machine (`dflash_resident.sh` in the scratchpad:
`oracle`, `quant`, `bench`). What exists:

- `AffineQuantizedTensor::quantize`: Rust affine quantization (MLX layout, u4/u8
  gs64). `SARAGOSSA_RUST_DFLASH_QUANT_BITS=4|8` quantizes the draft projections at
  load time (fc, q/k/v/o, gate/up/down, dynamic kernels): 3.8 GB bf16 → ~0.8 GB
  read per turn. Norms, selector and codebooks stay in f32.
- `decode_resident/dflash.rs`: mini-decoder on `block` rows in the shared encoder
  (trunk matmuls, dynamic convolution in one kernel, row-wise RoPE/append/
  attention on one context KV per layer, windowed row-by-row fallback beyond the
  2048 sliding window, GPU top-k of the logits, selector projection). Codebook
  traversal on the CPU. Synthetic oracle `dflash_resident_block_matches_cpu`
  (identical states, top-k and traversal).
- `decoder/resident/dflash.rs`: loop `generate_greedy_dflash_resident_with_options`
  (`SARAGOSSA_RUST_DFLASH_RESIDENT=1` in the acceptance harness): GPU proposal,
  resident row-wise verification with captures (rollback by truncation, no
  replay, unlike the CPU loop which replays the committed tokens), drafter context
  fed from the committed hidden states. Context prefill limited to the last 2048
  positions of the prompt (all layers are windowed). Ignored real-model oracle
  `dflash_resident_matches_cpu_loop_real_model` (resident == CPU == AR).
  `SARAGOSSA_RUST_DFLASH_PROFILE=1` prints the mean cost per turn by segment.
  `SARAGOSSA_RUST_DFLASH_TREE_TRACE=<path>` writes the JSONL tree trace (each
  generation overwrites the file, including under `serve`).
  Beyond the window, block attention goes row-wise (one dispatch per layer);
  `SARAGOSSA_RUST_DFLASH_WINDOWED_ROWS=0` restores the naive loop.
  `SARAGOSSA_RUST_DFLASH_DRAFTER_BASE=1` (default) sets the KV base at the start
  of the useful prompt suffix: capacity `P − skip + max_new + B + 1`, where B
  includes the anchor. Reserved for drafters whose full layer list is windowed;
  otherwise, full fallback to the full capacity. `=0` keeps the full KV for
  comparison. No compaction; residual memory O(max_new).

Real-model oracle (32 tokens): resident == CPU == AR in dense and in u4, same
acceptances (26 / 30). CPU acceptance over 64 tokens, accepted / proposed:

| Quantization | T0 | T1 | T2 | T6 |
|---|---|---|---|---|
| dense bf16 | 46 / 62 | 53 / 60 | 44 / 63 | 56 / 56 |
| u4 gs64 | 44 / 62 | 53 / 60 | 44 / 63 | 56 / 56 |
| u8 gs64 | 45 / 62 | 53 / 60 | 44 / 63 | 56 / 56 |

u4 costs two acceptances on T0 and nothing elsewhere; it is the configuration
kept.

First measurement: the sequential bonus step after a fully accepted block (one
full 1-row forward, 33 ms) weighed 33 ms per turn on T6. Fixed by verifying the
anchor and the 8 drafts in a 9-row block: the last row gives the next token. 7
drafts (8 rows) gain nothing on T0 and lose 9% on T6, so 8 drafts remain the
default.

Paired bench, resident u4 against default MTP, 200 tokens, alternating, two
repetitions (tok/s of the decode loop):

| Input | resident | MTP | gap | ms per turn (draft / verify / rollback / append) |
|---|---|---|---|---|
| T0 | 42.8 / 43.0 | 45.1 / 45.0 | -5% | 84.9 (9.6 / 73.7 / 0.9 / 0.8) |
| T1 | 64.8 / 62.6 | 47.1 / 47.2 | +35% | 83.4 (9.5 / 72.3 / 0.7 / 0.9) |
| T2 | 39.6 / 40.1 | 42.2 / 43.8 | -7% | 88.7 (10.4 / 76.6 / 0.9 / 0.8) |
| T6 | 103.3 / 104.4 | 65.4 / 75.0 | +45% | 84.2 (9.1 / 74.0 / 0.0 / 1.0) |

Reading: the turn costs 84 to 89 ms against 77 ms expected, the 9-row
verification 73-77 ms (68 measured in isolation) and the drafter 9.5 ms (5
estimated, three synchronizations and the CPU selector included). Net gain on
code (T1, T6), loss of 5 to 7% on short prose and long context. A first bench,
launched right after quantization, gave 25 to 32 tok/s on T0 on both sides:
external contention, only the repeated paired measurement counts.

Drafter sub-profile on T0: 0.6 ms of embeddings and encoding, 8.1 ms of GPU
wait, 0.1 ms of readback and selector. The cost is the GPU work of the block, not
the synchronizations or the CPU. Microbench of the drafter command buffer
(median of 20 runs, quiet machine):

| Segment | skinny x3 (trunk default) | skinny bf16 | no skinny (NA tiled) | qmm8 |
|---|---|---|---|---|
| 5-layer block, 9 rows | 4.57 | 3.74 | 7.58 | 13.2 |
| 2-row block (qmm2) | 2.80 | | | |
| lm_head 9 rows | 2.59 | 2.14 | 5.86 | 9.36 |
| lm_head 1 row (qmv) | 1.50 | 1.50 | 1.51 | 1.53 |
| candidates (lm_head + top-k + projection) | 3.12 | 2.63 | 6.46 | 9.62 |
| block + candidates | 7.37 | 6.10 | 13.6 | 23.2 |

The skinny kernel reads the 800 MB of the block and the 636 MB of the lm_head at
~2.4× the bandwidth floor (the 1-row qmv is at the floor). The drafter only
produces proposals, verification guarantees parity: it takes the skinny bf16
kernel (thread-local scope `install_qmm_skinny_bf16_scope`, kill-switch
`SARAGOSSA_RUST_DFLASH_SKINNY_BF16=0`) while the trunk keeps x3, which alone
preserves greedy. Drafter 9.6 → 7.9 ms per turn on T0, 9.1 → 8.2 on T6,
identical acceptances (145 and 177 out of 200), real-model oracle green. The
remaining top-k is worth ~0.45 ms per turn (0.5%), left as is. The rest of the
drafter is the weight read by the skinny kernel, the same lever as the 9-row trunk
verification (73-77 ms, 85% of the turn).

The paired bench rerun after this change ran on a loaded machine (VM, browser):
all segments slow down together, MTP included (T0 41-47, T6 62-65 tok/s), ratios
preserved (T1 +40%, T6 +40%, T0 -15%, T2 -10%), absolutes worthless. To replay on
a quiet machine. The break-even on T0 and T2 stays at 77 ms per turn, and the
9-row verification varies from 66 to 77 ms from one run to the next: T0 is within
the noise.

### Switching on observed acceptance (October 19, measured, discarded)

Two policies compared over 200 tokens (×3) and 500 tokens (×2), alternating
A/B/MTP per input, through `dflash-acceptance`:

- A: per-request decision, resident drafter alone (`SWITCH_MIN=0`).
- B: resident, then switch to the MTP loop if the observed acceptance falls below
  4 tokens per turn after 8 turns (`SARAGOSSA_RUST_DFLASH_SWITCH_MIN=4.0`,
  `SARAGOSSA_RUST_DFLASH_SWITCH_WARMUP=8`). Since the MTP loop cannot resume the
  DFlash cache (MTP arena and history sized at setup), the harness switch
  re-prefills prompt + generated tokens, re-prefill included in the time.

Machine loaded during the whole run (VM at 107-267% CPU, 90 min wait with no
quiet period): noisy absolutes (verification 87 ms per turn against 73-77 quiet),
only the per-row comparisons count. tok/s of the loop, 200 tokens:

| Input | A (resident) | B (switch) | MTP | switch at | re-prefill + rest |
|---|---|---|---|---|---|
| T0 | 48.1 / 34.7 / 36.5 | 42.4 / 33.9 / 35.7 | 47.1 / 46.0 / 46.7 | 35 | 4.0-4.9 s |
| T1 | 68.1 / 52.7 / 55.8 | 49.7 / 55.2 / 59.4 | 46.4 / 49.7 / 44.3 | never | — |
| T2 | 35.1 / 42.2 / 36.2 | 22.5 / 23.6 / 23.0 | 40.6 / 43.0 / 40.7 | 21 | 7.7-8.1 s |
| T6 | 71.9 / 86.3 / 101.2 | 77.6 / 88.9 / 101.3 | 79.3 / 79.7 / 70.9 | never | — |

500 tokens: T0 A 52.7 / 52.9, B 39.1 / 42.1, MTP 47.9 / 44.4 (switch at 35,
re-prefill + rest 11-12 s); T1 A 64.8 / 67.3, B 66.1 / 68.1, MTP 45.8 / 47.5.

Reading:

- The threshold never triggers on code (T1, T6, 10 runs out of 10) and triggers at
  the first eligible turn on prose (T0 at 35 tokens, T2 at 21).
- B loses everywhere: its ceiling is the MTP throughput minus the re-prefill, and
  it only switches on inputs where A is already within ±7% of MTP. On T2 (732-token
  prompt, re-prefill ~3 s) B drops to 23 tok/s, half of A.
- An integrated switch (cache resumed without re-prefill) would bring at best the
  A/MTP gap on prose, +5-7% at 200 tokens, and nothing at 500 tokens where A
  reaches or exceeds MTP on T0 (52.8 against 46.2, loaded machine). The cost
  (rework of `generate_greedy_mtp_inner`, arena to resize) is not justified.
  Verdict: A, per-request decision; the switch remains an opt-in measurement tool
  of the harness, disabled by default.

T2 divergence examined (October 19): after the switch on T2 the harness reports
`tokens_equal=false` and exits with an oracle error. It is neither the junction
nor the MTP loop: on T2, all CLI MTP variants (adaptive default, lookup 0, depth 1,
fresh history) and the CLI AR (`SARAGOSSA_RUST_MTP_DECODE=0`) give the same text,
identical hash over 64 tokens, and the devtool `SARAGOSSA_RUST_MTP_ACCEPTANCE=1`
confirms MTP == AR. What differs is the prefill: the AR reference of the DFlash
harness and the resident drafter go through the per-op prefill with layer capture
(`prefill_cache_state_with_layer_capture`), the CLI and MTP through the fused
resident prefill. `SARAGOSSA_RUST_ORACLE_DUMP_LOGITS=3` on the CLI AR with each
prefill: logits shifted by 0.002 to 0.08 at all positions (already 0.002 on the
32-token warm-up prompt), and at the 17th generated token a near-tie, 9462
against 218318: margin 0.016 with the resident prefill, 0.006 the other way with
the per-op one. Near-tie class of the July 4 policy, not a regression. The
kill-switches `PREFILL_ATTN_BATCH_MID_30B=0` and `PREFILL_ATTN_STEEL_D256=0`
change nothing (the 27B, hybrid 24/4/256, is eligible for neither at 732 tokens).

Practical consequence for solution A: the per-op prefill with capture cost ~21 s
on T2 against 3 s resident. Fixed on October 19: the fused resident prefill copies
the output of the target layers on the GPU during encoding
(`qwen_moe_prefill_resident_with_captures`, one copy per captured layer into a
`[n, seq, hidden]` buffer, read back once and transposed to `[seq, n * hidden]`)
and `prefill_cache_state_with_layer_capture` borrows it before the per-op
fallback. Kill-switch unchanged: `SARAGOSSA_RUST_PREFILL_RESIDENT=0` goes back to
per-op. T2 measurement, 200 tokens, `dflash-acceptance` resident u4 (loaded
machine):

| | per-op with capture | resident with captures |
|---|---|---|
| `spec_ms` (prefill + loop) | 27,474 | 8,318 |
| `ref_ms` (prefill + AR) | 30,186 | 11,194 |
| text | ≠ CLI AR (near-tie) | = CLI AR |

The resident drafter, its AR reference and its CPU loop now share the prefill of
the CLI AR and MTP: the T2 divergence disappears by construction. Real-model
oracle still green (resident == CPU == AR, 26/30, dense and u4); synthetic test
`prefill_resident_uses_layer_specific_attention_dimensions`: captures
byte-identical to the output of each layer.

### Phase 7: resident drafter against the MTP default, pairwise (night of October 19 to 20)

Question: at equal mode (greedy, committed, resident), does the DFlash 2 u4 drafter
(`mode: dflash`, PW23, 8 drafts per turn, skinny bf16) pay off against the
production default per input, at 64 tokens like phases 5-6 and in long generation
(500 tokens; 350 on T6 whose AR stops on EOS before 400)? V5 harness
(`Mode::Dflash`, commit `70cc013`, bench action only), control `row:ID`: PW04
(`adaptive_fresh`) on T0/T1, PW03 (`adaptive`) on T6/T2. Eight cells, 48 pairs of
one alternating batch each, A/A PW04 against PW04 on T0 (12 pairs). H0 median gain
≤ +2%, exact sign test, Holm8 at 0.025. Byte-identity with the AR oracle required
and obtained on the 396 pairs. Frozen on HEAD `70cc013`, archived binary, model
and drafter weights pinned. Machine under contention all night (VM at 600% CPU
over the 396 quiet-machine waits): paired and alternating measurement, valid for
the sign, noisy for the amplitude. A/A: −0.17%, CI [−2.1, +1.8].

| Input | Budget | Control | Control / PW23 medians tok/s | Median gain | Simultaneous CI | Holm p | Accepted/proposed | Tokens per turn DFlash / MTP |
|---|---:|---|---|---:|---|---|---|---|
| T0 (26, prose) | 64 | PW04 | 51.96 / 45.38 | −12.8% | [−13.1, −12.4] | 1 | 44/62 (71%) | 3.4 / 2.3 |
| T1 (33, code) | 64 | PW04 | 58.80 / 76.85 | +30.7% | [+29.9, +32.0] | 3e-14 | 53/60 (88%) | 5.8 / 2.8 |
| T6 (424, code) | 64 | PW03 | 63.14 / 113.60 | +81.3% | [+78.3, +82.7] | 3e-14 | 56/56 (100%) | 9.1 / 3.0 |
| T2 (732, prose) | 64 | PW03 | 48.75 / 35.58 | −27.0% | [−28.8, −24.8] | 1 | 42/63 (67%) | 2.9 / 2.2 |
| T0 (26, prose) | 500 | PW04 | 48.39 / 59.08 | +22.3% | [+21.6, +22.8] | 3e-14 | 394/476 (83%) | 4.7 / 2.2 |
| T1 (33, code) | 500 | PW04 | 51.24 / 74.77 | +46.6% | [+45.1, +47.9] | 3e-14 | 416/469 (89%) | 6.0 / 2.4 |
| T6 (424, code) | 350 | PW03 | 59.00 / 110.82 | +88.1% | [+84.8, +90.3] | 3e-14 | 311/311 (100%) | 9.0 / 3.0 |
| T2 (732, prose) | 500 | PW03 | 47.78 / 50.33 | +7.0% | [+3.3, +9.0] | 2e-5 | 380/485 (78%) | 4.2 / 2.3 |

Tokens per turn = budget divided by the number of trunk forwards
(`by_position[0]` of the stats; `verifications` counts one examined draft
position, not a forward). A DFlash turn costs ~75-80 ms (9-row verification and
drafter), an MTP turn ~45 ms: the drafter wins as soon as it commits more than
~1.7 times as many tokens per turn as the MTP head.

Reading:

- On code, a massive and stable gain at every length (+31 to +88%): 100%
  acceptance on the T6 file edit, 88% on T1.
- On prose, a loss over the first 64 tokens (−13% T0, −27% T2) then a gain in long
  generation (+22% T0, +7% T2 at 500). This is not a fixed cost: no overhead on
  T1/T6 between 64 and 500. It is the acceptance at the start of the answer
  (introductory sentences: 2.9-3.4 tokens per turn) that does not cover the more
  expensive turn, while the body of the answer rises to 4.2-4.7.
- The sign therefore depends on the generated length, unknown a priori (EOS), not
  only on the input. Automatic decision of the status: gain on code and loss on
  short prose, the drafter stays opt-in, greedy default unchanged. The integrated
  switch measured on October 19 (capped at +5-7%) remains the only way to cover
  the start of the answer in prose.

Raw data: `models/pairwise/dflash/` (outside the repository): `results-live.json`,
`results.json`, `status.md`, manifest and log.

Rollout (October 20, follow-up of phase 7): the drafter is opt-in in the
production greedy path. `SARAGOSSA_RUST_DFLASH_DRAFT_DIR=<folder>` on `serve`,
`run` or the CLI loads it next to the MTP sidecar (u4 gs64 by default,
`SARAGOSSA_RUST_DFLASH_QUANT_BITS=0|8` for dense or u8) and
`generate_greedy_mtp_inner` routes unconstrained greedy to the resident loop, now
streamed and cancellable; sampling and constraints keep the MTP head, and the
acceptance and pairwise harnesses are not diverted. Without the variable,
nothing changes. The DFlash prefill goes through the prefix cache like MTP: the
entry also carries the captures of the target layers over the last 2048 positions
(drafter window), a hit is extended per-op over the suffix with its captures. The
threshold shared with MTP beyond which the full resident prefill restarts from
zero goes from a third to an eighth of the prompt (measurement of October 20: 31
ms per token in per-op extension against 3.6 ms in resident prefill). Multi-turn
serve, turn 2: T2 (732 + 86 tokens) 2.7 s against 3.1 s without cache; T7 (8297 +
54) 6.9 s against 49 s. Caveat: on T7 DFlash decode drops to 13 tok/s against 27
in MTP over the first 32 tokens (9-row verification over 8k of context,
structured start of the answer), a case outside phase 7 that confirms the opt-in.

Resident extension of the prefix cache (October 20, measured on the night of the
20th to the 21st): the suffix of a hit no longer goes through the per-op forward
but through the row-wise verification of the resident decode. A temporary arena is
seeded from the entry's CPU KV, the suffix is processed in blocks of 256 rows
(`SARAGOSSA_RUST_PREFIX_EXTEND_ROWS`), the added K/V rows are read back into the
CPU cache and the arena is returned. Kill-switch
`SARAGOSSA_RUST_PREFIX_EXTEND_RESIDENT=0` (back to per-op and to the one-eighth
threshold). Path shared by AR, committed MTP extension, DFlash (target-layer
captures returned by the same pass) and `extend_prompt_state` of serve.
Multi-turn serve, VM in the background (110-630% CPU), turn 2 prefill
(`prefill_ms`, row-wise extension against per-op):

| Prompt | Suffix | MTP resident | MTP per-op | DFlash resident | DFlash per-op |
|---|---|---|---|---|---|
| T2 (732) | 86 | 664-708 ms | 2489 ms | 638-787 ms | 2270 ms |
| T7 (8297) | 54 | 1244-1303 ms | 5865 ms | 1209-1386 ms | 7222 ms |

`prefix_extend` trace: T2 86 rows in 467-667 ms (5.4-7.8 ms per token, arena seed
9-16 ms, readback 2-3 ms); T7 54 rows in 445-531 ms (9 ms per token over 8k of
context, seed 68-121 ms, readback 5-8 ms). The arena seed weighs less than 10% of
the turn even at 8k: reusing the arena for decode (v2) is not justified. On the
other hand 550-670 ms of the T7 turn are outside the extension (clone of the 8k
prefix cache entry at read then at write): next lever on long context. Per token,
the row-wise extension stays 1.5 to 2 times more expensive than the full resident
prefill (4.1 ms per token on T2, 4.9 on T7 without MTP seeding): beyond half of
the prompt to recompute, the full prefill takes over again (threshold in
`prefix_cache_hit`, one eighth without resident extension).

Integrated switch (A DFlash, B DFlash then MTP fallback by acceptance 4.0 after 8
turns, M MTP, acceptance harness, medians, VM in the background):

| Prompt | A 64 | B 64 | M 64 | A 500 | B 500 | M 500 |
|---|---|---|---|---|---|---|
| T0 prose | 32.7 | 29.3 | 51.4 | 56.3 | 43.5 | 46.5 |
| T2 prose | 32.2 | 32.2 | 46.7 | 50.1 | 45.2 | 46.9 |
| T1 code | 60.2 | 56.3 | 54.1 | 70.5 | 71.0 | 49.1 |
| T6 code | 110.8 | 111.9 | 75.7 | 110.4 | 111.4 | 74.5 |

The fallback does find the cache entry again (switch at turn 19-35, continuation
identical to AR everywhere) but B never catches up with M on prose: it pays for the
slow DFlash start, and at 500 tokens DFlash alone already exceeds M on T0 and T2
(phase 7 confirmed). The switch stays opt-in. The M cells at 64 tokens (51.4 / 54.1
/ 46.7) confirm that the 47-51 tok/s of the d1 control still hold: the 41-46
recorded on the 20th were 200-token runs under load.

Sampled speculative decoding (October 20, measured on the night of the 20th to the
21st): the MTP core already verifies drafts with temperature through lossless
accept/reject (`lossless_speculative_sample`, draft distribution supplied by the
MTP head), but only greedy requests were routed to it.
`SARAGOSSA_RUST_MTP_SAMPLED=1` (opt-in) extends the routing of `serve`, `run` and
the CLI to requests with temperature > 0 and no constraint. Real oracle: at T =
0.05 the output is that of greedy AR over 32 tokens, the same seed replays the same
output, 18 drafts accepted out of 21 at T = 0.7. CLI measurement, 200 tokens, T =
0.7, seed 1: sampled AR 32.6 / 32.0 / 32.4 tok/s (T0 / T2 / T6) against sampled MTP
6.9 / 2.0 / 10.4. With temperature, the MTP head drafts, lm_head and target
distributions are per-op on the CPU (493 ms per cycle on T2, mean depth 1.18): the
flag stays at 0 and the next work item is the resident draft with distribution
(GPU lm_head, logits readback, CPU sampling).

Follow-up (October 21): the residual distribution of the rejection becomes O(V)
(scan of the draft per target token = 248k² per rejection): sampled MTP T2 2.0 →
8.2 tok/s. Then a resident path at T>0 under the same flag: resident arena built
as in greedy, resident MTP head draft with readback of the logits row
(`next_mtp_draft_resident_logits`, CPU softmax and draw), row-wise verification
with rollback by resident captures (no more CPU snapshot or replay), and full
distribution without sorting the vocabulary when top_p = 1. CLI measurement, 200
tokens, T = 0.7, seed 1:

| Prompt | AR T0.7 | sampled MTP night | sampled MTP resident |
|---|---|---|---|
| T0 | 32.2 | 6.9 | 31.2 |
| T2 | 32.5 | 2.0 | 29.1 |
| T6 | 31.5 | 10.4 | 33.7 |

Parity with AR, no gain yet: the flag stays opt-in. What remains per cycle is the
lm_head of the target rows through the Tensor API (upload, matmul, per-row
readback) and two 248k softmaxes per draft; next lever = target-row logits computed
in the verification command buffer and read back in bulk.

Cycle profile (`SARAGOSSA_RUST_MTP_STEP_PROFILE=1`, T2, 103 cycles for 200
tokens): verify 38 ms per cycle, and `bonus_next` 32 ms × 76 cycles: the general
path pays a full decode step for the bonus token after a fully accepted cycle,
because the row of the last draft is not verified. Two levers taken: the target-row
logits leave the verification command buffer (`ResidentVerifyHead::Logits`, bulk
readback), and at T>0 with resident rollback the row of the last draft is verified
too, the bonus is drawn from its distribution. Same protocol:

| Prompt | AR T0.7 | sampled MTP resident | + row-wise logits and bonus |
|---|---|---|---|
| T0 | 32.2 | 31.2 | 43.8 |
| T2 | 32.5 | 29.1 | 39.4 |
| T6 | 31.5 | 33.7 | 52.4 |

What remains per cycle is ~44 ms of verify on T2, including the 248k CPU softmaxes
per row. Taken next: when the distribution is full (top_k = 0, top_p = 1), drafts
and targets stay dense softmaxes (`Vec<f32>`) and the accept/reject works on them
(`lossless_speculative_sample_dense`), without materializing 248k (token,
probability) pairs per row: 47.3 / 43.3 / 55.1 tok/s (T0 / T2 / T6), verify 41 ms
per cycle on T2, T = 0.05 oracle bit-identical to the pair-based path.

Real oracle (T2, T = 0.05, seed 1, 32 tokens): sampled AR and sampled MTP (night, PRs #32 and #34) give the same text, identical seed replay; greedy differs by a near-tie
flip specific to the T>0 path (bf16 KV). `SARAGOSSA_RUST_MTP_SAMPLED` goes to 1 by
default on October 21 on `serve`, `run` and the CLI (kill-switch `=0`).

mlx_lm 0.32.2 comparison (same MLX u4 gs64 checkpoint, 200 tokens, 2 reps, VM in
the background):

| Prompt | mlx_lm greedy | MTP default | DFlash | mlx_lm T0.7 | AR T0.7 |
|---|---|---|---|---|---|
| T0 | 32.4 | 47.6 | 49.7 | 32.3 | 32.7 |
| T1 | 32.4 | 49.6 | 73.9 | | |
| T2 | 32.2 | 45.5 | 45.8 | 32.0 | 31.8 |
| T6 | 32.3 | 75.0 | 115.1 | | |

Decode: saragossa AR is at parity with mlx_lm (32 tok/s, memory limit of the 4-bit
27B), MTP adds +41 to +132% and DFlash +42 to +256%. Prefill: mlx reports 825
tok/s on T2 (772 tokens with template) and 727 on T6 against 251-304 and 262-282
for saragossa, or 2.6 to 3.1 times faster; the mlx T0/T1 cells (131-257 tok/s)
include its compilation on a short prompt and do not count. Prefill is the next
lever for long context (T7: 40 s DFlash, 62 s MTP of which 22 s of CPU seeding of
the MTP history).

Prefill (October 21, per-section profile `SARAGOSSA_RUST_PREFILL_PROFILE_SECTIONS=1`,
AR greedy, VM in the background): T2 (732 tokens, 3.44 s) dense MLP 54%, linear
attention 20%, causal attention 15% (32 ms per layer, `mid` per-query kernel),
q/k/v and o projections 7%; T7 (8297 tokens, 39.2 s) dense MLP 47%, causal
attention 24% (595 ms per layer, `batch_long_d256`), linear attention 20%, q/k/v
5%. The u4 GEMM runs at 13-15 effective TFLOPS on both sizes, far from the ~44
that mlx_lm draws from the M5 neural accelerators (825 tok/s on T2, 679 on T7):
this is the main gap. First lever taken: the Steel causal d256 kernel (already
qualified on the 35B, GQA factor as a parameter) extended to the 27B (24/4 heads):

| Prompt | Causal attention before | after | Prefill before | after |
|---|---|---|---|---|
| T2 (732) | 491 ms | 20 ms | 3481 ms (210 tok/s) | 2935 ms (249 tok/s) |
| T7 (8297) | 9.18 s | 1.56 s | 43.3 s (192 tok/s) | 32.5 s (256 tok/s) |

Greedy sequences identical to the previous binary (64 tokens on T2, 8 on T7), CPU
oracle at 2e-3 on (24/4) at 257, 1025 and 2049 tokens. Kill-switch
`SARAGOSSA_RUST_PREFILL_ATTN_STEEL_D256=0`.

Second lever taken: the B tile loader of the u4 gs64 GEMM on the neural
accelerator (`gemm_nax_coop_qb_tiled_u4` and its align64 variant, same 64×64×64
tiles and 2×2 simdgroups as MLX's `qmm_t_nax`) dequantized weight by weight,
rereading the u32 word, the scale and the bias each time (96 device reads per
thread and per K step). It now dequantizes half a row per thread (4 words, 32
weights, one scale and one bias), and the threadgroup tile is padded to 72 columns
to spread the fragments over the banks. Bit-identical to the u8 path and to the
generic GEMM (existing oracles). Cumulative effect of the two levers, same
protocol:

| Prompt | Dense MLP | Linear attention | Prefill before the night | after |
|---|---|---|---|---|
| T2 (732) | 1761 → 820 ms | 702 → 363 ms | 3481 ms (210 tok/s) | 1754 ms (417 tok/s) |
| T7 (8297) | 19.3 → 12.8 s | 7.3 → 5.3 s | 43.3 s (192 tok/s) | 23.2 s (358 tok/s) |

Third lever (PR #28): vectorized stores of the u4 tile (`vec<bfloat,8>` instead of
eight scalar writes) and A fragments loaded without a mask when M is a multiple of
32. Bit-identical to the same oracles. Cumulative effect of the three levers:

| Prompt | Dense MLP | Linear attention | Prefill before the night | after |
|---|---|---|---|---|
| T2 (732) | 1761 → 663 ms | 702 → 309 ms | 3481 ms (210 tok/s) | 1324 ms (552 tok/s) |
| T7 (8297) | 19.3 → 6.8 s | 7.3 → 3.7 s | 43.3 s (192 tok/s) | 15.3 s (544 tok/s) |

Greedy sequences identical. A factor of 1.5 remains against mlx_lm (825 / 679
tok/s): the GEMM runs at 38-41 effective TFLOPS (BK=32 as in MLX tried, no gain);
then linear attention (23%, of which ~100 ms of delta kernels on T2), f32→bf16
conversions before each GEMM (3%), and CPU seeding of the MTP history on long
context (22 s on T7 in committed MTP).

Ceiling measured on MLX (`mx.quantized_matmul`, same shapes, `mx.eval` per
iteration): 48 TFLOPS at M=732, 57 at M=8297, against 38 / 41 here: the GEMM now
explains only ~130 of the ~440 ms gap on T2. Discarded after measurement: chunked
delta (`SARAGOSSA_RUST_LINEAR_CHUNKED=1` — path removed
(fix/kernels-bugs-latents), historical measurement —, linear section 385-417 ms
against 319-333, different text) and 1024 output floor of the u4 GEMM for the
k/v_proj (qkv T7 1367 → 691 ms, T2 −20 ms, but different T2 greedy text). Taken
(October 21): fused dense MLP gate+up+SwiGLU
(`gemm_nax_coop_qb_tiled_u4_gate_up_swiglu`, two B tiles per K step, f32 SwiGLU on
the accumulators, bf16 H directly as input of the down_proj; kill-switch
`SARAGOSSA_RUST_PREFILL_FUSED_MLP=0`): bit-identical to the three separate passes
(oracle on M=77, masked fragments), identical texts on T2 and T7. `tail_dense`
section, best of three (VM in the background): T2 697 → 582 ms, T7 (two runs) 9.4
→ 6.5 s; aggregated f32→bf16 conversions 48 → 21 ms on T2.

Cleanup of the evening of October 21: the dense resident scratch no longer
allocates its three f32 `[seq, inter]` buffers (gate, up, hidden) when the fused
MLP takes the layer, avoiding 3 × 0.58 GB of private memory at 8k tokens. The
decision is made once, at allocation, and the encoding follows the scratch.
Identical greedy texts on T2 and T7, fused path and fallback; prefill times do not
move beyond noise.

Prefill causal attention on the neural accelerators (October 23): at 32k, the
per-section profile showed causal attention at 26.6 s out of 78.9 (34%), or ~8
TFLOPS for the f32 Steel, against 5.3 s (40 TFLOPS) for
`mx.fast.scaled_dot_product_attention` at the same shapes. The MLX 0.32.4 NAX
"dsplit" kernel (`bq64_bk32_bd256_wm4_wn2`, the one MLX picks for d256) is frozen
in `assets/steel_attention_nax.metal`, Q/K/V converted to bf16, f32 output.
Reading Q/K/V in f32 (TF32) was measured slower than Steel (35.4 s).

| Prompt | Steel causal attention | NAX | Steel prefill | NAX |
|---|---|---|---|---|
| 8k | 1.38 s | 0.43 s | 635 tok/s | 676 tok/s |
| 32k | 26.6 s | 6.7 s | 405 tok/s | 578 tok/s |

CPU oracle (inputs rounded to bf16) at 2.5e-4 on (16, 2) and (24, 4), rows of each
group and partial tiles. On `serve` (ctxbench, 7 contexts 4k to 32k, greedy): TTFT
32k 83 → 63 s, 16k 35 → 29 s, integrity 4/4 everywhere, identical texts on 4
contexts. The other 3 diverge on a near-tie (top1-top2 margins at the first gap
0.0001 to 0.011 against 2.3 median, same two tokens swapped, top1 logit shifted by
at most 0.16 before the gap). Default ON, kill-switch
`SARAGOSSA_RUST_PREFILL_ATTN_NAX=0`.

### Chunked resident prefill (October 24, 2026)

The resident prefill processes the prompt in equal chunks of at most 4096 tokens
(`SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK`, 0 to disable). The intermediate buffers
are sized for one chunk; only the full-length KV of the full-attention layers and
the conv/SSM state of the linear layers survive from one chunk to the next. RoPE
receives the absolute position of the first row, Steel/NAX attention reads the keys
`[0, end of chunk)` with `qL_off`. Models outside the Steel/NAX d256 scope stay in
one chunk.

| 27B, `saragossa bench` | one chunk | 4096 chunks |
|---|---|---|
| footprint peak 32k | 46.0 GB | 30.4 GB |
| prefill 32k | 594 tok/s | 617 tok/s |
| footprint peak 64k | 73 GB | 38.1 GB |

The synthetic oracle (linear layer dk128 + gated attention 16/2 d256, 1100 tokens
in 3 chunks) is bit-exact; the serve AR greedy texts are identical at 8k, 16k and
32k.

### Prefix extension and NAX gated delta (October 25, 2026)

Extending a cached prefix goes through the same resident prefill: the prefix KV
is copied back to the GPU, the linear state advances in place, and only the suffix
rows are read back. Serve AR, prefix of about 10k tokens,
`x-saragossa-prefill-ms`:

| suffix | row-wise extension | resident prefill |
|---|---|---|
| 4-16 | 271-309 ms | 280-306 ms |
| 32 | 372 ms | 342 ms |
| 128 | 591 ms | 450 ms |
| 550 | 2,200 ms | 1,444 ms |
| 3,537 | 12,447 ms | 5,667 ms |

Default threshold at 32 tokens (`SARAGOSSA_RUST_PREFIX_EXTEND_RESIDENT_MIN`).
Greedy texts identical to the cold prefill on 2 extended prompts out of 3; the
third flips on a near-tie (margin 0.0045 logit, logit gap ~0.007 between paths).
The MTP serve path is not concerned: its `decoder-longest-prefix` cache only
accepts an entry that is a whole prefix of the prompt.

The gated delta recurrence of the linear prefill uses the MLX kernel
`gated_delta_fused_nax` (assets/gated_delta_nax.metal): prefill 32k 588-598 →
630-651 tok/s, serve TTFT 32k 55.8 → 52.2 s, naive oracle 3.8e-4. AR greedy texts
identical at 16k and 32k; at 8k, divergence at character 1,775 out of 1,783.

### DFlash 2 tree verification (November 1, 2026, estimated, discarded)

Trace `SARAGOSSA_RUST_DFLASH_TREE_TRACE`: at each turn, the top-16 candidates per
row and the lattice of selector scores (`DFlashSelector::transition_scores`).
Best-first trees on the sum of the selector's conditional log-softmaxes, budget B
nodes excluding the anchor, truth = greedy trajectory; chain control = exact
observed acceptance. Code/prose prompts 4k/32k, 400 tokens, 104-133 turns each;
production chain at 8 drafts (9 rows).

| Case | Chain (tok/turn) | B = 8 | B = 15 | B = 24 | Top-16 oracle |
|---|---|---|---|---|---|
| code 4k | 3.83 | +11% | +22% | +30% | +74% |
| prose 4k | 2.96 | +14% | +26% | +31% | +87% |
| code 32k | 3.51 | +11% | +20% | +28% | +73% |
| prose 32k | 3.36 | +9% | +21% | +27% | +79% |

Cost of the resident verification (`verify_rows_cost_bench_real_model`, median of 8,
ms): 9 rows 62.2 with linear captures / 59.3 without at 4k (63.9 / 60.6 at 32k),
13 rows 64.3 (65.7), 16 rows 67.3 (68.4), 17 rows 97 (103-113), 25 rows 105
(114-122), 33 rows 134. The 17th row opens a second skinny tile (groups of 16). At
the best point (B = 15, 16 rows), the budget left for the overheads specific to the
tree (ancestor mask, tree gated-delta scan, KV compaction) is −1 to +2 ms per turn
for +15% tok/s. Verdict: discarded. The per-node gated-delta states (151 MB each)
are not the bottleneck: a tree WY transform (TreeWY, arXiv 2608.20961) keeps only
the pseudo-values and rebuilds the accepted state. The ceiling comes from the cost
of the rows and the bounded acceptance gain.

### DFlash 2 tree verification implemented (November 2, 2026, B = 8 by default)

`SARAGOSSA_RUST_DFLASH_TREE=B` (B ≤ 15, 0 = chain; absent = B = 8 when the model
supports it, chain otherwise) takes up the estimate above with the cost
measurement that was missing: at B = 8 the tree keeps the 9 rows of the chain, the
specific overhead is the per-path rollback at each turn (+0.2 ms), the CPU
construction (0.05 ms) and the KV compaction. The "discarded" verdict concerned B
= 15; B = 8 costs the same verification as the chain.

Implementation: best-first builder (`src/decoder/resident/dflash_tree.rs`),
ancestor-masked row-wise attention with RoPE at base + depth (flash, 2-pass, NAX),
conv k4 and gated-delta scan per parent, 16-row SSM journal and per-path replay, KV
compaction of the accepted rows, drafter context gathered along the path.
Configurations without a tree variant (quantized KV, sliding layers, V norm, bf16
SSM, B > 15, tree trace): the default tree falls back to the chain with a
diagnostic; an explicit or invalid value is refused before the loop. Oracles: tree
kernels bit-identical to the chain kernels on each path, attention vs f64 (gap
1.3e-8, NAX 1.6e-6), degenerate chain bit-identical to the historical path, tokens
= AR for B = 1..15.

Pairwise flag 0 against 8, same binary, ABBA, 3 pairs, 400 greedy tokens, texts
identical everywhere (decode median, tok/s):

| Case | Chain | Tree B = 8 | Gain per pair | Median |
|---|---|---|---|---|
| code 4k | 49.6 | 57.0 | +14.6 / +15.9 / +14.9% | +14.9% |
| prose 4k | 38.8 | 45.8 | +20.1 / +12.4 / +21.5% | +20.1% |
| code 32k | 45.0 | 50.8 | +15.5 / +12.9 / +12.0% | +12.9% |
| prose 32k | 43.1 | 48.4 | +14.3 / +12.3 / +13.5% | +13.5% |

B = 12 (13 rows) adds ~5.5 ms of verification for a throughput close to B = 8 (one
run). Tree B = 8 by default as soon as the DFlash drafter is loaded (the drafter
stays opt-in through `SARAGOSSA_RUST_DFLASH_DRAFT_DIR`).

Against the MTP default, same binary, ABBA, 3 pairs, 300 greedy tokens, texts
identical on the 18 pairs (decode median, tok/s):

| Case | Tree B = 8 | MTP | Median gap |
|---|---|---|---|
| code 4k | 57.4 | 47.2 | +23.2% |
| prose 4k | 48.5 | 43.7 | +11.5% |
| code 32k | 52.3 | 41.3 | +28.0% |
| prose 32k | 48.7 | 41.9 | +16.5% |
| code 64k | 36.4 | 31.0 | +17.6% |
| prose 64k | 47.2 | 34.8 | +35.2% |

The chain lost against MTP on prose 4k (−5%) and code 65k (−6%); the tree wins
everywhere. Serve integrity matrix (MTP, chain, tree; streamed or not, max_tokens
1/2/9/300, Anthropic, two concurrent requests): identical outputs.

### SSM captures as a pseudo-value journal (November 1, 2026, opt-in)

`SARAGOSSA_RUST_LINEAR_CAPTURE_JOURNAL=1`: the fused scan of the row-wise
verification writes the input state and a delta/k/decay journal (chain form of
ReplaySSM and TreeWY) instead of 8 full states per layer; the rollback replays the
accepted state, bit-identical to the captures (test
`..._seq_capture_dk128_matches_step_loop_states`). 9-row verification at 4k: 62.6
→ 59.8 ms (the cost of the captures disappears). Pairwise flag 0/1, same binary,
ABBA, 3 pairs, 400 greedy tokens, texts identical everywhere: DFlash code 4k
+1.8%, prose 4k +0.1%, code 32k +2.1% (decode medians); MTP −1.0 / −0.7 / +0.1%
(most of its verifications have only one capture, outside the journal). Stays
opt-in: gain under the 2% threshold outside DFlash code.

### Dense multi-stream decode (November 2, 2026, opt-in)

`SARAGOSSA_RUST_LIGHTBATCH_MULTI=1`: the light-batch decodes N sequences of the
hybrid dense model (Qwen3.8-27B) in one command buffer per step; norms,
projections, dense tail and lm_head batched over N rows, RoPE/KV/attention and
conv/SSM per stream (scratch namespaces per slot). Harness
`SARAGOSSA_RUST_LIGHTBATCH_ACCEPTANCE=1`
\+ `SARAGOSSA_RUST_LIGHTBATCH_STREAMS=N`, 4k, 200 tokens:

| N | ms/step | aggregate tok/s | gain vs solo |
|---|---|---|---|
| 1 | 32.0 | 31.2 | ×0.99 |
| 2 | 43.2 | 46.3 | ×1.47 |
| 4 | 72.4 | 55.3 | ×1.78 |
| 8 | 80.9 | 98.9 | ×3.20 |

Tokens identical to solo for each stream (N = 2, 4, 8, default and
`SARAGOSSA_RUST_QMM_SKINNY=0`), 5 → 1 transitions with non-contiguous ends
conforming. N = 3-4 lands on the replicated qmv (2-row qmm2, skinny from 5):
`SARAGOSSA_RUST_QMM_SKINNY_MIN_BATCH=3` gives 66 → 64 ms at N = 4; a qmm4 kernel
remains to be written. Serve does not use this path yet (single-threaded).

### DFlash against MTP by context (November 2, 2026, pairwise)

Main #95, same binary, 3 ABBA pairs per case, 300 greedy tokens, prefix cache off;
DFlash and MTP texts identical everywhere. Decode throughput (tok/s):

| Case | Context | DFlash | MTP | Gap (median of pairs) |
|---|---|---|---|---|
| code | 3.9k | 50.3 | 46.2 | +7.3% |
| prose | 3.8k | 42.5 | 43.6 | −5.1% |
| code | 32k | 44.2 | 39.7 | +11.4% |
| prose | 29k | 42.1 | 38.6 | +9.5% |
| prose | 57k | 41.7 | 34.0 | +22.7% |
| code | 65k | 28.8 | 30.4 | −5.6% |

All pairs of a given case go the same way. At 64k, the DFlash turn costs ~80 ms in
code as in prose (`SARAGOSSA_RUST_DFLASH_PROFILE=1`); only the acceptance differs
(2.3 against 3.3 tokens per turn). The gap therefore depends on the content, not on
the context length: a rule by context length has no basis. With a configured
drafter (`SARAGOSSA_RUST_DFLASH_DRAFT_DIR`), DFlash gains +6.7% on average over
these six cases (4 gains of +7 to +23%, 2 losses of 5-6%): the current behavior is
kept. A switch on acceptance would recover the losses, but its re-prefill is
expensive at long context without a prefix cache.

### Sampled DFlash, chain and tree (November 3, 2026, default)

`SARAGOSSA_RUST_DFLASH_SAMPLED` (default 1 since November 3, 0 to go back to the MTP head) routes requests at
temperature > 0 to the DFlash drafter when the AR's GPU sampler can draw their
parameters (top_k from 1 to 32, or top_k = 0 and top_p = 1); otherwise they keep
the MTP head. The `Sample` verification head draws each row on the GPU with the
AR's sampler (Gumbel or top-k/top-p) and the randomness of the token it would
produce: the row at depth d of a turn opened after `n` tokens draws with the draw
state `n + d` (`rng_state_for_draw`). The greedy traversal, unchanged, descends to
the child equal to the draw; a leaf, a rejection or an accepted stop token gives the
`pending`.

Exactness: the tree of a turn only depends on the tokens already committed, and
the node visited at depth d is fixed by the draws of index < n + d before draw n +
d is read; this draw therefore follows p(· | prefix), as in the AR. With identical
logits, the output is that of sampled AR with the same seed, stops included (the
independence of the SplitMix64 randomness remains a modeling assumption, not a
proven property). The probability of continuing under a node is p(S \ stops) for its
children S, the maximum for a fixed tree. SpecInfer's recursive rejection (residual
(p − q)+) would assume children drawn from q: on the deterministic children of the
best-first it biases the distribution (negative control).
The MTP switch stays refused at T > 0: it would replay randomness already consumed.

Oracles: strict identity with AR on a synthetic target (stop token, stop sequence,
callback and limit mid-turn, chain and B = 1 to 15, root rejections, deep
acceptances, leaf bonus and non-first children covered), χ² of the joint
distribution of the first 3 tokens over 100,000 seeds (180 for 204 dof in full
distribution, 13 for 13 dof in top-k 3 / top-p 0.9, threshold 300), SpecInfer
negative control χ² = 31,752, row-wise sampler equal to the isolated sampler and
to the CPU (repeated depths, sentinels). Real model
(`dflash_sampled_matches_ar_real_model`): at T = 0.05 chain and tree = AR; at T =
0.7, top-p 0.9, top-k 20, 24 seeds × 32 tokens on code and prose, **96/96
trajectories identical to AR** (chain and tree B = 8), identity required by the
test (a gap fails with the probabilities of the two tokens under the AR and the
uniform of the draw). Draft acceptance: code 606/724 (chain) and 613/690 (tree),
prose 337/744 and 385/712. Stops on production inputs
(`dflash_sampled_stops_match_ar_real_model`, chain and tree, 2 seeds × 95 cases:
stop token at each of the 24 positions, two-token stop sequence at each position,
callback and limit at each length): returned and emitted tokens identical to
sampled AR. The row-wise sampler is verified in serial and concurrent encoder under
the production barrier scope.

Pairwise same binary, T = 0.7, top-p 0.9, top-k 20, 400 tokens (stop tokens
ignored), prefix cache off, 3 rounds of order MTC / CTM / MTC, seed = round. M =
sampled MTP (default), T = tree B = 8, C = chain. Medians (decode tok/s, tokens per
turn or per MTP cycle) and median gain per round:

| Case | M | C | T | T/M | C/M | T/C | tokens/turn M · C · T |
|---|---|---|---|---|---|---|---|
| code 4k | 33.2 | 45.2 | 51.5 | +54.9% | +30.7% | +10.3% | 2.21 · 3.42 · 3.85 |
| prose 4k | 31.6 | 37.5 | 43.5 | +38.3% | +19.4% | +15.8% | 2.03 · 2.84 · 3.23 |
| code 32k | 29.9 | 42.6 | 47.9 | +69.7% | +50.7% | +17.4% | 2.16 · 3.45 · 3.77 |
| prose 32k | 29.2 | 38.7 | 45.2 | +53.1% | +35.1% | +13.4% | 2.03 · 3.13 · 3.57 |

The three rounds of each case go the same way. Verification per turn: 65-66 ms
(tree, 9 rows) against 67-68 ms (full-block chain) at 4k, 67-71 against 72 ms at
32k. The MTP arm is not coupled by seed to the other two (it consumes randomness for
its drafts, the acceptance and the residual): its texts differ, those of C and T
follow the AR. With top-k 20, sampled MTP goes through the (token, probability) pair distribution
(CPU sort of the vocabulary per row) and barely exceeds AR (~32 tok/s, not
remeasured here): part of the T/M gap comes from this path.

Measurements for the switch to default (November 3, same binary, `main` 7069020):

- **Gumbel** (top-k 0, top-p 1, T = 0.7), same protocol, 3 rounds M T / T M / M T:
  the tree keeps the advantage without MTP's top-k path. The text of T at round 1 is
  that of sampled AR with the same seed on all four cases.

| Case | M (tok/s) | T (tok/s) | median T/M |
|---|---|---|---|
| code 4k | 41.0-46.8 | 51.4-60.1 | +32.3% |
| prose 4k | 42.2-44.2 | 43.5-50.6 | +6.5% |
| code 32k | 36.6-40.2 | 46.7-64.6 | +29.7% |
| prose 32k | 37.0-37.6 | 42.8-48.1 | +22.8% |

- **`serve`** (short chat prompts and 4k code, 300 tokens, T = 0.7, serve seed 0,
  two passes AR / MTP / DFlash then the reverse): the 22 DFlash responses, streamed
  or not, `stop` included, are those of the AR. Mean wall-clock throughput (prefill
  included) DFlash against MTP: top-k 20 from +4% (prose + `stop`) to +131% (short
  code); Gumbel from −10% (short prose + `stop`) and −7% (short prose) to +56%
  (short code). Short prose remains the weak case, as in greedy where the tree is
  already the default.

The flag therefore goes to default as soon as a drafter is configured;
`SARAGOSSA_RUST_DFLASH_SAMPLED=0` gives sampled decoding back to the MTP head.

## Row-wise MoE verification and lookup without an MTP head (Qwen3.6-35B-A3B)

November 2, Qwen3.6-35B-A3B 4-bit (mlx-community, no MTP head in the weights),
context 4096, median wall-clock time (`verify_rows_cost_bench_real_model`). The
`FullMoe` layers go row-wise under `SARAGOSSA_RUST_MOE_VERIFY_ROWS=1` (oracle R
rows against R single-row steps, rollback included: green, no near-tie). The coop
tail on tensor cores (trial flag since removed) is slower and drifts beyond 5e-3
relative: discarded.

Reading the table: the sequential column is a synthetic measurement. Without
captures, the bench truncates the KV between two repetitions but does not restore
the linear states, which advance at each repetition: inputs and MoE routing drift,
this is not a controlled comparison. The row-wise column restores a coherent prefix
through captures (one accepted token per repetition); ρ(R) is relative to the
one-row step measured under the same conditions.

| R | sequential (ms) | row-wise (ms) | ρ(R) | MoE tail only (ms) |
|---:|---:|---:|---:|---:|
| 1 | 7.93 | 7.97 | 1.00 | 3.63 |
| 2 | 15.60 | 14.60 | 1.83 | 8.54 |
| 3 | 23.17 | 14.69 | 1.84 | 9.30 |
| 4 | 30.61 | 16.32 | 2.05 | 10.45 |
| 5 | 38.12 | 19.76 | 2.48 | 12.15 |
| 9 | 68.80 | 24.35 | 3.05 | 15.81 |

- The jump from 1 to 2 rows comes mostly from the row-wise MoE tail (+4.9 ms over
  40 layers); beyond that, a row costs ≈ 1.1 ms of MoE, close to the bandwidth of
  the 8 experts. The captures, the row-wise attention and the linear scan do not
  explain the jump (ablations without notable effect).
- Expert overlap (prefill router on the AR output, 400 tokens): 3.1 to 3.7 experts
  out of 8 in common between consecutive tokens (1.8 on T6), against 0.25 for
  uniform routing; distinct experts over 9 tokens = 0.51 to 0.69 times the uniform.
  The per-slot gather does not benefit from it.
- MTP: no-go as it stands (ρ(2) = 1.83 > 1.30, ρ(3) = 1.84 > 1.55). See the
  November 3 section: ρ(2) = 1.26, ρ(3) = 1.36 since.
- Lookup without an MTP head (`SARAGOSSA_RUST_LOOKUP_GREEDY=n`, opt-in, pipelined
  decode interrupted as soon as a proposal exists), ABBA 3 pairs against AR greedy,
  400 tokens, outputs identical to AR:

| drafts | T0 | T1 | T2 | T6 | T7 |
|---:|---:|---:|---:|---:|---:|
| 2 | −1.6% | +1.1% | +0.1% | +19.6% | −1.5% |
| 8 | −2.4% | +2.1% | 0.0% | +87.0% | −2.5% |

## Row-wise MoE verification: tail modeled on the single-row path (November 3, 2026)

Qwen3.6-35B-A3B 4-bit, context 4096, `verify_rows_cost_bench_real_model` with
captures, `SARAGOSSA_RUST_MOE_VERIFY_ROWS=1`. Medians of 3 alternating launches
base (main 7069020) / branch, same bench binary, trace off:

| R | base (ms) | base ρ | branch (ms) | branch ρ |
|---:|---:|---:|---:|---:|
| 1 | 7.96 | 1.00 | 8.01 | 1.00 |
| 2 | 14.58 | 1.83 | 10.07 | 1.26 |
| 3 | 14.72 | 1.85 | 10.90 | 1.36 |
| 4 | 16.35 | 2.05 | 12.39 | 1.55 |
| 5 | 19.80 | 2.49 | 14.46 | 1.81 |
| 9 | 24.35 | 3.06 | 18.78 | 2.34 |

T(1) is unchanged (gap within the ±0.05 ms noise): the gain in ρ does not come from
the denominator. The level-2 tail also serves, by default, the 30 `LinearMoe` layers
of every row-wise verification (they go through the row-wise path under
`SARAGOSSA_RUST_PREFILL_MOE_ROWS`, default ON); `SARAGOSSA_RUST_MOE_VERIFY_TAIL=0`
restores the old path. The concatenated projection of the linear layers follows
`SARAGOSSA_RUST_LINEAR_FULL_CONCAT`, which also switches off the single-row path. On
real code (`SARAGOSSA_RUST_VERIFY_ROWS_BENCH_TEXT=1`, one launch), T(2) = 9.98 ms and
T(9) = 19.21 ms, against 13.78 and 23.84 ms with the old tail
(`SARAGOSSA_RUST_MOE_VERIFY_TAIL=0`).

Effect by step (R=2, then R=9, same binary):

- Top-k: `topk_softmax_rows_f32` did the whole 8/256 top-k of a row on a single
  thread. A row-wise copy of `topk8_softmax_256` (one threadgroup per row) brings
  T(2) from 14.57 to 11.15 ms and T(9) from 24.07 to 20.31 ms.
- Single-row structure: shared gate+up+SwiGLU in one dispatch (x grid of the
  single-row kernel) and shared output added in the grouped combine, or 8
  dispatches per layer instead of 11. T(2) goes from 11.15 to 10.75 ms, T(9) from
  20.31 to 19.71 ms. The x grid rereads the shared weights per row, but beats
  qmm2/skinny at all measured sizes (R=9: 19.68 against 20.23 ms): no useful cap,
  `SARAGOSSA_RUST_MOE_VERIFY_SHARED_FUSED_MAX_ROWS` = 16.
- Linear layers: the input projection launched four row-wise matmuls (qkv, z,
  beta, gate, two of which have 32 outputs). The concatenated projection of the
  single-row path reduces it to one. T(2) goes from 10.76 to 10.05 ms.
- Expert dedup across rows: discarded. The free gate (routed gathers only, 40
  layers, synthetic weights of the 35B shape) gives 2.03 ms when both rows ask for
  the same experts, 2.60 ms for distinct experts, 1.55 ms for one row. The cache
  already absorbs part of the duplicates. An "owner" kernel (first global slot of
  the expert, which computes all its slots) is slower everywhere: 2.23 ms at full
  overlap, 2.80 ms with no overlap at R=2; 6.74 and 13.62 ms (against 5.56 and
  9.32) at R=9. Fewer active threadgroups and the owner scan cost more than the
  rereads it avoids. It is removed.

Oracles: the top-k, shared gate+up and row-wise combine kernels are bit-for-bit
equal to their single-row kernel (M5), the combine also to the old two-dispatch
combine. The whole tail is not bit-for-bit equal to the single-row step (router,
scalar gate and shared down go through row-wise matmuls): the real oracle covers
it, at 5e-3 relative. The real oracle `moe_verify_rows_match_single_rows_real_model`,
reinforced (exact counts, pass with captures compared, row-wise relaunch after
rollback, no near-tie tolerated), is green without near-ties. Greedy lookup stays
identical to AR (`lookup_greedy_matches_ar_real_model`). The dense 27B MTP oracles
(`mtp_stop_sequences_match_ar_real_model`,
`mtp_sampled_matches_ar_at_low_temperature_real_model`), which go through the same
row-wise linear projection, are green.

Breakdown by stage (ablation `SARAGOSSA_RUST_VERIFY_SKIP`, active only in the
verification bench: each stage replaced by a copy of its input; GPU counters at
dispatch boundaries are not available on M5). The stages are not exactly additive
(gap ≤ 0.2 ms):

| stage (ms) | R=1 before | R=2 before | R=1 after | R=2 after |
|---|---:|---:|---:|---:|
| MoE tail, 40 layers | 3.70 | 8.56 | 3.70 | 4.75 |
| of which the 10 full layers | 0.85 | 2.12 | 0.87 | 1.20 |
| linear attention, 30 layers (captures included) | 1.97 | 3.42 | 2.03 | 2.83 |
| full attention, 10 layers | 1.42 | 1.70 | 1.44 | 1.67 |
| lm_head + argmax | 0.41 | 0.48 | 0.41 | 0.53 |
| rest (embedding, norms, submission, readback) | 0.44 | 0.51 | 0.45 | 0.48 |
| measured total | 7.97 | 14.58 | 7.98 | 10.09 |

The margin left under ρ(2) = 1.30 is 0.3 ms. The non-MoE part at R=2 is 5.34 ms
against 4.28 at R=1 (+1.06 ms). It breaks down as follows:

- linear attention, +0.80 ms, of which 0.32 ms of captures;
- full attention, +0.23 ms;
- the head, +0.12 ms: the lm_head is read once in qmm2, then comes a two-dispatch
  argmax per row.

The MoE tail stays at +1.05 ms for one more row, about the traffic of the 8
additional experts.

End to end, greedy lookup without an MTP head (`SARAGOSSA_RUST_LOOKUP_GREEDY=8`,
`SARAGOSSA_RUST_MOE_VERIFY_ROWS=1`), `lookup_greedy_abba_vs_ar_real_model`, prompts
`models/pairwise/prompts6.json`, 400 tokens, ABBA 3 pairs against AR in the same
process, outputs identical to AR everywhere. Median gains against AR, and median
decode throughput (tok/s):

| case | base 7069020 | branch | AR base / branch | lookup base / branch |
|---|---:|---:|---:|---:|
| T0 | −2.5% | −1.9% | 151.4 / 150.4 | 148.6 / 148.6 |
| T1 | +2.2% | +2.8% | 151.0 / 149.8 | 154.4 / 154.0 |
| T2 | −0.1% | +0.1% | 146.4 / 145.4 | 146.4 / 145.6 |
| T6 | +87.0% | +92.5% | 148.6 / 145.8 | 278.0 / 281.9 |
| T7 | −2.6% | −2.4% | 134.0 / 129.2 | 130.6 / 126.2 |

The verification gain shows where lookup proposes (T6). On prose, lookup rarely
proposes: the loss of about 2% (T0, T7) comes from the loop itself (interrupted
pipelined decode), not from the cost of a verification. The AR gaps between the two
binaries (up to 4.8 tok/s on T7) are noise between processes: AR takes no modified
path. `SARAGOSSA_RUST_MOE_VERIFY_ROWS` therefore stays OFF by default. With lookup
active, the branch still regresses against `=0` (AR) on T0 and T7.

## Stop sequences on the speculative path (November 2, 2026)

Requests with `stop`, and Anthropic with tools (`</tool_call>` added), now go
through MTP or DFlash instead of AR: `supports_options` no longer requires an empty
list. The MTP core sweeps the committed tokens of each turn once, DFlash tests each
emitted token (chain and tree); the output is that of AR, sequence included,
nothing is emitted beyond it. The DFlash → MTP switch stays off with sequences, and
the D1 GPU block stays closed to them. The MTP statistics count the whole turn,
accepted drafts after the sequence included; DFlash stops counting at the stop. A
text stop is tokenized alone: if the model writes it with a different split, the
stop on ids misses; the serve text filter removes it and also stops the decode,
streamed or not (solo AR and MTP, batch), hence identical content and usage between
the two modes. A client cancellation returns the output up to the last emitted
token.

CLI measurement (`--stop`, new), 27B 4-bit, 28-token code prompt, 300 tokens max,
`--stop "Invalid semantic version"`: identical stop at 252 tokens on the three
paths, 3 passes. Decode: AR 29.4 / 32.3 / 32.3 tok/s, MTP 53.1 / 56.7 / 55.3,
DFlash (`SARAGOSSA_RUST_DFLASH_DRAFT_DIR`) 75.5 / 79.6 / 69.5.

Manual serve pass (same model, `--preload`, greedy), MTP, AR
(`SARAGOSSA_RUST_MTP_DECODE=0`) and DFlash: chat with `stop`, non-streamed and
streamed, identical content on the three paths and between the two modes, sequence
removed, `finish_reason = "stop"`, 252 tokens, decode 5.1 s (MTP), 8.1 s (AR), 3.3 s
(DFlash). Anthropic with a tool: `tool_use` `get_weather` with the complete
`{"city":"Paris","unit":"celsius"}`, `stop_reason = "tool_use"`, `stop_sequence =
null`, no text after the closing, streamed or not, identical on the three paths; 19
tokens, decode 0.37 s (MTP), 0.61 s (AR), 0.21 s (DFlash), `decode_path=mtp` outside
AR.

No regression without stop, same prompt, 300 tokens, 5 ABBA blocks (A = main
54d42f9, B = branch), decode tok/s: A 53.9 / 53.0 / 49.9 / 52.2 / 50.7 / 52.3 /
51.0 / 54.4 / 54.3 / 49.8 (median 52.3), B 47.2 / 47.6 / 52.2 / 52.4 / 51.4 / 50.8
/ 52.6 / 54.5 / 52.1 / 50.3 (median 51.8). Gaps per block −11%, +3%, 0%, +3%, −4%:
noise of ±5% outside the first block, same work (125 adaptive steps, 82 deep, on
both binaries). The path without a sequence does only one empty-list test per turn.

Tail: at 300 tokens without stop the decode drops to 53 tok/s against 56 at 252 (41
tok/s measured once, not reproduced). The last 48 tokens (end of the format string
then `parts[0].parse`) take 26 adaptive steps, 1.85 tokens per step against 2.55 over
the first 252: lower acceptance, not a cost of the path.

## Official MTP head on the 35B-A3B (November 3, 2026)

Qwen3.6-35B-A3B 4-bit (mlx-community, no `mtp.*`) with the official Qwen MTP head
(19 bf16 tensors, MoE with 256 experts and a shared expert), explicitly designated
by `SARAGOSSA_RUST_MTP_SIDECAR=<file>`. The file stays outside the model directory,
and the override never falls back to local detection. The head is quantized at load
time in affine gs64: experts and shared expert in u4, `fc` and attention in u8,
router and shared gate in u8. The norms of the official checkpoint are read as `1 +
weight`. The resident path encodes the layer through the trunk's `FullMoe`
single-row tail, and the fused D1/D2 cycles now accept an MoE trunk under the
row-wise MoE verification, active by default when an MoE MTP head is loaded
(`SARAGOSSA_RUST_MOE_VERIFY_ROWS=0` switches it off). Since E7 (below), serve, the
CLI and the REPL load the head when the flag designates it. Recommended path:
`<35B>/mtp-official/mtp.safetensors`, a subfolder, so that the trunk loader does
not pick the file up as a shard.

Three defects found along the way, fixed:

- The MTP head (27B included) carried `rope_frequency_dim = head_dim` instead of the
  rotated `rope_dims`. The CPU forward and the history seeding computed their
  frequencies over 256 dimensions instead of 64, and diverged from the resident
  draft. On the 35B, the draft agreement goes from 0.794
  to 0.850; on the 27B, the acceptance rises from 92.3 to 94.2% in D1 (T1).
- In the fused cycles, the verify leases were taken after the head was encoded. On
  the 35B, 2 × 2048 = q_dim, hence the same size class: a slot still being written
  by the MTP layer of the same command buffer received the CPU upload of row 0.
- The draft row was read without the Qwen bf16 recast of the AR. With the u4
  embedding, the bonus and the KV of the position drifted (divergence at the 231st
  token on T1).

Gates, in order:

| gate | criterion | result |
|---|---|---|
| G0 format/numerics | finite tensors, RMS within a ratio of [¼, 4] with trunk layer 39, u4 quantization error < 0.15, u8 < 0.02 | green: ratios from 0.81 to 1.55, u8 ≤ 0.007, u4 ≤ 0.105 |
| G0 quality | top-1 agreement of the f32 draft with AR ≥ 0.5 | 0.850 over 1200 positions (T1 0.94, T2 0.83, T7 0.78) |
| G1 quantization | loss ≤ 2 points, paired flips | u4 everywhere: −1.5 point (37 lost, 19 gained); fc and attention in u8: 0.849 against 0.850 (10 lost, 9 gained) |
| G2 GPU/CPU | median cosine ≥ 0.999, gap ≤ 2e-2 outside router near-ties (8th/9th gap < 2e-2, ≤ 33%), identical argmax | cosine 0.99997, max gap 1.05e-2, 38 of 160 positions in near-tie, no argmax flip |
| G2 outputs | AR == MTP in D1, D2 and adaptive on the 5 prompts; fused paths enabled; rejections and rollback exercised; stops, budgets, sampled at T = 0.05 | green: `Hidden`/`Embedding`/`Overlap` counters > 0 (PW07, PW14, PW15), tests `mtp_d1_resident_hidden_*`, `mtp_committed_two_row_*`, `mtp_stop_sequences_*`, `mtp_sampled_*` and seeding on the 35B |
| G3 27B | tests green, throughput ±2% | 7 oracles green; T1 200 tokens, 2 × 3 pairs: D1/AR 1.476 → 1.449, adaptive/AR 1.562 → 1.598 |
| G4 greedy | geometric mean ≥ 1.10 on T0, T1, T6, no prompt < 0.97 | green (table below) |
| G5 sampled | ≥ 1.05 on T0, T1, T6 | **red**: 0.94 to 0.99 |

Greedy, ABBA 6 pairs forward then 6 backward (12 per case) against AR
(`row:PW06`), same process, outputs identical to AR on each pass. Budgets of 400
tokens, except T6 (320) and T7 (256), where AR stops earlier. Mean ratio of the
pairs, with the bootstrap 95% CI:

| prompt | AR tok/s | D1 (PW00) | D2 (PW02) | adaptive (PW03) | adaptive + hidden/embedding/overlap (PW15) |
|---|---:|---:|---:|---:|---:|
| T0 | 151.2 | 1.267 [1.264; 1.269] | 1.399 [1.356; 1.439] | 1.401 [1.383; 1.416] | 1.404 [1.388; 1.418] |
| T1 | 151.4 | 1.197 [1.174; 1.220] | 1.368 [1.330; 1.412] | 1.356 [1.321; 1.394] | 1.364 [1.332; 1.398] |
| T2 | 146.9 | 1.178 [1.177; 1.179] | 1.228 [1.190; 1.263] | 1.183 [1.167; 1.200] | 1.193 [1.177; 1.209] |
| T6 | 148.9 | 1.282 [1.273; 1.286] | 1.605 [1.603; 1.606] | 1.604 [1.602; 1.606] | 1.577 [1.547; 1.604] |
| T7 | 132.3 | 1.116 [1.112; 1.119] | 1.189 [1.182; 1.195] | 1.172 [1.162; 1.181] | 1.177 [1.161; 1.193] |

Acceptance by depth (accepted / proposed). a2 is conditional on the acceptance of
the first draft:

| prompt | D1 a1 | D2 a1 | D2 a2 | adaptive a1 | adaptive a2 |
|---|---:|---:|---:|---:|---:|
| T0 | 0.956 | 0.893 | 0.866 | 0.920 | 0.888 |
| T1 | 0.923 | 0.931 | 0.896 | 0.930 | 0.896 |
| T2 | 0.818 | 0.818 | 0.659 | 0.799 | 0.778 |
| T6 | 1.000 | 1.000 | 0.991 | 1.000 | 0.991 |
| T7 | 0.766 | 0.821 | 0.713 | 0.800 | 0.756 |

Fixed D2 is the best setting everywhere. Adaptive comes close except on T2, where
it stays in D1 too often. Geometric mean T0/T1/T6: 1.45 in D2 and 1.45 in adaptive.

Sampled (bench `mtp_moe_sampled_bench_vs_ar`, T = 0.7, top-p 0.95, D2, 6 pairs, 400
tokens): median ratios of 0.939 (T0), 0.951 (T1) and 0.987 (T6), for an acceptance
of 90 to 97%. Sampled AR only reaches 79 tok/s against 150 in greedy: the draw over
248,320 tokens dominates the step, and MTP pays for it at every accepted token. G5
is negative: sampled MoE is not exposed. The guard `serve::mtp::sampled_for` sends
it back to AR in the routing, without an environment variable.

### E7 exposure: serve, CLI and REPL in greedy

An MoE trunk enables MTP only when `SARAGOSSA_RUST_MTP_SIDECAR` designates the
detected head (`serve::mtp::active_for`); MoE sidecars detected on their own are
not exposed. Sampled requests stay on AR (`serve::mtp::sampled_for`). Related fix:
the CLI MTP warm-up left a prompt prefix in the cache. The real run then did a
prefix extension instead of the AR cold prefill, and diverged from AR on T1
(near-tie). The cache is now cleared after the warm-up.

CLI, greedy D2 (`SARAGOSSA_RUST_MTP_ADAPTIVE_DEPTH=0`) against AR (no head), 3 ABBA
pairs, 400 tokens. The 6 outputs of each prompt are identical (md5). Median decode
and peak physical footprint (`/usr/bin/time -l`, "peak memory footprint"):

| prompt | AR tok/s | MTP D2 tok/s | ratio | AR peak (GB) | AR + head peak (GB) |
|---|---:|---:|---:|---:|---:|
| T0 | 153.0 | 224.1 | 1.46 | 21.20 | 24.39 |
| T1 | 151.8 | 231.5 | 1.52 | 21.22 | 24.41 |
| T6 | 148.2 | 295.3 | 1.99 | 21.42 | 24.99 |

T6 stops at EOS around 365 tokens. The CLI ratio exceeds that of the harness
(1.60): CLI timing counts the first token differently.

Serve (`--preload`, Unix socket), same binary, AR (`SARAGOSSA_RUST_MTP_DECODE=0`)
against MTP. The 14 cases are identical to AR (text, `finish_reason`, usage):

| case | result |
|---|---|
| non-streamed chat, max_tokens 1, 2, 9 and 300 | identical; `mtp` path |
| streamed chat, max_tokens 1, 2, 9 and 300 | identical; `mtp` path |
| `stop` (`"return"`), non-streamed and streamed | identical, stop at 134 tokens |
| Anthropic `/v1/messages`, non-streamed and streamed | identical, 300 tokens |
| sampled (T = 0.7; sent `seed` ignored, effective serve seed 0) | identical to AR, `ar` path |
| 5078-token context, 32 generated | identical; decode 250 ms (AR) against 200 ms (MTP) |

Physical footprint after the 5078-token request (`footprint_bytes` of the serve
log): 22.84 GB in AR against 26.52 GB with the head (+3.67 GB). In the CLI, the
peak overhead was +3.2 GB. The next section attributes and reduces this overhead.

### Head footprint (November 3, 2026)

Attribution by `phys_footprint` (Mach `task_vm_info`) sampled at each CLI step
(trunk loaded, sidecar read, experts quantized, head loaded, warm-ups, generation),
plus `vmmap -summary` at the end of loading. T1, 400 tokens, D2. Overhead against AR
without a head, in GB:

| item | before | after |
|---|---:|---:|
| sidecar read whole (`std::fs::read`, 1.69 GB bf16), block freed but kept by malloc | 1.69 | 0.08 |
| CPU copy of the quantized weights (`u32` codes, f32 scales and minimums) and quantization temporaries, kept by malloc | 0.83 | ≈ 0.25 |
| GPU weights of the head (u4 experts ≈ 0.45, u8 linears ≈ 0.04) | 0.49 | 0.49 |
| MTP decode scratch | 0.12 | 0.12 |
| **total at peak (`/usr/bin/time -l`)** | **3.19** | **0.95** |

The first item becomes the header and the small tensors: the buffer has the size of
the file, but the pages of the experts are never touched (lazy zero pages from
`calloc`). Each expert is reread from the file when it is quantized. The second
item comes from malloc keeping freed blocks in the footprint: `vmmap` shows +494 MB
of `MALLOC_SMALL (empty)` and +404 MB of `MALLOC_LARGE (empty)` after loading, and
`malloc_zone_pressure_relief` returns none of it. Freeing the CPU copy is therefore
not enough: the experts are quantized directly into contiguous shared `MTLBuffer`s
(`quantize_experts_into_metal`), which `contiguous_metal_expert_stacks` serves
without a copy. The linears (fc, attention, shared expert, router) go single-copy
from `with_mtp_sidecar`, which the head missed because it arrives after the trunk's
`enable_single_copy_weights`. The codes are those of the CPU quantization, with
scales and minimums rounded to bf16, as the kernels already read them (test
`metal_experts_match_cpu_quantization_in_bf16`). The head's CPU forward therefore
reads the same scales as the GPU: the G2 gate goes from a median cosine of 0.99997
(max gap 1.05e-2) to 1.000000 (1.0e-3), with no argmax flip; G1 does not change
(0.849, 10 lost, 9 gained). The CPU remainder consists of the per-expert f32
temporaries and the linears, which AR then reuses.

ABBA (A = main 527ecbf, B = fix), 2 passes each, peak footprint in GB. Outputs are
identical between AR, MTP before and MTP after (md5):

| case | AR | MTP before | MTP after | overhead before → after |
|---|---:|---:|---:|---:|
| CLI T0, 400 tokens | 21.20 | 24.39 | 22.15 | +3.19 → +0.95 |
| CLI T1, 400 tokens | 21.22 | 24.41 | 22.17 | +3.19 → +0.95 |
| CLI T6, 424-token prompt | 21.42 | 24.98 | 22.75 | +3.56 → +1.33 |
| serve, 5078 tokens, steady state | 22.84 | 26.07 | 23.80 | +3.23 → +0.96 |
| serve, 5078 tokens, peak | 22.87 | 26.21 | 23.96 | +3.34 → +1.08 |
| serve, 5079 tokens, steady state | 22.86 | 26.71 | 24.42 | +3.85 → +1.56 |
| serve, 5079 tokens, peak | 22.88 | 26.81 | 24.56 | +3.94 → +1.69 |

Throughput unchanged within measurement error: MTP D2 decode 231.7 against 230.9
tok/s (T1), 223.3 against 223.0 (T0), 296.7 against 294.8 (T6).

Two items remain beyond the weights:

- T6 (long prompt, `committed` history): +0.3 GB of GPU scratch specific to the
  MTP path (second linear-attn snapshot, history seeding, prefill hidden), not
  attributed buffer by buffer.
- Serve on an odd prompt: the resident prefill splits 5079 tokens into chunks of
  2540 and 2539. The internal scratch buffers (batched linear-attn, row-wise MoE,
  bf16 matmul LHS, NAX attention Q) are indexed by exact length: the second chunk
  allocated one more full set (≈ 0.6 GB). This is not a cost of the head: the CLI
  AR paid the same. Serve AR avoids it because it splits the prompt into blocks for
  its snapshots. Fixed afterwards, see below.

### Scratch of the last prefill chunk (November 4, 2026)

While encoding a chunk shorter than the others, a thread guard
(`enter_scratch_row_capacity`) makes every scratch request that is a multiple of the
chunk's rows look up the entry with the same label at the chunk capacity. If it
exists, the last chunk reuses it, like the layer scratch
(`allocate_prefill_resident_layer_scratch`) sized at the capacity from the start.
Otherwise the request keeps its exact length: a rounded length is never allocated,
and the guard never does worse than without it. False positives therefore fall back
to their exact length: the layer scratch already at capacity (4097 tokens → chunks
of 2049 and 2048), the dequantized weights `qmm_na_wt_bf16`, a one-row chunk. The
kernels always receive the true number of rows and only use the start of the reused
buffers.

ABBA, A = head RAM branch, B = fix, 2 passes each, GB. Answers are identical
between A and B, in AR as in MTP (serve text, CLI md5). 4097 tokens split into
chunks of 2049 and 2048: this is the false positive of the rereads, which the first
version (rounded length allocated) only partly fixed:

| case | A | B | rounded guard (abandoned) |
|---|---:|---:|---:|
| serve AR, 5078 tokens, steady / peak | 22.84 / 22.87 | 22.86 / 22.88 | |
| serve MTP, 5078 tokens, steady / peak | 23.84 / 23.96 | 23.84 / 23.96 | |
| serve AR, 5079 tokens, steady / peak | 22.83 / 22.88 | 22.85 / 22.88 | |
| serve MTP, 5079 tokens, steady / peak | 24.41 / 24.56 | 23.81 / 23.95 | |
| CLI AR, 4097 tokens, peak | 23.01 | 22.53 | 22.85 |
| CLI MTP, 4097 tokens, peak | 24.07 | 23.60 | 23.92 |

On 5079 tokens, the head overhead falls back to +0.96 GB steady state and +1.07 GB
at peak, as on an even prompt.

Reproduction (`$SIDECAR` = `<35B>/mtp-official/mtp.safetensors`, `$PROMPTS` =
`models/pairwise/prompts6.json`):

```bash
# G0 to G2 oracles and sampled bench.
SARAGOSSA_RUST_MTP_VERIFIER_TEST_MODEL=<35B> SARAGOSSA_RUST_MTP_SIDECAR=$SIDECAR \
SARAGOSSA_RUST_MTP_ORACLE_PROMPTS=$PROMPTS \
  cargo test --release --all-features --lib -- --ignored --nocapture \
  --test-threads=1 decoder::mtp_moe_oracles
# Pairwise: env.sh, plus the head.
source models/pairwise/env.sh
SARAGOSSA_RUST_MTP_SIDECAR=$SIDECAR \
SARAGOSSA_RUST_PAIRWISE_IDS=PW00,PW02,PW03,PW15 SARAGOSSA_RUST_PAIRWISE_ACTION=bench \
SARAGOSSA_RUST_PAIRWISE_CONTROL=row:PW06 SARAGOSSA_RUST_PAIRWISE_PAIRS=6 \
  target/release/saragossa --model-dir <35B> --backend metal \
  --prompt "$(jq -r .T1 $PROMPTS)" --max-tokens 400 --temperature 0
```

CLI E7: `SARAGOSSA_RUST_MTP_SIDECAR=$SIDECAR SARAGOSSA_RUST_MTP_ADAPTIVE_DEPTH=0
saragossa --model-dir <35B> --prompt … --max-tokens 400 --temperature 0 --metrics`
(AR: same command without the flag).

The `mtp_d1_resident_hidden_*` tests read process-global profile counters: they run
with `--test-threads=1`.

## DFlash 2 on the 35B-A3B (November 4, 2026, not exposed)

Qwen3.6-35B-A3B 4-bit with the DFlash 2 drafter published for this model: 6 sliding
layers (window 2048), hidden 2048, inter 6144, 8 captures (layers 1, 6, 11, 16, 22,
27, 32, 37), mask 248077, quantized to u4 gs64 as on serve. No code is needed. The
`FullMoe` and `LinearMoe` layers go through the common row-wise attention and scan,
tree variant included, and the prefill with captures is the MoE prefill. Only
condition: the row-wise MoE verification (`SARAGOSSA_RUST_MOE_VERIFY_ROWS`), active
by default with the MTP head. Yet serve and the CLI only load the drafter with this
head. **The path is neither exposed nor enabled by default:** it does not output
exactly the AR tokens (see below).

### Throughput (CLI, greedy, 400 tokens)

`main` 527ecbf, two passes in reverse orders, median of `decode_tok_s`, prefix cache
off, tree requested explicitly (`SARAGOSSA_RUST_DFLASH_TREE=B`, no fallback). This is
not an ABBA: these figures are estimates. MTP D2 =
`SARAGOSSA_RUST_MTP_ADAPTIVE_DEPTH=0`.

| prompt (tokens) | AR | MTP D2 | MTP adaptive | chain | B=2 | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|---|---|---|---|
| T0 (26) | 151.0 | 209.7 | 216.5 | 256.9 | 182.2 | 240.0 | 258.9 | **281.6** | 268.5 |
| T1 (33) | 151.1 | 230.2 | 217.2 | 237.4 | 190.2 | 226.3 | 237.9 | **259.6** | 235.7 |
| T2 (732) | 145.9 | 188.8 | 180.3 | 148.0 | 160.4* | 164.9 | 176.6 | **176.3*** | 166.3* |
| T6 (424) | 148.2 | 295.0 | 295.2 | 375.1 | 199.0 | 269.2 | 341.6 | **385.7** | 355.9 |
| T7 (8297) | 134.3 | 166.7 | 152.0 | 108.5* | 138.7 | 140.5* | 134.8* | **115.0*** | 105.1* |

\* output different from AR.

At B = 8, profile per turn (`SARAGOSSA_RUST_DFLASH_PROFILE=1`):

| prompt | tokens/turn | drafter | verify | rollback | append | total (ms) |
|---|---|---|---|---|---|---|
| T0 | 5.71 | 3.3 | 15.9 | 0.6 | 0.5 | 20.2 |
| T1 | 5.26 | 3.3 | 15.9 | 0.6 | 0.5 | 20.3 |
| T2 | 3.92 | 4.5 | 16.8 | 0.5 | 0.4 | 22.2 |
| T6 | 8.64 | 4.0 | 17.2 | 0.6 | 0.5 | 22.4 |
| T7 | 3.01 | 4.0 | 21.3 | 0.6 | 0.5 | 26.4 |

Verification on T1 by B: 9.8 (B = 2), 12.7 (4), 15.1 (6), 15.9 (8) and 18.7 ms
(10); 16.9 ms for the 9-row chain. The overhead outside verification (drafter,
rollback, append) is 4.4 to 5.6 ms per turn. Acceptance exceeds that of the 27B
drafter (5.3-5.7 tokens per turn on code, against 3.8 on the 27B): B = 8 beats MTP
D2 by +34% (T0), +13% (T1) and +31% (T6). It loses on T2 (−7%) and on the 8k context
(T7, −31%), where the 9-row verification gets heavier and acceptance falls to 3.0.
Geometric mean against MTP D2: 1.05 (1.085 against adaptive MTP). B = 8 is the best
fixed B.

### Gaps with AR: cause

The outputs differ from AR on two prompts, deterministically:

- T7, token 50 (chain, B = 4, 6, 8, 10): AR picks 318 (20.5218), DFlash 11 (20.4675),
  margin 0.054;
- T2, token 250 (B = 2, 8, 10): 9578 against 5724, margin 0.020.

In sampled mode, `dflash_sampled_matches_ar_real_model` fails on prose (chain, seed
2, token 22, draw at 0.007 from the boundary). Code (48 seeds), stops (190 cases),
tree against chain, the CPU loop and `moe_verify_rows_match_single_rows_real_model`
are green.

Attribution on T7 (uncommitted diagnostic tests, context replayed by single-row
steps then a single row-wise verification):

1. **At the contested token, the row-wise verification alone does not flip it.** At
   R = 2 to 9, the verified row differs from the single-row in bits from layer 0.
   The contested logit nevertheless moves by at most 1.5e-5, against a margin of
   0.054. The rollback after a batch of R = 3 to 9 rows, with correct or wrong tail
   tokens, does not move the logit either (≤ 6e-6).
2. **The gap is born 44 tokens earlier, on a single token.** A batch of R ≥ 5 rows
   that contains the generated token of index 6 moves the contested logit to 20.3957
   (margin 0.189, AR flips). Whatever the offset of the batch, the value stays the
   same to within 1e-5. Placed elsewhere, the same batch changes nothing. A 4-row
   batch that contains this token changes nothing either.
3. **Kernel at fault: the skinny u4 affine matmul (R ≥ 5).** A row computed in a
   batch of R rows, compared with the same row at R = 1 (35B shapes, synthetic
   weights), is bit-equal for R = 2 to 4 (replicated qmv, qmm2). From R = 5, 98 to
   99% of the outputs differ, by ~2-3e-6 relative: the skinny kernel reduces in a
   different order (linear projections, o_proj, QKV, shared expert). The u8 routers
   and shared gates stay bit-equal at every R.
4. **Amplification: top-8 routing.** A gap of ~1e-6 is enough to flip a near-tied
   expert choice on this token. Its hidden state, then its KV and the gated-delta
   state, change by an order of magnitude unrelated to rounding, and the effect
   propagates up to token 50. The jump is discrete: the value only depends on the
   presence of this token in a batch of R ≥ 5 rows. The router was not instrumented:
   this explanation is deduced from the jump, not observed.

On T2, the divergence affects the tree (B = 2: 3 rows, B = 8, B = 10) and not the
chain. The same mechanism is likely: bit gap in rows, then routing flip. It is not
localized.

**Risk for MTP D2.** MTP D2 verifies 3 rows: its matmuls are bit-equal to the
single-row. On the other hand, other row-wise kernels (layer 0 from R = 2: norms,
linear scan or MoE tail, not isolated) differ from the single-row in bits. The
amplification mechanism through routing therefore also applies to MTP D2: its
identical outputs on 5 prompts do not prove exactness, and the probability of a flip
per token remains unknown. The dense model (27B) shares the skinny gap, but without
discrete routing, the gap there stays on the order of rounding. It can only flip a
final near-tie of the order of 1e-5.

**Bit-exact fix: possible in principle, not free.** Every row-wise kernel (skinny
matmul and the layer 0 kernels still to be identified) would have to reduce each row
in the exact order of the single-row, as the top-k, the shared gate+up and the
combine already do. For the matmul, the alternative is to verify in replicated qmv
beyond 4 rows, at the price of throughput (skinny is there for ρ(R)). Nothing is
fixed here.

### AR sampler with top-p only

Side measurement (AR without a head, T = 0.7, greedy at 151 tok/s, or 6.62 ms per
token):

| setting | path | tok/s (T0 / T1 / T6) | overhead per token |
|---|---|---|---|
| Gumbel (top-k 0, top-p 1) | GPU, pipelined | 152 / 153 / 151 | ~0 |
| top-k 20, top-p 0.95 | GPU (`sample_topk_topp`) | 139 / 140 / 138 | +0.55 ms |
| top-p 0.95, top-k 0 | `ResidentSampleMode::Readback` | 80 / 80 / 80 | +5.9 ms |

Top-p alone is refused by the GPU sampler (`resident_sampling_on_device`). It reads
back the 248,320 logits in f32 and computes, on the CPU, a softmax, a full sort of
the vocabulary, then the nucleus (`token_distribution_top_k_top_p`). The GPU/CPU
pipeline is broken at every token. This is the source of the 79 tok/s of sampled AR
in the MTP G5 bench. The 35B preset (top-k 20) does not take this path. Leads, not
implemented:

- GPU top-p restricted to the top-K candidates, exact as soon as their mass reaches
  top_p, with a fallback to the current path otherwise;
- failing that, on the CPU, a partial selection (`select_nth_unstable` on a growing
  k) instead of the full sort.

## Limits

- A single machine and three prompts. No guarantee for other inputs.
- GPU temperature, frequency and load not measured.
- Energy per token, hardware cycles, GPU time, RSS and exact memory peak remain
  unknown. They are not recorded as zero.
- Production default values do not change. The experimental code of the variants is
  not included in this document.
