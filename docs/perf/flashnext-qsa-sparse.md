# Qwen3.8-Flash-Next: sparse QSA beyond 2051 tokens (step 5)

Follows the resident decode of step 4 ([flashnext-resident.md](flashnext-resident.md)).
Beyond `budget + compress − 1` visible tokens (2051), the indexer of each QSA
layer discards blocks. The session accepts up to 262 144 tokens and keeps
the canonical KV cache in f32.

## Resident path

Per QSA layer and per token, in the same command buffer as the rest of the
step:

1. `index_qk_proj` (u8) gives 4 queries of 128 and one raw key. The raw key is
   stored at row `position mod 4` of the current block.
2. When the token completes a block, `flash_next_index_pool_f32` computes:
   - the mean of the 4 raw keys;
   - `k_layernorm` (`1 + w` gains);
   - RoPE at the position of the first token of the block.

   The result goes into the pooled key cache `[blocks, 128]`.
3. In sparse mode (more than 512 complete blocks):
   - `q_layernorm` then RoPE of the queries, at the token position;
   - scores `s_b = Σ_h ReLU(q_h·k̄_b)/√128 + 0` over the complete blocks
     (`+ 0` normalizes signed zeros);
   - exact top-512 (`flash_next_index_topk_f32`).
4. **Indexed attention.** Eligible AR and verification rows read selected
   blocks and then the tail `[4·complete, V)` directly from f32 KV in
   pass 1 of two-pass d256 GQA attention. The order matches the gather.
   Set `SARAGOSSA_QWEN4_QSA_INDEXED_AR=0` to restore the compact copy.
   Ineligible steps keep the gather of at most 2051 × 512 × 2 floats
   per layer and token.

### Speculative verification

Batched sparse verification already uses the AR indexed kernel with one
selection and causal tail per query. It saves no further launches on that
path. With `SARAGOSSA_QWEN4_QSA_ROWS=0`, eligible verification queries now
also bypass the gather, saving one dispatch per sparse query per QSA layer.
Setting `SARAGOSSA_QWEN4_QSA_INDEXED_AR=0` selects the existing per-query
core for verification batches that touch the sparse regime. Projections
remain batched. Dense-only batches, prefill, sequential replay and the MTP
head keep their previous paths.

### Sparse prefill

FAST uses one-pass bf16 tensor attention for batched sparse prefill on
Apple family 10 GPUs with 16 query heads, 2 KV heads, d256 and 512 selected
blocks of four tokens. It preserves top-k selection and the f32 KV cache.
The bf16 arithmetic can change attention outputs. Set
`SARAGOSSA_QWEN4_QSA_ONEPASS=0` for the indexed split-K path also used
outside FAST. Disabling one-pass prefill leaves indexed AR unchanged.

#### bf16 KV mirror

The separate one-pass reader is on by default. Set
`SARAGOSSA_QWEN4_QSA_BF16_KV=0` before startup to restore the f32 reader.
On M5 (main 7c997730, 12 ABBA blocks, 2,048 rows) warm prefill ran
×1.032 faster at 4,096 tokens (95 % CI [1.023, 1.043]) and ×1.088 at
32,768 (95 % CI [1.086, 1.090]), with bit-identical output. It requires
the same hardware, shape and FAST settings as one-pass QSA. If the reader
fails to build under the implicit default, prefill warns once and keeps
the f32 reader. The f32 reader converts K and V on each read. The mirror uses the same native bf16 cast once per
element and supplies eight adjacent values per aligned 16-byte pair.
Queries, the indexer, dense attention and the f32 output keep their usual
paths. Decode and verification continue to read the canonical cache.

The first sparse chunk converts all visible K/V, including any restored
prefix. Later chunks convert only appended rows. A single trailing token
uses replay, so it never extends the mirror. If only that token crosses
the dense boundary, prefill allocates no mirror.

The memory guard budgets 2,048 extra bytes per visible token through the
last batched row per full trunk layer, or 80 MiB at 4,096 tokens and 640 MiB
at 32,768 and 5 GiB at 262,144 for ten layers. If the mirror does not fit, the guard retries
the same chunk size with the original f32 reader before evicting cached
buffers or checkpoints. If the required workspace still needs a smaller
chunk, the guard recalculates the mirror budget for that partition.
Prefill releases the mirrors on completion.

On Apple family 10, `qwen4_qsa_onepass_oracle` checks context bits against
the original reader with frozen selections and checks error against the CPU
oracle. `qwen4_qsa_bf16_kv_prefill_identity` checks live selection, prefix
restore and AR logits with local weights. With the switch enabled,
`qwen4_qsa_onepass_32k_microbench` compares the two readers, including the
last chunk's conversions. Use the `kv bf16 mirror` stage alongside sparse
attention in a stage profile. Measure end-to-end TTFT separately.

### Exact top-512

The radix select works in 4 passes of 8 bits, starting from the most
significant byte of the f32 scores (positive or zero).

- On a tie at the threshold, the smallest block index wins.
- Compaction follows the index order.
- Contract: same scores, same selection as the CPU `select_for_query`,
  massive ties included (all-zero scores, 511/512/513 blocks, 65 536 blocks).

### Precise RoPE

The q/k of the QSA attention and the indexer queries go through
`flash_next_rms_norm_rope_f32`.

- The angle is `position·inv_freq` in f32, with precise sin and cos, like the
  CPU `rope_in_place` and transformers.
- Gap to the CPU: gate at 1e-5, measured ≤ 1.2e-7 at all positions up to
  262 143, in d128 as in d256.

The generic arena kernel (`rms_norm_rope_heads_decode_f32`) computes
`position / pow(θ, e)` in fast-math. Its error grows with the position:

| position | relative gap (d128) |
|---|---|
| 2051 | 9e-6 |
| 32 767 | 1.4e-4 |
| 131 071 | 5.7e-4 |
| 262 143 | 1.1e-3 |

This kernel also serves the resident Qwen paths. This branch does not touch
it; a separate effort will measure its effect beyond 32k.
`flash_next_rope_decode_matches_cpu_at_long_positions` keeps the old kernel
as a control.

## Session

- **Validation on open.** It rejects:
  - an attention or indexer head beyond 256 dimensions or not a multiple of
    32;
  - a RoPE wider than the head;
  - a budget that is not a multiple of the compression.
- **Memory.** `session_state_bytes` counts, per QSA layer, the pooled and raw
  keys, plus the compact gather KV, the indexer scratch and the scores.
- **Checkpoints.** `checkpoint` and `restore` cover:
  - the DeltaNet states;
  - the KV lengths;
  - the raw keys of the current block;
  - the PLE ring and context.

  Each checkpoint carries an identifier and an epoch. Restoration is allowed
  only on the same branch, or from the base of the current branch. The
  session is invalidated during restoration.
- **Headless replay** (`replay`). It fills the context without lm_head.
- **No multi-token rollback.** That belongs to the MTP/DFlash step.

## Oracles

### Building blocks (ordinary tests)

| block | oracle | gap |
|---|---|---|
| radix top-512, massive-tie cases | `select_for_query` | identical |
| sparse QSA layer, budget 64, 200 tokens (133 sparse steps) | CPU `qsa` | ≤ 1e-5; a step whose selection is justified by a near-tie skips the output comparison (none in this test) |
| RoPE at 5, 2051, 32k, 131k, 262k, d128 and d256 | `rms_norm_1p` + `rope_in_place` | gate 1e-5, measured ≤ 1.2e-7; the arena kernel, as control, exceeds 1e-4 |

### QSA near-tie rule

A block swap between two selections is justified if each swapped block has a
score within τ of the top-512 threshold, relative to `max(|threshold|, 1)`.
The same unit serves for the margin `(s₅₁₂ − s₅₁₃) / max(|s₅₁₂|, 1)` and for
the score gap.

### Re-anchored torch (CPU, ignored tests)

`oracle_dump.py --long` runs transformers 5.20.2 in f32 on CPU, on the first
4096 tokens of `docs/perf/mtp-pairwise.md` (sha256 `cbbafb0f…`). It exports:

- the routings and router logits of each layer;
- the indexer masks and scores of the 12 QSA layers;
- their full input residuals (`qsa_input`) and their outputs at the frozen
  positions (`qsa_output`);
- the logits at those positions (one in 16, plus the last 64).

The golden is 3.05 GB; generating it takes 21 min and peaks at 64.5 GB.

`n2_long_qsa_layers_anchored_on_transformers` restarts, for each QSA layer,
from the torch input. There is therefore no accumulated drift. Torch experts
are imposed on the torch near-ties, and the torch selection is imposed for
the output.

| gate | tolerance | result (12 layers) |
|---|---|---|
| own routing | equal, or experts swapped within 1e-5 of the torch threshold (step 1 rule) | 1 justified swap |
| indexer scores | 1e-4 relative to `1 + \|torch\|` (step 1 tolerance, kept by the arbitration) | green |
| own selection | equal, or justified at 1e-5 | 4 justified ties |
| layer output | 1e-4 | 4e-7 to 3.2e-6 |

On the torch side, the thresholds remain those of step 1. The finer GPU
thresholds (scores at 1e-5, swaps at 2e-5) apply to the re-anchored GPU
oracle, where both sides share the same inputs.

`n2_long_cpu_chain_matches_transformers_on_4k_tokens` remains a drift check:
the Rust chain of the 48 layers is never re-anchored. The torch selection is
imposed there to follow the same trajectory (step 1 ablation).

- Gates: KL ≤ 1e-3 and identical top-1. Measured: mean KL 2.8e-10, max
  3.4e-8, no differing top-1 over 316 positions.
- The QSA scores drift there up to 2.9e-3 (layer 47), and are reported
  without a gate. Example: at layer 27, query 2873, 8.87899 in Rust against
  8.87795 in torch.

### Resident N2 (GPU against CPU, 4096 tokens)

1. **Native pass, checked up to the first flip.** It is green up to token 313,
   still in dense mode, where the routing of layer 2 flips on a margin of
   3.4e-8 (pair at the threshold).
2. **Re-anchored oracle, strict gate.** Each CPU QSA layer restarts, over the
   whole sequence, from the GPU inputs of the native pass. The GPU selection
   and routing are imposed on it, and its natural choices must justify them.

   | gate | threshold | measured (12 layers) |
   |---|---|---|
   | indexer scores | 1e-5 | 3.0e-6 to 8.1e-6 |
   | selection swaps | justified at 2e-5 | 6, all justified |
   | routing swaps | pair at the threshold, margin ≤ 1e-5 | 1, justified |
   | layer output | 1e-4 | 3.0e-6 to 8.6e-6 |

   - The GPU and CPU scores, computed on the same inputs, differ only by the
     f32 accumulation order (qmv u8 over 2560, then 4 heads × d128): 8.1e-6
     at most.
   - An error ε per score can swap blocks at 2ε from the threshold, hence the
     justification at 2e-5.
   - **Output noise/threshold ratio.** On identical inputs, layer 0 already
     deviates by 1.1e-5: a threshold of 1e-5 would be below the kernel noise.
     The re-anchored QSA layers measure at most 8.6e-6, at least 11 times
     below the 1e-4 threshold, itself ten times below the end-to-end gate
     (1e-3).
   - **Power.** A wrong selection imposed on the GPU in the native pass must
     turn only the selection gate red. Self-test of the output threshold: the
     output captured in the report, scaled by 1 + 2e-4, must turn only the
     output gate red.
3. **End to end, drift check.** The CPU experts are imposed on the near-ties;
   the QSA selection remains the GPU's.
   - Gates:
     - dense mode green, as in step 4;
     - no differing argmax at the routing threshold 1e-6, over the whole
       sequence.
   - Beyond 2051 tokens, KL, argmax, imposed share and score drift are
     published without a selection gate.
   - Why: the score drift reaches 1e-3 on tokens 2051 to 3072, as between the
     CPU and torch. A QSA threshold calibrated at 4 times this drift (4.3e-3)
     would exceed the 1e-4 ceiling, and would impose 91 % of the sparse
     points.

### Resident N2 results (4096 tokens, 196 608 token × layer points)

The test is green in 2438 s, with a memory peak of 93.5 GB.

- **Native pass.** First flip at token 313, layer 2, on a margin of 3.4e-8,
  with a swap limited to the pair at the threshold. Before this flip, the gap
  stays ≤ 6.8e-5 and the KL 7.6e-9.
- **Re-anchored oracle**: green on all 12 layers (table above).
- **Mutations of the re-anchored oracle**, both red as expected:
  - mutated selection (layer 3, last token): 1 unjustified swap, and the
    other gates stay green;
  - output self-test: gap 2.0e-4, above 1e-4, selections intact.
- **End to end**, GPU's own QSA selection:

  | imposed routing ≤ | dense mode | argmax ≠ (4096) | max KL | max gap | imposed routing | QSA selections ≠ | score drift |
  |---|---|---|---|---|---|---|---|
  | 1e-7 | red | 1 | 4.0e-3 | 1.6e-1 | 0.03 % | 1040 | 8.8e-2 |
  | 1e-6 | **green** | **0** | 1.3e-3 | 9.7e-2 | 0.29 % | 178 | 6.0e-2 |
  | 1e-5 | green | 0 | 4.0e-6 | 4.4e-3 | 3.0 % | 75 | 3.7e-3 |

  - Threshold kept for dense mode: 1e-6, as in step 4.
  - The differing QSA selections all fall after 2051, with CPU margins from
    6e-7 to 8e-4. They are published, with no gate.
- **Routing mutations** (tokens 38 and 316, in dense mode): red, as expected.

## Memory up to 256k

`resident_session_allocates_max_capacity` opens a session of 262 144 tokens.
It allocates 13.54 GB excluding weights (of which 1.4 MB at the first step),
equal to the computed budget. Process peak: 89.1 GB, under the 115 GB working
set.

| item | at 256k |
|---|---|
| f32 KV, 12 layers | 12.9 GB |
| pooled and raw keys | 0.4 GB |
| compact KV, scores, selection | < 0.1 GB |
| DeltaNet states and snapshots | 0.24 GB |

A full fill at 256k remains out of reach without a resident prefill:
256k × 20 ms ≈ 85 min of replay.

## Throughput at 32k

Gate: at least 40 tok/s in AR after a context of 32 768 tokens, measured on
the slowest of 3 repetitions (256 greedy steps, throughput = 256 / total
duration, `bench_resident_decode_after_32k_context`, M5 Max). The test fails
below this threshold.

- **Frozen corpus.** wikitext-2-raw-v1, `wiki.test.raw`:
  - zip sha256 `ef7edb56…5a11`, text `173c87a5…dd08`;
  - tokenizer `0997f410…`;
  - ids `1add1dbe…` (33 024 tokens).

  It is passed through `SARAGOSSA_FLASH_NEXT_CORPUS`, with `ids.u32` and
  `provenance.json`.
- **Replay without lm_head.** The context is replayed only once: 658 s, or
  20 ms per token. A checkpoint is taken afterwards, and each repetition
  restarts from it.
- **Probes, every 4096 tokens, on the last QSA layer**:
  - queries recomputed on CPU (norm and RoPE): max gap 1.5e-7;
  - scores at 1e-5;
  - selection identical to `select_for_query`;
  - pooled key of the last block at 1e-5.

| repetition | throughput | median per step | p10 / p90 | max |
|---|---|---|---|---|
| 0 | 43.4 tok/s | 22.94 ms | 22.71 / 23.21 ms | 27.7 ms |
| 1 | 43.5 tok/s | 22.78 ms | 22.56 / 22.99 ms | 30.4 ms |
| 2 | 43.5 tok/s | 22.77 ms | 22.56 / 22.99 ms | 30.3 ms |

**Gate green: 43.4 tok/s** for the slowest. The median step goes from 21.4 ms
at 1k (step 4) to 22.8 ms at 32k. The sparse mode of the 12 layers therefore
costs about 1.4 ms per token: scores over 8192 blocks, top-512 and gather.
Bench memory peak: 78.1 GB.
