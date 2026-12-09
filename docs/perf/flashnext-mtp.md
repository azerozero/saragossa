# Qwen3.8-Flash-Next: MTP head and exact speculative decoding

Step 6 of the `qwen4_exp` port. It ports the checkpoint's MTP head, wires it
into the resident session and derives a greedy speculative decoding whose
output is **bit-identical** to greedy AR. It then measures what a row-wise
verification (D) would cost before writing its code.

Summary:

- the MTP head, resident, is validated against a CPU reference and against
  transformers (A, B);
- exact speculative decoding with single-row steps (C) is green: identity on
  8 prompts × 3 depths, rollback checked by a state oracle;
- it is **slower than AR** (×0.53 to ×0.84), since verifying R rows costs R
  steps;
- the D profile quantifies the gain of a row-wise verification: ×0.88 at best
  on code at depth 3 under the realistic hypothesis, below the ×1.2
  threshold set before the measurement. **D stops.**

Speculative decoding stays **disabled by default** on Flash-Next. C serves as
the exact base: rollback, MTP history and identity.

## Contract

- **MTP history.** Row `j` holds the pair `(h_j, tok_{j+1})`, where `h_j` is
  the hc residual of the **verified** trunk, taken before the final mixer. It
  carries RoPE position `j`, and its indexer blocks are counted in row
  indices. A global shift is invariant (relative RoPE); only shifts of the
  queries alone or the keys alone are detectable, and the mutations use them.
- **Input** (transcribed from llama.cpp's `graph_mtp`):
  `e = rms(embed(tok))·(1+w_e)`, repeated over the 4 streams;
  `h_s = rms_stream(h)·(1+w_h)`;
  `res_s = fc_embedding·e + fc_hidden·h_s`.
  Then come a QSA + MoE layer in hyper-connection, without PLE, then the head
  mixer and the shared `lm_head`.
- **`1+w` norms** applied only once: the grouped-norm kernel already adds the
  `1`, the head loads the raw weights.
- **Drafts may be inexact**: only the verified output counts.

## A. CPU reference

`src/qwen4_exp/mtp.rs` holds `mtp_input`, `mtp_layer` and `mtp_head`.
`tools/flashnext/oracle_dump.py --mtp` assembles the MTP layer from the
transformers blocks of the trunk and produces `mtp_golden.safetensors` (4095
pairs, 2044 of them in sparse QSA regime).

The test `n2_mtp_head_matches_transformers_blocks` checks the golden's
provenance, the input and the output at 1e-4, four mutations (shifted pairs,
permuted streams, missing gain, doubled gain), and the agreement of the draft
with the trunk (floor ½, measured 49/64).

## B. Resident head

- The `mtp.*` weights are a sidecar indexed after validation; a name
  collision is refused.
- The MTP layer goes through the **same layer encoder** as the trunk
  (`LayerEncoder`). The refactor was proven bit for bit: 8 steps, 2 of them
  in sparse regime, gave the same binary dump before and after.
- One MTP step = one command buffer, with the same failure handling as a
  trunk step.

**N2, GPU against CPU on the golden inputs** (re-anchored row by row):

| gate | threshold | measured |
|---|---|---|
| hc output | 1e-4 | 4.2e-5 |
| indexer scores | 1e-5 | 4.2e-6 |
| head logits KL | 1e-3 | 2.3e-9 |
| output against transformers | 1e-4 | 1.05e-5 |

Eleven mutations all turn red, including:

- wrong expert, wrong block;
- missing or doubled gain;
- QSA queries alone shifted;
- indexer queries alone shifted, judged on the scores gate
  (≥ 2 × 1e-5 over 256 sparse rows) and in a 1024 variant on the selection;
- frozen history.

Memory: the 256k session allocates 14.64 GB of state. The test checks that
the allocation stays under the computed budget; it equals it to within a
hundredth of a GB. It was rerun after adding the 2 KiB snapshot of the MTP
raw keys.
Trunk unchanged: ABBA at 1k, −0.13% [−0.52 ; +0.25].

## C. Exact speculative decoding with single-row steps

One cycle, at depth d:

1. `D_1 = MTP(h_p, y)` on the verified row `p`, then
   `D_i = MTP(h'_{i-1}, D_{i-1})`;
2. `verify([y, D_1 … D_d])`: R = d + 1 single-row steps in **one** command
   buffer, with per-row captures (DeltaNet conv and SSM states, raw indexer
   keys, PLE ring, hc residual);
3. k = longest prefix where `D_i` equals the argmax of the previous row, then
   `accept(k)` restores the state of row k;
4. the MTP history is truncated to `p + 1`, then receives the verified pairs;
   the pending token becomes `a_k`.

Chained drafts write into the ring of raw MTP indexer keys: a snapshot,
taken after the first MTP step of the cycle, is restored by the truncation.

On a recoverable failure in the middle of a cycle (encoding error, including
during the rebuild after `accept`), the MTP history returns to the `p + 1`
verified pairs, raw keys included. The trunk keeps what it committed, and any
resumption goes through a `reset`.

A GPU error, or a failed restore or snapshot copy, instead invalidates the
session: every step and truncation is refused until a successful `reset` or
resumption. The original error is propagated.

Conventions aligned with AR:

- **stop**: as in AR;
- **last emitted token**: never consumed by the trunk. A cycle emits at most
  the remaining budget minus one token.

### Identity (hard gate)

Test `speculative_greedy_matches_ar_bitwise`, commit 3f44595: 2907 s, peak
79.1 GB. It was already green at 4035bc5 (2914 s). On the same binary,
`mtp_failed_raw_restore_poisons_session` checks the invalidation on restore
failure and the rehabilitation by `reset`.

| prompt | d1 | d2 | d3 (tokens per cycle) |
|---|---|---|---|
| golden 64 | 1.92 | 2.63 | 3.27 |
| golden 512 | 1.81 | 2.34 | 2.55 |
| golden 2040 | 1.98 | 2.87 | 3.81 |
| golden 3000 (sparse) | 1.77 | 2.36 | 2.71 |
| wikitext 1024 | 1.86 | 2.52 | 3.11 |
| wikitext 2600 (sparse) | 1.59 | 1.82 | 1.93 |
| code4k-1 | 1.89 | 2.60 | 3.19 |
| code4k-2 | 1.85 | 2.52 | 2.93 |

The 24 outputs are identical to AR, tokens and residuals included. The final
trunk state is too: position, KV, DeltaNet states, indexer and PLE. This
state fingerprint is checked on each of the following edge cases:

- forced rejection: 0 drafts accepted over 63 cycles;
- stop on an accepted draft and on a rejected draft;
- forced full acceptance (drafts = AR tokens), budgets 2 to 8: the
  acceptances per cycle are verified one by one ([0], [1], [2], [3], [3, 0],
  [3, 1], [3, 2]);
- capacity limit, then capacity + 1 (last position);
- depth 0 (delegation to AR);
- budgets 0 to 3.

A depth of `usize::MAX` is refused.

The tokens per cycle sometimes differ by a hundredth from the previous
version. The last cycle is now reduced to `remaining − 2` drafts, so that the
last emitted token is not consumed.

**MTP history oracles.**

- **`D_1`.** The draft `D_1` of each cycle is checked against a sequential
  replay of the AR pairs. No gap over 100 cycles (golden 512) nor over 80
  cycles (code4k-1). This oracle has its limits:
  - the indexer has no effect in dense regime, hence the state oracle that
    follows;
  - the replay follows the same history convention as the tested code;
    acceptance and part A are what validate this convention.
- **State.** The MTP history (KV, pooled keys, raw keys of the current block)
  equals the sequential replay of the AR pairs, in dense regime (golden 512,
  256 tokens) and sparse regime (golden 3000, 64 tokens).
- **Rebuild failure.** A failure is injected at the 2nd pair on an aligned
  prefix (512), then at the 3rd on a prefix congruent to 3 modulo 4 (515).
  In both cases, the history returns to the `|prompt| + 8` clean rows and the
  trunk stops at `|prompt| + 12`. The MTP state then equals the replay.
- **Verification failure.** An encoding failure is injected at cycle 3: the
  MTP history returns to its verified rows.

| mutation | `D_1`, golden 512 | `D_1`, code4k-1 | MTP state, 512 and 3000 |
|---|---|---|---|
| truncation forgotten | 3 gaps | 2 gaps | detected |
| history built on speculative `h` | 4 gaps | 6 gaps | detected |
| raw keys not restored | — | — | detected |

`resident_verify_rows_and_accept_match_ar_bitwise` checks for its part that
`verify` then `accept(k)` leave, for k = 0 to R−1, a state bit-identical to
that of AR (fingerprint of all states), at boundaries 2046 to 2049, under six
mutations.

### Throughput (no gate)

Test `bench_speculative_mono_vs_ar`, M3 Ultra, 256 tokens, 2 repetitions.

| | AR | d1 | d2 | d3 |
|---|---|---|---|---|
| prose (golden 512) | 45.8–46.5 tok/s | ×0.80 | ×0.66 | ×0.53–0.54 |
| code (code4k-1) | 45.2–46.2 tok/s | ×0.83–0.84 | ×0.73 | ×0.66–0.67 |

- AR step: 21.49 ms. MTP step: 3.60 ms. `T_mtp/T_ar = 0.168`, measured on a
  short MTP history (64 rows), where the head's attention is negligible.
  The `lm_head` argmax weighs 2.93 ms of this step.
- Model of one cycle: `gain = n / [ρ(R) + m·T_mtp/T_ar + h]`, where:
  - n: tokens per cycle;
  - m = d + n − 1: MTP steps of the cycle (d drafts, then n − 1 rebuilt
    pairs), i.e. n + 2 at depth 3;
  - h: host cost, dimensionless.

  With single-row steps, ρ(R) = R. The model reproduces C with h ≈ 0: on code
  at depth 3, ×0.66 predicted for ×0.665 measured.

## D. Row-wise verification: profile before code

D would replace the R single-row steps of `verify` by one trunk pass over R
rows, without changing a bit. The gain would come from a single read of the
weights for R rows. Before writing this code, each building block is profiled
in rows with the existing kernels.

### Method

- **Weight matmuls**
  (`profile_rows_matmuls_flash_next_shapes`): real shapes, synthetic weights,
  normal and strict mode, R = 1 to 4.
  - Each command buffer reads distinct copies of the weight (≥ 512 MB, one
    read per copy), to measure from DRAM like decode. A first draft re-read
    the same weight twenty times from the SLC and gave ρ < 1.
  - Warm-up, then minimum of 3 alternating rounds of single-row and batches.
  - The exactness of each row against the single-row step is checked by
    `to_bits()`.
- **Rest of the step** (`profile_resident_decode_after_1k_context`, with
  `SARAGOSSA_FLASH_NEXT_PROFILE=1` and `SARAGOSSA_RUST_DECODE_PROFILE=1`), on
  the real weights after 1k of context:
  - GPU time and dispatches per block;
  - latency of a dispatch followed by a barrier, the share that a row-wise
    kernel keeps only once for R rows;
  - head argmax in rows on the real u6 `lm_head`, against R single-row
    argmaxes.
- **Expert overlap** between consecutive tokens: routing of the long golden,
  48 layers × 4096 positions.

### Model hypotheses, fixed before the re-measurement

The reviews showed that the first measurement read a single GPU buffer for
all the "copies" (cache indexed by `weight_id`). The figures in the following
sections come from the re-measurement (c96e469) and the in situ measurements
(994d9aa). The definitions below were written and committed **before** the
re-measurement, so as not to be adjusted after the fact. The decision rule,
fixed in advance, does not change: D stops if no option exceeds ×1.2 on code
at depth 3 under the realistic hypothesis.

**Formula.** `gain = n / [ρ(R) + m·T_mtp/T_ar + h]`, with:

- n the tokens per cycle measured in C;
- m = d + n − 1 MTP steps per cycle (d drafts, then n − 1 rebuilt pairs),
  i.e. n + 2 at depth 3;
- h = 0, calibrated on C (code d3: predicted ×0.66, measured ×0.665);
- `T_mtp/T_ar` measured in wall-clock time;
- ρ(R) = GPU time of the R rows / GPU time of a single-row step, summed over
  the profile blocks.

Decision on code at depth 3: n = 3.20, R = 4.

**Realistic hypothesis** (each factor is measured, except the rest-of-block
work, which has no amortization for lack of a row-wise kernel):

- **weight matmuls**: strict ρ(R) measured per shape, on distinct weights
  read from DRAM;
- **hc Down**: single-row time of the production split-K, multiplied by the
  ρ(R) of the generic matmul of the same shape (reference: there is no row-wise
  split-K);
- **routed experts**: union of the distinct experts, each read once.
  Factor = `Σ_m N_m · ρ_expert(m) / 10`, where:
  - N_m is the multiplicity measured on the long golden
    (`tools/flashnext/expert_overlap.py`): average number of distinct experts
    serving exactly m of the R rows;
  - ρ_expert(m) is the measured strict ρ of a single expert read for m rows;
  - gate/up and down are weighted by their single-row time;
- **head argmax**: measured ρ(R) of the existing row-wise kernel, on the real
  u6 `lm_head`;
- **rest of each block** (excluding weight matmuls):
  - the latency of a dispatch followed by its barrier, measured on the
    10,240-word copy, is counted once for R rows;
  - the remaining work is multiplied by R;
- **PLE**: × R, sequential.

**Optimistic hypothesis**: like the realistic one, with two assumed,
unmeasured exceptions:

- rest-of-block work × 1.2;
- head argmax by an exact u6 qmv-T, to be written, at the ρ(R) of `q_proj`.

**Lower bound** (ideal row-wise kernels everywhere):

- everything that is not a routed expert is at ρ = 1: single read and free
  compute;
- routed experts at `Σ_m N_m / 10`, i.e. the distinct experts read once.

**Variant** published separately, without entering the decision: the DeltaNet
scan reads its state only once for R rows. The state is 36 layers × 48 heads
× 128 × 128 × 4 bytes = 113 MB, read and written; this is the time subtracted
from the work × R.

**Options:**

- full D;
- sub-vocabulary draft alone: 32k tokens of draft vocabulary, the MTP step's
  `lm_head` scaled by 32,000 / 248,320, acceptance assumed unchanged;
- both.

### Complementary measurements, combination fixed before the measurement

The re-measurement on distinct weights lands at the threshold (×1.19 to ×1.23
depending on the treatment of the scan). This paragraph was written and
committed **before** the two measurements that follow; it says how they
replace the affected items of the realistic hypothesis.

**(1) DeltaNet and MoE in situ.** Real weights of the session after 1k of
context: 36 and 48 distinct layers, hence read from DRAM as in decode. Each
measurement is made on all layers in one command buffer, after a warm-up, at
the minimum of 3.

- **DeltaNet.**
  - `T_dn(1)`: the 36 resident layers
    (`encode_linear_attn_resident_dense_buffers`), on their real states.
  - `M_dn(R)`: the matmuls of these layers (`in_proj_qkv`, `in_proj_z`,
    `out_proj`, `in_proj_a/b`) on R rows, in strict greedy verification, with
    bit exactness against the single-row step.
  - In situ rest = `T_dn(1) − M_dn(1)`: scan, conv, norms, gates. A negative
    rest invalidates the measurement and is published as such.
  - `DeltaNet(R) = M_dn(R) + R × rest`: no row-wise kernel for l2/σ,
    sequential scan.
- **MoE.**
  - `T_moe(R)`: the 48 MoE layers (router, top-k, experts, shared expert) in
    R rows through the existing kernel
    (`encode_moe_shared_buffers_verify_rows`, per-row routing, no union), in
    strict greedy verification, with bit exactness of each row against the
    single-row MoE.
  - If the rows are exact: `MoE(R) = T_moe(R)`.
  - Otherwise: `MoE(R) = T_moe(1) × F_union(R)`, where `F_union` is the
    expert factor defined above (`Σ_m N_m · ρ_expert(m) / 10`, weighted). The
    exactness gap is published.
- **Combination.** Each block keeps its single-row time from the per-block
  profile and takes the measured ratio: DeltaNet × `DeltaNet(R) / T_dn(1)`,
  MoE × `MoE(R) / T_moe(1)`. Hyper-connections, QSA, head and PLE keep the
  realistic items of the re-measurement (commit c96e469).

**(2) Acceptance of a sub-vocabulary draft.**

- **Sub-vocabulary.** V_sub = the 32,000 most frequent tokens, or all seen
  tokens if there are fewer, plus EOS. Corpus: wikitext `corpus32k`,
  `code4k-2`, `code4k-3` and `chat-1` to `chat-6` (`rowsexact` fixtures), all
  distinct from the evaluation prompts.
- **Evaluation.** C at depth 3, 256 tokens:
  - prose: golden 512;
  - code: `code4k-1`, 1024 tokens.

  The drafts are the argmax of the MTP logits restricted to V_sub. Identity
  with AR is still verified.
- **Model.**
  - `n_sub` (measured tokens per cycle) replaces n in the sub-vocabulary
    options, with m = d + n_sub − 1.
  - `T_mtp_sub = T_mtp − T_head × (1 − |V_sub| / V)`, where `T_head` = 2.93 ms
    (measured single-row argmax).

**Decision.** Realistic, code at depth 3, threshold ×1.2, unchanged. If the
best option passes ×1.2 on code but stays below ×1 on prose, D will only be
activatable by opt-in, never by default.

### Weight matmuls (re-measurement, commit c96e469)

Strict mode, synthetic weights at real shapes. Distinct copies, GPU addresses
verified, read from DRAM; minimum of 3 after warm-up. All rows are
bit-exact.

| matmul | shape, bits | ×/step | single-row | GB/s | ρ(2) | ρ(3) | ρ(4) |
|---|---|---|---|---|---|---|---|
| q_proj (q + gate) | 12288×2560 u8 | 12 | 73.0 µs | 458 | 1.01 | 1.26 | 1.46 |
| k/v_proj | 512×2560 u8 | 24 | 8.8 µs | 159 | 0.98 | 1.01 | 1.05 |
| o_proj | 2560×6144 u8 | 12 | 38.5 µs | 434 | 1.00 | 1.36 | 1.63 |
| DeltaNet in_proj_qkv | 10240×2560 u8 | 36 | 63.2 µs | 440 | 1.01 | 1.20 | 1.46 |
| DeltaNet in_proj_z | 6144×2560 u8 | 36 | 40.0 µs | 418 | 0.99 | 1.21 | 1.43 |
| DeltaNet out_proj | 2560×6144 u8 | 36 | 38.8 µs | 431 | 1.01 | 1.37 | 1.66 |
| DeltaNet in_proj_a/b (f32) | 48×2560 | 72 | 7.2 µs | 68 | 1.01 | 1.02 | 1.03 |
| hc Up | 10240×320 u8 | 96 | 12.2 µs | 285 | 1.25 | 1.51 | 1.82 |
| hc Down, generic matmul | 320×10240 u8 | 96 | 25.9 µs | 134 | 0.97 | 0.98 | 1.00 |
| hc Down, production split-K | 320×10240 u8 | 96 | 16.6 µs | 210 | — | — | — |
| expert gate/up | 640×2560 u4 | 960 | 5.4 µs | 170 | 1.85 | 1.70 | 1.77 |
| expert down | 2560×640 u4 | 480 | 5.7 µs | 162 | 1.08 | 1.28 | 1.51 |
| shared gate/up | 640×2560 u8 | 96 | 9.1 µs | 191 | 0.97 | 1.03 | 1.07 |
| shared down | 2560×640 u8 | 48 | 7.1 µs | 247 | 1.07 | 1.25 | 1.36 |
| `index_qk_proj` | 640×2560 u8 | 12 | 9.1 µs | 192 | 0.97 | 1.03 | 1.07 |
| router (f32) | 512×2560 | 48 | 13.0 µs | 403 | 1.08 | 1.13 | 1.32 |

The expert ρ values are for a single expert read for 2, 3 or 4 rows: these are
the `ρ_expert(m)` of the expert factor.

**Expert overlap** (`tools/flashnext/expert_overlap.py`, long golden, 48
layers × 4096 positions). Distinct experts among the top-10 of R consecutive
tokens:

- R = 2: 16.84 out of 20;
- R = 3: 22.67 out of 30;
- R = 4: 27.93 out of 40, with multiplicity N_1 = 19.54, N_2 = 5.55,
  N_3 = 2.00, N_4 = 0.84.

Expert factor at R = 4:

- gate/up 3.47, down 2.94, weighted 3.29;
- union alone (Σ N_m / 10): 2.79.

### Rest of the step

Per-block profile after 1k, over 128 steps: 20.65 ms GPU, 1627 dispatches per
step. A dispatch followed by its barrier costs 0.97 µs (10,240-word copy;
0.92 µs for 1 word, 1.16 µs for 40,960 words). Head argmax in rows on the
real u6 `lm_head`: 2.93 ms single-row, ρ = 1.94, 2.88 and 3.86 for R = 2, 3
and 4, with the same indices. There is no u6 qmv-T: the kernel re-reads the
weights per row.

| block | single-row (ms) | matmuls (micro-bench) | rest | of which latency |
|---|---|---|---|---|
| hyper-connections | 3.41 | 2.77 | 0.65 | 0.47 (480 dispatches) |
| QSA (dense, 1k) | 2.09 | 1.66 | 0.43 | 0.10 (99 dispatches) |
| DeltaNet | 5.07 | 5.63 | **negative** | — |
| MoE, router included | 7.22 | 9.76 | **negative** | — |
| `lm_head` (argmax) | 2.75 | — | — | — |
| PLE and final mixer | 0.12 | — | — | — |

For DeltaNet and the MoE, the isolated matmuls read from DRAM cost more than
the whole block in the step: isolated experts cost more than the fused MoE
kernel, and isolated dispatches more than chained dispatches. The subtraction
therefore gives no rest. Hence the in situ measurements.

### In situ measurements (commit 994d9aa)

Real weights of the session after 1k, all layers in one command buffer,
strict greedy verification.

- **DeltaNet, 36 layers.**
  - Whole layer: 5.499 ms.
  - Matmuls of these layers: 4.609 ms, hence an **in situ rest of 0.890 ms**
    (scan, conv, norms, gates).
  - Matmuls in rows: 4.735 ms (ρ = 1.03) at R = 2, 5.913 ms (ρ = 1.28) at
    R = 3, 7.059 ms (ρ = 1.53) at R = 4.
  - Exact rows.
- **MoE, 48 layers.**
  - Single-row: 6.834 ms.
  - Existing row-wise verification kernel: 20.649 ms (ρ = 3.02) at R = 2,
    23.373 ms (ρ = 3.42) at R = 3, 26.223 ms (ρ = 3.84) at R = 4.
  - Bit-exact rows over the 48 layers.
  - This kernel routes each row without union: from two rows on, it costs
    more than two single-row MoEs.
- **Second pass (commit 4035bc5).**
  - Exactness is published in three classes, with no tolerance on the sign of
    zeros, for all layers and R = 2..4:
    - DeltaNet: 972 projection rows bit-identical, 0 identical up to the sign
      of zeros, 0 different;
    - MoE: 432 rows bit-identical, 0 identical up to the sign of zeros,
      0 different.

    The "exact rows" criterion of e5ef5b6 is therefore strictly met.
  - Measurements redone.
    - DeltaNet: whole layer 5.542 ms, matmuls 4.567 ms at R1 and 7.027 ms at
      R4, hence a rest of 0.975 ms.
    - MoE: 6.905 ms single-row, then ρ = 2.99, 3.40 and 3.78 (26.132 ms) for
      R = 2, 3 and 4.

    With these measurements, applied to the unrounded single-row times of the
    profile (DeltaNet 5.065 ms, MoE 7.215 ms):
    - DeltaNet ×(7.027 + 4 × 0.975) / 5.542 = ×1.972, i.e. 9.99 ms;
    - MoE ×3.785, i.e. 27.31 ms;
    - the other items are unchanged.

    The total gives 57.03 ms, i.e. ρ(4) = 2.76: full D ×0.88, both ×0.83 on
    code. The decision stays computed on the first pass, as agreed; the second
    does not change it.

### Acceptance of a sub-vocabulary draft (commit 994d9aa)

The distinct corpus (41,464 tokens) contains only **5,623 distinct tokens**,
EOS included: V_sub is therefore the set of seen tokens, not 32,000. The
evaluated AR output is covered at 196/256 on code and 134/256 on prose.

| | full drafts | restricted drafts |
|---|---|---|
| code (`code4k-1`), depth 3 | 3.19 tokens per cycle | **2.41** |
| prose (golden 512), depth 3 | 2.55 | 1.71 |

The outputs stay identical to AR. The restricted MTP step is estimated at
`T_mtp_sub = 3.60 − 2.93 × (1 − 5,623 / 248,320) = 0.74 ms`, i.e.
`T_mtp_sub/T_ar = 0.034`.

### Model at R = 4, e5ef5b6 combination applied as is

| block | single-row (ms) | R = 4 realistic (ms) | source |
|---|---|---|---|
| PLE | 0.09 | 0.37 | × R |
| hyper-connections | 3.41 | 4.91 | Up × 1.82, split-K Down × 1.00, latency once, work × 4 |
| DeltaNet | 5.07 | 9.78 | × (7.059 + 4 × 0.890) / 5.499 = × 1.93 |
| QSA | 2.09 | 3.80 | matmuls at strict ρ, latency once, work × 4 |
| MoE | 7.22 | 27.69 | × 26.223 / 6.834 = × 3.84 (exact rows) |
| final mixer | 0.03 | 0.04 | matmuls at strict ρ |
| `lm_head` (argmax) | 2.75 | 10.61 | × 3.86 |
| **total** | **20.65** | **57.20** | **ρ(4) = 2.77** |

**Modeled gain**, realistic. `T_mtp/T_ar = 0.168` and m = d + n − 1 MTP steps
per cycle.

| option | code d3 | prose d3 |
|---|---|---|
| full D (n = 3.20 / 2.55) | **×0.88** | ×0.72 |
| sub-vocabulary draft alone (n_sub = 2.41 / 1.71) | **×0.58** | ×0.41 |
| both | **×0.83** | ×0.59 |
| for reference: current C, measured | ×0.665 | ×0.53 |

**Change of item between db5635c and e5ef5b6, to be declared.**

- In db5635c, the realistic MoE was the union of experts, at the measured
  factor of 3.29. In e5ef5b6, it became the existing row-wise kernel,
  measured (if exact), i.e. ×3.84.
- This change was written after the intermediate model of the re-measurement,
  at the Nov. 7 checkpoint. That model relied only on the c96e469 data, with
  an acceptance assumed unchanged under sub-vocabulary, and gave ×1.23 with a
  zero DeltaNet rest and ×1.19 with the scan state × R.
- This change was therefore written before the in situ measurements, but
  after an intermediate result at the threshold.
- The decision does not depend on this item: under the db5635c definition,
  full D gives ×0.93 and both options ×0.88 (table below). What sinks the
  combined option is the acceptance measured under sub-vocabulary (2.41
  tokens per cycle instead of the assumed 3.20).

**db5635c hypotheses, published as announced**, with the in situ measurements
and the measured acceptance. The decision rests on the first row only.

| hypothesis | ρ(4) | full D, code | both, code | full D, prose | both, prose |
|---|---|---|---|---|---|
| realistic e5ef5b6 (decision) | 2.77 | ×0.88 | ×0.83 | ×0.72 | ×0.59 |
| realistic db5635c (MoE union × 3.29) | 2.58 | ×0.93 | ×0.88 | ×0.76 | ×0.63 |
| optimistic db5635c (work × 1.2, u6 qmv-T, union) | 2.077 | ×1.09 | ×1.08 | ×0.90 | ×0.78 |
| lower bound db5635c (everything at ρ = 1 except experts, Σ N_m / 10) | 1.51 | ×1.34 | ×1.45 | ×1.12 | ×1.05 |
| variant: scan state read once | 2.70 | ×0.90 | ×0.85 | ×0.74 | ×0.60 |
| in situ DeltaNet rest zero (bound on its bias) | 2.61 | ×0.92 | ×0.87 | ×0.76 | ×0.62 |

Construction of the table rows:

- **Lower bound**: the routed experts are taken at 7.92 / 9.76 of the MoE
  block, their share in the micro-bench. They are counted at Σ N_m / 10 =
  2.79, the rest of the block at ρ = 1.
- **Scan variant**: the DeltaNet state (226 MB read and written per step)
  costs 0.527 ms at 430 GB/s, the measured throughput of the DeltaNet
  projections. Read only once for R rows, it saves 3 × 0.527 ms out of
  `R × rest`; the saving goes through the block ratio (× 5.065 / 5.499), like
  the rest.
- **Optimistic**: ρ = 2.077, i.e. ×1.085 for full D with the unrounded
  `T_mtp/T_ar` (3.60 / 21.49), ×1.084 with 0.168. The gains of this table are
  all computed with the unrounded ratio.

- Only the lower bound exceeds ×1.2 on code. It assumes ideal row-wise
  kernels everywhere: single read and free compute, including for the head
  argmax, the scan, attention and the hyper-connections.
- Scenario of an acceptance unchanged under sub-vocabulary (n = 3.20): both
  options give ×1.09 under the realistic hypothesis. This is not a bound. A
  wider mask can reintroduce a better-ranked wrong candidate, and a mask that
  excludes an incorrect argmax can on the contrary improve acceptance.

**Limits of the in situ measurements.**

- **DeltaNet.** The rest (0.89 ms) is an estimate by subtraction, on
  synthetic inputs; the states advance between repetitions.
  - The subtracted matmuls are those of the separate weights (`qkv_z`,
    `beta_gate`, `out_proj`): same bytes, but not necessarily the same
    dispatches as the layer, which may go through the fused concatenations.
  - The micro-bench of the same shapes (5.63 ms) exceeds the in situ
    measurement (4.61 ms): chained dispatches of one command buffer cost less
    than isolated dispatches.
  - A zero rest bounds this bias (row above): ×0.92.
- **MoE.** The four random inputs serve all layers. This is not a replay of
  the activations and routings of four real consecutive tokens. The row-wise
  kernel depends on `SARAGOSSA_RUST_MOE_VERIFY_TAIL` (default 2).
- **Head time.** `T_head` = 2.93 ms is the single-row argmax measured in
  isolation (for `T_mtp_sub`); the `lm_head` block of the profile is 2.75 ms
  in the step.
- **Prose prompt.** Golden 512 is the beginning of
  `docs/perf/mtp-pairwise.md` (golden provenance), distinct from the wikitext
  `corpus32k`.

### Decision

No option exceeds ×1.2 on code at depth 3 under the realistic hypothesis:
**D stops**, according to the rule fixed before the measurement. The "opt-in
only" clause does not apply, since no option passes on code.

- The MoE dominates: in rows, it costs ×3.84 at R = 4 with the existing exact
  kernel, and the union of experts would only bring it down to about ×3.3,
  since only 30% of experts are shared between consecutive tokens.
- The head argmax re-reads the `lm_head` per row (×3.86).
- The in situ DeltaNet rest, 0.89 ms per step, is sequential.
- The sub-vocabulary draft loses more in acceptance (3.19 → 2.41 tokens per
  cycle on code) than it gains on the MTP step. The distinct corpus only
  provided 5,623 tokens. Even with an unchanged acceptance, both options
  would stay at ×1.09.
- C stays in place as the exact base. Speculative decoding stays disabled by
  default on Flash-Next and is reached by no entry point (`serve`, `run`,
  CLI).

## Reproduce

```bash
export SARAGOSSA_QWEN4EXP_DIR=…/Qwen3.8-Flash-Next-MLX-q4e8
export SARAGOSSA_QWEN4EXP_GOLDEN=…/n2_golden_v3
export SARAGOSSA_FLASH_NEXT_CORPUS=…/corpus32k
T=decode_resident::flash_next::tests
cargo test --release --features metal,devtools --lib -- --ignored --nocapture \
  $T::speculative_greedy_matches_ar_bitwise
cargo test --release --features metal,devtools --lib -- --ignored --nocapture \
  $T::bench_speculative_mono_vs_ar
cargo test --release --features metal,devtools --lib -- --ignored --nocapture \
  $T::profile_rows_matmuls_flash_next_shapes
cargo test --release --features metal,devtools --lib -- --ignored --nocapture \
  $T::measure_subvocab_draft_acceptance
python -I tools/flashnext/expert_overlap.py …/n2_golden_v3/long.safetensors
SARAGOSSA_FLASH_NEXT_PROFILE=1 SARAGOSSA_RUST_DECODE_PROFILE=1 \
  cargo test --release --features metal,devtools --lib -- --ignored --nocapture \
  $T::profile_resident_decode_after_1k_context   # blocks, rest, in situ
```

GPU tests run alone on the machine; no throughput measurement is taken during
another GPU load.
