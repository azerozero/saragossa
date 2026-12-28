# Speculative greedy and AR: identity status (5 Nov 2026)

In greedy mode, MTP, DFlash and lookup must produce the same text as AR. For
that, one verified row among R rows must give exactly the bits of the
single-row step.

Before the fixes below, a drift sometimes flipped a top-1/top-2 near-tie:

- 1 request out of 66 on the 27B (competitor bench, 32k prose prompt);
- 2 prompts out of 5 with DFlash on the 35B, an unexposed path (see
  [mtp-pairwise.md](mtp-pairwise.md), "DFlash 2 on the 35B-A3B").

## Qwen 3.x DeltaNet in precise mode

With `SARAGOSSA_RUST_METAL_FAST_MATH=0`, the dk128 batch and tree kernels
now accumulate the four Q/K squares in each lane in solo decode order.
Previously Metal could round the second square first, changing the RMS
inverse and the recurrent state. This affects Qwen 3.x resident prefill
and MTP verification with R ≥ 2, batched prefill and DFlash tree verification.
Flash-Next uses L2 normalization and Olala uses separate kernels.

The change is confined to precise mode. An offline comparison of all 252
compiled function bodies found no change with fast math (the default).
The synthetic two-row 35B regression compares both outputs and the final
convolution and SSM states bit for bit against solo decode.

## Long prefill rounding on Metal

The causal and sliding-window f32 fallbacks for head dimensions up to 256
recompute each score three times. Short and mid store the scaled scores
and normalized weights. The long kernels use the same dot tree and key
order. Lane zero publishes the scaled final sum and normalized weight
through separate threadgroup f32 slots. A barrier separates each store
from its readers. The next reduction waits for all readers before either
slot can be overwritten, saving a trailing barrier in each of the first
two passes. This costs eight extra bytes of threadgroup storage.

On the two-key d128 witness, both long kernels on `8859d7f3` returned
`0x3f05a737` at word 128 against `0x3f05a74f` for short in both modes
(24 ULP). Fast AIR showed a separate multiply and subtract. On device the
first difference was the winning key's shifted score (`0xb6c34000`
versus zero), consistent with contraction during lowering.

On the 64 dense rows common to all three kernels, main (`8859d7f3`)
also diverged in the accumulated V output for both masks. Mid and long
differed at d128 in both math modes and at d256 only in fast mode. At
d256 the scale is exactly 1/16, so score scaling alone cannot explain
the difference. The threadgroup implementation (B) matched short and mid
bit for bit on every sparse and dense case in both modes. Against f64
attention, mean KL over the dense context coordinates was about 1e-16
nats for both main and B.

In the [4096-row ABBA benchmark](gemma4-prefill.md#long-windowed-fallback),
fast-math GPU time changed by the following amounts relative to main.

| Long fallback | d128 | d256 |
| --- | ---: | ---: |
| Causal | −2.5% | −3.7% |
| Windowed | −1.7% | −2.5% |

Separate ablations on main increased time by about 6% for a forced
thread-local score store and reload alone and 2% for the weight alone.
These device measurements preceded the explicit ordering of the last
add and scale in B. Fast AIR shows one f32 add feeding one multiply
in all three passes of both kernels, with no extra barrier.

For a dense accuracy capture, select one math mode with
`SARAGOSSA_TEST_SIBLING_MODE` and give each test a new
`SARAGOSSA_TEST_DENSE_CAPTURE` path. The file contains four row-major
64 × d arrays in little-endian order, first CPU f64 attention and then
short, mid and long f32 outputs. They share the original seeded inputs.
Use absolute error and RMSE on the context vectors. A KL or top-k
comparison over their coordinates is a diagnostic, not a token metric.

The relevant length is the number of query rows in a single dispatch,
after chunking and prefix reuse. Above 2048 rows, Qwen3 4B and 235B can
reach the causal fallback without d128 NAX. Qwen3.5 122B can reach it
when both d256 NAX and Steel are unavailable. The default online kernels cover Qwen3
30B, Qwen3.6 35B and Qwen3.8 27B when acceleration is unavailable.
Flash-Next uses separate attention. [Gemma 4 sliding layers](gemma4-prefill.md#long-windowed-fallback)
reach the windowed fallback directly.

## Current limits

The bf16 qmv kernel with 256-wide blocks (`dense_qmv_rhs_bf16_stage_f32`,
dense BF16 decode) is on by default and bit-identical to the per-row qmv;
`SARAGOSSA_RUST_DENSE_BF16_QMV_STAGE=0` restores the old kernel.

Two kernels that are active by default are not bit-identical to the
single-row step.

| Kernel | When | Why |
|---|---|---|
| skinny u4 matmul | batches of 7 rows and more (5 for u2/u3): DFlash, lookup, MTP with lookup drafts on long prompts (8 rows); u4 batches of 5-6 rows (MTP with 4 drafts and a bonus row) use the exact qmv-T since December 2026 | bf16 hi+lo MMA versus the qmv scalar FMA |
| NAX prefix of row attention | context ≥ 16k, bf16 KV, batches of 2 rows and more | bf16 Q and MMA |

With these default settings, the text stays that of AR, except on a near-tie.
Two settings turn these kernels off:

- `SARAGOSSA_RUST_QMM_SKINNY_MIN_BATCH=32` replaces the skinny kernel with the
  replicated qmv;
- `SARAGOSSA_RUST_VERIFY_ROWS_NAX_GREEDY=0` keeps NAX for sampled decoding
  only.

Cost measured on 3 Nov 2026 (27B, ABBA, M5 Max):

- skinny off: DFlash −49 to −52 %;
- greedy NAX off: DFlash −25 % at 32k and −36 % at 64k, MTP −6 to −9 %.

The layers of the resident prefill of a dense bf16 Qwen LLM (64 rows and
more) now round the activation to bf16 before a one-product GEMM, instead of
hi + lo (19 Nov 2026, [prefill-bf16.md](prefill-bf16.md)). The prefill bits
change. The AR/verification contract does not change: decode, verification,
the MTP head and the drafter stay outside this scope. Against the old GEMM on
the BF16 27B: mean KL of 7e-6 to 3e-5 (max 5.8e-4), top-1 identical at
98.8-100 %, 64-token greedy identical on 8/8 short chunks, 3/4 windows of
2048 tokens (one diverges at the 10th token) and 4/4 of 8192.
`SARAGOSSA_RUST_DENSE_BF16_GEMM_X1=0` restores hi + lo; `=1` forces the
one-product GEMM everywhere, decode and verification included if the M floor
drops below 64.

### Strict mode (`SARAGOSSA_RUST_VERIFY_STRICT=1`, opt-in)

The flag makes greedy verification exact without manual tuning. Within the
greedy scope, it does three things:

- it turns off the NAX row prefix;
- u4 gs64 matmuls of 3 to 16 rows go through the qmv-T instead of the skinny
  kernel;
- the greedy DFlash tree goes to B = 3 nodes when `SARAGOSSA_RUST_DFLASH_TREE`
  is absent; an explicit value keeps priority.

The greedy policy comes from the request (zero temperature), whatever the type
of verification head, including under `SARAGOSSA_RUST_GPU_ARGMAX=0`.

Sampled and AR decoding do not change.

The qmv-T (`affine_qmvt_*`) computes `xt` and `sum` once per row and per
block, then converts the weights once for the R rows. Each row keeps the
canonical contract of the single-row qmv. It comes in two variants:

- device, for `in_dim` ≤ 8192 (gate, up, qkv) and for 16 rows;
- threadgroup, for down (S = 8) and for outputs of at least 65536, including
  the lm_head (S = 16).

Beyond 16 rows, strict mode keeps the replicated qmv: the skinny kernel and
the NA GEMMs are excluded at every width. The qmv-T only engages where the
single-row step takes the fast qmv (`SARAGOSSA_RUST_QMV_FAST`).

Matmul cost at 9 rows (ms):

| Matmul | skinny | qmv-T | replicated qmv |
|---|---|---|---|
| gate 17408×5120 | 0.19 | 0.25 | 0.36 |
| down 5120×17408 | 0.21 | 0.28 | 0.38 |
| lm_head 248320×5120 | 2.1 | 3.9 | 5.7 |

Tree budget choice (27B, DFlash, ABBA, 200 tokens, tok/s):

| Context | fast default (B = 8) | strict B = 8 (qmv-T) | strict B = 3 |
|---|---|---|---|
| 4k | 55.3 / 55.3 | 39.5 / 39.1 | 53.8 / 53.1 |
| 32k | 50.8 / 50.3 | 29.6 / 29.8 | 44.9 / 44.9 |

Historical measurement (5 Nov 2026), when the fast default of the 27B was
B = 8: strict B = 3 lost −4 % at 4k and −12 % at 32k against that default,
strict B = 8 −29 % and −41 %. Since #316, greedy takes B = 3 by default on
quantized targets (see below): this comparison no longer gives the cost of
strict mode, and no cost of strict mode against the new B = 3 default is
documented here. Crossed strict B = 8 / B = 3 measurements:
39.5 / 52.4 at 4k and 30.1 / 45.1 at 32k.

### DFlash tree on a dense bf16 target (21 Nov 2026)

On a target whose MLP keeps its weights in dense bf16, greedy without
`SARAGOSSA_RUST_DFLASH_TREE` takes B = 4 (5 verified rows) instead of 8.
Verification rereads all the bf16 weights (~54 GB on the 27B): it costs one AR
token (~96 ms) as long as the row qmv stays at memory throughput. The bf16 row
qmv keeps one weight row per simdgroup (NR = 1) up to 8 activation rows,
instead of 4; same arithmetic per (row, output) pair, identity checked by
`dense_bf16_qmv_stage_rows_matches_stage_bitwise`.

Verification per turn (BF16 27B, serve, 256 tokens, ms): 3-5 rows ~101-111,
6 rows 113-128, 9 rows ~220. Before the switch to NR = 1, 5 rows cost 155 ms.
Throughput (tok/s, prompts 512 / 4096): B = 3 24.2 / 23.0, B = 4
25.9 / 24.0, B = 5 25.4 / 22.7, B = 8 15.1 / 15.1.

ABBA (main 0af2102 against the branch, 2 × 2 passes per arm): 15.0 → 25.7
tok/s at 512, 15.2 → 24.5 at 4096; 12.6 → 21.9 at 16384 (one pass). Outputs
identical in md5 to AR at the three lengths, MTP included.
`SARAGOSSA_RUST_DFLASH_TREE=8` restores the old budget.

### DFlash tree on a quantized target (21 Nov 2026)

On a quantized target (4-bit 27B, 35B-A3B MoE), greedy without
`SARAGOSSA_RUST_DFLASH_TREE` takes B = 3 (4 verified rows) instead of 8.
At 4 rows verification goes through the exact qmv-T; from 5 on, through the
skinny kernel, which costs ~15 ms more per turn on the 4-bit 27B (verify
40-45 ms at 4 rows, 56-66 ms from 5 to 9 rows), and the added nodes (2.6 →
3.3-3.7 tokens per turn) do not pay it back.

ABBA (serve, 256 tokens, 2 passes per arm, medians in tok/s, B = 8 → B = 3):

| Prompt | 4-bit 27B | 35B-A3B |
|---|---|---|
| 512 | 49.1 → 52.6 | 138.6 → 145.8 |
| 4096 | 51.3 → 50.7 | 136.1 → 151.2 |
| 16384 | 40.5 → 46.1 | 104.0 → 135.2 |

Outputs identical in md5 between the arms and to AR.
`SARAGOSSA_RUST_DFLASH_TREE=8` restores the old budget.

Ruled out, measured on traces of the paths accepted at B = 15 (BF16 and 4-bit
27B, 35B): an adaptive budget based on recent acceptance (window of 2 to 8
turns, step ±1) loses 2 to 6 % against the best fixed budget, since the
acceptance of one turn is not correlated with the previous one
(autocorrelation −0.12 to 0.11, except 0.31 in 4-bit 16k); a budget based on
the selector's confidence gains at most 1.5 % in sample (bf16). The qmv-T
beyond 4 rows (`SARAGOSSA_RUST_QMM_SKINNY_MIN_BATCH=17`) wins at 5 rows but
collapses from 11.

The inverse gated-delta scan (`SARAGOSSA_RUST_LINEAR_INV_DELTA`, opt-in)
remains out of scope: row verification has no inverse variant.

### Bonus row of greedy MTP outside the fused cycle (27 Nov 2026)

The general MTP path (lookup 8 proposals, depths other than 2) did not verify
the row of the last draft in greedy: a fully accepted block then paid a full
decode step for the bonus token (`bonus_next`, 34 ms on the 4-bit 27B). As at
T > 0 since October, the row of the last draft is now verified in the same
block as soon as the resident rollback exists; the bonus is the argmax of that
row, produced by the same row verifier as the other targets.

Profile (`SARAGOSSA_RUST_MTP_STEP_PROFILE=1`, CLI, 256 tokens, 4108-token code
prompt): 55 lookup verifications for 10 fused D2 cycles; before, verify
45.5 ms and `bonus_next` 34.3 ms × 53 (36 % of decode); after, verify 51 ms
and no more `bonus_next`. Single passes (n = 1, no ABBA): 50.3 → 71.1 tok/s
at 4108 tokens, 55.3 → 56.6 at 524; 47.8 at 16395, with no baseline pass at
this length. Ids identical to AR (`SARAGOSSA_RUST_MTP_DECODE=0`) at the three
lengths, f32 and bf16 KV. The gain depends on the lookup frequency, hence on
the prompt: small on prose.

## Fixed

| Source | Demonstrated cause | Fix |
|---|---|---|
| gated-delta scan (y) and rms-gate of the batched linear-attn block | same source as the single-row, but different FMA contraction in fast-math. Real kernels compiled alone: 470/6144 outputs ≠, 0 with `contract(off)` | `#pragma METAL fp contract(off)` in the single-row, row, tree and replay kernels |
| row input norm: concatenated linear-attn, full-attn QKV (MoE, and dense with output gate) | the single-row fuses it into the matmul prologue (`rms_norm_simd` reduction) | mirrored norm (`encode_rms_norm_rows_matching_solo`), under a single predicate shared with the single-row encoder |
| row u4 gs64 matmul (replicated qmv, qmm2) against the single-row qmv and its fused variants | same source, but FMA contraction left to the compiler, different from one kernel to another; norm mirrors without the same contraction as the fused prologues | canonical contract: products in explicit `fma()`, `r = fma(scale, accum, fma(sum, bias, r))`, contraction turned off in the body (see "Canonical u4 gs64 qmv contract") |
| DFlash tree attention (flash and 2-pass) | the row walked the stored positions, skipping non-ancestors. The visible keys therefore landed in other simdgroups and blocks than in the AR step of the path (up to 342/512 outputs ≠) | walk in virtual positions (prefix, then k-th ancestor); kernel and blocks chosen on the path length |

The single-row linear-attn kernels change in the last bit: the AR outputs of
these layers are no longer exactly those of before. On the prose32k-1 case,
the AR text differs from the old one after 834 characters.

### Canonical u4 gs64 qmv contract

Scope: the 15 u4 gs64 kernels of `kernels.metal`:

- unaligned, aligned, residual and `align64` qmv;
- `qmm2` and `qmm8`;
- gather qmv and its tail;
- gate/up+SiLU, simple and gather;
- split QKV;
- rms prologues fused into the qmv and the split QKV;
- o_proj with fused gate;
- fused argmax.

Each computes its products in explicit `fma()` and
`r = fma(scale, accum, fma(sum, bias, r))`, under `#pragma METAL fp
contract(off)` at the top of the body. The row mirrors
`rms_norm_simd_rows_f32` and `rms_norm_simd_u3_rows_f32` carry the same turned
off contraction, as does the reduction block of the u3 and u8 rms prologues
(`sumsq` and `sumsq / dim + eps`).

The oracle `rows_exact_qmv_contract_cpu_oracle` anchors this contract on the
compilations exercised (fast-math, this compiler, this GPU), not beyond:

- per-lane partials equal to an f32 CPU replica;
- their `simd_sum` equal to the intact kernel;
- intact kernel equal to the production pipeline, aligned and unaligned.

`contract(off)` does not turn off fast-math reassociation: it is this test
that guards the order of the sum.

The contract changes the rounding of AR. O3 results (5 Nov 2026, greedy AR,
200 tokens, `main` against the contract): 9 sequences out of 20 differ.

| Model | Identical | Divergence (first differing token) |
|---|---|---|
| 27B | 7/10 | chat-4 (4), code4k-3 (126), prose32k-1 (182) |
| 35B | 4/10 | chat-2 (22), chat-4 (114), chat-6 (163), code4k-2 (6), code4k-3 (80), prose32k-1 (12) |

The observed flips are near-ties between candidates. Examples:

- "on the coast of Blackwood Point" against "on the Isle of Skye";
- "Rust's String Pattern API" against "Rust's `Pattern` API".

No quality regression is demonstrated. The Whisper, TTS, Mimi and speaker
goldens are bit-identical before and after.

Gemma (4-bit models from the local HF cache, 200 greedy tokens, prompts
chat-1, chat-4 and code4k-1): Gemma 3 1B and 4B are identical on the three
prompts. Gemma 4 26B-A4B is identical on two, and code4k-1 flips at token 63.

Throughput (ABBA, 200 tokens, tok/s, two measurements per side):

| Case | `main` | contract |
|---|---|---|
| AR 27B 4k | 31.74 / 31.43 | 31.75 / 31.43 |
| AR 27B 32k | 28.47 / 28.52 | 28.42 / 28.56 |
| AR 35B 4k | 138.3 / 139.0 | 139.5 / 139.8 |
| AR 35B 32k | 116.1 / 116.4 | 116.8 / 116.4 |
| MTP D2 27B 4k | 47.18 / 47.20 | 49.23 / 48.65 |
| MTP D2 27B 32k | 41.03 / 41.26 | 41.49 / 41.54 |
| MTP D2 35B 4k | 166.98 / 166.91 | 170.29 / 169.90 |
| MTP D2 35B 32k | 136.2 / 136.5 | 142.6 / 142.7 |

AR stays within ±1 %. The MTP differences follow the accepted tokens, which
change with the rounding; this is not a kernel gain.

## Oracles and commands

- **O1**, synthetic, kernel by kernel, R = 1..9:
  `src/metal_backend/tests/rows_exact.rs`, plus attention in
  `decode_resident/tests.rs` and `rows_tree_tests.rs`. Each oracle sensitive
  to the skinny kernel runs twice:
  - default settings: listed exceptions, finite and bounded;
  - skinny off: strict equality.

  ```sh
  cargo test --release --all-features --lib -- --ignored \
    metal_backend::tests::rows_exact_ decode_resident::tests::full_attn_rows \
    decode_resident::rows_tree_tests::
  ```

- **O2/O3**, real model (`greedy_identity_states_real_model`). The test
  checks:
  - the tokens of each mode against AR;
  - the states of the verified rows in bits, taken from the production
    entries;
  - the near-tie counter;
  - mandatory coverage: multi-row batches compared for each mode, and a tree
    that really branches.

  The short corpus is versioned. `prose32k-1` is external: the variable
  `SARAGOSSA_RUST_IDENTITY_EXTERNAL_DIR` points to its folder, and the test
  checks its fingerprint. Its budget is at least 200 tokens.

  Strict command:

  ```sh
  SARAGOSSA_REQUIRE_REAL_MODELS=1 \
  SARAGOSSA_RUST_MTP_VERIFIER_TEST_MODEL=<Qwen3.8-27B-4bit> \
  SARAGOSSA_RUST_DFLASH_DRAFT_DIR=<Qwen3.8-27B-DFlash2> \
  SARAGOSSA_RUST_IDENTITY_EXTERNAL_DIR=<folder of prose32k-1.txt> \
  SARAGOSSA_RUST_IDENTITY_PROMPTS=chat-1,chat-2,chat-3,chat-4,chat-5,chat-6,code4k-1,code4k-2,code4k-3,prose32k-1 \
  SARAGOSSA_RUST_IDENTITY_MODES=mtp,mtp-skip,dflash-chaîne,dflash-arbre,dflash-défaut,dflash-cpu \
  SARAGOSSA_RUST_VERIFY_STRICT=1 \
  cargo test --release --all-features --lib -- --ignored --exact \
    decoder::tests::greedy_identity_states_real_model
  ```

  - **In strict mode, the test must pass.** The two manual cut-offs
    (`SARAGOSSA_RUST_QMM_SKINNY_MIN_BATCH=32` and
    `SARAGOSSA_RUST_VERIFY_ROWS_NAX_GREEDY=0`) give the same result, more
    slowly.
  - **With the default settings, it must fail**: the row states of the
    skinny kernel, and of NAX beyond 16k, differ from AR, even when the
    tokens stay identical.
  - On the 35B, the same command is used with
    `SARAGOSSA_RUST_MTP_SIDECAR=<model>/mtp-official/mtp.safetensors`, with no
    drafter, and `SARAGOSSA_RUST_IDENTITY_MODES=mtp`.
  - Lookup mode is requested separately: it verifies only if a proposal
    exists.

## Measured (O2, cut-offs applied)

| Model and mode | States bit-equal to AR |
|---|---|
| 27B MTP, short corpus | 9/9 prompts, also without the cut-offs |
| 27B DFlash chain and tree B = 8 | chain 9/9, tree 3/3 |
| 27B prose32k-1 (32 768 tokens), MTP, 200 tokens | 199/199 rows |
| 35B MTP, short corpus | 9/9 prompts |

The tokens are identical to AR in all these cases.

Under the canonical contract, the replicated qmv and the paired qmm2 are
exact. At 9 rows, the replicated qmv costs about twice the skinny kernel: gate
17408×5120 in 0.36 ms against 0.18 ms, down in 0.38 ms against 0.21 ms.

## Prefix cache: aligned resumes (16 Nov 2026)

Before this fix, a request that extended an entry of the decoder's prefix
cache resumed prefill at the exact length of the previous prompt. The text was
identical to cold prefill except in near-tie cases, which was already noted on
25 October ("Prefix extension and NAX gated delta" in
[mtp-pairwise.md](mtp-pairwise.md)). No bit identity had been established.

Causes demonstrated on the u4ls 27B:

- the NAX gated delta (`gated_delta_fused_nax`, C = 16) splits the recurrence
  into blocks of 16 starting from the beginning of each call. A prefix that is
  not a multiple of 16 shifts all the blocks of the suffix. P = 1040 with
  S = 100 is bit-identical, while P = 1000 or 1037 is not;
- a suffix of fewer than 32 tokens takes the row extension (decode kernels,
  qmv) instead of the prefill GEMMs;
- the balanced chunks of cold prefill beyond 4096 tokens start at arbitrary
  positions (2650 for 5300 tokens).

Prefill attention (BQ = 64 tiles) is not at fault: P = 1040 suffices.

Fix (`SARAGOSSA_RUST_PREFIX_ALIGN`, `runtime_flags::prefix_align_for_model`):

- the chunks of the resident prefill are multiples of 64, and the last one
  has at least 64 rows;
- a prompt of L tokens is computed in two steps: the anchor
  A = ⌊(L − tail) / alignment⌋ × alignment, then the tail. The anchor enters
  the cache for extensions. The full prompt enters it too, for exact hits: its
  state is that of the cold prefill of L, and its insertion does not evict the
  anchor. An extension only restarts from an aligned entry, followed by at
  least one tail. The mechanism applies to AR, committed MTP and DFlash
  (captures and history);
- in serve under AR, the last memoized block boundary leaves a tail.

The alignment is chosen once per decoder, at load
(`CausalDecoder::prefix_resume_align`):

- 64, with a tail of 64, if a trunk projection is a dense bf16 weight eligible
  for the NA GEMM (`can_use_dense_bf16_gemm`). This GEMM changes kernel below
  64 rows, and the qmv then returns other bits;
- 16, with a tail of 32, otherwise. The gated delta and the u4 NA GEMM have no
  other threshold.

An explicit value n (multiple of 16) replaces the automatic choice. The tail
is then max(n, 32), or 64 for a dense bf16 model.
`SARAGOSSA_RUST_PREFIX_ALIGN=0` restores the old behavior.

An invalid value warns once on stderr and keeps the automatic choice.

Limits:

- the automatic choice only looks at the trunk. A dense bf16 MTP sidecar,
  placed on a quantized trunk, is not counted. Its head touches neither the
  trunk's K/V nor its linear state. But the MTP history of a resume may differ
  in bits, and with it the drafts and the width of the verifications. Greedy
  stays that of AR in strict mode; with the default settings, it matches AR except in
  near-tie cases (see "Current limits"). To avoid this, force
  `SARAGOSSA_RUST_PREFIX_ALIGN=64`;
- entries and snapshots predating the fix are not identical to the current
  cold prefill. This is the case for disk snapshots
  (`--prefix-cache-ssd-dir`, `SARAGOSSA_RUST_STATE_SNAPSHOT`) and for entries
  of a serve launched with `=0`: they were computed with unaligned chunks or
  extended to an arbitrary length. An exact hit replays their bits. To regain
  identity, empty these directories after the update.

On the local BF16 27B, the automatic choice gives (64, 64). The 12 pairs go
through the prefix cache and are bit-identical to cold prefill. The extension
primitive shows the effect of a 40-row tail after an aligned prefix: 1.75 on
the final state and 5.5 on the logits (code4k-1). With 64 rows, the gap is
zero.

### Dense bf16 GEMM from one row (measurement, 16 Nov 2026)

The kernel `gemm_nax_bf16_nt_tiled_x2` masks its rows. The diagnostic
`SARAGOSSA_RUST_DENSE_BF16_GEMM_MIN_BATCH=1` therefore gives it all widths.
Measurements on the BF16 27B, M5 Max, load 1.7 to 2.8, 2 passes:

| | floor 64 (default) | floor 1 |
|---|---|---|
| tail of 40 after 1024 (final state) | 1.75 | 0 |
| `greedy_identity_states_real_model`, strict, dflash-défaut, 3 prompts | 0 gap | 0 gap |
| 52-token prefill | 2352-2364 ms | 262-263 ms |
| 524-token prefill | 1245-1267 ms | 1246-1247 ms |
| decode | 7.35-7.39 tok/s | 5.06 tok/s (−31 %) |

The GEMM from one row returns the same bits per row whatever the width. It
keeps the identity between verification and AR, and it speeds up a short
prefill 9 times. It does, however, cost 31 % in decode, hence the floor kept
at 64 and the automatic alignment. Lead: take the GEMM for every prefill pass
and keep the qmv for decode. The alignment of dense bf16 models would then
go to (16, 32).

Measurements (`decoder::prefix_align_tests::prefix_extension_matches_cold_prefill_real_model`,
32 to 48 greedy tokens, texts code4k-1 to code4k-3 and their concatenations):

| | before | alignment 64 | alignment 16 |
|---|---|---|---|
| bit-identical pairs (final state) | 9/27 (aligned P, S ≥ 32) | 30/30, 8/8 beyond 4096 | 39/39, 8/8 |
| max gap final state / logits, unaligned | 0.55 / 1.87 | 0 | 0 |
| gap beyond 4096 tokens (chunks) | 1.06 / 0.88 | 0 | 0 |
| greedy divergences AR, MTP, DFlash | 2/27 per mode, from token 0 | 0 | 0 |

Cost in TTFT (`x-saragossa-prefill-ms`), serve, 6-turn conversation
(53 to 818 tokens, 160 greedy tokens per answer, last turn replayed
identically), u4ls 27B, M5 Max, 2 passes per variant, load < 2.6:

| path | turns 3 to 5 (4-5 in AR) before | after (64) | after (16) | exact hit before | after (64) | after (16) |
|---|---|---|---|---|---|---|
| AR (serve blocks) | 466-530 ms | 429-556 ms | 460-577 ms | 133-135 ms | 426-470 ms | 130-139 ms |
| MTP | 316-369 ms | 474-511 ms | 410-466 ms | 29-30 ms | 212-216 ms | 160 ms |
| DFlash | 347-390 ms | 518-540 ms | 437-488 ms | 59-67 ms | 244-262 ms | 189-196 ms |

The overhead comes mostly from the tail recomputed at each turn (64 to 127
tokens with alignment 64), plus a prefill pass for the anchor. The texts of
the conversation are identical to cold prefill in all variants; without
alignment, this is the case here only for lack of a near-tie.

Since 17 Nov, the full-prompt entry stays in the cache next to its anchor,
and an exact hit resumes from it without recomputing the tail. Measurements
under verified load (< 2 at the start of each run, rechecked after taking the
lock), automatic alignment (16) against `=0`, ABBA:

| path | turns 3 to 5 before | after | exact hit before | after |
|---|---|---|---|---|
| MTP | 294-322 ms | 386-426 ms | 28-29 ms | 30-31 ms |
| DFlash | 326-347 ms | 414-443 ms | 55-62 ms | 55-56 ms |

Real gap without alignment (`=0`), u4ls 27B, 64 greedy tokens, 51 pairs
(code4k-1 to 3, concatenations up to 7023 tokens). No pair is bit-identical:

| | median | max |
|---|---|---|
| final state | 0.058 to 0.075 | 1.06 |
| logits | 0.064 to 0.079 | 1.87 |

4 pairs out of 51 diverge in greedy within the 64 tokens, one of them from the
first token. The divergence is the same in AR, MTP and DFlash. All fall on
cold near-ties: top-1/top-2 margins of 0.012, 0.021, 0.022 and 0.027 logit.

Oracles:

- synthetic, no weights: `prefill_resident_aligned_prefix_matches_cold_nax_linear`
  (NAX gated delta hv32: aligned prefixes and aligned chunks bit-identical,
  unaligned prefix different) and `prefix_cache_aligned_hits_match_cold_prefill`
  (cache hits against cold prefill, all entries aligned), in f32 (alignment
  16) and in dense bf16 (alignment 64, with a control case: a 40-row tail
  differs);
- real model, ignored:

  ```sh
  SARAGOSSA_RUST_PREFIX_ALIGN_MODEL=<Qwen3.8-27B-u4ls> \
  SARAGOSSA_RUST_DFLASH_DRAFT_DIR=<Qwen3.8-27B-DFlash2> \
  SARAGOSSA_RUST_PREFIX_ALIGN_MODES=ar,mtp,dflash \
  cargo test --release --all-features --lib -- --ignored --exact \
    decoder::prefix_align_tests::prefix_extension_matches_cold_prefill_real_model
  ```
