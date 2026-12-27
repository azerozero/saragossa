# Qwen3.8-Flash-Next: resident decode ≤ 2051 tokens (stage 4)

Metal "one token = one command buffer" path of `qwen4_exp`
(`src/decode_resident/flash_next/`), in the dense QSA regime. As long as
visibility stays below `budget + compress − 1` (2051 tokens, a value computed
from the config), the indexer keeps all blocks. The sparse regime, beyond
that, is described in [flashnext-qsa-sparse.md](flashnext-qsa-sparse.md)
(stage 5). The existing primitives are reused without the Qwen layer
orchestrator.

## Session contract

- **Validation at open time**, before any allocation. The session refuses:
  - `norm_topk_prob = false`;
  - the SiLU DeltaNet gate;
  - a top-k above 16;
  - a DeltaNet other than d128 / kernel 4;
  - an inconsistent attention or QSA budget.
- **Pinned f32 KV**, independent of `SARAGOSSA_RUST_KV_BF16` and of the
  quantized KV.
- **PLE.** Hashing runs on a clone of the n-gram context. The parallel
  `pread` reads finish before the commit. The context is committed only once
  the step has succeeded.
- **Encoding failure.** The KV lengths and the PLE step are restored. Nothing
  is submitted, so the GPU states stay intact.
- **GPU execution error.** The session is invalidated until the next
  `reset`.
- **`reset`.** The session is invalidated during the restore and becomes
  usable again only after a fully successful one. A failure midway (tested)
  leaves the session refusing the next step.
- **Encoder.** `EncoderEndGuard` closes the encoder on every path.
- **Contents of `reset`.** Restores the initial DeltaNet states (snapshots
  taken at open time), empties the KV and zeroes the PLE.
- **Memory guard at the peak of each stage.** The stages are, in order:
  mixer, lm_head, PLE, each layer, then states and scratch. Each budget
  counts:
  - the resident part: GPU buffers, plus the CPU sources kept alive;
  - the transient part: CPU copies of the affine triplets, with scales and
    biases widened to f32, and the expert stacking buffer.

  The states and scratch budget counts the DeltaNet states twice (live states
  and `reset` snapshots), as well as the executor's internal scratch
  allocated at the first step.

  A test on the N1 fixture checks that a cap equal to the final resident size
  is refused, and that a cap equal to the peak is accepted. The recovery test,
  on the real weights, compares the session's real allocations to the budget:
  own buffers, states, snapshots and KV, plus the device growth at the first
  step. Measured: 241.6 MB allocated, of which 1.5 MB at the first step, for a
  budget of 241.7 MB at a capacity of 16 tokens.

## Building blocks and CPU oracles (ordinary tests)

"Real heads" means the Flash-Next geometries: DeltaNet 16 K / 48 V in d128,
24/2 attention in d256, hc 4 × 2560 of rank 320, 512 experts. Some
projections are reduced to keep the tests fast: hidden 64 for DeltaNet, 1024
for the MoE.

| block | oracle | gap |
|---|---|---|
| Flash-Next DeltaNet (l2 of q/k, unscaled ε, σ gate), real heads, hidden 64 | `naive_flash_next`: outputs and recurrent state | ≤ 1e-5; the Qwen variant deviates by more than 1e-2 |
| hc qmv Down `[320, 10240]` u8, Up `[10240, 320]` u8 align64, shared down 640, lm_head u6 `[248320, 2560]` | dequantized CPU | ≤ 1e-5, route checked |
| MoE 512 experts / top-10, intermediate 640, shared expert, hidden 1024 | CPU (f32 softmax, renormalized top-10) | ≤ 1e-5 |
| forced routing (oracles) | same MoE | natural top-10 forced: bit-identical output; top-9 set + one outside expert: CPU at 1e-5 |
| hyper-connections (mix, injection, combination, final mixer), real dimensions | `GatedResidual` | ≤ 1e-5 |
| PLE: incremental hashing, E4M3 bytes decoded on GPU, ring of 9 columns | `ple` without cache over 14 steps, then reset | ≤ 1e-5 |
| dense QSA attention (interleaved q_proj, RoPE 64, θ = 1e7, f32 KV), real dimensions | `qsa` without cache over 40 steps | ≤ 1e-5; position outside the dense regime refused |

The DeltaNet and QSA oracles accept `SARAGOSSA_FLASH_NEXT_STEPS=2051`: over
2051 positions with a shared input, they stay ≤ 1e-5.

## Resident N2 on the real weights (ignored tests)

`n2_resident_decode_matches_cpu_reference` advances the GPU token by token,
with teacher forcing on the first 2051 tokens of the N2 golden text, against
the cache-free f32 CPU reference. It measures:

- the relative gap per layer and per token;
- the KL and the argmax per token;
- the experts routed by the GPU at each layer (read back in test only).

The prefixes of 64, 256 and 2051 tokens come from a single pass: everything is
causal. Any non-finite value fails the gate. A unit test checks this with a
NaN on a late token.

### Gate

A single near-tie in the router is enough to make the rest of the sequence
diverge in the native chain. The gate is therefore twofold.

1. **Native pass, checked up to the first routing flip.**
   - Why the gate stops at that flip: on a MoE, a router near-tie makes it
     pick another expert. The gap then goes through the recurrent state and
     the KV at every following token. Beyond the first flip, the native chain
     therefore compares two different trajectories, and a gate over the whole
     sequence would be physically untenable there. The correctness of the rest
     of the sequence is carried by the forced pass, gated end to end.
   - Over the whole native sequence: finite outputs and metrics (NaN and
     infinities refused).
   - Before the flip: gap ≤ 1e-3 and identical argmax.
   - The flip falls on a point whose CPU router **probability margin**, at the
     top-10 threshold, is at most 1e-6.
   - The GPU only swaps the pair at the threshold there (k-th ↔ (k+1)-th CPU
     expert).
   - Beyond it, the native pass is a published control.
2. **Forced-routing pass.** At points with a probability margin ≤ threshold,
   the GPU MoE receives the CPU's experts. This goes through
   `force_next_topk`, compiled and enabled only under `cfg(test)`.
   - The chosen threshold is the strictest of {1e-7, 1e-6, 1e-5} that keeps
     the gate green.
   - Conditions at 64, 256 and 2051 tokens:
     - gap ≤ 1e-3 per layer and per token;
     - KL ≤ 1e-3;
     - identical argmax, except near-ties (probability gap ≤ 1e-5);
     - GPU routing identical to the CPU on all non-forced points.

Two **mutations** force a wrong expert, at the point of largest CPU margin, in
the forced pass at the chosen threshold. One falls early (tokens 8 to 63), the
other late (within the 64 tokens after the first native flip). Each must turn
the gate red.

### Results (2051 tokens, 98,448 token × layer points)

Probability margin points:

- ≤ 1e-7: **26**;
- ≤ 1e-6: **293**;
- ≤ 1e-5: **2871**.

| pass | prefix | max gap | max KL | argmax ≠ | tokens > 1e-3 | routing ≠ outside forced points |
|---|---|---|---|---|---|---|
| forced ≤ 1e-7 | 64 | 1.4e-5 | 1.0e-8 | 0 | 0 | 0 |
| forced ≤ 1e-7 | 256 | 2.1e-1 | 1.35e-1 | 1 | 167 | 650: **red** |
| forced ≤ 1e-6 | 64 | 1.4e-5 | 1.0e-8 | 0 | 0 | 0 |
| forced ≤ 1e-6 | 256 | 7.0e-5 | 1.0e-8 | 0 | 0 | 0 |
| forced ≤ 1e-6 | 2051 | 9.1e-4 | 1.0e-8 | 0 | 0 | 0: **green** |
| native (control) | 64 | 1.4e-5 | 1.0e-8 | 0 | 0 | — |
| native (control) | 256 | 2.1e-1 | 1.35e-1 | 1 | 167 | — |
| native (control) | 2051 | 1.25 | 1.35e-1 | 26 | 1962 | — |
| early mutation (token 38, layer 18, margin 8.6e-3) | 46 | 9.4e-2 | 4.2e-3 | — | — | red, as expected |
| late mutation (token 132, layer 22, margin 8.9e-3) | 140 | 1.48e-1 | 1.22e-1 | — | — | red, as expected |

- **Chosen threshold: 1e-6.** At 1e-7, the point at token 89 (margin 2.1e-7)
  is not forced. It flips, and the chain diverges as in native.
- **Native pass: green check.** It stays under 1e-3, with identical argmax,
  up to the first flip, at **token 89, layer 15**. The margin there is
  **2.1e-7**, and the swap is exactly the pair at the threshold.
- **Beyond that flip, control only.** There are 12,480 differing routing
  points, 5998 of them limited to the pair at the threshold. Their inputs are
  already contaminated: the gap goes through the DeltaNet recurrent state and
  the KV of the following layers, then grows with depth. This control proves
  nothing beyond the check above. The correctness of that zone rests on the
  forced pass.
- **Forced pass ≤ 1e-6, gap per layer over 2051 tokens.** It stays around 1e-5
  up to layer 13. It then rises, with jumps at QSA layers 27 and 31, up to
  9.1e-4 (layer 32), then drops back to 3.5e-4 at the output. The block
  oracles with a shared input stay ≤ 1e-5 over 2051 positions, and the MoE and
  the hyper-connections do not depend on the position. The rise therefore
  comes from the amplification, along the chain, of 1e-5 rounding gaps. The KL
  stays at 1e-8 and the argmax identical.

`resident_session_recovers_after_ple_and_encode_failures` injects, at
token 6, a failing n-gram read, then a failing encoding after layer 20. The
session keeps its position. It then gives back, bit for bit, the logits of a
session without failure, then replays the start of the sequence identically
after `reset`. A mutation that removes the KV restoration makes this test
fail.

## Memory

`peak memory footprint` peak of the N2 test binary over 2051 tokens:
**84.5 GB**, across the native and forced passes, the two mutations and the
threshold trials. It includes:

- the GPU weights (~73 GB);
- the CPU reference, one dequantized layer at a time;
- the CPU residuals kept (48 × 2051 × 10240 f32, i.e. 4 GB).

GPU load: 33 to 43 s.

## Throughput

Gate: at least 45 tok/s in AR after a 1024-token context, measured on the
slowest of 3 repetitions (256 greedy steps, throughput = 256 / total
duration, `bench_resident_decode_after_1k_context`, M5 Max). The test fails
below this threshold. Measurements on the machine alone, one GPU measurement
at a time, in ABBA.

| state | median per step | throughput (slowest) |
|---|---|---|
| first version (f984c7a) | 33.7 ms | 29.2 tok/s (gate red) |
| hyper-connections: wide norm, sliced injection (6921e21) | 25.1 ms | 39.3 tok/s |
| wide softmax top-k, bit-exact (3df6dd6) | 24.7 ms | ≈ 40.5 tok/s |
| hyper-connections Down in split-K (501e922) | 21.4 ms | **46.3 tok/s (gate green)** |

Official gate on 501e922: 46.3 / 46.8 / 46.8 tok/s, i.e. 21.6 ms per token for
the slowest. CPU preparation (embedding, PLE) 0.2–0.3 ms and encoding 0.46 ms
per step. Bench memory peak: 76.2 GB.

### Recording one command ahead

By default the CPU records the next command during the previous GPU
submission. Set `SARAGOSSA_QWEN4_ENCODE_AHEAD=0` before first use to restore
serial recording. At most one command waits for completion. Recording binds
buffers and encodes work without submitting it. After completion,
the CPU writes the sampled token's ordinary dequantized embedding into
`h[0]` and fills the PLE slots before committing the next AR command.
Greedy and sampled AR share this recording schedule. Only eligible greedy
steps fold MoE. No additional embedding table is loaded. The weight budget,
prefill partition policy and MTP seed eligibility stay unchanged. A recording
temporarily retains one command buffer and its resource references.

An effective MTP depth of one permits recording a two-row verifier during
the draft when batched verification is eligible. A longer chain can reach
depth one near the budget or capacity limit. Draft readback and the
history snapshot finish before staging and submitting verification.
Suffix proposals, other depths, disabled batched verification and dot4
use the ordinary verifier. DFlash taps, inconsistent trunk KV lengths,
brick profiling and `SARAGOSSA_RUST_DECODE_PROFILE=1` disable recording.
This keeps cancelled encoders out of dispatch counts. A changed session,
capacity, position or reset/restore epoch discards a stale verifier.

Stopping, cancellation and EOS drop unsubmitted work. A successor encoding
failure surfaces only when generation continues. A failed submission
invalidates the session until reset or restore. The last prompt step can
include work recording the first decode command. Its wall time still
belongs to the first token. See [decode measurements](methodology.md#measure-steady-decode)
for `SARAGOSSA_QWEN4_DECODE_TRACE` and the bitwise checks.

### Opt-in hyper-connection fusion

To isolate the earlier fusion, set `SARAGOSSA_QWEN4_HC_DECODE_FUSION=1`
and `SARAGOSSA_QWEN4_HC_BOUNDARY=0` before opening the session.
The earlier fusion defaults off. Row prefill, replay,
verification and the MTP head keep their existing dispatches.

For streams of up to 4096 values, combine writes the residual and the
next site's grouped RMSNorm together. The last layer feeds the final
mixer. PLE changes the residual, so the first mix after PLE always
normalizes it again. The split-K u8 gs64 down projection and f32
injection share a grid while retaining separate partial sums. Other
down projections keep their original dispatches.

The ignored `hc_decode_fusion_` Metal tests compare intermediate bits and
check the fused dispatch counts. The trunk test needs an MTP checkpoint
in `SARAGOSSA_QWEN4EXP_DIR` and comma-separated token IDs in the file
named by `SARAGOSSA_QWEN4_DIAG_IDS`. With 40 layers and one interior PLE
boundary, the expected savings are 79 norms and 80 injections per token.
The profile charges each fused norm to the preceding combine.

### Two-dispatch HC boundaries

The boundary path defaults on. Set `SARAGOSSA_QWEN4_HC_BOUNDARY=0`
before opening the session to disable it. It takes precedence over the
earlier fusion for resident single-token sites and also runs on batched
verification (2–8 rows). Eligible sites have
four streams, (hidden, rank) of (2048, 256) or (2560, 320), u8 gs64
projections and the align64 up kernel. Other sites follow the existing
settings. Set both HC switches to `0` for the separate-dispatch oracle.

Each down group reconstructs one stream's residual and RMS reduction
locally, then projects half the stream. One group per half writes the
residual and normalized row. The second grid reduces down partials in
order, applies SiLU, projects and mixes four streams per column. Separate
tiles in that grid can now overwrite the previous injection. The design
trades repeated RMS and SiLU work for fewer dependent launches.

With 40 layers and one interior PLE, 81 mixes including the final mixer
take 162 dispatches. One extra combine materializes the input to PLE.
The profile charges the final down projection to the trunk, giving 162
trunk dispatches and one final mixer dispatch. This excludes optional
captures. The ignored `hc_boundary_` tests check intermediate bits, site
counts and rollback against the separate kernels.

Verification adds a token axis to both grids. Each row owns its residual,
norm, down and injection partials, low, up and branch input. The first
site and the site after PLE start from a materialized residual. The last
combine writes all pre-mixer residuals before verification captures them.
The 40-layer dispatch count above applies per batch, saving 402 launches
against the separate row kernels. Prefill, sequential replay and the MTP
head keep their previous HC paths.

### Profile per block

`profile_resident_decode_after_1k_context` (devtools):

- `SARAGOSSA_FLASH_NEXT_PROFILE=1` gives one encoder per block, with
  timestamps at the stage boundaries (the only mode on the M5 Max);
- `SARAGOSSA_RUST_DECODE_PROFILE=1` counts the dispatches (1600 per step).

The encoder boundaries inflate the small blocks: the breakdown is for
prioritizing, wall time is read from the gate.

| block (profiled steps) | f984c7a | 501e922 |
|---|---|---|
| hyper-connections | 13.80 ms | 3.45 ms |
| MoE (router included) | 9.34 ms | 7.22 ms |
| DeltaNet | 4.98 ms | 5.05 ms |
| lm_head | 2.72 ms | 2.75 ms |
| QSA | 1.93 ms | 1.95 ms |
| GPU total | 32.9 ms | 20.6 ms |

The devtools test `profile_qwen4_row_prefill` with
`SARAGOSSA_FLASH_NEXT_PROFILE=2` splits each row-prefill brick into named
stages: HC norm/down/inject/up/mix/combine, DeltaNet projections/scan/state
update, QSA projections/indexing/attention, and MoE router/experts/combine.
Resident decode and single-token replay also name HC and MoE stages;
their DeltaNet and QSA drivers retain explicitly merged decode labels.
Fallback and cooperative paths keep their merged labels. Each stage reports
summed GPU ms/token and encoders/step. Dispatches/step additionally require
`SARAGOSSA_RUST_DECODE_PROFILE=1`.

In mode 2, the GPU total marked `(sum)` adds all encoder durations.
The 1K and long-context decode tables show each brick's share of that sum.
Use **union** for each brick's sampled occupancy. It counts concurrent
encoders within the brick once. **Overlap with other bricks** is the part
of that union shared with at least one other brick, counted once even
when three bricks overlap. Brick unions can therefore still add up to more
than the **GPU step wall**, which runs from the earliest valid begin to
the latest valid end in each step, including idle gaps. The report averages
these spans over completed steps and divides their sum by the token count
for ms/token. Inter-step gaps are excluded.

Each mode 2 measurement lists overlap warnings below its header, once per
affected brick when its summed encoder time exceeds its union and once for
the whole step when the sum of brick unions exceeds the GPU step wall.
Each warning shows both values in ms/step and appears only if
the excess is greater than both 2% of the reference (union or wall) and
1 µs per completed step.

The stage marker `[overlaps another stage]` means at least one interval
overlapped a different (brick, stage) pair for a positive duration.
Invalid pairs retain their encoder and dispatch counts but contribute no
time. The host wall includes work outside the sampled encoders, and splitting
encoders can itself change GPU scheduling.

Mode 2 allows 32,768 timestamp samples per chunk across eight counter buffers
of 4,096 samples each, within Metal's 32 KiB limit per buffer (16,384 encoders
at two samples each). Exceeding this capacity returns an error without
dropping samples. Reduce the diagnostic chunk size if the buffer fills.

For decode versus verification, run
`SARAGOSSA_FLASH_NEXT_PROFILE=2 SARAGOSSA_RUST_DECODE_PROFILE=1 cargo test --features devtools profile_qwen4_decode_verify -- --ignored --nocapture --test-threads=1`
with `SARAGOSSA_QWEN4EXP_DIR` pointing to a checkpoint with MTP weights and
`SARAGOSSA_QWEN4_DIAG_IDS` to a file of comma-separated context ids (unset: 4096
synthetic ids, all `1`). `SARAGOSSA_QWEN4_PROFILE_STEPS` defaults to 64 AR
steps and 64 calls per verification size;
`SARAGOSSA_QWEN4_PROFILE_VERIFY_ROWS` defaults to `1,2,4,8` (allowed: 1–8).
FAST prefill is allowed; setup and warmups are unprofiled. Verification
forces the session's exact batched path, including state captures, at the
original context checkpoint; AR advances its context over N tokens. Restores
and acceptance are excluded. The nested prefill-style report gives GPU
ms/token for AR, ms/call for verification, and verify-call/one-AR-token ratios.
Mode 1 compares summed encoder durations. Mode 2 adds stages and divides the
mean GPU step wall per verify call by the mean GPU step wall per AR token.
Greedy argmax is reported separately as sampling. Any fused projection/partial
argmax remains in `lm_head`.
Weight bytes are omitted because routed expert traffic is data-dependent.
Use the same profiling mode for comparisons; encoder boundaries add overhead.

For the DFlash verify-only probe, also set `SARAGOSSA_QWEN4_DFLASH_DIR`.
This selects the target's DFlash HC captures without loading an MTP head or
the drafter. Only argmax ids are read back, as in resident DFlash; proposal,
accept/rollback and context append remain outside the verify timing.

### Qwen4 suffix drafts (2026-12-22)

#### Round 1 (`a2aa58ea`, one ABBA block per pair)

All four modes produced the same 128 greedy token IDs on each prompt.
The trunk state matched AR and hybrid's MTP history matched MTP depth 1.
Rates are mean decode tokens/s over two samples per mode after the
identity runs, including the first step and excluding prefill. Ratios use
the unrounded means.

| Prompt | Tokens | AR → suffix only | Suffix / AR | MTP d1 → hybrid | Hybrid / MTP |
|---|---:|---:|---:|---:|---:|
| Code edit | 512 | 88.2 → 227.2 | **2.58×** | 122.8 → 216.7 | **1.77×** |
| Code edit | 4096 | 78.6 → 78.5 | 0.999× | 99.0 → 100.7 | 1.018× |
| Prose | 512 | 88.8 → 88.5 | 0.997× | 94.8 → 94.3 | 0.995× |
| Prose | 4096 | 78.5 → 75.7 | 0.964× | 82.9 → 82.1 | 0.991× |

Suffix-only accepted 102 draft tokens on the short code edit. The original
4096-token edit repeated little of the input, with just nine suffix cycles
and ten accepted drafts. On 4096-token prose, AR fell from 80.9 to 76.1
tokens/s within the block. The cause of the slowdown is unknown.

#### Follow-up (`code-edit-repeat`, three ABBA blocks per pair)

The [paired test](../../src/decode_resident/flash_next/tests/suffix.rs)
keeps the complete file and rename instruction at the end of a 4096-token
prompt. See the
[suffix settings](../design/configuration.md#qwen4-suffix-drafts).

Round 3 (`9ffd51f3`, 2026-12-23): all modes kept greedy identity in every
sample. Rates are median decode tokens/s over six samples per mode.

| Prompt | Tokens | AR → suffix only | Suffix / AR | MTP d1 → hybrid | Hybrid / MTP |
|---|---:|---:|---:|---:|---:|
| Code edit, repeat | 4096 | 81.3 → 183.9 | **2.26×** | 113.1 → 177.7 | **1.57×** |
| Code edit, neutral | 4096 | 81.5 → 205.0 | **2.51×** | 112.4 → 194.0 | **1.73×** |
| Code edit (review tail) | 4096 | 82.0 → 82.2 | 1.00× | 108.4 → 111.1 | 1.02× |
| Code edit | 512 | 88.0 → 228.2 | **2.59×** | 122.0 → 217.4 | **1.78×** |
| Prose | 4096 | 81.7 → 81.6 | 1.00× | 89.8 → 89.6 | 1.00× |
| Prose | 512 | 87.9 → 87.7 | 1.00× | 94.5 → 94.6 | 1.00× |

The 4096-token slowdown in round 1 came from the prompt, not the length:
its last tokens ask for a technical review, so the model writes new text
and suffix drafts are rarely accepted. Once the tail asks for the edited
file, suffix decoding gains as much at 4096 tokens as at 512. On prompts
with no repetition, both suffix modes stay within 1% of their baseline.
Thresholds `6:0.75` gave the same rates as `1` on both 4096-token code
cases (neutral 205.3 vs 205.0, review tail 83.3 vs 82.2).

For a separate control, `SARAGOSSA_QWEN4_SUFFIX_CASE=code-edit-neutral`
with `SARAGOSSA_QWEN4_SUFFIX_ROWS=4096` replaces only the last five content
IDs of the original edit. This removes the request for a technical review
while preserving the chat delimiters and token count. The paired test
reports cycle counts and mean phase times in microseconds by source,
draft depth and accepted length. `draft_us` includes the pending token's
lookup and `extend_us` covers indexing accepted drafts.

### DFlash verification width

For Qwen4 `run` and `serve` with `--speculation dflash`, or for
`qwen4-greedy` with `SARAGOSSA_QWEN4_DFLASH_DIR`, set
`SARAGOSSA_QWEN4_DFLASH_WIDTH` to `adaptive` (default), `8` or `4`. The width
includes the anchor. Fixed four drafts up to three tokens. Adaptive drafts
up to seven, then chooses the prefix with the most expected committed tokens
per millisecond among widths 2 through 8. The cycle cost includes 5.76 ms
for proposal, rollback and append plus `11.3 + 2.26 × width` ms for verification.
Every mode caps the block at the remaining output budget and reserves one
prediction for the replacement or bonus. Only the target decides which
proposals match. A single remaining output needs just the anchor.

The conditional match estimate is `sigmoid(-1.1605558 + 0.7841223 × gap)`,
using the top-two score gap after the selector transition. Set
`SARAGOSSA_QWEN4_DFLASH_CALIBRATED=0` to restore the original DF04 adaptive
rule (four or eight rows, `sigmoid(gap / 2)`). Fixed widths ignore this flag.
If any gap is negative or nonfinite, or the gap and proposal counts differ,
both adaptive rules fall back to four rows (fewer near the output limit).
The original rule beat fixed eight by 25.9% on code and prose and 24.5% on
math on a held-out 4096-token corpus in English, French and Chinese. All six
ABBA blocks agreed on the direction and produced identical token IDs.

For offline calibration, run fixed eight (`8`) on calibration prompts with
`SARAGOSSA_QWEN4_DFLASH_CALIB=/path/to/cycles.jsonl`. Each completed cycle
appends one JSON object with the one-based `cycle`, all drafted `gaps` in
order, actual `width` and the number of proposals `accepted`. An anchor-only
cycle has empty gaps. When `accepted == width - 1`, agreement beyond that
prefix is unknown. Use separate files for each arm and unset the trace
for speed measurements. Cycle numbers restart with each request. Only
`qwen4-greedy` supports the sequential oracle (`SARAGOSSA_QWEN4_DFLASH_ORACLE=1`).

Run `python3 -I -B tools/flashnext/fit_dflash_width.py /path/to/cycles.jsonl`
to refit and replay full-width cycles. On 849 DF04 cycles, leave-one-request-out
replay improved 17 of 18 requests over the original rule, with a geometric
mean gain of 5.02%. Replay holds cycle boundaries fixed. Live throughput and token
identity require a separate paired measurement.

### DFlash cycle phases

With resident DFlash enabled, `SARAGOSSA_FLASH_NEXT_PROFILE=1` (or `2`)
also prints `dflash_cycle` records and an aggregate `dflash_profile` report
to stderr at the end of `qwen4-greedy`. For an existing target, BF16 draft
and token-id file:

```bash
SARAGOSSA_FLASH_NEXT_PROFILE=1 SARAGOSSA_QWEN4_DFLASH_ORACLE=0 \
  SARAGOSSA_QWEN4_DFLASH_DIR="${SARAGOSSA_QWEN4_DFLASH_DIR:?}" \
  cargo run --release --features devtools -- qwen4-greedy \
  "${SARAGOSSA_QWEN4EXP_DIR:?}" --backend metal \
  --input-ids "@${SARAGOSSA_QWEN4_DIAG_IDS:?}" --max-tokens 128 --timings
```

Set `SARAGOSSA_QWEN4_DFLASH_DIR` to the BF16 draft directory first.
The cycle timer excludes setup, prompt prefill and the first target step.
Each record includes the actual verification row count (normally eight,
with shorter final cycles), wall time for proposal, verify, acceptance and
rollback, and drafter context append. Proposal includes CPU encoding and
selector work; `propose_gpu_ms` additionally reports GPU execution time
from the completed command buffer's timestamps.

Sync and readback times are **included** in the phase times, so do not add
them again. Sync measures the existing commit/wait helper, including any
thermal or duty pacing. The point report separates proposal, verification,
rollback and append synchronization, the three drafter readbacks, target
argmax readback and target profiling-counter readback/aggregation. Each
successful synchronous submission counts one command buffer and one wait;
fully accepted blocks skip the rollback submission. The aggregate divides
totals by the actual cycle count, including short final cycles. Reporting
is deferred until decode ends. The sequential CPU oracle is not covered.

No additional GPU synchronization is introduced. This cycle report needs
only the Flash-Next switch; `SARAGOSSA_RUST_DECODE_PROFILE` remains optional
for brick dispatch counts. With the switch off, the scopes use a statically
dispatched empty observer: no timing, counters, allocations or readbacks
are added. Existing GPU brick profiling still splits encoders when enabled,
so these measurements include that profiling overhead.

### Effect on the numerics

The split-K of Down brings the GPU closer to the CPU. The native flip at
token 89 disappears, and the first flip falls at token 313, layer 2, on a
margin of 3.4e-8.

Full N2 over 2051 tokens after these optimizations:

- threshold 1e-6 kept; 1e-7 is red because of a point at token 1722, with a
  margin between 1e-7 and 1e-6;
- forced pass: max gap 9.4e-4, KL 7.6e-9, identical argmax, identical routing
  outside forced points;
- early and late mutations detected.

### N-gram table prefetch (Dec. 12, 2026)

The 12.8 GB n-gram table stays on disk and the prefill reads its rows with
`pread`. With a cold page cache that read made the first request slower (+7 %
after load at 4096 tokens on current main). At load, a background thread now
reads the table once; cold runs then match warm ones (after-load ratio 1.00 at
4096 and 32768, identical ids, no load-time change). Kill switch:
`SARAGOSSA_QWEN4_NGRAM_PREFETCH=0`.
