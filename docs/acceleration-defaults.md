# Acceleration defaults

This guide covers selected kernel, cache and scheduling defaults. The last
column links to measurements or identifies the implementation.

Flags accept `1/true/on` and `0/false/off`. The legacy `RETI_` prefix still
works for every `SARAGOSSA_` flag, with a one-time warning. Most kernel flags
are read once and frozen for the process (see
[configuration](design/configuration.md#frozen-settings)).

Where flags live: raw environment reads happen only under
[`src/runtime_flags/`](../src/runtime_flags.rs) (`tests/env_reads.rs` enforces
it). The Metal kernel switches are in
[`src/runtime_flags/metal_flags.rs`](../src/runtime_flags/metal_flags.rs) and the u8 kernel
presets in [`src/runtime_flags/kernel_profile.rs`](../src/runtime_flags/kernel_profile.rs).
Some modules still name their own flag next to the code it controls (the
skinny GEMM in `src/metal_backend/eligibility.rs`, a few Flash-Next flags in
`src/decode_resident/flash_next/`), but they read it through the
`runtime_flags` helpers.

## Profiles

`run`, `serve` and `qwen4-greedy` accept `--profile NAME|FILE` (`--config`
remains an alias). `SARAGOSSA_CONFIG` supplies the source when neither option
is given. Without a profile the engine uses the kernel defaults below.

| Profile | Explicit policy |
|---|---|
| `exact` | Disables encode-ahead, three-dispatch MoE decode, Qwen4 FAST, cooperative MoE, dense QSA Steel, exact-weight NA GEMM and automatic model kernel presets. Uses reference prefill, f32 KV/state, per-row matmuls, strict greedy verification and Olala's f32 reference kernels. |
| `fast` | Enables Qwen4 FAST, cooperative MoE, dense QSA Steel, dense bf16 GEMM and b/a GEMMs. Single-product X1 and shared u8 fusion stay model-specific. These paths can change bits and are judged using KL. |
| `low-mem` | Smaller server connection/queue/model/cache budgets and 4 GiB memory headroom. |
| `throughput` | Larger server connection/queue/model/cache budgets and enhance concurrency. |

**Qwen4 FAST is on by default in the engine.** With no override,
`saragossa config print` reports `acceleration.qwen4_prefill_fast = true`
with origin `default`. The full `fast` preset is opt-in. Setting only
`SARAGOSSA_QWEN4_PREFILL_FAST=0` leaves dense QSA Steel and NA GEMM
eligible, so it cannot guarantee bitwise replay. For reference arithmetic
use `--profile exact` without environment, file or command-line overrides.

See the [Qwen4 KL results and limits](perf/flashnext-row-prefill-na-exact.md)
(grouped MoE fails the original K2 closeness bound) and
[dense bf16 prefill measurements](perf/prefill-bf16.md). The resource presets
are unmeasured starting points.

Priority is dedicated CLI > `--set` > environment (canonical, then `RETI_`
alias) > TOML > inherited preset > default. Higher-priority overrides can
therefore re-enable kernels under `exact`. Use `extends = "exact"` in a TOML
file and `[acceleration]` keys for individual overrides. A bare `fast` always
means the built-in; `./fast` selects an existing file and fails if missing.
`saragossa config print --profile fast` lists its settings and their origins;
`config print` without a source also inherits `SARAGOSSA_CONFIG`.

The default generation budget is 512 tokens for `run`, the root one-shot
command and serve requests. An explicit token count still wins; the server's
separate maximum-token cap remains unchanged.

### Flash-Next controls

With no profile or overrides, Flash-Next uses the eligible kernels below.
Prefill can change logits and greedy continuations. The original campaign
enabled the first six switches explicitly on revision `197fe3b4` and passed two
32-prompt checks on Qwen4-35B-A3B oQ4e-MTP.
Mean KL from the MLX f32 target was 0.443 times the MLX bf16 baseline on
the known panel and 0.509 times that baseline on the unseen panel. These
are separate quality results for the full configuration.

If Metal cannot build a default kernel, the engine warns once per switch
and uses the same path as `=0`. This applies to HC boundary, one-pass QSA,
pipelined DeltaNet, packed DeltaNet u8 GEMM and
[three-dispatch MoE decode](#three-dispatch-moe-decode). An explicit
request for one of these kernels propagates the build error.

To restore the previous FAST defaults (control A), start a new process
with these settings in an otherwise clean environment.

```sh
export SARAGOSSA_QWEN4_QSA_ONEPASS=0
export SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED=0
export SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM=0
export SARAGOSSA_QWEN4_PREFILL_MOE_SEG=0
export SARAGOSSA_QWEN4_QSA_INDEXED_AR=0
export SARAGOSSA_RUST_MOE_SHARED_U8=0
export SARAGOSSA_QWEN4_HC_BOUNDARY=0
export SARAGOSSA_QWEN4_MOE_DECODE=0
export SARAGOSSA_QWEN4_ENCODE_AHEAD=0
export SARAGOSSA_QWEN4_HC_UP_MIX=0
```

For a two-row comparison with the original Flash-Next verifier, keep
`SARAGOSSA_QWEN4_QSA_ROWS=1` and `SARAGOSSA_QWEN4_QSA_INDEXED_AR=1`
while disabling HC boundaries and shared u8. Sparse verification already
used indexed reads in the original batched path. The indexed switch now
also affects verification, so setting it to zero measures per-query gathers.
The [verification tests](../src/decode_resident/flash_next/tests/verify_f.rs)
also reproduce the original shared projection grid for longer batches.

**`SARAGOSSA_QWEN4_PREFILL_FAST=0` alone does not select exact control E.**
It leaves indexed QSA decode, shared u8 fusion, HC boundaries and
three-dispatch MoE decode eligible. It also leaves encode-ahead on.
The campaign did not validate this configuration as a separate arm.

For the 1024-row control E, use `--profile exact` without overrides or keep
all switches above off and set `SARAGOSSA_QWEN4_PREFILL_FAST=0` and
`SARAGOSSA_QWEN4_PREFILL_ROWS=1024`. Controls A and E leave DeltaNet prework,
HC decode fusion and suffix drafting off and fused shared gate/up on. The
`exact` preset additionally disables dense Steel and NA GEMM. Use it for
replay comparisons.

## Kernel defaults

| Acceleration | Default | Kill switch / opt-in flag | Model families | Validation |
|---|---|---|---|---|
| Olala Xp | Unpacked bf16 uses precise GEMM, tiled attention and fused single-token MoE and Mamba-3 decode. MoE can change logits. Packed u4/u8 keep `weights,reorg`. | Set `SARAGOSSA_OLALA_FAST=-moe_decode,-mamba_decode` to disable both or use either entry alone. A positive list replaces the defaults. `weights,reorg` selects E. `--profile exact` or `SARAGOSSA_OLALA_EXACT=1` selects the f32 oracle. | Olala | [Decode checks and v4 guard failures](perf/olala-v4.md) |
| MTP speculative decode | On when a dense checkpoint has an MTP head; an MoE trunk also needs `SARAGOSSA_RUST_MTP_SIDECAR` pointing at the head | `SARAGOSSA_RUST_MTP_DECODE=0` | Generic decoder with an MTP head | [mtp-pairwise](perf/mtp-pairwise.md) |
| DFlash speculative decode | On when a drafter is found (`dflash/` subfolder or HF cache) and the target is dense BF16; otherwise MTP is kept | `SARAGOSSA_RUST_DFLASH_DRAFT_DIR=<dir>` forces a drafter, `=0` or empty turns DFlash off | Dense Qwen with a DFlash 2 drafter | [dflash-auto](dflash-auto.md), [mtp-pairwise](perf/mtp-pairwise.md) |
| Flash-Next speculative decode | Greedy MTP depth 1 with a usable head. DFlash requires an explicit drafter and temperature 0, with no MTP head required. | `--speculation off` or `--speculation dflash --draft-model PATH` | Qwen4 on Metal, `run` and `serve` | [Speculative decoding](design/configuration.md#speculative-decoding) |
| Spec-route (prose to MTP, code to DFlash) | On for greedy requests when a DFlash drafter is loaded | `SARAGOSSA_RUST_SPEC_ROUTE=0` | Generic decoder with DFlash | [spec-route](perf/spec-route.md) |
| Sampled speculative decode (T > 0) | On, except on MoE trunks (they stay AR) | `SARAGOSSA_RUST_MTP_SAMPLED=0`; `SARAGOSSA_RUST_DFLASH_SAMPLED=0` sends sampled requests back to MTP | Generic decoder with MTP or DFlash | `mtp_sampled_enabled`, `dflash_sampled_enabled` in `runtime_flags.rs` |
| NAX attention in prefill | On (Apple GPUs with neural accelerators) | `SARAGOSSA_RUST_PREFILL_ATTN_NAX=0` (also `_SINKS=0`, `_WINDOW=0`) | All full-attention models | [attention-prefill-nax](perf/attention-prefill-nax.md) |
| NAX gated-delta (linear attention) prefill | On for 16/48 heads (27B); the 16/32 shape (35B-A3B) stays off | `SARAGOSSA_RUST_PREFILL_LINEAR_NAX=0`; opt-in `SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=1` for 16/32 | Qwen 3.5+/3.6 linear-attention layers | [moe-bm32-hv32](perf/moe-bm32-hv32.md) |
| NAX verify rows | On from 16k tokens of context | `SARAGOSSA_RUST_VERIFY_ROWS_NAX=0`; threshold `SARAGOSSA_RUST_VERIFY_ROWS_NAX_MIN_LEN` | MTP / DFlash verify | `verify_rows_nax_enabled` in `runtime_flags.rs` |
| Small-projection NAX GEMM | On for Qwen MoE (bf16x4) and Flint (bf16x3); off elsewhere | `SARAGOSSA_RUST_SMALL_NAX_GEMM=0\|1\|x3\|x4` | Qwen MoE, Flint | [qwen-small-nax-gemm](perf/qwen-small-nax-gemm.md) |
| Skinny u4 GEMM (verify batches) | On, precise `x2` variant, from 7 rows in u4 (5-6 rows go to the exact qmv-T) and 5 rows in u2/u3 | `SARAGOSSA_RUST_QMM_SKINNY=0`; `SARAGOSSA_RUST_QMM_SKINNY_KERNEL=bf16\|x3\|x2`, `SARAGOSSA_RUST_QMM_SKINNY_MIN_BATCH=N` | Quantized Qwen (MTP / DFlash verify) | `SkinnyPolicy` in `metal_backend/eligibility.rs` |
| DFlash drafter skinny bf16 | On | `SARAGOSSA_RUST_DFLASH_SKINNY_BF16=0` | DFlash drafter only (verify keeps precise) | `SkinnyPolicy` in `metal_backend/eligibility.rs` |
| KV cache in bf16 | On for sampled generation and for greedy prompts of 16k tokens or more; f32 otherwise | `SARAGOSSA_RUST_KV_BF16=0\|1` forces; threshold `SARAGOSSA_RUST_KV_BF16_MIN_TOKENS` | All resident decoders | `kv_bf16_for` in `decode_resident/utils.rs` |
| Quantized KV cache | Off (bf16) | Opt-in `SARAGOSSA_RUST_KV_QUANT=8\|k8v4\|4` | Full-attention layers on a bf16 KV | [kv8-long-context](perf/kv8-long-context.md) |
| Decoder prefix cache | On by default. With `--engines` above 1, `serve` disables this shared cache and the TTS prefill memo. | `SARAGOSSA_RUST_PREFIX_CACHE=0` | Generic decoder | [Prefix cache measurements](perf/archive/prefix-cache-agent.md), [server startup](../src/serve/mod.rs) |
| Server block prefix cache | On per engine, including with multiple engines. Flint requires resident prefill extension. | `SARAGOSSA_SERVE_PREFIX_CACHE=0` | Generic decoder under `serve` | [SSD persistence](serve-prefix-ssd.md) |
| Flash-Next resident prefix cache | Off. Reuse requires both an opt-in and a named session (`X-Saragossa-Session` or `user`). | `--qwen4-prefix-cache` or request `prefix_cache: true` unless disabled by the server | Qwen4 under `serve`, one engine | [Eligibility and budgets](design/configuration.md#flash-next-resident-prefix-cache) |
| MoE cooperative prefill (routed experts) | On | `SARAGOSSA_RUST_MOE_ROUTED_COOP_PREFILL=0`; shared expert `SARAGOSSA_RUST_MOE_COOP=0` | Qwen MoE, Flint | `moe_routed_coop_prefill_enabled` in `runtime_flags/metal_flags.rs` |
| Fused u8 shared expert (gate, up and SwiGLU) | On for Flash-Next only | `SARAGOSSA_RUST_MOE_SHARED_U8=0` disables fusion. An explicit `1` opts in all eligible executors. Requires `SARAGOSSA_RUST_FUSED_SHARED_GATE_UP` (on by default). | Resident Qwen MoE with separate gs64 or gs128 u8 QMVs and Flash-Next verification with u8 QMM2 | [Dispatch conditions](../src/metal_backend/moe_shared/shared_u8.rs), [bitwise tests](../src/metal_backend/tests/moe_decode_fast/shared_u8.rs) |
| Tiled MoE cooperative kernels | On (sigmoid router always, softmax when dense enough) | `SARAGOSSA_RUST_MOE_COOP_TILED=0` | Qwen MoE, Flint | `flint_moe_coop_tiled_enabled` in `runtime_flags/metal_flags.rs` |
| Flint Steel sink attention, windowed KV | On | `SARAGOSSA_RUST_FLINT_PREFILL_STEEL=0`, `SARAGOSSA_RUST_FLINT_WINDOW_KV=0` | Flint | `flint_prefill_steel_enabled`, `flint_window_kv_enabled` in `runtime_flags.rs` |
| Three-dispatch MoE decode | On for [eligible kernels and weights](#three-dispatch-moe-decode) | `SARAGOSSA_QWEN4_MOE_DECODE=0` restores seven launches. | Flash-Next greedy AR, depth-one MTP draft and its two-row verification | [Eligibility](../src/metal_backend/ops/moe/decode.rs), [identity tests](../src/decode_resident/flash_next/tests/moe_decode.rs) |
| Flash-Next decode kernels | Parallel top-8 selection over 256 experts, fused routed/shared outputs without a residual, and the wide f32 router are on for eligible shapes. | Set `SARAGOSSA_QWEN4_DEC_TOPK_PAR`, `SARAGOSSA_QWEN4_DEC_COMBINE_FUSED` or `SARAGOSSA_QWEN4_DEC_ROUTER_WIDE` to `0` to disable each kernel. | Qwen4 | [Runtime flags](../src/runtime_flags.rs) |
| Flash-Next encode-ahead | On | `SARAGOSSA_QWEN4_ENCODE_AHEAD=0` or `--set acceleration.qwen4_encode_ahead=false` restores serial recording. | Resident AR and eligible depth-one MTP cycles | [Scheduling and fallbacks](perf/flashnext-resident.md#recording-one-command-ahead), [decode measurements](#flash-next-encode-ahead) |
| Flash-Next decode trace | Off | `SARAGOSSA_QWEN4_DECODE_TRACE=1` | `devtools` only, independent of encode-ahead | [Host encode and wait times](perf/methodology.md#measure-steady-decode) |
| Reduced draft vocabulary | Off. The full head remains the fallback. | `SARAGOSSA_QWEN4_DRAFT_VOCAB=32k` or `64k` | Qwen4 resident u6 proposal heads | [Eligibility and measurements](perf/flashnext-draft-vocab.md) |
| Qwen4 row prefill | On. Chunks start at 2048 rows with FAST (default) or 1024 without it and can halve down to 16 under memory pressure. | `SARAGOSSA_QWEN4_PREFILL_ROWS=N` (`0` or `1` for token-by-token replay). See [profiles](#profiles) for reference arithmetic. | Qwen4 Flash-Next | [flashnext-row-prefill-na-exact](perf/flashnext-row-prefill-na-exact.md) |
| [DeltaNet pipelined scan](perf/flashnext-deltanet-prefill.md) | On under FAST | `SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED=0` | Qwen4 FAST prefill, f32 state, no captures, sequence scan enabled, at least two rows | Eight-lane reductions and fused updates can change bits. |
| [DeltaNet vector prework](perf/flashnext-deltanet-prefill.md) | Off | `SARAGOSSA_QWEN4_PREFILL_DN_PREWORK=1` | Qwen4 FAST prefill, f32 state, no captures, at least three aligned rows | Neutral alone (0.998× at 4k, 1.017× at 32k). Fuses the history update into convolution and changes the normalization reduction order. |
| [DeltaNet packed u8 projections](perf/flashnext-deltanet-prefill.md#packed-u8-projections) | `2x2` under FAST with native NAX | `SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM=0` or `off` disables it. `4x1`, `1` and `on` select the alternative. | Aligned gs64 QKV, Z and output, at least 32 rows, no rollback captures, DFlash taps or strict verification | Bit-identical to the unrolled FAST tile. [TTFT measurements](design/configuration.md#flash-next-kernel-defaults) |
| [DeltaNet dense B+A](perf/flashnext-deltanet-prefill.md#dense-ba-projection) | Off | `SARAGOSSA_QWEN4_PREFILL_DN_BA_NAX=1` | Qwen4 FAST prefill, joined 64 × 2048 f32 gate, at least 32 rows, no captures or taps | Rounding both operands to bf16 can change logits. The held-out KL gate is required before enabling this by default. |
| HC Down 4x4 output rows in the Qwen4 row prefill (bit-identical) | On | `SARAGOSSA_QWEN4_HC_DOWN_OB=0` disables and restores rows8 | Qwen4 Flash-Next | [flashnext-row-prefill-na-exact](perf/flashnext-row-prefill-na-exact.md#hc-down-with-four-output-rows-per-simdgroup) |
| HC down u8 GEMM tile | 64×32 under FAST | `SARAGOSSA_QWEN4_HC_DOWN_TILE=32` restores the 32×32 tile. | Qwen4 Flash-Next, narrow gs64 NAX projections with at least 32 rows | [Fallback and TTFT measurements](design/configuration.md#flash-next-kernel-defaults) |
| Fused HC up projection and stream mix (bit-identical) | On under FAST | `SARAGOSSA_QWEN4_HC_UP_MIX=0` restores separate operations. | Qwen4 Flash-Next, eligible four-stream prefill chunks of at least 32 rows | [Memory cost and measurements](design/configuration.md#flash-next-kernel-defaults) |
| Cooperative bf16 MoE | Follows FAST. Grouped kernels handle chunks that cannot use compact routing. | `SARAGOSSA_QWEN4_PREFILL_COOP=0` disables both cooperative paths. | Qwen4 Flash-Next | [Grouped MoE and K2](perf/flashnext-row-prefill-na-exact.md) |
| [Compact BM32 MoE with fused shared combine](perf/flashnext-row-prefill-na-exact.md#bm32-shared-combine) | On under FAST, `SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT=bm32` | `SARAGOSSA_QWEN4_PREFILL_MOE_SEG=0` restores grouped MoE. | Qwen4 FAST cooperative prefill, 35B u4/gs64 expert shape, at least 1024 rows | The fused combine preserves two-pass BM32 bits. Compact routing can differ from grouped MoE. |
| Steel f32 attention for the dense QSA rows in the Qwen4 row prefill (passed K2 v2 tier-1 against the default at the time) | On | `SARAGOSSA_QWEN4_QSA_DENSE_STEEL=0` disables (1.044x prefill at 4k, 1.005x at 32k) | Qwen4 Flash-Next | [flashnext-row-prefill-na-exact](perf/flashnext-row-prefill-na-exact.md) |
| Routed MoE gather in expert order (bit-identical) | On from 256 rows (prefill chunks) | `SARAGOSSA_RUST_MOE_SLOT_ORDER=0` | MoE row verify path (Qwen4 row prefill) | [flashnext-row-prefill-na-exact](perf/flashnext-row-prefill-na-exact.md) |
| Routed MoE gather with two slots per threadgroup (bit-identical) | On within the expert-ordered gather (from 256 rows) | `SARAGOSSA_RUST_MOE_GATHER_SLOTS=1` | MoE row verify path (Qwen4 row prefill) | [flashnext-row-prefill-na-exact](perf/flashnext-row-prefill-na-exact.md) |
| Batched QSA rows | On | `SARAGOSSA_QWEN4_QSA_ROWS=0` | Qwen4 Flash-Next | [flashnext-qsa-sparse](perf/flashnext-qsa-sparse.md) |
| One-pass sparse QSA | On under FAST | `SARAGOSSA_QWEN4_QSA_ONEPASS=0` restores indexed split-K. | Flash-Next sparse prefill on Apple GPU family 10, 16 query heads, 2 KV heads, d256 | [Selection and bf16 arithmetic](perf/flashnext-qsa-sparse.md#sparse-prefill) |
| Temporary bf16 KV mirror | On under FAST | `SARAGOSSA_QWEN4_QSA_BF16_KV=0` | Flash-Next one-pass sparse FAST prefill only | [Memory budget and fallback](perf/flashnext-qsa-sparse.md#bf16-kv-mirror) |
| Sparse Q staging | Off | `SARAGOSSA_QWEN4_QSA_Q_HOIST=1` loads Q and casts it to bf16 once for all 64 steps and the optional tail. | One-pass sparse FAST prefill with the bf16 KV mirror. Uses 4 KiB more threadgroup memory. | [Context bit comparison](../src/decode_resident/flash_next/qsa_rows/tests.rs) |
| Indexed QSA pass 1 for AR and verification | On for sparse d256 GQA with two-pass SDPA | `SARAGOSSA_QWEN4_QSA_INDEXED_AR=0` restores the gather. | Qwen4 Flash-Next, resident AR and batched verification | [Synthetic bitwise oracle](../src/decode_resident/flash_next/tests/qsa_indexed_ar.rs) |
| Two-dispatch HC boundaries | On for eligible u8/gs64 projections | `SARAGOSSA_QWEN4_HC_BOUNDARY=0` disables this path. The earlier `SARAGOSSA_QWEN4_HC_DECODE_FUSION` stays off by default. | Qwen4 Flash-Next, resident AR and batched verification (2–8 rows) | [Eligibility and rollback](perf/flashnext-resident.md#two-dispatch-hc-boundaries) |
| [QSA index scores](#flash-next-qsa-score-tiles) | 4×4 SIMD tiles for two or more sparse d128 prefill queries, including exact mode | `SARAGOSSA_QWEN4_QSA_SCORE_TILE=4x8` tests eight blocks per tile. `SARAGOSSA_QWEN4_QSA_BATCH=0` overrides either tile and restores row scores. | Qwen4 Flash-Next prefill only | [Score bits and selection oracle](../src/decode_resident/flash_next/tests/qsa_scores.rs) |
| Exact NA GEMM, variant `b` | On inside the Qwen4 row prefill only, from 32 rows (since #451); off elsewhere | `SARAGOSSA_RUST_NA_EXACT=off` turns it off; `=b\|a\|c` forces a variant everywhere | Qwen4 Flash-Next | [flashnext-row-prefill-na-exact](perf/flashnext-row-prefill-na-exact.md) |
| Yield on keyboard or mouse input | Off. Once enabled, the share varies from 10% to 50% by default, capped by the configured share. | `--auto-yield`. Add `--set serve.auto_yield_dynamic=false` to hold `serve.auto_yield_share` (default 25%) while yielding. | `serve` on macOS | [GPU sharing](design/configuration.md#gpu-sharing) |
| Work-conserving GPU yield (`serve` auto-yield) | Off | Opt-in `--auto-yield-adaptive`, `serve.auto_yield_adaptive`, `SARAGOSSA_SERVE_AUTO_YIELD_ADAPTIVE=1` | All, `serve` on macOS | `Adaptive` in `serve/auto_yield.rs`; [configuration](design/configuration.md) |
| Thermal regulation (`--power`) | Off (`--power default`) | Opt-in `--power quiet\|auto\|guarded`; `SARAGOSSA_RUST_POWER_QUIET=0` ignores it | All, `serve` and `run` | [thermal-guarded](perf/thermal-guarded.md) |

### Flash-Next QSA score tiles

`SARAGOSSA_QWEN4_QSA_SCORE_TILE=4x8` stays opt-in because it helped only
with long contexts. The ABBA comparison against the default 4×4 tile
scheduled 12 blocks per context length. At 4k, the speedup in time to first
token was 1.0009× (neutral across 11 valid blocks). At 32k, it was 1.006×,
with all 10 valid blocks above 1×. When batching is on, an invalid setting
prints a warning to stderr and falls back to 4×4.

### Flash-Next encode-ahead

The CPU records the next command while the GPU runs the previous one.
The `exact` preset restores serial recording and disables three-dispatch
MoE decode. Other presets inherit both defaults. An invalid encode-ahead
environment value falls back to the profile setting or the engine default.

Both schedules used the same kernels with three-dispatch MoE decode off
in the measurements below. On Apple M5 Max with Qwen4-35B-A3B
oQ4e-MTP (`fc7ae997`, FAST, 2048 rows), the identity checks matched bit
for bit. Each [12-block ABBA comparison](perf/methodology.md#measure-steady-decode)
timed 128 tokens after the first token. Rates are medians, with paired
speedups and exact 95% confidence intervals.

| Decode | Prompt tokens | Serial tok/s | Ahead tok/s | Speedup (95% CI) |
|---|---:|---:|---:|---:|
| AR | 4096 | 94.8 | 98.3 | 1.0366× [1.0360, 1.0372] |
| AR | 32768 | 92.0 | 95.4 | 1.0371× [1.0339, 1.0403] |
| MTP depth 1 | 4096 | 114.9 | 117.9 | 1.0259× [1.0232, 1.0281] |
| MTP depth 1 | 32768 | 117.3 | 120.2 | 1.0255× [1.0210, 1.0301] |

### DeltaNet prefill

The [ABBA measurements](perf/flashnext-deltanet-prefill.md#measurements)
on Qwen4-35B-A3B oQ4e used FAST with 2048 rows per chunk. The scan alone
gave the best TTFT at both lengths and reduced profiled DeltaNet time
from 0.114 to 0.076 ms/token. Enabling both options gave 1.057× at 4k
and 1.046× at 32k. FAST enables only the scan by default.

The scan oracle measured relative L2 errors of at most 2e-7 for Y and
1.6e-7 for state over 2–25, 127 and 2048 rows. Prework preserved history
exactly and gave about 5e-8 for Q, K and V. Exact prefill preserved state
and logits bit for bit with both switches requested at 4k and 32k.

### Shared u8 MoE

The fusion applies to decode and eligible batches that use separate u8 QMVs.
Flash-Next target verification also admits u8 QMM2. Each row accumulates
the same 512-value blocks independently. Short prefill chunks and other
models keep QMM2. Tiled GEMM remains ineligible. The verification fusion
limit (`SARAGOSSA_RUST_MOE_VERIFY_SHARED_FUSED_MAX_ROWS`, default 16) still
applies.

For AR and Flash-Next verification with a dense f32 scalar gate, K = 2048 and N = 512,
the kernel assigns one gate/up pair to each of 512 threadgroups, up from
128 groups of four pairs. An extra group computes the independent scalar
in the same dispatch for each row. This saves three launches per layer
against a separate scalar, gate, up and SwiGLU at two rows. Each
projection keeps the original lane order, four
512-element blocks and final SIMD sum. The down projection still runs
separately because it needs the complete SwiGLU output. Other shapes
keep the four-pair grid.

Unless `SARAGOSSA_QWEN4_PREFILL_COOP` overrides the choice, Flash-Next uses
the verification rows path for short prefill chunks with
`SARAGOSSA_QWEN4_PREFILL_FAST=0`. With FAST on, cooperative MoE keeps separate
shared projections when available and falls back to the rows path otherwise.

Profiles that select tg128, tg256, dot4 or another shared u8 fusion take
precedence and skip the optional library. The executor warns once on stderr
only if you explicitly set `SARAGOSSA_RUST_MOE_SHARED_U8=1`. Setting
`SARAGOSSA_RUST_FUSED_SHARED_GATE_UP=0` also skips the library and still
warns once when shared u8 fusion is enabled. If the library or any pipeline
fails to compile, the executor warns and continues with separate projections.

## Three-dispatch MoE decode

Flash-Next uses three launches per eligible MoE by default. Set
`SARAGOSSA_QWEN4_MOE_DECODE=0` before startup or pass
`--set acceleration.qwen4_moe_decode=false` to skip the library and restore
seven launches. The `exact` preset disables this optimization. The `fast`
preset leaves the default implicit. An invalid environment value warns once
and falls back to the profile setting or, if absent, the implicit default.

The three launches run the router, selection with gate/up and SwiGLU, then
down projection with ordered combine. This applies only to greedy AR and full-head
depth-one MTP drafts and their batched verification pairs. Prefill (including
a two-row tail), replay, one-row verification, sampling, DFlash, compact
heads, suffix, hybrid and deeper drafts keep their usual paths.

- The specialization requires hidden width 2048, intermediate width 512,
  256 experts, top 8, routed u4 groups of 64, shared u8 groups of 128 and
  f32 router and scalar weights. Metal must support 32-wide SIMD groups,
  256 threads for selection and 288 for combine.
- Keep shared u8 enabled (`SARAGOSSA_RUST_MOE_SHARED_U8`), with the standard
  fast u8 QMV or two-row QMM2 profile. Keep `SARAGOSSA_RUST_FUSED_SHARED_GATE_UP`,
  `SARAGOSSA_RUST_FUSED_GATE_UP`, `SARAGOSSA_RUST_DENSE_QMV_FAST` and
  `SARAGOSSA_RUST_TOPK8_FAST` enabled. Leave `SARAGOSSA_RUST_GATHER_FAST`
  unrestricted so gate/up and down are both eligible.
- Single rows require `SARAGOSSA_QWEN4_DEC_TOPK_PAR`,
  `SARAGOSSA_QWEN4_DEC_COMBINE_FUSED` and `SARAGOSSA_QWEN4_DEC_ROUTER_WIDE`.
  Pairs require `SARAGOSSA_QWEN4_VERIFY_BATCHED=1`,
  `SARAGOSSA_RUST_MOE_VERIFY_TAIL=2` and
  `SARAGOSSA_RUST_MOE_VERIFY_SHARED_FUSED_MAX_ROWS` of at least two.

If the MoE decode library or pipeline fails to build, the implicit default
warns once and uses the original encoders. An explicit `=1` or
`--set acceleration.qwen4_moe_decode=true` propagates that build error.
An incompatible profile, layout or disabled prerequisite keeps the original
encoders even when requested explicitly, with a warning once per row count
for explicit requests. With the implicit default, a missing pipeline or
incompatible checkpoint bypasses the folded encoder and its storage checks.
The folded encoder rejects malformed affine or dense storage before dispatch.
An error after dispatch propagates without retry.

On Apple M5 Max with Qwen4-35B-A3B oQ4e-MTP at revision `f8864f9a`, the
[identity checks](perf/methodology.md#flash-next-moe-decode) matched bit
for bit at both prompt lengths with Metal fast math on and off. Each timing
cell used 12 admitted ABBA/BAAB blocks with FAST prefill in 2048-row chunks.
Both arms used serial recording without encode-ahead. Rates are medians
over 24 takes per arm. Timing started at the last input token after prefill
and MTP seeding and included the first generated token through output 128.
The intervals refer to paired speedups.

| Mode | Prompt tokens | A, seven launches (tok/s) | B, three launches (tok/s) | Speedup | Exact 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy AR | 4096 | 94.7 | 104.0 | 1.0987× | [1.0981, 1.0992] |
| Greedy AR | 32768 | 91.6 | 100.2 | 1.0960× | [1.0926, 1.0993] |
| MTP depth 1 | 4096 | 114.4 | 129.7 | 1.1347× | [1.1338, 1.1355] |
| MTP depth 1 | 32768 | 115.2 | 129.1 | 1.1245× | [1.1182, 1.1318] |

## Merged and renamed flags

Each old name below still works, with a one-time deprecation warning. An old
per-family name acts only on the families it covered before (Flint names on
Flint, the Gemma 4 name on Gemma 4, and `SARAGOSSA_RUST_QWEN_SMALL_NAX_GEMM` on
every family except Flint, Gemma included); the new name acts on every family. When both are set, the stricter value wins for the
`PREFILL_KV_BF16_STORE`, `MOE_ROUTED_COOP_PREFILL` and `PREFILL_RESIDENT`
pairs (both had to be on before), and the new name wins for the others.

| Old name | New name |
|---|---|
| `SARAGOSSA_RUST_FLINT_SMALL_NAX_GEMM`, `SARAGOSSA_RUST_QWEN_SMALL_NAX_GEMM` | `SARAGOSSA_RUST_SMALL_NAX_GEMM` |
| `SARAGOSSA_RUST_FLINT_PREFILL_KV_BF16_STORE` | `SARAGOSSA_RUST_PREFILL_KV_BF16_STORE` |
| `SARAGOSSA_RUST_FLINT_MOE_COOP` | `SARAGOSSA_RUST_MOE_ROUTED_COOP_PREFILL` |
| `SARAGOSSA_RUST_FLINT_MOE_COOP_TILED` (it always covered both routers) | `SARAGOSSA_RUST_MOE_COOP_TILED` |
| `SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4` | `SARAGOSSA_RUST_PREFILL_RESIDENT` |
| `SARAGOSSA_SAMPLER_TOPK_SCAN` (GPU sampler) | `SARAGOSSA_GPU_SAMPLER_TOPK_SCAN` |
| `SARAGOSSA_SAMPLING_TOPK_SCAN` (CPU sampler) | `SARAGOSSA_CPU_SAMPLER_TOPK_SCAN` |

`SARAGOSSA_QWEN4_PREFILL_ROWS` and `SARAGOSSA_RUST_PREFILL_MOE_ROWS` are not
twins and stay separate. The first is a chunk size (rows per Flash-Next
prefill chunk, `1` = token by token); the second is a boolean that batches the
MoE rows of the Qwen 3.5+ linear-attention prefill.
