# Acceleration defaults

Which accelerations are on by default, how to turn each one off (or on), and
where it was validated. Every default below was checked in the code, at the
function named in the last column when no perf doc exists.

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
is given. No profile leaves the kernel defaults below unchanged.

| Profile | Explicit policy |
|---|---|
| `exact` | Qwen4 FAST, grouped MoE and dense QSA Steel off; exact-weight NA GEMM off too, since its accumulation differs from replay. Disables automatic model kernel presets and uses reference prefill, f32 KV/state, per-row matmuls, strict greedy verification and Olala's f32 reference kernels. |
| `fast` | Qwen4 FAST (the default, `SARAGOSSA_QWEN4_PREFILL_FAST=1`), grouped MoE and dense QSA Steel on; dense bf16 GEMM, single-product X1 and b/a GEMMs on. These paths can change bits and are judged using KL. |
| `low-mem` | Smaller server connection/queue/model/cache budgets and 4 GiB memory headroom. |
| `throughput` | Larger server connection/queue/model/cache budgets and enhance concurrency. |

The fast policy is opt-in. See the [Qwen4 KL results and limits](perf/flashnext-row-prefill-na-exact.md)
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

## Kernel defaults

| Acceleration | Default | Kill switch / opt-in flag | Model families | Validation |
|---|---|---|---|---|
| Olala Xp | Unpacked bf16 uses precise GEMM, tiled attention and fused single-token MoE and Mamba-3 decode. MoE can change logits. Packed u4/u8 keep `weights,reorg`. | Set `SARAGOSSA_OLALA_FAST=-moe_decode,-mamba_decode` to disable both or use either entry alone. A positive list replaces the defaults. `weights,reorg` selects E. `--profile exact` or `SARAGOSSA_OLALA_EXACT=1` selects the f32 oracle. | Olala | [Decode checks and v4 guard failures](perf/olala-v4.md) |
| MTP speculative decode | On when a dense checkpoint has an MTP head; an MoE trunk also needs `SARAGOSSA_RUST_MTP_SIDECAR` pointing at the head | `SARAGOSSA_RUST_MTP_DECODE=0` | Models whose checkpoint ships an MTP head | [mtp-pairwise](perf/mtp-pairwise.md), [flashnext-mtp](perf/flashnext-mtp.md) |
| DFlash speculative decode | On when a drafter is found (`dflash/` subfolder or HF cache) and the target is dense BF16; otherwise MTP is kept | `SARAGOSSA_RUST_DFLASH_DRAFT_DIR=<dir>` forces a drafter, `=0` or empty turns DFlash off | Dense Qwen with a DFlash 2 drafter | [dflash-auto](dflash-auto.md), [mtp-pairwise](perf/mtp-pairwise.md) |
| Spec-route (prose to MTP, code to DFlash) | On for greedy requests when a DFlash drafter is loaded | `SARAGOSSA_RUST_SPEC_ROUTE=0` | Same as DFlash | [spec-route](perf/spec-route.md) |
| Sampled speculative decode (T > 0) | On, except on MoE trunks (they stay AR) | `SARAGOSSA_RUST_MTP_SAMPLED=0`; `SARAGOSSA_RUST_DFLASH_SAMPLED=0` sends sampled requests back to MTP | MTP and DFlash models | `mtp_sampled_enabled`, `dflash_sampled_enabled` in `runtime_flags.rs` |
| NAX attention in prefill | On (Apple GPUs with neural accelerators) | `SARAGOSSA_RUST_PREFILL_ATTN_NAX=0` (also `_SINKS=0`, `_WINDOW=0`) | All full-attention models | [attention-prefill-nax](perf/attention-prefill-nax.md) |
| NAX gated-delta (linear attention) prefill | On for 16/48 heads (27B); the 16/32 shape (35B-A3B) stays off | `SARAGOSSA_RUST_PREFILL_LINEAR_NAX=0`; opt-in `SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=1` for 16/32 | Qwen 3.5+/3.6 linear-attention layers | [moe-bm32-hv32](perf/moe-bm32-hv32.md) |
| NAX verify rows | On from 16k tokens of context | `SARAGOSSA_RUST_VERIFY_ROWS_NAX=0`; threshold `SARAGOSSA_RUST_VERIFY_ROWS_NAX_MIN_LEN` | MTP / DFlash verify | `verify_rows_nax_enabled` in `runtime_flags.rs` |
| Small-projection NAX GEMM | On for Qwen MoE (bf16x4) and Flint (bf16x3); off elsewhere | `SARAGOSSA_RUST_SMALL_NAX_GEMM=0\|1\|x3\|x4` | Qwen MoE, Flint | [qwen-small-nax-gemm](perf/qwen-small-nax-gemm.md) |
| Skinny u4 GEMM (verify batches) | On, precise `x2` variant, from 7 rows in u4 (5-6 rows go to the exact qmv-T) and 5 rows in u2/u3 | `SARAGOSSA_RUST_QMM_SKINNY=0`; `SARAGOSSA_RUST_QMM_SKINNY_KERNEL=bf16\|x3\|x2`, `SARAGOSSA_RUST_QMM_SKINNY_MIN_BATCH=N` | Quantized Qwen (MTP / DFlash verify) | `SkinnyPolicy` in `metal_backend/eligibility.rs` |
| DFlash drafter skinny bf16 | On | `SARAGOSSA_RUST_DFLASH_SKINNY_BF16=0` | DFlash drafter only (verify keeps precise) | `SkinnyPolicy` in `metal_backend/eligibility.rs` |
| KV cache in bf16 | On for sampled generation and for greedy prompts of 16k tokens or more; f32 otherwise | `SARAGOSSA_RUST_KV_BF16=0\|1` forces; threshold `SARAGOSSA_RUST_KV_BF16_MIN_TOKENS` | All resident decoders | `kv_bf16_for` in `decode_resident/utils.rs` |
| Quantized KV cache | Off (bf16) | Opt-in `SARAGOSSA_RUST_KV_QUANT=8\|k8v4\|4` | Full-attention layers on a bf16 KV | [kv8-long-context](perf/kv8-long-context.md) |
| Prefix cache (in-process) | On | `SARAGOSSA_RUST_PREFIX_CACHE=0` | All LLMs | [prefix-cache-agent](perf/archive/prefix-cache-agent.md) |
| Prefix cache (`serve`, block cache) | On | `SARAGOSSA_SERVE_PREFIX_CACHE=0` | All LLMs under `serve` | [serve-prefix-ssd](serve-prefix-ssd.md) |
| MoE cooperative prefill (routed experts) | On | `SARAGOSSA_RUST_MOE_ROUTED_COOP_PREFILL=0`; shared expert `SARAGOSSA_RUST_MOE_COOP=0` | Qwen MoE, Flint | `moe_routed_coop_prefill_enabled` in `runtime_flags/metal_flags.rs` |
| Fused u8 shared expert (gate, up and SwiGLU) | Off | Set `SARAGOSSA_RUST_MOE_SHARED_U8=1` before executor creation. Requires `SARAGOSSA_RUST_FUSED_SHARED_GATE_UP` (on by default). | Resident Qwen MoE with separate gs64 or gs128 u8 QMVs | [Dispatch conditions](../src/metal_backend/moe_shared/shared_u8.rs), [bitwise tests](../src/metal_backend/tests/moe_decode_fast/shared_u8.rs) |
| Tiled MoE cooperative kernels | On (sigmoid router always, softmax when dense enough) | `SARAGOSSA_RUST_MOE_COOP_TILED=0` | Qwen MoE, Flint | `flint_moe_coop_tiled_enabled` in `runtime_flags/metal_flags.rs` |
| Flint Steel sink attention, windowed KV | On | `SARAGOSSA_RUST_FLINT_PREFILL_STEEL=0`, `SARAGOSSA_RUST_FLINT_WINDOW_KV=0` | Flint | `flint_prefill_steel_enabled`, `flint_window_kv_enabled` in `runtime_flags.rs` |
| Qwen4 row prefill | On, 1024 rows per chunk, 2048 with FAST, the default since card 46 (`SARAGOSSA_QWEN4_PREFILL_FAST=0` or `--profile exact` restores the bit-exact path and 1024 rows) (halved down to 16 under memory pressure) | `SARAGOSSA_QWEN4_PREFILL_ROWS=N`; `1` or `0` goes token by token, `16` with dense Steel off restores the replay bits | Qwen4 Flash-Next | [flashnext-row-prefill-na-exact](perf/flashnext-row-prefill-na-exact.md) |
| [DeltaNet pipelined scan](perf/flashnext-deltanet-prefill.md) | Off | `SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED=1` | Qwen4 FAST prefill, f32 state, no captures, sequence scan enabled, at least two rows | 1.097× TTFT speedup at 4k, 1.063× at 32k. Eight-lane reductions and fused updates can change bits. |
| [DeltaNet vector prework](perf/flashnext-deltanet-prefill.md) | Off | `SARAGOSSA_QWEN4_PREFILL_DN_PREWORK=1` | Qwen4 FAST prefill, f32 state, no captures, at least three aligned rows | Neutral alone (0.998× at 4k, 1.017× at 32k). Fuses the history update into convolution and changes the normalization reduction order. |
| HC Down 4x4 output rows in the Qwen4 row prefill (bit-identical) | On | `SARAGOSSA_QWEN4_HC_DOWN_OB=0` disables and restores rows8 | Qwen4 Flash-Next | [flashnext-row-prefill-na-exact](perf/flashnext-row-prefill-na-exact.md#hc-down-with-four-output-rows-per-simdgroup) |
| Grouped bf16 MoE in the Qwen4 row prefill (not exact, fails K2 closeness) | Follows FAST when grouped kernels are available | `SARAGOSSA_QWEN4_PREFILL_COOP=0\|1` overrides FAST (1.41x prefill at 4k, 1.50x at 32k) | Qwen4 Flash-Next | [flashnext-row-prefill-na-exact](perf/flashnext-row-prefill-na-exact.md) |
| [Compact BM32 MoE with fused shared combine](perf/flashnext-row-prefill-na-exact.md#bm32-shared-combine) | Off, grouped MoE remains the FAST default | `SARAGOSSA_QWEN4_PREFILL_MOE_SEG=1` and `SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT=bm32` | Qwen4 FAST cooperative prefill, u4/gs64, at least 1024 rows | 1.0586× TTFT speedup at 4k and 1.0489× at 32k vs grouped (12 blocks, `p_block=0.00049`). Bit-identical to two-pass BM32. |
| Steel f32 attention for the dense QSA rows in the Qwen4 row prefill (not exact, passed K2 v2 tier-1 against the shipped default) | On | `SARAGOSSA_QWEN4_QSA_DENSE_STEEL=0` disables (1.044x prefill at 4k, 1.005x at 32k) | Qwen4 Flash-Next | [flashnext-row-prefill-na-exact](perf/flashnext-row-prefill-na-exact.md) |
| Routed MoE gather in expert order (bit-identical) | On from 256 rows (prefill chunks) | `SARAGOSSA_RUST_MOE_SLOT_ORDER=0` | MoE row verify path (Qwen4 row prefill) | [flashnext-row-prefill-na-exact](perf/flashnext-row-prefill-na-exact.md) |
| Routed MoE gather with two slots per threadgroup (bit-identical) | On within the expert-ordered gather (from 256 rows) | `SARAGOSSA_RUST_MOE_GATHER_SLOTS=1` | MoE row verify path (Qwen4 row prefill) | [flashnext-row-prefill-na-exact](perf/flashnext-row-prefill-na-exact.md) |
| Batched QSA rows | On | `SARAGOSSA_QWEN4_QSA_ROWS=0` | Qwen4 Flash-Next | [flashnext-qsa-sparse](perf/flashnext-qsa-sparse.md) |
| Indexed QSA pass 1 for AR decode | Off | `SARAGOSSA_QWEN4_QSA_INDEXED_AR=1` reads selected blocks and the tail directly from f32 KV. Sparse AR keeps the gather unless d256 GQA uses two-pass SDPA at the selected length. Prefill and verification are unchanged. | Qwen4 Flash-Next | [Synthetic bitwise oracle](../src/decode_resident/flash_next/tests/qsa_indexed_ar.rs) |
| QSA index scores, 4×4 SIMD tiles (bit-identical) | On for two or more sparse d128 prefill queries, including exact mode | `SARAGOSSA_QWEN4_QSA_BATCH=0` restores row scores | Qwen4 Flash-Next prefill only | [Selection oracle](../src/decode_resident/flash_next/tests/qsa_scores.rs) |
| Exact NA GEMM, variant `b` | On inside the Qwen4 row prefill only, from 32 rows (since #451); off elsewhere | `SARAGOSSA_RUST_NA_EXACT=off` turns it off; `=b\|a\|c` forces a variant everywhere | Qwen4 Flash-Next | [flashnext-row-prefill-na-exact](perf/flashnext-row-prefill-na-exact.md) |
| Work-conserving GPU yield (`serve` auto-yield) | Off | Opt-in `--auto-yield-adaptive`, `serve.auto_yield_adaptive`, `SARAGOSSA_SERVE_AUTO_YIELD_ADAPTIVE=1` | All, `serve` on macOS | `Adaptive` in `serve/auto_yield.rs`; [configuration](design/configuration.md) |
| Thermal regulation (`--power`) | Off (`--power default`) | Opt-in `--power quiet\|auto\|guarded`; `SARAGOSSA_RUST_POWER_QUIET=0` ignores it | All, `serve` and `run` | [thermal-guarded](perf/thermal-guarded.md) |

### DeltaNet prefill

The [ABBA measurements](perf/flashnext-deltanet-prefill.md#measurements)
on Qwen4-35B-A3B oQ4e used FAST with 2048 rows per chunk. The scan alone
gave the best TTFT at both lengths and reduced profiled DeltaNet time
from 0.114 to 0.076 ms/token. Enabling both options gave 1.057× at 4k
and 1.046× at 32k. Both remain off by default.

The scan oracle measured relative L2 errors of at most 2e-7 for Y and
1.6e-7 for state over 2–25, 127 and 2048 rows. Prework preserved history
exactly and gave about 5e-8 for Q, K and V. Exact prefill preserved state
and logits bit for bit with both switches requested at 4k and 32k.

### Shared u8 MoE

The fusion applies to decode and eligible batches that use separate u8 QMVs.
Flash-Next verification allows fusion up to 16 rows by default. Two-row QMM2
and tiled GEMM keep their existing kernels.

For a single token with a dense f32 scalar gate, K = 2048 and N = 512,
the kernel assigns one gate/up pair to each of 512 threadgroups, up from
128 groups of four pairs. An extra group computes the independent scalar
in the same dispatch. Each projection keeps the original lane order, four
512-element blocks and final SIMD sum. The down projection still runs
separately because it needs the complete SwiGLU output. Other shapes
keep the four-pair grid.

Unless `SARAGOSSA_QWEN4_PREFILL_COOP` overrides the choice, Flash-Next uses
the verification rows path for short prefill chunks with
`SARAGOSSA_QWEN4_PREFILL_FAST=0`. With FAST on, cooperative MoE keeps separate
shared projections when available and falls back to the rows path otherwise.

Profiles that select tg128, tg256, dot4 or another shared u8 fusion take
precedence. The executor warns once on stderr and skips the optional library
for those profiles or when `SARAGOSSA_RUST_FUSED_SHARED_GATE_UP=0`. If the
library or any pipeline fails to compile, the executor warns and continues
with separate projections.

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
