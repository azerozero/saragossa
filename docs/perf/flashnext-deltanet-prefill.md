# Qwen4 DeltaNet prefill

FAST prefill enables the pipelined scan by default. Set
`SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED=0` to restore the original scan.
Vector prework stays off. Both paths require FAST prefill, a four-tap
convolution, 128-wide keys and values, and f32 recurrent state. Decode,
speculative captures, strict verification and exact prefill use the original
kernels. The switches are independent and cached at first use.

| Switch | Work done when enabled |
| --- | --- |
| `SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED=1` | Stage 12 tokens, keep 16 value rows in registers per threadgroup and update each row with eight lanes. Requires the batched sequence scan. |
| `SARAGOSSA_QWEN4_PREFILL_DN_PREWORK=1` | Process four adjacent channels per lane. Fuse the history write into convolution, SiLU, Q/K L2 normalization and beta/decay. Apply vector RMSNorm and sigmoid after the scan. Requires three or more aligned rows. |

The dispatcher warns once per reason on stderr. For an explicit
`DN_PIPELINED=1` request it reports FAST off, a bf16 SSM state and
`SARAGOSSA_RUST_LINEAR_ROWS_SEQ_DELTA=0` (the default is `1`). For
`DN_PREWORK=1`, which is always explicit, it reports FAST off, a bf16 SSM
state and a misaligned projection layout. The FAST-off warning is checked
before the executor, so it can also print on another model with a matching
geometry. Captures, strict verification, unsupported geometry and other
executors otherwise fall back silently, as does the scan below two rows and
prework below three rows.

Prework requires QKV, gate and Z strides divisible by four floats and a
16-byte aligned Z offset.

## Measurements

On 2026-12-22, Qwen4-35B-A3B oQ4e ran with FAST and 2048 rows per chunk.
The ABBA speedup is time to first token with both switches off divided by
time to first token with the listed switches on.

| Enabled kernels | 4096 tokens | 32768 tokens |
| --- | ---: | ---: |
| Pipelined scan only | 1.097× | 1.063× |
| Vector prework only | 0.998× | 1.017× |
| Both | 1.057× | 1.046× |

The scan alone gave the largest gain at both lengths. In a separate profile
it reduced DeltaNet time from 0.114 to 0.076 ms/token. Prework alone was
neutral. These measurements isolated the DeltaNet switches.

The scan oracle passed for 2 through 25 rows, 127 rows and 2048 rows.
Relative L2 error was at most 2e-7 for Y and 1.6e-7 for the final state.
The prework oracle matched the convolution history bit for bit, with
relative L2 errors around 5e-8 for Q, K and V. With FAST off, requesting
both switches preserved every state and logit bit at both prompt lengths.

## Numerical behavior

The scan preserves the temporal recurrence. Floating-point results can
differ even with a single nonzero key channel. For ε = 2⁻²³, state −1,
decay and beta 1, key 1−ε and value 2ε, the correction is 1+ε. The original
multiply rounds to 1 before the add. The fused operation gives −ε².
The dot products also use a different reduction tree.

Both kernels use the engine's f32 intermediate buffers. The first SIMD
group for each logical head consumes all three rows of history before it
stores the new window. Every later group reads only projected rows.
QKV and Z may share a projection and a row stride. B and A may also
share a projection.

## Device checks

Run each command under the machine's GPU lock. The two synthetic oracles
need only Metal. They report the number of differing elements, maximum
absolute error and relative L2 error. Both errors must be at most 1e-5
(5e-5 after gating). The convolution window must match bit for bit.
These are fixture thresholds. See the [combined quality checks](../acceleration-defaults.md#flash-next-controls)
for the held-out KL results.

Both oracles check that 16 trailing NaNs survive each output write,
including in-place updates. The packed 25-row prework case also runs
with 16 key heads and 32 value heads.

```sh
cargo test --release --locked --lib --features metal,devtools -- \
  --ignored --nocapture --test-threads=1 --exact \
  metal_backend::tests::dn_prefill::dn_pipelined_matches_current_scan \
  metal_backend::tests::dn_prefill::dn_prework_matches_current_rows
```

For checkpoint probes set `SARAGOSSA_QWEN4EXP_DIR` to the model directory
and `SARAGOSSA_QWEN4_DIAG_IDS` to a comma-separated prompt ID file.
Use the same row count and IDs for both arms. Run at 4096 and 32768
tokens. For individual effects, set one candidate switch to zero.

```sh
export SARAGOSSA_QWEN4_PREFILL_FAST=1 SARAGOSSA_QWEN4_PREFILL_ROWS=2048
export SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED=1 SARAGOSSA_QWEN4_PREFILL_DN_PREWORK=1
export SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM=0 SARAGOSSA_QWEN4_PREFILL_DN_BA_NAX=0
export SARAGOSSA_QWEN4_PREFILL_PROFILE=0 SARAGOSSA_RUST_TRACE_DISPATCH_PATH=0
export SARAGOSSA_FLASH_NEXT_PROFILE=0 SARAGOSSA_RUST_DECODE_PROFILE=0
cargo test --release --locked --lib --features metal,devtools qwen4_dn_abba \
  -- --ignored --nocapture --test-threads=1
```

With both switches requested, replace the test filter with
`qwen4_dn_exact_control` for the exact-mode control. It disables FAST
during both passes and checks the trunk state and next-token logit bits
with the two switches suppressed and requested.

The ABBA test warms A (both switches off) and B (requested switches) on one AR
session without MTP. It checks dispatch counts during warm-up, rejects
prefix reuse or a change in guarded chunk size, and reports the first token
for each arm. TTFT starts at prompt reset and ends after the greedy step on
the last prompt token. Throughput divides the full prompt length by TTFT.

For a separate GPU breakdown, repeat the command with
`SARAGOSSA_FLASH_NEXT_PROFILE=2 SARAGOSSA_RUST_DECODE_PROFILE=1`.
This mode reports each brick and stage for the first n−1 tokens, divided
by n. The prework arm includes history cost in the convolution stage.

## Projection sweep

With profiling disabled, run on a NAX device with the same checkpoint.

```sh
cargo test --release --locked --lib --features metal,devtools qwen4_dn_projection_tiles \
  -- --ignored --nocapture --test-threads=1
```

The probe prints the actual first DeltaNet layer's routes and times them
with deterministic activations. It includes activation and weight conversion,
checks the first, middle and last output rows, then takes the median GPU
duration of six passes alternating forward and reverse order.

For aligned u8 group-size-64 QKV, Z and output projections, the sweep
uses the original unrolled 64×64 vector tile as its FAST reference. It
includes 32×32, 32×64, 64×64 and a probe-only 128×64 specialization.
Dense f32 B/A bypass that selector. The probe compares the resident path
with the 64×32 bf16 NAX path and reports the sampled error. Tile timings
do not change production dispatch or establish end-to-end speedup.

## Dense B+A projection

`SARAGOSSA_QWEN4_PREFILL_DN_BA_NAX=1` opts the joined f32 B+A projection
into `gemm_nax_bf16_nt`. It defaults off. The selector requires batched
FAST prefill with at least 32 rows, 16 key heads, 32 value heads and a
64 × 2048 weight. Split gates, full input projections, exact prefill,
decode, verification, rollback captures and DFlash tap collection keep
their previous paths. A missing NAX pipeline falls back to the resident
matmul.

The kernel rounds activations and weights to bf16 and accumulates in f32.
It reuses the converted input from the preceding QKV+Z or Z projection
when available. With the first layer's checkpoint weights and deterministic
activations, the isolated 2048-row probe took 120 µs versus 264 µs for
dense QMV. The maximum absolute difference on the sampled rows was 0.0045.
**NOTE:** Enabling this path by default requires passing the held-out KL gate.

Run the synthetic oracle under the GPU lock. It checks every output against
an f32 CPU matmul with inputs in ±1 and weights in ±0.02. Maximum absolute
error and relative L2 must each stay within 0.005 on NAX and 0.00001 on
the f32 fallback. The synthetic NAX run measured a maximum absolute error
of 0.00231 against the CPU oracle. The fallback covers 31, 32 and 65 rows.
NAX also covers 2047 and 2048 rows. The controls must reproduce the
flag-off output bitwise.

```sh
cargo test --locked --lib --features metal,devtools -- \
  --ignored --nocapture --test-threads=1 --exact \
  metal_backend::tests::dn_prefill::dn_ba_nax_matches_cpu \
  metal_backend::tests::dn_prefill::dn_ba_reuses_projection_input
```

For end-to-end timing use the [separate-process AR probe](methodology.md#compare-the-combined-path)
`qwen4_warm_prefill_ttft` with only the B+A flag changed between arms.
Each discarded warm-up must issue one `gemm_nax_bf16_nt` with N=64 and
K=2048 per DeltaNet layer and chunk of at least 32 rows when enabled,
and none when disabled. A silent fallback fails the probe.

## Packed u8 projections

`SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM` defaults to `2x2`. Four SIMD groups
each compute 32 × 32 elements of a 64 × 64 output tile. The alternative
`4x1` gives each group 16 × 64 elements. For compatibility, `1` and `on`
still select `4x1`. Set `0` or `off` to restore the original FAST path.
Both variants prefetch the next 64-wide K group's packed weights and
affine parameters into registers. Two alternating 9 KiB
threadgroup banks allow one barrier per K group. The extra bank and
registers can reduce occupancy. The [12-block ABBA comparisons](../design/configuration.md#flash-next-kernel-defaults)
measured 1.0071× at 4k and 1.0091× at 32k for `2x2`.

Only batched FAST prefill with native NAX (Metal 4 and Apple GPU family 10),
16 key heads and 32 value heads can select these kernels. They replace
the aligned gs64 unrolled u8 tile for QKV and Z (joined or split) and the
output projection, starting at 32 rows. The engine keeps the original
selector if native NAX or the unrolled tile is unavailable, or if the
u8 loader is disabled.

Dense B/A, QSA, verification, rollback captures, DFlash taps, decode and
exact prefill keep their usual kernels. Both schedules use one lazy library
with the same NA source as FAST, including `SARAGOSSA_RUST_KERNELS_PATH`.
Each pipeline compiles on first use. If the default fails to build, the
engine warns once and falls back to the original selector. An explicit
schedule propagates the build error. Names are case-insensitive. Invalid
settings and explicit requests with FAST disabled warn once and leave
the optimization off.

The activation conversion, bf16 affine rounding, K16 accumulation order
and f32 stores follow FAST. Check every output bit against FAST and
compare with the f32 CPU oracle before timing. The synthetic test uses
nonzero weight offsets, guarded outputs and partial tiles up to 2048 rows.
Run under the GPU lock on a Metal 4 device with NAX.

```sh
cargo test --release --locked --lib --features metal,devtools -- \
  --ignored --nocapture --test-threads=1 --exact \
  metal_backend::tests::na_gemm_u8_fast::dn_u8_gemm_matches_fast_and_cpu
```

For the checkpoint probes above, supply the model and prompt ID paths.
Set `SARAGOSSA_DEV_LAYER_LIMIT=4` for one complete block during development.
Unset it for full-depth comparisons at 4096 and 32768 tokens. Keep the
pipelined scan on, prework off and profiling off in both arms.

```sh
export SARAGOSSA_QWEN4_PREFILL_FAST=1 SARAGOSSA_QWEN4_PREFILL_ROWS=2048
export SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED=1 SARAGOSSA_QWEN4_PREFILL_DN_PREWORK=0
export SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM=4x1 SARAGOSSA_QWEN4_PREFILL_DN_BA_NAX=0
cargo test --release --locked --lib --features metal,devtools -- \
  --ignored --nocapture --test-threads=1 --exact \
  decode_resident::flash_next::tests::dn_measure::qwen4_dn_u8_identity \
  decode_resident::flash_next::tests::dn_measure::qwen4_dn_projection_tiles
for layout in 4x1 2x2; do
  SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM=$layout \
    cargo test --release --locked --lib --features metal,devtools qwen4_dn_u8_abba \
    -- --ignored --nocapture --test-threads=1
done
```

The identity test compares trunk state and next-token logit bits with
both layouts requested, first in exact mode and then in FAST. The tile
sweep includes both schedules by default on native NAX. The u8 ABBA probe
varies only the GEMM and counts dispatches during warm-up. The separate
`qwen4_dn_abba` scan and prework probe pins u8 GEMM off in both arms.

At full depth, run the DFlash control with both candidates requested.
It first checks that both kernels ran without taps. It then verifies zero
candidate dispatches and compares the tap bytes with both flags off and on.
Only the target checkpoint is needed.

```sh
unset SARAGOSSA_DEV_LAYER_LIMIT
for layout in 4x1 2x2; do
  SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM=$layout SARAGOSSA_QWEN4_PREFILL_DN_BA_NAX=1 \
    cargo test --release --locked --lib --features metal,devtools -- \
    --ignored --nocapture --test-threads=1 --exact \
    decode_resident::flash_next::tests::dn_measure::qwen4_dn_tapped_prefill_identity
done
```
