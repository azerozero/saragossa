# Trace Flash-Next in Perfetto

Set `MODEL` to a local Flash-Next checkpoint and `IDS` to a prompt ID file.
Use one fresh, writable JSON path per process. For AR use depth 0. For MTP
use a checkpoint with the draft head and repeat with depth 1.

```sh
out=$(mktemp -d)
python3 -I -B tools/gpulock.py run --owner qwen-trace --prio 25 -- \
  env SARAGOSSA_QWEN4_PREFILL_PROFILE=1 SARAGOSSA_RUST_DECODE_PROFILE=1 \
      SARAGOSSA_TRACE_CHROME="$out/trace.json" \
  saragossa qwen4-greedy "$MODEL" --backend metal --timings \
    --input-ids "@$IDS" --max-tokens 32 --mtp-depth 0
open https://ui.perfetto.dev
```

`SARAGOSSA_RUST_DECODE_PROFILE=1` disables encode-ahead, so this trace
shows serial command recording for both AR and MTP.

Choose **Open trace file** and select `$out/trace.json`, or drop the file on
the timeline. The trace contains stage names and timings. Keep trace files
outside the checkout.

- The path alone writes one `accelerations` instant at the first session
  start and enables no profiler. The prefill flag covers prefill,
  including replay and MTP seeds. The decode flag covers prefill and decode.
  With `devtools`, `SARAGOSSA_FLASH_NEXT_PROFILE=1` or `2` also enables both.
  That profiler still uses its own encoder counters for its existing report.
- With FAST off and no suffix, legacy MTP replays every prompt token.
  Prefill covers the head replay and the trunk verification and acceptance
  before the last prompt token. Its final trunk step belongs to decode.
- Ordinary Chrome export adds no GPU synchronization, command buffers or
  encoder boundaries. GPU section sampling below adds counter work.
  While tracing, the writer serializes allocation, JSON encoding, seeking
  and appending under a mutex. This can perturb host timings. Use separate
  runs for throughput. Each process truncates the file once and keeps it
  readable after completed appends. The file grows without a size cap.
  Thread-local tracks and GPU origins expire when the submitting thread exits.
  A write error or poisoned writer warns once and disables further tracing.
  A failed inference step can return before its open spans are emitted.
- Chrome complete events use microseconds. Host tracks share a monotonic
  `Instant` origin. The wait covers the blocking call, excluding overlapped
  staging and duty pacing. The accept scope includes any rollback. A full
  acceptance can complete entirely on the host. GPU tracks use completed
  command buffers' `GPUStartTime` and `GPUEndTime`, relative to the first
  valid buffer on each submitting thread. Invalid GPU pairs are skipped.
  Compare gaps within one clock and thread only. Matching horizontal positions
  across clock domains do **not** establish concurrency or queue latency.

## Attribute a Flash-Next decode step to sections and kernels

Set `BIN` to the absolute path of a `saragossa` binary built from this checkout.
Set `MODEL` to the checkpoint directory and `IDS4096` to the path of a file
containing exactly 4096 comma-separated token IDs.
Start with 8–16 generated tokens. For sections alone, run the target under
the GPU lock with both trace variables set.

```sh
out=$(mktemp -d)
python3 -I -B tools/gpulock.py run --owner qwen-trace --prio 25 -- \
  env SARAGOSSA_TRACE_CHROME="$out/sections.json" SARAGOSSA_TRACE_GPU_SECTIONS=1 \
  "$BIN" qwen4-greedy "$MODEL" --backend metal --timings \
    --input-ids "@$IDS4096" --max-tokens 16 --mtp-depth 0
```

For kernel intervals, capture the **same run** as its Chrome trace. The
[recording wrapper](metal-trace.md) takes its own lock, forwards the trace
variables and runs `xcrun xctrace record --template 'Metal System Trace' --time-limit 30s`
with a launch window. The limit includes loading and prefill. Check that the
target finished, and adjust it if necessary.

```sh
SARAGOSSA_TRACE_CHROME="$out/run.json" SARAGOSSA_TRACE_GPU_SECTIONS=1 \
  tools/metal_trace.sh record --output "$out" --time-limit 30s -- \
  "$BIN" qwen4-greedy "$MODEL" --backend metal --timings \
    --input-ids "@$IDS4096" --max-tokens 16 --mtp-depth 0
python3 -I -B tools/xctrace_to_perfetto.py "$out"/*.trace --process saragossa \
  --merge "$out/run.json" --top 20 -o "$out/merged.json"
open https://ui.perfetto.dev
```

Choose **Open trace file** and load `merged.json` or `sections.json`.

- **Host** spans show staging, encoding, submission (including the thermal
  guard) and blocking waits. **GPU command buffers** show elapsed device
  time. Each submitting thread has its own GPU origin. Keep comparisons
  within a clock domain.
- **GPU sections** appear inside AR buffers, MTP draft and target verification.
  Inspect `layer` (zero-based, null outside layers), `launches` and
  `sampling_mode`. QSA includes index selection and top-k. Other slices cover
  DeltaNet, HC, routed MoE including the router and combine, the shared expert,
  PLE, final norm/mixer and lm_head/argmax. Fused work stays with its dispatch,
  so the last HC combine can include the final norm. Shared and routed work
  can alternate. Batched verification reports one merged MoE on the generic
  path or in builds without `devtools`.
  The **GPU section totals** instant sums milliseconds and launches by kind.
  The first valid sample is anchored to the buffer start. Gaps are preserved.
  Invalid pairs and intervals outside the buffer are omitted. Each buffer
  holds at most 4096 samples (2048 pairs). A truncated step runs its remaining
  work unsampled.
- **Metal kernels (xctrace)** shows recorded compute intervals. The converter
  queries `xctrace export --toc` then selects only the GPU intervals table
  with `--xpath`. Missing tables produce a list of schemas. Use the process
  name shown by Instruments, or omit `--process` to include all processes.
  Some recordings expose only command labels. Those rows can span multiple
  kernels. The printed ranking sums interval time and counts over the whole
  capture, including prefill. Overlapping intervals can exceed wall time.
  Without `--merge` the earliest compute interval starts at zero. A merge
  aligns the first GPU buffer starts, approximating the Instruments start
  with the first selected compute interval if needed. This single offset
  cannot correct drift, missing lead-in work or unrelated GPU activity.

The switch requires a nonempty `SARAGOSSA_TRACE_CHROME` and enables decode
profiling itself. Leave `SARAGOSSA_FLASH_NEXT_PROFILE` unset because that
profiler takes precedence for encoder boundaries. With no timestamp counter,
the ordinary trace remains available. Dispatch sampling keeps the single
compute encoder and inserts sampling barriers. Stage sampling opens one
compute encoder per contiguous section. For example, three HC sections,
one attention section and three to five alternating MoE sections per layer
give roughly **7–9 encoders per layer** plus PLE, the mixer and the head,
versus one compute encoder per token. Both modes add one resolve blit in
the same command buffer. Extra boundaries can serialize work and change
timings. Use these runs for attribution and measure throughput separately
with profiling off.

## Compare a decode lever

Use one session and one request per file. The `accelerations` event records
each switch’s value and source (`env`, `profile`, `default` or `declined build`),
the device, native NAX support, compiled NAX matmul availability and actual
use. The first request adds MTP depth. Lazy build failures update the same
event. Section arguments such as `encode`, `moe`, `matmul` and `topk` show
which paths ran. The comparator prints the switch diff first. Repeat
`--lever KEY` for each expected change, including source changes. Use
`--allow-extra-diff` to allow other switch changes. Both traces must match
on sampling mode, ordered decode buffer kinds and count after `--skip`,
and any model and prompt metadata. New traces identify the local checkpoint
by a hash of its path and config, and the prompt by a hash of its token IDs.
If both snapshots are missing, the tool can only check the remaining metadata.
It rejects empty, clipped or truncated steps. Positive A−B means time saved
per step. Each share uses the sum of GPU section savings as the denominator.
Host spans and Metal intervals are reported separately. Kernel attribution
uses the approximate interval start. Stage-boundary splitting is for
attribution only. Measure end-to-end gain with `cargo xtask abba` and tracing
disabled.

For the MoE experiment, use a binary with both tracing and the three-dispatch
MoE implementation. A build with only the legacy driver reports
`SARAGOSSA_QWEN4_MOE_DECODE` and `SARAGOSSA_QWEN4_ENCODE_AHEAD` as
`declined build` and retains the requested values. A request alone cannot
establish a gain. Check that the path actually changes on eligible layers.

```sh
out=$(mktemp -d)
for moe in 0 1; do
  python3 -I -B tools/gpulock.py run --owner qwen-trace --prio 25 -- \
    env SARAGOSSA_TRACE_CHROME="$out/moe-$moe.json" SARAGOSSA_TRACE_GPU_SECTIONS=1 \
        SARAGOSSA_QWEN4_MOE_DECODE="$moe" \
    "$BIN" qwen4-greedy "$MODEL" --backend metal --timings \
      --input-ids "@$IDS4096" --max-tokens 16 --mtp-depth 0
done
python3 -I -B tools/perfetto_compare.py "$out/moe-0.json" "$out/moe-1.json" \
  --label-a off --label-b on --skip 2 --lever SARAGOSSA_QWEN4_MOE_DECODE \
  --out "$out/compared.json"
```

Open `compared.json` in Perfetto for the two aligned runs and per-step A−B
counters in milliseconds. Each host timeline starts at its first matched
span because its clock is independent. For a kernel breakdown, substitute
the two corresponding merged traces from the previous recipe. Run
`python3 -I -B tools/test_perfetto_compare.py` for the CPU-only self-test.

## Disabled path and measurement

The first Flash-Next checkpoint load resolves the exact environment name
once per process. An absent or empty path gives each session two empty
optional timing sinks and no snapshot. Each trace stage checks an `Option`
during staging, encoding, submission or acceptance. A timed scope also tests
its optional start at completion. With no sink these checks skip all trace
clocks, failure flags, locking, allocations, GPU timestamp reads, writes and
diagnostics. Dispatch annotations check thread-local recording state.
Ordinary AR timers and any independently selected profilers still run.
There is one inference path in the binary.

The CPU test `disabled_trace_has_no_clock_or_output` opens a synthetic
checkpoint with the path removed and all three switches requested. It exercises
the session's actual sink selection with counters off and on, checks that
no stage starts a timer and captures stderr. This checks the disabled
contract up to the Metal boundary. It does not measure throughput.

GPU overhead is **unmeasured**. To measure it, build the parent of the
tracing series (A) and the candidate (B) in release mode with matching
features. Unset the trace variable in both. Under the same GPU lock,
warm both binaries, then repeat A–B–B–A blocks with identical model, prompt
IDs, token budget, flags and power and thermal limits. Run AR and MTP separately.
Compare generated token bytes and diagnostic fields (excluding elapsed
values and build IDs) before comparing throughput. Record revisions, hardware,
block count, paired B/A throughput and its confidence interval with the run.
Do not infer a zero-cost result from the source or CPU test.

## Convert an older log

```sh
python3 -I -B tools/trace_to_perfetto.py run/*/serve.log -o "$out/old.json"
open https://ui.perfetto.dev
```

Each input gets its own process. `qwen4_prefill_profile` millisecond totals,
`FR_LOAD` and `FR_RESULT` host nanoseconds, GPU counts ending in `_gpu_ns`
and valid GPU span/union summaries have no start time. Each field uses its
own **duration only** track, concatenated in log order, with
`args.synthetic=true`. These totals may overlap. Never add them to recover
elapsed time. The converter discards tokens, hashes and unrelated log text.

For measured intervals, use `FR_INTERVAL {"stage":"verify","clock":"GPU counter ns","begin_ns":1000,"end_ns":2400}`
or `FR_INTERVALS {"stage":"draft","intervals":[[1000,1300],[1200,1600]]}`.
The converter also accepts `record.intervals`, `start_ns` in place of
`begin_ns`, and `interval stage=verify clock=host start_ns=100 end_ns=300`.
It rebases each file and clock independently and separates crossing slices.

A pair must use one complete endpoint family. GPU-prefixed pairs use
`Metal GPUStartTime`. Unlabelled pairs inherit the enclosing clock, including
`record.clock`. Conflicting or partial pairs are skipped. The converter reads
up to 64 MiB total and 100,000 spans. Interval labels are limited to 1,024
characters. It streams duration events to a temporary file and sorts
measured intervals one input at a time. Output must be distinct
from all input files, including hard links. Exceeding a limit leaves any
previous output intact.
