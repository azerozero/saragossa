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
  start and enables no profiler. The first session installs a thread-local
  observation scope per step for lazy build failures. Only successful NAX
  choices check that scope for first use, then that check stops.
  The prefill flag covers prefill,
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

## Inspect Flash-Next sections and Metal encoders

Set `BIN` to the absolute path of a `saragossa` binary built from this checkout
with `metal,devtools` for the `qwen4-greedy` command. The engine also supports
sections with just `metal`.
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

The default **Metal System Trace** gives GPU activity intervals per encoder
in `metal-gpu-intervals`. In ordinary Flash-Next AR decode a single serial
compute encoder contains the dispatches for a token. Expect one interval per
step on this path. An encoder can also have several active intervals, as
seen during prefill. Stage sampling splits the encoder at section boundaries.

To see encoder intervals alongside sections, capture both in the **same run**.
The [recording wrapper](metal-trace.md) takes its own lock and forwards the
trace variables. The time limit includes loading and prefill. Check that
the target finished before interpreting the trace.

```sh
out=$(mktemp -d)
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
  can alternate. Both builds split the rows path at the same boundaries.
  A folded `moe=fused3` includes the shared expert in its three launches.
  For `moe=legacy7`, add the routed and shared **launch counts** of the
  layer to recover all seven launches. The intervals can overlap. Other single-row fallbacks use `moe=legacy`.
  The generic rows fallback can also contain a merged MoE.
- Each recorded buffer owns its counter pairs and shared sample storage until
  completion. An AR successor and a prepared MTP verifier can record while
  the preceding buffer runs. Cancelled recordings emit no steps.
  `encode` records `serial` or `ahead` for the submitted buffer.
- **GPU section totals** gives three times per kind per command buffer.
  In `dispatch` mode, each section is an envelope from its first dispatch
  start to its last dispatch end. All three times include inter-encoder
  gaps inside that envelope. For kernel time alone, sum the **GPU dispatch**
  durations.
  `union_ms` counts each covered instant once. `exclusive_ms` counts the
  part of that union with no other kind active. `sum_ms` adds all pass
  lengths, including concurrent work. `launches` is always additive.
  The `all` row measures the union across kinds, the time covered by
  exactly one kind, and the sum of all spans. All counter modes use
  paired Metal CPU/GPU timestamps before and after the
  work to convert counter ticks to nanoseconds. The first reserved start
  anchors the sections to the buffer start. The offset is approximate.
  If that sample is invalid, later samples cannot replace it. The command
  clock and counters disagreed by up to one 41.67 ns tick on M5 Max.
  The 85 ns tolerance allows two ticks plus integer rounding. A section
  that starts inside the buffer and overruns by at most 85 ns can finish at
  the last whole nanosecond inside the parent. Its `end_adjustment_ns`
  records the correction. Both the slice and totals use that end.
  Larger overruns and wholly outside sections count as `clipped`.
- Each expected pair counts once in
  `expected = emitted + invalid + clipped + dropped + unresolved`.
  `invalid` covers unusable samples or parent times. `outside_buffer`
  repeats `clipped` for older readers. `unresolved` covers reserved pairs
  missing from readback, including failed resolution or calibration.
  `dropped` counts sections that could not reserve a pair.
  The limit is 4096 samples (2048 pairs) per buffer. Section mode keeps
  encoding the tail and reports dropped pairs. Dispatch mode fails at the limit.
- In section mode **GPU untracked** slices cover the complement of the measured union
  in a complete parent. `untracked_ms` includes the internal gaps and the
  remaining buffer edges. The latter appear at the end because the first
  sample anchors the trace. Their true split between startup and teardown
  is unknown. Internal gaps name the adjacent passes, layers and zero-based
  index of the following section. These inferred intervals have no launches
  and never count as samples. Incomplete steps omit them.
- **Metal encoders (xctrace)** shows labelled compute intervals, excluding
  blits. Inspect `process`, `pid`, `cmdbuffer-id`, `encoder-id` and
  `gpu-submission-id` in the slice arguments. The ranking sums time and
  counts rows across the whole recording, including prefill. Overlapping
  intervals can exceed wall time. One label can cover many kernels.

The converter queries `xctrace export --toc` and selects tables with
`--xpath`. For multiple runs, pass `--run NUMBER` from the TOC (one-based
position if unnumbered). Each requested table must be unique in that run.
`--process saragossa` also matches the launch PID when Instruments keeps
the Python helper's name after `exec`. For ambiguous names, pass a PID or
`'name (PID)'` from the diagnostic. Omit the filter to include all processes.

For whole-run imports without `--merge`, the earliest selected interval
starts at zero. Use this mode if the Chrome file contains only
`accelerations`. A whole-run merge needs a GPU
command buffer in that file. It aligns the first GPU buffer starts, using
the first selected interval when Instruments lacks a buffer start. The
offset can be misleading if Instruments includes prefill and the Chrome
trace starts at decode. It cannot correct drift or unrelated GPU activity.

### Shader Timeline and per-dispatch timing

On an M5 Max with Xcode 27.3, the stock template reported Shader Timeline
disabled. Both `metal-shader-profiler-intervals` and
`gpu-shader-profiler-interval` appeared in the TOC with zero rows. The
2,068 rows in `metal-gpu-execution-points` matched the start and end of all
1,034 GPU intervals exactly by submission ID and timestamp. The `function`
values 1 and 2 mark those edges. They supply no additional dispatch boundaries.
The 4,096-token prompt and 16-token AR run produced 30 non-blit compute
intervals across 18 encoders, including 16 single-interval decode encoders.

For **approximate time by shader during decode**, request
[Shader Timeline](https://developer.apple.com/videos/play/wwdc2020/10605/?time=445)
with section profiling off. Use one fixed-count AR request. Set `BIN`,
`MODEL` and `IDS4096` as above. The wrapper takes the GPU lock. The
decode profiler disables encode-ahead and writes GPU command times to
the Chrome file from this same run.

```sh
set -eu
out=$(mktemp -d)
echo "$out"
unset SARAGOSSA_TRACE_GPU_SECTIONS SARAGOSSA_FLASH_NEXT_PROFILE SARAGOSSA_QWEN4_SUFFIX
SARAGOSSA_TRACE_CHROME="$out/run.json" SARAGOSSA_RUST_DECODE_PROFILE=1 \
  tools/metal_trace.sh record --owner astra-vis --prio 25 \
    --shader-timeline --output "$out" --time-limit 40s -- \
    "$BIN" qwen4-greedy "$MODEL" --backend metal --timings \
      --input-ids "@$IDS4096" --max-tokens 64 --mtp-depth 0
xcrun xctrace list runs --input "$out"/*.trace --verbose | grep 'Shader Timeline: Enabled'
python3 -I -B tools/xctrace_to_perfetto.py "$out"/*.trace --process saragossa \
  --shader-timeline --window decode --merge "$out/run.json" --top 30 \
  -o "$out/decode.json" > "$out/top.txt"
cat "$out/top.txt"
```

The [template copy is experimental](metal-trace.md#request-shader-timeline).
Verify that Instruments reports Shader Timeline enabled and that the
converter finds labelled compute samples in `metal-shader-profiler-intervals`.
It fails if the table is missing or empty. The **Metal shader samples
(xctrace)** track uses sample durations and ranks by shader name, falling
back to function or pipeline labels. Omit `--window decode` to rank the
whole capture. Omit both `--shader-timeline` and `--window decode` to
inspect the encoder track.

#### How the decode window is selected

`--window decode` defaults to Shader Timeline. Add `--encoders` to use
the stock template instead. The converter groups compute
intervals from `metal-gpu-intervals` by `cmdbuffer-id` for one PID and GPU.
Several active intervals can belong to one buffer. Each AR buffer counts
as one step, including the first step that consumes the last prompt token.

1. With `--merge`, the converter looks for complete `AR step` events on the
   Chrome GPU track (PID 2). If their arguments contain `cmdbuffer-id`,
   it matches distinct IDs in order. Partial or conflicting IDs fail.
2. The current engine emits GPU times without IDs. The converter takes the
   last N compute buffers, where N is the Chrome AR step count. The preceding
   buffers must match the prefill count. One time offset must fit all selected
   encoder spans inside their respective Chrome GPU slices. Host timestamps
   play no role. The merged file keeps the original Chrome events.
3. For an older recording without Chrome GPU slices, omit `--merge`. The
   selected PID must have exited successfully from `qwen4-greedy` with
   `--mtp-depth 0` and an explicit `--max-tokens N`. The buffer immediately
   before the last N must contain a bulk prefill sample (`steel_attention_*`,
   `moe_seg_*`, `gemm_nax_*` or `flash_next_ple_conv_add_rows_*`). The same
   boundary check applies if Chrome has only AR slices. The converter
   rejects a tail with bulk prefill samples, conflicting counts or
   overlapping buffers.

Only samples wholly inside active decode encoder intervals are imported.
The sample arguments include the buffer ID and zero-based `decode_step`.
Without Chrome GPU slices, zero is the first decode encoder start.
The table drops numeric pipeline suffixes and groups specializations of
`affine_qmv`, `dense_qmv`, `flash_next_index_topk_decode`, `argmax`,
`steel_attention`, `moe_seg` and `gemm_nax`. Perfetto keeps the original names.

Each family reports its sampled time divided by **all** selected steps and
its share of total GPU step time. With no Chrome GPU times, the first
encoder start to the last encoder end in each buffer approximates step time.
Overlaps count once per family. Different families can overlap.
The **inter-dispatch / idle** estimate subtracts the union of all sampled
intervals from the union of active encoder intervals, including families
outside `--top`. It excludes gaps between encoders. Short dispatches can
escape sampling, so the residual includes unobserved work and cannot
establish GPU idleness. Sample rows do not count launches.
Run `python3 -I -B tools/test_xctrace_to_perfetto.py` for offline tests.

## Record and merge one AR request with xtask

Use a release `saragossa` executable built with `metal,devtools`. Set `BIN`,
`MODEL` and `IDS4096` as above. Start xtask outside gpulock. It checks the
prompt length, pins the binary and checkpoint, and requests its own ticket.
The usual rest, admission, competitor, temperature, pause and retry rules apply.

```sh
out=$(mktemp -d)/profile
SARAGOSSA_QWEN4EXP_DIR="$MODEL" cargo xtask profile --metal \
  --bin "$BIN" --ids "$IDS4096" --len 4096 --tokens 64 --dispatch \
  --owner astra-vis --prio 25 --top 20 --out "$out"
```

Instruments launches a helper that registers the target process group
before replacing itself with `saragossa qwen4-greedy`. The lock holder
stops any surviving group members before releasing the ticket, even if
the watchdog kills the worker. Instruments stops recording 60 seconds
before the `--timeout-secs` watchdog so it can save the trace. For timeouts
under 120 seconds it uses half the time to record. Loading and prefill
count toward the recording limit.

The request uses the Metal backend, timings, the ID file, a fixed token
count and MTP depth zero. The recorder
passes an absolute `SARAGOSSA_TRACE_CHROME` path and enables
`SARAGOSSA_RUST_DECODE_PROFILE=1` for serial GPU command times. Choose one
length and one of the following counter settings.

| Option | Engine setting | Top table |
| --- | --- | --- |
| Neither counter flag | Unset | Encoder intervals |
| `--sections` | `SARAGOSSA_TRACE_GPU_SECTIONS=1` | Encoder intervals plus section slices in Perfetto |
| `--dispatch` | `SARAGOSSA_TRACE_GPU_SECTIONS=dispatch` | Exact kernel time and dispatch counts |

With `--dispatch`, xtask accepts up to 255 tokens per capture. The
converter allows 768,000 rows per decode table after process selection.
That leaves room for two intervals per encoder at 745 launches per step
plus 2,000 prefill encoders, with a further 2x margin for the converter's
distinct-id and byte budgets, which are estimates. Each full export still has a hard limit of
1,000,000 rows, with separate bounds on bytes, XML elements and references.

The default template is Metal System Trace. Add `--shader-timeline` for
the experimental sample track. With that option the table ranks sampled
shaders unless exact dispatch counters are present.

After release of the GPU lock, xtask exports the selected run and merges
the decode window with the original Chrome events in `decode.json`. It
prints the table and saves it in `top.txt`. The usual first attempt leaves
`job-1.trace` and `job-1.chrome.json` in the same private directory. Retries
have distinct stems. A partial AR count or missing requested counters fails
conversion. If export fails after a successful recording, use
`cargo xtask resume "$out/partial.json"` to repeat conversion from that capture.
The [shell wrapper](metal-trace.md) remains available for arbitrary targets.

## Exact dispatch timing and overhead by difference

To capture without Instruments, change the section example to
`SARAGOSSA_TRACE_GPU_SECTIONS=dispatch` and keep `SARAGOSSA_TRACE_CHROME`.
This mode requires stage-boundary timestamps and a separate compute encoder
per Flash-Next decode launch. It rejects the simultaneous devtools brick
profiler (`SARAGOSSA_FLASH_NEXT_PROFILE=1` or `2`).
Each **GPU dispatch** slice carries its
pipeline label as the name and records the section, layer, zero-based
`section_index` and zero-based `dispatch_index` within the command buffer.
The parent **GPU section** spans its first to last child. Its envelope can
include gaps. The summary counts expected and emitted *dispatch pairs* and
reports the number of section envelopes separately in `sections`.
A 745-launch step uses 1490 samples. The next launch after 2048 fails
encoding before submission because the command buffer has 4096 samples.

**Splitting removes overlap and adds encoder cost.** Each calibrated
duration measures a real kernel invocation under this split schedule.
The gaps between these encoders cannot measure production overhead.
Dispatch traces therefore omit inferred untracked intervals. Compute the
residual only by difference, using an independent untraced measurement of
the same workload, hardware and switches. A negative result is possible.
It can reflect lost overlap or measurement variation. It cannot establish
idle time or the cost of a particular barrier.

The converter and `perfetto_compare.py` group dispatches by kernel family, sum their durations
and divide by the number of retained steps. They show total counts and counts
per step. The residual subtracts the **full** kernel sum, including families
outside `--top`, from untraced milliseconds per step. Pass a measured
`--untraced-ms` to either tool or to xtask with `--dispatch`. In a comparison,
repeat the flag for B or supply one common baseline. Alternatively use a
passed AR decode ABBA campaign. Choose the corresponding arm for a single
capture. The comparator reads both arms in A, B order. With xtask, pass
`--dispatch --abba "$ABBA/results.json" --abba-arm B`. It selects the
recorded prompt length automatically.

```sh
python3 -I -B tools/xctrace_to_perfetto.py "$out/job-1.trace" \
  --process saragossa --encoders --window decode --merge "$out/job-1.chrome.json" \
  --abba "$ABBA/results.json" --abba-len 4096 --abba-arm B --top 20 \
  -o "$out/with-baseline.json"
python3 -I -B tools/perfetto_compare.py "$A" "$B" --skip 2 \
  --lever SARAGOSSA_QWEN4_MOE_DECODE --abba "$ABBA/results.json" --abba-len 4096
```

The importer uses the arm's request median in nanoseconds divided by one
million and by the decode token count from scored takes. Warm-ups do not
supply that divisor. Select `--abba-len` for a multi-length campaign.
Check that the prompt, checkpoint and arm settings match the captures.
Use `--encoders --window decode` for stock encoder intervals or
`--shader-timeline --window decode` for samples. Both retain the exact
counter result when merging a dispatch capture.

### Section sampling overhead

`SARAGOSSA_TRACE_GPU_SECTIONS=1` requires a nonempty
`SARAGOSSA_TRACE_CHROME`. It enables command
spans and launch counts while preserving the normal encode-ahead policy.
Leave `SARAGOSSA_RUST_DECODE_PROFILE` unset to keep that policy.
Leave `SARAGOSSA_FLASH_NEXT_PROFILE` unset because that
profiler takes precedence for encoder boundaries. With no timestamp counter,
the ordinary trace remains available. For sections, dispatch-boundary
sampling keeps the single compute encoder and inserts sampling barriers. Stage sampling opens one
compute encoder per contiguous section. For example, three HC sections,
one attention section and three to five alternating MoE sections per layer
give roughly **7–9 encoders per layer** plus PLE, the mixer and the head,
versus one compute encoder per token. Both modes resolve the reserved
samples on the CPU after command completion. Extra boundaries can change
timings. Use these runs for attribution and measure throughput separately
with profiling off.

For a short diagnostic run, add `SARAGOSSA_TRACE_GPU_SECTIONS_DEBUG=1`
to the section capture. On stderr, `gpu_sections_debug` reports the last
two pairs of each buffer, including raw ticks and both CPU/GPU calibration
points. Before any correction, `overrun_ns` subtracts the command buffer
duration from the calibrated interval between the **first reserved start**
and that pair's end. It excludes the delay from calibration to the first
sample. A negative value means the pair ends inside the anchored interval.
An invalid calibration or interval yields `unavailable`.

The synthetic identity tests compare sections off and on in separate
processes. They cover AR cancellation, a standalone 2048-wide folded MoE,
MTP draft, batched verification and serial replay. The 64-wide mini trunk
exercises the fallback. In test builds only, CI can set
`SARAGOSSA_TEST_ALLOW_NO_COUNTERS=1` on devices without a timestamp set.
It then checks the actual split encoders, labels, launch counts, ordering,
host and command spans, and output bits using an untimed plan. No GPU
durations are invented. An advertised timestamp set always requires full
sample and timing checks, including the final head.

### Stage sampling can reverse the apparent effect of folding

On a 40-layer M5 Max capture, the traced fused buffers took 10.081 ms per
AR step versus 9.170 ms for legacy after two warm-ups. An independent
untraced ABBA found fused about 0.94 ms/step faster. Section tracing
perturbs this comparison. The old captures also lacked the final head
sample, so only the internal gaps and completed parent times are useful
for this diagnosis.

In all 16 fused steps the two large gaps precede sections 80 and 160,
the final HC combine of layers 15 and 31. Internal gaps averaged 1.069 ms
per step versus 0.028 ms in legacy. The three folded dispatches are already
inside the preceding MoE encoder. The next operation in the layer is the
HC encoder switch and its buffer barrier. There is no intervening model
dispatch, CPU wait or counter resolve. Stage sampling ends one compute
pass and starts another there. Resolution runs after completion. The gaps
also occur on the first serial recording. Encode-ahead records the next
buffer on the CPU and never submits it in the middle of this one.

The observable boundary is a gap between sampled encoders. The timestamps
cannot distinguish driver scheduling, synchronization and device idle
time. Keep that time untracked. To isolate the overhead, compare the same
switch arms with sections off and on, then repeat with encode-ahead off.
Use an untraced ABBA for the throughput decision.

## Compare a decode lever

Use one session and one request per file. The `accelerations` event records
the device, NAX availability and use, and each switch’s value and source.
The first resolved request supplies generation mode, MTP depth, suffix mode
and prompt digest. A failed lazy build can amend the event. An oversized
amendment warns and leaves the previous snapshot intact. `model_sha256`
identifies the serialized checkpoint configuration. Identical configurations
can have different weights, so use the same checkpoint for both runs.

The comparator prints the switch diff and the observed per-section path
changes. A section can report several choices joined by `+`. Repeat
`--lever KEY` for each expected switch change, including source changes.
`--allow-extra-diff` permits additional switch changes. Device, sampling mode,
workload metadata and ordered decode stages must agree. Each measured buffer,
including warm-up, must have one complete summary matching its slices and
launch counts. Missing, unresolved, invalid, clipped or truncated measurements fail
comparison. Overlapping samples are valid in either mode. A warning flags
any retained step where the sum exceeds the union by more than 10% for a
row or the whole step. Kernel deltas require full matched
coverage of the retained launches on both sides. A kernel that intersects
multiple passes or a partial export still permits a section comparison.

Positive A−B is time saved per step. The tables average the union and
exclusive time computed separately in each buffer. The layer table treats
different layers as different groups. When one driver folds the shared
expert into MoE, the comparator relabels that layer on both sides before
computing either metric. The sum columns diagnose overlap only. The
command buffer and, in section mode, its untracked time appear separately. Older summaries
with only `ms` are checked against the sum and recomputed from the slices.
A switch may have no observed effect when the driver declines a shape. Confirm a change from
`legacy7` to `fused3` on eligible layers. Measure end-to-end performance
separately with tracing off.

```sh
out=$(mktemp -d)
for moe in 0 default; do
  (
    unset SARAGOSSA_QWEN4_MOE_DECODE RETI_QWEN4_MOE_DECODE
    unset SARAGOSSA_QWEN4_ENCODE_AHEAD RETI_QWEN4_ENCODE_AHEAD
    unset SARAGOSSA_RUST_DECODE_PROFILE RETI_RUST_DECODE_PROFILE
    unset SARAGOSSA_FLASH_NEXT_PROFILE RETI_FLASH_NEXT_PROFILE
    if [ "$moe" = 0 ]; then export SARAGOSSA_QWEN4_MOE_DECODE=0; fi
    python3 -I -B tools/gpulock.py run --owner qwen-trace --prio 25 -- \
      env SARAGOSSA_TRACE_CHROME="$out/moe-$moe.json" SARAGOSSA_TRACE_GPU_SECTIONS=1 \
      "$BIN" qwen4-greedy "$MODEL" --backend metal --timings \
        --input-ids "@$IDS4096" --max-tokens 16 --mtp-depth 0
  ) || exit 1
done
python3 -I -B tools/perfetto_compare.py "$out/moe-0.json" "$out/moe-default.json" \
  --label-a off --label-b default --skip 2 --lever SARAGOSSA_QWEN4_MOE_DECODE \
  --out "$out/compared.json"
```

Open `compared.json` in Perfetto for the two aligned runs and per-step A−B
counters in milliseconds. Each host timeline starts at its first matched
span because its clock is independent. The comparator excludes encoder
intervals and Shader Timeline samples from kernel launch coverage. Run
`python3 -I -B tools/test_perfetto_compare.py` for the CPU-only self-test.

## Disabled path

Flash-Next resolves observation once when opening a session. A nonempty
`SARAGOSSA_TRACE_CHROME` path selects the active observer, including when
`SARAGOSSA_TRACE_GPU_SECTIONS=1` or `dispatch` requests counters. The section
switch alone has no effect. The other opt-ins are the devtools brick
profiler, `SARAGOSSA_QWEN4_DECODE_TRACE`, `SARAGOSSA_RUST_TRACE_COMPONENTS`,
`SARAGOSSA_RUST_DECODE_PROFILE`, `SARAGOSSA_RUST_DECODE_PROFILE_SITES` and
`SARAGOSSA_RUST_TRACE_DISPATCH_PATH`. Site and shape counts still require
both the decode profile and the sites switch. The observer choice and the
decode-profile guard for encode-ahead are latched at session open. Changing
flags or entering a devtools pairwise guard later does not reselect either
one. Set them before opening the session. For process-wide cached flags,
start a fresh process.

At each step boundary the cached decision selects one of two compiled
implementations. This includes serial AR, ahead recording, MTP draft,
verification, rollback and the MTP history rebuild for accepted pairs or
a hybrid anchor. In the disabled implementation the encoder
carries the `()` observer. Its dispatch and selector hooks are inline no-ops.
They read no trace or profile atomics, `OnceLock`s, thread-local state or
optional sinks. They do not build profile shapes or look up dispatch sites.
The active implementation keeps the existing counters, path selection
records and trace sinks. The rebuild uses the same observer for residual
and embedding uploads, dispatches and submission. It still submits one
buffer for a nonempty batch and waits for completion.

The separate DFlash drafter retains its own instrumentation. Its Flash-Next
target follows the session observer. Bulk prefill (including MTP seeding)
and other models also keep their existing instrumentation.

With observation off, the following work remains in Flash-Next decode.

- Each step entry checks the cached decision. Host staging and encoding
  still read the clock for `StepOutput.host` and `StepOutput.encode`.
- Each `Encoders::at` checks for a live encoder at a brick boundary.
  The MoE stage hook is a constant `None` and the stage helper immediately
  returns the same encoder.
- Kernel selectors such as HC and QSA still consult cached or thread-local
  policy. Each `post_dispatch_barrier*` call reads the thread-local Metal
  barrier scope.
- Unobserved submission keeps thermal admission, draining on unwind, duty
  pacing and the completion status check.

The CPU test `disabled_dispatch_helpers_never_read_observation_statics`
replaces the final Metal launch with a counter. It runs the dispatch and
selector helpers with both observers, requires zero accessor reads with
`()` and checks that the active control detects reads. The ignored Metal
test below checks the read counter with both observers on synthetic
weights. It compares token IDs, logits and hidden-state bits for serial
and ahead AR. It then forces a depth-one MTP draft to match AR, checks
that the verified pair was appended and compares residual and MTP history
bits. The MTP read count starts at the first pending token, after prompt
processing. Run it in a clean shell with the trace and profile switches unset.

```sh
export CARGO_TARGET_DIR="$HOME/workspace/cargo-target.noindex/vis" CARGO_BUILD_JOBS=4
python3 -I -B tools/gpulock.py run --owner astra-vis --prio 25 -- \
  cargo test --locked --release --lib -p saragossa --features metal,devtools -- \
  --ignored --exact decode_resident::flash_next::tests::qwen4_observer_identity_synthetic \
  --test-threads=1
```

### Compare disabled AR decode against main

Throughput impact is unmeasured. Start at the clean candidate root with
`MODEL` set to an absolute checkpoint directory and `PROMPTS` to a directory
containing `p4096.ids` and `p32768.ids` of the corresponding lengths. Use
an up-to-date `origin/main` with the same decode probe. Build both release
test binaries with the same toolchain and flags. Copy each executable and
save its Cargo artifact settings before reusing the target directory.
For `--baseline`, xtask requires a `<libtest>.build.json` file next to
each binary. It checks the SHA-256 of each copy and compares the profile
directory, Cargo profile fields and resolved feature set before requesting
the first ticket. These records do not capture arbitrary `RUSTFLAGS` or
the compiler version.

```sh
set -eu
export CARGO_TARGET_DIR="$HOME/workspace/cargo-target.noindex/vis" CARGO_BUILD_JOBS=4
run=$(mktemp -d)
base=$(git rev-parse origin/main)
git worktree add --detach "$run/main" "$base"

locked_build() {
  python3 -I -B tools/gpulock.py run --class cpu --owner astra-vis --prio 25 -- "$@"
}
build_probe() (
  cd "$1"
  locked_build cargo test --locked --release --lib -p saragossa \
    --features metal,devtools --no-run --message-format=json-render-diagnostics \
    > "$run/$2.jsonl"
  python3 -I -B - "$run/$2.jsonl" "$run/$2" <<'PY'
import hashlib, json, os, shutil, sys
from pathlib import Path
with open(sys.argv[1]) as log:
    artifact, = (r for r in map(json.loads, log)
                 if r["reason"] == "compiler-artifact" and r["profile"]["test"]
                 and r["target"]["name"] == "saragossa" and r["target"]["kind"] == ["lib"]
                 and r.get("executable"))
binary = Path(artifact["executable"])
profile_dir = binary.relative_to(os.environ["CARGO_TARGET_DIR"]).parts[0]
if profile_dir != "release":
    raise SystemExit(f"expected a native release build, got {binary}")
shutil.copy2(binary, sys.argv[2])
digest = hashlib.sha256()
with open(sys.argv[2], "rb") as copy:
    for chunk in iter(lambda: copy.read(1024 * 1024), b""):
        digest.update(chunk)
with open(sys.argv[2] + ".build.json", "x") as meta:
    json.dump(dict(sha256=digest.hexdigest(), profile_dir=profile_dir,
                   profile=artifact["profile"], features=artifact["features"]), meta)
PY
)
build_probe "$run/main" A
build_probe "$PWD" B
locked_build cargo build --locked -p xtask

export SARAGOSSA_QWEN4EXP_DIR="$MODEL"
"$CARGO_TARGET_DIR/debug/xtask" abba \
  --test decode_resident::flash_next::tests::decode_abba::qwen4_decode_ar_abba \
  --baseline "$base=$run/A" --bin "$run/B" \
  --ids "$PROMPTS/p{len}.ids" --len 4096,32768 --blocks 12 \
  --env SARAGOSSA_QWEN4_ENCODE_AHEAD=1 --env SARAGOSSA_QWEN4_PREFILL_FAST=1 \
  --env SARAGOSSA_QWEN4_PREFILL_ROWS=2048 \
  --owner astra-vis --prio 25 --out "$run/abba"
```

Run the built xtask directly. It acquires one GPU ticket per block, strips
inherited tracing settings and uses identical flags for both revisions.
Keep both worktrees, binaries and build records in place through any resume.
Each of the 12 balanced ABBA/BAAB blocks per length uses a fresh process per
slot, with a warm request before measurement. The probe times 128 AR
tokens after first-token readback. The runner checks both executable
hashes, the reported revisions, prompt identity, partition, encode-ahead
setting and the hash of all 129 generated IDs.

Report the paired B/A throughput ratio and `exact_95` interval for each
length from `$run/abba/results.json`. Set an equivalence margin before
running. For example, with a 1% margin, report “no measurable cost within
1%” only if both intervals lie entirely inside [0.99, 1.01]. An interval
that includes 1 and extends below 0.99 leaves that slowdown unresolved.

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
