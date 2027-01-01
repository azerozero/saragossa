# Measuring GPU changes

Use a clean, paired time to first token (TTFT) to decide whether to ship a
prefill change. Use profiles to locate costs and oracles to check correctness.
A successful timing run only establishes that the samples passed validation.

## Freeze the decision

Write down the baseline A, candidate B, revision, build features, checkpoint,
prompt IDs, lengths, rows, precision, AR or MTP depth, prefix policy, primary
metric, useful gain, quality limits, memory budget and exclusions **before**
sampling. Choose the block budget and the rule for multiple comparisons then.
Keep an A/A run for noise and a separate confirmation set after selecting a
variant. Hold out prompts when extrapolating beyond a single input.

- Three blocks screen a candidate. The smallest two-sided p is 0.25.
- Use at least 12 fresh, valid blocks per prompt, length and mode for a
  decision. Choose a larger fixed study if pilot noise warrants it. The CLI
  implements the 3- and 12-block designs. Never stop when a p-value crosses a
  threshold or add a screen to the confirmation sample.
- An example GO rule requires all applicable oracles, acceptable peak memory,
  no critical-cell regression and a lower 95% speedup bound above 1.05 in
  every prespecified primary cell. Use `--margin 1.05` to test that boundary.
  A p-value against 1 alone cannot establish a 5% gain. Equivalence needs a
  prespecified band containing the entire interval.
- Compare generated IDs and state for exact changes. For approximate kernels,
  qualify numerical error and quality on independent inputs. The timing probes
  check the **first** greedy token across all warm and scored observations in
  one cell. This leaves later tokens, logits and quality for dedicated oracles.

## Run from the repository root

Use an Apple Silicon machine on mains power with Python 3, `macmon`, `pmset`
and `ps`. The workspace alias builds the private Rust runner. The engine has
no dependency on it. Start the runner **outside** gpulock. It acquires
[the shared lock](../../tools/gpulock.py) once per complete block or per
oracle/profile invocation. Nesting would deadlock. Where compilation also
needs a ticket, build the runner under a separate ticket and invoke the binary
after that ticket exits.

```sh
python3 -I -B tools/gpulock.py run --owner build --prio 25 -- \
  nice -n 10 env CARGO_BUILD_JOBS=2 cargo build --locked -p xtask
target/debug/xtask --help
```

Before requesting the first GPU ticket, the runner builds the release
library tests with `nice -n 10` and `CARGO_BUILD_JOBS=2`. Those controls apply
only to compilation. The build uses the locked graph, default features
plus `metal,devtools` and `--no-run`.
The runner resolves the executable from Cargo's JSON output. Use `--bin PATH`
only for a known matching prebuilt libtest executable. All invocations use
`--ignored --exact --nocapture --test-threads=1`. Every test must exit
successfully with exactly one pass. Each libtest child gets 3600 seconds by
default. Set `--timeout-secs N` to change it. The timer pauses between
`XTASK_GATE_WAIT` and `XTASK_GATE_DONE` during each in-process admission
and closing check. The worker accepts only complete lines with the gate
prefix it chose for that child. The first wait starts a fixed 1830-second
deadline, allowing for admission and one final sensor sweep. Repeated wait
markers leave that deadline unchanged. Setup and requests share the remaining
test time. A libtest timeout, missing test, explicit skip, failed assertion
or inconsistent timing record stops the run.

The parent forwards SIGHUP, SIGINT and SIGTERM through gpulock to the
worker group and records the interruption in `failure.json`. During a build,
the parent signals the build group directly and escalates to SIGKILL after
five seconds if the build is still running. The parent forwards diagnostics
when the build exits. A failed write to stderr leaves the build status
unchanged. If a worker has already exited successfully, the parent
validates and checkpoints the completed job before stopping.

### Check the kernels

These synthetic oracles need no checkpoint. Use an unused output directory
for each invocation. The default is a unique directory below `.tmp/`.

```sh
set -eu
unset SARAGOSSA_QWEN4EXP_DIR SARAGOSSA_QWEN4_DIAG_IDS
flash=decode_resident::flash_next
metal=metal_backend::tests
cargo xtask oracle --owner prefill --prio 15 --out .tmp/oracles \
  --env SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT=bm32 \
  --test "${flash}::qsa_rows::tests::qwen4_qsa_onepass_oracle" \
  --test "${metal}::dn_prefill::dn_pipelined_matches_current_scan" \
  --test "${metal}::dn_prefill::dn_prework_matches_current_rows" \
  --test "${metal}::moe_segments::qwen4_moe_seg_matches_grouped"
```

### Compare the combined path

Set `CHECKPOINT` to the checkpoint directory with MTP and `PROMPTS` to
the directory containing `p4096.ids` and `p32768.ids`. Each file contains
comma-separated decimal token IDs. Use one literal `{len}` in the path for
multiple lengths. A single input can also use `SARAGOSSA_QWEN4_DIAG_IDS`.

```sh
export SARAGOSSA_QWEN4EXP_DIR="$CHECKPOINT"
ids="$PROMPTS/p{len}.ids"
probes=decode_resident::flash_next::tests
off=SARAGOSSA_QWEN4_QSA_BF16_KV=0,SARAGOSSA_QWEN4_QSA_ONEPASS=0,SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED=0,SARAGOSSA_QWEN4_PREFILL_MOE_SEG=0
on=SARAGOSSA_QWEN4_QSA_BF16_KV=0,SARAGOSSA_QWEN4_QSA_ONEPASS=1,SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED=1,SARAGOSSA_QWEN4_PREFILL_MOE_SEG=1
for probe in qwen4_warm_prefill_ttft qwen4_warm_mtp_ttft
do
  cargo xtask abba --test "${probes}::prefill_ttft::$probe" \
    --arm "A=$off" --arm "B=$on" --ids "$ids" --len 4096,32768 \
    --env SARAGOSSA_QWEN4_PREFILL_ROWS=2048 --env SARAGOSSA_QWEN4_PREFILL_FAST=1 \
    --env SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT=bm32 \
    --blocks 3 --owner prefill --prio 15 --out ".tmp/screen-$probe"
done
```

Confirm with `--blocks 12`, a new directory and the preregistered margin.
Measure each ablation by explicitly setting one switch to `0` in the
control. Omitting a switch inherits the [Flash-Next defaults](../acceleration-defaults.md#flash-next-controls).
The example varies only prefill. Both arms inherit the same decode settings.
For example, compare scan against scan plus prework with the two
`prefill_ttft` probes. Give both arms the same keys. Shortcuts that silently
change MTP depth, precision or cache state invalidate the comparison.

The runner clears inherited `SARAGOSSA_*` and `RETI_*` settings for the
worker. It keeps the explicit checkpoint, IDs, row count (default 2048),
FAST setting and MoE variant. Use repeatable `--env KEY=VALUE` for additional
common settings and comma-separated `--arm` entries for differences. The
runner accepts Qwen4, Flash-Next, Olala and Rust engine flags and reserves
profile controls.
Both arms run with profiling, dispatch tracing and GPU counters disabled.
A discarded request can capture dispatch paths to check that a requested
kernel actually ran. Reject a fallback, unexpected partition or reused prefix.

| Test under `decode_resident::flash_next::` | Clock and warm-up | Arm controls |
| --- | --- | --- |
| `tests::prefill_ttft::qwen4_warm_prefill_ttft` | Fresh process per slot, one discarded request, then reset, prefix and last AR step. Prefix time is separate. | Process environment, including A/A controls. Vary only `SARAGOSSA_QWEN4_PREFILL_DN_BA_NAX` for B+A. Warm-up checks the 64 × 2048 NAX count in each arm. |
| `tests::prefill_ttft::qwen4_warm_mtp_ttft` | Same process policy, through the first callback including depth-one MTP seeding. One token performs no drafting cycle. | Process environment |
| `tests::moe_seg_ttft::qwen4_moe_seg_ttft_abba` | One session per block, warm AB, AR, check segmented and tiled dispatches | `SARAGOSSA_QWEN4_PREFILL_MOE_SEG` |
| `tests::dn_measure::qwen4_dn_abba` | One session, warm AB with dispatch counts, AR with explicit rows | Set `SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED` in both arms. Optionally vary `SARAGOSSA_QWEN4_PREFILL_DN_PREWORK`. The probe pins u8 GEMM off in both arms. |
| `tests::dn_measure::qwen4_dn_u8_abba` | One session, warm AB with per-schedule dispatch counts, AR with explicit rows | `SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM=0` in A and `4x1` or `2x2` in B. Keep scan, prework and B+A fixed. |
| `qsa_rows::tests::qwen4_qsa_onepass_ttft_abba` | One session, warm BA, depth-one MTP to first callback, 2048 rows | `SARAGOSSA_QWEN4_QSA_ONEPASS`. Set `SARAGOSSA_QWEN4_QSA_BF16_KV=0` in both arms to isolate one-pass. |
| `tests::moe_decode::moe_decode_ar_abba` | One session per block, warm AB, 128 greedy AR outputs | `SARAGOSSA_QWEN4_MOE_DECODE` |
| `tests::moe_decode::moe_decode_mtp1_abba` | One session per block, warm AB, 128 depth-one MTP outputs | `SARAGOSSA_QWEN4_MOE_DECODE` |

For the six in-process probes, set the tested switch to 0 in A and
enable it in B. Use a separate comparison for each u8 schedule.
For a prework-only comparison, explicitly set the pipelined scan to 0
in both arms because the in-process DeltaNet baseline suppresses both paths.
They use thread-local overrides on a session opened with the candidate
pipelines. Only the listed switches may differ. The standalone probes retain
their historical sample counts. Use xtask for randomized, admitted blocks.

### Measure steady decode

Start a fresh process with both `SARAGOSSA_QWEN4_MOE_DECODE` and
`SARAGOSSA_QWEN4_ENCODE_AHEAD` unset, including their `RETI_` aliases.
Run `tests::decode_defaults::qwen4_decode_defaults_bitwise` under
`decode_resident::flash_next` with the full oQ4e-MTP checkpoint. It checks
folded launches and prepared steps together for greedy AR and depth-one
MTP, excludes folding on sampled AR and compares token IDs with both
switches off. The synthetic companion exercises the ineligible MoE layout.

Then run the ignored `tests::encode_ahead::qwen4_encode_ahead_full_depth_bitwise`
oracle under `decode_resident::flash_next` with an MTP checkpoint in
`SARAGOSSA_QWEN4EXP_DIR`. Omit `SARAGOSSA_QWEN4_DIAG_IDS` for the short
prompt, then run with each measured ID file. Each arm opens independent
storage. Require exact token IDs, captured logits (including rejected rows),
residuals, QSA selections and score bits, recurrent state, KV, rings and
MTP history. Forced acceptance and rejection use scalar trunk and MTP
steps to check rollback and the next proposal. A serial fallback in an
eligible candidate fails the probe.

With the same checkpoint and prompt files as above, run each endpoint
in a fresh output directory.

```sh
for task in ar mtp1
do
  cargo xtask abba --test "${probes}::decode_abba::qwen4_decode_${task}_abba" \
    --arm A=SARAGOSSA_QWEN4_ENCODE_AHEAD=0 --arm B=SARAGOSSA_QWEN4_ENCODE_AHEAD=1 \
    --len 4096,32768 --ids "$ids" --blocks 12 --owner decode --prio 15 \
    --env SARAGOSSA_QWEN4_PREFILL_FAST=1 --env SARAGOSSA_QWEN4_PREFILL_ROWS=2048 \
    --out ".tmp/decode-$task"
done
```

With only the encode-ahead switch in the arms, each block opens one
session, warms A and B, then resets before each ABBA or BAAB request.
The test overrides the switch per slot. Values must be `0` or `1`, including
deliberate A/A controls. Other arm keys select separate processes per
scored slot. Sequential replay with a row setting of 0 or 1 reports one
effective row. The runner compares the requested and effective flags and
the SHA-256 of all 129 generated IDs across warmups, slots and blocks for
each prompt, including on resume.

Both endpoints time 128 tokens **after** first-token readback. The v1
wire field `ttft_ns` carries this fixed-count decode duration, also stored
in `dispatch.decode_ns`. Use `dispatch.tok_s` for throughput and divide
decode time by `dispatch.cycles` for time per AR step or MTP cycle.
The final MTP cycle can have zero draft depth. Only two-row cycles count
towards `dispatch.pairs` and eligible prepared verifications.

For diagnostics run either ignored endpoint directly with `devtools` and
`SARAGOSSA_QWEN4_DECODE_TRACE=1` (off by default, cached at first use).
The warm and measured requests have separate stderr begin/end markers.
Each AR step or speculative draft and verification reports its position,
whether it was prepared, CPU recording time (`decode_encode_us`) and
the blocking tail (`decode_wait_us`). Prompt replay and DFlash are excluded.
Encoding can overlap the preceding submission. These fields exclude duty
pacing and their sum cannot measure GPU time. Keep tracing off for scoring.

### Flash-Next MoE decode

Run the following two tests in fresh processes with both
`SARAGOSSA_QWEN4_MOE_DECODE` and `RETI_QWEN4_MOE_DECODE` unset.

- `metal_backend::tests::moe_decode_fast::folded::moe_decode_default_bitwise`
  checks three launches against seven on synthetic data in both math modes.
- `decode_resident::flash_next::tests::moe_decode::moe_decode_default_greedy_bitwise`
  checks one greedy step on the full checkpoint. It counts 40 folded
  selections and 40 combined down projections and compares the output
  bit for bit with `=0`.

For the explicit comparisons, run the synthetic AR, verification, guard and
projection tests and
`decode_resident::flash_next::tests::moe_decode::moe_decode_trunk_and_rollback_bitwise`.
Run real identity at both prompt lengths with Metal fast math on and off.
Pass `--env SARAGOSSA_QWEN4_MOE_DECODE=0` to these oracles. The full-trunk
test explicitly selects A (`0`) and B (`1`) for construction and dispatch.
The cold control opens a separate executor and checks for zero folded launches.
Compare prefill, replay, state and continuation. Stop on any changed word,
missing launch or skip.

For timing, both arms share a warm executor with the library loaded. Use
identical prompt IDs, FAST prefill and 2048 rows in both arms. Vary only the
decode switch. Discard warm AB after checking dispatch paths. The scored
ABBA or BAAB slots exclude prefix processing and MTP seeding. The clock
starts with the last input token and includes the first generated token,
drafting, verification and rollback through output 128. These probes report
`decode_ns` per take and `dispatch.decode_tok_s` for throughput. First-token
probes retain `ttft_ns`. Divide the difference in median nanoseconds by
128,000 for microseconds saved per output.

```sh
for probe in moe_decode_ar_abba moe_decode_mtp1_abba; do
  cargo xtask abba --test "decode_resident::flash_next::tests::moe_decode::${probe}" \
    --len 4096,32768 --ids "$ids" --blocks 12 --seed 20261226 \
    --env SARAGOSSA_QWEN4_PREFILL_FAST=1 --env SARAGOSSA_QWEN4_PREFILL_ROWS=2048 \
    --arm A=SARAGOSSA_QWEN4_MOE_DECODE=0 --arm B=SARAGOSSA_QWEN4_MOE_DECODE=1 \
    --out ".tmp/$probe"
done
```

### Profile after clean measurement

```sh
cargo xtask profile --mode both --len 4096,32768 --ids "$ids" \
  --env SARAGOSSA_QWEN4_PREFILL_ROWS=2048 \
  --env SARAGOSSA_QWEN4_PREFILL_FAST=1 \
  --env SARAGOSSA_QWEN4_QSA_ONEPASS=1 \
  --env SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED=1 \
  --env SARAGOSSA_QWEN4_PREFILL_MOE_SEG=1 \
  --env SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT=bm32 --out .tmp/profile
```

Mode 1 measures bricks. Mode 2 splits stages and counts dispatches. The
default row probe processes all input IDs without the last sampling step.
It checks the requested DeltaNet, segmented MoE and QSA dispatches against
the paths and counters observed during prefill. A fallback fails the probe.
It reports realized rows, completed steps, tail, wall and encoder sums.
An invalid timestamp pair makes the affected stage, brick and total timing
unavailable. The report retains the counts, wall time and unaffected stages.
A profile with no valid pairs fails.
Use `--test decode_resident::flash_next::tests::profile_qwen4_decode_verify`
for decode and verification. Keep the two endpoints separate.

For overlapping encoder intervals, merge intersecting intervals per brick
and step. Use the **union** for occupied time and the sum for submitted work.
Different bricks may also overlap. Check unions against step wall time.
Mode 2 reports the union and overlap per brick, the sampled GPU step span
and warnings when sums overstate occupancy. The runner preserves these
diagnostics in each job log. Do not rank optimizations by subtracting summed
times or by scaling a profiled run into a clean TTFT.

## Admission and evidence

[The gate](../../tools/bench_gate.py) waits 45 seconds after preparation.
It checks AC power, low-power mode, thermal pressure, throttling, GPU
temperature at most 50 °C, one-minute load below 2 and busiest process at
most 50% CPU. It reads numeric load directly through `os.getloadavg()`.
It checks again before each warm or scored request. The closing snapshot
records load without applying the threshold because the probe itself
contributes to the one-minute average.

The gate samples competitors once a second during the slot and again at
the end. It records the peak and vetoes a block if any competitor exceeds
50% CPU. Short bursts between samples can escape detection.

For each CPU sample, the gate walks the probe's parent chain to verify
`XTASK_HARNESS_PID`. If it finds the xtask controller, it excludes the
controller and all its descendants, including workers and log relays.
The controller's launcher and its other children remain eligible. If the
PID is absent or outside that chain, the exclusion covers only the probe
and its descendants. The gate always excludes its own sampler.

During measurement and at the end, the gate discounts `kernel_task`
only at PID 0. For direct children of launchd (PPID 1), it ignores
`MTLCompilerService`, `WindowServer`, `AGXCompilerService`,
`com.apple.AGXCompilerService`, `com.apple.MTLCompilerService`, `powerd`
and `thermalmonitord`. Use repeatable
`--allow-daemon NAME` to add exact executable basenames for launchd services.
The campaign saves these names in `options.json` and reuses them on resume.
Rest and start checks still count system work.

Each snapshot records the busiest eligible process in `busiest`. The
`end` snapshot also records the highest CPU sample across the slot,
including the closing reading, in `peak_competitor`. Both records contain
`pid`, `ppid`, `comm` (executable basename) and `cpu` (percent).
`busiest_cpu` and `peak_competitor_cpu` repeat the respective percentages.
When CPU usage causes a load gate timeout or a closing veto, the gate
appends the offending process to the `XTASK_VETO` reason, for example
`(pid=44 ppid=2 comm=Busy App cpu=107.6%)`.

At `rest` and `start`, the gate polls again after five seconds if a sensor
fails, mains power drops, low-power mode is on, thermal pressure rises or
the machine throttles. These checks share the 1800-second load deadline.
The five-minute cooldown limit still applies above 50 °C. Only a reading
that passes every check can admit a request. Sensor timeouts, missing
`macmon`, malformed output and missing or non-finite readings all count as
`sensor_error`. At `end`, a failed check vetoes the block immediately.
Ordinary heat rise remains visible. Keep stricter machine limits in force.
A `PAUSE` file in the campaign or its parent stops admission. Never force
the lock.

Archive the following files together and keep local paths private.

- `options.json` and `schedule.json` freeze flags, seed, prompts and order.
  `artifact.json` records the prepared executable SHA-256, revision,
  device and checkpoint digest. Checkpoint hashing reads top-level JSON,
  binary and safetensors files at launch and on resume. The worker rechecks
  sizes and modification times for each block.
- Each `job-N.log` receives stdout and stderr as the child writes them, so
  diagnostics already emitted survive a timeout. It also records sensor readings.
  Failed `rest` and `start` polls stay in the log as `XTASK_GATE_FAULT`.
  Only `XTASK_SENSOR` lines populate an accepted job's `sensors` in
  `partial.json` and `sensors_by_job` in `results.json`.
  On macOS, `/usr/bin/time -l` adds process peak footprint and RSS.
  A successful `job-N.json` records the artifact and raw observations.
  Each probe invocation emits one `SARAGOSSA_ABBA_V1` line with all its
  warm and measured slots. Match the exact order, block number, flags,
  prompt hash, endpoint, rows, reuse and first token. Decode probes also
  require the full generated-token hash and use `ttft_ns` for the 128-token
  decode interval. Times are integer ns.
- The runner replaces `partial.json` atomically after every accepted job
  and every gate veto. Each veto increments `excluded_jobs` and adds an
  entry to `exclusions` with the job, log, reason, phase and affected slot
  when known. Each entry keeps the attempt's `XTASK_SENSOR` readings in
  `sensors` and all its `XTASK_GATE_FAULT` records in `gate_faults`, in log
  order. The same exclusions appear in `results.json` on completion.
- A veto discards the entire block. Admission covers only `rest` and the
  `start` gate for the first warmup (`slot == 0 && warm`) in both session
  modes. An admission veto stops the campaign and preserves the measurement
  retry budget, even on a reserved retry. Fix the condition and resume.
- Every later `start` veto counts against the measurement retry budget.
  This includes measured slot 0 and every warmup after the first. Earlier
  requests in the block can cause a cooldown timeout. These vetoes and
  any in-slot or closing veto trigger automatic replay. The runner takes
  a new ticket and repeats admission and all warmups in the original order.
  Each job gets at most two retries across the entire campaign,
  including resumes. The runner saves each reservation in `retry_counts`
  before requesting a ticket. An interrupted retry consumes its reservation.
  Once both retries are spent, resuming cannot issue another ticket for that job.
- `campaign.log` records progress. A completed campaign has `results.json`.
  A stopped campaign has `failure.json` when the parent can write it.
  Keep all logs. `job-N-resume-K.log` preserves additional attempts outside
  the retry budget. Resume requires `partial.json` version 2. Start a new
  campaign for an older or unversioned checkpoint. Resume also fails if
  any job has more `job-N-retry-K.log` files than recorded reservations.
  After recovery, run `cargo xtask resume DIR/partial.json` from the original
  working directory. The runner checks the frozen schedule, prompt hashes,
  artifact and prior job records, then starts at the first unaccepted job.
  Never combine partial blocks across attempts.

## Score whole blocks

Each length gets an independent ABBA or BAAB choice per block from the
recorded random seed. Length order reverses between rounds. Each block has
exactly four scored slots. The outer and inner pairs balance a linear trend
in slot index. Admission waits and process startup can make their mean
start times differ, so a linear trend in wall time can still bias the
contrast. Inspect recorded start times, carryover and drift.
Each arm reports the arithmetic mean, median, nearest-rank p95 and sample
standard deviation. With six samples p95 is the maximum.

The raw block delta is mean latency A minus mean latency B. The primary
contrast is `d = mean(log A) - mean(log B)` within the block. The paired
speedup is `exp(mean(d))`. Positive deltas favor B. Results include block
ratios, range and quartiles. Keep prompts, modes and lengths separate.

For a fixed multiplier `m`, center each contrast by subtracting `log(m)`.
Enumerate all `2^blocks` sign vectors. The two-sided p-value counts absolute
signed sums at least as large as the observed absolute sum, including ties.
`p_log` uses 1, `p_margin` uses the requested multiplier, and `p_raw` checks
the raw deltas against zero. The 95% interval inverts the block test for a
constant log effect. At three blocks it is unbounded. Independent random
assignments and a sharp effect null underlie this inference. Investigate
correlated sessions and do not treat tokens, layers or slots as repeats.

## Check the memory regime

For a kernel screen, keep a deliberately hot control. Rotate fresh,
non-aliasing packed weights **and** scales and biases. Count bytes actually
touched between reuses and grow the ring beyond effective system-level
cache (SLC) capacity until rates plateau within memory safeguards. Rotate
real activation, route and tail traces. Check peak memory and actual chunk
sizes. A warmed engine with a cold prefix alone cannot establish an SLC miss.

Warm pipelines outside the clock, synchronize the measured work and check
outputs separately. Preserve production command grouping and measure the
candidate in situ with adjacent dispatches. Compare both integrated paths
directly. Confirm with clean TTFT before extrapolating a kernel win.
