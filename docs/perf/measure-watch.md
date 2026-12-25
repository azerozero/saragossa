# Measurement watchdog

`measure_watch.py` records the conditions around a benchmark without running in
its timed path. A CPU loadavg gate cannot see foreign GPU work or thermal
pressure. `gpulock.py` coordinates cooperating jobs and checks power; this
checkout does not itself gate loadavg. Neither mechanism proves a quiet GPU.
The watchdog observes only: it never takes the lock or pauses a job.

## Start and stop

Run from the repository with Python 3 (stdlib only, no sudo):

```sh
nohup python3 -I -B tools/measure_watch.py >/dev/null 2>&1 &
watch_pid=$!
kill -TERM "$watch_pid"
```

SIGTERM and SIGINT close handles and flush the log. Run only one watcher per
output directory. `--dir PATH` overrides `~/.local/share/saragossa/watch`.
Files are `watch-YYYYMMDD.jsonl`, using the local date. Each line is flushed.
A header is appended at startup and when switching files at midnight.
At these points, files dated more than `--keep-days 14` days ago are deleted.
`--interval 1` aligns readings to wall seconds; missed ticks are not replayed.
`--front-every 10` refreshes the front app; `--front-every 0` disables it.

For login startup, save this as
`~/Library/LaunchAgents/dev.saragossa.measure-watch.plist`.
Replace both absolute paths; launchd does not expand `~` in program arguments.

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>dev.saragossa.measure-watch</string>
  <key>ProgramArguments</key><array>
    <string>/absolute/path/to/python3</string>
    <string>-I</string><string>-B</string>
    <string>/absolute/path/to/saragossa/tools/measure_watch.py</string>
  </array>
  <key>KeepAlive</key><true/>
  <key>Nice</key><integer>10</integer>
  <key>ProcessType</key><string>Background</string>
  <key>StandardOutPath</key><string>/dev/null</string>
  <key>StandardErrorPath</key><string>/dev/null</string>
</dict></plist>
```

```sh
launchctl bootstrap gui/$UID ~/Library/LaunchAgents/dev.saragossa.measure-watch.plist
launchctl bootout gui/$UID ~/Library/LaunchAgents/dev.saragossa.measure-watch.plist
```

## Record passes and audit

Campaign runners should append one JSON object per pass, including failures.
Take `t_start = time.time()` immediately before the measured work and `t_end`
immediately after it. Use epoch seconds from this Mac, not monotonic timestamps.
Keep `label`, `arm` and `block` with the result, for example:

```json
{"t_start":1797000000.0,"t_end":1797000060.0,"label":"decode","arm":"A","block":1}
```

```sh
python3 -I -B tools/measure_audit.py --runs runs.jsonl
python3 -I -B tools/measure_audit.py --gpulock --since 2h --owner bench
python3 -I -B tools/measure_audit.py --gpulock /path/to/gpu.lock.log.jsonl
python3 -I -B tools/measure_audit.py --runs runs.jsonl --abba --json audit.jsonl
python3 -I -B tools/measure_audit.py --runs runs.jsonl --json >audit.jsonl
```

`--gpulock` uses release events in `~/.cache/saragossa/gpu.lock.log.jsonl`:
start is `ts - duration_s`, end is `ts`, label is owner. Zero-duration manual
releases and preflight refusals are skipped. Legacy entries without a class,
speed runs and shared GPU tests are included. CPU jobs have their own journal.
Use `--gpulock ~/.cache/saragossa/gpu.lock.cpu.log.jsonl --include-cpu` to
audit builds explicitly. The same flag includes CPU jobs in mixed logs.
These windows cover the whole holding interval, which
may include setup or teardown. `--since` accepts an epoch or `30m`, `2h`, `1d`
and filters by window end. `--owner` matches owner (or label for run files).

Daily watch files are read from the local date of `t_start` minus one day
through the local date of `t_end` plus one day, then filtered by epoch. This
allows for different logger and auditor timezones. Each sample covers
`[t - dt, t]`; missing, nonnumeric, nonfinite or nonpositive `dt` defaults to
1 second. Every sample with positive overlap with `[t_start, t_end]` is
included, even if its timestamp follows `t_end`. Boundary samples are weighted
by their overlapping seconds; their values still describe the full sample
interval and can include activity outside the pass.
Other run fields are kept in JSON output. `--json FILE` also prints the table;
bare `--json` sends JSONL to stdout and the human tables to stderr.

## Verdicts

SUSPECT means at least one of these conditions was observed:

| Reason | Default | Option |
| --- | --- | --- |
| `gpu_mean` | Foreign GPU mean after ignores > 2% | `--gpu-mean` |
| `gpu_spike` | Any foreign GPU sample after ignores > 10% | `--gpu-max` |
| `ambient_gpu` | Ignored GPU mean > 15% | `--ignored-gpu-mean` |
| `load` | Maximum 1-minute load >= 2 | `--load-max` |
| `thermal` | Any level above nominal (0) | `--thermal-max` |
| `mem_pressure` | Maximum pressure >= 2 | `--mem-pressure` |
| `no_coverage` | Minimum sensor coverage < 0.8 | `--min-coverage` |

On an M5 Max, WindowServer was measured at 2.5–7.5% mean GPU usage on an idle
desktop. This compositor baseline alone exceeds the default 2% foreign GPU
mean threshold. The auditor therefore ignores `WindowServer` by default:
for each usable GPU sample, it subtracts the percentages of processes whose
names match the ignore list exactly from `gpu_foreign_pct`, with a floor of
zero. Ignored processes are also excluded from `top_foreign` (`TOP mean %`).
The watcher log stays raw; filtering happens only in the auditor.

`--ignore NAME` adds a process name and can be repeated. `--ignore ''` or
`--no-ignore` clears the list, including the default. Options apply in order,
so `--no-ignore --ignore OtherProcess` ignores only `OtherProcess`.
JSON fields `ignored_gpu_mean_pct` and `ignored_gpu_max_pct`, shown as
`IGN mean/max %`, report the combined ignored share. The mean is weighted by
usable overlap seconds; the maximum is the largest overlapping sample.
`--ignored-gpu-mean 15` sets a separate mean limit: exceeding it yields
`SUSPECT` with reason `ambient_gpu`. Video playback or heavy scrolling can
therefore still flag a busy compositor as a perturbation. With all other
checks passing, WindowServer alone at 6% is CLEAN; at 20% it is SUSPECT.

JSON `coverage_gpu`, `coverage_load`, `coverage_thermal` and `coverage_mem`
give the fraction of the pass covered by each sensor's usable intervals.
Overlapping intervals count once per sensor for coverage.
`coverage` (table `COV`) is their minimum; missing readings reduce coverage
and can cause `no_coverage`. JSON `sensor_n` gives usable sample counts.
GPU, per-process and power means are weighted by usable overlap seconds and
ignore nulls; a process absent from a valid GPU sample contributes zero.
GPU maxima remain the largest per-sample values, including boundary samples.
Thermal changes count adjacent readable samples, without bridging nulls.
CLEAN means the available readings passed these checks, not proof of isolation.
Load includes the benchmark itself; adjust the threshold for CPU-heavy passes.

`--abba` groups by `block` and compares `arm` (`--block-key`, `--arm-key` override).
A block is MALFORMED unless it has four passes with exactly two distinct,
non-null arm values. CLEAN assesses perturbations only, regardless of pass
order or balance. `bench/ab.py` checks each prompt's ABBA or BAAB order
against the plan.
A valid block is CLEAN when all passes are clean; CONTAMINATED when all are suspect
with identical reason sets. MIXED means arms differ in suspect status, mean
foreign GPU differs by more than `--abba-gpu-gap 2` points, or contamination
differs between passes. Arm GPU means are weighted by usable GPU overlap seconds.
For valid blocks, a GPU gap takes precedence over CLEAN or CONTAMINATED.
Shared contamination does not make a block safe to use.

## Fields and cost

Headers contain `kind=header`, `version=1`, `gpu_src` (`iokit` or `ioreg`),
`smc` (handle available), watcher `pid`, and `interval` in seconds.
Samples contain `kind=s` and:

| Field | Meaning |
| --- | --- |
| `t`, `mono`, `dt` | Epoch time, monotonic time, seconds since previous sample |
| `load` | 1-, 5-, 15-minute load averages |
| `gpu` | Foreign PID -> name and interval GPU percentage, positive deltas only |
| `gpu_foreign_pct`, `gpu_holder_pct`, `gpu_ok` | Foreign and holder totals; valid pair of readings |
| `holder` | Lock owner, priority, PID, child PID, PGID; null when absent |
| `thermal` | 0 nominal, 1 moderate, 2 heavy, 3 trapping, 4 sleeping |
| `mem` | `pressure`: 1 normal, 2 warn, 4 critical; `free_pct`: memorystatus level |
| `watts`, `gpu_temp_c` | SMC PSTR power; mean positive finite `Tg*` float temperature |
| `front` | Frontmost app name, repeated between refreshes |
| `self_cpu_s` | Cumulative user + system CPU seconds, first sample and every 60 s |

GPU counters are summed per `(pid, registry id)` across AppUsage entries.
New client keys contribute their full counter, since registry entry IDs are
unique and counters start at zero. Negative deltas are ignored. The first
comparison after an absent or failed previous read produces no GPU values.
Overlapping queues can exceed 100%; totals are not clamped.
The lock path is `$GPU_LOCK` or `~/.cache/saragossa/gpu.lock`. Its PID, child PID
and all GPU clients in its PGID are excluded. Cached PGIDs are keyed by
`(pid, registry id)`, pruned when clients disappear and cleared when the holder
metadata changes. Metadata reads are unlocked;
a handover during an interval can blur attribution.

IOKit, SMC and notify handles stay open; failed sensors return null and retry
after 60 s. SMC keys are enumerated once per connection. The native path has
no per-second subprocess; front-app lookups run separately with 1 s timeouts.
If native GPU initialization fails, the fallback runs ioreg each sample and
has a higher cost. The native target is <0.5% of one core at 1 Hz. Measure it
after startup as `100 * delta(self_cpu_s) / delta(mono)`; this excludes child
CPU for lsappinfo/ioreg. It is a measured budget, not a hard scheduler limit.
Check locally with `measure_watch.py --selftest`, `measure_watch.py --once`
and `measure_audit.py --selftest`, using `python3 -I -B tools/` as above.
