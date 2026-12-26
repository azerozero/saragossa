# Local builds and timing

## Choose a queue

Use the same `GPU_LOCK` in every worktree (default `~/.cache/saragossa/gpu.lock`).
Drain campaigns and both queues before upgrading launchers. An old launcher
or a raw `mkdir` such as `night.sh` cannot see an already running CPU job.
Hold CPU admission and wait for active builds to finish before starting
such a campaign. Leave sealed copies unchanged.

```sh
python3 -I -B tools/gpulock.py run --class cpu --min-available-mib 4096 -- \
  nice -n 10 env CARGO_BUILD_JOBS=2 cargo check
python3 -I -B tools/gpulock.py run --class shared -- ./gpu-correctness-test
python3 -I -B tools/gpulock.py run --class speed --owner timing -- ./timing-command
python3 -I -B tools/gpulock.py status --class cpu
```

All GPU jobs use the original priority queue. Default `gpu` jobs and
classless holders exclude CPU work. Only `shared` allows one CPU job to run
alongside a GPU correctness test. Use `speed` for timing. As soon as any
GPU ticket other than `shared` is waiting, including tickets from older
copies of the script, new CPU jobs wait. Active builds finish normally.
Do not nest a `cpu` job inside a `shared` one without `--timeout`: a GPU
ticket queued meanwhile would wait on the shared holder while the CPU child
waits on that ticket.
Each queue uses priority then FIFO, without preemption. Use `cpu` only for
CPU-only commands. They receive `CPU_LOCK_HELD` and no GPU entitlement.
Nesting CPU work inside an exclusive job on the same lock returns 2.

The optional CPU memory floor waits without taking the CPU lock. macOS
estimates available MiB from free, speculative, inactive and purgeable pages.
Linux uses `MemAvailable`. This estimate reserves no memory. A low or missing
reading is retried until `--timeout` (unlimited by default). Memory expiry
returns 75 and logs `timeout_memory`. Other queue timeouts return 124.
Child exit codes pass through unchanged.

CPU tickets live in `gpu.lock.cpu.queue`, the holder in `gpu.lock.cpu` and
the CPU journal in `gpu.lock.cpu.log.jsonl`. GPU jobs retain the original
ticket names and `gpu.lock.log.jsonl`. A missing class means `gpu`. Run
`python3 -I -B tools/gpulock.py` for isolated self-tests.

## Prepare a quiet window

```sh
python3 -I -B tools/quiet_window.py --pause "$QUALITY_DIR/PAUSE" --target "$BUILD_DIR"
python3 -I -B tools/quiet_window.py --report --target "$BUILD_DIR"
# Wait for active jobs to drain and run the timing protocol.
python3 -I -B tools/quiet_window.py --restore
```

Repeat `--pause` for each updated campaign and `--target` for each build
directory. The path selects a directory. Each window creates its own
`PAUSE.quiet.<id>` marker and private `.hold` directory there. Both xtask
and bench_gate check these alongside the operator's independent `PAUSE`
in the run directory and its parent. **Old or external readers that check
only PAUSE need a manual pause.** Confirm every campaign has stopped.

New CPU jobs wait while `gpu.lock.quiet` exists. Active jobs finish normally.
Check load, foreign processes, Firefox and Spotlight before starting.
The report changes no processes or settings. The timing gate still applies.
The creator PID is diagnostic. The hold survives exit and never expires.
Run `--restore` with the same `GPU_LOCK` even after interruption. Edited or
replaced markers stay in place. If the state is corrupt, inspect the
campaigns and their markers before manually moving the state file aside.
Test with `python3 -I -B tools/quiet_window_test.py` in temporary directories.

## Reuse a build slot

```sh
python3 -I -B tools/gpulock.py run --class cpu -- \
  env CARGO_BUILD_JOBS=2 tools/build_slot.sh --wait cargo check
```

The wrapper sets `CARGO_TARGET_DIR` to `slot-1` through `slot-4` under
`$HOME/workspace/cargo-target.noindex`. Set `BUILD_SLOT_ROOT` to change the
shared root. The resolved worktree path selects a stable slot. Outside Git
the current directory selects it. Worktrees can collide. Use `BUILD_SLOT=1`
through `4` to pin explicitly or `BUILD_SLOT=auto` for the first free slot.
A busy selection returns 75 unless `--wait` is set.

The supervisor holds a sibling lock until the foreground command exits.
Leave the lock files in place and use the wrapper in every worktree.
Avoid detached builds or killing the supervisor separately. Keep sealed
timing builds in separate clean targets. Test with
`python3 -I -B tools/build_slot_test.py`.

## Verify the merge gate

The Rust workflow runs on every PR and merge group. Its path filter selects
both Metal shards for engine, test and build changes. Merge groups always
run both. Each shard runs half of the ordinary ignored tests. Shard 1 also runs the
five direct-loading tests. Scheduled and manual runs of Synthetic GPU add
five heavy tests per shard.

The reusable workflow reports `Synthetic-weight GPU tests` only after
checking each shard separately. Both must succeed, except on a PR where
the filter explicitly excluded GPU work and both were skipped. The Rust
job named `Required checks` requires the workflow to succeed and return its
verification output. Run `python3 -I -B tools/gpu_gate_test.py` and
`cargo test --test gpu_synthetic_list` to check the gates and inventories.

Before rollout, the owner should verify the effective rules for `main`
require the GitHub Actions check `Required checks` and retain `CodeQL Rust`.
Check that no other workflow publishes the same required name. On a test PR
and merge group, fail, cancel or skip each selected shard in turn and
confirm that `Required checks` blocks merging. Verify a docs-only PR gets
a conclusive success without allocating the two Metal runners. Keep the
90-minute ceiling until cold-build and long-context timings are available.
