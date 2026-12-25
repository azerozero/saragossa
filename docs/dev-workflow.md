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
speed ticket is pending, new CPU jobs wait. Active builds finish normally.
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
