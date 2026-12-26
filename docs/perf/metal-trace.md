# Record a Metal System Trace

Use a Mac with full Xcode, Instruments recording permissions and an idle
GPU. From the repository root, set `MODEL` and `IDS` to local paths.

```sh
out=$(mktemp -d)
tools/metal_trace.sh record --output "$out" --timeout 300 --time-limit 30s -- \
  /path/to/saragossa qwen4-greedy "$MODEL" --backend metal \
    --input-ids "@$IDS" --max-tokens 32 --mtp-depth 0
tools/metal_trace.sh export "$out"/*.trace "$out/export"
```

The wrapper checks the installed template list for **Metal System Trace**.
Recording refuses a nested `GPU_LOCK_HELD` and a one-minute load average of
2.0 or more, checked before queueing and again under `gpulock` (owner
`metal-trace`, priority 15). The queue timeout defaults to 300 seconds.
Use `--timeout` with a positive whole number of seconds. The recording
limit defaults to 30 seconds and accepts a positive integer followed by
`ms`, `s`, `m` or `h`. Instruments chooses the bundle name in the output directory.

Pass the executable and arguments after `--`. The recorder explicitly forwards
`GPU_LOCK_HELD` and all `SARAGOSSA_*` variables with `--env`, and relays target
stdout with `--target-stdout -`. Keep traces private. The lock journal records
command arguments. Forwarded variables are visible in the recorder's argument
list, so remove credentials from both before recording.

Instruments launches a small Python helper. It registers a dedicated process
group before replacing itself with the executable. When recording ends, the
lock holder closes admission, stops remaining group members and waits for
the group to disappear before releasing the lock. A second interrupt can
kill the recorder while the lock holder still handles cleanup. Use foreground
commands whose workers stay in that group. Startup includes the helper.

Export can run under an existing lock. It never launches the workload.
Use a new export directory. It receives `toc.xml`, the candidate tables from
`xctrace export --xpath` and `summary.json`. The first usable table supplies
per-kernel calls and summed GPU nanoseconds across the recording. Concurrent
dispatches can overlap. The sum can exceed elapsed time. Some Xcode versions
only expose command buffers or CPU-side durations. In that case the kernel
list is empty. Inspect the TOC or open the bundle in Instruments.

Only raw positive nanoseconds from GPU duration or GPU time columns count.
A generic duration is accepted only for the Metal GPU intervals schema
with a raw duration element. Display formatting can supply labels only.
Export inspects at most 32 candidate tables, 64 MiB of XML in total and
250,000 elements per XML document. A limit stops processing before publishing
the summary. The new directory retains any XML already exported by Instruments.
