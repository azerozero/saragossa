# Record a Metal System Trace

For a fixed-count Flash-Next AR profile, [use xtask](tracing.md#record-and-merge-one-ar-request-with-xtask)
to launch `saragossa` directly, apply the campaign admission rules and
produce a merged Perfetto file with a decode-only table. The shell
instructions below support arbitrary target commands.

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
2.0 or more, checked before queueing and again under `gpulock`. The lock
defaults to `--owner metal-trace --prio 15`. Pass the campaign owner and
priority (0–99) to the wrapper itself to avoid nesting locks.
The queue timeout defaults to 300 seconds.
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

The helper calls `exec` in the same PID. Instruments can still display
`python3`. The [Perfetto converter](tracing.md#inspect-flash-next-sections-and-metal-encoders)
uses the launch arguments and the selected run's process list to resolve
`--process saragossa`. A numeric PID also works.

## Request Shader Timeline

Shader Timeline is a **Metal Application** recording option. Xcode 27.3's
`xctrace list instruments` has no standalone Shader Timeline instrument.
[Xcode's JSON interface](https://developer.apple.com/documentation/xcode-release-notes/xcode-27-release-notes)
accepts settings advertised by `--show-recording-options`. No public JSON
key for Shader Timeline has been verified here. The wrapper uses
`xctrace record --template PATH`.

- `--shader-timeline` requests sampled shader data using a private copy of
  the installed Metal System Trace template. The wrapper sets its
  `shaderprofiler` boolean and removes the copy when the lock holder exits.
  The archive layout is undocumented. This experimental path was checked
  against the Xcode 27.3 template offline. A different layout can cause
  the wrapper to stop before launch.
- To use an [Instruments template](https://developer.apple.com/library/archive/documentation/AnalysisTools/Conceptual/instruments_help-collection/)
  directly, open Metal System Trace, choose **Recording Options → Metal
  Application**, enable **Shader Timeline**, then choose **File → Save As
  Template**. Pass `--shader-timeline="/path/to/Saved.tracetemplate"` in
  place of the bare flag.

Check the recorded setting with `xcrun xctrace list runs --input FILE.trace
--verbose`. This output can include environment variables. Keep it private.
Use [the sample conversion recipe](tracing.md#shader-timeline-and-per-dispatch-timing)
to verify that the table contains compute samples. Shader Timeline estimates
time by shader. Exact GPU intervals for individual dispatches require
separate measurements.

## Export a kernel summary

Export can run under an existing lock. It never launches the workload.
Use a new export directory. It receives `toc.xml`, the candidate tables from
`xctrace export --xpath` and `summary.json`. The first usable table supplies
row counts and summed GPU nanoseconds grouped by kernel or pipeline field.
Concurrent work can overlap. The sum can exceed elapsed time. The stock
Xcode 27.3 `metal-gpu-intervals` table has encoder labels and no kernel
column. An empty kernel list is expected when no usable table exists.
Use `xctrace_to_perfetto.py` for encoder intervals or sampled shaders.

Only raw positive nanoseconds from GPU duration or GPU time columns count.
A generic duration is accepted only for the Metal GPU intervals schema
with a raw duration element. Display formatting can supply labels only.
Export inspects at most 32 candidate tables, 64 MiB of XML in total and
250,000 elements per XML document. A limit stops processing before publishing
the summary. The new directory retains any XML already exported by Instruments.
