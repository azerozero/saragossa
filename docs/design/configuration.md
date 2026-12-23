# Configuration profiles

The Cargo [build features](../features.md) choose the code; a TOML profile then
tunes the server and never re-enables a modality absent from the binary.
Priority per key: dedicated CLI options > `--set` > environment > file > preset >
default. `saragossa config print` shows the retained value and its origin.

## Commands, presets and reload

`run`, one-shot (`--model-dir`) and `serve` accept `--speculation MODE`,
`--draft-model PATH` and `--mtp-sidecar PATH`. These are aliases for
`--set speculation.mode=MODE`, `--set speculation.draft_model=PATH` and
`--set speculation.mtp_sidecar=PATH`. Dedicated options take priority over `--set`
regardless of argument order; repeated dedicated options use the last value.
They take priority over environment variables and reject control characters in
their values. The equivalent profile section is:

```toml
[speculation]
mode = "auto" # off | auto | mtp | dflash
# draft_model = "/path/to/drafter"
# mtp_sidecar = "/path/to/mtp.safetensors"
```

`auto` keeps existing discovery and fallback behavior. `off` disables MTP and
DFlash; `mtp` disables DFlash discovery. `dflash` requires an eligible Metal MTP
path and a loadable drafter (including auto-discovery), otherwise loading fails
with guidance. It does not skip a discovered drafter merely because MTP is faster.
The path settings map to `SARAGOSSA_RUST_DFLASH_DRAFT_DIR` and
`SARAGOSSA_RUST_MTP_SIDECAR`; an empty draft path or `"0"` disables DFlash.
Within one profile layer, `off`/`mtp` disable DFlash even when a draft path is
present. Environment values still override TOML defaults per key; use the CLI
options or `--set` to override the environment. The selected path is logged once
at load, with a fallback reason. Qwen4 Flash-Next supports `off`, `auto` and `mtp`
(sampling stays on AR); DFlash and enabled draft-model overrides are rejected.
Olala accepts `off` and `auto` with AR decoding; explicit MTP/DFlash modes and
enabled draft or sidecar overrides are rejected. One-shot `dflash` mode cannot
be combined with `SARAGOSSA_RUST_MTP_ACCEPTANCE` or
`SARAGOSSA_RUST_DFLASH_ACCEPTANCE`; use `auto` for those diagnostic runs.
Speculation settings require a restart. Existing presets retain their decode policy.

- `saragossa config check FILE|PRESET [--set k=v]...`: validates; syntax or schema error with line and column, exit code 2.
- `saragossa config print [FILE|PRESET] [--set k=v]...`: one line `key = value  # origin` per key (`--set`, `env NAME`, `profile FILE`, `preset NAME`, `default`). The dedicated `serve` options (`--max-tokens-cap`...) and secrets are not covered.
- `serve --set section.cle=valeur` (repeatable): CLI priority, so above the environment. TOML value, or plain text. An explicit dedicated option (`--read-timeout-secs`) wins over `--set` for the same key.
- `run`, `serve` and `qwen4-greedy` accept `--profile NAME|FILE` (`--config` remains an alias), with `SARAGOSSA_CONFIG` as the fallback source. `config print --profile fast` shows a preset; without a source, `config print` also inherits `SARAGOSSA_CONFIG`. `config --help` and `config check --help` exit successfully without reading files.
- Presets: `--profile exact|fast|low-mem|throughput` or `extends = "low-mem"` (a single level). `exact` selects reference arithmetic; `fast` opts into non-bit-identical kernels judged using KL (see the [profile table](../acceleration-defaults.md#profiles)). `low-mem`: 16 connections, queue 8, 2 streams, pool 1, 64 MiB in flight, prefix cache 2 GiB, 1 enhance stream, memory margin 4 GiB. `throughput`: 128 connections, queue 64, pool 4, 1 GiB in flight, prefix cache 32 GiB, 4 enhance streams. Values not measured. A local file named like a preset must be passed with a path (`./low-mem`).
- On Unix, without a profile, `serve` preserves an inherited `SIG_IGN` for SIGHUP, as set by `nohup`. Otherwise SIGHUP stops `serve` from accepting new connections. It cancels a SIGUSR2 child only if the child has yet to report ready. The parent finishes requests in progress and exits after at most `serve.drain_timeout_secs` (30 seconds by default). A longer request is cut short. Using `--set` alone still selects this behavior.
- With a profile from `--profile`, `--config` or `SARAGOSSA_CONFIG`, SIGHUP reloads it and keeps serving, even under `nohup`. A built-in preset counts as a profile. Changes to `serve.read_timeout_secs` affect new connections, `serve.max_tokens_cap` affects subsequent requests, and `serve.idle_unload_secs` affects the next idle wait. Changes to `serve.max_tok_s` and `serve.gpu_share` take effect at the next token or command buffer (sleep interrupted within 20 ms when going back to 100). The engine applies the `[[models]]` list (`id`, `path`) between requests. New models require a local path with `config.json`. A read error or a change to any other key leaves the entire configuration intact. The log lists keys that require a restart. Batch eligibility uses the token cap from launch.
  - With a profile, even under `nohup`, a SIGUSR2 relay child starts with the default SIGHUP disposition because `exec` resets the parent's reload handler. A SIGHUP delivered to the child before it installs its own handler terminates it. The parent keeps serving.
- Working on the Mac during inference: `--gpu-share 10-100` (`run`, `serve`, `serve.gpu_share`) measures the GPU time of each command buffer (`GPUEndTime - GPUStartTime`) and then sleeps the remainder of `busy * 100 / share` after crediting wall time since the previous pause ended (same setting generation, within 1 s; otherwise `busy * (100 / share - 1)`), in decode (AR, MTP, DFlash, a speculative turn = its command buffers) as between prefill chunks. Below 100, the resident prefill commits one command buffer per chunk (4096 rows by default) instead of one for the whole prompt, so the sleep lands between chunks; the kernels and their order do not change and the output stays bit-identical (test `resident_prefill_chunk_split_under_share_is_bit_exact`). Per-chunk commits and their sleeps do not apply when prefill section profiling or kernel timing is enabled, because those paths own their command buffers. The sleep owed after a command buffer is no longer capped at 1 s: a 4 s buffer at share 25 owes 12 s, with a 60 s sanity bound on carried debt; oversleep credit remains capped at 250 ms. The 1 s inactivity expiry starts at the end of the sleep, so the long pause itself cannot expire the debt. Sleep is checked in slices of at most 20 ms and interrupted by a setting/share generation change (including realtime priority), cancellation of the request being served, a reset client connection, or a drain after SIGHUP without a profile or a successful SIGUSR2 handover. In a batch, a disconnect interrupts the sleep only once all clients of the batch have reset. A half-closed or quietly closed client does not shorten the pause: on Unix, the HTTP probe only interrupts on confirmed socket errors (ECONNRESET, ECONNABORTED, EPIPE, ENOTCONN), never on EOF alone. SIGTERM/SIGINT end the process, and the sleep with it. Each interruption clears the remaining debt, as a setting change does. Waking does not preempt a running GPU command buffer or make the serial engine admit a new request before the current job ends. A prompt of one chunk or less is still one command buffer. It also bounds the rayon pool to `share` % of the cores, set once at launch. At 100 or without the option, the path is unchanged (one atomic load); the greedy output does not change, only the timing does. The decode pipeline, which overlaps command buffers, is disabled under throttling; if the share drops below 100 after the pipeline is engaged (auto-yield, `--background-model`, SIGHUP), the pipeline rereads the share before each refill: once the command buffers already queued have drained, it keeps one in flight while the share is below 100 and goes back to four when it returns to 100, so the duty cycle holds (test `gpu_share_drop_mid_pipeline_holds_duty_synthetic`; before, the queued command buffers ran during the sleep: about 33 % achieved at share 25, 100 % at share 50). `--max-tok-s R` (`serve.max_tok_s`, formerly `SARAGOSSA_RUST_MAX_TOK_S`) additionally caps AR decode in tok/s; MTP and DFlash do not honor it (only `--gpu-share` throttles them). Limits: a decode pipeline already engaged does not see a `--max-tok-s` set afterwards; batched decode (lightbatch) ignores `--max-tok-s`. `max_tok_s` precedence: CLI > `SARAGOSSA_RUST_MAX_TOK_S` > profile, like the other keys. Out of scope: disk (read only at load time) and RAM, already bounded by `[memory] cap_bytes` / `headroom_bytes` (memory guard) and `serve.prefix_cache_bytes`, with no dedicated context cap.
- Reloading the share and the cap: changing `serve.gpu_share` or `serve.max_tok_s` in the profile then `kill -HUP <pid>` applies them live: the share at the next command buffer, current generation included, the cap at the next AR token (same exceptions as above: a pipeline already engaged ignores a new `max_tok_s`, MTP, DFlash and batches ignore `max_tok_s`); removing the key restores the default value (100, unlimited). As for `serve.idle_unload_secs`, a CLI option (`--gpu-share`, `--max-tok-s`) or the variable `SARAGOSSA_RUST_MAX_TOK_S` (alias `RETI_`) pins the value: the reloaded profile does not change it. There is no HTTP admin endpoint: the signal, reserved to the process owner, is enough and opens no network surface.
- Yielding the GPU when the Mac is in use (macOS, opt-in): `--auto-yield` (`serve.auto_yield = true`, `SARAGOSSA_SERVE_AUTO_YIELD=1`, precedence CLI > env > profile; off by default, path unchanged). A thread reads every second the time since the last keyboard or mouse input of the session (`CGEventSourceSecondsSinceLastEventType` on the HID hardware source, same counter as `HIDIdleTime`, no permission or dependency; synthetic events do not count). Input less than 5 s ago: the share drops to `serve.auto_yield_share` (25, 10 to 100, never above the configured share); after `serve.auto_yield_idle_secs` (60, at least 5) without input, the configured share returns. In between, the state does not change (hysteresis: no oscillation during a pause of a few seconds). Only the duty cycle changes, the rayon pool stays the one from launch; the tokens are identical (test `gpu_share_keeps_greedy_output_synthetic`, switching every 3 ms during generation). A SIGHUP during yielding records the new share, applied when idleness returns. These three keys require a restart. Limits: a game controller does not go through this counter (a game played only with a controller is not seen after 60 s), the foreground full-screen app is not detected, and typing your prompt in a local client also triggers yielding. Without a graphical session (system daemon), the counter is meaningless and the configured share stays.
- Work-conserving yielding (macOS, opt-in, experimental): `--auto-yield-adaptive` (`serve.auto_yield_adaptive = true`, `SARAGOSSA_SERVE_AUTO_YIELD_ADAPTIVE=1`, precedence CLI > env > profile, implies `--auto-yield`, restart required). Keyboard and mouse input no longer matter: a thread reads every second, all the time, the GPU time of each other process (`accumulatedGPUTime` of the `AGXDeviceUserClient` clients, our own pid excluded), in process through IOKit instead of an `ioreg` child. One sample at 15 % external GPU or more lowers the share at once to the dynamic share (`100 - theirs - 10`, 10 to 50, never above the configured share); the configured share comes back after 5 consecutive samples below 15 %. The threshold sits between the idle desktop (7.3 to 8.6 % on an M5 Max, WindowServer alone about 7.5 %) and the lightest load of the gpu-priority harness window (19 to 22 % total external, WindowServer included; measured at night with the window not presented, so its load was not paced at 100 Hz). Purpose: recover the throughput `--auto-yield` gives away while the user only types or reads, and keep yielding to another GPU job (a game, a render, another model) as before. It is not a smoothness feature: on an M5 Max, macOS already keeps a frontmost Metal window at its solo frame-interval p99 against a 100 % background GPU load, including a single 5 s command buffer, while `--gpu-share 25`/`50` cost 76/53 % of our throughput for no foreground gain (foreground harness of the gpu-priority campaign); the one exception seen is a dispatch whose threads each run about 1 s. Yielding therefore buys GPU time for other jobs, acoustics and heat, not frames. Without a measure (no AGX client, IOKit error), the share drops to `serve.auto_yield_share` (25) until a full idle window is measured again. Cost: the IOKit read replaces an `ioreg` child that took about 10 ms of CPU (240 M instructions) per sample; the in-process read costs about 0.5 ms of CPU per sample (M5 Max, 17 clients, debug build), about 0.05 % of one core at one sample per second (ignored test `in_process_gpu_time_matches_ioreg_and_is_cheap`, which also checks the clients against `ioreg`). The dynamic mode of `--auto-yield` uses the same reader. Limits: a burst shorter than the 1 s sampling period is seen one period late (a few frames), the 15 % threshold is calibrated on one machine and display (another refresh rate or resolution moves the WindowServer baseline), and a foreground app that only reaches the GPU after we release it (starved below 15 %) is not seen. The end-to-end throughput and foreground check comes from that harness (`serve` in place of the synthetic background load).
- Launching as a service: prefixing with `taskpolicy -b` (`taskpolicy -b saragossa serve --auto-yield ...`, or `ProcessType = Background` in the launchd plist) puts the process in the background class: CPU and I/O scheduling behind interactive apps. This does not throttle the GPU, hence `--gpu-share` and `--auto-yield`.
- Measurement protocol (to run outside benchmarks, machine idle): a game or GPU app with a frame counter (for example a looping game benchmark, fps read from the Metal overlay `MTL_HUD_ENABLED=1`) in the foreground, and `serve` generating continuously (looping 512-token chat requests, tok/s read from the response timings). Four 3-minute passes in ABBA order: A = `serve` without options, B = `serve --auto-yield` with the mouse moving (yielding active); plus two controls, the game alone and `serve` alone. Record median fps and 1% low, median tok/s, and the switch delay (`auto-yield:` log of `serve`). Criterion: fps under B close to the game alone, tok/s under B near 25% of `serve` alone, back to full speed 60 s after the last input.
- Freeing RAM when nobody uses `serve`: `--idle-unload-secs N` (`serve.idle_unload_secs`, `SARAGOSSA_RUST_IDLE_UNLOAD_SECS`, 0 or absent = disabled, live-reloadable by SIGHUP). After N seconds without a request, with an empty queue and an idle engine (never during a generation or with a queued request), the engine unloads all models through the existing invalidation path: weights, GPU arenas, KV, RAM prefix caches, STT/embeddings. The next request reloads on the engine thread and waits, without error; two simultaneous requests queue up. `--preload` models are unloaded like the others (preloading only applies at startup). The SSD prefix cache stays on disk. The log writes `unloaded idle_secs=… in_ms=… freed_bytes=…` and `loaded model=… in_ms=…`. Precedence: CLI > `--set` > `SARAGOSSA_RUST_IDLE_UNLOAD_SECS` > profile.
- SIGUSR2 (Unix), zero-downtime relay: `serve` relaunches the binary at the same path (or `--upgrade-binary PATH`) with the same arguments. The child inherits the TCP or Unix listening socket (`SARAGOSSA_LISTEN_FDS`, the only fd without FD_CLOEXEC), checks its address, adopts it and signals it over a socket pair (`SARAGOSSA_RELAY_READY_FD`). For a Unix socket, the child also checks that the path still names a socket with mode `0600` before announcing readiness. The old process then stops accepting, finishes its in-flight requests and exits, at the latest after `serve.drain_timeout_secs` (30, like `read_timeout_secs`): a streamed response longer than this delay is cut, tune accordingly. A child that does not report ready within 10 min is stopped. If the child exits before being ready, the old one continues and logs the error.
  - With an [SSD prefix cache](../serve-prefix-ssd.md), all relay modes refuse SIGUSR2 before spawning a child or draining connections. Stop the server and wait for it to release `cache.lock` before starting the new binary.
  - Enhance listeners: h2c and WebTransport follow in the same variable (`7,h2=9,wt=10`), address checked by the child. HTTP/2: the old process stops accepting, sends GOAWAY and waits for open streams to end. QUIC: both processes share the UDP socket; the child only reads it after its "ready" announcement, and from that announcement the old one no longer reads it and closes its sessions (CONNECTION_CLOSE, H3_NO_ERROR) so that clients reconnect to the child. Open WebTransport sessions do not migrate, and the child generates a new certificate (reread `/v1/audio/enhance/certificate`).
  - `serve.relay_mode`: `parallel` keeps both processes resident during the drain (models preloaded twice); `sequential` launches the child without preloading, its engine waits for the old one to exit (requests queued, beyond `serve.queue` a 503 response as usual) then preloads; `auto` (default) only goes sequential if `serve`'s memory guard refuses a second footprint equal to the old one's (guard disabled: parallel).
- Quiet mode (macOS Metal, opt-in): `--power quiet` (`serve.power`) lowers the GPU share (10 to 90) to keep the average GPU temperature (SMC `Tg*`) under `--power-temp-c` (55) and the average system power (SMC `PSTR`, 5 s) under `--power-watts` (30). `--power auto` only does it on battery. Unreadable sensors set the share to 25. Combined with `--gpu-share` and `--auto-yield` by taking the minimum; `SARAGOSSA_RUST_POWER_QUIET=0` turns it off.
- Priorities: `--background-model ID` (repeatable, `serve.background_models`) marks a chat model as a background task. During any other GPU request (audio routes, chat on another model), its generation drops to `--background-share N` (`serve.background_share`, 10 to 100, default 10) of the GPU, at minimum with `--gpu-share` and `--auto-yield`. Useful with `--engines` > 1; the tokens do not change. `SARAGOSSA_SERVE_PRIORITY=0` turns it off.

## Flash-Next resident prefix cache

Qwen4 reuse defaults off. Enable it with `serve --qwen4-prefix-cache` or
`SARAGOSSA_SERVE_PREFIX_CACHE=1`. The client chooses the session name with
the `X-Saragossa-Session` header or the `user` field. The header takes
precedence. Each engine keeps one branch per loaded model. A request for
another session or an anonymous request purges that branch and runs cold.
Returning to the previous name starts cold too.

**Trust model.** Session names provide no authentication. A client that
knows or guesses the active name can submit a candidate prompt and read
`x-saragossa-reused-prefix-tokens`. As with the generic cache, the restored
token count reveals prefix equality. Flash-Next reports matches in blocks
of 2,048 tokens. For mutually untrusted clients, isolate engines or have a
trusted proxy assign session names bound to authenticated users.

The request booleans `prefix_cache` and `cache_prompt` also work in
`extra_body`. Either can opt in when the server switch is unset. An explicit
false disables reuse.

`--qwen4-prefix-cache-bytes N` sets the Qwen4 checkpoint budget. Otherwise
Qwen4 uses the server byte cap (`SARAGOSSA_SERVE_PREFIX_CACHE_BYTES` or
`serve.prefix_cache_bytes`), then `SARAGOSSA_RUST_PREFIX_CACHE_BYTES` if
the server cap is unset, then 16 GiB. A request can lower that budget with
`prefix_cache_bytes`. The checkpoint count is the smallest of
`SARAGOSSA_SERVE_PREFIX_CACHE_BLOCKS`, `SARAGOSSA_SERVE_PREFIX_BLOCKS_PER_SESSION`
and any explicit `SARAGOSSA_RUST_PREFIX_CACHE_CAP`. A zero byte or count
limit disables storage. The engine evicts the least recently used checkpoint first.

Both byte variables and `SARAGOSSA_RUST_PREFIX_CACHE_CAP` are parsed strictly
at startup, even with a Qwen4 byte override. Surrounding whitespace is ignored
and a blank value counts as unset. Each nonblank value must be a non-negative
integer that fits in `usize`. Invalid values fail before model loading and
appear as a failed `prefix-cache` check in `saragossa doctor`.

Only complete 2,048-row chunks of AR and FAST MTP prefill are eligible.
The final prompt token always runs through the first decode step. A 32,768-token
prompt with 24,576 matching rows therefore needs 8,191 more prefill rows and
one decode step. Smaller guarded chunks, legacy MTP and DFlash run cold.
Switching between AR and MTP or unloading the model clears the branch.
Rewinding discards later checkpoints before their KV rows can be overwritten.
Growing a session copies the live KV and pooled keys once if memory permits.
Otherwise the server reopens the model cold. SSD caching remains unsupported.

## Frozen settings

These stay frozen for the lifetime of the process: the kernel kill-switches read
through `OnceLock` (`DECODE_RESIDENT_FULL`, `DECODE_PIPELINE`, `QMM_SKINNY_KERNEL`,
`LINEAR_*`, MoE variants), `KernelProfile` and the associated pipelines, the
backend, the KV format (`KV_QUANT`, `KV_BF16`), the arena layouts, cache block
sizes and characteristics of persistent snapshots. The weights,
quantizations, tokenizer, MTP/DFlash sidecars and classifier embedder
are chosen at load time: changing them requires at minimum draining,
invalidating the caches and reloading the model. A profile never resets
an already read `OnceLock` and never reinterprets a cache under another layout.

Qwen4 FAST uses grouped MoE by default. To try compact routing, set
`SARAGOSSA_QWEN4_PREFILL_MOE_SEG=1` before starting the process. Set
`SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT=bm32` to fuse the shared expert
into the routed sum. The selector alone leaves compact routing off.
It accepts `base` (the fallback), `single`, `bm32` and `staged`.
Compact routing requires FAST and cooperative MoE, at least 1024 rows
and the Qwen4 35B u4/gs64 expert shape. Exact mode, verification and
decode keep their existing paths.

With 2048 rows per chunk, [12 balanced blocks](../perf/flashnext-row-prefill-na-exact.md#bm32-shared-combine)
measured a median TTFT speedup over grouped MoE of 1.0586× at 4k and
1.0489× at 32k (`p_block=0.00049` at each length). The fused combine
preserved the bits of the earlier two-pass BM32 implementation, which
measured 1.043× and 1.042× in separate runs.

`SARAGOSSA_QWEN4_VERIFY_BATCHED` defaults to `1`, read once through
`runtime_flags`. Flash-Next / Qwen4 speculative verification uses the shared
row prefill trunk for 1 to 8 tokens, with per-row rollback. `0` restores the
single-row verification loop. Verification forces dense Steel QSA off only
within its encode scope and skips the optional cooperative prefill MoE: both
change the replay bits. Its row-exact matmuls stay below the 32-row minimum
of exact NA GEMM. Prefill's configured policies remain unchanged.

By default, `saragossa qwen4-greedy MODEL --input-ids 1,2,... --backend metal --mtp-depth N`
uses greedy MTP speculation with 1 to 7 drafts per cycle (`N=0` selects AR).
Without `--mtp-depth`, it keeps the trunk-only AR path and does not load the
MTP head. Use `--mtp-depth 1`: on M5 Max with Qwen4-35B-A3B oQ4e, at 256
greedy tokens after a 512-token prompt, it is the best or tied depth (code
×1.33, prose ×1.41 vs AR; depth 2 ×1.32 and ×1.37; depth 3 ×1.12 and
×1.19). With `--timings`, the usual JSON fields also include `mtp_depth`
and `tokens_per_cycle`, the mean of `1 + accepted drafts` over completed
cycles, excluding the final unconsumed token (0 when there are no cycles;
1 for nonempty AR at depth zero). The speculative `prefill_s` includes MTP
history preparation; `first_step_s` measures the last prompt token's trunk
step, and `decode_s` includes that step and all subsequent draft/verify cycles.

### Qwen4 suffix drafts

Set `SARAGOSSA_QWEN4_SUFFIX` before starting `run` or `serve`. Values are
case-insensitive. For `qwen4-greedy`, pass `--mtp-depth 0` for `only` or
`--mtp-depth 1` for `hybrid`. Omitting the depth keeps the AR reference.
For `run` and `serve`, suffix selection applies only to greedy decoding
with `speculation.mode` unset or `auto`. An explicit `--speculation mtp`
or `speculation.mode = "mtp"` keeps MTP at the configured depth. Explicit
`off`, DFlash and sampling also ignore suffix settings. In all three
commands, `SARAGOSSA_RUST_MTP_DECODE=0` disables MTP and suffix drafts.

| Value | Greedy decode |
|---|---|
| `off` (default) | Keep the existing speculation policy. |
| `only` | Load the trunk without MTP. Use a single AR step on a miss. |
| `hybrid` | Use a confident suffix chain or fall back to MTP. Zero MTP depth keeps AR. |

Use `SARAGOSSA_QWEN4_SUFFIX_PARAMS` to tune Qwen4 independently of
`SARAGOSSA_RUST_SUFFIX_DRAFT`, which controls classic Qwen lookups.
Unset or `1` selects `4:0.1` (minimum match length and cumulative
probability). Set `0` to disable suffixes and restore the ordinary policy.
With a suffix mode selected, malformed settings or a probability outside
`0..=1` cause a configuration error. Hybrid requires at least six matched
tokens, probability 0.75 and a chain of at least three tokens or the MTP
depth, whichever is longer. Stricter configured thresholds still apply.

Each request indexes the last 32,768 prompt tokens and committed output
on the CPU. Both modes can reuse cached 2,048-row prefill chunks. With
FAST disabled, set `SARAGOSSA_QWEN4_PREFILL_ROWS=2048` for reuse.
A hit restores the trunk and any MTP history. The request rebuilds its
own tree, with at most 24 nodes per indexed token. If the memory guard
declines the tree, a warning goes to stderr and decoding continues with
AR in `only` or MTP in `hybrid`. The trunk still sees the full prompt.
It checks up to seven proposals and accepts only the matching greedy
prefix. Hybrid updates MTP history from verified rows even on a suffix hit.

## Early thermal protection (experimental)

`serve --power guarded --power-temp-c 60` (or `serve.power = "guarded"` in a
profile) enables the protection on macOS Metal, on AC power and on battery.
The same mode exists in `run`. It stays opt-in and has not yet been validated
for thermal overshoot on real hardware.

The controller uses the maximum of the readable SMC GPU sensors, its slope over
the latest readings and `NSProcessInfo.thermalState`. It slows down before the
target, suspends new Metal submissions close to it and resumes them gradually
after two seconds below the target minus 5 °C. After a thermal pause it keeps
the share its regulator reached; only a start, a sensor gap or a stale
reading restarts at 10 %. Unlike quiet mode, guarded mode applies no system
power cap unless `--power-watts` (`serve.power_watts`) is given: `PSTR`
counts the whole machine and reads 52-175 W under inference on an M5 Max. An Apple `critical` state also
closes admission. Fans stay managed by macOS. Kernels and numerical choices are
unchanged.

This is not a hardware cap: an already submitted kernel can finish, the
temperature can still rise, other applications can heat the machine and some
sensors can be missing. The mode aims to reduce the engine's contribution. It
can strongly reduce tok/s.

Before the first reading, when the temperature is missing, or when the last
reading is more than three seconds old, no new compute submission is admitted.
After 120 seconds waiting at the same point, admission fails with
`ThermalPaused`; serve returns HTTP 503 with `Retry-After: 30`. A disconnect can
therefore wait for this bound before releasing the engine. An SSE response that
has already started keeps its HTTP status and ends with a thermal pause error
event carrying status 503 and a 30-second retry delay; it is not a complete
generation. If decoder or MTP warmup reaches this bound, serve logs a warning
and starts with the loaded model, skipping the remaining warmup.
Empty drain commands stay admitted to release the resources of work already
engaged.

System reference: [Apple thermal states](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum).
The validation criteria are the maximum overshoot and its duration, the
suspended time, the end-to-end latency and token identity, with the same model
and prompt. No "never above 60 °C" guarantee is made.
