# Configuration profiles

The Cargo [build features](../features.md) choose the code; a TOML profile then
tunes the server and never re-enables a modality absent from the binary.
Priority per key: dedicated CLI options > `--set` > environment > file > preset >
default. `saragossa config print` shows values and their origins. See the
[Qwen4 FAST reporting caveat](../acceleration-defaults.md#profiles).

## Speculative decoding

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

`auto` keeps the model's discovery and fallback policy. `off` disables both
MTP and DFlash. `mtp` disables DFlash discovery. Explicit `dflash` requirements
depend on the model.

- **Qwen4 Flash-Next** uses the Metal trunk and a compatible drafter with
  native bf16 projections. No MTP head is required. Pass
  `--speculation dflash --draft-model PATH` to `run` or `serve`, or set both
  `speculation.mode` and `speculation.draft_model`. Use `--temperature 0` for
  `run` and `"temperature": 0` in each chat request. DFlash rejects sampling.
  In `auto`, greedy generation uses MTP depth 1 when a head is available.
  Otherwise it uses autoregressive (AR) decoding, as do sampled requests.
- **Generic decoder** requires Metal, `devtools`, an active MTP head, supported
  generation options and a loadable drafter. [Automatic discovery](../dflash-auto.md)
  can supply the drafter. Explicit `dflash` fails if a requirement is missing
  and keeps a compatible drafter even when MTP would be faster.
- **Olala** accepts `off` and `auto` with AR decoding. It rejects explicit
  MTP or DFlash modes and enabled draft or sidecar overrides.

For example, point `MODEL` and `DRAFT` at local Flash-Next and drafter directories.
Use one of these commands.

```sh
saragossa run "$MODEL" --backend metal --temperature 0 --prompt "Hello" \
  --speculation dflash --draft-model "$DRAFT"
saragossa serve --model chat="$MODEL" --backend metal \
  --speculation dflash --draft-model "$DRAFT"
```

The path settings map to `SARAGOSSA_RUST_DFLASH_DRAFT_DIR` and
`SARAGOSSA_RUST_MTP_SIDECAR`. An empty draft path or `"0"` disables DFlash.
Within one profile layer, `off` and `mtp` disable DFlash even when a draft
path is present. Environment values override TOML defaults per key. Use
dedicated options or `--set` to override the environment. Restart the server
after changing speculation settings.

For one-shot diagnostics with `SARAGOSSA_RUST_MTP_ACCEPTANCE` or
`SARAGOSSA_RUST_DFLASH_ACCEPTANCE`, choose `auto`. Explicit `dflash` is
incompatible with these diagnostics.

## Commands, presets and reload

- `saragossa config check FILE|PRESET [--set k=v]...`: validates; syntax or schema error with line and column, exit code 2.
- `saragossa config print [FILE|PRESET] [--set k=v]...`: one line `key = value  # origin` per key (`--set`, `env NAME`, `profile FILE`, `preset NAME`, `default`). The dedicated `serve` options (`--max-tokens-cap`...) and secrets are not covered.
- `serve --set section.key=value` (repeatable): CLI priority, so above the environment. TOML value, or plain text. An explicit dedicated option (`--read-timeout-secs`) wins over `--set` for the same key.
- `run`, `serve` and `qwen4-greedy` accept `--profile NAME|FILE` (`--config` remains an alias), with `SARAGOSSA_CONFIG` as the fallback source. `config print --profile fast` shows a preset; without a source, `config print` also inherits `SARAGOSSA_CONFIG`. `config --help` and `config check --help` exit successfully without reading files.
- Presets: `--profile exact|fast|low-mem|throughput` or `extends = "low-mem"` (a single level). `exact` selects reference arithmetic; `fast` opts into non-bit-identical kernels judged using KL (see the [profile table](../acceleration-defaults.md#profiles)). `low-mem`: 16 connections, queue 8, 2 streams, pool 1, 64 MiB in flight, prefix cache 2 GiB, 1 enhance stream, memory margin 4 GiB. `throughput`: 128 connections, queue 64, pool 4, 1 GiB in flight, prefix cache 32 GiB, 4 enhance streams. Values not measured. A local file named like a preset must be passed with a path (`./low-mem`).
- On Unix, without a profile, `serve` preserves an inherited `SIG_IGN` for SIGHUP, as set by `nohup`. Otherwise SIGHUP stops `serve` from accepting new connections. It cancels a SIGUSR2 child only if the child has yet to report ready. The parent finishes requests in progress and exits after at most `serve.drain_timeout_secs` (30 seconds by default). A longer request is cut short. Using `--set` alone still selects this behavior.
- With a profile from `--profile`, `--config` or `SARAGOSSA_CONFIG`, SIGHUP reloads it and keeps serving, even under `nohup`. A built-in preset counts as a profile. Changes to `serve.read_timeout_secs` affect new connections, `serve.max_tokens_cap` affects subsequent requests, and `serve.idle_unload_secs` affects the next idle wait. Changes to `serve.max_tok_s` and `serve.gpu_share` take effect at the next token or command buffer (sleep interrupted within 20 ms when going back to 100). The engine applies the `[[models]]` list (`id`, `path`) between requests. New models require a local path with `config.json`. A read error or a change to any other key leaves the entire configuration intact. The log lists keys that require a restart. Batch eligibility uses the token cap from launch.
  - With a profile, even under `nohup`, a SIGUSR2 relay child starts with the default SIGHUP disposition because `exec` resets the parent's reload handler. A SIGHUP delivered to the child before it installs its own handler terminates it. The parent keeps serving.

## GPU sharing

### Fixed share and token rate

Use `--gpu-share 10-100` with `run` or `serve` (profile key `serve.gpu_share`).
The default is 100. At launch the share also limits the Rayon pool to that
percentage of cores. Later share changes leave the pool size alone.

The engine measures each command buffer's busy time
(`GPUEndTime - GPUStartTime`). It budgets `busy * 100 / share` for the
cycle and sleeps for the remainder after crediting elapsed wall time since
the last pause ended. After a setting change or more than 1 s of inactivity,
the sleep is `busy * (100 / share - 1)`. The inactivity timer starts when the
sleep ends. At 25%, a 4 s buffer owes 12 s of sleep. Carried debt is bounded
at 60 s and oversleep credit at 250 ms.

- **Prefill.** Below 100%, resident prefill commits once per chunk (4096 rows
  by default), so the engine can pause between chunks. A short prompt still
  uses one buffer. Kernel timing and section profiling own their buffers and
  skip these pauses. The kernel order and greedy output stay identical
  (`resident_prefill_chunk_split_under_share_is_bit_exact`).
- **Decode.** Pacing applies to AR, MTP and DFlash command buffers. Throttling
  disables pipelining. If a running pipeline sees a lower share at refill,
  it drains queued work and keeps one buffer in flight until the share returns
  to 100%, then resumes with four. Before this change, queued work continued
  during sleep and reached about 33% at share 25 and 100% at share 50
  (`gpu_share_drop_mid_pipeline_holds_duty_synthetic`).
- **Interruption.** The engine checks sleeps at least every 20 ms. A share
  change (including realtime priority), cancellation, connection reset or
  server drain clears the debt. A drain can follow SIGHUP without a profile
  or a successful SIGUSR2 handover. On Unix, only confirmed socket errors
  (`ECONNRESET`, `ECONNABORTED`, `EPIPE`, `ENOTCONN`) count as resets.
  EOF alone leaves the pause intact. In a batch all clients must reset.
  SIGTERM and SIGINT end the process. Waking cannot preempt a running GPU
  buffer or admit another job on a busy serial engine.

`--max-tok-s R` (`serve.max_tok_s`) additionally caps AR decode in tokens
per second. MTP, DFlash and light batching ignore this cap. Flash-Next
rejects it. A pipeline already in flight ignores a newly set token cap.
For memory limits use `memory.cap_bytes`, `memory.headroom_bytes` and
`serve.prefix_cache_bytes`. GPU sharing does not limit context length or disk I/O.

With a profile, edit `serve.gpu_share` or `serve.max_tok_s` and send
`kill -HUP <pid>`. Changes apply at the next command buffer or eligible AR
token. Removing a key restores 100% or unlimited tokens per second.
Explicit CLI settings and `SARAGOSSA_RUST_MAX_TOK_S` (also `RETI_`) take
precedence over the reloaded file.

### Yield on user input

On macOS, `--auto-yield` is opt-in (`serve.auto_yield = true` or
`SARAGOSSA_SERVE_AUTO_YIELD=1`). The server checks hardware keyboard and
mouse activity once a second. Input within the last 5 s lowers the share.
After `serve.auto_yield_idle_secs` without input (default 60, minimum 5),
the configured share returns. Between thresholds the state stays unchanged.

By default, the low share follows other processes' GPU use averaged over
5 s. The server clamps `100 - external GPU percentage - 10` to **10–50%**
and never exceeds the configured share. `serve.auto_yield_share` (default
25, range 10–100) supplies the starting and fallback percentage. Set
`serve.auto_yield_dynamic = false` or `SARAGOSSA_SERVE_AUTO_YIELD_DYNAMIC=0`
to keep that percentage fixed while yielding.

These settings require a restart. A share reloaded during yielding becomes
the normal share when input stops. Greedy tokens stay identical
(`gpu_share_keeps_greedy_output_synthetic`, switching every 3 ms).
The HID counter includes typing into a local client. It misses synthetic
events and game controllers and cannot detect full-screen apps. Without a
graphical session the server keeps the configured share.

### Yield to other GPU users

On macOS, `--auto-yield-adaptive` enables experimental work-conserving
yielding. The equivalent settings are `serve.auto_yield_adaptive = true`
and `SARAGOSSA_SERVE_AUTO_YIELD_ADAPTIVE=1`. This mode implies
`--auto-yield`, ignores keyboard and mouse input and requires a restart.

The server checks other processes' GPU time once per second. One sample at
or above 15% triggers dynamic yielding (10–50%, capped by the configured
share). Five consecutive samples below 15% restore the configured share.
If a sample is unavailable, the controller falls back to
`serve.auto_yield_share` (25% by default) until it measures a full idle window.

Both dynamic modes read `accumulatedGPUTime` from other processes'
`AGXDeviceUserClient` clients through IOKit. On an M5 Max with 17 clients,
the debug build used about 0.5 ms of CPU per sample, or about 0.05% of one
core. The previous `ioreg` child needed about 10 ms (240 M instructions).
The ignored test `in_process_gpu_time_matches_ioreg_and_is_cheap` compares
the clients and the cost.

The GPU priority measurements have three limits.

- On the test M5 Max, the idle desktop used 7.3 to 8.6% of the GPU
  (WindowServer alone about 7.5%). The lightest test window brought total
  external use to 19 to 22%, including WindowServer. This was measured at
  night with the window not presented, so its load was not paced by the
  100 Hz display.
  The 15% threshold depends on resolution and refresh rate.
- A burst shorter than 1 s can register a sampling period late. A competing
  application that cannot reach 15% while the server is busy may go undetected.
- In the foreground test, the frontmost Metal window kept its solo p99
  frame interval under 100% background GPU load, even with a single 5 s
  command buffer. The exception was a dispatch with threads lasting about
  1 s. Shares of 25% and 50% cost 76% and 53% of server throughput respectively
  without improving foreground performance. The end-to-end check replaced
  the synthetic background load with `serve`.

When running as a service, `taskpolicy -b` or `ProcessType = Background` in
launchd lowers CPU and I/O priority. GPU pacing is controlled separately
by `--gpu-share` and `--auto-yield`.

### Measure a fixed 25% share

On an otherwise idle machine, put a looping game benchmark or GPU app in
the foreground. Read its frame counter (for example with `MTL_HUD_ENABLED=1`)
and send continuous 512-token chat requests to the server. Compare four
3-minute passes in ABBA order, moving the mouse to keep yielding active.
Use the same model for both commands and leave adaptive yielding off.

```sh
# A
saragossa serve --model chat="$MODEL"
# B
saragossa serve --model chat="$MODEL" --auto-yield \
  --set serve.auto_yield_dynamic=false --set serve.auto_yield_share=25
```

Run the game alone and the server alone as controls. Record median fps,
1% low, median tokens per second from response timings and the delay in
the `auto-yield:` log. Check whether B approaches the game's solo fps and
25% of the server's solo throughput, then returns to full speed 60 s after
the last input.

## Server lifecycle and priorities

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

### Flash-Next kernel defaults

`saragossa config print` shows the following `[acceleration]` settings
and their origins. Set a boolean to `false` in TOML or use the corresponding
[environment switch](../acceleration-defaults.md#flash-next-controls) at
`0` before startup. The engine still checks hardware, shapes, quantization
and batch size at dispatch.

| Key | Default policy |
| --- | --- |
| `qwen4_qsa_onepass` | One-pass bf16 attention for eligible sparse FAST prefill |
| `qwen4_prefill_dn_pipelined` | Pipelined DeltaNet scan in FAST prefill without captures |
| `qwen4_prefill_moe_seg` | Compact routing in eligible FAST cooperative prefill |
| `qwen4_prefill_moe_seg_variant` | `"bm32"` with fused shared combine |
| `qwen4_qsa_indexed_ar` | Indexed sparse attention during eligible AR steps |
| `qwen4_moe_decode` | Three-dispatch MoE is on for eligible Flash-Next greedy AR and depth-one MTP. The `exact` preset disables it. See [requirements and measurements](../acceleration-defaults.md#three-dispatch-moe-decode). |
| `moe_shared_u8` | Fused shared projections for Flash-Next only. An explicit setting applies to all executors. |
| `qwen4_encode_ahead` | On except under `exact`. Record one AR step or an eligible depth-one MTP verifier during the preceding submission. |
| `qwen4_hc_boundary` | Two dispatches per eligible resident single-token hyper-connection site |

Compact routing requires at least 1024 rows and the Qwen4 35B u4/gs64
expert shape. Shorter or unsupported chunks retain the grouped path when
available. Set `SARAGOSSA_QWEN4_PREFILL_MOE_SEG=0` for grouped MoE.
`SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT` also accepts `base`, `single`
and `staged`. An unrecognized environment value retains the legacy `base`
fallback. Profiles reject unknown schedules. The selector cannot override
a disabled parent switch.

With 2048 rows per chunk, [12 balanced blocks](../perf/flashnext-row-prefill-na-exact.md#bm32-shared-combine)
measured a median TTFT speedup over grouped MoE of 1.0586× at 4k and
1.0489× at 32k (`p_block=0.00049` at each length). The fused combine
preserved the bits of the earlier two-pass BM32 implementation, which
measured 1.043× and 1.042× in separate runs.

For [packed DeltaNet u8 projections](../perf/flashnext-deltanet-prefill.md#packed-u8-projections),
`SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM` defaults to `2x2`. Set `0`, `off` or
`false` to restore the usual FAST tile. The alternative `4x1` also accepts
the legacy values `1`, `on` and `true`. An empty or invalid value emits a
warning and disables packed GEMM.

Both schedules require native NAX and at least 32 rows of batched FAST
prefill. Rollback captures, DFlash taps and strict verification keep the
original path. Without native NAX or a usable unrolled gs64 tile, the
engine uses the existing projection selector. If native NAX is unavailable,
an explicit schedule emits one warning on stderr. The default stays silent.

The [bitwise checks in #593](https://github.com/azerozero/saragossa/pull/593)
compared the packed schedules with the unrolled FAST tile. With real-text
token IDs, 12 [xtask ABBA](../perf/methodology.md) blocks per length gave
the following TTFT speedups for `2x2` relative to `0`.

| Prompt | Speedup | 95% interval | `p` |
| --- | ---: | ---: | ---: |
| 4k | 1.0071× | [1.0027, 1.0115] | 0.007 |
| 32k | 1.0091× | [1.0075, 1.0107] | 0.0005 |

The 4k interval for `4x1` included 1 (1.008×, [0.988, 1.029]), so that
schedule remains an explicit choice.

For the hyper-connection (HC) down projection, FAST prefill defaults to
`SARAGOSSA_QWEN4_HC_DOWN_TILE=64`. On eligible narrow gs64 u8 NAX projections
with at least 32 rows, two SIMD groups share a tile of dequantized weights.
The 64×32 tile keeps the 32×32 tile's accumulation order and split-K
partitions. Set `32` to restore the smaller tile. An empty or invalid value
warns and selects `32`. If the wide pipeline for the selected loader is
unavailable, the engine keeps the original 32×32 plan.

On M5 Max with Qwen4-35B-A3B oQ4e, 12 [xtask ABBA](../perf/methodology.md)
blocks per length compared `64` with `32` using real-text token IDs and
2048 rows per chunk. Speedup is time to first token with `32` divided by
time to first token with `64`.

| Prompt | Speedup | 95% interval | `p` |
| --- | ---: | ---: | ---: |
| 4k | 1.0047× | [1.0034, 1.0060] | 0.0005 |
| 32k | 1.0049× | [1.0037, 1.0061] | 0.0005 |

Eligible FAST prefill fuses the hyper-connection up projection and stream
mix by default. Set `SARAGOSSA_QWEN4_HC_UP_MIX=0` (or `off` or `false`)
before startup to restore the separate operations and avoid the extra
weight copies. An empty or invalid value emits a warning and keeps the
default. Unsupported sites and chunks shorter than 32 rows still use the
separate operations.

The stream-aligned weights add about 170 MiB of resident memory on Qwen4
35B when all sites qualify. By default, if `MemoryGuard` refuses a site's
extra weights and upload scratch, the loader warns once on stderr and
keeps the separate operations at that site. With an explicit
`SARAGOSSA_QWEN4_HC_UP_MIX=1` (or `on` or `true`), the same refusal fails
the load.

Two [xtask ABBA](../perf/methodology.md) runs on M5 Max with Qwen4-35B-A3B
oQ4e measured time to first token with 2048 rows per chunk and 12 blocks
per length. Speedup is the ratio of unfused to fused time. The identity
checks in [#614](https://github.com/azerozero/saragossa/pull/614) produced
bitwise equal digests with fusion on and off.

| Prompt | Speedup | 95% interval | `p` |
| --- | ---: | ---: | ---: |
| 4k (real-text token IDs) | 1.054× | [1.015, 1.095] | 0.014 |
| 32k (33 distinct token IDs) | 1.039× | [1.038, 1.041] | 0.0005 |

### Flash-Next prefill casts

Set `SARAGOSSA_QWEN4_PREFILL_NO_CAST=1` before loading the model to let
eligible FAST prefill kernels produce bf16 activations directly. The
switch defaults off and requires FAST. It accepts `1`, `on` and `true`.
Unset, empty or unrecognized values leave it off.

The shared expert and DeltaNet retain their original f32 arithmetic up to
the bf16 store. Fused HC up/mix keeps its f32 output and reuses the HC
normalization buffer for a bf16 copy. The loader also keeps a bf16 copy
of each trunk router, adding 40 MiB on Qwen4-35B-A3B. The load guard
includes these copies and the temporary upload vector. See the
[cast inventory](../perf/flashnext-prefill-casts.md) for eligibility and
the conversions that remain.

### Flash-Next decode scheduling

The `exact` preset disables both encode-ahead and three-dispatch MoE decode.
Other presets inherit the engine defaults. To select serial recording alone,
set `SARAGOSSA_QWEN4_ENCODE_AHEAD=0` or `--set acceleration.qwen4_encode_ahead=false`.
The independent `SARAGOSSA_QWEN4_DECODE_TRACE=1` diagnostic requires
`devtools` and defaults off. Both switches are cached at first use. Restart
the process to change them. The [resident scheduling rules](../perf/flashnext-resident.md#recording-one-command-ahead)
describe eligibility, late inputs and profiling exclusions.

### Flash-Next verification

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
