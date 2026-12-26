# Control a local server from the macOS menu bar

Build both executables in the same directory and launch the accessory.
It has no Dock icon and starts no server until you choose **Start**.

```sh
cargo build --release --features menubar --bins
./target/release/saragossa-menu
```

Choose **Configuration → Add Model…**, enter a unique ID and an absolute
local directory containing a `config.json` file, then choose **Start**.
Add the first model before editing the listen address. The menu saves
`~/.config/saragossa/menu.toml`. **Open Configuration…** still opens the
file in a text editor, including when a syntax error prevents a form from
opening. A minimal file looks like this.

```toml
extends = "exact"
listen = "/tmp/saragossa-serve.sock"

[[models]]
id = "chat"
path = "/path/to/model"

[[models]]
id = "code"
path = "/path/to/another/model"
```

Use `saragossa-menu --config PATH --socket PATH` for a different file and
default control socket. Without `listen`, the menu uses that socket for
both inference and control. Its default is `/tmp/saragossa-serve.sock`.
The same build includes [stdio tools for Claude Code](mcp.md).

- **Models** shows each registered alias. A grey row means its weights
  are unloaded. Loaded rows include the latest decode rate, the decode
  path (AR, MTP, DFlash, Suffix or Hybrid), estimated memory including
  KV, and active generation requests.
  A dash means no observation yet.
- **Copy Address** copies the inference endpoint shown in the menu.
- **Configuration → Listen Address… ↻** accepts an absolute Unix socket
  path or an IP and port such as `127.0.0.1:8081` or `[::1]:8081`.
  **Save & Restart ↻** tests a new TCP address before saving or stopping
  the running child. If the bind fails, the file and server stay unchanged.
  The test releases the port, so another process can still claim it before
  the replacement starts. With a Unix path,
  administration follows that path. With TCP the menu keeps its default
  control socket and passes `--admin-socket PATH` separately. Set
  `SARAGOSSA_API_KEY` in the menu environment before using TCP. The menu
  never writes the token to the file or command line. Only the menu can
  set a non-loopback IP through these controls. This exposes the API over
  plain HTTP. Use a protected network or TLS proxy.
- **Add Model…** and **Edit or Remove Model** update `[[models]]` entries.
  The form checks for a `config.json` file before saving a model path and
  keeps your input when validation fails. Confirm **Remove** to unregister
  an alias. Its files stay on disk. Keep at least one entry.
  When stopped, changes apply on the next start.
  While running, the menu sends SIGHUP to its own child. Each directory
  must contain a readable `config.json`. The current request finishes
  before the engine applies the changes. A refusal leaves the previous
  registry active and reports an error on the next poll. Correct the
  saved entry and try again.
- The forms edit only `listen`, model IDs and paths. They preserve comments
  and other settings, check for intervening edits and replace the file
  atomically with mode 0600. The launcher can read a symlink, but the
  forms only replace regular files with a single link. To edit a linked
  configuration, use **Open Configuration…** or point `--config` at the
  original file. The launcher reads the preset from `extends`
  and passes `--profile PRESET --models-file PATH`. Other profile sections
  in this menu file are preserved and ignored. The model file is the sole
  registry and cannot be combined with CLI or profile model entries.
  Both the menu and MCP require absolute model paths.

The menu bar title shows the server state or an error. Open the menu for
details. An error stays visible until you choose another action or the
server starts returning a status after a poll without one. If a restart
fails because of invalid TOML, the menu keeps showing the line and column
even while the original server responds to polls. Reopening the menu
preserves the diagnostic.

The launcher appends server stderr to the configuration path with `.log`
added (by default `~/.config/saragossa/menu.toml.log`, mode 0600). When
preparing a launch, it renames a log of at least 1 MiB to `.log.1`,
replacing the previous backup, and opens a new private log. The old
process can still write its final diagnostics to the backup. The log can
grow beyond 1 MiB during a session.

- **GPU 25%**, **GPU 50%**, **GPU 75%** and **GPU 100%** change the GPU
  duty cycle immediately on any same-user server with admin enabled.
  Live changes leave the Rayon CPU thread pool untouched. Automatic
  yielding or power limits can lower the effective share. With
  `--power guarded`, a thermal pause can still suspend work at any share.
  Changing the share leaves that protection in place.
- **Profile for Next Start** selects `exact`, `fast`, `low-mem` or
  `throughput` while stopped. **Start** launches the server. With a
  running child, **Profile (Restart)** applies the new preset immediately.
  The initial preset comes from `extends` and defaults to `exact`.
  This selects reference arithmetic even though an unconfigured server
  now uses [Qwen4 FAST defaults](acceleration-defaults.md#profiles).
- **Stop** sends SIGTERM to the child. After 10 seconds, the menu sends
  SIGKILL and waits up to 2 more seconds for the child to exit. **Restart**
  and profile changes validate the configuration first, then use the same
  stop sequence. The menu launches the replacement only after confirming
  the old process has exited. It reports an error if the stop fails.
  These actions can interrupt a generation. The menu remembers
  the last preset and share selected in this session and passes them as
  `--profile` and `--gpu-share` on subsequent launches. At launch,
  `--gpu-share` can also limit the new process's CPU pool.
- **Quit Saragossa Menu** leaves the server running. Reopening the menu
  marks that instance **External**. You can still change its GPU share.
  Start, Stop, Restart, profile changes and both forms are disabled for
  an external server. Only the original launcher holds its child handle.

## Unix administration

To monitor a separately started server, add `--admin` to its `serve`
command and use the same socket. Without opt-in the routes return 404.
Combining `--admin` with `--port` fails at startup. A TCP server can opt
into a separate Unix listener with `--admin-socket PATH`. That socket
accepts only administration and metrics. The TCP port never serves them,
even with a valid bearer. The Unix socket has mode 0600.
On SIGUSR2 the replacement inherits both listeners. If the
[SSD prefix cache](serve-prefix-ssd.md) is active, the server refuses
the relay and keeps serving until you restart it. With `--port 0`,
`/admin/status` reports the port chosen by the kernel.
The server refuses to unlink a live socket. It removes a stale socket
only after a refused connection and a second check of its device and inode.
The server checks the peer's effective UID on every admin request
(`getpeereid` on macOS, `SO_PEERCRED` on Linux). The menu checks the
server UID before sending each request and verifies that the response
PID matches the connected peer.

Another local user can occupy the default socket path in `/tmp` before
the server starts. The UID checks prevent the menu from sending requests
to that user, but the occupied path can still block startup. On a shared
Mac, use `--socket` with a path inside a directory you own with mode 0700.
Use the same path for the menu and any separately launched server.

```sh
socket=/tmp/saragossa-serve.sock
curl --unix-socket "$socket" http://localhost/admin/status
curl --unix-socket "$socket" -H 'Content-Type: application/json' \
  -d '{"value":50}' http://localhost/admin/gpu_share
```

Both calls return a snapshot. The POST accepts only an integer from 10
through 100 and rejects bodies over 128 bytes with HTTP 413.
The profile is a preset name, `default` or `custom` for a file.
`loaded_model` is the most recently used loaded alias, or null when none
is loaded. `last_generation` stays null until a completion and retains its
own alias after unload. Its rate uses decode tokens and decode time only.
A missing measurement is null. The probe reads counters without submitting
inference work.

```json
{
  "pid": 1234,
  "profile": "exact",
  "listen": "/tmp/saragossa-serve.sock",
  "reload_failed": false,
  "active": false,
  "models": [
    { "name": "chat", "loaded": true, "tok_s": 42.5, "badge": "MTP",
      "memory_bytes": 2147483648, "kv_bytes": 1048576, "active_requests": 0 },
    { "name": "code", "loaded": false, "tok_s": null, "badge": null,
      "memory_bytes": 0, "kv_bytes": 0, "active_requests": 0 }
  ],
  "gpu_share": { "requested": 50, "effective": 25 },
  "loaded_model": "chat",
  "last_generation": { "model": "chat", "tok_s": 42.5, "badge": "MTP" }
}
```

## Monitoring

**Ouvrir le monitoring** opens a point-in-time Prometheus text snapshot in
TextEdit. Reopen it for a fresh reading. To scrape directly, use the same
Unix socket and UID as for status.

```sh
curl --unix-socket "$socket" http://localhost/metrics
```

The endpoint emits Prometheus text 0.0.4. The menu caps the entire status
reply at 16 KiB and metrics at 256 KiB. Both endpoints cap request bodies
at 128 bytes. The separate `POST /admin/menu` handoff accepts up to 64 KiB
on the same authenticated Unix socket when built with MCP on macOS.
No metric includes a model directory, prompt or token.
The server omits unobserved values. All series use the `saragossa_` prefix.

| Metric | Meaning |
| --- | --- |
| `active_requests`, `queued_requests` | Engine work in progress and waiting jobs across the process |
| `gpu_share_requested_percent`, `gpu_share_effective_percent` | Requested and current GPU duty cycles |
| `model_loaded`, `model_active_requests` | Residency (0 or 1) and active generation requests per model |
| `model_memory_bytes`, `model_kv_bytes` | Total estimate and its KV component per model |
| `prefill_tokens_per_second`, `decode_tokens_per_second` | Latest fresh prompt and decode rates per model |
| `ttft_seconds` | Per-model summary of time to first token, excluding queue and model load. Batched requests use prefill duration as an estimate. Nearest-rank quantiles 0.5 and 0.95 cover the last 128 observed completions. |
| `speculation_acceptance_ratio` | Accepted divided by proposed draft tokens per model, cumulative where the decoder reports counts |

Memory counts shared weights once per alias and adds each engine's caches.
The generic decoder publishes retained prefix state plus a bf16 estimate
for active prompts. Olala and Flash-Next use allocated KV dimensions.
Flash-Next also counts retained prefix checkpoints.
Estimates can differ from process footprint due to scratch buffers,
cache sharing, quantization and memory pressure.

## Manual checks

1. Use a disposable directory and pass distinct `--config` and `--socket`
   paths inside it. Check the menu appears without a Dock icon. Open the
   configuration twice and verify edits survive. With invalid TOML, choose
   **Start** and reopen the menu. Check the diagnostic remains visible
   until you choose another action. For a CPU-only smoke test,
   use a temporary directory with only `{}` in `config.json` and send no
   inference requests.
2. Select a profile while stopped. Check that the server waits for **Start**.
   Start it and verify the PID, profile and unloaded state with GET.
   Check the log permissions with `ls -l`. Try all four shares and confirm
   the PID stays fixed. POST 9 and 101 and check that both return 400.
3. Choose 25%, switch profiles, then restart. Verify a new PID each time
   with the expected preset and 25% requested. Break the TOML and check
   that restart preserves the old PID and reports the line and column.
   Reopen the menu and wait through another poll. The error should remain
   visible. Repair the file and choose **Restart**. Check that the error
   clears and the PID changes. Stop, start and quit the menu. GET should
   still work.
4. Reopen the menu. Change the share on the external server and verify it
   with GET. Check that Start, Stop, Restart and profile selection are
   disabled. Close the menu and stop the test server separately. Repeat
   without `--admin` and verify the HTTP 404 and disabled Start action.
5. In Activity Monitor, measure the menu's average CPU over several idle
   minutes with the menu closed. The target is below 0.1%. Check refresh
   on open and after sleep. Polls are 20 seconds apart when idle and
   2 seconds apart while open or busy.
6. When inference is available, repeat with a real generation. Check
   that share changes work mid-stream and that the final rate and
   badge match the decode path.

7. Use two temporary directories containing only a readable `config.json`
   with `{}`. Start with one alias, then add, rename and remove the second.
   Check the grey rows and unchanged PID. Verify comments and unrelated
   keys survive. Change the file externally while a form is open and check
   that Save reports a conflict. Try a directory without `config.json`
   and verify the form keeps both fields and the file stays unchanged.
   Cancel a removal and check the alias remains. Confirm it and verify
   only the registry entry disappears.
8. Change the socket with **Listen Address… ↻** and check the new PID and
   copied address. With a test bearer in the menu environment, switch to
   loopback TCP. Verify that only the control socket returns status and
   metrics. Try another port already in use and check the error, unchanged
   PID and unchanged TOML. Compare **Ouvrir le monitoring** with the curl
   output above.
9. Launch with a symlink to the configuration. Check **Start** works
   and a form save explains the link restriction without replacing it.
