# Control a local server from the macOS menu bar

Build both executables in the same directory and launch the accessory.
It has no Dock icon and starts no server until you choose **Start**.

```sh
cargo build --release --features menubar --bins
./target/release/saragossa-menu
```

Choose **Open Configuration…** to create or open
`~/.config/saragossa/menu.toml` in your text editor. Enter a local model
directory, save the file, then choose **Start**. The launcher accepts this
subset of the [profile format](design/configuration.md).

```toml
extends = "exact"

[[models]]
id = "chat"
path = "/path/to/model"
```

Use `saragossa-menu --config PATH --socket PATH` to override the menu file
and Unix socket. The socket defaults to `/tmp/saragossa-serve.sock`. The
launcher passes each entry as `--model ID=PATH`. Use a local absolute path
to avoid resolving a remote model reference.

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
  yielding or power limits can lower the effective share.
- **Profile for Next Start** selects `exact`, `fast`, `low-mem` or
  `throughput` while stopped. **Start** launches the server. With a
  running child, **Profile (Restart)** applies the new preset immediately.
  The initial preset comes from `extends` and defaults to `exact`.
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
  Start, Stop, Restart and profile changes are disabled for an external
  server. Only the original launcher holds its child handle.

## Unix administration

To monitor a separately started server, add `--admin` to its `serve`
command and use the same socket. Without this flag the routes return 404.
Combining it with `--port` fails at startup. The socket has mode 0600.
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
  "active": false,
  "gpu_share": { "requested": 50, "effective": 25 },
  "loaded_model": "chat",
  "last_generation": { "model": "chat", "tok_s": 42.5, "badge": "MTP" }
}
```

## Manual checks

1. Use a disposable directory and pass distinct `--config` and `--socket`
   paths inside it. Check the menu appears without a Dock icon. Open the
   configuration twice and verify edits survive. With invalid TOML, choose
   **Start** and reopen the menu. Check the diagnostic remains visible
   until you choose another action. For a CPU-only smoke test,
   register a nonexistent absolute directory and send no inference requests.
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
   AR, MTP or DFlash badge match the decode path.
