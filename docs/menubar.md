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

- **GPU Share** changes the running server immediately. The effective
  share can be lower because of automatic yielding or power limits.
- **Profile (Restart)** restarts the child with `--profile exact`, `fast`,
  `low-mem` or `throughput`. The menu remembers the selection for this
  session. The initial preset comes from `extends` and defaults to `exact`.
- **Stop** sends SIGTERM to the child. **Restart** rereads the model list
  first. Either action can interrupt a generation. A restart resets the
  live GPU share.
- **Quit Saragossa Menu** leaves the server running. Reopening the menu
  makes that instance read-only. Only the original launcher holds its
  child handle.

## Unix administration

To monitor a separately started server, add `--admin` to its `serve`
command and use the same socket. Without this flag the routes return 404.
Combining it with `--port` fails at startup. The socket has mode 0600.
The server checks the peer's effective UID on every admin request
(`getpeereid` on macOS). Any process running as the same user can change
the share through the API. The menu additionally restricts changes to
its own child.

```sh
socket=/tmp/saragossa-serve.sock
curl --unix-socket "$socket" http://localhost/admin/status
curl --unix-socket "$socket" -H 'Content-Type: application/json' \
  -d '{"value":50}' http://localhost/admin/gpu_share
```

Both calls return a snapshot. The POST accepts only an integer from 10
through 100. The profile is a preset name, `default` or `custom` for a file.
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
   configuration twice and verify edits survive. For a CPU-only smoke test,
   register a nonexistent absolute directory and send no inference requests.
2. Choose **Start**. Verify the PID, profile and unloaded state with GET.
   Try all four shares and confirm the PID stays fixed. POST 9 and 101
   and check that both return 400 without changing the share.
3. Switch profiles, then restart. Verify a new PID each time, with the
   expected preset. Break the TOML and confirm restart preserves the old
   PID. Repair it. Stop, start and quit the menu. GET should still work.
4. Reopen the menu. Verify status is readable and all server controls
   are disabled. Close the menu and stop the test server separately.
   Repeat with a server lacking `--admin` and verify Start cannot replace it.
5. In Activity Monitor, measure the menu's average CPU over several idle
   minutes with the menu closed. The target is below 0.1%. Check refresh
   on open and after sleep. Polls are 20 seconds apart when idle and
   2 seconds apart while open or busy.
6. When inference is available, repeat with a real generation. Check
   that share changes work mid-stream and that the final rate and
   AR, MTP or DFlash badge match the decode path.
