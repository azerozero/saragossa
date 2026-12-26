# Control a local Saragossa server from Claude Code

On macOS, build both executables together. Put their directory on your
`PATH` before starting Claude Code, or use the absolute path to the
`saragossa` executable in the registration command.

```sh
cargo build --release --features menubar --bins
export PATH="$PWD/target/release:$PATH"
claude mcp add saragossa -- saragossa mcp
claude mcp get saragossa
```

Open [Saragossa Menu](menubar.md) and choose **Start** for live profile
and configuration changes. The `mcp` feature alone builds the CLI without
the AppKit accessory. Launching the MCP process starts no inference server
and loads no weights.

For custom paths, pass the same options to the menu and MCP. For example,
use this registration instead of the default one.

```sh
claude mcp add saragossa -- saragossa mcp \
  --config "$HOME/.config/saragossa/menu.toml" --socket "$HOME/.config/saragossa/admin.sock"
```

The defaults are `~/.config/saragossa/menu.toml` and
`/tmp/saragossa-serve.sock`. A Unix `listen` in the file takes precedence
over `--socket`. For TCP inference, `--socket` selects the separate local
admin socket. Keep it in a private directory on shared machines.

## Tools

Review the arguments before approving a write. The first three tools
are marked read-only and the remaining four are marked destructive.

| Tool | Example arguments | Result |
| --- | --- | --- |
| `status` | `{}` | PID, endpoint, profile, GPU share, model rates, memory and last generation |
| `list_models` | `{}` | Registered models including unloaded aliases, KV bytes and active requests |
| `metrics` | `{}` | Numeric samples from `/metrics`, keyed by metric and labels without the `saragossa_` prefix |
| `set_gpu_share` | `{"value":50}` | Live snapshot after setting an integer percentage from 10 through 100 |
| `restart_with_profile` | `{"profile":"fast"}` | Launch a replacement with `exact`, `fast`, `low-mem` or `throughput`. Interrupts active work. Leaves `extends` unchanged. |
| `set_models` | `{"models":[{"id":"chat","path":"/path/to/model"}]}` | Replace the **entire** registry. Omitted aliases disappear. Model files stay on disk. Request SIGHUP when running. |
| `set_listen` | `{"listen":"/tmp/saragossa-serve.sock"}` | Save an absolute Unix socket path or loopback IP and port. Restart the menu child when running. |

With no listener, the two configuration tools save for the next start.
They use the menu's atomic 0600 editor and validation. Keep at least one
unique ID and use absolute paths to local directories containing
`config.json`. Set the models before the address. TCP requires
`SARAGOSSA_API_KEY` in the process that saves the address and in the
launcher. MCP accepts loopback addresses such as `127.0.0.1:8081` and
`[::1]:8081`. Only the menu can choose a non-loopback address, which
exposes the inference API over plain HTTP. MCP always uses stdio.

With a running server, the launcher edits its own configuration. A
separately started server with Unix administration enabled permits the
three reads and live GPU changes. Profile and file changes require the
original menu to still own the child. Closing the menu or handing over
with SIGUSR2 ends that ownership. A refused request never falls back to
an offline save.

`launched` reports a spawned PID. `reload_requested` reports delivery of
SIGHUP. Poll `status` to confirm readiness, the expected aliases and
`reload_failed: false`. After a failed reload, check the menu log and fix
the saved file. The previous registry can still be active.

## Transport and checks

The synchronous JSON-RPC handler uses the existing JSON library for
[MCP initialization](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle),
ping, tool discovery and calls. This small [stdio](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)
surface needs no MCP runtime or network listener. It supports protocol
versions `2025-06-18` and `2025-11-25` without batching. Send one UTF-8
message per line, up to 64 KiB excluding the newline. The server ignores
blank lines and drains oversized lines.
Only protocol replies go to stdout. Tool failures set `isError`.

The menu and MCP use the same Unix client, peer UID check and response
PID check. For `POST /admin/menu`, the child passes the verified connection
to its launcher over an unnamed socket pair. The optional `rustix`
dependency provides safe file descriptor transfer. Only the launcher
holds the child handle. It can reply on the original connection even
after a restart. No tool accepts a PID, executable or arbitrary TOML key.

For a CPU-only check, run `cargo test --features menubar --test mcp --test serve_menu`.
The tests exercise the stdio binary, a fake admin socket and a supervised
CPU server with metadata stubs. To check the client manually, open
`/mcp` in Claude Code, inspect the seven tools and ask for `status`.
Use a disposable menu configuration to try a profile change and verify
the new PID. Quit the menu and check that another restart is refused.
