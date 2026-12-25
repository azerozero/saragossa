# Compile-time features

The LLM core (loading, tokenizer, generation and caches) is always compiled.
All the features below are in `default`: a usual build keeps the existing
capabilities and defaults. Modules stay where they are; the guards apply to
their entry points and their dependencies.

| Feature | Scope | Direct optional dependencies |
|---|---|---|
| `metal` | Apple Silicon GPU backend | `dep:metal`, `dep:block`, `dep:objc` (macOS) |
| `devtools` | Diagnostics, conversion, oracles and DFlash draft | None |
| `stt` | Whisper, transcription and incremental sessions | `dep:flate2`, `dep:rustfft`, `dep:hound`, `dep:symphonia`, `dep:symphonia-opus` |
| `tts` | Qwen3 talker, codec, Mimi, cloning and voices | `dep:rustfft`, `dep:hound` |
| `diar` | Nemotron-3-Diarization, `diarize` command and `/v1/audio/diarization` route | `dep:rustfft`, `dep:hound` |
| `vision` | CPU RGB preprocessing, internal image/embedding entry points and M-RoPE oracles | None |
| `denoise` | CPU DeepFilterNet3, `enhance` command and `/v1/audio/enhance` route | `dep:rustfft`, `dep:hound` |
| `embed` | e5-small text embedder | None |
| `serve` | HTTP/Unix server and the `serve`, `bench-serve` commands | `dep:getrandom` |
| `decision` | Decision heads, classifiers, `/v1/decide` and `/v1/systemone` routes | None |
| `ws` | `serve` WebSocket: `/v1/realtime` and `/v1/audio/enhance/ws` | `dep:sha1_smol` |

`ws` also enables `serve` and `denoise`. The Qwen4 tokenizer uses `base64`
even in a minimal build, so it is an unconditional dependency.

Four features stay out of `default`. The [MCP command](mcp.md) uses
`mcp`, which enables `serve` and adds `toml_edit` and `rustix` on macOS.
The [macOS menu](menubar.md) uses `menubar` to enable `mcp` and build
the separate `saragossa-menu` binary with `objc2`,
`objc2-app-kit` and `objc2-foundation` on macOS. The server's opt-in Unix
administration routes only require `serve`. For [streaming denoising](voice-isolation.md),
`h2` adds an HTTP/2 h2c listener and `webtransport` adds HTTP/3 WebTransport
(Rust 1.88 or later). `/v1/realtime` also requires `stt` and `tts`.

The speculative embedding classifier requires `decision` **and** `embed`.
Without it, the LLM core's heuristic routing stays available. `serve` enables
no modality implicitly. An STT/TTS/diarization/denoising/embeddings route that
is not compiled answers HTTP **501** with the feature to enable, even for an
invalid body; a modality that is compiled but not configured keeps its usual
**400** error.

Without `devtools`, the CLI help can still mention `qwen4-greedy` and KL
diagnostics. Build with `devtools` to use those commands.

Without `denoise`, `enhance` is absent and `serve --enhance-model` is
rejected, like the STT/TTS/embeddings options. The `POST /v1/audio/enhance`
route then answers **501** before decoding the body. With `denoise`, the DFN3
weights are loaded on demand from `--enhance-model FILE`; a route that is not
configured keeps its **400** error.

`diar` enables neither `stt`, nor `tts`, nor `metal`. Without it, `diarize`
and `serve --diar-model` are rejected; the route answers **501**. With it,
`serve --diar-model DIR` loads the weights on demand. The offline command
accepts `--cpu` to run without Metal.

`denoise` enables neither `stt`, nor `tts`, nor `metal`: the DFN3 engine and
its resampling run on the CPU. WAV input is converted to mono 48 kHz and the
output stays at 48 kHz. Resampling is shared with TTS and the STT fixtures,
with no dependency between these modalities.

`vision` ships neither a public image transport nor a full encoder: media
requests are still rejected: HTTP **501** without the feature, **400** with it
until the transport ships. The image/video CLI options are still rejected.
The multimodal header validations and the cache metadata stay in the core so
that text models load and snapshots are recognized without reinterpreting
their format. The generic Metal pipelines stay shared across modalities.

## Minimal binaries

LLM only, with CLI and Metal, without server or development tools:

```sh
CARGO_BUILD_JOBS=2 taskpolicy -b cargo build --release --no-default-features --features metal
./target/release/saragossa --help
./target/release/saragossa run ./models/llm --backend metal
```

STT as the only extra modality, exposed by the server; the LLM core is still
compiled but no LLM model is loaded:

```sh
CARGO_BUILD_JOBS=2 taskpolicy -b cargo build --release --no-default-features --features metal,stt,serve
./target/release/saragossa serve --stt-model ./models/whisper
```

To embed only the STT library: `--no-default-features --features
metal,stt`. For a CPU engine, omit `metal`. Dropping `devtools` no longer
removes the binary. The weights used in the examples must be present locally.

CPU-only denoising, with the CLI and the server:

```sh
CARGO_BUILD_JOBS=2 taskpolicy -b cargo build --release --no-default-features --features denoise,serve
./target/release/saragossa enhance --model ./models/dfn3.safetensors --input noisy.wav --output clean.wav
./target/release/saragossa serve --enhance-model ./models/dfn3.safetensors
```

## Checking the combinations

The macOS `feature-check` job partitions `cargo hack check --each-feature`
while keeping Metal, checks every feature but one, and runs Clippy on the
minimal LLM. The examples and domain tests declare their prerequisites.
Without cargo-hack installed, use the following local loop, which installs no
tool and downloads no dependency:

```bash
set -euo pipefail
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=2
features=(devtools stt tts diar vision denoise embed serve decision)
taskpolicy -b cargo check --all-targets --no-default-features --features metal
for feature in "${features[@]}"; do
  taskpolicy -b cargo check --all-targets --no-default-features --features "metal,$feature"
  selected=metal
  for other in "${features[@]}"; do
    if [[ "$other" != "$feature" ]]; then selected+=",$other"; fi
  done
  taskpolicy -b cargo check --all-targets --no-default-features --features "$selected"
done
```

Features choose the compiled code; the
[TOML profiles](design/configuration.md) then tune the server and never
re-enable a modality that is absent from the binary.

## CPU builds on Linux and Windows

Linux and Windows support the CPU reference backend (correctness first, slow
for large models). No GPU backend is provided there. The default `metal`
feature stays enabled for compatibility with macOS, but its dependency and
implementation are compiled only on macOS. Existing Apple Silicon builds keep
their Metal path.

```sh
cargo build
cargo build --no-default-features                     # LLM core and CLI, no server
cargo build --no-default-features --features devtools # plus diagnostics and conversion
cargo test --lib --no-default-features --features devtools
```

Windows clients use TCP. Set `SARAGOSSA_API_KEY` in both terminals to the
same secret. In the first terminal, replace `DIR` with the local weights
directory. Start the benchmark in the second.

```sh
saragossa serve --backend cpu --port 8090 --model chat=DIR
saragossa bench-serve --url 127.0.0.1:8090 --model chat
```

On Linux, the predictive memory guard reads total host RAM from
`/proc/meminfo` and process RSS from `/proc/self/status`. It does not account
for cgroup limits, swapped pages, or system-wide memory pressure; the pressure
watcher remains macOS-only. On Windows, the system memory guard is disabled
with a warning because no process footprint probe is available. CPU BF16
weights use the existing f32 fallback, which needs more memory than compact
Metal storage.
