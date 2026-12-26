# saragossa

Run language and speech models locally on an Apple Silicon Mac. One Rust
binary gives you a CLI and an OpenAI-compatible HTTP server. The engine
keeps decoding on the GPU with Metal and needs no Python or MLX runtime.

[![Rust CI](https://github.com/azerozero/saragossa/actions/workflows/rust.yml/badge.svg?branch=main)](https://github.com/azerozero/saragossa/actions/workflows/rust.yml)
[![Latest release](https://img.shields.io/github/v/release/azerozero/saragossa)](https://github.com/azerozero/saragossa/releases)
[![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE-APACHE)

On **21 November 2026**, an **M5 Max with 128 GiB** on AC power decoded
**169.7 tok/s** with Qwen3.6-35B-A3B 4-bit and its official multi-token
prediction (MTP) head. With MTP, mlx-vlm 0.8.0 reached 153.9 tok/s. Both
rates are medians of 3 runs with a 512-token prompt and 256 greedy output
tokens. On the 27B 4-bit model, mlx-vlm led at 4096 and 16384 tokens.
See the [full results and method](docs/performance.md#decode-throughput).

## Install and run

You need Apple Silicon, Homebrew and the Metal Toolchain. If the toolchain
is missing, run `xcodebuild -downloadComponent MetalToolchain` first.

```sh
brew install azerozero/tap/saragossa
saragossa doctor
saragossa run mlx-community/Qwen3-4B-4bit --prompt "Bonjour"
```

`doctor` checks the Metal device, unified memory, disk space and model cache.
The first `run` downloads the model from Hugging Face when needed. It writes
the generated text to stdout and diagnostics to stderr.

An excerpt of the `doctor` health section on an M5 Max:

```text
## HEALTH
- ✓ **backend rust-metal** - Metal device: Apple M5 Max; shader compilation and GPU execution not tested
- ✓ **memory** - Unified memory: 128.0 GiB
- ✓ **HF cache disk space** - 54.8 GiB available on the cache filesystem; download size not checked
- ✓ **resident full decode** - full=on, linear=on (runtime setting; model eligibility not tested)
- ✓ **prefix-cache** - enabled=on, cap=4 (runtime setting)
```

The `run` command prints only the reply on stdout:

```text
Bonjour ! Comment puis-je vous aider aujourd'hui ? 😊
```

Omit `--prompt` for interactive chat, or use `--prompt -` to read stdin.
To download weights ahead of time, run `saragossa pull mlx-community/Qwen3-4B-4bit`.
List cached snapshots with `saragossa list`. For gated models, accept the
model license on Hugging Face and set `HF_TOKEN` before downloading.

## Serve the same model

Start the server in one terminal. The name to the left of `=` is the model
ID your client sends.

```sh
saragossa serve --model chat=mlx-community/Qwen3-4B-4bit
```

Send a request from a second terminal over the default Unix socket.

```sh
curl --unix-socket /tmp/saragossa-serve.sock http://localhost/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"Bonjour"}]}'
```

Read the reply in `choices[0].message.content`.

```json
{
  "object": "chat.completion",
  "model": "chat",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Bonjour ! Comment puis-je vous aider aujourd'hui ? 😊"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": { "prompt_tokens": 13, "completion_tokens": 13, "total_tokens": 26 }
}
```

The reply also carries `id` and `created`, omitted here.

If curl cannot connect, check that the server is running and using the
same socket. For a model 404, check that `chat` appears in `/v1/models`.
A lazy model can pass `/ready` before its weights load. Inspect `/v1/status`
for load state and counters.

```sh
curl --unix-socket /tmp/saragossa-serve.sock http://localhost/v1/models
curl --unix-socket /tmp/saragossa-serve.sock http://localhost/ready
curl --unix-socket /tmp/saragossa-serve.sock http://localhost/v1/status
```

To pin a revision, add `--revision REV` to `saragossa pull`. For a custom
cache add `--cache-dir DIR`. Pass the printed snapshot path to `run` or
`serve --model chat=PATH`. Local paths starting with `./`, `../`, `/` or `~` must exist for `run` and `pull`.
`serve` can register a missing local path until load time. Use `--preload`
to catch loading errors at startup.

## What you can do

- **Chat and generate structured text.** Use the [HTTP API](docs/serve.md),
  [JSON schemas](docs/serve-json-schema.md) or [persistent prefix cache](docs/serve-prefix-ssd.md).
- **Manage a local server on macOS.** Use the [menu bar and local metrics](docs/menubar.md)
  or [MCP over stdio](docs/mcp.md).
- **Transcribe recordings.** Use [Whisper](docs/stt-streaming.md),
  [remove noise](docs/voice-isolation.md) or [label speakers](docs/diarization.md).
- **Synthesize speech.** [Qwen3-TTS](docs/tts-generation.md) produces WAV
  or raw PCM, in one response or as a stream.
- **Embed text.** Serve e5-small on the CPU with `--embed-model` and `/v1/embeddings`.
- **Score choices.** Run [Qwen3.5 decision models](docs/decision-models.md)
  through `/v1/decide` or `/v1/systemone`.

For example, with local Nemotron-3-Diarization weights and a WAV recording,
list the speaker segments as JSON.

```sh
saragossa diarize --model-dir ./models/Nemotron-3-Diarization --format json audio.wav
```

### Model support

Loading a checkpoint, rendering a chat and validating its output are
separate checks. Results below apply to the linked models and test cases.

| Family | Loader | Chat and limits | Validation |
|---|---|---|---|
| Qwen3 | Dense, including the 4B example | Text chat needs a recognized ChatML template | [Configuration tests](src/config/tests.rs) |
| Qwen3.5, 3.6 and 3.8 | Dense and MoE | ChatML and tools. Speculation depends on the checkpoint. | [27B and 35B-A3B measurements](docs/performance.md), [greedy checks](docs/perf/greedy-identity.md) |
| Qwen4 / Flash-Next | `qwen4_exp`, `qwen4_moe`, `qwen4_exp_text`, `qwen4_moe_text` | Metal text chat, `--engines 1` only. No tools, logprobs, guided output or `--max-tok-s`. | [Resident decode](docs/perf/flashnext-resident.md), [sparse attention](docs/perf/flashnext-qsa-sparse.md) |
| Flint | `flint` MoE with attention sinks | Native chat and tools | [Loader and logits tests](src/qwen_loader/flint_tests.rs) |
| Gemma 3 and 4 | Gemma 3 text, Gemma 4 dense (`gemma4_unified`) and MoE (`gemma4`) | Native chat templates. Tools on Gemma 4. | [Template comparisons](src/golden/chat_templates.rs), [Gemma 4 prefill](docs/perf/gemma4-prefill.md) |
| Llama 3.1+ and Mistral 7B Instruct v0.3 | Llama 3 RoPE scaling supported. Both families reject nonzero `sliding_window`. | Text chat without tools | [Template comparisons](src/golden/chat_templates.rs), [Mistral KL tests](src/golden/kld.rs) |
| OVH Olala-v1.0 | Dedicated resident loader | Autoregressive chat. No logprobs, guided output, `stop` or `n > 1`. | [Replay results and limits](docs/perf/olala-v4.md) |

The MLX affine loader accepts **2, 3, 4, 5, 6 and 8 bits**. Kernel support
depends on the layer and group size. See [quantization and memory](docs/performance.md#quantization-formats)
and [micro-scaled formats](docs/quantization/micro-scales.md).

Qwen4 Flash-Next on Metal defaults to FAST prefill in chunks of up to 2048
rows. Eligible layers use one-pass QSA, pipelined DeltaNet and compact BM32
MoE. Decode uses indexed attention, shared u8 fusion and two-dispatch
hyper-connections where supported. Prefill can change generated tokens.
See [Flash-Next controls](docs/acceleration-defaults.md#flash-next-controls)
to restore the previous defaults or use `--profile exact` for reference arithmetic.

Choose `--profile exact`, `fast`, `low-mem`, `throughput` or a TOML file.
See [configuration](docs/design/configuration.md) for DFlash, GPU sharing
and `--power quiet|auto|guarded`, and [acceleration defaults](docs/acceleration-defaults.md)
for kernel settings and numerical trade-offs.

## Use saragossa from Rust

Use Rust 1.88 or later. The crate is distributed through Git. Pin the
revision in your project's `Cargo.toml`.

```toml
[dependencies]
saragossa = { git = "https://github.com/azerozero/saragossa", rev = "0b9f4202ede63b0336d40e0d081f6f94d4222d22" }
```

This example renders a Qwen chat prompt with thinking disabled. It runs
without weights or a GPU.

```rust
use saragossa::{render_qwen_chatml, ChatTemplateMessage, QWEN_EMPTY_THINK_BLOCK};

fn main() {
    let messages = [ChatTemplateMessage::new("user", "Bonjour")];
    let prompt = render_qwen_chatml(&messages, true, false);
    assert!(prompt.ends_with(QWEN_EMPTY_THINK_BLOCK));
    println!("{prompt}");
}
```

### Module map

| Start here | Responsibility |
|---|---|
| [Library](src/lib.rs) and [CLI](src/main.rs) | Public API and command dispatch |
| [Loader](src/qwen_loader.rs) and [decoder](src/decoder.rs) | Model weights, generation and verification |
| [Resident decode](src/decode_resident.rs) and [Metal backend](src/metal_backend/mod.rs) | GPU state, buffers and kernels |
| [Whisper](src/whisper.rs), [TTS](src/tts/mod.rs) and [embeddings](src/text_embedder/mod.rs) | Transcription, speech synthesis and text vectors |
| [Server](src/serve/mod.rs) and [runtime settings](src/runtime_flags.rs) | HTTP transport, scheduling and configuration |

### Contributing, security and license

To install from a checkout, run `cargo install --path . --locked`. See
[build features](docs/features.md) for minimal builds and CPU support on
Linux and Windows. Fork the repository, work on a branch and open a pull
request against `main`. Follow the [contribution guide](CONTRIBUTING.md)
and [test strategy](docs/TEST_STRATEGY.md).

Report vulnerabilities through the [security policy](SECURITY.md).
See the [changelog](CHANGELOG.md) for release history. The engine is
licensed under [Apache-2.0](LICENSE-APACHE).
