# saragossa — Development guide

## Architecture

saragossa is a pure Rust inference engine for Apple Silicon. The Metal
kernels are driven with `metal-rs`; no Python, MLX or CUDA runtime is
required. The crate provides:

- Qwen dense/MoE and Gemma LLMs, with quantization and GPU-resident decode;
- Whisper STT, with resident encoder and decoder;
- Qwen3-TTS, its GPU codec and audio streaming;
- a CPU text embedder;
- `saragossa serve`, a local server compatible with the OpenAI endpoints for
  chat, transcriptions, synthesis and embeddings.

The Metal path aims for one command buffer per token in decode. The KV
buffers, the recurrent state, the activations and the sampling stay on the GPU
until the token identifier is returned. The CPU variants and the kill-switches
serve as a reference and as a measurable fallback.

## Module map

| Module | Responsibility |
|---|---|
| `src/decoder/` | generation, attention cache, resident decode and verification |
| `src/decode_resident/` | GPU arena, attention, dense/MoE tails and decode kernels |
| `src/metal_backend/` | buffers, pipelines, matmuls, MoE, prefill and Metal barriers |
| `src/metal_backend/ops/` | checked plans for resident Metal operations, encoded into the caller's command buffer |
| `src/ops/` | shared CPU operations for [reference math, RMSNorm and BERT](docs/perf/cpu-ops.md) and [TTS audio](docs/perf/audio-ops.md), with no Metal dependency |
| `src/qwen_loader/` | loading and validation of the model families |
| `src/qwen4_exp/` | uncached f32 CPU reference of Qwen3.8-Flash-Next (`qwen4_exp`) |
| `src/whisper/` | Whisper STT |
| `src/tts*.rs` | Qwen3-TTS talker, codec, Mimi and voices |
| `src/text_embedder/` | CPU text embeddings |
| `src/serve/` | local transport and OpenAI-compatible API; features `ws` (default), `h2` and `webtransport` (opt-in) for `enhance` streaming |
| `src/runtime_flags.rs` | single source of runtime flags and diagnostics |
| `src/kernels.metal` | general Metal kernels |
| `build.rs` | embeds the Git revision and prepares `assets/steel_attention.metal` in `OUT_DIR` |

## Rust and Metal conventions

- No `unwrap()` or `panic!` on fallible production paths. Return a typed error
  and propagate it with `?`.
- `expect()` documents a proven invariant with the prefix `invariant:`.
- Every `unsafe` block is local, minimal and preceded by `// SAFETY:`.
- Comments explain why. Use `TODO:`, `FIXME:`, `HACK:`, `NOTE:` and `SAFETY:`
  with a full sentence.
- GPU optimizations keep a CPU oracle or a golden. Numerical drift is
  measured, documented and tested before being enabled by default.
- Large files are split by domain responsibility; avoid new catch-all
  modules.

## Checks

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps --all-features --document-private-items
cargo build
cargo test --all-features
cargo deny check
cargo audit
cargo machete
```

`build.rs` embeds `SARAGOSSA_GIT_SHA` for `saragossa --version --verbose`.
It watches tracked files, the index, HEAD and loose or packed refs. Staged
or unstaged tracked changes append `-dirty`. Untracked files are ignored.
If Git or the checkout is unavailable, Cargo warns and embeds `unknown`.

The script copies the frozen Metal preamble into `OUT_DIR` for the `metal`
feature on an Apple Darwin target; otherwise it writes an empty file. It
compiles no shader. Shaders are compiled at runtime by
`new_library_with_source`; running them requires a compatible Metal device.
Inference tests that need weights stay ignored or are enabled explicitly;
the ordinary gates download and run no model.

The [`prek.toml`](prek.toml) hooks run the fast checks at commit and the
dependency checks at push.

## Contributions and releases

The public flow is: fork the repository, short branch, pull request to
`main`, then green CI. Commits follow Conventional Commits in English and add
no automated authorship trailer.

`release-plz` prepares version changes, the changelog and Git tags.
Distribution goes through GitHub releases and Homebrew, with no publication on
crates.io. An ordinary contribution does not edit tags by hand and does not
run `cargo publish`.
