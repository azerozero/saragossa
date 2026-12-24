# Test strategy

## Scope and levels of evidence

The suite validates the engine and its public interfaces. It separates
deterministic CPU computation, transport without real weights, parser
robustness, and user-facing quality on local snapshots. CPU coverage does not
measure audio quality or Metal parity.

Audit points 1–6 are handled on the TTS fix branch; this branch does not
change their oracles. Point 7 is reserved and documented in
[tests/fixtures/wer](../tests/fixtures/wer/README.md), with no download.

## Traceability matrix

| Point / contract | Proof or target | Execution | Limit |
| --- | --- | --- | --- |
| SSD-1 | `shared_ssd_authorization_properties`, `shared_ssd_rounds_preamble_and_splits_only_usable_blocks`, `shared_ssd_two_sessions_and_restart` | CPU, synthetic server and isolated processes | Covers token boundaries, tenant separation and publication from a shorter block |
| SSD-2 | `shared_ssd_charges_only_new_kv_rows`, `shared_ssd_rejects_long_private_suffix_before_prefill`, `shared_ssd_two_sessions_and_restart`, `shared_ssd_evicts_the_oldest_boundary_under_a_smaller_budget` | CPU, deterministic limits | The 65,536-row cache is prepopulated. The server checks the exact block-hit budget and one byte less |
| SSD-2 | `shared_ssd_extension_charges_the_live_copy_at_destination_precision`, `shared_ssd_ram_extension_limits`, `shared_ssd_metal_ram_admission` | CPU byte counts and policy subprocesses, ignored Metal test in `gpu-synthetic.yml` | Checks alignment, minimum tail, row and per-op thresholds, in-place f32 readback and forced copy with synthetic limits |
| SSD-3 | `shared_ssd_covers_only_the_authorized_tokens`, `shared_ssd_metal_mtp_matches_cold_after_restart`, `shared_ssd_metal_mtp_complete` | CPU state oracle and two ignored Metal tests in `gpu-synthetic.yml` | [Real-model TTFT](serve-prefix-ssd.md) is measured separately |
| 8 / STT-1 | `long_fixture_covers_every_sample`, `quality_whisper_long_audio_keeps_every_chunk` | CPU construction; transcription ignored, local nightly | Embedded voice repeated, not a corpus |
| 8 / STT-2 | `quality_whisper_five_seconds_silence_is_empty` | Whisper + Metal, ignored | May reveal a hallucination to fix |
| 9 / STT-4, TTS-1/2 | `tools/e2e/matrix.py`: `wav`, `wav_long`, `voice_custom`, JSON/text transcriptions | Local server and weights | CustomVoice depends on the TTS fixes |
| 10 / EMB-1/2 | `golden_synthetic_embedder_cpu` | CPU, not ignored | Synthetic BERT, not E5 semantic quality |
| 10 / EMB-3 | `embeddings_http_cpu_matches_synthetic_golden` | HTTP over Unix socket, CPU, not ignored with devtools | No Unix socket transport on Windows |
| 11 / WIRE-1/2/3, LLM-3 | `wav_decode`, `multipart`, `sse_parse`, `chat_template` | Nightly CI, 300 s per target | Local check ≠ fuzz campaign run |
| 12 / LLM-1/2, TTS-1 | `.cargo/mutants.toml`, workflow `mutants.yml` | CPU, weekly | Survivors to review, no assumed rate |
| 13 / RUN-3 | `tests/sampling_properties.rs`, `proptest-regressions/` | CPU, CI | No invented failure history |
| 14 / RUN-2 | `tools/nightly-real.sh` | Local, release, under gpulock | Requires models already present |
| 15 / all | `CONTRACTS.md`, this document | Review | A required contract may remain unvalidated on real models |

## Ordinary gates

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo build --locked
cargo test --locked --all-features
cargo test --locked --no-default-features --features devtools
python3 -I -B tools/e2e/test_audio_quality.py
python3 -I -B tools/e2e/test_contracts.py
bash -n tools/nightly-real.sh
shellcheck tools/nightly-real.sh
```

On macOS, prefix builds with `taskpolicy -b`. `--all-features` also compiles
Metal: the strict CPU recipe uses `--no-default-features` or runs the
all-features binaries in an environment without a Metal device.
Ignored tests stay excluded from these gates. The synthetic tests are among the
integrations run by the existing all-features gate.

The mini-embedder is built at runtime with the already-locked dependencies
(safetensors and tempfile). It uses no weights and no captured golden.

## Iterate on the first N decoder layers

With `devtools` (enabled by default), set `SARAGOSSA_DEV_LAYER_LIMIT` for one
command. Use a decimal integer `1 <= N < native depth`. Unset it for a full
run. `run`, `decide`, `qwen4-greedy`, `kl-eval` and decoder goldens honour the
limit. For `paired`, the limit applies when generating the input reports with
`kl-eval`. The comparison itself reads saved JSON. Each limited load reports
the selected and native depth on stderr. `serve`, `convert` (including
`--verify`) and builds without `devtools` ignore the variable.

The loader checks the full checkpoint before loading the prefix for CPU or
Metal. Qwen dense/MoE and Gemma keep their final norm and output head.
Flint, Llama and Mistral reject the limit with a configuration error.
Flash-Next also keeps the final HC mixer and any requested MTP head. N counts
trunk layers only and must include DeltaNet, QSA and the original PLE layer.
The standard DFlash2 taps require at least 37 layers.

For the 40-layer Flash-Next model, four layers cover one complete block.
With a local release build, check the reported depth and compare fixed inputs.

```sh
model=models/Qwen4-35B-A3B-oQ4e-mtp
SARAGOSSA_DEV_LAYER_LIMIT=4 target/release/saragossa qwen4-greedy "$model" --check
SARAGOSSA_DEV_LAYER_LIMIT=4 target/release/saragossa qwen4-greedy "$model" \
  --input-ids 1,2,3,4 --max-tokens 4 --backend cpu
SARAGOSSA_DEV_LAYER_LIMIT=4 target/release/saragossa qwen4-greedy "$model" \
  --input-ids 1,2,3,4 --max-tokens 4 --backend metal --profile exact --timings
```

Add `--mtp-depth 1` to the Metal command to exercise the sidecar. Compare
per-layer timings at matching shapes, routes and context lengths. For fixed
tokens the retained CPU residuals should match the native prefix bit for bit.
Use tolerances against the f32 CPU oracle and bit identity between equivalent
exact Metal paths. Recheck quality, KL, draft acceptance, end-to-end latency
and tokens/s at full depth.

## Real audio matrix

The duration floor is `max(1, words / 5)` seconds, including for the long
sentence. Transcriptions require similarity ≥ 0.8 and WER ≤ 0.20. Words are
normalized to Unicode NFC, lowercased, with punctuation split off.
A higher CLI similarity threshold is respected; a lower one does not relax the
minimum of 0.8. An empty reference is an error.

For `voice_custom`, provide `E2E_CUSTOM_VOICE` and a local CustomVoice snapshot
via `E2E_QWEN3_TTS_MODEL`. This case checks the request and the audio output; it
does not certify the perceptual identity of the voice. Points 1–6 remain
required for effective support and full TTS quality.

## Fuzzing

`fuzz/` is a standalone crate outside the workspace, like grob's. Only this
crate depends on `libfuzzer-sys = 0.4.13`. Its targets call the public
`wire_audio`, `sse` and `chat_template`. The shared parsers preserve the
conversion of errors to HTTP 400 in the server.

The `fuzz.yml` workflow installs `cargo-fuzz 0.13.1` and
`nightly-2026-09-02` in CI only, then runs each target for five minutes. Actions
are pinned by SHA. Locally, with no installation:

```sh
rustup toolchain list
taskpolicy -b rustup run nightly cargo check --offline --locked --manifest-path fuzz/Cargo.toml
```

The separate crate's lockfile is versioned. A crash must be minimized and then
reproduced by a deterministic test before fixing; generated corpora and
large outputs stay out of Git.

## Mutations and properties

The weekly job uses `cargo-mutants 24.11.2` on the three TTS modules
`sampling`, `helpers`, `synth`, as well as `serve/audio.rs` and `sampling.rs`.
It builds without Metal, with devtools to include the server tests.
No survivor is excluded automatically.

Local command limited to the two allowed files:

```sh
TMPDIR=/private/tmp taskpolicy -b cargo mutants \
  --no-default-features --features devtools \
  -f src/sampling.rs -f src/serve/audio.rs \
  -C --offline -C --locked -- --lib --bins -- sampling:: serve::audio::
```

Putting temporaries outside the checkout avoids a recursive copy of it.
Keep `caught`, `missed`, `timeout`, `unviable`, the command and the revision.
Assertions added after a campaign are not a second-campaign result: distinguish
their normal test from the verification of a replayed mutant.

The seeds are explained in
[proptest-regressions](../proptest-regressions/README.md). Replay the minimized
failures before increasing the number of random draws.

## Real nightly and lock

Configure a lock path shared by GPU consumers and the local snapshot paths.
Do not start an implicit download:

```sh
export GPU_LOCK="${TMPDIR:-/tmp}/saragossa-gpu.lock"
export NIGHTLY_LOG_DIR="target/nightly-real"
bash tools/nightly-real.sh
```

`GPU_LOCK_TOOL`, `GPU_LOCK_OWNER` and `GPU_LOCK_PRIO` are configurable.
The script sets `SARAGOSSA_REQUIRE_REAL_MODELS=1`, `SARAGOSSA_REQUIRE_METAL=1`,
`HF_HUB_OFFLINE=1` and `CARGO_NET_OFFLINE=true`. It runs in release the ignored
tests whose name contains `live_`, `golden_`, `quality_` or `external_`, with
a single test thread. These filters are a union; each test is run only
once. The log keeps the output and the exit code, including on failure.

To check only the lock and the refusal of a missing model, select
a single ignored test `external_whisper_small_matches_transformers` with a
nonexistent model path. An exit code of 101 is expected and proves no real
inference. Do not mistake this probe for a full nightly.

## Exit criteria

- Format, clippy, build and relevant test gates passed; preexisting failures
  kept separate from regressions introduced.
- No weights downloaded, no golden regenerated, no tolerance widened.
- Fuzz: local build of the four targets, then CI campaigns to pass.
- Mutants: report kept, significant survivors tied to assertions,
  unknowns and equivalences explicitly flagged.
- Real recipes: assets identified, lock held, zero precondition skips,
  text/duration/silence measured and thresholds met before declaring user
  quality validated.
- Eight separate commits, no automatic publication.
