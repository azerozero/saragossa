# Qwen vision: stage 0 result

Contract: [vision-spec.md](vision-spec.md). Base: `bdc2dadc3cbc`.
Vision remains explicitly unavailable in the engine; text stays usable with
`VISION=0`.

Under `VISION=0` (default), a vision tower that is not inventoried, is
quantized or is incompatible is ignored, with a single stderr warning per
process. Safetensors file validation stays active. Under `VISION=1`, loading
is still refused until the vision path is implemented.

| Inventory | Identified / expected | Conv3D layout |
|---|---:|---|
| Qwen3.8-27B-BF16 | 333 / 333 | OITHW |
| Qwen3.6-35B-A3B-4bit | 333 / 333 | OTHWI → OITHW |
| THX-02 | 297 / 297 | OITHW |
| d3-flash | 333 / 333 | OITHW |

The 1 296 vision tensors are BF16. The
[manifest](../tests/fixtures/vision/manifest.json) holds their SHA256 hashes,
shapes and offsets, plus the processors, configurations and versions. The
weight files were only read; no checkpoint code was executed.

Three synthetic images without resize produce 12 f32 embeddings, the exact
Python interpolation tables and six M-RoPE prefixes per model, three of them
multi-image, with 16 forced steps. Signed deltas: −56 to −120. The 21 binary
payloads kept were verified byte for byte in the Git index.
The patches are recomputed from the RGB data with a check of their SHA256; the
six interpolation tables are shared across the four checkpoints.
This deduplication removes 5 131 008 bytes without changing the other goldens.

| Check | Result |
|---|---|
| Python, images/patches/embeddings/tables/positions | 5 tests passed, exit code 0 |
| New Rust tests in release | 9 tests passed, exit code 0 |
| `cargo fmt --all -- --check` | exit code 0 |
| `cargo clippy --all-targets --all-features -- -D warnings` | exit code 0 |
| `cargo build` | exit code 0 |
| `cargo test --release --all-features` | 1 282 passed, 261 ignored, no failures, exit code 0 |
| Real Qwen3.8 and Qwen3.6 contracts, `--check --backend cpu` | `VISION=0`: exit code 0; `VISION=1`: explicit refusal, exit code 2 |
| Gitleaks, fixture index and commit | no secret detected; public tokenizer SHA256 hashes excluded by an exact rule |

Builds under `taskpolicy -b`, Cargo offline; Python CPU captures with
`-I -B`, no installation and no download. Metal tests use the cooperative
lock, owner `vision`, priority 5.

Limits: torchvision is absent, so no resize gate was run. The logits and their
single BF16 calibration remain for stage 3. The Transformers 5.8.1 wheel
contains no Git SHA; SHA256 hashes of the installed sources are versioned.
The p50/p95 measurements and the Metal vision qualification belong to later
stages. Stage 3 can start with these embeddings without waiting for stage 2.
