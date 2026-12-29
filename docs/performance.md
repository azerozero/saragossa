# Performance

## Decode throughput

On 21 November 2026 we measured decode tokens per second on an M5 Max
with 128 GiB of unified memory, on AC power. Each request generated 256
tokens with greedy decoding. Each cell gives the median of 3 repetitions
for the engine's fastest mode (in parentheses) at that target prompt length.
The targets were 512, 4096 and 16384 tokens. The longest actual prompt had
16383 tokens. The 27B rows use Qwen3.8 and the 35B-A3B rows use Qwen3.6.

The [`campagne-2026-11/21-final`](../bench/competitors/data/campagne-2026-11/21-final)
directory contains `summary.json`, `freeze.json` and the full journal. See the
[campaign README](../bench/competitors/data/campagne-2026-11/README.md).

To rerun the harness on your own machine, see
[`bench/competitors/README.md`](../bench/competitors/README.md#autonomous-campaign-one-command-one-night).
It needs the competing engines, converted checkpoints and drafters installed
first. A run uses the current sources and local configuration. Record both
when comparing with `21-final`.

```bash
cp bench/competitors/local.env.example bench/competitors/local.env  # then edit the paths
python3 -I -B bench/competitors/campaign.py run runs/mine --dry-run  # path and version checks, no measurement
python3 -I -B bench/competitors/campaign.py run runs/mine            # measurement, resumable from the same directory
```

### 27B, 4-bit

| engine | 512 | 4096 | 16384 |
|---|---|---|---|
| saragossa | 55.0 (MTP) | 50.4 (DFLASH) | 45.1 (MTP) |
| mlx-vlm 0.8.0 | 54.7 (MTP) | 55.8 (MTP) | 46.4 (MTP) |
| mlx_lm (AR only) | 30.3 (AR) | 29.7 (AR) | 28.2 (AR) |
| llama.cpp (GGUF Q4_K_M) | 41.8 (DFLASH) | 43.8 (DFLASH) | 39.9 (DFLASH) |

A later 27B 4-bit rerun in interleaved order (`28-27b4`, Nov 28-29) confirms
the tie at 512 and the gap at 4096 and 16384; its medians are in the
[campaign README](../bench/competitors/data/campagne-2026-11/README.md).

### 27B, BF16

| engine | 512 | 4096 | 16384 |
|---|---|---|---|
| saragossa | 24.7 (DFLASH) | 24.7 (DFLASH) | 23.4 (DFLASH) |
| mlx-vlm 0.8.0 | 20.6 (DFLASH) | 21.1 (DFLASH) | 18.8 (MTP) |
| mlx_lm (AR only) | 9.0 (AR) | 8.9 (AR) | 8.9 (AR) |
| llama.cpp (GGUF BF16) | 20.0 (DFLASH) | 23.2 (DFLASH) | 19.1 (DFLASH) |

### 35B-A3B, 4-bit

| engine | 512 | 4096 | 16384 |
|---|---|---|---|
| saragossa | 169.7 (MTP) | 162.4 (MTP) | 138.0 (MTP) |
| mlx-vlm 0.8.0 | 153.9 (MTP) | 138.9 (MTP) | 120.6 (MTP) |
| mlx_lm (AR only) | 117.4 (AR) | 115.2 (AR) | 105.8 (AR) |
| llama.cpp (GGUF Q4_K_M) | n/a | n/a | n/a |

### Interpreting the measurements

- Each cell has 3 samples and no statistical test. The
  [harness](../bench/competitors/campaign.py) counts only stream events with
  non-empty content or reasoning. Divide `completion_tokens - 1` by the seconds
  between the first and last such events to obtain the client-side decode rate.
- llama.cpp runs GGUF weights (Q4_K_M for the 4-bit row, a BF16 GGUF for the
  BF16 row). The other engines load MLX weights. This run has no
  llama.cpp measurement for the 35B-A3B.
- Each request carries its own nonce. The campaign measures speed.
  [Separate tests](perf/greedy-identity.md) compare speculative decoding with
  autoregressive (AR) decoding and document differences at near ties.
- Results depend on the hardware, weights and prompts used in the campaign.

On 6 July 2026, earlier measurements on an M5 Max gave a real-time factor
of 0.107 for Whisper turbo transcription and 0.747 for Qwen3-TTS end to end.
Streaming time to first audio was ~1.2 s.

## Quantization formats

MLX micro-scaled `mxfp4`, `nvfp4` and `mxfp8` weights are supported for
rank-2 projections and embeddings, with compact QMV and NAX prefill kernels.
See [micro-scale formats and validation](quantization/micro-scales.md)
for layouts, hardware requirements and current limitations.

saragossa loads **MLX affine** integer weights `u2`/`u3`/`u4`/`u5`/`u6`/`u8`
and **fp8** (`e4m3`). The table covers group size 64 on a **27B dense**
model (M5 Max, greedy decode at T=0). Footprint measures resident weights.
The quality column reports `KL(bf16‖quant)` averaged over 5 prompts.

| quant | bpw | weight footprint | AR decode³ | quality vs bf16 |
|-------|-----|------------------|--------|-----------------|
| `u8` | ~8.5 | ~29 GB | — | near-lossless |
| `u6` | ~6.5 | ~22 GB | — | near-lossless, **quality sweet-spot** |
| `u4` | ~4.5 | 18 GB¹ | 27 tok/s | good |
| `u3` mixed 3/4² | 3.85 | 12 GB | 35 tok/s | ≈ 4-bit (KL 0.07) |
| `u3` uniform | ~3.5 | 11 GB | 37 tok/s | degraded (KL 0.30) |
| `u2` mixed 2/3² | 2.9 | 9 GB | — | too degraded (KL 0.58) |

¹ The v0.3 loader stores weights once in the shared Metal buffer. The
27B `u4` dense model has a total footprint of ~22 GB and fits a **24 GB**
Mac. For the 35B-A3B MoE, the footprint fell from 40.5 to 19.4 GB.

² Mixed quantization gives the most sensitive layers one extra bit.

³ These earlier single-run AR figures show relative costs. See
[decode throughput](#decode-throughput) for the 27B 4-bit campaign.

The 27B fp8 model uses 29 GB, leaving little or no room on a 24–32 GB Mac.
The `u6` format (~22 GB) fits a 32 GB Mac; `u8` saves no memory over fp8.

## Speculative decode (MTP, DFlash)

In greedy mode (temperature 0), the target model verifies proposed tokens.
Two kernels can change the last bits compared with a single AR step.

- With exact qmv-T enabled for small batches (the default), skinny u4
  matmul starts at **7 rows**. Batches of 5 or 6 rows use qmv-T.
  Without that path the threshold is 5 rows.
- The attention prefix can differ from 16k tokens of context with a bf16
  KV cache.

A small difference can flip a near tie between the top two logits.
Before the fixes this happened in 1 request out of 66 on a 32k prompt.
`SARAGOSSA_RUST_VERIFY_STRICT=1` keeps the attention prefix on the exact
path, selects exact matmuls for 3 to 16 rows and defaults the DFlash tree
to 3 nodes. Verified states then matched AR bit for bit on the
[test corpus](perf/greedy-identity.md). On the 27B model with DFlash the
decode throughput changes versus the default were -4 % at 4k and -12 % at 32k.

### Qwen3.6-35B-A3B

To enable the official Qwen MTP head, set `SARAGOSSA_RUST_MTP_SIDECAR`
to its `mtp.safetensors` in a subdirectory such as `<model>/mtp-official/`.
The mlx-community weights omit the head. Only greedy requests use it.
Sampled requests stay on AR.

The engine quantizes the head directly into shared Metal buffers. The peak
physical footprint increased by +0.95 GB in the CLI (+1.33 GB on a 424-token
prompt) and +0.96 GB in `serve` after a 5,078-token request. See
[the MTP measurements](perf/mtp-pairwise.md).

### Drafter selection

On the generic MTP path, `serve` and `run` can [discover a DFlash drafter](dflash-auto.md)
and [route greedy requests](perf/spec-route.md) by prompt class. On Qwen4
Flash-Next, [configure DFlash explicitly](design/configuration.md#speculative-decoding).

## Local diagnostics

Use the [shared operations matrix](perf/ops-layer.md) to check which
plan a switch selects and which kernel handles a declined shape.

Use a local model directory for a Metal benchmark or a single generation.

```sh
saragossa doctor --model-root models --format json
saragossa bench --model-dir models/Qwen3.6-35B-A3B-oQ8 --backend metal --pp-tokens 512 --decode-tokens 128
saragossa --model-dir models/Qwen3.6-35B-A3B-oQ8 --backend metal \
  --prompt "Hello" --max-tokens 64 --temperature 0 --metrics
```

See the [performance reports](perf/) for individual kernels and the
[archive](perf/archive/README.md) for completed experiments.
