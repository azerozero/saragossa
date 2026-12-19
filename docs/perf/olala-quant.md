# Olala affine u4/u8 quantization (9 Dec. 2026)

Verdict: **opt-in, the default stays bf16.** u8 cuts Metal memory by 39 % at the same
decode speed and stays close to bf16 (KL 0.0034). u4 is the fastest and smallest,
but its KL of 0.119 is far above the Qwen u4 reference (0.032) and it leaves the
fork greedy on almost every prompt. No default criterion was pre-registered for a
weight format, so the default does not change.

## What ships

- `SARAGOSSA_OLALA_QUANT=4|8` quantizes a bf16 checkpoint at load time: affine
  gs64, MLX layout, with the default `devtools` feature the same codes as
  `saragossa convert` (`quantize_as_convert`: least squares, with proxy importance per row block on
  dense matrices). Quantized: every BF16 matrix and expert stack whose rows hold a
  multiple of 64 columns. Unchanged: embedding and `lm_head` (bf16, required by
  the session), F32 tensors (router, biases, MIMO, scalars) and norms.
- `saragossa convert <hf> <out> --bits 4|8 --keep-bf16 model.embedding.weight,lm_head.weight`
  writes an Olala checkpoint that the loader reads directly. Expert stacks keep
  their name and layout. A converted checkpoint must use a single width, and both
  expert stacks of a layer, like the members of a fused projection, are
  quantized together. Without `devtools`, load-time quantization falls back to
  bf16 min-max.
- Dense matmuls use the Qwen affine kernels. The routed experts use four new
  kernels (`src/decode_resident/olala/quant.rs`) that mirror the exact-order kernels
  of the E baseline (decode in, decode out parts, grouped prefill in and out).
  Packed u4/u8 sessions keep `weights,reorg` by default. They require
  `reorg` with `experts` and `reductions` off. See the [bf16 decision](olala-v4.md).

## Oracles

The tolerances below were registered before any comparison (`quant_tests.rs`).
Test output, run at `fbfe077` before the rebase on `main` (later commits only touch loader validation, the flag parsing and docs): [oracles.txt](data/olala-quant/oracles.txt).

| Check | Tolerance | Result |
|---|---|---|
| Synthetic: each affine expert kernel against the f32 kernel on dequantized weights, u4 and u8 | bit-identical | identical (the first run caught FMA contraction, fixed in `fix(olala): contraction off…`) |
| Real weights: quantized default against exact kernels on the same dequantized weights, prefill of 600 tokens then 8 decode steps | KL < 5e-3 per call, mean < 1e-4, argmax identical outside near-ties | u4 mean 1.95e-6 (max 7.1e-6), u8 mean 1.34e-5 (max 7.9e-5) |
| Converted checkpoint against load-time quantization | identical codes, scales and biases | 373/373 tensors identical, u4 and u8 |

## Quality: 113-prompt corpus, forced fork greedy

The corpus is v3: 113 prompts and 14,434 forced tokens. Sessions run in lockstep:
the bf16 default is the reference, u4 and u8 are the candidates. Full
KL(bf16‖quant) is measured per token.

| | KL mean | p50 | p99 | max | top-1 = bf16 | fork greedy 32 / 128 |
|---|---|---|---|---|---|---|
| bf16 (reference) | — | — | — | — | — | 76 / 46 |
| u8 | 0.0034 | 3.2e-4 | 0.032 | 5.7 | 98.4 % | 64 / 24 |
| u4 | 0.119 | 0.031 | 1.24 | 16.9 | 88.5 % | 9 / 1 |

- u4 − u8, paired by prompt (bootstrap, 10,000 draws, seed 0): +0.116, 95 % CI
  [0.099, 0.136].
- By kind (token-weighted means):

  | Kind | Prompts | u4 KL | u8 KL | u4 top-1 | u8 top-1 |
  |---|---|---|---|---|---|
  | chat | 51 | 0.156 | 0.0053 | 86.2 % | 98.1 % |
  | raw | 62 | 0.089 | 0.0018 | 90.4 % | 98.7 % |

- The worst u4 prompts are `long_00_raw_4000` (0.86), `multi_fr_voyage` (0.39),
  `chat_it`, `chat_en_poem` and `multi_quiz`.
- Comparison points from Qwen3.8-27B (`convert-recettes.md`): u4 0.032 and u8
  0.0007, measured on another model and another selection. Olala, a 7B model with
  1B active parameters and 256 experts of 384×768, loses more than Qwen at both
  widths.

## Speed and memory

Engine session, 128 decode tokens, contexts of 512 and 4,096 tokens. Each
configuration ran 4 times in the order bf16, u4, u8, u8, u4, bf16, over two
blocks, with loadavg < 2 before each run. The table gives medians.

| | prefill 512 | decode 512 | prefill 4096 | decode 4096 | Metal allocated | estimate | max RSS |
|---|---|---|---|---|---|---|---|
| bf16 | 335 tok/s | 60.6 tok/s | 304 tok/s | 38.7 tok/s | 14.2 GiB | 16.9 GiB | 15.2 GiB |
| u4 | 405 (+21 %) | 65.9 (+9 %) | 342 (+13 %) | 40.7 (+5 %) | 5.8 GiB | 10.2 GiB | 9.7 GiB |
| u8 | 296 (−12 %) | 59.7 (−2 %) | 269 (−12 %) | 38.3 (−1 %) | 8.7 GiB | 16.1 GiB | 15.7 GiB |

All runs fell within 1.5 % of their configuration's median, except u4 prefill
4096 (323–346).

- On disk (`du`): u4 4.2 GiB, u8 7.2 GiB, bf16 13 GiB. Conversion: 26 s (u4)
  and 30 s (u8), peak footprint 153–155 MB ([convert.txt](data/olala-quant/convert.txt)).
- Max RSS comes from `time -l` over the whole run; when the peak occurs was not
  measured. Load-time quantization keeps the affine cache next to the Metal copies
  until the session is built, then drops it. It also reads tensors in f32 and still
  builds the dequantized fused projections. These copies are the likely reason u8
  peaks above bf16, but this is not established. The admission estimate counts
  compressed tensors twice.
- u8 prefill is 12 % slower than bf16. The cause is not profiled.

## Limits

- One model and one corpus. KL is measured against the bf16 default, not against
  the reference CPU.
- No imatrix, no GPTQ and no mixed recipe. A u4 with attention or dense layers in
  u8 is the next lever if u4 matters; mixed widths are refused for now.
- Embedding and `lm_head` stay bf16.
- Raw data: [per-prompt KL and summary](data/olala-quant/corpus.json),
  [throughput and memory runs](data/olala-quant/tps.txt).
