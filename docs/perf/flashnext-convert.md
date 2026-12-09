# Qwen3.8-Flash-Next: FP8 to MLX affine "q4e8" conversion

Step 0 of the `qwen4_exp` port. It produces output in MLX format, but the
loader does not load it yet: it rejects `output_gate_type=sigmoid`, and the
hyper-connection, QSA and PLE are not ported. This step validates the
tensors, not inference.

## Command

```bash
saragossa convert-qwen4exp \
  --src  ai_model/Qwen3.8-Flash-Next-FP8 \
  --dst  ai_model/Qwen3.8-Flash-Next-MLX-q4e8 \
  --source-revision 236dfdf285828023ca3bcd3f37366c58a3469b13 \
  --source-repo Qwen/Qwen3.8-Flash-Next-FP8 \
  --converter-commit "$(git rev-parse HEAD)"
```

The source and destination must be two distinct folders, including through a
symbolic link.

Options:

- `--plan` produces the inventory and the plan without writing anything;
- `--only <unit,...>` processes only the listed units (pilot, no
  finalization);
- `--verify` forces a full sha256 check of the shards already completed.

**Resume.**

- A completed shard is skipped based on its size. Finalization rehashes all
  files; a diverging shard is removed from the journal, and the command fails
  so that a rerun rewrites it.
- The n-gram segments are always rehashed, even without `--verify`. A missing,
  truncated or altered file causes the affected segments to be copied again.
- Resume is refused if the source revision, the index, the config, the rules
  version or the numeric parameters change.
- The binary sha and the converter commit are recorded in the manifest, but
  do not block resume.

## Output format

| tensors | format |
|---|---|
| routed experts, trunk and MTP (75 264 FP8 matrices) | u4 gs64, `switch_mlp.{gate,up,down}_proj` stacked `[512, rows, packed]` |
| dense matrices (525) | u8 gs64 |
| `lm_head` | u6 gs64, bit stream: `.weight U32 [248320,480]`, scales and biases `[248320,40]` |
| routers, gates, `block_inject`, `in_proj_a/b`, norms, conv, `A_log`, `dt_bias` (570) | byte copy |
| n-gram hash I64 buffers (3) | I64, byte copy |
| `ngram_embedding.weight_scale` (1) | BF16 scalar, byte copy, carried over into `ngram/meta.json` |
| n-gram table (128 shards) | `ngram/ngram_e4m3.bin`, `[320 001 536, 160]` compact E4M3FN |
| vision (333) | excluded |

FP8 expert decoding follows `w = e4m3 × weight_scale_inv`, with one bf16 scale
per 128×128 block.

The codes are `round((w − b) / s)`, computed in f64 against the scale `s` and
the bias `b` already rounded to bf16:

- the bias is rounded toward −∞ and the scale toward +∞, so that no code is
  clipped;
- the group range is computed in f64;
- a group whose reconstruction would fall outside f32 is an error.

The norms are copied byte for byte, but two reading conventions coexist (see
the manifest):

- `Qwen4ExpTextRMSNorm` reads a `1 + w` gain: `hc_norm`, `q/k_norm`, the
  indexer and PLE norms, `mtp.pre_fc_norm_*`;
- `linear_attn.norm` (`Qwen4ExpTextRMSNormGated`) reads a direct `w` gain.

The PLE layer is read from `ple_layer_ids`.

The n-gram table is read with `w = f32(e4m3) × weight_scale`, a single
per-tensor scale equal to `0x3951`, that is ≈ 1.99e-4. The hashing parameters
(seed 1234, multipliers, head primes, offsets) are recomputed and compared to
the checkpoint buffers.

## Measured conversion

Measurements made on an M5 Max 128 GiB, on 5 Nov 2026, with the
`qwen4_exp-q4e8-v2` rules.

- **Total time**: 720 s, including the final re-read and the sha256 of each
  file. A full resume without `--verify` skips the 146 units in 380 s: it
  rehashes the 128 n-gram segments and all files at finalization, and finds
  identical shas.
- **Peak memory**: 515 MB, measured by `/usr/bin/time -l` (`peak memory
  footprint`). Internal sampling, done with live blocks, gives the same
  value. Reads are bounded, with no mmap of the source.
- **Size**: 125.83 GB, or 117 GiB on disk.

| category | bytes |
|---|---|
| u4 experts (trunk) | 67 947 724 800 |
| u4 experts (MTP) | 1 415 577 600 |
| u8 dense (trunk) | 4 498 227 200 |
| u8 dense (MTP) | 94 699 520 |
| u6 lm_head | 516 505 600 |
| copies | 159 626 778 |
| E4M3 n-gram table | 51 200 245 760 |

Relative error `‖W−dq(q(W))‖/‖W‖` of the tensors, computed with the
serialized bf16 parameters:

| tensors | relative error |
|---|---|
| u4 experts, per stack of 512 | 0.0903 to 0.0973; worst expert 0.1308 (`layers.5…gate_proj`) |
| u8 dense | 0.0053 to 0.0087 |
| u6 lm_head | 0.0223 |

## Quality against the FP8 reference

**Version measured.** This measurement covers the `q4e8-v1` output, where the
codes were rounded by multiplying with the inverse of the scale. v2 rounds by
division: a few codes change in each matrix, but the scales and biases stay
identical. A measurable quality difference is not expected, and the
measurement was not redone.

**Setup.** The reference is the dequantized FP8 checkpoint. The pass runs
layer by layer, in f32 on CPU, with the transformers 5.20.2 modules of
`qwen4_exp` using `sdpa` attention.

- The MoE is recomputed expert by expert, with the routing specific to each
  pipeline.
- The n-gram table is identical in both pipelines.

**Prior validation.** The split path is compared to the official layers 0 to
3, at lengths 64, 2047, 2048, 2049 and 2052. The measured relative gap is at
most 2.5e-8.

**Corpus.** 8 × 512 tokens (code ×3, French ×2, English ×2, tool calls),
plus 6 000 tokens of long context. The first 16 positions of each sequence
are excluded. Total: 9 943 positions evaluated.

| measure | value | provisional gate |
|---|---|---|
| mean KL(Ref‖Q) | 0.0446 | ≤ 0.05 |
| median KL (blocks of 64) | 0.0366 | |
| ΔNLL (nat/token) | +0.0135, CI95 [+0.0056 ; +0.0212] | ≤ 0.015 |
| identical top-1 | 91.7 % | |

On the short sequences alone, the KL is 0.0486 and the ΔNLL +0.0152.

Results by domain:

| domain | KL | ΔNLL | top-1 |
|---|---|---|---|
| code (×3) | 0.023 / 0.023 / 0.050 | +0.002 / −0.011 / +0.007 | 93.5 / 96.2 / 93.9 % |
| French (×2) | 0.038 / 0.047 | +0.028 / +0.037 | 91.9 / 86.7 % |
| English (×2) | 0.136 / 0.067 | +0.079 / −0.019 | 90.3 / 92.3 % |
| tools | 0.006 | −0.001 | 98.2 % |
| 6k long context | 0.042 | +0.012 | 90.9 % |

**Local ablation** (Q weights on the reference input):

- layer output error: median 2.2 %, maximum 4.3 %;
- attention or DeltaNet branch: 0.7 % to 1.3 %;
- identical top-10 routing: median 98.0 %, minimum 94.7 %.

**Reading.** Both means pass the provisional gates, narrowly. The ΔNLL CI
overlaps the threshold, and the short sequences alone slightly exceed it. The
degradation is of the same order as pipenetwork's mixed 4/8 (+0.0128 on
wikitext-2).

The loss is concentrated on prose, in particular an English text at KL 0.136.
Code and tool calls are almost intact.

Leads, to test one variable at a time: imatrix-style calibration or WLS refit
of the experts, and lm_head in u8.

## Behavior change in the FP8 loaders

The shared E4M3 decoder (`safetensor.rs`) now rejects the bytes `0x7f` and
`0xff`. These are the only NaNs of E4M3FN; they used to be decoded as ±480.
Non-finite FP8 scales are also rejected.

An FP8 checkpoint that contains these values, previously loaded silently with
wrong weights, now fails at load time with an explicit error.

The shape of the block scales is checked by a single core
(`check_fp8_block_scale_shape`), for the loader as well as for the converter.
A scalar scale is still accepted in the loader.
