# `saragossa convert` recipes: imatrix, GPTQ, mixed — Qwen3.8-27B (Nov. 22-26, 2026)

Verdict: **the default stays (a), `convert` u4 by least squares.** `--imatrix`
(b) gives the best selection KL at equal budget, but loses 3 to 6% of decode
throughput in MTP and in DFlash. It therefore stays an option.

## Pre-registered criterion

The criterion was written in the campaign log on Nov. 22, before any
measurement. It is quoted verbatim:

> **Default criterion**: among the variants with language bpw ≤ 4.6, the best mean selection KL,
> provided decode throughput ≥ 0.97 × (a) in each of the AR/MTP/DFlash modes at 1k and
> 16k. If its paired gap to (a) has a 95% CI that includes 0, (a) stays the default (no
> corpus required). (d) and (e) are out of budget: reference points only.

## Variants and protocol

| Variant | Recipe |
|---|---|
| (a) | `saragossa convert` u4 gs64, least squares (current default) |
| (b) | (a) + `--imatrix` (least squares weighted by E[x²]) |
| (c) | GPTQ u4 gs64 (`tools/quant/gptq.py`, uniform u4 template) |
| (d) | mixed ≈ 4.82 bpw, imatrix: u5 `linear_attn` except `in_proj_qkv`, u5 `self_attn`, u5 embedding, u6 `lm_head` (`--bits-for`) |
| (e) | u8 |

- Imatrix: `tools/quant/imatrix.py --samples 128 --length 512 --chat` on a
  publishable corpus (`tools/quant/calib_corpus.py`: no_robots train + aya_dataset train,
  937,375 tokens, SHA-256 `c5f353a5…`). Imatrix produced: 497 vectors, SHA-256 `94b402ad…`.
- Disjointness (`tools/quant/calib_disjoint.py`): checked before any KL against the 48 reserved prompts.
  Result: 0 exact SHA, no shared 64-token prefix or n-gram, 0 matching content after normalization.
- Quality: `chat_kl.py eval --json` on the 24 selection prompts
  (`tools/quant/sets/selection.json`), 4,608 positions. `paired.py` compares each variant to (a):
  95% CI by bootstrap, 10,000 draws, seed 0.
- Budget: `audit_bytes.py`, bytes of `language_model.*`, `model.language_model.*` and `lm_head.*`
  / 26,895,998,464 parameters.
- Throughput: `bench/ab.py`, ABBA order, 4 blocks, 8 passes per side. 256 greedy tokens, requested prompts of
  1,024 and 16,384 tokens (1,036 and 16,396 effective tokens), prefix caches off. Passes rejected by the harness
  (thermal throttling, failure) were rerun. Versions kept: `ab-d-ar-16384-r2`,
  `ab-d-mtp-16384-r3`, `ab-d-dflash-16384-r5`, the others from the first pass.

## Quality

| Variant | language bpw | mean KL | top-1 | gap vs (a) | 95% CI |
|---|---|---|---|---|---|
| (a) convert u4 | 4.501 | 0.0323 | 0.937 | — | — |
| (b) + imatrix | 4.501 | 0.0220 | 0.947 | −0.0104 | [−0.0125 ; −0.0084] |
| (c) GPTQ | 4.501 | 0.0248 | 0.943 | −0.0075 | [−0.0097 ; −0.0053] |
| (d) mixed (reference) | 4.818 | 0.0165 | 0.955 | −0.0158 | [−0.0183 ; −0.0135] |
| (e) u8 (reference) | 8.501 | 0.0007 | 0.991 | −0.0317 | [−0.0356 ; −0.0280] |

(a), (b) and (c) fit within the 4.6 bpw budget. (b) has the best KL and its CI excludes 0.
(a) therefore does not stay the default automatically: the throughput condition decides.

## Decode throughput (ratio variant / (a), harness 95% CI)

| Mode | Context | (a) tok/s | (b) tok/s | ratio (b) | CI (b) | ≥ 0.97 | (d) tok/s | ratio (d) |
|---|---|---|---|---|---|---|---|---|
| AR | 1k | 32.85 | 32.89 | 1.0006 | [0.997 ; 1.004] | yes | 30.84 | 0.937 |
| AR | 16k | 30.41 | 30.41 | 0.9961 | [0.982 ; 1.010] | yes | 28.65 | 0.939 |
| MTP | 1k | 57.01 | 53.33 | 0.9433 | [0.931 ; 0.956] | **no** | 47.53 | 0.865 |
| MTP | 16k | 50.70 | 48.58 | 0.9627 | [0.938 ; 0.989] | **no** | 39.98 | 0.840 |
| DFlash | 1k | 56.64 | 53.22 | 0.9376 | [0.934 ; 0.941] | **no** | 48.22 | 0.861 |
| DFlash | 16k | 50.73 | 48.64 | 0.9664 | [0.927 ; 1.008] | **no** | 39.82 | 0.835 |

Throughputs are per-side medians. The (a) column comes from the (b) versus (a) passes. The (d)
versus (a) passes measure (a) within 6% of these values, and the (d) ratio comes from the ratio
of its own pass. The criterion applies to the measured ratio. In MTP 1k and DFlash 1k, the whole CI
is below 0.97: the verdict does not depend on this reading. The prefill of (b) is indistinguishable from (a)
(0.97 to 1.01). That of (d) loses 10 to 12%.

## Verdict

- (b) passes in AR, but fails in MTP (0.943 / 0.963) and in DFlash (0.938 / 0.966). The criterion
  is not met: **(a) stays the default**. `--imatrix` stays an option.
- (c) has no throughput measurement. The Nov. 23 log applies the criterion in two steps:
  best KL first, then the throughput condition for that candidate only. In that reading, (c)
  is not a candidate. If we read "best KL among the variants that pass throughput", (c)
  becomes a candidate again after (b) fails, and its throughput remains to be measured: nothing disqualifies it.
- (d), which is only a reference point, keeps 0.84 to 0.94 times the decode throughput of (a) depending on the mode
  (loss of 6 to 16%).
- Protocol deviation: the blind validation (`tools/quant/sets/validation.json`) was not
  opened. The log planned to open it for the retained variant, with no exception if that variant is
  (a). This deviation does not change the failure of (b) at the throughput threshold.

## Recommended recipe

- By default, when speculative throughput (MTP, DFlash) matters: `saragossa convert` with no option.
- When quality matters more than speculative speed: `saragossa convert --imatrix FILE`, with
  an imatrix from `tools/quant/imatrix.py` computed on a corpus disjoint from the evaluation
  prompts. Gain measured at equal budget, with no AR throughput difference detected: Qwen3.8-27B 0.0323 → 0.0220 in KL.
  Mistral-7B v0.3 u4: 0.188 → 0.126 (`kl_mlx.py` outside the repo, ablation in
  [`tools/quant/README.md`](../../tools/quant/README.md)).
- `--bits-for pattern=N,…` is for mixed recipes. Recipe (d) as measured here is outside the
  4.6 bpw budget and costs throughput. Other width choices were not measured.

## Limits

- The MTP/DFlash loss of (b) probably comes from draft acceptance, lower with different target
  weights, since no AR throughput difference is detected. **Not verified**: acceptance was not
  extracted from the passes.
- (c) GPTQ was not measured for throughput.
- A single target model for the criterion (Qwen3.8-27B), one prompt per context in the throughput
  harness, 256 greedy tokens.
- The raw data (`ab-*.report.json` reports, per-prompt KL) stayed outside the repo, under
  `~/workspace/ai_model-quant/convert-recettes/`.
