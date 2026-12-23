# 8-bit KV by default above a context threshold?

Question: should the resident full-attn KV switch to q8 (`SARAGOSSA_RUST_KV_QUANT=8`)
above a context threshold, to halve memory where the KV dominates? Today the
default is bf16 (PR #55: q8 is opt-in, decode +2 to +3 % at 115k/256k, −1 % at
32k, text changed at 32k, 256k RSS peak not reduced).

This paragraph and the criterion below are written and committed BEFORE any
measurement. The results come after, under "Results".

## Pre-registered criterion

Model: Qwen3.8-27B 4-bit, M5 Max. Reference: the same binary with bf16 KV
(bf16 arena forced, `SARAGOSSA_RUST_KV_QUANT=bf16`). Decision candidate: q8;
k8v4 is measured and reported, it cannot be the default.

The q8 default above a threshold N is adopted if ALL conditions hold at every
measured context ≥ N:

| # | Condition | Threshold |
|---|---|---|
| Q1 | Mean KL(bf16 ‖ q8), 2 prompts, 64 forced steps | ≤ 1e-3 |
| Q2 | KL p99 over the steps (aggregated over the 2 prompts) | ≤ 5e-3 |
| Q3 | Top-1 agreement with bf16 | ≥ 99 % |
| M1 | Size of the full-attn KV arena (analytic, read at load) | ≤ 0.60 × bf16 |
| M2 | Process `peak memory footprint` at 128k | at least −5 % against bf16 |
| V1 | Median ABBA decode tok/s, AR and MTP | ≥ 0.98 × bf16 |
| V2 | Median ABBA TTFT | ≤ 1.02 × bf16 |
| I1 | MTP output md5 = AR md5, q8 KV on both sides, 2 prompts | identical |

Choice of N: 32768 if everything passes at 32k (Q, V, I) and at 64k/128k;
otherwise 65536 if Q1-Q3 pass at 64k, V1/V2/I1 at 128k and M1/M2; otherwise no
default changes and only this report is published. KL cannot be measured at
128k: the `--kl-record` tool caps the prompt at 65 536 tokens. 128k is
therefore covered only by speed, memory and identity; the KL at 64k is taken as
the bound.

### Threshold rationale

- Q1 = 1e-3: the KL gate for kernel optimizations in the repo
  (`flashnext-resident.md`, [Flash-Next CPU reference](archive/flashnext-cpu-ref.md), `flashnext-qsa-sparse.md`).
  The "bf16 against f32" reference (`prefill-bf16.md`) is at ≤ 3e-5: q8 is a
  deliberate, larger loss, so we tolerate 30 times more, no further. For
  comparison, the KL of 4-bit weights against bf16 is 0.03 to 0.13: 1e-3
  stays far below the weight quantization noise.
- Q2 = 5e-3: 5 × Q1. The p99 tail is bounded (the Gemma 4 gate is expressed as
  a multiple of the bf16 noise on mean AND p99 KL, `gemma4-prefill.md`).
- Q3 = 99 %: `prefill-bf16.md` measures 99.8 % (511/512) for a KV dtype
  change. 99 % allows 1 diverging step in 100, no more.
- M1 = 0.60: q8 stores 1 byte per value plus a scale and bias per group of
  64: the expected ratio is ≈ 0.53; 0.60 absorbs the layers that fall back to bf16.
- M2 = −5 %: below this gain, the complexity of a length-dependent default is
  not justified; the peak also depends on prefill, not only on the KV.
- V1 = V2: 0.98 tolerates the machine's ABBA noise (2 %), without accepting a
  real regression.
- I1: repo rule, the greedy speculative output is bit-identical to AR.

### Protocol

- Prompts: deterministic concatenation of the repo sources (code `src/**/*.rs`
  and prose `docs/**/*.md`, sorted order, branch base commit) cut to the
  target token count, with the code-review instruction from
  `bench/competitors/prompts.py`. The Rust stdlib corpus of the campaigns is not
  installed on this machine; it is of the same nature (Rust code, prose).
- KL: `saragossa run --kl-record` (bf16, reference) then `--kl-compare` with
  q8 and k8v4, 64 steps, 32k and 64k, code prompt and prose prompt.
- Speed: ABBA (bf16, q8, q8, bf16), 3 pairs, `run --metrics`, 128 tokens,
  prefix caches off, medians. Each pass is kept only if
  `os.getloadavg()[0] < 2` and the Mac is on AC power; otherwise it is replayed.
- Memory: `/usr/bin/time -l` (`peak memory footprint`) on a 16-token decode at
  64k, 128k, 256k, for bf16, q8, k8v4.
- No tolerance is widened, no golden is regenerated.

## Results

Machine: M5 Max, Qwen3.8-27B 4-bit, repo code/prose prompts. Raw data:
71 lines of `results.jsonl` from the campaign (~/scratchpad/kv8). Only valid
passes are recorded for speed; passes discarded by the `loadavg < 2` gate are
replayed and do not appear (KL, identity and memory are not subject to this
gate). Actual sizes: 32 605 / 65 358 / 130 884 / 261 956 tokens, slightly under
32 768 / 65 536 / 131 072 / 262 144. The binary predates the merge of
origin/main; its SHA is not recorded. KL: `SARAGOSSA_KL_KV_BF16=1` is required
for a bf16 reference.

### Quality (KL against bf16, 64 forced steps)

| Context | Prompt | q8 mean KL | q8 KL p99 | q8 top-1 | k8v4 mean KL |
|---|---|---|---|---|---|
| 32k | code | 1.4e-5 | 1.2e-4 | 100 % | 1.3e-3 |
| 32k | prose | 1.2e-5 | 1.6e-4 | 100 % | 2.0e-3 |
| 64k | code | 1.4e-5 | 1.9e-4 | 98.4 % | 1.2e-3 |
| 64k | prose | 1.9e-5 | 2.9e-4 | 98.4 % | 1.0e-3 |

Q1 and Q2 pass by a wide margin. Q3 fails at 64k (63/64 = 98.4 % < 99 %, both
prompts); it passes at 32k.

### Speed (ABBA, median of the q8/bf16 ratios per ABBA block, aggregation choice made after the criterion (ratio of global medians: same decisions); decode tok/s)

| Context | Mode | bf16 | q8 | Ratio (blocks) | TTFT q8/bf16 |
|---|---|---|---|---|---|
| 32k | AR | 28.39 | 28.64 | 1.011 (1.008-1.012, 3 blocks) | 1.046 |
| 32k | MTP | 43.28 | 39.99 | 0.923 (0.908-0.931, 3 blocks) | 1.012 |
| 128k | AR | 20.48 | 21.12 | 1.029 (1.028-1.031, 2 blocks) | 1.010 |
| 128k | MTP | 32.27 | 23.51 | 0.728 (0.728-0.729, 2 blocks) | 1.007 |

No formal CI: 2 to 3 blocks, so we give the min-max range. No block
overlaps the 0.98 threshold in MTP.

### Memory (`peak memory footprint` peak, 16-token decode, GiB)

| Context | bf16 | q8 | q8/bf16 | k8v4 |
|---|---|---|---|---|
| 64k | 20.9 | 26.8 | 1.28 | 26.4 |
| 128k | 27.0 | 37.6 | 1.39 | 38.0 |
| 256k | 32.7 | 58.7 | 1.80 | 56.5 |

M2 fails: the q8 peak is higher than bf16 (+39 % at 128k), not lower. M1
(analytic arena size) was not recorded by the campaign: not evaluated.

### Identity (output md5, q8 KV, 200 tokens)

MTP = AR on code-32k, prose-32k and code-128k: identical. I1 therefore passes at 32k and only partially at 128k (prose-128k not tested).

### Applying the criterion

| Condition | 32k | 64k | 128k |
|---|---|---|---|
| Q1, Q2 | passes | passes | not measurable |
| Q3 | passes | fails (98.4 %) | not measurable |
| M1 | not recorded | not recorded | not recorded |
| M2 (defined at 128k) | n/a | +28 % (observed) | fails (+39 %) |
| V1 AR | passes | not measured | passes |
| V1 MTP | fails (0.923) | not measured | fails (0.728) |
| V2 | fails in AR (1.046) | not measured | passes (1.010) |
| I1 | passes | not measured | partial (code only) |

Neither N = 32768 (V1 MTP, V2, Q3 at 64k) nor N = 65536 (Q3 at 64k, V1 MTP at
128k, M2) is reached.

## Verdict

No default changes: q8 stays opt-in (`SARAGOSSA_RUST_KV_QUANT=8`), report
only. The causes are measured: MTP decode loses 8 % at 32k and 27 % at 128k, and
the memory peak goes up instead of down (cause not isolated; hypothesis: prefill keeps a bf16 KV in addition to
the q8 arena).

## Limits

- 128k: 2 ABBA blocks instead of 3; KL
  not measured beyond 64k (`--kl-record` cap).
- Identities compare the printed text (stdout md5), not the token ids.
- Q2: p99 per prompt over 64 steps (so the maximum), not over the 128 aggregated steps; all maxima stay under 5e-3.
- "TTFT" = `prefill_ms` from the metrics, not a first token measured separately.
- The 2 blocks at 128k are scheduled in the script, not only an effect of the load gate.
- Q3 rests on 64 steps: a single diverging step gives 98.4 %.
- M1 not recorded; the criterion is not replayed with this single data point.
- One machine, one model; repo corpus in place of the Rust stdlib corpus.
- The memory peak includes prefill; the reduction from the KV alone is not isolated.
