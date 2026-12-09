# Quantization campaign ≤ 4.2 bpw: Qwen3.8-27B (Nov 21, 2026)

Plan v2 reviewed by Astra, stop criteria written before each measurement.
Measured result: **D (3-bit base, 4.200 bpw) fails the runtime criterion**
(ratio ≥ 0.97, prefill ≤ 1.10 × u4ls). It passes the engine kld gate and greedy
identity. D therefore triggered the pre-registered stop of the campaign at E0.

Inference, not demonstrated: with this runtime, a 4-bit base costs at least
4.5 bpw (codes plus 0.5 bpw of gs64 scales and biases). The 3-bit base goes
through qmv because there is no u3 prefill GEMM. Any other ≤ 4.2 bpw candidate
would therefore likely hit the same path. Only D was measured. Nothing is to be
ported to Rust on the allocation side.

Raw data (SHA-256 of the prompts, not their text; paths anonymized):
[`data/quant-campagne-42bpw/`](data/quant-campagne-42bpw/).

## Frozen protocol

| Item | Content |
|---|---|
| Selection | `tools/quant/sets/selection.json`, 24 prompts (8 historical ones from `chat_kl.py` + 16 written), code 8 / prose 8 / multilingual 8, SHA-256 `acc78140…` |
| Blind validation | `tools/quant/sets/validation.json`, 16 prompts: no_robots test (11) and aya_dataset test (5 languages), deterministic rule `prompt_sets.py build-validation`, SHA-256 `6892204e…`. **Not opened** (E4 not reached) |
| Disjointness | no shared window of 32 normalized alphanumeric characters (NFKC, case); prompts from both sets are rejected from a calibration corpus (`imatrix.reject_eval_text`) |
| Reference | transformers 5.22.2 BF16 on MPS, greedy, 192 tokens per prompt, top-64; 4 608 positions, none below the minimum of 128; full vocabulary for 2 prompts |
| Data | [sets and references](data/quant-campagne-42bpw/sets.json), [KL per prompt and per model, D measured twice](data/quant-campagne-42bpw/kl_per_prompt.json), [paired comparisons](data/quant-campagne-42bpw/paired.json), [byte audit](data/quant-campagne-42bpw/audit_bytes.json) |
| Measurement | `chat_kl.py eval --json` per prompt: mean KL, p99, max, top-1, NLL; `paired.py`: 95 % CI by bootstrap over the prompts, refused if a category regresses by more than 10 % |
| Budget | `audit_bytes.py`: serialized `language_model.*` bytes / 26 895 998 464, refused above 4.200 |

Tokenizer: the `tokenizer.json` of D and that of `ai_model/Qwen3.8-27B-u4ls`
are transformers renderings (Qwen2 regex, SHA `0997f410…`). main now refuses
them (`tokenizer_sidecar.py`). The KL values do not depend on them, because the
candidate is evaluated on the BF16 reference ids. The u4ls kld check was run on
the original tokenizer (`.bak`). `convert_ls.py` and `gptq.py` now copy the
tokenizer of the BF16 source.

Known limit: the corpus of the existing imatrix (calib_sha256 `e1e20f0f…`) is
lost. Its disjointness is only checked against the 8 historical prompts.

## E0: controls

| Model | language bpw | selection KL | same top-1 | PPL | mean p99 per prompt |
|---|---|---|---|---|---|
| u4ls (reference) | 4.501 | 0.0330 | 93.73 % | 1.328 | 0.372 |
| D, imatrix 3/4/5/6/8, weighted fit | 4.200 | 0.0559 | 91.45 % | 1.366 | 0.639 |
| mxfp4 (out-of-budget control) | 4.251 | 0.0720 | 90.84 % | 1.380 | 0.716 |

- D − u4ls paired: **+0.0229**, 95 % CI [0.0175; 0.0288]. It regresses in all three categories.
- Repeatability: D and D in reverse order are bit-identical on the 24 prompts.
- Top-64 + remainder KL against full vocabulary: gap < 2 % (0.0632 against 0.0633, 0.0951 against 0.0966).
- Engine kld gate, oracle `external_kld_qwen38` unchanged, mlx-lm reference of D captured outside the repo via `SARAGOSSA_GOLDEN_ROOT`: **passed**, KL ratio 0.04, p99 Δp ratio 0.17, same top-1 99.61 %. u4ls control with the repo fixtures: ratio 0.03 and 0.18.
- Greedy identity AR = MTP = DFlash on D: identical md5 at 1 k and 32 k.

kld gate outputs: [`gates.json`](data/quant-campagne-42bpw/gates.json).

Runtime, `bench/ab.py`, ABBA, 4 blocks (16 passes per mode and per context), 256 tokens,
same binary (main 7cb2f3e). D / u4ls ratio, full reports and identity md5 in
[`runtime.json`](data/quant-campagne-42bpw/runtime.json):

| Mode | decode 1 k | decode 32 k | prefill throughput 1 k / 32 k |
|---|---|---|---|
| AR | 1.007 | 1.005 | 0.109 / 0.114 |
| MTP | 0.699 | 0.763 | 0.112 / 0.115 |
| DFlash | 0.700 | 0.769 | 0.113 / 0.115 |

D fails the thresholds ≥ 0.97 and prefill ≤ 1.10 × u4ls: per the
pre-registered criterion, the 3-bit base is suspended for this checkpoint, and
E1 to E4 are stopped (see the inference at the top).

Probable cause, from the dispatch trace
([`dispatch_trace_prefill512.json`](data/quant-campagne-42bpw/dispatch_trace_prefill512.json)) (`SARAGOSSA_RUST_TRACE_DISPATCH_PATH`, prefill
of 512 tokens): the 247 u3 modules go through
`affine_qmv_fast_aligned_u3_gs64_f32` at M = 32, 44 or 480 (1 720 dispatches),
where u4 uses `gemm_nax_coop_qb_tiled_u4`. The u5/u6 go through
`dequant_u*_to_bf16` then `qmm_na`. MTP/DFlash verification (M > 1) takes the
same u3 qmv path, hence the loss of 23 to 30 %. AR decode (M = 1) is at
parity.

## Information outside the decision

A1F0 = D's allocation filled with a uniform LS fit (`convert_ls --uniform-fit`):
KL 0.0691. Paired gap with D: +0.0132, 95 % CI [0.0091; 0.0173]. At equal
allocation, the E[x²]-weighted fit is therefore worth about −0.013 of KL. This
is not the full 2×2 ablation: the cells with weight allocation were not
converted.

## Next steps

1. Kernel prerequisite, outside this campaign: a u3 GEMM prefill (at minimum
   dequant u3 → bf16 + `qmm_na`, as for u5/u6) and a u3 verification path at
   small M. Then redo E0 on D with the same criteria. The scripts and the
   selection reference are reusable as is.
2. No winner after E4, so no Rust port of an allocation strategy. The only
   transferable gain for `feat/convert-natif` is the measured value of the
   imatrix-weighted LS fit at fixed allocation.
3. Conversions used: 1 of 9.
